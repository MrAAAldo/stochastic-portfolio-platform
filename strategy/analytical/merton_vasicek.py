"""Merton-Vasicek optimal strategy — THE bridge from thesis to platform.

Uses the analytical solutions from the thesis (Log/CRRA/CARA utilities)
to compute the optimal portfolio weight π*(t, r) given estimated parameters.

This is the core differentiator of the platform.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...core.models import AllocationExplanation, TargetAllocation
from ...core.regime import Regime, get_regime
from ...data.features import estimate_correlation, estimate_gbm, estimate_vasicek
from ..base import Strategy

logger = logging.getLogger(__name__)

# Add thesis src to path for imports
_THESIS_SRC = Path(__file__).resolve().parents[3] / "portfolio-optimization-thesis" / "src"


def _get_utility_class(utility_type: str):
    """Dynamically import the thesis utility class."""
    if str(_THESIS_SRC) not in sys.path:
        sys.path.insert(0, str(_THESIS_SRC))

    from analytical_solutions import CARA_Utility, CRRA_Utility, LogarithmicUtility

    mapping = {
        "log": LogarithmicUtility,
        "crra": CRRA_Utility,
        "cara": CARA_Utility,
    }
    if utility_type not in mapping:
        raise ValueError(f"Unknown utility type: {utility_type}. Use: {list(mapping.keys())}")
    return mapping[utility_type]


class MertonVasicekStrategy(Strategy):
    """Optimal Merton strategy with Vasicek stochastic rates.

    Computes π* = (μ - r) / ((1 - γ) σ²) for CRRA
    or π* = (μ - r) / σ² for Log utility
    or π* = (μ - r) / (α σ²) for CARA utility

    Parameters can be:
    - Fixed (from config / thesis Table 1)
    - Estimated from data (rolling window)
    """

    def __init__(
        self,
        utility_type: str = "log",
        mu: float | None = None,
        sigma: float | None = None,
        gamma: float = 0.5,
        alpha: float = 0.02,
        a: float | None = None,
        b: float | None = None,
        eta: float | None = None,
        rho: float = 0.0,
        lookback_days: int = 252,
        estimate_from_data: bool = True,
        max_weight: float = 1.0,
        min_weight: float = 0.0,
        regime: str | Regime | None = None,
    ) -> None:
        """Construct the Merton-Vasicek strategy.

        Parameters
        ----------
        regime : str | Regime | None
            Regulatory regime that bounds the optimal weight. Examples:
            'unrestricted', 'long_only', 'mx_siefore_inicial', 'mx_fpb'.
            If None, falls back to legacy behavior using min_weight/max_weight
            (default [0, 1] = long-only).  The regime is the modern way to
            specify bounds because it produces an auditable explanation when
            truncation occurs.
        """
        self._utility_type = utility_type
        self._mu = mu
        self._sigma = sigma
        self._gamma = gamma
        self._alpha = alpha
        self._a = a
        self._b = b
        self._eta = eta
        self._rho = rho
        self._lookback = lookback_days
        self._estimate = estimate_from_data
        self._max_weight = max_weight
        self._min_weight = min_weight

        # Resolve regime
        if regime is None:
            from ...core.regime import custom_regime
            self._regime = custom_regime(
                min_weight=min_weight,
                max_weight=max_weight,
                description=(
                    "Cotas legacy del constructor (se recomienda especificar "
                    "explícitamente un régimen mediante el argumento `regime`)."
                ),
            )
        elif isinstance(regime, str):
            self._regime = get_regime(regime)
        else:
            self._regime = regime

        # Cached utility instance (precomputed ODE solution for CRRA/CARA)
        self._utility = None
        self._ode_ready = False
        self._last_params: dict[str, float] = {}

    def _precompute_ode(self, rates: Optional[pd.Series] = None) -> None:
        """Precompute ODE solution for CRRA/CARA utilities with Vasicek params.

        Creates the appropriate thesis utility class with Vasicek parameters,
        solves the ODE system A(t), B(t), C(t) for T=1.0, and stores the
        utility instance in self._utility for use by _compute_optimal_weight.

        Only activates when:
        - utility_type is 'crra' or 'cara'
        - Vasicek parameters (a, b, eta) are available (from config or estimated)
        - The thesis src is importable
        """
        if self._utility_type not in ("crra", "cara"):
            return

        # Gather Vasicek parameters from estimates or config
        a = self._last_params.get("a", self._a)
        b = self._last_params.get("b", self._b)
        eta = self._last_params.get("eta", self._eta)

        if a is None or b is None or eta is None:
            return

        # Need at least one asset's parameters for mu/sigma
        mu = self._mu or 0.10
        sigma = self._sigma or 0.20
        rho = self._rho

        # Try to get per-asset mu/sigma from estimates (use first available)
        for key, val in self._last_params.items():
            if key.endswith("_mu"):
                mu = val
            elif key.endswith("_sigma"):
                sigma = val
            elif key.endswith("_rho"):
                rho = val

        try:
            UtilityClass = _get_utility_class(self._utility_type)
            if self._utility_type == "crra":
                self._utility = UtilityClass(
                    gamma=self._gamma, mu=mu, sigma=sigma,
                    a=a, b=b, eta=eta, rho=rho,
                )
            else:  # cara
                self._utility = UtilityClass(
                    alpha=self._alpha, mu=mu, sigma=sigma,
                    a=a, b=b, eta=eta, rho=rho,
                )
            # Solve ODE system (cached inside utility instance)
            self._utility.solve_ode_system(T=1.0)
            self._ode_ready = True
            logger.info(
                "ODE precomputed for %s utility (a=%.4f, b=%.4f, eta=%.4f, rho=%.2f)",
                self._utility_type, a, b, eta, rho,
            )
        except Exception as exc:
            logger.warning("ODE precomputation failed: %s", exc)
            self._ode_ready = False
            self._utility = None

    @property
    def name(self) -> str:
        return f"merton_vasicek_{self._utility_type}"

    def generate_signals(
        self,
        prices: dict[str, pd.DataFrame],
        current_date: pd.Timestamp | None = None,
        rates: pd.Series | None = None,
        **kwargs: Any,
    ) -> TargetAllocation:
        """Generate optimal allocation using Merton-Vasicek solution.

        For single-asset: returns weight for the risky asset.
        For multi-asset: applies the same π* framework per-asset and normalizes.
        """
        if self._estimate:
            self._last_params = self.estimate_parameters(prices, rates)

        # Precompute ODE for CRRA/CARA with Vasicek (idempotent, uses cache)
        if not self._ode_ready:
            self._precompute_ode(rates)

        # Get current interest rate
        if rates is not None and len(rates) > 0:
            if current_date is not None and current_date in rates.index:
                current_rate = float(rates.loc[current_date])
            else:
                current_rate = float(rates.iloc[-1])
        else:
            current_rate = self._last_params.get("r0", 0.03)

        # Get current time and wealth from kwargs (for full policy)
        current_time: float = kwargs.get("t", 0.0)
        current_wealth: float = kwargs.get("wealth", 100.0)

        weights: dict[str, float] = {}
        explanations: dict[str, AllocationExplanation] = {}

        for symbol, df in prices.items():
            if df.empty:
                continue

            # Slice to lookback window
            if current_date is not None:
                df = df[df.index <= current_date]
            df = df.tail(self._lookback)

            if len(df) < 20:
                continue

            # Get parameters for this asset
            mu = self._last_params.get(f"{symbol}_mu", self._mu or 0.10)
            sigma = self._last_params.get(f"{symbol}_sigma", self._sigma or 0.20)

            # Compute the unrestricted optimal weight (raw)
            raw_weight = self._compute_optimal_weight(
                mu, sigma, current_rate,
                t=current_time, x=current_wealth,
            )

            # Apply regime: produces final weight + audit trail
            final_weight, truncated, reason = self._regime.truncate(raw_weight)

            # Build explanation
            formula, params, ref = self._formula_metadata(
                mu=mu, sigma=sigma, r=current_rate, t=current_time, x=current_wealth,
            )
            explanations[symbol] = AllocationExplanation(
                raw_weight=raw_weight,
                final_weight=final_weight,
                formula=formula,
                parameters=params,
                regime=self._regime.name,
                truncated=truncated,
                truncation_reason=reason,
                opportunity_cost_pct=None,  # TODO: implement utility-loss estimate
                thesis_reference=ref,
            )

            # Visible logging when truncation happened (NOT silent like before)
            if truncated:
                logger.info(
                    "[%s/%s] %s",
                    self.name, symbol, reason,
                )

            weights[symbol] = final_weight

        # Normalize if total exceeds 1.0 (multi-asset case with regime allowing >1 sums)
        total = sum(weights.values())
        if total > 1.0:
            scale = 1.0 / total
            weights = {k: v * scale for k, v in weights.items()}
            for sym, expl in explanations.items():
                expl.final_weight = weights[sym]

        return TargetAllocation(
            weights=weights,
            strategy_name=self.name,
            explanations=explanations,
        )

    def _formula_metadata(
        self, mu: float, sigma: float, r: float, t: float, x: float,
    ) -> tuple[str, dict[str, float], str]:
        """Return the symbolic formula, numerical parameters and thesis citation
        for the current utility type.  Used to populate AllocationExplanation.
        """
        if self._utility_type == "log":
            return (
                "pi* = (mu - r) / sigma^2",
                {"mu": mu, "sigma": sigma, "r": r},
                "Tesis §5.2 (Caso 2 logarítmico) y Tabla 4.1 (políticas óptimas).",
            )
        if self._utility_type == "crra":
            params = {
                "mu": mu, "sigma": sigma, "r": r, "gamma": self._gamma,
                "rho": self._rho, "t": t,
            }
            if self._ode_ready:
                return (
                    "pi* = (mu - r)/((1-gamma) sigma^2) + "
                    "rho eta (2 A(t) r + B(t)) / ((1-gamma) sigma)",
                    params,
                    "Tesis §5.3 (Caso 2 CRRA) — incluye término de cobertura "
                    "intertemporal vía A(t), B(t) del sistema ODE.",
                )
            return (
                "pi* = (mu - r) / ((1 - gamma) sigma^2)  [miópica, sin cobertura]",
                params,
                "Tesis §5.3 (Caso 2 CRRA), versión miope (η=0).",
            )
        if self._utility_type == "cara":
            return (
                "pi* = (mu - r) / (alpha sigma^2)  [miópica]"
                if not self._ode_ready
                else "pi* completo CARA con A(t), B(t), C(t) y dependencia en x",
                {
                    "mu": mu, "sigma": sigma, "r": r, "alpha": self._alpha,
                    "rho": self._rho, "t": t, "x": x,
                },
                "Tesis §5.4 (Caso 2 CARA).",
            )
        return ("desconocido", {}, "")

    def _compute_optimal_weight(
        self, mu: float, sigma: float, r: float,
        t: float = 0.0, x: float = 100.0,
    ) -> float:
        """Compute π*(t, x, r) for the given utility type.

        When ODE solutions are precomputed (CRRA/CARA with Vasicek), uses the
        full policy including the hedging term.  Otherwise falls back to the
        myopic formulas.

        Parameters
        ----------
        mu : float
            Expected return of the risky asset.
        sigma : float
            Volatility of the risky asset.
        r : float
            Current risk-free interest rate.
        t : float, optional
            Current time (default 0.0). Used for CRRA/CARA hedging term.
        x : float, optional
            Current wealth (default 100.0). Used for CARA wealth dependence.
        """
        if sigma <= 0:
            return 0.0

        if self._utility_type == "log":
            # π* = (μ - r) / σ²  — no hedging term for log utility
            return (mu - r) / (sigma ** 2)

        elif self._utility_type == "crra":
            # Try full policy with hedging term from ODE solution
            if self._ode_ready and self._utility is not None:
                try:
                    return self._utility.get_policy_at(t, r, T=1.0)
                except Exception as exc:
                    logger.debug("CRRA full policy failed, using myopic: %s", exc)

            # Fallback: myopic π* = (μ - r) / ((1 - γ) σ²)
            gamma = self._gamma
            if gamma == 1.0:
                return (mu - r) / (sigma ** 2)  # Degenerates to log
            return (mu - r) / ((1 - gamma) * sigma ** 2)

        elif self._utility_type == "cara":
            # Try full policy with hedging term and wealth dependence
            if self._ode_ready and self._utility is not None:
                try:
                    return self._utility.optimal_policy_full(t, x, r, T=1.0)
                except Exception as exc:
                    logger.debug("CARA full policy failed, using myopic: %s", exc)

            # Fallback: myopic π* = (μ - r) / (α σ²)
            return (mu - r) / (self._alpha * sigma ** 2)

        else:
            raise ValueError(f"Unknown utility: {self._utility_type}")

    def estimate_parameters(
        self,
        prices: dict[str, pd.DataFrame],
        rates: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        """Estimate GBM and Vasicek parameters from data."""
        params: dict[str, Any] = {}

        for symbol, df in prices.items():
            if df.empty or len(df) < 20:
                continue
            close = df["Close"].dropna()
            gbm = estimate_gbm(close)
            params[f"{symbol}_mu"] = gbm.mu
            params[f"{symbol}_sigma"] = gbm.sigma
            logger.debug(
                "%s GBM: μ=%.4f, σ=%.4f (n=%d)", symbol, gbm.mu, gbm.sigma, gbm.n_obs
            )

        if rates is not None and len(rates) > 20:
            vasicek = estimate_vasicek(rates)
            params["a"] = vasicek.a
            params["b"] = vasicek.b
            params["eta"] = vasicek.eta
            params["r0"] = float(rates.iloc[-1])
            logger.debug(
                "Vasicek: a=%.4f, b=%.4f, η=%.4f", vasicek.a, vasicek.b, vasicek.eta
            )

            # Estimate correlation for each asset
            for symbol, df in prices.items():
                if df.empty or "Close" not in df:
                    continue
                rho = estimate_correlation(df["Close"], rates)
                params[f"{symbol}_rho"] = rho

        self._last_params = params
        return params
