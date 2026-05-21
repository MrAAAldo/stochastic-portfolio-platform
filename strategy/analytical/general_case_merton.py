"""General Case Merton strategy — n risky assets + Vasicek stochastic rate.

Bridges the thesis General Case (Chapter 5, Section 5.3) to the platform.
Combines multi-asset parameter estimation with Vasicek rate estimation
to compute the optimal allocation using the full vectorial HJB solution.

Thesis classes used:
- GeneralLogUtility:   pi*(r) = Sigma^{-1}(mu - r*1)
- GeneralCRRA_Utility: pi*(t,r) with hedging term via ODE A(t), B(t)
- GeneralCARA_Utility: theta*(t,r)/x with dollar-amount control via ODE

Special limits:
- eta = 0  --> Case 1 (multi-asset, no hedging)
- n = 1    --> Case 2 (single-asset Merton-Vasicek)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...core.models import TargetAllocation
from ...data.features import estimate_correlation, estimate_gbm, estimate_vasicek
from ..base import Strategy

logger = logging.getLogger(__name__)

# Add thesis src to path for imports
_THESIS_SRC = Path(__file__).resolve().parents[3] / "portfolio-optimization-thesis" / "src"


def _get_general_case_class(utility_type: str):
    """Dynamically import the thesis General Case utility class."""
    if str(_THESIS_SRC) not in sys.path:
        sys.path.insert(0, str(_THESIS_SRC))

    from general_case import (
        GeneralCARA_Utility,
        GeneralCRRA_Utility,
        GeneralLogUtility,
    )

    mapping = {
        "log": GeneralLogUtility,
        "crra": GeneralCRRA_Utility,
        "cara": GeneralCARA_Utility,
    }
    if utility_type not in mapping:
        raise ValueError(f"Unknown utility type: {utility_type}. Use: {list(mapping.keys())}")
    return mapping[utility_type]


class GeneralCaseMertonStrategy(Strategy):
    """General Case: n risky assets + Vasicek stochastic rate.

    Combines multi-asset estimation with Vasicek rate estimation
    to compute the optimal allocation using thesis General Case solutions.

    The optimal policies are:
    - Log:  pi*(r) = Sigma^{-1}(mu - r*1)  (no hedging)
    - CRRA: pi*(t,r) = Sigma^{-1}(mu - r*1 + eta*Phi_r*(sigma.rho))/(1-gamma)
    - CARA: theta*(t,r)/x  with dollar-amount control

    Parameters can be fixed (from config) or estimated from data.

    Thesis reference: Chapter 5, Section 5.3 (Caso General).
    """

    def __init__(
        self,
        utility_type: str = "log",
        gamma: float = 0.5,
        alpha: float = 0.02,
        T: float = 1.0,
        lookback_days: int = 252,
        estimate_from_data: bool = True,
        mu_vector: Optional[np.ndarray] = None,
        cov_matrix: Optional[np.ndarray] = None,
        a: float | None = None,
        b: float | None = None,
        eta: float | None = None,
        rho_vector: Optional[np.ndarray] = None,
        min_weight: float = 0.0,
        max_weight: float = 1.0,
        shrinkage: bool = True,
    ):
        self._utility_type = utility_type
        self._gamma = gamma
        self._alpha = alpha
        self._T = T
        self._lookback = lookback_days
        self._estimate = estimate_from_data
        self._fixed_mu = mu_vector
        self._fixed_cov = cov_matrix
        self._a = a
        self._b = b
        self._eta = eta
        self._fixed_rho = rho_vector
        self._min_w = min_weight
        self._max_w = max_weight
        self._shrinkage = shrinkage

        # Cached utility instance (precomputed ODE solution for CRRA/CARA)
        self._utility = None
        self._ode_ready = False
        self._last_params: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return f"GeneralCase-{self._utility_type.upper()}"

    def _estimate_parameters(
        self,
        prices: dict[str, pd.DataFrame],
        symbols: list[str],
        current_date: pd.Timestamp | None,
        rates: pd.Series | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray]:
        """Estimate all parameters needed for the General Case.

        Returns
        -------
        mu_vec : ndarray, shape (n,)
            Expected returns vector (annualized).
        sigma_vec : ndarray, shape (n,)
            Individual asset volatilities (annualized).
        cov_mat : ndarray, shape (n, n)
            Covariance matrix (annualized), optionally with Ledoit-Wolf shrinkage.
        a : float
            Vasicek mean reversion speed.
        b : float
            Vasicek long-term mean rate.
        eta : float
            Vasicek volatility.
        rho_vec : ndarray, shape (n,)
            Correlation between each asset's returns and rate changes.
        """
        n = len(symbols)
        mu_vec = np.zeros(n)
        sigma_vec = np.zeros(n)
        log_returns_list = []

        for i, sym in enumerate(symbols):
            df = prices[sym]
            if current_date is not None:
                df = df[df.index <= current_date]
            df = df.tail(self._lookback)

            if len(df) < 30:
                mu_vec[i] = 0.10
                sigma_vec[i] = 0.20
                log_returns_list.append(np.zeros(min(self._lookback, 252)))
                continue

            close = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
            gbm_params = estimate_gbm(close)
            mu_vec[i] = gbm_params.mu
            sigma_vec[i] = gbm_params.sigma

            lr = np.log(close / close.shift(1)).dropna().values
            log_returns_list.append(lr)

        # Build covariance matrix from returns
        min_len = min(len(lr) for lr in log_returns_list)
        returns_matrix = np.column_stack([lr[-min_len:] for lr in log_returns_list])
        cov_mat = np.cov(returns_matrix, rowvar=False) * 252

        if self._shrinkage and n > 1:
            try:
                from sklearn.covariance import LedoitWolf
                lw = LedoitWolf().fit(returns_matrix)
                cov_mat = lw.covariance_ * 252
            except ImportError:
                pass

        # Estimate Vasicek parameters from rates
        a_est = self._a or 0.50
        b_est = self._b or 0.05
        eta_est = self._eta or 0.02

        if rates is not None and len(rates) > 20:
            vasicek = estimate_vasicek(rates)
            a_est = vasicek.a
            b_est = vasicek.b
            eta_est = vasicek.eta
            logger.debug(
                "Vasicek: a=%.4f, b=%.4f, eta=%.4f", a_est, b_est, eta_est
            )

        # Estimate rho vector: correlation between each asset's returns and rate changes
        rho_vec = np.zeros(n)
        if rates is not None and len(rates) > 20:
            for i, sym in enumerate(symbols):
                df = prices[sym]
                if df.empty or "Close" not in df.columns:
                    continue
                rho_vec[i] = estimate_correlation(df["Close"], rates)
        elif self._fixed_rho is not None:
            rho_vec = np.asarray(self._fixed_rho, dtype=float)

        # Store all estimates in _last_params for inspection
        self._last_params = {
            "mu_vector": mu_vec.tolist(),
            "sigma_vector": sigma_vec.tolist(),
            "cov_matrix": cov_mat.tolist(),
            "a": a_est,
            "b": b_est,
            "eta": eta_est,
            "rho_vector": rho_vec.tolist(),
        }
        if rates is not None and len(rates) > 0:
            self._last_params["r0"] = float(rates.iloc[-1])

        # Also store per-symbol params for compatibility
        for i, sym in enumerate(symbols):
            self._last_params[f"{sym}_mu"] = float(mu_vec[i])
            self._last_params[f"{sym}_sigma"] = float(sigma_vec[i])
            self._last_params[f"{sym}_rho"] = float(rho_vec[i])

        return mu_vec, sigma_vec, cov_mat, a_est, b_est, eta_est, rho_vec

    @staticmethod
    def _ensure_positive_definite(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Ensure covariance matrix is positive definite by shifting eigenvalues."""
        eigvals = np.linalg.eigvalsh(cov)
        if eigvals.min() < eps:
            cov = cov + (eps - eigvals.min()) * np.eye(cov.shape[0])
        return cov

    def _precompute_ode(
        self,
        mu_vec: np.ndarray,
        sigma_vec: np.ndarray,
        cov_mat: np.ndarray,
        a: float,
        b: float,
        eta: float,
        rho_vec: np.ndarray,
    ) -> None:
        """Precompute ODE solution for CRRA/CARA utilities.

        Creates the appropriate thesis General Case utility class with all
        parameters, solves the ODE system A(t), B(t), C(t), and stores the
        utility instance in self._utility.

        Only activates for 'crra' or 'cara' utilities.
        """
        if self._utility_type not in ("crra", "cara"):
            return

        try:
            cov_mat = self._ensure_positive_definite(cov_mat)
            UtilityClass = _get_general_case_class(self._utility_type)

            if self._utility_type == "crra":
                self._utility = UtilityClass(
                    mu_vec=mu_vec,
                    sigma_vec=sigma_vec,
                    cov_matrix=cov_mat,
                    a=a, b=b, eta=eta,
                    rho_vec=rho_vec,
                    gamma=self._gamma,
                    T=self._T,
                )
            else:  # cara
                self._utility = UtilityClass(
                    mu_vec=mu_vec,
                    sigma_vec=sigma_vec,
                    cov_matrix=cov_mat,
                    a=a, b=b, eta=eta,
                    rho_vec=rho_vec,
                    alpha=self._alpha,
                    T=self._T,
                )

            # Solve ODE system (cached inside utility instance)
            self._utility.solve_ode_system()
            self._ode_ready = True
            logger.info(
                "ODE precomputed for %s General Case (n=%d, a=%.4f, b=%.4f, eta=%.4f)",
                self._utility_type, len(mu_vec), a, b, eta,
            )
        except Exception as exc:
            logger.warning("ODE precomputation failed: %s", exc)
            self._ode_ready = False
            self._utility = None

    def generate_signals(
        self,
        prices: dict[str, pd.DataFrame],
        current_date: pd.Timestamp | None = None,
        rates: pd.Series | None = None,
        **kwargs: Any,
    ) -> TargetAllocation:
        """Generate optimal allocation using the General Case solution.

        Parameters
        ----------
        prices : dict[str, pd.DataFrame]
            Dict of symbol -> OHLCV DataFrame.
        current_date : pd.Timestamp, optional
            Date to generate signals for.
        rates : pd.Series, optional
            Interest rate series for Vasicek estimation.
        **kwargs :
            t : float — current time (default 0.0)
            wealth : float — current wealth (default 100.0)
        """
        symbols = sorted(prices.keys())
        n = len(symbols)

        if n < 1:
            return TargetAllocation(
                weights={}, strategy_name=self.name, confidence=0.0
            )

        # Get current time and wealth from kwargs
        current_time: float = kwargs.get("t", 0.0)
        current_wealth: float = kwargs.get("wealth", 100.0)

        # Estimate or use fixed parameters
        if self._estimate and self._fixed_mu is None:
            mu_vec, sigma_vec, cov_mat, a, b, eta, rho_vec = (
                self._estimate_parameters(prices, symbols, current_date, rates)
            )
        else:
            mu_vec = self._fixed_mu if self._fixed_mu is not None else np.full(n, 0.10)
            sigma_vec = np.sqrt(np.diag(
                self._fixed_cov if self._fixed_cov is not None else np.eye(n) * 0.04
            ))
            cov_mat = self._fixed_cov if self._fixed_cov is not None else np.eye(n) * 0.04
            a = self._a or 0.50
            b = self._b or 0.05
            eta = self._eta or 0.02
            rho_vec = (
                np.asarray(self._fixed_rho, dtype=float)
                if self._fixed_rho is not None
                else np.zeros(n)
            )

        # Get current interest rate
        if rates is not None and len(rates) > 0:
            if current_date is not None and current_date in rates.index:
                current_rate = float(rates.loc[current_date])
            else:
                current_rate = float(rates.iloc[-1])
        else:
            current_rate = self._last_params.get("r0", 0.03)

        try:
            cov_mat = self._ensure_positive_definite(cov_mat)

            # Precompute ODE for CRRA/CARA (if not already done)
            if not self._ode_ready and self._utility_type in ("crra", "cara"):
                self._precompute_ode(mu_vec, sigma_vec, cov_mat, a, b, eta, rho_vec)

            UtilityClass = _get_general_case_class(self._utility_type)

            if self._utility_type == "log":
                util = UtilityClass(
                    mu_vec=mu_vec, sigma_vec=sigma_vec, cov_matrix=cov_mat,
                    a=a, b=b, eta=eta, rho_vec=rho_vec, T=self._T,
                )
                pi_star = util.optimal_policy(t=current_time, r=current_rate)

            elif self._utility_type == "crra":
                if self._ode_ready and self._utility is not None:
                    pi_star = self._utility.optimal_policy(
                        t=current_time, r=current_rate
                    )
                else:
                    # Fallback: myopic CRRA without hedging term
                    ones = np.ones(n)
                    Sigma_inv = np.linalg.inv(cov_mat)
                    pi_star = Sigma_inv @ (mu_vec - current_rate * ones) / (1.0 - self._gamma)

            elif self._utility_type == "cara":
                if self._ode_ready and self._utility is not None:
                    pi_star = self._utility.optimal_policy(
                        t=current_time, r=current_rate, x=current_wealth
                    )
                else:
                    # Fallback: myopic CARA without hedging term
                    ones = np.ones(n)
                    Sigma_inv = np.linalg.inv(cov_mat)
                    pi_star = Sigma_inv @ (mu_vec - current_rate * ones) / self._alpha

            else:
                raise ValueError(f"Unknown utility: {self._utility_type}")

            # Clip individual weights to bounds
            pi_star = np.clip(pi_star, self._min_w, self._max_w)

            # Normalize if total exceeds 1.0 (risk-free absorbs remainder)
            total = float(np.sum(pi_star))
            if total > 1.0:
                pi_star = pi_star / total

            weights = {sym: float(pi_star[i]) for i, sym in enumerate(symbols)}
            confidence = 0.9 if self._estimate else 1.0

        except Exception as e:
            logger.warning(
                "GeneralCaseMerton failed: %s. Falling back to 1/N.", e
            )
            weights = {sym: 1.0 / n for sym in symbols}
            confidence = 0.3

        return TargetAllocation(
            weights=weights, strategy_name=self.name, confidence=confidence
        )

    def estimate_parameters(
        self,
        prices: dict[str, pd.DataFrame],
        rates: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        """Estimate all model parameters from historical data.

        Returns a dict with mu_vector, sigma_vector, cov_matrix,
        Vasicek params (a, b, eta), rho_vector, and per-symbol params.
        """
        symbols = sorted(prices.keys())
        if not symbols:
            return {}
        self._estimate_parameters(prices, symbols, None, rates)
        return self._last_params
