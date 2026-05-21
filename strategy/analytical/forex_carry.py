"""Forex carry trade strategy using 2-Vasicek interest rate model.

Models the interest rate differential between domestic and foreign
currency as a Vasicek process, then applies the Merton optimal
allocation framework to compute the carry trade position size.

Optimal weight: π* = (r_domestic - r_foreign - cost) / ((1 - γ) σ²)

This extends the thesis from equity-bond portfolios to FX markets.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...core.models import TargetAllocation
from ..base import Strategy

logger = logging.getLogger(__name__)


class ForexCarryStrategy(Strategy):
    """Forex carry trade strategy with stochastic rate differential.

    Uses a 2-Vasicek model where the rate differential
    Δr(t) = r_domestic(t) - r_foreign(t) follows a mean-reverting process.

    The optimal carry weight is derived from the Merton framework:
        π* = (Δr - transaction_cost) / ((1 - γ) σ²)

    For log utility (γ → 1), the formula reduces to:
        π* = (Δr - transaction_cost) / σ²

    Parameters
    ----------
    gamma : float
        CRRA risk aversion coefficient (0 < γ < 1 for risk-seeking,
        γ > 1 for risk-averse). Default 0.50.
    transaction_cost_pips : float
        Round-trip transaction cost in pips. Default 2.0.
    max_weight : float
        Maximum absolute weight per currency pair. Default 0.20.
    lookback_days : int
        Window for volatility estimation. Default 252.
    """

    def __init__(
        self,
        gamma: float = 0.50,
        transaction_cost_pips: float = 2.0,
        max_weight: float = 0.20,
        lookback_days: int = 252,
    ) -> None:
        self._gamma = gamma
        self._cost_pips = transaction_cost_pips
        self._max_weight = max_weight
        self._lookback = lookback_days

    @property
    def name(self) -> str:
        return "forex_carry_2vasicek"

    def generate_signals(
        self,
        prices: dict[str, pd.DataFrame],
        current_date: pd.Timestamp | None = None,
        **kwargs: Any,
    ) -> TargetAllocation:
        """Generate carry trade allocation across currency pairs.

        Args:
            prices: Dict of pair -> OHLCV DataFrame (e.g. EUR_USD).
            current_date: The date we're generating signals for.
            **kwargs:
                rate_differential: dict[str, float] — explicit rate diffs
                    per pair (e.g. {"EUR_USD": -0.02}).
                pip_value: float — value of 1 pip in price terms.
                    Default 0.0001 for most pairs.

        Returns:
            TargetAllocation with carry trade weights.
        """
        rate_diffs: dict[str, float] = kwargs.get("rate_differential", {})
        pip_value: float = kwargs.get("pip_value", 0.0001)
        cost_decimal = self._cost_pips * pip_value

        weights: dict[str, float] = {}

        for symbol, df in prices.items():
            if df.empty:
                continue

            # Slice to lookback window
            if current_date is not None:
                df = df[df.index <= current_date]
            df = df.tail(self._lookback)

            if len(df) < 20:
                continue

            # Estimate volatility from log returns
            close = df["Close"].values
            log_returns = np.diff(np.log(close))
            sigma = float(np.std(log_returns) * np.sqrt(252))

            # Guard against near-zero volatility
            if sigma < 1e-6:
                logger.debug("Skipping %s: volatility too small (%.8f)", symbol, sigma)
                weights[symbol] = 0.0
                continue

            # Get rate differential
            if symbol in rate_diffs:
                delta_r = rate_diffs[symbol]
            else:
                # Estimate carry from price trend as proxy
                delta_r = self._estimate_carry_from_prices(close)

            # Net carry after costs
            net_carry = delta_r - cost_decimal

            # Optimal weight: π* = (Δr - cost) / ((1 - γ) σ²)
            denom = (1.0 - self._gamma) * sigma**2
            if abs(denom) < 1e-10:
                # γ ≈ 1 (log utility): π* = (Δr - cost) / σ²
                pi_star = net_carry / (sigma**2)
            else:
                pi_star = net_carry / denom

            # Clamp to max weight
            pi_star = max(-self._max_weight, min(self._max_weight, pi_star))
            weights[symbol] = pi_star

        # Normalize if total absolute weight exceeds 1.0
        total_abs = sum(abs(w) for w in weights.values())
        if total_abs > 1.0:
            scale = 1.0 / total_abs
            weights = {k: v * scale for k, v in weights.items()}

        return TargetAllocation(
            weights=weights,
            strategy_name=self.name,
        )

    @staticmethod
    def _estimate_carry_from_prices(close: np.ndarray) -> float:
        """Estimate the annualized carry from price data.

        Uses the trailing drift as a rough proxy for the interest rate
        differential when explicit rates are not provided.
        """
        if len(close) < 2:
            return 0.0

        log_returns = np.diff(np.log(close))
        annualized_drift = float(np.mean(log_returns)) * 252
        return annualized_drift

    def estimate_parameters(
        self,
        prices: dict[str, pd.DataFrame],
        rates: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        """Estimate carry strategy parameters from historical data."""
        params: dict[str, Any] = {}

        for symbol, df in prices.items():
            if df.empty or len(df) < 20:
                continue
            close = df["Close"].values
            log_returns = np.diff(np.log(close))

            sigma = float(np.std(log_returns) * np.sqrt(252))
            carry = float(np.mean(log_returns) * 252)

            params[f"{symbol}_sigma"] = sigma
            params[f"{symbol}_carry"] = carry

        return params
