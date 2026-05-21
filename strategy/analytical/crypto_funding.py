"""Crypto funding rate arbitrage strategy.

Models the perpetual futures funding rate as a Vasicek mean-reverting
process and computes the optimal position size using CRRA utility
maximization:

    pi* = (funding_rate - cost) / ((1 - gamma) * sigma^2)

When funding > cost the strategy goes long (collects funding);
when funding < -cost it goes short (pays reduced funding).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...core.models import TargetAllocation
from ..base import Strategy

logger = logging.getLogger(__name__)


class CryptoFundingStrategy(Strategy):
    """Funding rate arbitrage via Vasicek mean-reversion model.

    Parameters
    ----------
    gamma : float
        CRRA risk-aversion coefficient (0 < gamma < 1).
    funding_cost : float
        Transaction / execution cost threshold per funding period.
    lookback_hours : int
        Number of hours of funding history to use for parameter estimation
        (funding rates are typically every 8 hours on Binance).
    max_weight : float
        Maximum absolute position weight per symbol.
    """

    def __init__(
        self,
        gamma: float = 0.50,
        funding_cost: float = 0.0001,
        lookback_hours: int = 168,
        max_weight: float = 0.30,
    ) -> None:
        self._gamma = gamma
        self._funding_cost = funding_cost
        self._lookback_hours = lookback_hours
        self._max_weight = max_weight

    @property
    def name(self) -> str:
        return "crypto_funding_arb"

    def generate_signals(
        self,
        prices: dict[str, pd.DataFrame],
        current_date: pd.Timestamp | None = None,
        **kwargs: Any,
    ) -> TargetAllocation:
        """Generate target allocation based on funding rates.

        Expects ``funding_rates`` in kwargs: a DataFrame (or dict of
        symbol -> DataFrame) with a ``fundingRate`` column.
        """
        funding_rates = kwargs.get("funding_rates")
        if funding_rates is None:
            logger.warning("No funding_rates provided; returning empty allocation")
            return TargetAllocation(weights={}, strategy_name=self.name, confidence=0.0)

        # Normalize to dict[str, DataFrame]
        if isinstance(funding_rates, pd.DataFrame):
            # Single symbol: use first key from prices, or "BTCUSDT"
            sym = next(iter(prices), "BTCUSDT") if prices else "BTCUSDT"
            funding_dict: dict[str, pd.DataFrame] = {sym: funding_rates}
        elif isinstance(funding_rates, dict):
            funding_dict = funding_rates
        else:
            logger.warning("funding_rates has unexpected type: %s", type(funding_rates))
            return TargetAllocation(weights={}, strategy_name=self.name, confidence=0.0)

        weights: dict[str, float] = {}

        for symbol, fr_df in funding_dict.items():
            if fr_df.empty or "fundingRate" not in fr_df.columns:
                continue

            # Use recent lookback window
            # Each funding period is ~8 hours, so lookback_hours / 8 entries
            n_entries = max(1, self._lookback_hours // 8)
            recent = fr_df["fundingRate"].tail(n_entries)

            if len(recent) < 2:
                continue

            # Estimate Vasicek parameters from funding rate series
            mu_f = float(recent.mean())
            sigma_f = float(recent.std())

            if sigma_f < 1e-12:
                # No variability; skip this symbol
                continue

            # Current funding rate (latest observation)
            current_funding = float(recent.iloc[-1])

            # Optimal weight: pi* = (funding - cost) / ((1 - gamma) * sigma^2)
            gamma = self._gamma
            denom = (1 - gamma) * sigma_f**2
            if abs(denom) < 1e-15:
                continue

            if current_funding > self._funding_cost:
                # Positive funding: go long to collect it
                pi_star = (current_funding - self._funding_cost) / denom
            elif current_funding < -self._funding_cost:
                # Negative funding: go short
                pi_star = (current_funding + self._funding_cost) / denom
            else:
                # Funding within cost band: no trade
                pi_star = 0.0

            # Clamp to max weight
            pi_star = max(-self._max_weight, min(self._max_weight, pi_star))
            weights[symbol] = pi_star

        # Normalize if total exceeds 1.0
        total = sum(abs(w) for w in weights.values())
        if total > 1.0:
            scale = 1.0 / total
            weights = {k: v * scale for k, v in weights.items()}

        return TargetAllocation(
            weights=weights,
            strategy_name=self.name,
        )

    def estimate_parameters(
        self,
        prices: dict[str, pd.DataFrame],
        rates: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        """Estimate funding rate Vasicek parameters.

        Returns mu (mean funding), sigma (funding vol), and
        mean-reversion speed ``a`` from an AR(1) fit.
        """
        if rates is None or len(rates) < 3:
            return {}

        mu = float(rates.mean())
        sigma = float(rates.std())

        # AR(1) fit for mean-reversion speed
        y = rates.values[1:]
        x = rates.values[:-1]
        if len(x) > 0 and np.std(x) > 1e-12:
            phi = float(np.corrcoef(x, y)[0, 1])
            a = -np.log(max(abs(phi), 1e-6))  # mean-reversion speed
        else:
            a = 0.0

        return {"mu_funding": mu, "sigma_funding": sigma, "a_funding": a}
