"""Kelly-CRRA strategy for binary prediction markets.

Applies the Kelly-CRRA optimal bet sizing formula to prediction market
contracts where the market price *p* represents the implied probability
and the trader's subjective estimate *q* represents the true probability.

Optimal fractional Kelly-CRRA:
    pi* = (q - p) / ((1 - gamma) * p * (1 - p))

The weight is clamped to [-max_bet_pct, max_bet_pct] and only placed
when the perceived edge |q - p| exceeds a minimum threshold.

Thesis reference:
    Extension of Chapter 4 (CRRA utility) to binary outcome spaces.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import pandas as pd

from ...core.models import TargetAllocation
from ..base import Strategy

logger = logging.getLogger(__name__)


class PredictionMarketStrategy(Strategy):
    """Kelly-CRRA optimal strategy for binary prediction markets.

    Constructor parameters:
        gamma:       CRRA risk-aversion coefficient (default 0.50).
                     gamma=1 corresponds to log utility and is handled
                     separately to avoid division by zero.
        max_bet_pct: Maximum absolute weight per contract (default 0.20).
        min_edge:    Minimum |q - p| to place a bet (default 0.01).

    Usage:
        strategy = PredictionMarketStrategy(gamma=0.50)
        allocation = strategy.generate_signals(
            prices={"0xabc": df_contract},
            current_date=pd.Timestamp.now(),
            beliefs={"0xabc": 0.65},
        )
    """

    def __init__(
        self,
        gamma: float = 0.50,
        max_bet_pct: float = 0.20,
        min_edge: float = 0.01,
    ) -> None:
        self._gamma = gamma
        self._max_bet = max_bet_pct
        self._min_edge = min_edge

    @property
    def name(self) -> str:
        return "prediction_market_crra"

    def generate_signals(
        self,
        prices: dict[str, pd.DataFrame],
        current_date: pd.Timestamp | None = None,
        **kwargs: Any,
    ) -> TargetAllocation:
        """Generate target allocation from beliefs vs market prices.

        Args:
            prices: Dict of contract_id -> OHLCV DataFrame.
                    The latest Close price is the market-implied probability *p*.
            current_date: Signal generation timestamp (unused beyond logging).
            **kwargs:
                beliefs: dict[str, float] mapping contract_id to the
                         trader's estimated probability *q* in (0, 1).

        Returns:
            TargetAllocation with optimal Kelly-CRRA weights.
        """
        beliefs: dict[str, float] = kwargs.get("beliefs", {})
        weights: dict[str, float] = {}

        for symbol, df in prices.items():
            if df.empty:
                continue

            # Slice up to current_date if provided
            if current_date is not None:
                df = df[df.index <= current_date]

            if df.empty:
                continue

            # Market price (implied probability)
            p = float(df["Close"].iloc[-1])

            # Subjective probability
            q = beliefs.get(symbol)
            if q is None:
                continue

            weight = self._kelly_crra_weight(p, q)
            if weight != 0.0:
                weights[symbol] = weight

        # Ensure total weight constraint is satisfied
        total = sum(weights.values())
        if total > 1.0:
            scale = 1.0 / total
            weights = {k: v * scale for k, v in weights.items()}

        return TargetAllocation(
            weights=weights,
            strategy_name=self.name,
        )

    def _kelly_crra_weight(self, p: float, q: float) -> float:
        """Compute optimal Kelly-CRRA weight for a single binary contract.

        Parameters:
            p: Market price (implied probability), in (0, 1).
            q: Trader's subjective probability, in (0, 1).

        Returns:
            Clamped weight in [-max_bet_pct, max_bet_pct], or 0.0 for
            edge prices / insufficient edge.
        """
        # Guard: price at extremes makes the denominator degenerate
        if p <= 0.001 or p >= 0.999:
            return 0.0

        edge = q - p

        # No bet if edge is below threshold
        if abs(edge) < self._min_edge:
            return 0.0

        # gamma == 1 corresponds to log utility: pi* = (q - p) / (p * (1 - p))
        if abs(self._gamma - 1.0) < 1e-12:
            denom = p * (1.0 - p)
            raw_weight = edge / denom
        else:
            denom = (1.0 - self._gamma) * p * (1.0 - p)
            raw_weight = edge / denom

        # Clamp to bounds
        clamped = max(-self._max_bet, min(self._max_bet, raw_weight))
        return clamped

    def estimate_parameters(
        self,
        prices: dict[str, pd.DataFrame],
        rates: pd.Series | None = None,
    ) -> dict[str, Any]:
        """No-op: prediction market strategy uses external beliefs."""
        return {}
