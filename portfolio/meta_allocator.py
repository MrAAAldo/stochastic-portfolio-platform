"""Meta-allocator for multi-market capital distribution.

Uses CRRA multi-asset theory from the thesis to compute optimal weights
across markets. The formula w* = Sigma^{-1} mu / (1 - gamma) is applied
in the simplified diagonal case (independent markets).
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class MarketStats(BaseModel):
    """Summary statistics for a single market used by the meta-allocator."""

    mu: float = Field(..., description="Expected annualised return")
    sigma: float = Field(..., gt=0, description="Annualised volatility")
    sharpe: float = Field(default=0.0, description="Sharpe ratio (computed if 0)")
    correlation: float = Field(
        default=0.0, ge=-1.0, le=1.0,
        description="Correlation with reference market",
    )


# ---------------------------------------------------------------------------
# Meta-Allocator
# ---------------------------------------------------------------------------

class MetaAllocator:
    """Distributes capital across markets using CRRA multi-asset theory.

    Uses the thesis formula:  w* = Sigma^{-1} mu / (1 - gamma)
    In the diagonal (independent-markets) case this reduces to per-market
    inverse-variance weights scaled by the risk-aversion factor.

    The allocator enforces per-market [min_weight, max_weight] bounds and
    assigns any remainder to cash.
    """

    def __init__(
        self,
        gamma: float = 0.50,
        min_weight: float = 0.05,
        max_weight: float = 0.60,
    ) -> None:
        if gamma >= 1.0:
            raise ValueError("gamma must be < 1.0 for CRRA optimisation")
        self._gamma = gamma
        self._min_weight = min_weight
        self._max_weight = max_weight
        self._last_allocation: dict[str, float] | None = None

    # ---- properties --------------------------------------------------------

    @property
    def gamma(self) -> float:
        return self._gamma

    @property
    def min_weight(self) -> float:
        return self._min_weight

    @property
    def max_weight(self) -> float:
        return self._max_weight

    @property
    def last_allocation(self) -> dict[str, float] | None:
        return self._last_allocation

    # ---- core logic --------------------------------------------------------

    def allocate(self, market_stats: dict[str, MarketStats]) -> dict[str, float]:
        """Compute optimal weights across markets.

        Args:
            market_stats: Mapping of market_name -> MarketStats with mu, sigma.

        Returns:
            Dict of market_name -> weight.  Values sum to <= 1.0; the
            remainder is implicitly allocated to cash.
        """
        if not market_stats:
            self._last_allocation = {}
            return {}

        names = list(market_stats.keys())

        # Single-market shortcut: give it max_weight directly
        if len(names) == 1:
            weights = {names[0]: self._max_weight}
            self._last_allocation = dict(weights)
            logger.info("Meta-allocator (1 market): %s", weights)
            return weights

        # Multi-market: compute raw CRRA weights
        # w_i* = (mu_i / sigma_i^2) / (1 - gamma)
        risk_aversion_factor = 1.0 - self._gamma
        raw: dict[str, float] = {}
        for name in names:
            stats = market_stats[name]
            raw[name] = (stats.mu / (stats.sigma ** 2)) / risk_aversion_factor

        # Negative raw weights (negative mu) are floored to zero
        for name in names:
            raw[name] = max(raw[name], 0.0)

        total_raw = sum(raw.values())

        if total_raw <= 0:
            # All markets have non-positive expected return; equal-weight fallback
            equal_w = min(self._min_weight, 1.0 / len(names))
            weights = {n: equal_w for n in names}
            self._last_allocation = dict(weights)
            logger.info("Meta-allocator (all mu<=0, fallback): %s", weights)
            return weights

        # Normalise so raw weights sum to (1 - min_cash_reserve)
        max_invest = 1.0 - 0.0  # allow up to 100% before clamping
        weights: dict[str, float] = {}
        for name in names:
            weights[name] = (raw[name] / total_raw) * max_invest

        # Clamp to [min_weight, max_weight]
        weights = self._clamp_weights(weights)

        self._last_allocation = dict(weights)
        logger.info("Meta-allocator weights: %s", weights)
        return weights

    def _clamp_weights(self, weights: dict[str, float]) -> dict[str, float]:
        """Clamp each weight to [min_weight, max_weight] and re-normalise.

        After clamping, if total > 1.0 the unclamped weights are scaled down.
        Iterates until stable (max 10 rounds).
        """
        names = list(weights.keys())

        for _ in range(10):
            changed = False
            for name in names:
                w = weights[name]
                if w < self._min_weight:
                    weights[name] = self._min_weight
                    changed = True
                elif w > self._max_weight:
                    weights[name] = self._max_weight
                    changed = True

            total = sum(weights.values())
            if total > 1.0:
                # Scale down proportionally (only unclamped ones if possible)
                unclamped = [
                    n for n in names
                    if self._min_weight < weights[n] < self._max_weight
                ]
                if not unclamped:
                    # All clamped — uniform scale
                    factor = 1.0 / total
                    weights = {n: weights[n] * factor for n in names}
                    break
                unclamped_total = sum(weights[n] for n in unclamped)
                clamped_total = total - unclamped_total
                target_unclamped = 1.0 - clamped_total
                if target_unclamped > 0 and unclamped_total > 0:
                    factor = target_unclamped / unclamped_total
                    for n in unclamped:
                        weights[n] = weights[n] * factor
                    changed = True
                else:
                    factor = 1.0 / total
                    weights = {n: weights[n] * factor for n in names}
                    break

            if not changed:
                break

        # Final safety: ensure sum <= 1.0
        total = sum(weights.values())
        if total > 1.0 + 1e-9:
            factor = 1.0 / total
            weights = {n: weights[n] * factor for n in names}

        # Round to avoid floating-point noise
        weights = {n: round(w, 6) for n, w in weights.items()}
        return weights
