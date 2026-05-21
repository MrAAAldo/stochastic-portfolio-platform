"""Rebalancing logic — threshold-based and calendar-based.

Decides WHEN to rebalance, not HOW (that's the Allocator's job).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, UTC

from ..core.models import Portfolio, TargetAllocation

logger = logging.getLogger(__name__)


class Rebalancer:
    """Determines when rebalancing should occur.

    Two triggers (OR logic — either one fires):
    - Threshold: Any position drifts more than X% from target
    - Calendar: N days since last rebalance
    """

    def __init__(
        self,
        threshold_pct: float = 0.05,
        frequency_days: int = 30,
    ) -> None:
        self._threshold = threshold_pct
        self._frequency = frequency_days
        self._last_rebalance: datetime | None = None

    def should_rebalance(
        self,
        portfolio: Portfolio,
        target: TargetAllocation,
        current_time: datetime | None = None,
    ) -> bool:
        """Check if rebalancing is needed."""
        now = current_time or datetime.now(UTC)

        # Calendar trigger
        if self._last_rebalance is not None:
            days_since = (now - self._last_rebalance).days
            if days_since >= self._frequency:
                logger.info("Calendar rebalance triggered (%d days)", days_since)
                return True
        else:
            # First time — always rebalance
            return True

        # Threshold trigger
        current_weights = portfolio.current_weights()
        for symbol, target_w in target.weights.items():
            current_w = current_weights.get(symbol, 0.0)
            drift = abs(current_w - target_w)
            if drift > self._threshold:
                logger.info(
                    "Threshold rebalance: %s drifted %.1f%% (limit: %.1f%%)",
                    symbol, drift * 100, self._threshold * 100,
                )
                return True

        return False

    def mark_rebalanced(self, time: datetime | None = None) -> None:
        """Record that a rebalance occurred."""
        self._last_rebalance = time or datetime.now(UTC)
