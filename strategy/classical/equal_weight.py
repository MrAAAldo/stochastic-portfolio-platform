"""Equal-weight (1/N) benchmark strategy.

The simplest diversification strategy — allocates equally across all assets.
Surprisingly hard to beat in practice (DeMiguel et al., 2009).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ...core.models import TargetAllocation
from ..base import Strategy


class EqualWeightStrategy(Strategy):
    """1/N equal-weight strategy."""

    @property
    def name(self) -> str:
        return "equal_weight"

    def generate_signals(
        self,
        prices: dict[str, pd.DataFrame],
        current_date: pd.Timestamp | None = None,
        **kwargs: Any,
    ) -> TargetAllocation:
        symbols = [s for s, df in prices.items() if not df.empty]
        n = len(symbols)
        if n == 0:
            return TargetAllocation(strategy_name=self.name)

        w = 1.0 / n
        return TargetAllocation(
            weights={s: w for s in symbols},
            strategy_name=self.name,
        )
