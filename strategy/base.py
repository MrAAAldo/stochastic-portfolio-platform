"""Abstract base class for all strategies.

Every strategy must implement generate_signals() which produces
a TargetAllocation from current market data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import pandas as pd

from ..core.models import TargetAllocation


class Strategy(ABC):
    """Base strategy interface.

    Subclasses implement:
    - generate_signals(): Produce target allocation from data
    - estimate_parameters(): Fit model parameters from historical data (optional)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Strategy name."""
        ...

    @abstractmethod
    def generate_signals(
        self,
        prices: dict[str, pd.DataFrame],
        current_date: pd.Timestamp | None = None,
        **kwargs: Any,
    ) -> TargetAllocation:
        """Generate target allocation from market data.

        Args:
            prices: Dict of symbol -> OHLCV DataFrame (with history up to current_date)
            current_date: The date we're generating signals for
            **kwargs: Additional data (rates, features, etc.)

        Returns:
            TargetAllocation with desired portfolio weights
        """
        ...

    def estimate_parameters(
        self,
        prices: dict[str, pd.DataFrame],
        rates: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        """Estimate model parameters from historical data.

        Override this for strategies that need parameter calibration.
        Default: no-op, returns empty dict.
        """
        return {}
