"""Base interface for all data providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import pandas as pd


class DataProvider(ABC):
    """Abstract base for market data providers.

    All providers return DataFrames with a DatetimeIndex and standard columns.
    """

    @abstractmethod
    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date,
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Fetch OHLCV price data.

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume
            Index: DatetimeIndex
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name for logging."""
        ...

    @property
    def is_available(self) -> bool:
        """Check if the provider's dependencies are installed."""
        return True
