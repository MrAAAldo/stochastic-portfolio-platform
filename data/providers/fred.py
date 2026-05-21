"""FRED (Federal Reserve Economic Data) provider.

Fetches interest rates, CPI, GDP and other macro data from the FRED API.
Requires: pip install fredapi
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import pandas as pd

from .base import DataProvider

logger = logging.getLogger(__name__)

# Common FRED series IDs
FRED_SERIES = {
    "fed_funds": "DFF",
    "fed_funds_target": "DFEDTARU",
    "treasury_3m": "DTB3",
    "treasury_1y": "DGS1",
    "treasury_2y": "DGS2",
    "treasury_5y": "DGS5",
    "treasury_10y": "DGS10",
    "treasury_30y": "DGS30",
    "cpi": "CPIAUCSL",
    "gdp": "GDP",
    "unemployment": "UNRATE",
    "vix": "VIXCLS",
}


class FREDProvider(DataProvider):
    """FRED API data provider for macro/rate data.

    Requires FRED_API_KEY environment variable or passed directly.
    Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        import os

        self._api_key = api_key or os.environ.get("FRED_API_KEY")
        try:
            from fredapi import Fred  # noqa: F401
            self._available = self._api_key is not None
        except ImportError:
            self._available = False
            logger.warning("fredapi not installed. FRED provider unavailable.")

    @property
    def name(self) -> str:
        return "fred"

    @property
    def is_available(self) -> bool:
        return self._available

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """FRED doesn't have OHLCV, returns Close only."""
        series = self.fetch_series(symbol, start, end)
        df = pd.DataFrame({"Close": series})
        df["Open"] = df["High"] = df["Low"] = df["Close"]
        df["Volume"] = 0
        return df[["Open", "High", "Low", "Close", "Volume"]]

    def fetch_series(
        self,
        series_id: str,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
    ) -> pd.Series:
        """Fetch a FRED series by ID.

        Args:
            series_id: FRED series ID (e.g., "DGS10") or alias (e.g., "treasury_10y")
        """
        if not self._available:
            msg = "FRED provider unavailable."
            if self._api_key is None:
                msg += " Set FRED_API_KEY env var (free at fred.stlouisfed.org)."
            else:
                msg += " Install fredapi: pip install fredapi"
            raise RuntimeError(msg)

        from fredapi import Fred

        # Resolve aliases
        resolved_id = FRED_SERIES.get(series_id, series_id)

        fred = Fred(api_key=self._api_key)
        data = fred.get_series(
            resolved_id,
            observation_start=str(start),
            observation_end=str(end) if end else None,
        )
        # Fill gaps: bfill for leading NaNs, ffill for weekends/holidays
        data = data.bfill().ffill().dropna()
        data.name = resolved_id
        data.index.name = "Date"

        logger.info("Fetched %d obs for %s from FRED", len(data), resolved_id)
        return data

    def fetch_interest_rate(
        self,
        series_id: str = "treasury_10y",
        start: str | date = "2020-01-01",
        end: str | date | None = None,
    ) -> pd.Series:
        """Fetch interest rate data in decimal form."""
        data = self.fetch_series(series_id, start, end)
        return data / 100.0  # FRED reports in percentage
