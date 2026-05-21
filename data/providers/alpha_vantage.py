"""Alpha Vantage data provider.

Fetches daily OHLCV data from the Alpha Vantage API.
Requires: ALPHA_VANTAGE_API_KEY environment variable.
Free tier: 25 requests/day.
"""

from __future__ import annotations

import logging
import os
from datetime import date
from typing import Optional

import pandas as pd
import requests

from .base import DataProvider

logger = logging.getLogger(__name__)


class AlphaVantageProvider(DataProvider):
    """Alpha Vantage data provider for daily OHLCV data.

    Requires ALPHA_VANTAGE_API_KEY environment variable.
    Get a free key at: https://www.alphavantage.co/support/#api-key
    """

    _BASE_URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or os.environ.get("ALPHA_VANTAGE_API_KEY")
        self._available = self._api_key is not None

        if not self._available:
            logger.warning(
                "ALPHA_VANTAGE_API_KEY not set. Alpha Vantage provider unavailable."
            )

    @property
    def name(self) -> str:
        return "alpha_vantage"

    @property
    def is_available(self) -> bool:
        return self._available

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV data from Alpha Vantage."""
        if not self._available:
            raise RuntimeError(
                "Alpha Vantage provider unavailable. "
                "Set ALPHA_VANTAGE_API_KEY env var "
                "(free at alphavantage.co/support/#api-key)."
            )

        params = {
            "function": "TIME_SERIES_DAILY",
            "symbol": symbol,
            "outputsize": "full",
            "apikey": self._api_key,
        }

        response = requests.get(self._BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        # Check for rate limiting or error messages
        if "Note" in data or "Information" in data:
            msg = data.get("Note") or data.get("Information", "Unknown error")
            logger.warning("Alpha Vantage API limit: %s", msg)
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        if "Error Message" in data:
            logger.error("Alpha Vantage error: %s", data["Error Message"])
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        time_series = data.get("Time Series (Daily)")
        if not time_series:
            logger.warning("No time series data for %s", symbol)
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        # Parse into DataFrame
        records = []
        for date_str, values in time_series.items():
            records.append({
                "Date": pd.Timestamp(date_str),
                "Open": float(values["1. open"]),
                "High": float(values["2. high"]),
                "Low": float(values["3. low"]),
                "Close": float(values["4. close"]),
                "Volume": int(values["5. volume"]),
            })

        df = pd.DataFrame(records)
        df = df.set_index("Date").sort_index()

        # Filter by date range
        start_str = str(start)
        df = df[df.index >= start_str]
        if end:
            df = df[df.index <= str(end)]

        logger.info("Fetched %d rows for %s from Alpha Vantage", len(df), symbol)
        return df
