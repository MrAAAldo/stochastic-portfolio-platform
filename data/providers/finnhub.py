"""Finnhub data provider.

Fetches OHLCV and real-time quote data from the Finnhub API.
Requires: FINNHUB_API_KEY environment variable.
Free tier: 60 calls/minute.
"""

from __future__ import annotations

import logging
import os
from datetime import date
from typing import Any, Optional

import pandas as pd
import requests

from .base import DataProvider

logger = logging.getLogger(__name__)


class FinnhubProvider(DataProvider):
    """Finnhub data provider for OHLCV and real-time quotes.

    Requires FINNHUB_API_KEY environment variable.
    Get a free key at: https://finnhub.io/register
    """

    _BASE_URL = "https://finnhub.io/api/v1"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or os.environ.get("FINNHUB_API_KEY")
        self._available = self._api_key is not None

        if not self._available:
            logger.warning(
                "FINNHUB_API_KEY not set. Finnhub provider unavailable."
            )

    @property
    def name(self) -> str:
        return "finnhub"

    @property
    def is_available(self) -> bool:
        return self._available

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV data from Finnhub."""
        if not self._available:
            raise RuntimeError(
                "Finnhub provider unavailable. "
                "Set FINNHUB_API_KEY env var (free at finnhub.io/register)."
            )

        # Convert dates to UNIX timestamps
        start_dt = pd.Timestamp(str(start))
        end_dt = pd.Timestamp(str(end)) if end else pd.Timestamp.now()
        from_ts = int(start_dt.timestamp())
        to_ts = int(end_dt.timestamp())

        params = {
            "symbol": symbol,
            "resolution": "D",
            "from": from_ts,
            "to": to_ts,
            "token": self._api_key,
        }

        response = requests.get(
            f"{self._BASE_URL}/stock/candle", params=params, timeout=30
        )
        response.raise_for_status()
        data = response.json()

        if data.get("s") == "no_data" or "t" not in data:
            logger.warning("No candle data for %s from Finnhub", symbol)
            return pd.DataFrame(
                columns=["Open", "High", "Low", "Close", "Volume"]
            )

        # Convert UNIX timestamps to DatetimeIndex
        dates = pd.to_datetime(data["t"], unit="s").normalize()

        df = pd.DataFrame(
            {
                "Open": data["o"],
                "High": data["h"],
                "Low": data["l"],
                "Close": data["c"],
                "Volume": data["v"],
            },
            index=dates,
        )
        df.index.name = "Date"
        df = df.sort_index()

        # Remove duplicate dates (keep last)
        df = df[~df.index.duplicated(keep="last")]

        logger.info("Fetched %d rows for %s from Finnhub", len(df), symbol)
        return df

    def fetch_quote(self, symbol: str) -> dict[str, Any]:
        """Fetch real-time quote for a symbol.

        Returns dict with keys: current_price, change, change_pct,
        high, low, open, previous_close, timestamp.
        """
        if not self._available:
            raise RuntimeError(
                "Finnhub provider unavailable. Set FINNHUB_API_KEY env var."
            )

        params = {"symbol": symbol, "token": self._api_key}
        response = requests.get(
            f"{self._BASE_URL}/quote", params=params, timeout=10
        )
        response.raise_for_status()
        data = response.json()

        return {
            "current_price": data.get("c", 0.0),
            "change": data.get("d", 0.0),
            "change_pct": data.get("dp", 0.0),
            "high": data.get("h", 0.0),
            "low": data.get("l", 0.0),
            "open": data.get("o", 0.0),
            "previous_close": data.get("pc", 0.0),
            "timestamp": data.get("t", 0),
        }
