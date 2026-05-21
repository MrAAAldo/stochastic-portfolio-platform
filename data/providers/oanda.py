"""OANDA forex data provider.

Fetches daily OHLCV candle data from the OANDA v20 REST API.
Requires: pip install oandapyV20

Authentication:
    Set OANDA_ACCOUNT_ID and OANDA_ACCESS_TOKEN environment variables,
    or pass them directly to the constructor.
"""

from __future__ import annotations

import logging
import os
from datetime import date
from typing import Optional

import pandas as pd

from .base import DataProvider

logger = logging.getLogger(__name__)

_HAS_OANDA = False
try:
    import oandapyV20
    from oandapyV20.endpoints import instruments as oanda_instruments

    _HAS_OANDA = True
except ImportError:
    pass


class OANDAProvider(DataProvider):
    """Fetch forex OHLCV from OANDA v20 API.

    Symbols use OANDA format: EUR_USD, GBP_USD, USD_JPY, etc.
    Uses the practice (demo) API endpoint by default.

    Usage:
        provider = OANDAProvider()                    # uses env vars
        provider = OANDAProvider(access_token="...")   # explicit token
        df = provider.fetch_ohlcv("EUR_USD", start="2024-01-01")
    """

    def __init__(
        self,
        account_id: str = "",
        access_token: str = "",
        practice: bool = True,
    ) -> None:
        self._account_id = account_id or os.environ.get("OANDA_ACCOUNT_ID", "")
        self._access_token = access_token or os.environ.get("OANDA_ACCESS_TOKEN", "")
        self._practice = practice
        self._client = None

        if _HAS_OANDA and self._access_token:
            try:
                env = "practice" if practice else "live"
                self._client = oandapyV20.API(
                    access_token=self._access_token,
                    environment=env,
                )
            except Exception:
                logger.warning("Failed to initialize OANDA client")
        elif not _HAS_OANDA:
            logger.warning(
                "oandapyV20 not installed. Install with: pip install oandapyV20"
            )
        elif not self._access_token:
            logger.warning(
                "OANDA_ACCESS_TOKEN not set. OANDA provider unavailable."
            )

    @property
    def name(self) -> str:
        return "oanda"

    @property
    def is_available(self) -> bool:
        return _HAS_OANDA

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Fetch forex candles from OANDA.

        Args:
            symbol: OANDA instrument name (e.g. EUR_USD, GBP_USD).
            start: Start date (inclusive).
            end: End date (inclusive). If None, fetches up to 5000 candles.

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume
            Index: DatetimeIndex
        """
        if self._client is None:
            logger.warning("OANDA client not initialized")
            return pd.DataFrame(
                columns=["Open", "High", "Low", "Close", "Volume"]
            )

        try:
            params: dict = {
                "granularity": "D",
                "from": str(start) + "T00:00:00Z",
                "count": 5000,
            }
            if end:
                params["to"] = str(end) + "T00:00:00Z"
                params.pop("count", None)

            endpoint = oanda_instruments.InstrumentsCandles(
                instrument=symbol, params=params
            )
            self._client.request(endpoint)
            candles = endpoint.response.get("candles", [])

            if not candles:
                logger.warning("No candle data for %s from OANDA", symbol)
                return pd.DataFrame(
                    columns=["Open", "High", "Low", "Close", "Volume"]
                )

            rows = []
            for c in candles:
                if not c.get("complete", True):
                    continue
                mid = c["mid"]
                rows.append(
                    {
                        "Date": pd.Timestamp(c["time"]),
                        "Open": float(mid["o"]),
                        "High": float(mid["h"]),
                        "Low": float(mid["l"]),
                        "Close": float(mid["c"]),
                        "Volume": int(c.get("volume", 0)),
                    }
                )

            if not rows:
                return pd.DataFrame(
                    columns=["Open", "High", "Low", "Close", "Volume"]
                )

            df = pd.DataFrame(rows)
            df = df.set_index("Date").sort_index()
            return df[["Open", "High", "Low", "Close", "Volume"]]

        except Exception as e:
            logger.error("OANDA fetch failed for %s: %s", symbol, e)
            return pd.DataFrame(
                columns=["Open", "High", "Low", "Close", "Volume"]
            )
