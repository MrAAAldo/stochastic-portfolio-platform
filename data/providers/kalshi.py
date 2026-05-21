"""Kalshi prediction market data provider.

Kalshi is a US-regulated prediction market (CFTC-regulated).
Uses demo API for paper trading: demo.kalshi.co

Authentication:
    Set KALSHI_EMAIL and KALSHI_PASSWORD environment variables,
    or pass them directly to the constructor.

Requires (optional): pip install kalshi-python
"""

from __future__ import annotations

import logging
import os
from datetime import date
from typing import Any

import pandas as pd
import requests

from .base import DataProvider

logger = logging.getLogger(__name__)

_HAS_KALSHI = False
try:
    import kalshi_python  # type: ignore[import-untyped]

    _HAS_KALSHI = True
except ImportError:
    pass


class KalshiProvider(DataProvider):
    """Fetch prediction market data from Kalshi.

    Kalshi is a US-regulated prediction market (CFTC-regulated).
    Uses demo API for paper trading: demo.kalshi.co
    """

    def __init__(
        self,
        email: str = "",
        password: str = "",
        demo: bool = True,
    ) -> None:
        self._email = email or os.environ.get("KALSHI_EMAIL", "")
        self._password = password or os.environ.get("KALSHI_PASSWORD", "")
        self._demo = demo
        self._client = None
        self._token = ""

        if _HAS_KALSHI and self._email and self._password:
            try:
                config = kalshi_python.Configuration()
                config.host = (
                    "https://demo-api.kalshi.co/trade-api/v2"
                    if demo
                    else "https://trading-api.kalshi.com/trade-api/v2"
                )
                self._api = kalshi_python.ApiInstance(
                    email=self._email,
                    password=self._password,
                    configuration=config,
                )
                self._client = self._api
            except Exception:
                logger.warning("Failed to initialize Kalshi client")

        # Fallback: use requests for public endpoints
        self._base_url = (
            "https://demo-api.kalshi.co/trade-api/v2"
            if demo
            else "https://trading-api.kalshi.com/trade-api/v2"
        )

    @property
    def name(self) -> str:
        return "kalshi"

    @property
    def is_available(self) -> bool:
        return True  # Can always use REST fallback

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date,
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Fetch market price history for a Kalshi event ticker.

        Kalshi doesn't have traditional OHLCV, so we construct it from
        market history snapshots.

        Args:
            symbol: Kalshi event ticker (e.g. "KXINX-25MAR28-B4850").
            start: Start date for history.
            end: End date for history (optional).

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume
            Index: DatetimeIndex
        """
        try:
            url = f"{self._base_url}/markets/{symbol}/history"
            params: dict[str, Any] = {
                "min_ts": int(pd.Timestamp(str(start)).timestamp()),
            }
            if end:
                params["max_ts"] = int(pd.Timestamp(str(end)).timestamp())

            headers: dict[str, str] = {}
            if self._token:
                headers["Authorization"] = f"Bearer {self._token}"

            resp = requests.get(url, params=params, headers=headers, timeout=30)
            if resp.status_code != 200:
                logger.warning(
                    "Kalshi API returned %d for %s", resp.status_code, symbol
                )
                return pd.DataFrame()

            data = resp.json()
            history = data.get("history", [])
            if not history:
                return pd.DataFrame()

            rows = []
            for entry in history:
                price = (
                    entry.get("yes_price", entry.get("price", 0)) / 100.0
                )  # cents to dollars
                ts_raw = entry.get("ts", entry.get("created_time", ""))
                if isinstance(ts_raw, (int, float)):
                    ts = pd.Timestamp(ts_raw, unit="s")
                else:
                    ts = pd.Timestamp(str(ts_raw))
                rows.append(
                    {
                        "Date": ts,
                        "Open": price,
                        "High": price,
                        "Low": price,
                        "Close": price,
                        "Volume": entry.get("volume", 0),
                    }
                )

            df = pd.DataFrame(rows)
            if df.empty:
                return df
            df = df.set_index("Date")
            # Resample to daily OHLCV
            daily = (
                df.resample("D")
                .agg(
                    {
                        "Open": "first",
                        "High": "max",
                        "Low": "min",
                        "Close": "last",
                        "Volume": "sum",
                    }
                )
                .dropna()
            )
            return daily
        except Exception as e:
            logger.error("Kalshi fetch failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def fetch_markets(
        self,
        query: str = "",
        status: str = "open",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Search for Kalshi markets.

        Args:
            query: Series ticker to filter by.
            status: Market status filter (open, closed, settled).
            limit: Maximum number of results.

        Returns:
            List of market dicts with ticker, title, prices, volume, etc.
        """
        try:
            url = f"{self._base_url}/markets"
            params: dict[str, Any] = {"status": status, "limit": limit}
            if query:
                params["series_ticker"] = query

            headers: dict[str, str] = {}
            if self._token:
                headers["Authorization"] = f"Bearer {self._token}"

            resp = requests.get(url, params=params, headers=headers, timeout=30)
            if resp.status_code != 200:
                return []

            data = resp.json()
            markets = data.get("markets", [])
            return [
                {
                    "ticker": m.get("ticker", ""),
                    "title": m.get("title", ""),
                    "yes_price": m.get("yes_bid", 0) / 100.0,
                    "no_price": m.get("no_bid", 0) / 100.0,
                    "volume": m.get("volume", 0),
                    "status": m.get("status", ""),
                    "category": m.get("category", ""),
                }
                for m in markets
            ]
        except Exception as e:
            logger.error("Kalshi market search failed: %s", e)
            return []
