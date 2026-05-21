"""Binance data provider for crypto OHLCV and funding rates.

Fetches daily OHLCV from Binance spot and funding rate history
from Binance Futures.  Works with or without the python-binance SDK
(falls back to public REST endpoints via requests).

Authentication:
    Set BINANCE_API_KEY and BINANCE_SECRET_KEY environment variables,
    or pass them directly to the constructor.  Public endpoints
    (OHLCV, funding rates) work without credentials.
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

_HAS_BINANCE = False
try:
    from binance.client import Client as BinanceClient

    _HAS_BINANCE = True
except ImportError:
    pass


class BinanceProvider(DataProvider):
    """Fetch crypto OHLCV and funding rates from Binance.

    Works with or without API key (public endpoints for OHLCV).
    Funding rates require no auth.
    """

    def __init__(
        self,
        api_key: str = "",
        secret_key: str = "",
    ) -> None:
        self._api_key = api_key or os.environ.get("BINANCE_API_KEY", "")
        self._secret_key = secret_key or os.environ.get("BINANCE_SECRET_KEY", "")
        self._client = None

        if _HAS_BINANCE:
            try:
                self._client = BinanceClient(self._api_key, self._secret_key)
            except Exception:
                logger.warning("Failed to initialize Binance client")

    # ------------------------------------------------------------------
    # DataProvider interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "binance"

    @property
    def is_available(self) -> bool:
        return _HAS_BINANCE

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV from Binance.  Symbol format: BTCUSDT, ETHUSDT."""
        if self._client is not None:
            return self._fetch_ohlcv_sdk(symbol, start, end)
        return self._fetch_ohlcv_rest(symbol, start, end)

    # ------------------------------------------------------------------
    # SDK path (python-binance installed)
    # ------------------------------------------------------------------

    def _fetch_ohlcv_sdk(
        self,
        symbol: str,
        start: str | date,
        end: str | date | None,
    ) -> pd.DataFrame:
        try:
            start_str = str(start)
            end_str = str(end) if end else None
            klines = self._client.get_historical_klines(
                symbol.upper(),
                BinanceClient.KLINE_INTERVAL_1DAY,
                start_str,
                end_str,
            )
            return self._klines_to_dataframe(klines)
        except Exception as e:
            logger.error("Binance SDK OHLCV fetch failed for %s: %s", symbol, e)
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # REST fallback (no SDK)
    # ------------------------------------------------------------------

    def _fetch_ohlcv_rest(
        self,
        symbol: str,
        start: str | date,
        end: str | date | None,
    ) -> pd.DataFrame:
        """Fallback using requests for public Binance API."""
        try:
            url = "https://api.binance.com/api/v3/klines"
            start_ts = int(pd.Timestamp(str(start)).timestamp() * 1000)
            params: dict = {
                "symbol": symbol.upper(),
                "interval": "1d",
                "startTime": start_ts,
                "limit": 1000,
            }
            if end:
                params["endTime"] = int(pd.Timestamp(str(end)).timestamp() * 1000)

            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            klines = resp.json()
            return self._klines_to_dataframe(klines)
        except Exception as e:
            logger.error("Binance REST fallback failed for %s: %s", symbol, e)
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Funding rates (Binance Futures public endpoint)
    # ------------------------------------------------------------------

    def fetch_funding_rates(
        self,
        symbol: str = "BTCUSDT",
        limit: int = 100,
    ) -> pd.DataFrame:
        """Fetch funding rate history for a futures symbol.

        Returns:
            DataFrame with column ``fundingRate`` and DatetimeIndex.
        """
        try:
            url = "https://fapi.binance.com/fapi/v1/fundingRate"
            params = {"symbol": symbol.upper(), "limit": limit}
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                return pd.DataFrame()

            df = pd.DataFrame(data)
            df["fundingRate"] = df["fundingRate"].astype(float)
            df["fundingTime"] = pd.to_datetime(df["fundingTime"], unit="ms")
            df = df.set_index("fundingTime")
            df.index.name = "Date"
            return df[["fundingRate"]]
        except Exception as e:
            logger.error("Binance funding rate fetch failed: %s", e)
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _klines_to_dataframe(klines: list) -> pd.DataFrame:
        """Convert Binance kline rows to a standard OHLCV DataFrame."""
        if not klines:
            return pd.DataFrame()

        df = pd.DataFrame(
            klines,
            columns=[
                "Open time",
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
                "Close time",
                "Quote volume",
                "Trades",
                "Taker buy base",
                "Taker buy quote",
                "Ignore",
            ],
        )
        for col in ("Open", "High", "Low", "Close", "Volume"):
            df[col] = df[col].astype(float)
        df.index = pd.to_datetime(df["Open time"], unit="ms")
        df.index.name = "Date"
        return df[["Open", "High", "Low", "Close", "Volume"]]
