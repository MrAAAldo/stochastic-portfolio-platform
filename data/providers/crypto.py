"""Crypto data provider via CCXT.

Provides unified access to Binance, Coinbase, Kraken, and other exchanges.
Requires: pip install ccxt
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Optional

import pandas as pd

from .base import DataProvider

logger = logging.getLogger(__name__)


class CryptoProvider(DataProvider):
    """Cryptocurrency data provider using CCXT."""

    def __init__(self, exchange: str = "binance") -> None:
        self._exchange_name = exchange
        try:
            import ccxt  # noqa: F401
            self._available = True
        except ImportError:
            self._available = False
            logger.warning("ccxt not installed. Crypto provider unavailable.")

    @property
    def name(self) -> str:
        return f"crypto:{self._exchange_name}"

    @property
    def is_available(self) -> bool:
        return self._available

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
        timeframe: str = "1d",
    ) -> pd.DataFrame:
        """Fetch OHLCV data from a crypto exchange.

        Args:
            symbol: Trading pair (e.g., "BTC/USDT", "ETH/USDT")
            start: Start date
            end: End date (None for latest)
            timeframe: Candle timeframe ("1d", "1h", etc.)
        """
        if not self._available:
            raise RuntimeError("ccxt is not installed")

        import ccxt

        exchange_class = getattr(ccxt, self._exchange_name)
        exchange = exchange_class({"enableRateLimit": True})

        # Convert start to milliseconds
        if isinstance(start, str):
            since = int(datetime.strptime(start, "%Y-%m-%d").timestamp() * 1000)
        else:
            since = int(datetime.combine(start, datetime.min.time()).timestamp() * 1000)

        all_data = []
        while True:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
            if not ohlcv:
                break
            all_data.extend(ohlcv)
            since = ohlcv[-1][0] + 1  # Next candle after last

            if end:
                end_ts = (
                    datetime.strptime(str(end), "%Y-%m-%d").timestamp() * 1000
                    if isinstance(end, str)
                    else datetime.combine(end, datetime.min.time()).timestamp() * 1000
                )
                if since > end_ts:
                    break

            if len(ohlcv) < 1000:
                break

        if not all_data:
            logger.warning("No data returned for %s", symbol)
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        df = pd.DataFrame(all_data, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"])
        df["Date"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("Date", inplace=True)
        df.drop("timestamp", axis=1, inplace=True)

        if end:
            df = df[:str(end)]

        logger.info("Fetched %d rows for %s from %s", len(df), symbol, self._exchange_name)
        return df
