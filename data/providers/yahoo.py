"""Yahoo Finance data provider.

Wraps yfinance for OHLCV and interest rate data.
Also bridges to the thesis YahooFinanceDataLoader for compatibility.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import pandas as pd

from .base import DataProvider

logger = logging.getLogger(__name__)


class YahooProvider(DataProvider):
    """Yahoo Finance data provider using yfinance."""

    def __init__(self) -> None:
        try:
            import yfinance  # noqa: F401
            self._available = True
        except ImportError:
            self._available = False
            logger.warning("yfinance not installed. Yahoo provider unavailable.")

    @property
    def name(self) -> str:
        return "yahoo"

    @property
    def is_available(self) -> bool:
        return self._available

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Fetch OHLCV data from Yahoo Finance.

        Returns DataFrame with columns: Open, High, Low, Close, Volume
        """
        if not self._available:
            raise RuntimeError("yfinance is not installed")

        import yfinance as yf

        ticker = yf.Ticker(symbol)
        df = ticker.history(start=str(start), end=str(end) if end else None)

        if df.empty:
            logger.warning("No data returned for %s", symbol)
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        # Standardize columns
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index.name = "Date"
        df.index = df.index.tz_localize(None)  # Remove timezone info

        logger.info("Fetched %d rows for %s from Yahoo", len(df), symbol)
        return df

    def fetch_interest_rate(
        self,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
        ticker: str = "^TNX",
    ) -> pd.Series:
        """Fetch interest rate data (10Y Treasury by default).

        Returns Series with rate values (decimal, not percentage).
        """
        df = self.fetch_ohlcv(ticker, start, end)
        if df.empty:
            return pd.Series(
                dtype=float,
                index=pd.DatetimeIndex([], name="Date"),
                name="rate",
            )
        rates = df["Close"] / 100.0  # Convert from percentage
        rates.name = "rate"
        return rates
