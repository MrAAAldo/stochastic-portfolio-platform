"""Unified market data service.

Single entry point for fetching data from any provider.
Handles caching and provider fallback.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd

from .providers.base import DataProvider
from .providers.yahoo import YahooProvider
from .providers.fred import FREDProvider
from .providers.alpha_vantage import AlphaVantageProvider
from .providers.finnhub import FinnhubProvider

logger = logging.getLogger(__name__)


class MarketDataService:
    """Unified interface for fetching market data.

    Manages multiple providers with caching and fallback.

    Usage:
        mds = MarketDataService()
        df = mds.fetch("SPY", start="2020-01-01")
        rates = mds.fetch_rates(start="2020-01-01")
    """

    def __init__(
        self,
        cache_dir: str | Path = "data/cache",
        providers: list[DataProvider] | None = None,
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        if providers is None:
            self._providers: list[DataProvider] = [
                YahooProvider(),
                AlphaVantageProvider(),
                FinnhubProvider(),
                FREDProvider(),
            ]
        else:
            self._providers = providers

    def add_provider(self, provider: DataProvider) -> None:
        self._providers.append(provider)

    def fetch(
        self,
        symbol: str,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch OHLCV data for a symbol.

        Tries cache first, then iterates through providers.
        """
        if use_cache:
            cached = self._read_cache(symbol, start, end)
            if cached is not None:
                return cached

        for provider in self._providers:
            if not provider.is_available:
                continue
            try:
                df = provider.fetch_ohlcv(symbol, start, end)
                if not df.empty:
                    if use_cache:
                        self._write_cache(symbol, df)
                    return df
            except Exception:
                logger.exception("Error fetching %s from %s", symbol, provider.name)

        logger.error("No provider could fetch data for %s", symbol)
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    def fetch_multiple(
        self,
        symbols: list[str],
        start: str | date = "2020-01-01",
        end: str | date | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV data for multiple symbols."""
        return {sym: self.fetch(sym, start, end) for sym in symbols}

    def fetch_rates(
        self,
        start: str | date = "2020-01-01",
        end: str | date | None = None,
        source: str = "yahoo",
    ) -> pd.Series:
        """Fetch interest rate data.

        Args:
            source: "yahoo" uses ^TNX, "fred" uses DGS10
        """
        for provider in self._providers:
            if not provider.is_available:
                continue
            if hasattr(provider, "fetch_interest_rate"):
                try:
                    return provider.fetch_interest_rate(start=start, end=end)
                except Exception:
                    logger.exception("Error fetching rates from %s", provider.name)

        logger.error("No provider could fetch interest rate data")
        return pd.Series(
            dtype=float,
            index=pd.DatetimeIndex([], name="Date"),
            name="rate",
        )

    def _cache_path(self, symbol: str) -> Path:
        safe_symbol = symbol.replace("/", "_").replace("^", "_")
        return self._cache_dir / f"{safe_symbol}.parquet"

    def _read_cache(
        self,
        symbol: str,
        start: str | date,
        end: str | date | None,
    ) -> Optional[pd.DataFrame]:
        path = self._cache_path(symbol)
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
            # Filter to requested date range
            start_str = str(start)
            df = df[df.index >= start_str]
            if end:
                df = df[df.index <= str(end)]
            if not df.empty:
                logger.debug("Cache hit for %s (%d rows)", symbol, len(df))
                return df
        except Exception:
            logger.debug("Cache read failed for %s", symbol)
        return None

    def _write_cache(self, symbol: str, df: pd.DataFrame) -> None:
        path = self._cache_path(symbol)
        try:
            df.to_parquet(path)
            logger.debug("Cached %d rows for %s", len(df), symbol)
        except Exception:
            logger.debug("Cache write failed for %s (parquet may not be installed)", symbol)
