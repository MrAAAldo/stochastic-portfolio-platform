"""Tests for the Finnhub data provider (mocked, no API key needed)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from spp.data.providers.finnhub import FinnhubProvider


def _mock_candle_response(n_days: int = 50) -> dict:
    """Create a mock Finnhub candle API response."""
    start_ts = int(pd.Timestamp("2024-01-01").timestamp())
    timestamps = [start_ts + i * 86400 for i in range(n_days)]
    close = (100 + np.cumsum(np.random.randn(n_days) * 0.5)).tolist()
    return {
        "o": [c - 0.5 for c in close],
        "h": [c + 1.0 for c in close],
        "l": [c - 1.0 for c in close],
        "c": close,
        "v": [int(np.random.randint(1_000_000, 10_000_000)) for _ in range(n_days)],
        "t": timestamps,
        "s": "ok",
    }


def _mock_quote_response() -> dict:
    """Create a mock Finnhub quote API response."""
    return {
        "c": 450.25,
        "d": 2.50,
        "dp": 0.56,
        "h": 452.00,
        "l": 447.10,
        "o": 448.00,
        "pc": 447.75,
        "t": 1704067200,
    }


class TestFinnhubProvider:

    def test_name(self):
        provider = FinnhubProvider(api_key=None)
        assert provider.name == "finnhub"

    def test_not_available_without_key(self):
        provider = FinnhubProvider(api_key=None)
        assert provider.is_available is False

    def test_available_with_key(self):
        provider = FinnhubProvider(api_key="test_key")
        assert provider.is_available is True

    def test_fetch_raises_without_key(self):
        provider = FinnhubProvider(api_key=None)
        with pytest.raises(RuntimeError, match="FINNHUB_API_KEY"):
            provider.fetch_ohlcv("SPY")

    @patch("spp.data.providers.finnhub.requests")
    def test_fetch_ohlcv_success(self, mock_requests):
        mock_response = MagicMock()
        mock_response.json.return_value = _mock_candle_response(50)
        mock_response.raise_for_status = MagicMock()
        mock_requests.get.return_value = mock_response

        provider = FinnhubProvider(api_key="test_key")
        df = provider.fetch_ohlcv("SPY", start="2024-01-01")

        assert not df.empty
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert isinstance(df.index, pd.DatetimeIndex)
        assert (df.index == df.index.sort_values()).all()

    @patch("spp.data.providers.finnhub.requests")
    def test_fetch_ohlcv_no_data(self, mock_requests):
        mock_response = MagicMock()
        mock_response.json.return_value = {"s": "no_data"}
        mock_response.raise_for_status = MagicMock()
        mock_requests.get.return_value = mock_response

        provider = FinnhubProvider(api_key="test_key")
        df = provider.fetch_ohlcv("INVALID")

        assert df.empty

    @patch("spp.data.providers.finnhub.requests")
    def test_fetch_quote_success(self, mock_requests):
        mock_response = MagicMock()
        mock_response.json.return_value = _mock_quote_response()
        mock_response.raise_for_status = MagicMock()
        mock_requests.get.return_value = mock_response

        provider = FinnhubProvider(api_key="test_key")
        quote = provider.fetch_quote("SPY")

        assert quote["current_price"] == 450.25
        assert quote["change"] == 2.50
        assert quote["change_pct"] == 0.56
        assert quote["previous_close"] == 447.75

    def test_fetch_quote_raises_without_key(self):
        provider = FinnhubProvider(api_key=None)
        with pytest.raises(RuntimeError):
            provider.fetch_quote("SPY")

    @patch("spp.data.providers.finnhub.requests")
    def test_fetch_ohlcv_columns(self, mock_requests):
        mock_response = MagicMock()
        mock_response.json.return_value = _mock_candle_response(10)
        mock_response.raise_for_status = MagicMock()
        mock_requests.get.return_value = mock_response

        provider = FinnhubProvider(api_key="test_key")
        df = provider.fetch_ohlcv("AAPL", start="2024-01-01")

        expected_cols = ["Open", "High", "Low", "Close", "Volume"]
        assert list(df.columns) == expected_cols
        assert df.index.name == "Date"
