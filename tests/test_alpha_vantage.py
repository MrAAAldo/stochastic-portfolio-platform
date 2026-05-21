"""Tests for the Alpha Vantage data provider (mocked, no API key needed)."""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

from spp.data.providers.alpha_vantage import AlphaVantageProvider


def _mock_av_response(n_days: int = 50) -> dict:
    """Create a mock Alpha Vantage API response."""
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    time_series = {}
    for d in dates:
        date_str = d.strftime("%Y-%m-%d")
        price = 100 + np.random.randn() * 2
        time_series[date_str] = {
            "1. open": f"{price - 0.5:.4f}",
            "2. high": f"{price + 1.0:.4f}",
            "3. low": f"{price - 1.0:.4f}",
            "4. close": f"{price:.4f}",
            "5. volume": str(np.random.randint(1_000_000, 10_000_000)),
        }
    return {"Time Series (Daily)": time_series}


class TestAlphaVantageProvider:

    def test_name(self):
        provider = AlphaVantageProvider(api_key=None)
        assert provider.name == "alpha_vantage"

    def test_not_available_without_key(self):
        provider = AlphaVantageProvider(api_key=None)
        assert provider.is_available is False

    def test_available_with_key(self):
        provider = AlphaVantageProvider(api_key="test_key")
        assert provider.is_available is True

    def test_fetch_raises_without_key(self):
        provider = AlphaVantageProvider(api_key=None)
        with pytest.raises(RuntimeError, match="ALPHA_VANTAGE_API_KEY"):
            provider.fetch_ohlcv("SPY")

    @patch("spp.data.providers.alpha_vantage.requests")
    def test_fetch_ohlcv_success(self, mock_requests):
        mock_response = MagicMock()
        mock_response.json.return_value = _mock_av_response(50)
        mock_response.raise_for_status = MagicMock()
        mock_requests.get.return_value = mock_response

        provider = AlphaVantageProvider(api_key="test_key")
        df = provider.fetch_ohlcv("SPY", start="2024-01-01")

        assert not df.empty
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert isinstance(df.index, pd.DatetimeIndex)
        # Verify sorted ascending
        assert (df.index == df.index.sort_values()).all()

    @patch("spp.data.providers.alpha_vantage.requests")
    def test_fetch_ohlcv_rate_limited(self, mock_requests):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "Note": "Thank you for using Alpha Vantage! Our standard API call frequency is 25 calls per day."
        }
        mock_response.raise_for_status = MagicMock()
        mock_requests.get.return_value = mock_response

        provider = AlphaVantageProvider(api_key="test_key")
        df = provider.fetch_ohlcv("SPY")

        assert df.empty

    @patch("spp.data.providers.alpha_vantage.requests")
    def test_fetch_ohlcv_error_message(self, mock_requests):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "Error Message": "Invalid API call"
        }
        mock_response.raise_for_status = MagicMock()
        mock_requests.get.return_value = mock_response

        provider = AlphaVantageProvider(api_key="test_key")
        df = provider.fetch_ohlcv("INVALID")

        assert df.empty

    @patch("spp.data.providers.alpha_vantage.requests")
    def test_fetch_ohlcv_date_filtering(self, mock_requests):
        mock_response = MagicMock()
        mock_response.json.return_value = _mock_av_response(100)
        mock_response.raise_for_status = MagicMock()
        mock_requests.get.return_value = mock_response

        provider = AlphaVantageProvider(api_key="test_key")
        df = provider.fetch_ohlcv("SPY", start="2024-02-01", end="2024-03-01")

        if not df.empty:
            assert df.index.min() >= pd.Timestamp("2024-02-01")
            assert df.index.max() <= pd.Timestamp("2024-03-01")

    @patch("spp.data.providers.alpha_vantage.requests")
    def test_fetch_ohlcv_empty_time_series(self, mock_requests):
        mock_response = MagicMock()
        mock_response.json.return_value = {}
        mock_response.raise_for_status = MagicMock()
        mock_requests.get.return_value = mock_response

        provider = AlphaVantageProvider(api_key="test_key")
        df = provider.fetch_ohlcv("SPY")

        assert df.empty
