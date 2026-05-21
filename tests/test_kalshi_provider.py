"""Tests for the Kalshi prediction market data provider (mocked, no API key needed)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from spp.data.providers.kalshi import KalshiProvider


def _mock_history_response(n_entries: int = 10) -> dict:
    """Create a mock Kalshi market history API response."""
    start_ts = int(pd.Timestamp("2024-06-01").timestamp())
    history = []
    for i in range(n_entries):
        history.append(
            {
                "ts": start_ts + i * 3600,  # hourly entries
                "yes_price": 55 + i,  # cents
                "volume": 100 + i * 10,
            }
        )
    return {"history": history}


def _mock_markets_response(n_markets: int = 3) -> dict:
    """Create a mock Kalshi markets search API response."""
    markets = []
    for i in range(n_markets):
        markets.append(
            {
                "ticker": f"KXTEST-{i:02d}",
                "title": f"Test Market {i}",
                "yes_bid": 45 + i * 5,  # cents
                "no_bid": 55 - i * 5,  # cents
                "volume": 1000 + i * 500,
                "status": "open",
                "category": "economics",
            }
        )
    return {"markets": markets}


class TestKalshiProvider:

    def test_name(self):
        provider = KalshiProvider()
        assert provider.name == "kalshi"

    def test_is_available(self):
        provider = KalshiProvider()
        assert provider.is_available is True

    @patch("spp.data.providers.kalshi.requests")
    def test_fetch_ohlcv_mock(self, mock_requests):
        """Verify fetch_ohlcv returns a properly structured DataFrame."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = _mock_history_response(24)
        mock_requests.get.return_value = mock_response

        provider = KalshiProvider()
        df = provider.fetch_ohlcv("KXINX-25MAR28-B4850", start="2024-06-01")

        assert not df.empty
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert isinstance(df.index, pd.DatetimeIndex)
        # All prices should be in 0-1 range (cents converted to dollars)
        assert (df["Close"] < 1.0).all()
        assert (df["Close"] > 0.0).all()

    @patch("spp.data.providers.kalshi.requests")
    def test_fetch_ohlcv_empty(self, mock_requests):
        """Empty history should return empty DataFrame."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"history": []}
        mock_requests.get.return_value = mock_response

        provider = KalshiProvider()
        df = provider.fetch_ohlcv("KXNONE", start="2024-01-01")

        assert df.empty

    @patch("spp.data.providers.kalshi.requests")
    def test_fetch_ohlcv_api_error(self, mock_requests):
        """Non-200 status should return empty DataFrame."""
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_requests.get.return_value = mock_response

        provider = KalshiProvider()
        df = provider.fetch_ohlcv("KXBAD", start="2024-01-01")

        assert df.empty

    @patch("spp.data.providers.kalshi.requests")
    def test_fetch_ohlcv_resamples_to_daily(self, mock_requests):
        """Multiple intraday entries should be resampled to daily OHLCV."""
        # Create 48 hourly entries spanning 2 days
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = _mock_history_response(48)
        mock_requests.get.return_value = mock_response

        provider = KalshiProvider()
        df = provider.fetch_ohlcv("KXTEST", start="2024-06-01")

        assert not df.empty
        # Should have at most a few daily rows (not 48 hourly ones)
        assert len(df) <= 3

    @patch("spp.data.providers.kalshi.requests")
    def test_fetch_markets_mock(self, mock_requests):
        """Verify fetch_markets returns a list of market dicts."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = _mock_markets_response(3)
        mock_requests.get.return_value = mock_response

        provider = KalshiProvider()
        markets = provider.fetch_markets(query="KXTEST")

        assert isinstance(markets, list)
        assert len(markets) == 3
        for m in markets:
            assert "ticker" in m
            assert "title" in m
            assert "yes_price" in m
            assert "no_price" in m
            assert "volume" in m
            assert "status" in m
        # Verify price conversion from cents to dollars
        assert markets[0]["yes_price"] == pytest.approx(0.45)

    @patch("spp.data.providers.kalshi.requests")
    def test_fetch_markets_empty(self, mock_requests):
        """Empty response should return empty list."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"markets": []}
        mock_requests.get.return_value = mock_response

        provider = KalshiProvider()
        markets = provider.fetch_markets()

        assert markets == []

    @patch("spp.data.providers.kalshi.requests")
    def test_fetch_markets_api_error(self, mock_requests):
        """Non-200 status should return empty list."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_requests.get.return_value = mock_response

        provider = KalshiProvider()
        markets = provider.fetch_markets()

        assert markets == []

    @patch("spp.data.providers.kalshi.requests")
    def test_fetch_markets_exception(self, mock_requests):
        """Network errors should return empty list."""
        mock_requests.get.side_effect = ConnectionError("Network error")

        provider = KalshiProvider()
        markets = provider.fetch_markets()

        assert markets == []

    def test_demo_url(self):
        provider = KalshiProvider(demo=True)
        assert "demo" in provider._base_url

    def test_live_url(self):
        provider = KalshiProvider(demo=False)
        assert "trading-api.kalshi.com" in provider._base_url
