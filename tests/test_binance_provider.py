"""Tests for the Binance data provider (mocked, no API key needed)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from spp.data.providers.binance import BinanceProvider


def _mock_klines_response(n_days: int = 30) -> list[list]:
    """Create a mock Binance klines response (list of lists)."""
    start_ts = int(pd.Timestamp("2024-01-01").timestamp() * 1000)
    klines = []
    close = 42_000.0
    for i in range(n_days):
        open_time = start_ts + i * 86_400_000
        close_time = open_time + 86_400_000 - 1
        close += np.random.randn() * 500
        klines.append([
            open_time,           # Open time
            f"{close - 100:.2f}",  # Open
            f"{close + 200:.2f}",  # High
            f"{close - 200:.2f}",  # Low
            f"{close:.2f}",        # Close
            f"{np.random.randint(100, 5000):.2f}",  # Volume
            close_time,          # Close time
            "0.0",               # Quote volume
            100,                 # Trades
            "0.0",               # Taker buy base
            "0.0",               # Taker buy quote
            "0",                 # Ignore
        ])
    return klines


def _mock_funding_response(n: int = 20) -> list[dict]:
    """Create a mock Binance funding rate response."""
    start_ts = int(pd.Timestamp("2024-06-01").timestamp() * 1000)
    data = []
    for i in range(n):
        data.append({
            "symbol": "BTCUSDT",
            "fundingRate": f"{0.0001 + np.random.randn() * 0.0002:.8f}",
            "fundingTime": start_ts + i * 8 * 3_600_000,
            "markPrice": "42000.00",
        })
    return data


def test_name():
    provider = BinanceProvider()
    assert provider.name == "binance"


@patch("spp.data.providers.binance._HAS_BINANCE", True)
def test_is_available_with_sdk():
    provider = BinanceProvider.__new__(BinanceProvider)
    provider._client = None
    provider._api_key = ""
    provider._secret_key = ""
    assert provider.is_available is True


def test_is_available_without_sdk():
    # Default: _HAS_BINANCE may be False if python-binance is not installed
    provider = BinanceProvider()
    # Just verify it returns a bool
    assert isinstance(provider.is_available, bool)


@patch("spp.data.providers.binance.requests")
def test_fetch_ohlcv_rest_mock(mock_requests):
    """Verify REST fallback returns correct DataFrame shape."""
    mock_response = MagicMock()
    mock_response.json.return_value = _mock_klines_response(30)
    mock_response.raise_for_status = MagicMock()
    mock_requests.get.return_value = mock_response

    provider = BinanceProvider()  # no SDK client
    df = provider.fetch_ohlcv("BTCUSDT", start="2024-01-01")

    assert not df.empty
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "Date"
    assert len(df) == 30


@patch("spp.data.providers.binance.requests")
def test_fetch_ohlcv_empty(mock_requests):
    """Empty response returns empty DataFrame."""
    mock_response = MagicMock()
    mock_response.json.return_value = []
    mock_response.raise_for_status = MagicMock()
    mock_requests.get.return_value = mock_response

    provider = BinanceProvider()
    df = provider.fetch_ohlcv("BTCUSDT", start="2024-01-01")

    assert df.empty


@patch("spp.data.providers.binance.requests")
def test_fetch_funding_rates_mock(mock_requests):
    """Verify funding rates DataFrame has correct columns."""
    mock_response = MagicMock()
    mock_response.json.return_value = _mock_funding_response(20)
    mock_response.raise_for_status = MagicMock()
    mock_requests.get.return_value = mock_response

    provider = BinanceProvider()
    df = provider.fetch_funding_rates("BTCUSDT", limit=20)

    assert not df.empty
    assert "fundingRate" in df.columns
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "Date"
    assert len(df) == 20


@patch("spp.data.providers.binance.requests")
def test_fetch_funding_rates_empty(mock_requests):
    """Empty funding response returns empty DataFrame."""
    mock_response = MagicMock()
    mock_response.json.return_value = []
    mock_response.raise_for_status = MagicMock()
    mock_requests.get.return_value = mock_response

    provider = BinanceProvider()
    df = provider.fetch_funding_rates("BTCUSDT")

    assert df.empty


@patch("spp.data.providers.binance.requests")
def test_fetch_ohlcv_with_end_date(mock_requests):
    """Verify end date is passed as endTime parameter."""
    mock_response = MagicMock()
    mock_response.json.return_value = _mock_klines_response(10)
    mock_response.raise_for_status = MagicMock()
    mock_requests.get.return_value = mock_response

    provider = BinanceProvider()
    df = provider.fetch_ohlcv("ETHUSDT", start="2024-01-01", end="2024-02-01")

    assert not df.empty
    # Verify requests.get was called with endTime
    call_args = mock_requests.get.call_args
    assert "endTime" in call_args[1].get("params", call_args[0][0] if not call_args[1] else {})


@patch("spp.data.providers.binance.requests")
def test_fetch_ohlcv_network_error(mock_requests):
    """Network errors return empty DataFrame (graceful degradation)."""
    mock_requests.get.side_effect = ConnectionError("Network unreachable")

    provider = BinanceProvider()
    df = provider.fetch_ohlcv("BTCUSDT", start="2024-01-01")

    assert df.empty


@patch("spp.data.providers.binance.requests")
def test_fetch_funding_rates_network_error(mock_requests):
    """Network errors return empty DataFrame for funding rates."""
    mock_requests.get.side_effect = ConnectionError("Network unreachable")

    provider = BinanceProvider()
    df = provider.fetch_funding_rates("BTCUSDT")

    assert df.empty
