"""Tests for the OANDA data provider (mocked, no API key needed)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


def _mock_candles_response(n_days: int = 30) -> dict:
    """Create a mock OANDA InstrumentsCandles response."""
    candles = []
    base_price = 1.1000
    for i in range(n_days):
        dt = pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)
        price = base_price + i * 0.001
        candles.append(
            {
                "time": dt.isoformat() + "Z",
                "mid": {
                    "o": f"{price - 0.0005:.5f}",
                    "h": f"{price + 0.0010:.5f}",
                    "l": f"{price - 0.0010:.5f}",
                    "c": f"{price:.5f}",
                },
                "volume": 10000 + i * 100,
                "complete": True,
            }
        )
    return {"candles": candles}


def _make_provider_with_mock_client():
    """Create an OANDAProvider with a mock client injected."""
    from spp.data.providers.oanda import OANDAProvider

    provider = OANDAProvider()
    mock_client = MagicMock()
    provider._client = mock_client
    return provider, mock_client


def _setup_mock_endpoint(response_data: dict):
    """Create a mock oanda_instruments module and endpoint."""
    import sys
    import types

    # Create a fake oanda_instruments module-level name
    mock_instruments = MagicMock()
    mock_endpoint_instance = MagicMock()
    mock_endpoint_instance.response = response_data
    mock_instruments.InstrumentsCandles.return_value = mock_endpoint_instance
    return mock_instruments


class TestOANDAProvider:

    def test_name(self):
        from spp.data.providers.oanda import OANDAProvider

        provider = OANDAProvider()
        assert provider.name == "oanda"

    def test_is_available_without_sdk(self):
        from spp.data.providers.oanda import OANDAProvider, _HAS_OANDA

        provider = OANDAProvider()
        assert provider.is_available == _HAS_OANDA

    def test_fetch_ohlcv_no_client(self):
        """Without a client, fetch_ohlcv returns an empty DataFrame."""
        from spp.data.providers.oanda import OANDAProvider

        provider = OANDAProvider()
        provider._client = None
        df = provider.fetch_ohlcv("EUR_USD", start="2024-01-01")
        assert df.empty
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]

    def test_fetch_ohlcv_empty_candles(self):
        """Empty candles response returns empty DataFrame."""
        provider, mock_client = _make_provider_with_mock_client()
        mock_instruments = _setup_mock_endpoint({"candles": []})

        with patch.dict(
            "spp.data.providers.oanda.__dict__",
            {"oanda_instruments": mock_instruments},
            clear=False,
        ):
            df = provider.fetch_ohlcv("EUR_USD", start="2024-01-01")

        assert df.empty
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]

    def test_fetch_ohlcv_mock(self):
        """Full mock: verify DataFrame structure from candle data."""
        provider, mock_client = _make_provider_with_mock_client()
        response = _mock_candles_response(30)
        mock_instruments = _setup_mock_endpoint(response)

        with patch.dict(
            "spp.data.providers.oanda.__dict__",
            {"oanda_instruments": mock_instruments},
            clear=False,
        ):
            df = provider.fetch_ohlcv("EUR_USD", start="2024-01-01")

        assert not df.empty
        assert len(df) == 30
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert isinstance(df.index, pd.DatetimeIndex)
        assert df["Open"].dtype == float
        assert df["Close"].dtype == float

    def test_fetch_ohlcv_skips_incomplete_candles(self):
        """Incomplete candles should be excluded."""
        provider, mock_client = _make_provider_with_mock_client()
        response = _mock_candles_response(5)
        response["candles"][-1]["complete"] = False
        mock_instruments = _setup_mock_endpoint(response)

        with patch.dict(
            "spp.data.providers.oanda.__dict__",
            {"oanda_instruments": mock_instruments},
            clear=False,
        ):
            df = provider.fetch_ohlcv("EUR_USD", start="2024-01-01")

        assert len(df) == 4

    def test_fetch_ohlcv_with_end_date(self):
        """When end date is provided, fetch still works."""
        provider, mock_client = _make_provider_with_mock_client()
        response = _mock_candles_response(10)
        mock_instruments = _setup_mock_endpoint(response)

        with patch.dict(
            "spp.data.providers.oanda.__dict__",
            {"oanda_instruments": mock_instruments},
            clear=False,
        ):
            df = provider.fetch_ohlcv(
                "EUR_USD", start="2024-01-01", end="2024-02-01"
            )

        assert not df.empty

    def test_fetch_ohlcv_exception_returns_empty(self):
        """API exceptions should be caught and return empty DataFrame."""
        provider, mock_client = _make_provider_with_mock_client()
        mock_client.request.side_effect = RuntimeError("API error")
        mock_instruments = _setup_mock_endpoint({})

        with patch.dict(
            "spp.data.providers.oanda.__dict__",
            {"oanda_instruments": mock_instruments},
            clear=False,
        ):
            df = provider.fetch_ohlcv("EUR_USD", start="2024-01-01")

        assert df.empty
