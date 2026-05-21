"""Tests for the Polymarket data provider (mocked, no API needed)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from spp.data.providers.polymarket import PolymarketProvider


def _mock_price_history(n_points: int = 30) -> list[dict]:
    """Create a mock Polymarket prices-history response."""
    start_ts = int(pd.Timestamp("2024-06-01", tz="UTC").timestamp())
    history = []
    price = 0.45
    for i in range(n_points):
        price = max(0.01, min(0.99, price + (i % 3 - 1) * 0.02))
        history.append({
            "t": start_ts + i * 86400,
            "p": round(price, 4),
        })
    return history


def _mock_markets_response() -> list[dict]:
    """Create a mock Polymarket /markets response."""
    return [
        {
            "condition_id": "0xabc123",
            "question": "Will Bitcoin reach $100k by 2025?",
            "tokens": [
                {"outcome": "Yes", "price": 0.62},
                {"outcome": "No", "price": 0.38},
            ],
            "volume": 1_500_000.0,
        },
        {
            "condition_id": "0xdef456",
            "question": "US Presidential Election winner?",
            "tokens": [
                {"outcome": "Candidate A", "price": 0.55},
                {"outcome": "Candidate B", "price": 0.45},
            ],
            "volume": 5_200_000.0,
        },
    ]


def test_name():
    provider = PolymarketProvider()
    assert provider.name == "polymarket"


def test_is_available():
    provider = PolymarketProvider()
    result = provider.is_available
    assert isinstance(result, bool)
    assert result is True


@patch("spp.data.providers.polymarket.requests.Session")
def test_fetch_ohlcv_mock(mock_session_cls):
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"history": _mock_price_history(30)}
    mock_resp.raise_for_status = MagicMock()

    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp
    mock_session_cls.return_value = mock_session

    provider = PolymarketProvider()
    # Replace internal session with mock
    provider._session = mock_session

    df = provider.fetch_ohlcv("0xabc123", start="2024-06-01", end="2024-07-15")

    assert not df.empty
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    # All prices should be between 0 and 1 (prediction market)
    assert (df["Close"] >= 0).all()
    assert (df["Close"] <= 1).all()


@patch("spp.data.providers.polymarket.requests.Session")
def test_fetch_markets_mock(mock_session_cls):
    mock_resp = MagicMock()
    mock_resp.json.return_value = _mock_markets_response()
    mock_resp.raise_for_status = MagicMock()

    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp
    mock_session_cls.return_value = mock_session

    provider = PolymarketProvider()
    provider._session = mock_session

    markets = provider.fetch_markets("Bitcoin", limit=10)

    assert isinstance(markets, list)
    assert len(markets) > 0

    required_keys = {"condition_id", "question", "outcome", "price", "volume"}
    for mkt in markets:
        assert required_keys.issubset(mkt.keys()), f"Missing keys in {mkt}"
        assert isinstance(mkt["price"], float)
        assert isinstance(mkt["volume"], float)


@patch("spp.data.providers.polymarket.requests.Session")
def test_fetch_ohlcv_empty(mock_session_cls):
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"history": []}
    mock_resp.raise_for_status = MagicMock()

    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp
    mock_session_cls.return_value = mock_session

    provider = PolymarketProvider()
    provider._session = mock_session

    df = provider.fetch_ohlcv("0xnonexistent", start="2024-01-01")

    assert df.empty
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]


@patch("spp.data.providers.polymarket.requests.Session")
def test_fetch_markets_empty(mock_session_cls):
    mock_resp = MagicMock()
    mock_resp.json.return_value = []
    mock_resp.raise_for_status = MagicMock()

    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp
    mock_session_cls.return_value = mock_session

    provider = PolymarketProvider()
    provider._session = mock_session

    markets = provider.fetch_markets("nonexistent_topic_xyz")

    assert isinstance(markets, list)
    assert len(markets) == 0
