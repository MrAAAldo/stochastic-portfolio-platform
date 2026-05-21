"""Tests for the Alpaca broker (mocked, no API key needed)."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

from spp.core.models import (
    Asset,
    AssetClass,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
)


def _make_order(side=OrderSide.BUY, qty=10.0, symbol="SPY"):
    return Order(
        asset=Asset(symbol=symbol, asset_class=AssetClass.EQUITY),
        side=side,
        quantity=qty,
    )


def _mock_alpaca_modules():
    """Create mock alpaca modules so tests work without alpaca-py installed."""
    mock_alpaca = MagicMock()
    mock_trading = MagicMock()
    mock_client_mod = MagicMock()
    mock_requests = MagicMock()
    mock_enums = MagicMock()
    mock_common = MagicMock()
    mock_exceptions = MagicMock()

    modules = {
        "alpaca": mock_alpaca,
        "alpaca.trading": mock_trading,
        "alpaca.trading.client": mock_client_mod,
        "alpaca.trading.requests": mock_requests,
        "alpaca.trading.enums": mock_enums,
        "alpaca.common": mock_common,
        "alpaca.common.exceptions": mock_exceptions,
    }
    return modules, mock_client_mod


class TestAlpacaBroker:

    def test_name(self):
        from spp.execution.brokers.alpaca import AlpacaBroker
        broker = AlpacaBroker(api_key=None, secret_key=None)
        assert broker.name == "alpaca"

    def test_not_connected_without_keys(self):
        from spp.execution.brokers.alpaca import AlpacaBroker
        broker = AlpacaBroker(api_key=None, secret_key=None)
        assert broker.is_connected is False

    def test_get_cash_returns_zero_when_disconnected(self):
        from spp.execution.brokers.alpaca import AlpacaBroker
        broker = AlpacaBroker(api_key=None, secret_key=None)
        assert broker.get_cash() == 0.0

    def test_get_positions_empty_when_disconnected(self):
        from spp.execution.brokers.alpaca import AlpacaBroker
        broker = AlpacaBroker(api_key=None, secret_key=None)
        assert broker.get_positions() == {}

    def test_submit_order_rejected_when_disconnected(self):
        from spp.execution.brokers.alpaca import AlpacaBroker
        broker = AlpacaBroker(api_key=None, secret_key=None)
        order = _make_order()
        result = broker.submit_order(order)
        assert result.status == OrderStatus.REJECTED
        assert "not connected" in result.reason.lower()

    def test_cancel_order_fails_when_disconnected(self):
        from spp.execution.brokers.alpaca import AlpacaBroker
        broker = AlpacaBroker(api_key=None, secret_key=None)
        assert broker.cancel_order("fake-id") is False

    def test_submit_order_with_mock_client(self):
        # Mock alpaca modules so import inside submit_order works
        mock_alpaca = MagicMock()
        with patch.dict(sys.modules, {
            "alpaca": mock_alpaca,
            "alpaca.trading": mock_alpaca.trading,
            "alpaca.trading.enums": mock_alpaca.trading.enums,
            "alpaca.trading.requests": mock_alpaca.trading.requests,
        }):
            from spp.execution.brokers.alpaca import AlpacaBroker

            broker = AlpacaBroker(api_key=None, secret_key=None)

            # Inject mock client
            mock_client = MagicMock()
            mock_result = MagicMock()
            mock_result.status = "filled"
            mock_result.filled_qty = "10"
            mock_result.filled_avg_price = "500.25"
            mock_client.submit_order.return_value = mock_result
            broker._client = mock_client

            order = _make_order()
            result = broker.submit_order(order)
            assert result.status == OrderStatus.FILLED
            assert result.filled_quantity == 10.0
            assert result.filled_price == 500.25

    def test_get_positions_with_mock_client(self):
        from spp.execution.brokers.alpaca import AlpacaBroker

        broker = AlpacaBroker(api_key=None, secret_key=None)

        mock_client = MagicMock()
        mock_pos = MagicMock()
        mock_pos.symbol = "SPY"
        mock_pos.qty = "50"
        mock_pos.avg_entry_price = "480.00"
        mock_pos.current_price = "500.00"
        mock_client.get_all_positions.return_value = [mock_pos]
        broker._client = mock_client

        positions = broker.get_positions()
        assert "SPY" in positions
        assert positions["SPY"].quantity == 50.0
        assert positions["SPY"].avg_cost == 480.0
        assert positions["SPY"].current_price == 500.0

    def test_get_cash_with_mock_client(self):
        from spp.execution.brokers.alpaca import AlpacaBroker

        broker = AlpacaBroker(api_key=None, secret_key=None)

        mock_client = MagicMock()
        mock_account = MagicMock()
        mock_account.cash = "75000.50"
        mock_client.get_account.return_value = mock_account
        broker._client = mock_client

        assert broker.get_cash() == 75000.50

    def test_is_connected_with_mock_client(self):
        from spp.execution.brokers.alpaca import AlpacaBroker

        broker = AlpacaBroker(api_key=None, secret_key=None)
        mock_client = MagicMock()
        broker._client = mock_client

        assert broker.is_connected is True

    def test_account_info_when_disconnected(self):
        from spp.execution.brokers.alpaca import AlpacaBroker

        broker = AlpacaBroker(api_key=None, secret_key=None)
        info = broker.get_account_info()
        assert "error" in info

    def test_limit_order_with_mock_client(self):
        mock_alpaca = MagicMock()
        with patch.dict(sys.modules, {
            "alpaca": mock_alpaca,
            "alpaca.trading": mock_alpaca.trading,
            "alpaca.trading.enums": mock_alpaca.trading.enums,
            "alpaca.trading.requests": mock_alpaca.trading.requests,
        }):
            from spp.execution.brokers.alpaca import AlpacaBroker

            broker = AlpacaBroker(api_key=None, secret_key=None)

            mock_client = MagicMock()
            mock_result = MagicMock()
            mock_result.status = "new"
            mock_result.filled_qty = "0"
            mock_result.filled_avg_price = None
            mock_client.submit_order.return_value = mock_result
            broker._client = mock_client

            order = Order(
                asset=Asset(symbol="SPY", asset_class=AssetClass.EQUITY),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                quantity=10.0,
                limit_price=490.0,
            )
            result = broker.submit_order(order)
            assert result.status == OrderStatus.SUBMITTED
