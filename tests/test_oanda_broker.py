"""Tests for the OANDA broker (paper mode, no API key needed)."""

from __future__ import annotations

import pytest

from spp.core.models import (
    Asset,
    AssetClass,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
)
from spp.execution.brokers.oanda import OANDABroker

# Try FOREX asset class, fall back to EQUITY
try:
    _FOREX_CLASS = AssetClass.FOREX  # type: ignore[attr-defined]
except AttributeError:
    _FOREX_CLASS = AssetClass.EQUITY


def _make_order(
    side=OrderSide.BUY,
    qty=10000.0,
    symbol="EUR_USD",
    price=1.1000,
) -> Order:
    return Order(
        asset=Asset(symbol=symbol, asset_class=_FOREX_CLASS),
        side=side,
        quantity=qty,
        filled_price=price,
    )


class TestOANDABroker:

    def test_name(self):
        broker = OANDABroker(paper=True)
        assert broker.name == "oanda"

    def test_paper_mode_connected(self):
        broker = OANDABroker(paper=True)
        assert broker.is_connected is True

    def test_paper_initial_cash(self):
        broker = OANDABroker(paper=True, initial_cash=50_000.0)
        assert broker.get_cash() == 50_000.0

    def test_paper_submit_buy(self):
        broker = OANDABroker(paper=True, initial_cash=100_000.0)
        order = _make_order(side=OrderSide.BUY, qty=10000, price=1.1000)
        result = broker.submit_order(order)
        assert result.status == OrderStatus.FILLED
        assert result.filled_quantity == 10000
        assert result.filled_price == 1.1000

    def test_paper_positions_after_buy(self):
        broker = OANDABroker(paper=True, initial_cash=100_000.0)
        order = _make_order(side=OrderSide.BUY, qty=10000, price=1.1000)
        broker.submit_order(order)

        positions = broker.get_positions()
        assert "EUR_USD" in positions
        assert positions["EUR_USD"].quantity == 10000
        assert positions["EUR_USD"].avg_cost == 1.1000
        assert positions["EUR_USD"].current_price == 1.1000

    def test_paper_cash_deducted(self):
        broker = OANDABroker(paper=True, initial_cash=100_000.0)
        order = _make_order(side=OrderSide.BUY, qty=10000, price=1.1000)
        broker.submit_order(order)

        expected_cash = 100_000.0 - (10000 * 1.1000)
        assert abs(broker.get_cash() - expected_cash) < 0.01

    def test_paper_sell_closes_position(self):
        broker = OANDABroker(paper=True, initial_cash=100_000.0)

        # Buy first
        buy = _make_order(side=OrderSide.BUY, qty=10000, price=1.1000)
        broker.submit_order(buy)

        # Sell all
        sell = _make_order(side=OrderSide.SELL, qty=10000, price=1.1050)
        result = broker.submit_order(sell)

        assert result.status == OrderStatus.FILLED
        positions = broker.get_positions()
        assert "EUR_USD" not in positions

        # Cash should reflect profit
        expected_cash = 100_000.0 - (10000 * 1.1000) + (10000 * 1.1050)
        assert abs(broker.get_cash() - expected_cash) < 0.01

    def test_paper_sell_partial_position(self):
        broker = OANDABroker(paper=True, initial_cash=100_000.0)

        buy = _make_order(side=OrderSide.BUY, qty=10000, price=1.1000)
        broker.submit_order(buy)

        sell = _make_order(side=OrderSide.SELL, qty=5000, price=1.1050)
        result = broker.submit_order(sell)

        assert result.status == OrderStatus.FILLED
        positions = broker.get_positions()
        assert "EUR_USD" in positions
        assert positions["EUR_USD"].quantity == 5000

    def test_paper_sell_no_position_rejected(self):
        broker = OANDABroker(paper=True, initial_cash=100_000.0)
        sell = _make_order(side=OrderSide.SELL, qty=10000, price=1.1000)
        result = broker.submit_order(sell)
        assert result.status == OrderStatus.REJECTED

    def test_paper_buy_insufficient_cash_rejected(self):
        broker = OANDABroker(paper=True, initial_cash=1_000.0)
        order = _make_order(side=OrderSide.BUY, qty=10000, price=1.1000)
        result = broker.submit_order(order)
        assert result.status == OrderStatus.REJECTED

    def test_paper_buy_no_price_rejected(self):
        broker = OANDABroker(paper=True, initial_cash=100_000.0)
        order = Order(
            asset=Asset(symbol="EUR_USD", asset_class=_FOREX_CLASS),
            side=OrderSide.BUY,
            quantity=10000,
        )
        result = broker.submit_order(order)
        assert result.status == OrderStatus.REJECTED

    def test_cancel_order_paper(self):
        broker = OANDABroker(paper=True)
        # Paper orders execute instantly, so cancel returns False for
        # filled orders (same pattern as SimulatedBroker)
        assert broker.cancel_order("nonexistent-id") is False

    def test_paper_multiple_buys_average_cost(self):
        broker = OANDABroker(paper=True, initial_cash=100_000.0)

        buy1 = _make_order(side=OrderSide.BUY, qty=5000, price=1.1000)
        broker.submit_order(buy1)

        buy2 = _make_order(side=OrderSide.BUY, qty=5000, price=1.1200)
        broker.submit_order(buy2)

        positions = broker.get_positions()
        assert positions["EUR_USD"].quantity == 10000
        expected_avg = (5000 * 1.1000 + 5000 * 1.1200) / 10000
        assert abs(positions["EUR_USD"].avg_cost - expected_avg) < 0.0001

    def test_paper_multiple_pairs(self):
        broker = OANDABroker(paper=True, initial_cash=100_000.0)

        eur = _make_order(side=OrderSide.BUY, qty=5000, symbol="EUR_USD", price=1.1000)
        gbp = _make_order(side=OrderSide.BUY, qty=3000, symbol="GBP_USD", price=1.2500)
        broker.submit_order(eur)
        broker.submit_order(gbp)

        positions = broker.get_positions()
        assert "EUR_USD" in positions
        assert "GBP_USD" in positions
        assert positions["EUR_USD"].quantity == 5000
        assert positions["GBP_USD"].quantity == 3000

    def test_not_connected_without_paper_and_no_keys(self):
        """Live mode without keys should not connect."""
        broker = OANDABroker(paper=False, account_id="", access_token="")
        assert broker._client is None
