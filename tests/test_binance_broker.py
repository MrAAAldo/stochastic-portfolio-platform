"""Tests for the Binance Futures broker (paper mode, no API key needed)."""

from __future__ import annotations

import pytest

from spp.core.models import (
    Asset,
    AssetClass,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)
from spp.execution.brokers.binance import BinanceFuturesBroker


def _make_asset(symbol: str = "BTCUSDT") -> Asset:
    return Asset(symbol=symbol, asset_class=AssetClass.CRYPTO, exchange="binance")


def _make_order(
    symbol: str = "BTCUSDT",
    side: OrderSide = OrderSide.BUY,
    quantity: float = 0.01,
    price: float = 42_000.0,
) -> Order:
    return Order(
        asset=_make_asset(symbol),
        side=side,
        quantity=quantity,
        filled_price=price,
    )


def test_name():
    broker = BinanceFuturesBroker(paper=True)
    assert broker.name == "binance_futures"


def test_paper_mode_connected():
    broker = BinanceFuturesBroker(paper=True)
    assert broker.is_connected is True


def test_paper_submit_market_order():
    broker = BinanceFuturesBroker(paper=True, initial_cash=50_000.0)
    order = _make_order(price=40_000.0, quantity=0.1)
    result = broker.submit_order(order)

    assert result.status == OrderStatus.FILLED
    assert result.filled_quantity == 0.1
    assert result.filled_price == 40_000.0


def test_paper_positions_after_buy():
    broker = BinanceFuturesBroker(paper=True, initial_cash=50_000.0)
    order = _make_order(price=40_000.0, quantity=0.5)
    broker.submit_order(order)

    positions = broker.get_positions()
    assert "BTCUSDT" in positions
    pos = positions["BTCUSDT"]
    assert pos.quantity == 0.5
    assert pos.avg_cost == 40_000.0
    assert pos.asset.asset_class == AssetClass.CRYPTO


def test_paper_cash_deducted():
    initial = 50_000.0
    broker = BinanceFuturesBroker(paper=True, initial_cash=initial)
    order = _make_order(price=40_000.0, quantity=0.5)
    broker.submit_order(order)

    expected_cash = initial - (40_000.0 * 0.5)
    assert broker.get_cash() == pytest.approx(expected_cash)


def test_paper_sell():
    broker = BinanceFuturesBroker(paper=True, initial_cash=50_000.0)

    # Buy first
    buy = _make_order(side=OrderSide.BUY, price=40_000.0, quantity=0.5)
    broker.submit_order(buy)
    assert "BTCUSDT" in broker.get_positions()

    # Then sell
    sell = _make_order(side=OrderSide.SELL, price=42_000.0, quantity=0.5)
    result = broker.submit_order(sell)

    assert result.status == OrderStatus.FILLED
    assert "BTCUSDT" not in broker.get_positions()

    # Cash should reflect profit
    expected = 50_000.0 - (40_000.0 * 0.5) + (42_000.0 * 0.5)
    assert broker.get_cash() == pytest.approx(expected)


def test_paper_cancel():
    broker = BinanceFuturesBroker(paper=True)
    # Paper mode instant-fills; cancel always returns True
    assert broker.cancel_order("some-order-id") is True


def test_get_positions_empty_initially():
    broker = BinanceFuturesBroker(paper=True)
    positions = broker.get_positions()
    assert positions == {}


def test_paper_reject_no_price():
    broker = BinanceFuturesBroker(paper=True, initial_cash=50_000.0)
    order = Order(
        asset=_make_asset(),
        side=OrderSide.BUY,
        quantity=0.1,
        # No filled_price and no limit_price => price = 0
    )
    result = broker.submit_order(order)
    assert result.status == OrderStatus.REJECTED


def test_paper_reject_insufficient_cash():
    broker = BinanceFuturesBroker(paper=True, initial_cash=100.0)
    order = _make_order(price=40_000.0, quantity=1.0)  # 40k > 100
    result = broker.submit_order(order)
    assert result.status == OrderStatus.REJECTED


def test_paper_partial_sell():
    """Sell part of a position, verify remainder."""
    broker = BinanceFuturesBroker(paper=True, initial_cash=100_000.0)
    buy = _make_order(side=OrderSide.BUY, price=40_000.0, quantity=1.0)
    broker.submit_order(buy)

    sell = _make_order(side=OrderSide.SELL, price=41_000.0, quantity=0.3)
    broker.submit_order(sell)

    positions = broker.get_positions()
    assert "BTCUSDT" in positions
    assert positions["BTCUSDT"].quantity == pytest.approx(0.7)


def test_paper_multiple_buys_avg_cost():
    """Multiple buys should update average cost."""
    broker = BinanceFuturesBroker(paper=True, initial_cash=100_000.0)

    broker.submit_order(_make_order(price=40_000.0, quantity=0.5))
    broker.submit_order(_make_order(price=44_000.0, quantity=0.5))

    positions = broker.get_positions()
    assert positions["BTCUSDT"].quantity == pytest.approx(1.0)
    assert positions["BTCUSDT"].avg_cost == pytest.approx(42_000.0)


def test_live_mode_no_keys_not_connected():
    """Live mode without keys should not be connected."""
    broker = BinanceFuturesBroker(
        paper=False, api_key="", secret_key="", testnet=True
    )
    assert broker.is_connected is False
