"""Tests for the Kalshi CLOB broker (paper mode, no SDK needed)."""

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
from spp.execution.brokers.kalshi import KalshiBroker


def _prediction_asset(symbol: str = "KXINX-25MAR28-B4850") -> Asset:
    """Create a Kalshi prediction market asset for testing."""
    return Asset(
        symbol=symbol,
        name="S&P 500 Above 4850",
        asset_class=AssetClass.PREDICTION,
        exchange="kalshi",
    )


def _limit_buy(
    symbol: str = "KXINX-25MAR28-B4850",
    qty: float = 100.0,
    price: float = 0.55,
) -> Order:
    """Create a limit buy order."""
    return Order(
        asset=_prediction_asset(symbol),
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=qty,
        limit_price=price,
    )


def _limit_sell(
    symbol: str = "KXINX-25MAR28-B4850",
    qty: float = 50.0,
    price: float = 0.60,
) -> Order:
    """Create a limit sell order."""
    return Order(
        asset=_prediction_asset(symbol),
        side=OrderSide.SELL,
        order_type=OrderType.LIMIT,
        quantity=qty,
        limit_price=price,
    )


def test_name():
    broker = KalshiBroker(paper=True)
    assert broker.name == "kalshi"


def test_paper_mode_connected():
    broker = KalshiBroker(paper=True)
    assert broker.is_connected is True
    assert broker.get_cash() == 10_000.0
    assert broker.get_positions() == {}


def test_paper_submit_limit_order():
    broker = KalshiBroker(paper=True, initial_cash=10_000.0)
    order = _limit_buy(qty=100.0, price=0.55)

    result = broker.submit_order(order)

    assert result.status == OrderStatus.FILLED
    assert result.filled_quantity == 100.0
    assert result.filled_price == 0.55


def test_paper_get_positions_after_buy():
    broker = KalshiBroker(paper=True, initial_cash=10_000.0)
    order = _limit_buy(symbol="KXTEST-01", qty=200.0, price=0.40)

    broker.submit_order(order)

    positions = broker.get_positions()
    assert "KXTEST-01" in positions
    pos = positions["KXTEST-01"]
    assert pos.quantity == pytest.approx(200.0)
    assert pos.avg_cost == pytest.approx(0.40)
    assert pos.current_price == pytest.approx(0.40)
    assert pos.asset.asset_class == AssetClass.PREDICTION


def test_paper_cash_deducted():
    broker = KalshiBroker(paper=True, initial_cash=10_000.0)
    order = _limit_buy(qty=100.0, price=0.55)

    broker.submit_order(order)

    # Cash should decrease by 100 * 0.55 = 55.0
    assert broker.get_cash() == pytest.approx(10_000.0 - 55.0)


def test_paper_cancel():
    broker = KalshiBroker(paper=True, initial_cash=10_000.0)

    # Submit an order (in paper mode, orders fill immediately)
    order = _limit_buy(qty=50.0, price=0.45)
    result = broker.submit_order(order)

    # Already filled -> cancel should return False
    cancelled = broker.cancel_order(str(result.id))
    assert cancelled is False

    # Cancel a nonexistent order
    assert broker.cancel_order("nonexistent-id") is False


def test_market_order_rejected():
    """Kalshi CLOB only supports limit orders."""
    broker = KalshiBroker(paper=True, initial_cash=10_000.0)

    market_order = Order(
        asset=_prediction_asset(),
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=50.0,
    )
    result = broker.submit_order(market_order)

    assert result.status == OrderStatus.REJECTED
    assert "limit" in result.reason.lower()


def test_paper_sell_reduces_position():
    broker = KalshiBroker(paper=True, initial_cash=10_000.0)

    # Buy first
    buy = _limit_buy(symbol="KXSELL", qty=100.0, price=0.50)
    broker.submit_order(buy)

    # Sell partial
    sell = _limit_sell(symbol="KXSELL", qty=40.0, price=0.60)
    result = broker.submit_order(sell)

    assert result.status == OrderStatus.FILLED
    positions = broker.get_positions()
    assert "KXSELL" in positions
    assert positions["KXSELL"].quantity == pytest.approx(60.0)

    # Cash: started 10000, bought 100*0.50=50 => 9950, sold 40*0.60=24 => 9974
    assert broker.get_cash() == pytest.approx(9974.0)


def test_paper_insufficient_cash():
    broker = KalshiBroker(paper=True, initial_cash=10.0)

    order = _limit_buy(qty=1000.0, price=0.50)
    result = broker.submit_order(order)

    assert result.status == OrderStatus.REJECTED
    assert "cash" in result.reason.lower()


def test_paper_multiple_buys_avg_cost():
    broker = KalshiBroker(paper=True, initial_cash=10_000.0)

    # Buy 100 at 0.40
    broker.submit_order(_limit_buy(symbol="KXAVG", qty=100.0, price=0.40))
    # Buy 100 more at 0.60
    broker.submit_order(_limit_buy(symbol="KXAVG", qty=100.0, price=0.60))

    positions = broker.get_positions()
    assert "KXAVG" in positions
    pos = positions["KXAVG"]
    assert pos.quantity == pytest.approx(200.0)
    # Average cost: (100*0.40 + 100*0.60) / 200 = 0.50
    assert pos.avg_cost == pytest.approx(0.50)


def test_not_connected_live_without_credentials():
    broker = KalshiBroker(paper=False, email="", password="")
    assert broker.is_connected is False
