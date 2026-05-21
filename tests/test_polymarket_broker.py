"""Tests for the Polymarket CLOB broker (paper mode, no SDK needed)."""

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
from spp.execution.brokers.polymarket import PolymarketBroker


def _prediction_asset(symbol: str = "0xCONTRACT1") -> Asset:
    """Create a prediction market asset for testing."""
    return Asset(
        symbol=symbol,
        name="Test Prediction Contract",
        asset_class=AssetClass.PREDICTION,
        exchange="polymarket",
    )


def _limit_buy(symbol: str = "0xCONTRACT1", qty: float = 100.0, price: float = 0.55) -> Order:
    """Create a limit buy order."""
    return Order(
        asset=_prediction_asset(symbol),
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=qty,
        limit_price=price,
    )


def _limit_sell(symbol: str = "0xCONTRACT1", qty: float = 50.0, price: float = 0.60) -> Order:
    """Create a limit sell order."""
    return Order(
        asset=_prediction_asset(symbol),
        side=OrderSide.SELL,
        order_type=OrderType.LIMIT,
        quantity=qty,
        limit_price=price,
    )


def test_name():
    broker = PolymarketBroker(paper=True)
    assert broker.name == "polymarket"


def test_paper_mode_default():
    broker = PolymarketBroker(paper=True)
    assert broker.is_connected is True
    assert broker.get_cash() == 10_000.0
    assert broker.get_positions() == {}


def test_submit_order_paper():
    broker = PolymarketBroker(paper=True, initial_cash=10_000.0)
    order = _limit_buy(qty=100.0, price=0.55)

    result = broker.submit_order(order)

    assert result.status == OrderStatus.FILLED
    assert result.filled_quantity == 100.0
    assert result.filled_price == 0.55
    # Cash should decrease by 100 * 0.55 = 55.0
    assert broker.get_cash() == pytest.approx(10_000.0 - 55.0)


def test_get_positions_empty():
    broker = PolymarketBroker(paper=True)
    positions = broker.get_positions()
    assert isinstance(positions, dict)
    assert len(positions) == 0


def test_get_cash_initial():
    broker = PolymarketBroker(paper=True, initial_cash=5_000.0)
    assert broker.get_cash() == pytest.approx(5_000.0)


def test_submit_buy_then_positions():
    broker = PolymarketBroker(paper=True, initial_cash=10_000.0)
    order = _limit_buy(symbol="0xMARKET1", qty=200.0, price=0.40)

    result = broker.submit_order(order)
    assert result.status == OrderStatus.FILLED

    positions = broker.get_positions()
    assert "0XMARKET1" in positions  # symbol_uppercase validator
    pos = positions["0XMARKET1"]
    assert pos.quantity == pytest.approx(200.0)
    assert pos.avg_cost == pytest.approx(0.40)
    assert pos.current_price == pytest.approx(0.40)


def test_submit_sell():
    broker = PolymarketBroker(paper=True, initial_cash=10_000.0)

    # Buy first
    buy = _limit_buy(symbol="0xSELL_TEST", qty=100.0, price=0.50)
    broker.submit_order(buy)

    # Sell partial
    sell = _limit_sell(symbol="0xSELL_TEST", qty=40.0, price=0.60)
    result = broker.submit_order(sell)

    assert result.status == OrderStatus.FILLED
    positions = broker.get_positions()
    assert "0XSELL_TEST" in positions
    assert positions["0XSELL_TEST"].quantity == pytest.approx(60.0)

    # Cash: started 10000, bought 100*0.50=50 => 9950, sold 40*0.60=24 => 9974
    assert broker.get_cash() == pytest.approx(9974.0)


def test_cancel_order():
    broker = PolymarketBroker(paper=True, initial_cash=10_000.0)

    # Submit an order (in paper mode, orders fill immediately so cancel returns False)
    order = _limit_buy(qty=50.0, price=0.45)
    result = broker.submit_order(order)

    # Already filled -> cancel should return False
    cancelled = broker.cancel_order(str(result.id))
    assert cancelled is False

    # Cancel a nonexistent order
    assert broker.cancel_order("nonexistent-id") is False


def test_market_order_rejected():
    broker = PolymarketBroker(paper=True, initial_cash=10_000.0)

    # Market orders are not supported by Polymarket CLOB
    market_order = Order(
        asset=_prediction_asset(),
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=50.0,
    )
    result = broker.submit_order(market_order)

    assert result.status == OrderStatus.REJECTED
    assert "limit" in result.reason.lower()


def test_is_connected_paper():
    broker = PolymarketBroker(paper=True)
    assert broker.is_connected is True


def test_insufficient_cash_rejected():
    broker = PolymarketBroker(paper=True, initial_cash=10.0)

    # Try to buy 1000 contracts at 0.50 = 500 USDC, but only have 10
    order = _limit_buy(qty=1000.0, price=0.50)
    result = broker.submit_order(order)

    assert result.status == OrderStatus.REJECTED
    assert "cash" in result.reason.lower()


def test_multiple_buys_avg_cost():
    broker = PolymarketBroker(paper=True, initial_cash=10_000.0)

    # Buy 100 at 0.40
    broker.submit_order(_limit_buy(symbol="0xAVG", qty=100.0, price=0.40))
    # Buy 100 more at 0.60
    broker.submit_order(_limit_buy(symbol="0xAVG", qty=100.0, price=0.60))

    positions = broker.get_positions()
    assert "0XAVG" in positions
    pos = positions["0XAVG"]
    assert pos.quantity == pytest.approx(200.0)
    # Average cost: (100*0.40 + 100*0.60) / 200 = 0.50
    assert pos.avg_cost == pytest.approx(0.50)
