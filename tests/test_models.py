"""Tests for core domain models."""

import pytest
from pydantic import ValidationError

from spp.core.models import (
    Asset,
    AssetClass,
    Currency,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Portfolio,
    Position,
    RiskLimits,
    TargetAllocation,
    TradeRecord,
)


# ---- Asset ----

class TestAsset:
    def test_create_basic(self):
        a = Asset(symbol="SPY", asset_class=AssetClass.EQUITY)
        assert a.symbol == "SPY"
        assert a.asset_class == AssetClass.EQUITY
        assert a.currency == Currency.USD
        assert a.tradeable is True

    def test_symbol_uppercase(self):
        a = Asset(symbol="spy", asset_class=AssetClass.EQUITY)
        assert a.symbol == "SPY"

    def test_symbol_min_length(self):
        with pytest.raises(ValidationError):
            Asset(symbol="", asset_class=AssetClass.EQUITY)

    def test_equality_by_symbol(self):
        a1 = Asset(symbol="SPY", asset_class=AssetClass.EQUITY)
        a2 = Asset(symbol="SPY", asset_class=AssetClass.EQUITY, name="S&P 500")
        assert a1 == a2

    def test_hashable(self):
        a = Asset(symbol="SPY", asset_class=AssetClass.EQUITY)
        s = {a}
        assert len(s) == 1


# ---- Position ----

class TestPosition:
    def test_market_value(self):
        a = Asset(symbol="AAPL", asset_class=AssetClass.EQUITY)
        p = Position(asset=a, quantity=10, avg_cost=150.0, current_price=160.0)
        assert p.market_value == 1600.0
        assert p.cost_basis == 1500.0
        assert p.unrealized_pnl == 100.0

    def test_zero_cost_pnl_pct(self):
        a = Asset(symbol="BTC", asset_class=AssetClass.CRYPTO)
        p = Position(asset=a, quantity=1, avg_cost=0, current_price=50000)
        assert p.unrealized_pnl_pct == 0.0


# ---- Order ----

class TestOrder:
    def test_market_order(self):
        a = Asset(symbol="SPY", asset_class=AssetClass.EQUITY)
        o = Order(asset=a, side=OrderSide.BUY, quantity=10)
        assert o.status == OrderStatus.PENDING
        assert o.order_type == OrderType.MARKET
        assert not o.is_complete

    def test_limit_order_requires_price(self):
        a = Asset(symbol="SPY", asset_class=AssetClass.EQUITY)
        with pytest.raises(ValidationError):
            Order(asset=a, side=OrderSide.BUY, quantity=10, order_type=OrderType.LIMIT)

    def test_limit_order_with_price(self):
        a = Asset(symbol="SPY", asset_class=AssetClass.EQUITY)
        o = Order(
            asset=a, side=OrderSide.BUY, quantity=10,
            order_type=OrderType.LIMIT, limit_price=450.0,
        )
        assert o.limit_price == 450.0
        assert o.notional == 4500.0

    def test_zero_quantity_rejected(self):
        a = Asset(symbol="SPY", asset_class=AssetClass.EQUITY)
        with pytest.raises(ValidationError):
            Order(asset=a, side=OrderSide.BUY, quantity=0)

    def test_is_complete(self):
        a = Asset(symbol="SPY", asset_class=AssetClass.EQUITY)
        o = Order(asset=a, side=OrderSide.BUY, quantity=10, status=OrderStatus.FILLED)
        assert o.is_complete


# ---- TargetAllocation ----

class TestTargetAllocation:
    def test_valid_weights(self):
        ta = TargetAllocation(
            weights={"SPY": 0.6, "TLT": 0.3},
            strategy_name="test",
        )
        assert ta.cash_weight == pytest.approx(0.1)

    def test_weights_exceed_1(self):
        with pytest.raises(ValidationError):
            TargetAllocation(weights={"SPY": 0.7, "TLT": 0.4})

    def test_weight_out_of_range(self):
        with pytest.raises(ValidationError):
            TargetAllocation(weights={"SPY": 1.5})


# ---- RiskLimits ----

class TestRiskLimits:
    def test_defaults(self):
        rl = RiskLimits()
        assert rl.max_position_pct == 0.20
        assert rl.max_drawdown_pct == 0.08
        assert rl.max_leverage == 1.0
        assert rl.long_only is True

    def test_custom_limits(self):
        rl = RiskLimits(
            max_position_pct=0.10,
            max_drawdown_pct=0.05,
            max_leverage=2.0,
            long_only=False,
        )
        assert rl.max_position_pct == 0.10
        assert rl.long_only is False


# ---- Portfolio ----

class TestPortfolio:
    def _make_portfolio(self) -> Portfolio:
        spy = Asset(symbol="SPY", asset_class=AssetClass.EQUITY)
        tlt = Asset(symbol="TLT", asset_class=AssetClass.FIXED_INCOME)
        return Portfolio(
            cash=10000.0,
            positions={
                "SPY": Position(asset=spy, quantity=100, avg_cost=400, current_price=450),
                "TLT": Position(asset=tlt, quantity=50, avg_cost=100, current_price=95),
            },
        )

    def test_total_value(self):
        p = self._make_portfolio()
        # cash=10000, SPY=100*450=45000, TLT=50*95=4750
        assert p.total_value == 59750.0

    def test_position_weight(self):
        p = self._make_portfolio()
        spy_w = p.position_weight("SPY")
        assert spy_w == pytest.approx(45000 / 59750)

    def test_current_weights(self):
        p = self._make_portfolio()
        weights = p.current_weights()
        assert "SPY" in weights
        assert "TLT" in weights
        total = sum(weights.values())
        assert total < 1.0  # Cash is the remainder

    def test_leverage(self):
        p = self._make_portfolio()
        assert p.leverage == pytest.approx((45000 + 4750) / 59750)

    def test_unrealized_pnl(self):
        p = self._make_portfolio()
        # SPY: (450-400)*100 = 5000, TLT: (95-100)*50 = -250
        assert p.total_unrealized_pnl == pytest.approx(4750.0)

    def test_empty_portfolio(self):
        p = Portfolio(cash=0)
        assert p.total_value == 0
        assert p.cash_pct == 1.0
        assert p.leverage == 0.0
        assert p.position_weight("SPY") == 0.0

    def test_cash_only(self):
        p = Portfolio(cash=50000)
        assert p.total_value == 50000
        assert p.cash_pct == 1.0


# ---- TradeRecord ----

class TestTradeRecord:
    def test_create(self):
        from uuid import uuid4
        tr = TradeRecord(
            order_id=uuid4(),
            asset_symbol="SPY",
            side=OrderSide.BUY,
            quantity=10,
            price=450.0,
            notional=4500.0,
        )
        assert tr.asset_symbol == "SPY"
        assert tr.commission == 0.0
