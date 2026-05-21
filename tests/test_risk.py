"""Tests for risk management: limits checker and kill switch."""

import pytest

from spp.core.events import EventBus, Topics
from spp.core.models import (
    Asset,
    AssetClass,
    Order,
    OrderSide,
    OrderType,
    Portfolio,
    Position,
    RiskLimits,
)
from spp.risk.kill_switch import KillSwitch
from spp.risk.limits import PreTradeLimitChecker


# ---- Helpers ----

def _spy() -> Asset:
    return Asset(symbol="SPY", asset_class=AssetClass.EQUITY)


def _btc() -> Asset:
    return Asset(symbol="BTC", asset_class=AssetClass.CRYPTO)


def _portfolio(cash: float = 10000.0, spy_qty: float = 0, spy_price: float = 450.0) -> Portfolio:
    positions = {}
    if spy_qty > 0:
        positions["SPY"] = Position(
            asset=_spy(), quantity=spy_qty, avg_cost=spy_price, current_price=spy_price,
        )
    return Portfolio(cash=cash, positions=positions)


# ---- PreTradeLimitChecker ----

class TestPreTradeLimitChecker:
    def test_small_order_passes(self):
        checker = PreTradeLimitChecker(RiskLimits())
        p = _portfolio(cash=100000)
        order = Order(asset=_spy(), side=OrderSide.BUY, quantity=5, filled_price=450.0)
        result = checker.check(order, p)
        assert result.passed

    def test_trade_too_large(self):
        limits = RiskLimits(max_single_trade_pct=0.05)
        checker = PreTradeLimitChecker(limits)
        p = _portfolio(cash=100000)
        # 10% trade
        order = Order(asset=_spy(), side=OrderSide.BUY, quantity=22, filled_price=450.0)
        result = checker.check(order, p)
        assert not result.passed
        assert any("Trade size" in v for v in result.violations)

    def test_position_concentration(self):
        limits = RiskLimits(max_position_pct=0.20)
        checker = PreTradeLimitChecker(limits)
        # Portfolio worth 100k, try to buy 25k worth (25%)
        p = _portfolio(cash=100000)
        order = Order(asset=_spy(), side=OrderSide.BUY, quantity=56, filled_price=450.0)
        result = checker.check(order, p)
        assert not result.passed
        assert any("position" in v.lower() for v in result.violations)

    def test_long_only_blocks_short(self):
        limits = RiskLimits(long_only=True)
        checker = PreTradeLimitChecker(limits)
        p = _portfolio(cash=50000, spy_qty=5, spy_price=450.0)
        # Sell more than we hold
        order = Order(asset=_spy(), side=OrderSide.SELL, quantity=10, filled_price=450.0)
        result = checker.check(order, p)
        assert not result.passed
        assert any("Short selling" in v for v in result.violations)

    def test_long_only_allows_closing(self):
        limits = RiskLimits(long_only=True)
        checker = PreTradeLimitChecker(limits)
        p = _portfolio(cash=50000, spy_qty=10, spy_price=450.0)
        order = Order(asset=_spy(), side=OrderSide.SELL, quantity=5, filled_price=450.0)
        result = checker.check(order, p)
        assert result.passed

    def test_asset_class_not_allowed(self):
        limits = RiskLimits(allowed_asset_classes=[AssetClass.EQUITY, AssetClass.CASH])
        checker = PreTradeLimitChecker(limits)
        p = _portfolio(cash=100000)
        order = Order(asset=_btc(), side=OrderSide.BUY, quantity=0.1, filled_price=50000.0)
        result = checker.check(order, p)
        assert not result.passed
        assert any("Asset class" in v for v in result.violations)

    def test_min_cash_reserve(self):
        # Relax other limits so only cash constraint fires
        limits = RiskLimits(
            min_cash_pct=0.10,
            max_position_pct=1.0,
            max_single_trade_pct=1.0,
            max_concentration_pct=1.0,
        )
        checker = PreTradeLimitChecker(limits)
        # 100k portfolio, 10k cash. Buy 5k → cash drops to 5k = 5% < 10%
        p = _portfolio(cash=10000, spy_qty=200, spy_price=450.0)
        order = Order(asset=_spy(), side=OrderSide.BUY, quantity=11, filled_price=450.0)
        result = checker.check(order, p)
        assert not result.passed
        assert any("cash" in v.lower() for v in result.violations)

    def test_zero_portfolio_rejected(self):
        checker = PreTradeLimitChecker(RiskLimits())
        p = Portfolio(cash=0)
        order = Order(asset=_spy(), side=OrderSide.BUY, quantity=1, filled_price=450.0)
        result = checker.check(order, p)
        assert not result.passed

    def test_str_representation(self):
        checker = PreTradeLimitChecker(RiskLimits())
        p = _portfolio(cash=100000)
        order = Order(asset=_spy(), side=OrderSide.BUY, quantity=1, filled_price=450.0)
        result = checker.check(order, p)
        assert str(result) == "PASSED"


# ---- KillSwitch ----

class TestKillSwitch:
    def test_not_active_initially(self):
        ks = KillSwitch()
        assert not ks.is_active

    def test_check_allows_normal_operation(self):
        ks = KillSwitch(max_drawdown_pct=0.08)
        ks.initialize(100000)
        assert ks.check(99000)  # 1% drawdown, ok
        assert not ks.is_active

    def test_drawdown_triggers(self):
        ks = KillSwitch(max_drawdown_pct=0.08)
        ks.initialize(100000)
        assert not ks.check(91000)  # 9% drawdown
        assert ks.is_active
        assert "Drawdown" in ks.activation_reason

    def test_daily_loss_triggers(self):
        ks = KillSwitch(max_daily_loss_pct=0.03)
        ks.initialize(100000)
        assert not ks.check(96000)  # 4% daily loss
        assert ks.is_active
        assert "Daily loss" in ks.activation_reason

    def test_once_active_stays_active(self):
        ks = KillSwitch(max_drawdown_pct=0.08)
        ks.initialize(100000)
        ks.check(91000)  # triggers
        assert ks.is_active
        assert not ks.check(100000)  # even if value recovers, still halted

    def test_manual_reset(self):
        ks = KillSwitch(max_drawdown_pct=0.08)
        ks.initialize(100000)
        ks.check(91000)  # triggers
        assert ks.is_active

        ks.reset(95000, reason="reviewed and approved")
        assert not ks.is_active
        assert ks.check(95000)

    def test_hwm_updates(self):
        ks = KillSwitch(max_drawdown_pct=0.10)
        ks.initialize(100000)
        ks.check(110000)  # HWM moves up
        # Now 10% drawdown from 110k is 99k
        assert ks.check(100000)  # 9.1% from 110k, ok
        assert not ks.check(98000)  # 10.9% from 110k, triggers

    def test_start_new_day(self):
        ks = KillSwitch(max_daily_loss_pct=0.03)
        ks.initialize(100000)
        ks.check(98000)  # 2% daily loss, ok
        ks.start_new_day(98000)  # new day starts at 98k
        assert ks.check(97000)  # 1% from new day start, ok

    def test_event_bus_notification(self):
        bus = EventBus()
        events = []
        bus.subscribe(Topics.KILL_SWITCH_ACTIVATED, lambda e: events.append(e))

        ks = KillSwitch(max_drawdown_pct=0.08, event_bus=bus)
        ks.initialize(100000)
        ks.check(91000)

        assert len(events) == 1
        assert events[0].data["action"] == "activated"

    def test_status(self):
        ks = KillSwitch(max_drawdown_pct=0.08, max_daily_loss_pct=0.03)
        ks.initialize(100000)
        status = ks.status()
        assert status["active"] is False
        assert status["hwm"] == 100000
        assert status["max_drawdown_pct"] == 0.08

    def test_history(self):
        ks = KillSwitch(max_drawdown_pct=0.08)
        ks.initialize(100000)
        ks.check(91000)
        ks.reset(95000)

        assert len(ks.history) == 2
        assert ks.history[0]["action"] == "activated"
        assert ks.history[1]["action"] == "reset"
