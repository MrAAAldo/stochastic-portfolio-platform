"""Tests for the global (multi-market) kill switch."""

import pytest

from spp.core.events import EventBus, Topics
from spp.risk.global_kill_switch import GlobalKillSwitch


class TestGlobalKillSwitch:

    def test_initial_state_not_active(self):
        """Starts inactive — trading allowed."""
        gks = GlobalKillSwitch()
        assert not gks.is_active

    def test_update_market_value(self):
        """Market values are stored correctly."""
        gks = GlobalKillSwitch()
        gks.update_market_value("equity", 60_000)
        gks.update_market_value("crypto", 40_000)

        assert gks.market_values == {"equity": 60_000, "crypto": 40_000}
        assert gks.total_value == 100_000

    def test_check_normal(self):
        """Returns True when portfolio is within limits."""
        gks = GlobalKillSwitch(max_drawdown_pct=0.08)
        gks.initialize(100_000)

        gks.update_market_value("equity", 60_000)
        gks.update_market_value("crypto", 38_000)

        # Total = 98_000 → 2% drawdown from 100k, well within 8%
        assert gks.check() is True
        assert not gks.is_active

    def test_drawdown_triggers(self):
        """Kill switch triggers when total drawdown exceeds threshold."""
        gks = GlobalKillSwitch(max_drawdown_pct=0.10, max_daily_loss_pct=0.50)
        gks.initialize(100_000)

        # Total = 95_000 → 5% drawdown, within 10%
        gks.update_market_value("equity", 55_000)
        gks.update_market_value("crypto", 40_000)
        assert gks.check() is True  # 95k, ok

        gks.update_market_value("equity", 45_000)
        # Total = 85_000 → 15% drawdown from 100k, exceeds 10%
        assert gks.check() is False
        assert gks.is_active
        assert "Drawdown" in gks.activation_reason

    def test_daily_loss_triggers(self):
        """Kill switch triggers on daily loss exceeding threshold."""
        gks = GlobalKillSwitch(max_daily_loss_pct=0.03, max_drawdown_pct=0.50)
        gks.initialize(100_000)

        # Total = 96_000 → 4% daily loss, exceeds 3%
        gks.update_market_value("equity", 56_000)
        gks.update_market_value("crypto", 40_000)

        assert gks.check() is False
        assert gks.is_active
        assert "Daily loss" in gks.activation_reason

    def test_reset(self):
        """Manual reset re-enables trading."""
        gks = GlobalKillSwitch(max_drawdown_pct=0.08)
        gks.initialize(100_000)

        gks.update_market_value("equity", 45_000)
        gks.update_market_value("crypto", 45_000)
        gks.check()  # triggers (10% dd)
        assert gks.is_active

        gks.reset(90_000, reason="reviewed")
        assert not gks.is_active

        # After reset, normal values should be allowed
        gks.update_market_value("equity", 45_000)
        gks.update_market_value("crypto", 44_000)
        assert gks.check() is True  # 89k from 90k hwm = 1.1%, ok

    def test_three_markets_aggregate(self):
        """Three markets: aggregate value checked correctly."""
        gks = GlobalKillSwitch(max_drawdown_pct=0.10, max_daily_loss_pct=0.50)
        gks.initialize(150_000)

        gks.update_market_value("equity", 60_000)
        gks.update_market_value("crypto", 40_000)
        gks.update_market_value("forex", 40_000)
        # Total = 140_000 → 6.7% dd from 150k, ok
        assert gks.check() is True

        gks.update_market_value("crypto", 20_000)
        # Total = 120_000 → 20% dd from 150k
        assert gks.check() is False
        assert gks.is_active

    def test_status_dict(self):
        """status() returns correct structure."""
        gks = GlobalKillSwitch(max_drawdown_pct=0.08, max_daily_loss_pct=0.03)
        gks.initialize(100_000)
        gks.update_market_value("equity", 60_000)
        gks.update_market_value("crypto", 40_000)

        status = gks.status()
        assert status["active"] is False
        assert status["max_drawdown_pct"] == 0.08
        assert status["max_daily_loss_pct"] == 0.03
        assert status["market_values"] == {"equity": 60_000, "crypto": 40_000}
        assert status["total_value"] == 100_000
        assert "hwm" in status

    def test_once_active_stays_active(self):
        """Once triggered, stays halted even if values recover."""
        gks = GlobalKillSwitch(max_drawdown_pct=0.08)
        gks.initialize(100_000)

        gks.update_market_value("equity", 45_000)
        gks.update_market_value("crypto", 45_000)
        gks.check()  # triggers
        assert gks.is_active

        # Values recover
        gks.update_market_value("equity", 55_000)
        gks.update_market_value("crypto", 55_000)
        assert gks.check() is False  # still halted

    def test_history_tracking(self):
        """History records activations and resets."""
        gks = GlobalKillSwitch(max_drawdown_pct=0.08)
        gks.initialize(100_000)

        gks.update_market_value("equity", 45_000)
        gks.update_market_value("crypto", 45_000)
        gks.check()  # triggers
        gks.reset(90_000)

        assert len(gks.history) == 2
        assert gks.history[0]["action"] == "activated"
        assert gks.history[1]["action"] == "reset"

    def test_event_bus_notification(self):
        """EventBus is notified on activation."""
        bus = EventBus()
        events = []
        bus.subscribe(Topics.KILL_SWITCH_ACTIVATED, lambda e: events.append(e))

        gks = GlobalKillSwitch(max_drawdown_pct=0.08, event_bus=bus)
        gks.initialize(100_000)

        gks.update_market_value("equity", 45_000)
        gks.update_market_value("crypto", 45_000)
        gks.check()

        assert len(events) == 1
        assert events[0].data["action"] == "activated"
