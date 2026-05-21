"""Tests for the DailyRunner scheduler (mocked, no external deps needed)."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from spp.scheduler.daily_runner import DailyRunner


def _mock_orchestrator(result: dict | None = None) -> MagicMock:
    """Create a mock orchestrator with a run_cycle() method."""
    orch = MagicMock()
    orch.run_cycle.return_value = result or {
        "total_value": 105_000.0,
        "daily_pnl": 500.0,
        "daily_pnl_pct": 0.0048,
        "total_return_pct": 0.05,
        "market_values": {"equities": 80_000.0},
        "meta_weights": {"equities": 1.0},
        "trades": [],
        "kill_switch_status": "ok",
    }
    orch.status.return_value = {"active": True}
    return orch


def _mock_notifier(configured: bool = True) -> MagicMock:
    """Create a mock TelegramNotifier."""
    notifier = MagicMock()
    notifier.is_configured = configured
    notifier.send_daily_report.return_value = True
    notifier.send_alert.return_value = True
    return notifier


class TestDailyRunner:

    def test_run_once_calls_orchestrator(self):
        """run_once should call orchestrator.run_cycle()."""
        orch = _mock_orchestrator()
        runner = DailyRunner(orchestrator=orch)

        result = runner.run_once()

        orch.run_cycle.assert_called_once()
        assert result["total_value"] == 105_000.0

    def test_run_once_sends_notification(self):
        """run_once should send a daily report via notifier."""
        orch = _mock_orchestrator()
        notifier = _mock_notifier(configured=True)
        runner = DailyRunner(orchestrator=orch, notifier=notifier)

        runner.run_once()

        notifier.send_daily_report.assert_called_once()
        report_arg = notifier.send_daily_report.call_args[0][0]
        assert "total_value" in report_arg
        assert report_arg["total_value"] == 105_000.0

    def test_run_once_skips_notification_when_not_configured(self):
        """If notifier is not configured, no notification should be sent."""
        orch = _mock_orchestrator()
        notifier = _mock_notifier(configured=False)
        runner = DailyRunner(orchestrator=orch, notifier=notifier)

        runner.run_once()

        notifier.send_daily_report.assert_not_called()

    def test_run_once_no_notifier(self):
        """If no notifier is provided, run_once should still work."""
        orch = _mock_orchestrator()
        runner = DailyRunner(orchestrator=orch, notifier=None)

        result = runner.run_once()

        assert result["total_value"] == 105_000.0

    def test_run_count_increments(self):
        """run_count should increment after each successful run."""
        orch = _mock_orchestrator()
        runner = DailyRunner(orchestrator=orch)

        assert runner.run_count == 0
        runner.run_once()
        assert runner.run_count == 1
        runner.run_once()
        assert runner.run_count == 2

    def test_last_run_set(self):
        """last_run should be set after a successful run."""
        orch = _mock_orchestrator()
        runner = DailyRunner(orchestrator=orch)

        assert runner.last_run is None
        runner.run_once()
        assert runner.last_run is not None
        assert isinstance(runner.last_run, datetime)

    def test_status_dict(self):
        """status() should return a well-formed dict."""
        orch = _mock_orchestrator()
        runner = DailyRunner(
            orchestrator=orch,
            run_hour=14,
            run_minute=0,
            timezone_name="America/Mexico_City",
        )

        status = runner.status()

        assert status["last_run"] is None
        assert status["run_count"] == 0
        assert status["schedule"] == "14:00 America/Mexico_City"
        assert status["orchestrator_status"] == {"active": True}

    def test_status_after_run(self):
        """status() should reflect last_run after a run."""
        orch = _mock_orchestrator()
        runner = DailyRunner(orchestrator=orch)

        runner.run_once()

        status = runner.status()
        assert status["last_run"] is not None
        assert status["run_count"] == 1

    def test_should_run_correct_time(self):
        """_should_run should return True when time matches."""
        orch = _mock_orchestrator()
        runner = DailyRunner(
            orchestrator=orch,
            run_hour=14,
            run_minute=30,
            timezone_name="UTC",
        )

        # Create a datetime at exactly 14:30 UTC
        now = datetime(2026, 3, 15, 14, 30, 0, tzinfo=timezone.utc)
        assert runner._should_run(now) is True

    def test_should_run_wrong_time(self):
        """_should_run should return False when time doesn't match."""
        orch = _mock_orchestrator()
        runner = DailyRunner(
            orchestrator=orch,
            run_hour=14,
            run_minute=30,
            timezone_name="UTC",
        )

        # Wrong hour
        now = datetime(2026, 3, 15, 10, 30, 0, tzinfo=timezone.utc)
        assert runner._should_run(now) is False

        # Wrong minute
        now = datetime(2026, 3, 15, 14, 0, 0, tzinfo=timezone.utc)
        assert runner._should_run(now) is False

    def test_should_run_no_double_run(self):
        """_should_run should prevent double runs within 120 seconds."""
        orch = _mock_orchestrator()
        runner = DailyRunner(
            orchestrator=orch,
            run_hour=14,
            run_minute=30,
            timezone_name="UTC",
        )

        now = datetime(2026, 3, 15, 14, 30, 0, tzinfo=timezone.utc)
        # First check: should run
        assert runner._should_run(now) is True

        # Simulate a run
        runner._last_run = now
        runner._run_count = 1

        # Same minute: should NOT run again (within 120s)
        assert runner._should_run(now) is False

    def test_run_once_error_sends_alert(self):
        """If orchestrator raises, an alert should be sent."""
        orch = MagicMock()
        orch.run_cycle.side_effect = RuntimeError("Market data unavailable")
        notifier = _mock_notifier(configured=True)
        runner = DailyRunner(orchestrator=orch, notifier=notifier)

        result = runner.run_once()

        assert "error" in result
        assert "Market data unavailable" in result["error"]
        notifier.send_alert.assert_called_once()
        assert "Runner Error" in notifier.send_alert.call_args[0][0]

    def test_run_once_error_no_notifier(self):
        """Errors without a notifier should still return error dict."""
        orch = MagicMock()
        orch.run_cycle.side_effect = ValueError("bad config")
        runner = DailyRunner(orchestrator=orch)

        result = runner.run_once()

        assert "error" in result
        assert "bad config" in result["error"]

    @patch("spp.scheduler.daily_runner.time.sleep")
    def test_run_loop_max_iterations(self, mock_sleep):
        """run_loop with max_iterations should stop after N runs."""
        orch = _mock_orchestrator()
        runner = DailyRunner(
            orchestrator=orch,
            run_hour=14,
            run_minute=30,
            timezone_name="UTC",
        )

        # Patch _should_run to always return True
        runner._should_run = MagicMock(return_value=True)

        runner.run_loop(max_iterations=3)

        assert orch.run_cycle.call_count == 3
        assert runner.run_count == 3
