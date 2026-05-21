"""Tests for the Telegram notification service (mocked, no bot token needed)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from spp.notifications.telegram import TelegramNotifier


class TestTelegramNotifier:

    def test_not_configured(self):
        """Missing token or chat_id means not configured; send returns False."""
        notifier = TelegramNotifier(bot_token="", chat_id="")
        assert notifier.is_configured is False
        assert notifier.send_message("test") is False

    def test_not_configured_missing_chat_id(self):
        notifier = TelegramNotifier(bot_token="tok123", chat_id="")
        assert notifier.is_configured is False

    def test_not_configured_missing_token(self):
        notifier = TelegramNotifier(bot_token="", chat_id="123")
        assert notifier.is_configured is False

    def test_is_configured(self):
        notifier = TelegramNotifier(bot_token="tok123", chat_id="456")
        assert notifier.is_configured is True

    @patch("spp.notifications.telegram.requests")
    def test_send_message_mock(self, mock_requests):
        """Verify send_message calls Telegram API with correct payload."""
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_requests.post.return_value = mock_response

        notifier = TelegramNotifier(bot_token="tok123", chat_id="456")
        result = notifier.send_message("Hello SPP!")

        assert result is True
        mock_requests.post.assert_called_once()

        # Verify URL contains the bot token
        call_args = mock_requests.post.call_args
        url = call_args[0][0] if call_args[0] else call_args[1].get("url", "")
        assert "tok123" in url
        assert "sendMessage" in url

        # Verify payload
        payload = call_args[1].get("json", {})
        assert payload["chat_id"] == "456"
        assert payload["text"] == "Hello SPP!"
        assert payload["parse_mode"] == "HTML"

    @patch("spp.notifications.telegram.requests")
    def test_send_daily_report_mock(self, mock_requests):
        """Verify daily report formatting and sending."""
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_requests.post.return_value = mock_response

        notifier = TelegramNotifier(bot_token="tok123", chat_id="456")
        report = {
            "date": "2026-03-15",
            "total_value": 105_000.0,
            "daily_pnl": 500.0,
            "daily_pnl_pct": 0.0048,
            "total_return_pct": 0.05,
            "market_values": {"equities": 80_000.0, "prediction": 25_000.0},
            "meta_weights": {"equities": 0.76, "prediction": 0.24},
            "trades_today": [
                {"side": "buy", "quantity": 10.0, "symbol": "SPY", "price": 500.0},
            ],
            "kill_switch": "ok",
        }
        result = notifier.send_daily_report(report)

        assert result is True
        mock_requests.post.assert_called_once()

        # Verify the message text contains key report data
        call_args = mock_requests.post.call_args
        payload = call_args[1].get("json", {})
        text = payload.get("text", "")
        assert "Daily Trading Report" in text
        assert "2026-03-15" in text
        assert "$105,000.00" in text
        assert "Risk Status" in text
        assert "SPY" in text

    @patch("spp.notifications.telegram.requests")
    def test_send_daily_report_kill_switch_triggered(self, mock_requests):
        """Kill switch alert should appear in report."""
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_requests.post.return_value = mock_response

        notifier = TelegramNotifier(bot_token="tok123", chat_id="456")
        report = {
            "date": "2026-03-15",
            "total_value": 90_000.0,
            "daily_pnl": -5_000.0,
            "daily_pnl_pct": -0.05,
            "total_return_pct": -0.10,
            "kill_switch": "triggered: drawdown exceeded 8%",
        }
        result = notifier.send_daily_report(report)

        assert result is True
        call_args = mock_requests.post.call_args
        payload = call_args[1].get("json", {})
        text = payload.get("text", "")
        assert "Kill Switch" in text

    @patch("spp.notifications.telegram.requests")
    def test_send_alert_mock(self, mock_requests):
        """Verify alert formatting."""
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_requests.post.return_value = mock_response

        notifier = TelegramNotifier(bot_token="tok123", chat_id="456")
        result = notifier.send_alert("Drawdown Warning", "Portfolio down 5%")

        assert result is True
        call_args = mock_requests.post.call_args
        payload = call_args[1].get("json", {})
        text = payload.get("text", "")
        assert "ALERT" in text
        assert "Drawdown Warning" in text
        assert "Portfolio down 5%" in text

    @patch("spp.notifications.telegram.requests")
    def test_send_failure_returns_false(self, mock_requests):
        """Network errors should return False, not raise."""
        mock_requests.post.side_effect = ConnectionError("Network error")

        notifier = TelegramNotifier(bot_token="tok123", chat_id="456")
        result = notifier.send_message("test")

        assert result is False

    @patch("spp.notifications.telegram.requests")
    def test_send_http_error_returns_false(self, mock_requests):
        """HTTP errors should return False."""
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = Exception("429 Too Many Requests")
        mock_requests.post.return_value = mock_response

        notifier = TelegramNotifier(bot_token="tok123", chat_id="456")
        result = notifier.send_message("test")

        assert result is False
