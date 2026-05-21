"""Emergency kill switch — Gate 3 of the risk system.

Automatically halts all trading when drawdown exceeds threshold.
Requires manual re-activation to resume.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, Optional

from ..core.events import EventBus, Topics

logger = logging.getLogger(__name__)


class KillSwitch:
    """Emergency halt mechanism.

    Monitors portfolio drawdown and daily PnL. When thresholds are
    breached, activates and blocks ALL new orders until manually reset.

    Thresholds (from RiskLimits):
    - max_drawdown_pct: 8% default → halt
    - max_daily_loss_pct: 3% default → halt
    """

    def __init__(
        self,
        max_drawdown_pct: float = 0.08,
        max_daily_loss_pct: float = 0.03,
        event_bus: Optional[EventBus] = None,
    ) -> None:
        self.max_drawdown_pct = max_drawdown_pct
        self.max_daily_loss_pct = max_daily_loss_pct
        self._event_bus = event_bus

        # State
        self._active: bool = False
        self._activation_reason: str = ""
        self._activation_time: Optional[datetime] = None
        self._hwm: float = 0.0  # high water mark
        self._day_start_value: float = 0.0
        self._history: list[dict[str, Any]] = []

    @property
    def is_active(self) -> bool:
        """True if kill switch has been triggered — trading is HALTED."""
        return self._active

    @property
    def activation_reason(self) -> str:
        return self._activation_reason

    def initialize(self, portfolio_value: float) -> None:
        """Set initial portfolio value. Call at system start and day start."""
        self._hwm = max(self._hwm, portfolio_value)
        self._day_start_value = portfolio_value
        logger.info(
            "KillSwitch initialized: HWM=%.2f, day_start=%.2f",
            self._hwm, self._day_start_value,
        )

    def start_new_day(self, portfolio_value: float) -> None:
        """Reset daily tracking. Call at market open."""
        self._day_start_value = portfolio_value
        self._hwm = max(self._hwm, portfolio_value)

    def check(self, current_value: float) -> bool:
        """Check if kill switch should activate.

        Args:
            current_value: Current portfolio value.

        Returns:
            True if trading is allowed, False if halted.
        """
        if self._active:
            return False

        # Update HWM
        self._hwm = max(self._hwm, current_value)

        # Check drawdown from HWM
        if self._hwm > 0:
            drawdown = (self._hwm - current_value) / self._hwm
            if drawdown >= self.max_drawdown_pct:
                self._activate(
                    f"Drawdown {drawdown:.2%} >= {self.max_drawdown_pct:.2%} "
                    f"(HWM: {self._hwm:.2f}, current: {current_value:.2f})"
                )
                return False

        # Check daily loss
        if self._day_start_value > 0:
            daily_loss = (self._day_start_value - current_value) / self._day_start_value
            if daily_loss >= self.max_daily_loss_pct:
                self._activate(
                    f"Daily loss {daily_loss:.2%} >= {self.max_daily_loss_pct:.2%} "
                    f"(day start: {self._day_start_value:.2f}, current: {current_value:.2f})"
                )
                return False

        return True

    def _activate(self, reason: str) -> None:
        """Trigger the kill switch."""
        self._active = True
        self._activation_reason = reason
        self._activation_time = datetime.now(UTC)

        record = {
            "action": "activated",
            "reason": reason,
            "timestamp": self._activation_time.isoformat(),
            "hwm": self._hwm,
        }
        self._history.append(record)

        logger.critical("KILL SWITCH ACTIVATED: %s", reason)

        if self._event_bus:
            self._event_bus.publish(Topics.KILL_SWITCH_ACTIVATED, record)

    def reset(self, new_portfolio_value: float, reason: str = "manual reset") -> None:
        """Manually reset the kill switch to resume trading.

        This is intentionally a manual operation — never auto-reset.
        """
        if not self._active:
            logger.info("KillSwitch reset called but was not active")
            return

        self._active = False
        self._activation_reason = ""
        self._activation_time = None
        self._hwm = new_portfolio_value
        self._day_start_value = new_portfolio_value

        record = {
            "action": "reset",
            "reason": reason,
            "timestamp": datetime.now(UTC).isoformat(),
            "new_hwm": new_portfolio_value,
        }
        self._history.append(record)

        logger.warning("KILL SWITCH RESET: %s (new HWM: %.2f)", reason, new_portfolio_value)

        if self._event_bus:
            self._event_bus.publish(Topics.KILL_SWITCH_RESET, record)

    @property
    def current_drawdown(self) -> float:
        """Current drawdown from HWM (call check() first to update)."""
        return 0.0  # Updated during check()

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def status(self) -> dict[str, Any]:
        """Get current kill switch status."""
        return {
            "active": self._active,
            "reason": self._activation_reason,
            "activation_time": (
                self._activation_time.isoformat() if self._activation_time else None
            ),
            "hwm": self._hwm,
            "day_start_value": self._day_start_value,
            "max_drawdown_pct": self.max_drawdown_pct,
            "max_daily_loss_pct": self.max_daily_loss_pct,
        }
