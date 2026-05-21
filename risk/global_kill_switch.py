"""Global kill switch — portfolio-wide emergency halt.

Aggregates value across all connected markets and delegates to the
standard KillSwitch for drawdown/daily-loss logic.  When triggered,
ALL markets are halted until a manual reset is performed.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from ..core.events import EventBus
from .kill_switch import KillSwitch

logger = logging.getLogger(__name__)


class GlobalKillSwitch:
    """Portfolio-wide kill switch aggregating all markets.

    Uses the same thresholds and logic as :class:`KillSwitch` but
    operates on the *total* portfolio value (sum of all market values).

    Usage:
        gks = GlobalKillSwitch(max_drawdown_pct=0.08)
        gks.initialize(100_000)
        gks.update_market_value("equity", 60_000)
        gks.update_market_value("crypto", 35_000)
        allowed = gks.check()  # checks 95_000 against thresholds
    """

    def __init__(
        self,
        max_drawdown_pct: float = 0.08,
        max_daily_loss_pct: float = 0.03,
        event_bus: Optional[EventBus] = None,
    ) -> None:
        self._ks = KillSwitch(
            max_drawdown_pct=max_drawdown_pct,
            max_daily_loss_pct=max_daily_loss_pct,
            event_bus=event_bus,
        )
        self._market_values: dict[str, float] = {}

    # ---- market value tracking --------------------------------------------

    def update_market_value(self, market_name: str, value: float) -> None:
        """Update the latest value for one market.

        Args:
            market_name: Identifier for the market (e.g. "equity", "crypto").
            value: Current total value for that market.
        """
        self._market_values[market_name] = value

    @property
    def market_values(self) -> dict[str, float]:
        """Current per-market values."""
        return dict(self._market_values)

    @property
    def total_value(self) -> float:
        """Sum of all market values."""
        return sum(self._market_values.values())

    # ---- delegated KillSwitch interface -----------------------------------

    def initialize(self, portfolio_value: float) -> None:
        """Set initial portfolio value. Call at system start."""
        self._ks.initialize(portfolio_value)

    def start_new_day(self, portfolio_value: float) -> None:
        """Reset daily tracking. Call at market open."""
        self._ks.start_new_day(portfolio_value)

    def check(self) -> bool:
        """Check global portfolio against thresholds.

        Sums all market values and delegates to the internal KillSwitch.

        Returns:
            True if trading is allowed, False if halted.
        """
        total = self.total_value
        return self._ks.check(total)

    def reset(self, new_portfolio_value: float, reason: str = "manual reset") -> None:
        """Manually reset the global kill switch to resume trading.

        This is intentionally a manual operation — never auto-reset.
        """
        self._ks.reset(new_portfolio_value, reason)

    @property
    def is_active(self) -> bool:
        """True if kill switch has been triggered — ALL trading is HALTED."""
        return self._ks.is_active

    @property
    def activation_reason(self) -> str:
        return self._ks.activation_reason

    @property
    def history(self) -> list[dict[str, Any]]:
        return self._ks.history

    def status(self) -> dict[str, Any]:
        """Get current global kill switch status."""
        base = self._ks.status()
        base["market_values"] = dict(self._market_values)
        base["total_value"] = self.total_value
        return base
