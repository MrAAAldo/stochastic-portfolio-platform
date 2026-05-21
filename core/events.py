"""Simple pub/sub event bus for decoupled component communication.

Events are plain strings with optional data payloads.
Handlers are async-compatible but run synchronously by default.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass
class Event:
    """An event with a topic, data payload, and timestamp."""

    topic: str
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __str__(self) -> str:
        return f"Event({self.topic}, {self.data})"


# Type alias for event handlers
EventHandler = Callable[[Event], None]


class EventBus:
    """Simple synchronous pub/sub event bus.

    Usage:
        bus = EventBus()
        bus.subscribe("order.filled", handle_fill)
        bus.publish("order.filled", {"order_id": "123", "price": 150.0})
    """

    def __init__(self) -> None:
        self._handlers: dict[str, list[EventHandler]] = defaultdict(list)
        self._history: list[Event] = []
        self._max_history: int = 1000

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        """Register a handler for a topic."""
        self._handlers[topic].append(handler)
        logger.debug("Subscribed %s to topic '%s'", handler.__name__, topic)

    def unsubscribe(self, topic: str, handler: EventHandler) -> None:
        """Remove a handler from a topic."""
        handlers = self._handlers.get(topic, [])
        if handler in handlers:
            handlers.remove(handler)

    def publish(self, topic: str, data: dict[str, Any] | None = None) -> None:
        """Publish an event to all subscribers of a topic."""
        event = Event(topic=topic, data=data or {})
        self._record(event)

        for handler in self._handlers.get(topic, []):
            try:
                handler(event)
            except Exception:
                logger.exception(
                    "Error in handler %s for event %s", handler.__name__, event
                )

    def _record(self, event: Event) -> None:
        self._history.append(event)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history :]

    @property
    def history(self) -> list[Event]:
        return list(self._history)

    def clear(self) -> None:
        """Remove all subscriptions and history."""
        self._handlers.clear()
        self._history.clear()


# Predefined event topics
class Topics:
    """Standard event topics used across the platform."""

    # Data events
    DATA_UPDATED = "data.updated"
    DATA_ERROR = "data.error"

    # Strategy events
    SIGNAL_GENERATED = "strategy.signal_generated"
    REBALANCE_TRIGGERED = "strategy.rebalance_triggered"

    # Order events
    ORDER_CREATED = "order.created"
    ORDER_SUBMITTED = "order.submitted"
    ORDER_FILLED = "order.filled"
    ORDER_CANCELLED = "order.cancelled"
    ORDER_REJECTED = "order.rejected"

    # Risk events
    RISK_LIMIT_BREACHED = "risk.limit_breached"
    RISK_WARNING = "risk.warning"
    KILL_SWITCH_ACTIVATED = "risk.kill_switch"
    KILL_SWITCH_RESET = "risk.kill_switch_reset"

    # Portfolio events
    PORTFOLIO_UPDATED = "portfolio.updated"
    POSITION_OPENED = "portfolio.position_opened"
    POSITION_CLOSED = "portfolio.position_closed"

    # System events
    SYSTEM_START = "system.start"
    SYSTEM_STOP = "system.stop"
    SYSTEM_ERROR = "system.error"

    # Agent events
    AGENT_TOOL_CALL = "agent.tool_call"
    AGENT_TOOL_RESULT = "agent.tool_result"
    AGENT_RESPONSE = "agent.response"
    AGENT_ERROR = "agent.error"
