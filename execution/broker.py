"""Abstract broker interface for order execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..core.models import Order, OrderStatus, Position


class Broker(ABC):
    """Abstract base for all broker implementations.

    Subclasses: SimulatedBroker, AlpacaBroker, CCXTBroker
    """

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def submit_order(self, order: Order) -> Order:
        """Submit an order for execution. Returns updated order with status."""
        ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order. Returns True if successful."""
        ...

    @abstractmethod
    def get_positions(self) -> dict[str, Position]:
        """Get current positions from broker."""
        ...

    @abstractmethod
    def get_cash(self) -> float:
        """Get current cash balance."""
        ...

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Check if broker connection is active."""
        ...
