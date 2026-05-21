"""Simulated broker for backtesting and paper trading.

Executes orders instantly at the specified price with configurable slippage.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from ...core.models import (
    Asset,
    AssetClass,
    Order,
    OrderSide,
    OrderStatus,
    Position,
)
from ...portfolio.costs import CostModel
from ..broker import Broker

logger = logging.getLogger(__name__)


class SimulatedBroker(Broker):
    """In-memory simulated broker for backtesting."""

    def __init__(
        self,
        initial_cash: float = 100000.0,
        cost_model: CostModel | None = None,
    ) -> None:
        self._cash = initial_cash
        self._positions: dict[str, Position] = {}
        self._costs = cost_model or CostModel()
        self._connected = True

    @property
    def name(self) -> str:
        return "simulated"

    @property
    def is_connected(self) -> bool:
        return self._connected

    def submit_order(self, order: Order) -> Order:
        price = order.filled_price or order.limit_price or 0.0
        if price <= 0:
            return order.model_copy(update={"status": OrderStatus.REJECTED})

        cost = self._costs.estimate_cost(order.quantity, price)
        notional = order.quantity * price

        if order.side == OrderSide.BUY:
            if self._cash < notional + cost:
                return order.model_copy(update={"status": OrderStatus.REJECTED})
            self._cash -= notional + cost
            self._add_position(order.asset, order.quantity, price)
        else:
            self._cash += notional - cost
            self._remove_position(order.asset.symbol, order.quantity)

        return order.model_copy(
            update={
                "status": OrderStatus.FILLED,
                "filled_quantity": order.quantity,
                "filled_price": price,
                "updated_at": datetime.now(UTC),
            }
        )

    def cancel_order(self, order_id: str) -> bool:
        return False  # Simulated orders execute instantly

    def get_positions(self) -> dict[str, Position]:
        return dict(self._positions)

    def get_cash(self) -> float:
        return self._cash

    def _add_position(self, asset: Asset, qty: float, price: float) -> None:
        sym = asset.symbol
        if sym in self._positions:
            old = self._positions[sym]
            new_qty = old.quantity + qty
            new_avg = (old.avg_cost * old.quantity + price * qty) / new_qty
            self._positions[sym] = Position(
                asset=asset, quantity=new_qty, avg_cost=new_avg, current_price=price,
            )
        else:
            self._positions[sym] = Position(
                asset=asset, quantity=qty, avg_cost=price, current_price=price,
            )

    def _remove_position(self, symbol: str, qty: float) -> None:
        if symbol not in self._positions:
            return
        old = self._positions[symbol]
        new_qty = old.quantity - qty
        if new_qty <= 0.001:
            del self._positions[symbol]
        else:
            self._positions[symbol] = Position(
                asset=old.asset, quantity=new_qty, avg_cost=old.avg_cost,
                current_price=old.current_price,
            )
