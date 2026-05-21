"""Polymarket CLOB broker implementation.

Supports paper trading (in-memory) and live trading via py-clob-client.
Polymarket only supports limit orders (CLOB-based matching).

Authentication (live mode):
    Set POLYMARKET_API_KEY and POLYMARKET_PRIVATE_KEY environment variables,
    or pass them directly to the constructor.

Requires (live mode only): pip install py-clob-client
"""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from typing import Optional

from ...core.models import (
    Asset,
    AssetClass,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)
from ..broker import Broker

logger = logging.getLogger(__name__)

# Try to import the Polymarket CLOB client SDK
_HAS_CLOB_CLIENT = False
try:
    from py_clob_client.client import ClobClient  # type: ignore[import-untyped]

    _HAS_CLOB_CLIENT = True
except ImportError:
    pass

# Polymarket order status strings --> SPP OrderStatus
_STATUS_MAP = {
    "live": OrderStatus.SUBMITTED,
    "matched": OrderStatus.FILLED,
    "delayed": OrderStatus.PENDING,
    "canceled": OrderStatus.CANCELLED,
    "cancelled": OrderStatus.CANCELLED,
    "expired": OrderStatus.CANCELLED,
    "rejected": OrderStatus.REJECTED,
}


class PolymarketBroker(Broker):
    """Polymarket CLOB broker for prediction market trading.

    Two modes:
    - paper (default): In-memory position and cash tracking, simulates
      fills at the limit price immediately.
    - live: Uses py-clob-client ClobClient to submit real orders.

    Usage:
        broker = PolymarketBroker(paper=True)
        broker = PolymarketBroker(
            api_key="...", private_key="...", paper=False,
        )
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        private_key: Optional[str] = None,
        paper: bool = True,
        initial_cash: float = 10_000.0,
        chain_id: int = 137,
    ) -> None:
        self._api_key = api_key or os.environ.get("POLYMARKET_API_KEY", "")
        self._private_key = private_key or os.environ.get(
            "POLYMARKET_PRIVATE_KEY", ""
        )
        self._paper = paper
        self._chain_id = chain_id
        self._client = None

        # Paper mode state
        self._cash: float = initial_cash
        self._positions: dict[str, Position] = {}
        self._orders: dict[str, Order] = {}

        if not paper:
            self._init_live_client()

    def _init_live_client(self) -> None:
        """Initialize the live ClobClient."""
        if not self._api_key or not self._private_key:
            logger.warning(
                "Polymarket credentials not set. Set POLYMARKET_API_KEY and "
                "POLYMARKET_PRIVATE_KEY environment variables."
            )
            return

        if not _HAS_CLOB_CLIENT:
            logger.warning(
                "py-clob-client not installed. "
                "Install with: pip install py-clob-client"
            )
            return

        try:
            self._client = ClobClient(
                "https://clob.polymarket.com",
                key=self._api_key,
                chain_id=self._chain_id,
                signature_type=2,
                funder=self._private_key,
            )
            logger.info("Polymarket live broker connected (chain_id=%d)", self._chain_id)
        except Exception:
            logger.exception("Failed to initialize Polymarket CLOB client")

    # ------------------------------------------------------------------
    # Broker interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "polymarket"

    @property
    def is_connected(self) -> bool:
        if self._paper:
            return True
        return self._client is not None

    def submit_order(self, order: Order) -> Order:
        """Submit a limit order. Market orders are rejected (CLOB only)."""
        # Polymarket CLOB only supports limit orders
        if order.order_type != OrderType.LIMIT:
            return order.model_copy(update={
                "status": OrderStatus.REJECTED,
                "reason": "Polymarket CLOB only supports limit orders",
                "updated_at": datetime.now(UTC),
            })

        if self._paper:
            return self._submit_paper(order)

        return self._submit_live(order)

    def cancel_order(self, order_id: str) -> bool:
        if self._paper:
            return self._cancel_paper(order_id)
        return self._cancel_live(order_id)

    def get_positions(self) -> dict[str, Position]:
        if self._paper:
            return dict(self._positions)
        return self._get_live_positions()

    def get_cash(self) -> float:
        if self._paper:
            return self._cash
        return self._get_live_cash()

    # ------------------------------------------------------------------
    # Paper mode
    # ------------------------------------------------------------------

    def _submit_paper(self, order: Order) -> Order:
        """Simulate fill at limit price in paper mode."""
        price = order.limit_price
        if price is None or price <= 0:
            return order.model_copy(update={
                "status": OrderStatus.REJECTED,
                "reason": "Invalid limit price",
                "updated_at": datetime.now(UTC),
            })

        notional = order.quantity * price

        if order.side == OrderSide.BUY:
            if self._cash < notional:
                return order.model_copy(update={
                    "status": OrderStatus.REJECTED,
                    "reason": "Insufficient cash",
                    "updated_at": datetime.now(UTC),
                })
            self._cash -= notional
            self._add_position(order.asset, order.quantity, price)
        else:
            # Sell: add cash, reduce position
            sym = order.asset.symbol
            if sym in self._positions:
                held = self._positions[sym].quantity
                sell_qty = min(order.quantity, held)
            else:
                sell_qty = order.quantity  # short sell
            self._cash += sell_qty * price
            self._remove_position(order.asset.symbol, sell_qty)

        filled = order.model_copy(update={
            "status": OrderStatus.FILLED,
            "filled_quantity": order.quantity,
            "filled_price": price,
            "updated_at": datetime.now(UTC),
        })

        self._orders[str(order.id)] = filled
        return filled

    def _cancel_paper(self, order_id: str) -> bool:
        if order_id in self._orders:
            existing = self._orders[order_id]
            if existing.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED):
                self._orders[order_id] = existing.model_copy(update={
                    "status": OrderStatus.CANCELLED,
                    "updated_at": datetime.now(UTC),
                })
                return True
        return False

    def _add_position(self, asset: Asset, qty: float, price: float) -> None:
        sym = asset.symbol
        if sym in self._positions:
            old = self._positions[sym]
            new_qty = old.quantity + qty
            new_avg = (old.avg_cost * old.quantity + price * qty) / new_qty
            self._positions[sym] = Position(
                asset=asset,
                quantity=new_qty,
                avg_cost=new_avg,
                current_price=price,
            )
        else:
            self._positions[sym] = Position(
                asset=asset,
                quantity=qty,
                avg_cost=price,
                current_price=price,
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
                asset=old.asset,
                quantity=new_qty,
                avg_cost=old.avg_cost,
                current_price=old.current_price,
            )

    # ------------------------------------------------------------------
    # Live mode
    # ------------------------------------------------------------------

    def _submit_live(self, order: Order) -> Order:
        """Submit order via Polymarket ClobClient."""
        if self._client is None:
            return order.model_copy(update={
                "status": OrderStatus.REJECTED,
                "reason": "Polymarket CLOB client not connected",
                "updated_at": datetime.now(UTC),
            })

        try:
            side_str = "BUY" if order.side == OrderSide.BUY else "SELL"

            result = self._client.create_and_post_order({
                "tokenID": order.asset.symbol,
                "price": order.limit_price,
                "size": order.quantity,
                "side": side_str,
            })

            status_str = result.get("status", "").lower()
            mapped_status = _STATUS_MAP.get(status_str, OrderStatus.PENDING)

            filled_price = None
            filled_qty = 0.0
            if mapped_status == OrderStatus.FILLED:
                filled_price = order.limit_price
                filled_qty = order.quantity

            return order.model_copy(update={
                "status": mapped_status,
                "filled_quantity": filled_qty,
                "filled_price": filled_price,
                "updated_at": datetime.now(UTC),
            })

        except Exception as exc:
            logger.error("Polymarket order failed: %s", exc)
            return order.model_copy(update={
                "status": OrderStatus.REJECTED,
                "reason": str(exc),
                "updated_at": datetime.now(UTC),
            })

    def _cancel_live(self, order_id: str) -> bool:
        if self._client is None:
            return False
        try:
            self._client.cancel(order_id)
            return True
        except Exception as exc:
            logger.error("Failed to cancel Polymarket order %s: %s", order_id, exc)
            return False

    def _get_live_positions(self) -> dict[str, Position]:
        if self._client is None:
            return {}
        try:
            balances = self._client.get_balances()
            positions: dict[str, Position] = {}
            if isinstance(balances, dict):
                for token_id, balance in balances.items():
                    qty = float(balance.get("size", balance.get("balance", 0)))
                    if qty > 0:
                        positions[token_id] = Position(
                            asset=Asset(
                                symbol=token_id,
                                asset_class=AssetClass.PREDICTION,
                                exchange="polymarket",
                            ),
                            quantity=qty,
                            avg_cost=float(balance.get("avg_price", 0)),
                            current_price=float(balance.get("price", 0)),
                        )
            return positions
        except Exception as exc:
            logger.error("Failed to get Polymarket positions: %s", exc)
            return {}

    def _get_live_cash(self) -> float:
        if self._client is None:
            return 0.0
        try:
            balances = self._client.get_balances()
            if isinstance(balances, dict):
                usdc = balances.get("USDC", balances.get("usdc", {}))
                return float(usdc.get("balance", 0))
            return 0.0
        except Exception as exc:
            logger.error("Failed to get Polymarket cash: %s", exc)
            return 0.0
