"""Alpaca Markets broker implementation.

Supports both paper and live trading via the alpaca-py SDK.
Requires: pip install alpaca-py

Authentication:
    Set ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables,
    or pass them directly to the constructor.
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

# Alpaca status string --> SPP OrderStatus
_STATUS_MAP = {
    "new": OrderStatus.SUBMITTED,
    "accepted": OrderStatus.SUBMITTED,
    "pending_new": OrderStatus.PENDING,
    "partially_filled": OrderStatus.PARTIALLY_FILLED,
    "filled": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "expired": OrderStatus.CANCELLED,
    "rejected": OrderStatus.REJECTED,
    "pending_cancel": OrderStatus.SUBMITTED,
    "pending_replace": OrderStatus.SUBMITTED,
}


class AlpacaBroker(Broker):
    """Alpaca Markets broker for paper and live trading.

    Usage:
        broker = AlpacaBroker(paper=True)  # uses env vars
        broker = AlpacaBroker(api_key="...", secret_key="...", paper=True)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        paper: bool = True,
    ) -> None:
        self._api_key = api_key or os.environ.get("ALPACA_API_KEY", "")
        self._secret_key = secret_key or os.environ.get("ALPACA_SECRET_KEY", "")
        self._paper = paper
        self._client = None

        if not self._api_key or not self._secret_key:
            logger.warning(
                "Alpaca API keys not set. Set ALPACA_API_KEY and "
                "ALPACA_SECRET_KEY environment variables."
            )
            return

        try:
            from alpaca.trading.client import TradingClient

            self._client = TradingClient(
                self._api_key, self._secret_key, paper=paper,
            )
            logger.info(
                "Alpaca broker connected (mode=%s)",
                "paper" if paper else "LIVE",
            )
        except ImportError:
            logger.warning(
                "alpaca-py not installed. Install with: pip install alpaca-py"
            )
        except Exception:
            logger.exception("Failed to initialize Alpaca broker")

    @property
    def name(self) -> str:
        return "alpaca"

    @property
    def is_connected(self) -> bool:
        if self._client is None:
            return False
        try:
            self._client.get_account()
            return True
        except (ConnectionError, TimeoutError, OSError, RuntimeError):
            return False

    def submit_order(self, order: Order) -> Order:
        if self._client is None:
            return order.model_copy(update={
                "status": OrderStatus.REJECTED,
                "reason": "Alpaca broker not connected",
                "updated_at": datetime.now(UTC),
            })

        try:
            from alpaca.trading.enums import OrderSide as AlpacaSide, TimeInForce
            from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest
        except ImportError:
            return order.model_copy(update={
                "status": OrderStatus.REJECTED,
                "reason": "alpaca-py not installed",
                "updated_at": datetime.now(UTC),
            })

        side = AlpacaSide.BUY if order.side == OrderSide.BUY else AlpacaSide.SELL

        try:
            if order.order_type == OrderType.LIMIT and order.limit_price:
                req = LimitOrderRequest(
                    symbol=order.asset.symbol,
                    qty=order.quantity,
                    side=side,
                    time_in_force=TimeInForce.DAY,
                    limit_price=order.limit_price,
                )
            else:
                req = MarketOrderRequest(
                    symbol=order.asset.symbol,
                    qty=order.quantity,
                    side=side,
                    time_in_force=TimeInForce.DAY,
                )

            result = self._client.submit_order(order_data=req)

            filled_price = None
            if result.filled_avg_price is not None:
                filled_price = float(result.filled_avg_price)

            return order.model_copy(update={
                "status": _STATUS_MAP.get(
                    str(result.status), OrderStatus.PENDING
                ),
                "filled_quantity": float(result.filled_qty or 0),
                "filled_price": filled_price,
                "updated_at": datetime.now(UTC),
            })

        except Exception as e:
            logger.error("Alpaca order failed: %s", e)
            return order.model_copy(update={
                "status": OrderStatus.REJECTED,
                "reason": str(e),
                "updated_at": datetime.now(UTC),
            })

    def cancel_order(self, order_id: str) -> bool:
        if self._client is None:
            return False
        try:
            self._client.cancel_order_by_id(order_id)
            return True
        except (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError) as e:
            logger.error("Failed to cancel order %s: %s", order_id, e)
            return False

    def get_positions(self) -> dict[str, Position]:
        if self._client is None:
            return {}

        positions: dict[str, Position] = {}
        try:
            for p in self._client.get_all_positions():
                sym = p.symbol
                positions[sym] = Position(
                    asset=Asset(symbol=sym, asset_class=AssetClass.EQUITY),
                    quantity=float(p.qty),
                    avg_cost=float(p.avg_entry_price),
                    current_price=float(p.current_price),
                )
        except (ConnectionError, TimeoutError, OSError, RuntimeError) as e:
            logger.error("Failed to get positions from Alpaca: %s", e)

        return positions

    def get_cash(self) -> float:
        if self._client is None:
            return 0.0
        try:
            account = self._client.get_account()
            return float(account.cash)
        except (ConnectionError, TimeoutError, OSError, RuntimeError) as e:
            logger.error("Failed to get cash from Alpaca: %s", e)
            return 0.0

    def get_account_info(self) -> dict:
        """Get full account information (Alpaca-specific)."""
        if self._client is None:
            return {"error": "Not connected"}
        try:
            account = self._client.get_account()
            return {
                "account_number": account.account_number,
                "status": str(account.status),
                "cash": float(account.cash),
                "buying_power": float(account.buying_power),
                "equity": float(account.equity),
                "portfolio_value": float(account.portfolio_value),
                "currency": str(account.currency),
                "paper": self._paper,
            }
        except (ConnectionError, TimeoutError, OSError, RuntimeError) as e:
            return {"error": str(e)}
