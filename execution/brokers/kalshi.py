"""Kalshi prediction market broker implementation.

Supports paper trading (in-memory) and live trading via kalshi-python SDK.
Kalshi is CFTC-regulated; uses demo API for paper trading.

Only limit orders are supported (CLOB-based matching).

Authentication:
    Set KALSHI_EMAIL and KALSHI_PASSWORD environment variables,
    or pass them directly to the constructor.

Requires (live mode only): pip install kalshi-python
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

# Try to import the Kalshi SDK
_HAS_KALSHI = False
try:
    import kalshi_python  # type: ignore[import-untyped]

    _HAS_KALSHI = True
except ImportError:
    pass

# Kalshi order status strings --> SPP OrderStatus
_STATUS_MAP = {
    "resting": OrderStatus.SUBMITTED,
    "pending": OrderStatus.PENDING,
    "executed": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "cancelled": OrderStatus.CANCELLED,
}


class KalshiBroker(Broker):
    """Kalshi prediction market broker.

    Two modes:
    - paper (default): In-memory position and cash tracking, simulates
      fills at the limit price immediately.
    - live: Uses kalshi-python SDK with REST API authentication.

    Usage:
        broker = KalshiBroker(paper=True)
        broker = KalshiBroker(
            email="...", password="...", paper=False, demo=True,
        )
    """

    def __init__(
        self,
        email: Optional[str] = None,
        password: Optional[str] = None,
        paper: bool = True,
        demo: bool = True,
        initial_cash: float = 10_000.0,
    ) -> None:
        self._email = email or os.environ.get("KALSHI_EMAIL", "")
        self._password = password or os.environ.get("KALSHI_PASSWORD", "")
        self._paper = paper
        self._demo = demo
        self._client = None

        # Paper mode state
        self._cash: float = initial_cash
        self._positions: dict[str, Position] = {}
        self._orders: dict[str, Order] = {}

        # Base URL for API requests
        self._base_url = (
            "https://demo-api.kalshi.co/trade-api/v2"
            if demo
            else "https://trading-api.kalshi.com/trade-api/v2"
        )
        self._token = ""

        if not paper:
            self._init_live_client()

    def _init_live_client(self) -> None:
        """Initialize the live Kalshi client."""
        if not self._email or not self._password:
            logger.warning(
                "Kalshi credentials not set. Set KALSHI_EMAIL and "
                "KALSHI_PASSWORD environment variables."
            )
            return

        if not _HAS_KALSHI:
            # Fallback: authenticate via REST
            try:
                self._authenticate_rest()
            except Exception:
                logger.warning(
                    "kalshi-python not installed and REST auth failed. "
                    "Install with: pip install kalshi-python"
                )
            return

        try:
            config = kalshi_python.Configuration()
            config.host = self._base_url
            self._client = kalshi_python.ApiInstance(
                email=self._email,
                password=self._password,
                configuration=config,
            )
            logger.info(
                "Kalshi broker connected (mode=%s, demo=%s)",
                "paper" if self._paper else "LIVE",
                self._demo,
            )
        except Exception:
            logger.exception("Failed to initialize Kalshi client")

    def _authenticate_rest(self) -> None:
        """Authenticate via REST API and obtain a token."""
        import requests

        url = f"{self._base_url}/login"
        payload = {"email": self._email, "password": self._password}
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        self._token = data.get("token", "")
        if self._token:
            logger.info("Kalshi REST authentication successful")

    # ------------------------------------------------------------------
    # Broker interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "kalshi"

    @property
    def is_connected(self) -> bool:
        if self._paper:
            return True
        return self._client is not None or bool(self._token)

    def submit_order(self, order: Order) -> Order:
        """Submit a limit order. Market orders are rejected (CLOB only)."""
        # Kalshi CLOB only supports limit orders
        if order.order_type != OrderType.LIMIT:
            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": "Kalshi CLOB only supports limit orders",
                    "updated_at": datetime.now(UTC),
                }
            )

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
            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": "Invalid limit price",
                    "updated_at": datetime.now(UTC),
                }
            )

        notional = order.quantity * price

        if order.side == OrderSide.BUY:
            if self._cash < notional:
                return order.model_copy(
                    update={
                        "status": OrderStatus.REJECTED,
                        "reason": "Insufficient cash",
                        "updated_at": datetime.now(UTC),
                    }
                )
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

        filled = order.model_copy(
            update={
                "status": OrderStatus.FILLED,
                "filled_quantity": order.quantity,
                "filled_price": price,
                "updated_at": datetime.now(UTC),
            }
        )

        self._orders[str(order.id)] = filled
        return filled

    def _cancel_paper(self, order_id: str) -> bool:
        if order_id in self._orders:
            existing = self._orders[order_id]
            if existing.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED):
                self._orders[order_id] = existing.model_copy(
                    update={
                        "status": OrderStatus.CANCELLED,
                        "updated_at": datetime.now(UTC),
                    }
                )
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
        """Submit order via Kalshi REST API or SDK."""
        if self._client is None and not self._token:
            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": "Kalshi broker not connected",
                    "updated_at": datetime.now(UTC),
                }
            )

        try:
            side_str = "yes" if order.side == OrderSide.BUY else "no"

            if self._client is not None:
                # SDK path
                result = self._client.create_order(
                    ticker=order.asset.symbol,
                    side=side_str,
                    count=int(order.quantity),
                    yes_price=int((order.limit_price or 0) * 100),
                    type="limit",
                )
                status_str = result.get("status", "").lower()
            else:
                # REST fallback
                import requests

                url = f"{self._base_url}/portfolio/orders"
                headers = {"Authorization": f"Bearer {self._token}"}
                payload = {
                    "ticker": order.asset.symbol,
                    "side": side_str,
                    "count": int(order.quantity),
                    "yes_price": int((order.limit_price or 0) * 100),
                    "type": "limit",
                    "action": "buy" if order.side == OrderSide.BUY else "sell",
                }
                resp = requests.post(
                    url, json=payload, headers=headers, timeout=30
                )
                resp.raise_for_status()
                result = resp.json().get("order", {})
                status_str = result.get("status", "").lower()

            mapped_status = _STATUS_MAP.get(status_str, OrderStatus.PENDING)

            filled_price = None
            filled_qty = 0.0
            if mapped_status == OrderStatus.FILLED:
                filled_price = order.limit_price
                filled_qty = order.quantity

            return order.model_copy(
                update={
                    "status": mapped_status,
                    "filled_quantity": filled_qty,
                    "filled_price": filled_price,
                    "updated_at": datetime.now(UTC),
                }
            )

        except Exception as exc:
            logger.error("Kalshi order failed: %s", exc)
            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": str(exc),
                    "updated_at": datetime.now(UTC),
                }
            )

    def _cancel_live(self, order_id: str) -> bool:
        if self._client is None and not self._token:
            return False
        try:
            if self._client is not None:
                self._client.cancel_order(order_id)
            else:
                import requests

                url = f"{self._base_url}/portfolio/orders/{order_id}"
                headers = {"Authorization": f"Bearer {self._token}"}
                resp = requests.delete(url, headers=headers, timeout=30)
                resp.raise_for_status()
            return True
        except Exception as exc:
            logger.error(
                "Failed to cancel Kalshi order %s: %s", order_id, exc
            )
            return False

    def _get_live_positions(self) -> dict[str, Position]:
        if self._client is None and not self._token:
            return {}
        try:
            if self._client is not None:
                result = self._client.get_positions()
                market_positions = (
                    result.get("market_positions", [])
                    if isinstance(result, dict)
                    else []
                )
            else:
                import requests

                url = f"{self._base_url}/portfolio/positions"
                headers = {"Authorization": f"Bearer {self._token}"}
                resp = requests.get(url, headers=headers, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                market_positions = data.get("market_positions", [])

            positions: dict[str, Position] = {}
            for mp in market_positions:
                ticker = mp.get("ticker", "")
                qty = float(mp.get("total_traded", mp.get("position", 0)))
                if qty > 0:
                    positions[ticker] = Position(
                        asset=Asset(
                            symbol=ticker,
                            asset_class=AssetClass.PREDICTION,
                            exchange="kalshi",
                        ),
                        quantity=qty,
                        avg_cost=float(
                            mp.get("realized_pnl", 0)
                        ),  # approximation
                        current_price=float(mp.get("market_value", 0)),
                    )
            return positions
        except Exception as exc:
            logger.error("Failed to get Kalshi positions: %s", exc)
            return {}

    def _get_live_cash(self) -> float:
        if self._client is None and not self._token:
            return 0.0
        try:
            if self._client is not None:
                result = self._client.get_balance()
                balance = result.get("balance", 0) if isinstance(result, dict) else 0
            else:
                import requests

                url = f"{self._base_url}/portfolio/balance"
                headers = {"Authorization": f"Bearer {self._token}"}
                resp = requests.get(url, headers=headers, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                balance = data.get("balance", 0)
            return float(balance) / 100.0  # cents to dollars
        except Exception as exc:
            logger.error("Failed to get Kalshi cash: %s", exc)
            return 0.0
