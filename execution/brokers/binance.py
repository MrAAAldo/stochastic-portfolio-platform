"""Binance Futures broker implementation.

Supports paper trading (in-memory) and live trading via python-binance.
Requires: pip install python-binance

Authentication:
    Set BINANCE_API_KEY and BINANCE_SECRET_KEY environment variables,
    or pass them directly to the constructor.

Paper mode executes orders instantly in-memory (like SimulatedBroker).
Live mode forwards orders to Binance Futures (testnet or mainnet).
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

_HAS_BINANCE = False
try:
    from binance.client import Client as BinanceClient
    from binance.enums import (
        FUTURE_ORDER_TYPE_LIMIT,
        FUTURE_ORDER_TYPE_MARKET,
        ORDER_STATUS_CANCELED,
        ORDER_STATUS_EXPIRED,
        ORDER_STATUS_FILLED,
        ORDER_STATUS_NEW,
        ORDER_STATUS_PARTIALLY_FILLED,
        ORDER_STATUS_REJECTED,
        SIDE_BUY,
        SIDE_SELL,
        TIME_IN_FORCE_GTC,
    )

    _HAS_BINANCE = True
except ImportError:
    pass


# Binance order status --> SPP OrderStatus
_STATUS_MAP: dict[str, OrderStatus] = {
    "NEW": OrderStatus.SUBMITTED,
    "PARTIALLY_FILLED": OrderStatus.PARTIALLY_FILLED,
    "FILLED": OrderStatus.FILLED,
    "CANCELED": OrderStatus.CANCELLED,
    "EXPIRED": OrderStatus.CANCELLED,
    "REJECTED": OrderStatus.REJECTED,
    "PENDING_CANCEL": OrderStatus.SUBMITTED,
}


class BinanceFuturesBroker(Broker):
    """Binance Futures broker for paper and live crypto trading.

    Usage:
        broker = BinanceFuturesBroker(paper=True)    # in-memory paper mode
        broker = BinanceFuturesBroker(paper=False, testnet=True)  # live testnet
        broker = BinanceFuturesBroker(paper=False, testnet=False) # live mainnet
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        paper: bool = True,
        testnet: bool = True,
        initial_cash: float = 10_000.0,
    ) -> None:
        self._api_key = api_key or os.environ.get("BINANCE_API_KEY", "")
        self._secret_key = secret_key or os.environ.get("BINANCE_SECRET_KEY", "")
        self._paper = paper
        self._testnet = testnet
        self._client = None

        # Paper-mode state (in-memory, like SimulatedBroker)
        self._cash = initial_cash
        self._positions: dict[str, Position] = {}
        self._pending_orders: dict[str, Order] = {}

        if not paper:
            self._init_live_client()

    def _init_live_client(self) -> None:
        """Initialize the live Binance Futures client."""
        if not self._api_key or not self._secret_key:
            logger.warning(
                "Binance API keys not set. Set BINANCE_API_KEY and "
                "BINANCE_SECRET_KEY environment variables."
            )
            return

        if not _HAS_BINANCE:
            logger.warning(
                "python-binance not installed. "
                "Install with: pip install python-binance"
            )
            return

        try:
            self._client = BinanceClient(self._api_key, self._secret_key)
            if self._testnet:
                self._client.FUTURES_URL = (
                    "https://testnet.binancefuture.com/fapi"
                )
            logger.info(
                "Binance Futures broker connected (mode=%s)",
                "testnet" if self._testnet else "LIVE",
            )
        except Exception:
            logger.exception("Failed to initialize Binance Futures broker")

    # ------------------------------------------------------------------
    # Broker interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "binance_futures"

    @property
    def is_connected(self) -> bool:
        if self._paper:
            return True
        if self._client is None:
            return False
        try:
            self._client.futures_account()
            return True
        except (ConnectionError, TimeoutError, OSError, RuntimeError):
            return False

    def submit_order(self, order: Order) -> Order:
        if self._paper:
            return self._paper_submit(order)
        return self._live_submit(order)

    def cancel_order(self, order_id: str) -> bool:
        if self._paper:
            return self._paper_cancel(order_id)
        return self._live_cancel(order_id)

    def get_positions(self) -> dict[str, Position]:
        if self._paper:
            return dict(self._positions)
        return self._live_positions()

    def get_cash(self) -> float:
        if self._paper:
            return self._cash
        return self._live_cash()

    # ------------------------------------------------------------------
    # Paper-mode execution
    # ------------------------------------------------------------------

    def _paper_submit(self, order: Order) -> Order:
        """Execute an order instantly in-memory (paper mode)."""
        price = order.filled_price or order.limit_price or 0.0
        if price <= 0:
            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": "No valid price for paper execution",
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
        else:  # SELL
            self._cash += notional
            self._remove_position(order.asset.symbol, order.quantity)

        return order.model_copy(
            update={
                "status": OrderStatus.FILLED,
                "filled_quantity": order.quantity,
                "filled_price": price,
                "updated_at": datetime.now(UTC),
            }
        )

    def _paper_cancel(self, order_id: str) -> bool:
        """Cancel a pending paper order."""
        if order_id in self._pending_orders:
            del self._pending_orders[order_id]
            return True
        # In paper mode with instant fills, nothing is ever pending
        return True

    def _add_position(self, asset: Asset, qty: float, price: float) -> None:
        """Add to or create a position (paper mode)."""
        sym = asset.symbol
        # Ensure asset_class is CRYPTO
        crypto_asset = Asset(
            symbol=sym,
            name=asset.name,
            asset_class=AssetClass.CRYPTO,
            exchange="binance",
        )
        if sym in self._positions:
            old = self._positions[sym]
            new_qty = old.quantity + qty
            new_avg = (old.avg_cost * old.quantity + price * qty) / new_qty
            self._positions[sym] = Position(
                asset=crypto_asset,
                quantity=new_qty,
                avg_cost=new_avg,
                current_price=price,
            )
        else:
            self._positions[sym] = Position(
                asset=crypto_asset,
                quantity=qty,
                avg_cost=price,
                current_price=price,
            )

    def _remove_position(self, symbol: str, qty: float) -> None:
        """Reduce or close a position (paper mode)."""
        if symbol not in self._positions:
            return
        old = self._positions[symbol]
        new_qty = old.quantity - qty
        if new_qty <= 1e-9:
            del self._positions[symbol]
        else:
            self._positions[symbol] = Position(
                asset=old.asset,
                quantity=new_qty,
                avg_cost=old.avg_cost,
                current_price=old.current_price,
            )

    # ------------------------------------------------------------------
    # Live execution (python-binance SDK)
    # ------------------------------------------------------------------

    def _live_submit(self, order: Order) -> Order:
        """Submit an order to Binance Futures."""
        if self._client is None:
            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": "Binance Futures broker not connected",
                    "updated_at": datetime.now(UTC),
                }
            )

        try:
            side = SIDE_BUY if order.side == OrderSide.BUY else SIDE_SELL

            params: dict = {
                "symbol": order.asset.symbol.upper(),
                "side": side,
                "quantity": order.quantity,
            }

            if order.order_type == OrderType.LIMIT and order.limit_price:
                params["type"] = FUTURE_ORDER_TYPE_LIMIT
                params["price"] = str(order.limit_price)
                params["timeInForce"] = TIME_IN_FORCE_GTC
            else:
                params["type"] = FUTURE_ORDER_TYPE_MARKET

            result = self._client.futures_create_order(**params)

            filled_price = None
            if result.get("avgPrice"):
                filled_price = float(result["avgPrice"])

            return order.model_copy(
                update={
                    "status": _STATUS_MAP.get(
                        result.get("status", ""), OrderStatus.PENDING
                    ),
                    "filled_quantity": float(result.get("executedQty", 0)),
                    "filled_price": filled_price,
                    "updated_at": datetime.now(UTC),
                }
            )

        except Exception as e:
            logger.error("Binance Futures order failed: %s", e)
            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": str(e),
                    "updated_at": datetime.now(UTC),
                }
            )

    def _live_cancel(self, order_id: str) -> bool:
        """Cancel an open order on Binance Futures."""
        if self._client is None:
            return False
        try:
            # order_id is expected to be "SYMBOL:orderId"
            parts = order_id.split(":")
            if len(parts) == 2:
                self._client.futures_cancel_order(
                    symbol=parts[0], orderId=int(parts[1])
                )
            return True
        except (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError) as e:
            logger.error("Failed to cancel Binance order %s: %s", order_id, e)
            return False

    def _live_positions(self) -> dict[str, Position]:
        """Get open positions from Binance Futures."""
        if self._client is None:
            return {}
        positions: dict[str, Position] = {}
        try:
            for p in self._client.futures_position_information():
                qty = float(p.get("positionAmt", 0))
                if abs(qty) < 1e-9:
                    continue
                sym = p["symbol"]
                positions[sym] = Position(
                    asset=Asset(
                        symbol=sym,
                        asset_class=AssetClass.CRYPTO,
                        exchange="binance",
                    ),
                    quantity=abs(qty),
                    avg_cost=float(p.get("entryPrice", 0)),
                    current_price=float(p.get("markPrice", 0)),
                )
        except (ConnectionError, TimeoutError, OSError, RuntimeError) as e:
            logger.error("Failed to get positions from Binance: %s", e)
        return positions

    def _live_cash(self) -> float:
        """Get available USDT balance from Binance Futures."""
        if self._client is None:
            return 0.0
        try:
            account = self._client.futures_account()
            for asset in account.get("assets", []):
                if asset.get("asset") == "USDT":
                    return float(asset.get("availableBalance", 0))
            return float(account.get("availableBalance", 0))
        except (ConnectionError, TimeoutError, OSError, RuntimeError) as e:
            logger.error("Failed to get cash from Binance: %s", e)
            return 0.0
