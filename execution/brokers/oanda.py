"""OANDA forex broker implementation.

Supports paper (in-memory) and live trading via the oandapyV20 SDK.
Requires: pip install oandapyV20

Authentication:
    Set OANDA_ACCOUNT_ID and OANDA_ACCESS_TOKEN environment variables,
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
    Position,
)
from ..broker import Broker

logger = logging.getLogger(__name__)

_HAS_OANDA = False
try:
    import oandapyV20
    from oandapyV20.endpoints import orders as oanda_orders
    from oandapyV20.endpoints import positions as oanda_positions
    from oandapyV20.endpoints import accounts as oanda_accounts

    _HAS_OANDA = True
except ImportError:
    pass

# Try to use FOREX asset class if available, otherwise fall back to EQUITY
try:
    _FOREX_CLASS = AssetClass.FOREX  # type: ignore[attr-defined]
except AttributeError:
    _FOREX_CLASS = AssetClass.EQUITY

# OANDA order state --> SPP OrderStatus
_STATUS_MAP = {
    "PENDING": OrderStatus.PENDING,
    "FILLED": OrderStatus.FILLED,
    "TRIGGERED": OrderStatus.SUBMITTED,
    "CANCELLED": OrderStatus.CANCELLED,
}


class OANDABroker(Broker):
    """OANDA forex broker for paper and live trading.

    In paper mode (default), all execution is simulated in-memory.
    In live mode, orders are routed to the OANDA v20 REST API.

    Usage:
        broker = OANDABroker(paper=True)   # paper mode, no API needed
        broker = OANDABroker(
            account_id="101-001-...",
            access_token="your-token",
            paper=False,
            practice=True,
        )
    """

    def __init__(
        self,
        account_id: str = "",
        access_token: str = "",
        paper: bool = True,
        practice: bool = True,
        initial_cash: float = 100_000.0,
    ) -> None:
        self._account_id = account_id or os.environ.get("OANDA_ACCOUNT_ID", "")
        self._access_token = access_token or os.environ.get("OANDA_ACCESS_TOKEN", "")
        self._paper = paper
        self._practice = practice
        self._client = None

        # Paper mode state
        self._paper_cash = initial_cash
        self._paper_positions: dict[str, Position] = {}
        self._paper_orders: dict[str, Order] = {}

        if not paper:
            if not _HAS_OANDA:
                logger.warning(
                    "oandapyV20 not installed. Install with: pip install oandapyV20"
                )
                return

            if not self._access_token or not self._account_id:
                logger.warning(
                    "OANDA credentials not set. Set OANDA_ACCOUNT_ID and "
                    "OANDA_ACCESS_TOKEN environment variables."
                )
                return

            try:
                env = "practice" if practice else "live"
                self._client = oandapyV20.API(
                    access_token=self._access_token,
                    environment=env,
                )
                logger.info(
                    "OANDA broker connected (mode=%s, env=%s)",
                    "paper" if paper else "LIVE",
                    env,
                )
            except Exception:
                logger.exception("Failed to initialize OANDA broker")

    @property
    def name(self) -> str:
        return "oanda"

    @property
    def is_connected(self) -> bool:
        if self._paper:
            return True

        if self._client is None:
            return False

        try:
            endpoint = oanda_accounts.AccountDetails(
                accountID=self._account_id
            )
            self._client.request(endpoint)
            return True
        except (ConnectionError, TimeoutError, OSError, RuntimeError):
            return False

    def submit_order(self, order: Order) -> Order:
        """Submit an order. In paper mode, execute in-memory immediately."""
        if self._paper:
            return self._paper_submit(order)
        return self._live_submit(order)

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        if self._paper:
            return self._paper_cancel(order_id)
        return self._live_cancel(order_id)

    def get_positions(self) -> dict[str, Position]:
        """Get current open positions."""
        if self._paper:
            return dict(self._paper_positions)
        return self._live_positions()

    def get_cash(self) -> float:
        """Get current cash balance."""
        if self._paper:
            return self._paper_cash
        return self._live_cash()

    # ------------------------------------------------------------------
    # Paper mode helpers
    # ------------------------------------------------------------------

    def _paper_submit(self, order: Order) -> Order:
        """Execute order in-memory for paper trading."""
        price = order.filled_price or order.limit_price or 0.0
        if price <= 0:
            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": "No price available",
                    "updated_at": datetime.now(UTC),
                }
            )

        notional = order.quantity * price

        if order.side == OrderSide.BUY:
            if self._paper_cash < notional:
                return order.model_copy(
                    update={
                        "status": OrderStatus.REJECTED,
                        "reason": "Insufficient cash",
                        "updated_at": datetime.now(UTC),
                    }
                )
            self._paper_cash -= notional
            self._paper_add_position(order.asset, order.quantity, price)
        else:
            sym = order.asset.symbol
            if sym not in self._paper_positions:
                return order.model_copy(
                    update={
                        "status": OrderStatus.REJECTED,
                        "reason": f"No position in {sym}",
                        "updated_at": datetime.now(UTC),
                    }
                )
            self._paper_cash += notional
            self._paper_remove_position(sym, order.quantity)

        filled = order.model_copy(
            update={
                "status": OrderStatus.FILLED,
                "filled_quantity": order.quantity,
                "filled_price": price,
                "updated_at": datetime.now(UTC),
            }
        )
        self._paper_orders[str(filled.id)] = filled
        return filled

    def _paper_cancel(self, order_id: str) -> bool:
        """Cancel a paper order (only if still pending)."""
        if order_id in self._paper_orders:
            order = self._paper_orders[order_id]
            if order.status == OrderStatus.PENDING:
                self._paper_orders[order_id] = order.model_copy(
                    update={"status": OrderStatus.CANCELLED}
                )
                return True
        return False

    def _paper_add_position(
        self, asset: Asset, qty: float, price: float
    ) -> None:
        sym = asset.symbol
        if sym in self._paper_positions:
            old = self._paper_positions[sym]
            new_qty = old.quantity + qty
            new_avg = (old.avg_cost * old.quantity + price * qty) / new_qty
            self._paper_positions[sym] = Position(
                asset=asset,
                quantity=new_qty,
                avg_cost=new_avg,
                current_price=price,
            )
        else:
            self._paper_positions[sym] = Position(
                asset=asset,
                quantity=qty,
                avg_cost=price,
                current_price=price,
            )

    def _paper_remove_position(self, symbol: str, qty: float) -> None:
        if symbol not in self._paper_positions:
            return
        old = self._paper_positions[symbol]
        new_qty = old.quantity - qty
        if new_qty <= 0.001:
            del self._paper_positions[symbol]
        else:
            self._paper_positions[symbol] = Position(
                asset=old.asset,
                quantity=new_qty,
                avg_cost=old.avg_cost,
                current_price=old.current_price,
            )

    # ------------------------------------------------------------------
    # Live mode helpers
    # ------------------------------------------------------------------

    def _live_submit(self, order: Order) -> Order:
        """Submit order to OANDA v20 API."""
        if self._client is None:
            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": "OANDA broker not connected",
                    "updated_at": datetime.now(UTC),
                }
            )

        try:
            # OANDA uses positive/negative units for buy/sell
            units = order.quantity if order.side == OrderSide.BUY else -order.quantity

            order_data = {
                "order": {
                    "instrument": order.asset.symbol,
                    "units": str(int(units)),
                    "type": "MARKET",
                    "timeInForce": "FOK",
                }
            }

            endpoint = oanda_orders.OrderCreate(
                accountID=self._account_id, data=order_data
            )
            self._client.request(endpoint)
            response = endpoint.response

            # Parse fill from response
            if "orderFillTransaction" in response:
                fill = response["orderFillTransaction"]
                filled_price = abs(float(fill.get("price", 0)))
                return order.model_copy(
                    update={
                        "status": OrderStatus.FILLED,
                        "filled_quantity": order.quantity,
                        "filled_price": filled_price,
                        "updated_at": datetime.now(UTC),
                    }
                )

            # Order created but not yet filled
            if "orderCreateTransaction" in response:
                return order.model_copy(
                    update={
                        "status": OrderStatus.SUBMITTED,
                        "updated_at": datetime.now(UTC),
                    }
                )

            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": "Unknown OANDA response",
                    "updated_at": datetime.now(UTC),
                }
            )

        except Exception as e:
            logger.error("OANDA order failed: %s", e)
            return order.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "reason": str(e),
                    "updated_at": datetime.now(UTC),
                }
            )

    def _live_cancel(self, order_id: str) -> bool:
        """Cancel an order on OANDA."""
        if self._client is None:
            return False
        try:
            endpoint = oanda_orders.OrderCancel(
                accountID=self._account_id, orderID=order_id
            )
            self._client.request(endpoint)
            return True
        except (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError) as e:
            logger.error("Failed to cancel OANDA order %s: %s", order_id, e)
            return False

    def _live_positions(self) -> dict[str, Position]:
        """Fetch open positions from OANDA."""
        if self._client is None:
            return {}

        result: dict[str, Position] = {}
        try:
            endpoint = oanda_positions.OpenPositions(
                accountID=self._account_id
            )
            self._client.request(endpoint)
            for p in endpoint.response.get("positions", []):
                instrument = p["instrument"]
                long_units = float(p.get("long", {}).get("units", 0))
                short_units = float(p.get("short", {}).get("units", 0))
                net_units = long_units + short_units

                if abs(net_units) < 0.001:
                    continue

                avg_price = float(
                    p.get("long", {}).get("averagePrice", 0)
                    or p.get("short", {}).get("averagePrice", 0)
                )

                result[instrument] = Position(
                    asset=Asset(
                        symbol=instrument, asset_class=_FOREX_CLASS
                    ),
                    quantity=abs(net_units),
                    avg_cost=avg_price,
                    current_price=avg_price,
                )
        except (ConnectionError, TimeoutError, OSError, RuntimeError) as e:
            logger.error("Failed to get positions from OANDA: %s", e)

        return result

    def _live_cash(self) -> float:
        """Fetch account balance from OANDA."""
        if self._client is None:
            return 0.0
        try:
            endpoint = oanda_accounts.AccountDetails(
                accountID=self._account_id
            )
            self._client.request(endpoint)
            account = endpoint.response.get("account", {})
            return float(account.get("balance", 0.0))
        except (ConnectionError, TimeoutError, OSError, RuntimeError) as e:
            logger.error("Failed to get cash from OANDA: %s", e)
            return 0.0
