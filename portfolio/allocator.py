"""Portfolio allocator — converts TargetAllocation to trade orders.

Compares current portfolio weights to target weights and generates
the minimum set of orders to reach the target.
"""

from __future__ import annotations

import logging
from typing import Optional

from ..core.models import (
    Asset,
    AssetClass,
    Order,
    OrderSide,
    Portfolio,
    TargetAllocation,
)

logger = logging.getLogger(__name__)


class Allocator:
    """Generates orders to move from current to target allocation.

    Handles:
    - Computing weight differences
    - Converting weight changes to share quantities
    - Respecting minimum trade sizes
    """

    def __init__(
        self,
        min_trade_value: float = 100.0,
        round_lots: bool = True,
    ) -> None:
        self._min_trade = min_trade_value
        self._round_lots = round_lots

    def generate_orders(
        self,
        portfolio: Portfolio,
        target: TargetAllocation,
        current_prices: dict[str, float],
        asset_registry: dict[str, Asset] | None = None,
    ) -> list[Order]:
        """Generate orders to reach target allocation.

        Args:
            portfolio: Current portfolio state
            target: Desired allocation weights
            current_prices: Current prices for each symbol
            asset_registry: Symbol -> Asset mapping (creates generic if missing)

        Returns:
            List of orders (sells first, then buys)
        """
        tv = portfolio.total_value
        if tv <= 0:
            logger.warning("Cannot allocate: portfolio value is zero")
            return []

        current_weights = portfolio.current_weights()
        orders: list[Order] = []

        # Process all symbols (both current holdings and targets)
        all_symbols = set(current_weights.keys()) | set(target.weights.keys())

        sells: list[Order] = []
        buys: list[Order] = []

        for symbol in all_symbols:
            current_w = current_weights.get(symbol, 0.0)
            target_w = target.weights.get(symbol, 0.0)
            diff = target_w - current_w

            if abs(diff) < 0.001:  # Less than 0.1% — skip
                continue

            price = current_prices.get(symbol)
            if price is None or price <= 0:
                logger.warning("No price for %s, skipping", symbol)
                continue

            # Convert weight difference to dollar amount then shares
            dollar_amount = abs(diff) * tv
            if dollar_amount < self._min_trade:
                continue

            quantity = dollar_amount / price
            if self._round_lots:
                quantity = max(1.0, round(quantity))

            asset = self._get_asset(symbol, asset_registry)

            if diff > 0:
                buys.append(Order(
                    asset=asset,
                    side=OrderSide.BUY,
                    quantity=quantity,
                    filled_price=price,
                    reason=f"rebalance: {current_w:.1%} → {target_w:.1%}",
                ))
            else:
                # Don't sell more than we hold
                held = portfolio.positions.get(symbol)
                if held:
                    quantity = min(quantity, held.quantity)
                if quantity > 0:
                    sells.append(Order(
                        asset=asset,
                        side=OrderSide.SELL,
                        quantity=quantity,
                        filled_price=price,
                        reason=f"rebalance: {current_w:.1%} → {target_w:.1%}",
                    ))

        # Sells first to free up cash
        return sells + buys

    @staticmethod
    def _get_asset(
        symbol: str, registry: dict[str, Asset] | None
    ) -> Asset:
        if registry and symbol in registry:
            return registry[symbol]
        return Asset(symbol=symbol, asset_class=AssetClass.EQUITY)
