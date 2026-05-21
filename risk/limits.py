"""Pre-trade risk limit checker.

Gate 1 of the 3-gate risk system. Every order must pass these checks
before submission to any broker.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from ..core.models import Order, OrderSide, Portfolio, RiskLimits

logger = logging.getLogger(__name__)


@dataclass
class LimitCheckResult:
    """Result of a pre-trade limit check."""

    passed: bool
    violations: list[str]

    def __bool__(self) -> bool:
        return self.passed

    def __str__(self) -> str:
        if self.passed:
            return "PASSED"
        return f"REJECTED: {'; '.join(self.violations)}"


class PreTradeLimitChecker:
    """Validates orders against risk limits before execution.

    Checks:
    - Max single trade size (% of portfolio)
    - Max position concentration (% of portfolio)
    - Max leverage
    - Long-only constraint
    - Asset class allowed
    - Min cash reserve
    - Max number of assets
    """

    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits

    def check(self, order: Order, portfolio: Portfolio) -> LimitCheckResult:
        """Run all pre-trade checks on an order.

        Args:
            order: The order to validate.
            portfolio: Current portfolio state.

        Returns:
            LimitCheckResult with pass/fail and violation details.
        """
        violations: list[str] = []
        tv = portfolio.total_value

        if tv <= 0:
            return LimitCheckResult(passed=False, violations=["Portfolio value is zero or negative"])

        # 1. Max single trade size
        trade_pct = order.notional / tv if order.notional > 0 else 0
        if trade_pct > self.limits.max_single_trade_pct:
            violations.append(
                f"Trade size {trade_pct:.1%} exceeds limit {self.limits.max_single_trade_pct:.1%}"
            )

        # 2. Max position concentration (post-trade)
        current_weight = portfolio.position_weight(order.asset.symbol)
        if order.side == OrderSide.BUY:
            new_weight = current_weight + (order.notional / tv)
        else:
            new_weight = current_weight - (order.notional / tv)

        if abs(new_weight) > self.limits.max_position_pct:
            violations.append(
                f"Post-trade position {abs(new_weight):.1%} exceeds limit "
                f"{self.limits.max_position_pct:.1%}"
            )

        # 3. Long-only constraint
        if self.limits.long_only and order.side == OrderSide.SELL:
            current_qty = 0.0
            if order.asset.symbol in portfolio.positions:
                current_qty = portfolio.positions[order.asset.symbol].quantity
            if order.quantity > current_qty:
                violations.append(
                    f"Short selling not allowed (selling {order.quantity}, "
                    f"holding {current_qty})"
                )

        # 4. Asset class allowed
        if order.asset.asset_class not in self.limits.allowed_asset_classes:
            violations.append(
                f"Asset class {order.asset.asset_class.value} not in allowed list"
            )

        # 5. Max leverage (post-trade)
        current_gross = sum(
            abs(p.market_value) for p in portfolio.positions.values()
        )
        if order.side == OrderSide.BUY:
            projected_gross = current_gross + order.notional
        else:
            projected_gross = current_gross - order.notional
        projected_leverage = projected_gross / tv
        if projected_leverage > self.limits.max_leverage:
            violations.append(
                f"Post-trade leverage {projected_leverage:.2f}x exceeds limit "
                f"{self.limits.max_leverage:.2f}x"
            )

        # 6. Min cash reserve (for buys)
        if order.side == OrderSide.BUY:
            projected_cash = portfolio.cash - order.notional
            projected_cash_pct = projected_cash / tv
            if projected_cash_pct < self.limits.min_cash_pct:
                violations.append(
                    f"Post-trade cash {projected_cash_pct:.1%} below minimum "
                    f"{self.limits.min_cash_pct:.1%}"
                )

        # 7. Max assets (for new positions)
        if order.side == OrderSide.BUY and order.asset.symbol not in portfolio.positions:
            n_positions = len(portfolio.positions)
            if n_positions >= self.limits.max_assets:
                violations.append(
                    f"Portfolio has {n_positions} assets, limit is {self.limits.max_assets}"
                )

        # 8. Max concentration (top holding)
        if order.side == OrderSide.BUY:
            weights = portfolio.current_weights()
            weights[order.asset.symbol] = weights.get(order.asset.symbol, 0) + (order.notional / tv)
            max_weight = max(weights.values()) if weights else 0
            if max_weight > self.limits.max_concentration_pct:
                violations.append(
                    f"Max concentration {max_weight:.1%} exceeds limit "
                    f"{self.limits.max_concentration_pct:.1%}"
                )

        passed = len(violations) == 0
        result = LimitCheckResult(passed=passed, violations=violations)

        if not passed:
            logger.warning("Order REJECTED: %s | %s", order.asset.symbol, result)
        else:
            logger.debug("Order PASSED limits: %s", order.asset.symbol)

        return result
