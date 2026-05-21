"""Transaction cost model.

Models realistic trading costs: spread, commission, and slippage.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CostModel:
    """Transaction cost parameters.

    Total cost per trade = commission + spread_cost + slippage_cost
    """

    commission_per_share: float = 0.0       # Alpaca: $0
    spread_bps: float = 2.0                 # Bid-ask spread in basis points
    slippage_bps: float = 5.0               # Market impact in basis points
    min_commission: float = 0.0             # Minimum commission per order

    def estimate_cost(self, quantity: float, price: float) -> float:
        """Estimate total transaction cost for an order.

        Args:
            quantity: Number of shares
            price: Price per share

        Returns:
            Estimated total cost in dollars
        """
        notional = quantity * price
        commission = max(self.min_commission, quantity * self.commission_per_share)
        spread = notional * self.spread_bps / 10_000
        slippage = notional * self.slippage_bps / 10_000
        return commission + spread + slippage

    def estimate_cost_pct(self, quantity: float, price: float) -> float:
        """Estimate cost as a percentage of notional."""
        notional = quantity * price
        if notional == 0:
            return 0.0
        return self.estimate_cost(quantity, price) / notional
