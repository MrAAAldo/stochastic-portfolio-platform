"""Core domain models for the investment platform.

All financial objects are immutable Pydantic models with strict validation.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from typing import Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AssetClass(str, Enum):
    EQUITY = "equity"
    CRYPTO = "crypto"
    FIXED_INCOME = "fixed_income"
    COMMODITY = "commodity"
    PREDICTION = "prediction"
    FOREX = "forex"
    CASH = "cash"


class MarketType(str, Enum):
    EQUITY = "equity"
    PREDICTION = "prediction"
    CRYPTO = "crypto"
    FOREX = "forex"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"


class OrderStatus(str, Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class Currency(str, Enum):
    USD = "USD"
    MXN = "MXN"
    BTC = "BTC"
    ETH = "ETH"


# ---------------------------------------------------------------------------
# Asset
# ---------------------------------------------------------------------------

class Asset(BaseModel):
    """A tradeable instrument."""

    symbol: str = Field(..., min_length=1, max_length=20)
    name: str = Field(default="")
    asset_class: AssetClass
    currency: Currency = Currency.USD
    exchange: str = Field(default="")
    tradeable: bool = True
    min_qty: float = Field(default=0.0, ge=0)
    lot_size: float = Field(default=1.0, gt=0)

    @field_validator("symbol")
    @classmethod
    def symbol_uppercase(cls, v: str) -> str:
        return v.upper()

    def __hash__(self) -> int:
        return hash(self.symbol)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Asset):
            return self.symbol == other.symbol
        return NotImplemented


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------

class Position(BaseModel):
    """A holding in a single asset."""

    asset: Asset
    quantity: float = Field(default=0.0)
    avg_cost: float = Field(default=0.0, ge=0)
    current_price: float = Field(default=0.0, ge=0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price

    @property
    def cost_basis(self) -> float:
        return self.quantity * self.avg_cost

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_basis

    @property
    def unrealized_pnl_pct(self) -> float:
        if self.cost_basis == 0:
            return 0.0
        return self.unrealized_pnl / self.cost_basis


# ---------------------------------------------------------------------------
# Order
# ---------------------------------------------------------------------------

class Order(BaseModel):
    """A trade order."""

    id: UUID = Field(default_factory=uuid4)
    asset: Asset
    side: OrderSide
    order_type: OrderType = OrderType.MARKET
    quantity: float = Field(..., gt=0)
    limit_price: Optional[float] = Field(default=None, gt=0)
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = Field(default=0.0, ge=0)
    filled_price: Optional[float] = Field(default=None, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    reason: str = Field(default="")

    @model_validator(mode="after")
    def limit_price_required_for_limit_orders(self) -> Order:
        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("limit_price is required for limit orders")
        return self

    @property
    def is_complete(self) -> bool:
        return self.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        )

    @property
    def notional(self) -> float:
        price = self.filled_price or self.limit_price or 0.0
        return self.quantity * price


# ---------------------------------------------------------------------------
# AllocationExplanation — auditable record of how a weight was produced
# ---------------------------------------------------------------------------

class AllocationExplanation(BaseModel):
    """Why a particular weight was recommended.

    Records the full derivation chain so that:
    (i) the user understands the recommendation,
    (ii) any truncation is visible (not silent),
    (iii) the recommendation is reproducible from the parameters,
    (iv) academic audit (e.g. thesis defense) has a paper trail.
    """

    raw_weight: float = Field(
        description="Unrestricted optimal weight from the analytical solution."
    )
    final_weight: float = Field(
        description="Weight actually returned (after regime/risk-limit truncation)."
    )
    formula: str = Field(
        default="",
        description="Symbolic formula used (e.g. 'pi = (mu - r) / sigma^2').",
    )
    parameters: dict[str, float] = Field(
        default_factory=dict,
        description="Numerical inputs to the formula (mu, sigma, r, gamma, ...).",
    )
    regime: str = Field(
        default="unrestricted",
        description="Regulatory regime used: 'unrestricted', 'long_only', "
                    "'mx_siefore', etc.",
    )
    truncated: bool = Field(
        default=False,
        description="True if the raw weight was clamped by the regime.",
    )
    truncation_reason: str = Field(
        default="",
        description="Human-readable reason for truncation, e.g. "
                    "'Recomendación 1.75 (apalancamiento 75%) truncada a 1.0 por "
                    "régimen long-only; las SIEFOREs no pueden apalancarse por "
                    "regulación CONSAR.'",
    )
    opportunity_cost_pct: Optional[float] = Field(
        default=None,
        description="Approximate utility cost of truncation as % of unrestricted "
                    "expected utility. None if not computed.",
    )
    thesis_reference: str = Field(
        default="",
        description="Citation to the thesis section where this formula is derived.",
    )


# ---------------------------------------------------------------------------
# TargetAllocation
# ---------------------------------------------------------------------------

class TargetAllocation(BaseModel):
    """Desired portfolio weights from a strategy.

    Weights are fractions that should sum to <= 1.0.
    The remainder is implicitly cash.

    The optional `explanations` field carries an auditable record of how
    each weight was produced, including any truncation applied to satisfy
    regulatory or risk constraints.  This is critical for any academic
    or regulatory review of the recommendation.
    """

    weights: dict[str, float] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    strategy_name: str = Field(default="")
    confidence: float = Field(default=1.0, ge=0, le=1)
    explanations: dict[str, AllocationExplanation] = Field(
        default_factory=dict,
        description="Per-symbol record of how the final weight was derived.",
    )

    @field_validator("weights")
    @classmethod
    def validate_weights(cls, v: dict[str, float]) -> dict[str, float]:
        for symbol, w in v.items():
            if w < -1.0 or w > 1.0:
                raise ValueError(f"Weight for {symbol} out of range [-1, 1]: {w}")
        total = sum(v.values())
        if total > 1.0 + 1e-9:
            raise ValueError(f"Total weight {total:.4f} exceeds 1.0")
        return v

    @property
    def cash_weight(self) -> float:
        return max(0.0, 1.0 - sum(self.weights.values()))

    def has_truncations(self) -> bool:
        """True if any weight was truncated by the regime."""
        return any(e.truncated for e in self.explanations.values())

    def truncation_summary(self) -> str:
        """One-line summary of any truncations, useful for logs/CLI."""
        truncated = [
            (s, e) for s, e in self.explanations.items() if e.truncated
        ]
        if not truncated:
            return "No truncations applied."
        parts = [
            f"{s}: raw={e.raw_weight:.4f} → final={e.final_weight:.4f}"
            for s, e in truncated
        ]
        return "Truncations: " + "; ".join(parts)


# ---------------------------------------------------------------------------
# RiskLimits
# ---------------------------------------------------------------------------

class RiskLimits(BaseModel):
    """Risk constraints — the investment mandate in code.

    These are NON-NEGOTIABLE limits enforced pre-trade.
    """

    max_position_pct: float = Field(default=0.20, gt=0, le=1.0)
    max_single_trade_pct: float = Field(default=0.05, gt=0, le=1.0)
    max_leverage: float = Field(default=1.0, ge=0, le=5.0)
    max_drawdown_pct: float = Field(default=0.08, gt=0, le=1.0)
    max_daily_loss_pct: float = Field(default=0.03, gt=0, le=1.0)
    max_concentration_pct: float = Field(default=0.30, gt=0, le=1.0)
    min_cash_pct: float = Field(default=0.05, ge=0, le=1.0)
    allowed_asset_classes: list[AssetClass] = Field(
        default_factory=lambda: [AssetClass.EQUITY, AssetClass.CASH]
    )
    max_assets: int = Field(default=50, gt=0)
    long_only: bool = True


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------

class Portfolio(BaseModel):
    """Aggregate portfolio state."""

    positions: dict[str, Position] = Field(default_factory=dict)
    cash: float = Field(default=0.0)
    currency: Currency = Currency.USD
    risk_limits: RiskLimits = Field(default_factory=RiskLimits)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def total_value(self) -> float:
        positions_value = sum(p.market_value for p in self.positions.values())
        return self.cash + positions_value

    @property
    def positions_value(self) -> float:
        return sum(p.market_value for p in self.positions.values())

    @property
    def cash_pct(self) -> float:
        tv = self.total_value
        if tv == 0:
            return 1.0
        return self.cash / tv

    def position_weight(self, symbol: str) -> float:
        tv = self.total_value
        if tv == 0 or symbol not in self.positions:
            return 0.0
        return self.positions[symbol].market_value / tv

    def current_weights(self) -> dict[str, float]:
        tv = self.total_value
        if tv == 0:
            return {}
        return {sym: pos.market_value / tv for sym, pos in self.positions.items()}

    @property
    def leverage(self) -> float:
        tv = self.total_value
        if tv == 0:
            return 0.0
        gross = sum(abs(p.market_value) for p in self.positions.values())
        return gross / tv

    @property
    def total_unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl for p in self.positions.values())


# ---------------------------------------------------------------------------
# Trade Record (immutable audit)
# ---------------------------------------------------------------------------

class TradeRecord(BaseModel):
    """Immutable record of an executed trade for audit trail."""

    id: UUID = Field(default_factory=uuid4)
    order_id: UUID
    asset_symbol: str
    side: OrderSide
    quantity: float
    price: float
    notional: float
    commission: float = 0.0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    strategy_name: str = Field(default="")


# ---------------------------------------------------------------------------
# Meta-Allocation (multi-market)
# ---------------------------------------------------------------------------

class MetaAllocation(BaseModel):
    """Capital allocation across multiple markets."""

    weights: dict[str, float] = Field(default_factory=dict)
    market_type: dict[str, MarketType] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    gamma: float = Field(default=0.50, gt=0, lt=1)
    total_capital: float = Field(default=0.0, ge=0)

    @field_validator("weights")
    @classmethod
    def validate_meta_weights(cls, v: dict[str, float]) -> dict[str, float]:
        for name, w in v.items():
            if w < 0 or w > 1.0:
                raise ValueError(f"Market weight for {name} out of range [0, 1]: {w}")
        total = sum(v.values())
        if total > 1.0 + 1e-9:
            raise ValueError(f"Total market weight {total:.4f} exceeds 1.0")
        return v
