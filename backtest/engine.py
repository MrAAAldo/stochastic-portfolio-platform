"""Walk-forward backtesting engine.

Simulates strategy execution over historical data with realistic constraints:
- No look-ahead bias (strategies only see data up to current date)
- Transaction costs
- Rebalancing logic
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.models import (
    Asset,
    AssetClass,
    Portfolio,
    Position,
    RiskLimits,
    TargetAllocation,
)
from ..portfolio.allocator import Allocator
from ..portfolio.costs import CostModel
from ..portfolio.rebalancer import Rebalancer
from ..risk.limits import PreTradeLimitChecker
from ..strategy.base import Strategy
from .metrics import PerformanceMetrics, compute_metrics

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Results of a backtest run."""

    strategy_name: str
    equity_curve: pd.Series
    weights_history: pd.DataFrame
    trades: list[dict[str, Any]]
    metrics: PerformanceMetrics
    parameters: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        m = self.metrics
        return (
            f"Strategy: {self.strategy_name}\n"
            f"Period: {m.start_date} → {m.end_date} ({m.trading_days} days)\n"
            f"Total Return: {m.total_return:.2%}\n"
            f"Ann. Return: {m.annualized_return:.2%}\n"
            f"Sharpe: {m.sharpe_ratio:.3f}\n"
            f"Max Drawdown: {m.max_drawdown:.2%}\n"
            f"CVaR (95%): {m.cvar_95:.2%}\n"
            f"Total Trades: {m.total_trades}"
        )


class BacktestEngine:
    """Walk-forward backtest engine.

    Usage:
        engine = BacktestEngine(initial_cash=100000)
        result = engine.run(strategy, prices, rates=rates)
        print(result.summary())
    """

    def __init__(
        self,
        initial_cash: float = 100000.0,
        cost_model: CostModel | None = None,
        rebalancer: Rebalancer | None = None,
        allocator: Allocator | None = None,
        risk_limits: RiskLimits | None = None,
    ) -> None:
        self._initial_cash = initial_cash
        self._costs = cost_model or CostModel()
        self._rebalancer = rebalancer or Rebalancer()
        self._allocator = allocator or Allocator()
        self._limits = PreTradeLimitChecker(risk_limits) if risk_limits is not None else None

    def run(
        self,
        strategy: Strategy,
        prices: dict[str, pd.DataFrame],
        rates: pd.Series | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> BacktestResult:
        """Run a backtest.

        Args:
            strategy: Strategy to test
            prices: Dict of symbol -> OHLCV DataFrame
            rates: Optional interest rate series
            start_date: Start date (defaults to earliest common date)
            end_date: End date (defaults to latest common date)

        Returns:
            BacktestResult with equity curve, weights, trades, and metrics
        """
        # Build date index (common trading days)
        date_index = self._build_date_index(prices, start_date, end_date)
        if len(date_index) == 0:
            raise ValueError("No common trading dates found")

        logger.info(
            "Backtesting %s: %s → %s (%d days, %d assets)",
            strategy.name, date_index[0].date(), date_index[-1].date(),
            len(date_index), len(prices),
        )
        rates = self._sanitize_rates(rates)

        # Initialize portfolio
        portfolio = Portfolio(cash=self._initial_cash)

        # Tracking
        equity_values: list[float] = []
        equity_dates: list[pd.Timestamp] = []
        weights_records: list[dict[str, float]] = []
        all_trades: list[dict[str, Any]] = []
        total_trades = 0
        total_turnover = 0.0

        last_target: TargetAllocation | None = None

        for date in date_index:
            # Get current prices
            current_prices = self._get_prices_at(prices, date)
            if not current_prices:
                continue

            # Update position prices
            portfolio = self._update_prices(portfolio, current_prices)

            # Generate signals (strategy only sees data up to current date)
            historical = {
                sym: df[df.index <= date] for sym, df in prices.items()
            }
            rates_hist = rates[rates.index <= date] if rates is not None else None

            target = strategy.generate_signals(
                historical, current_date=date, rates=rates_hist,
            )
            last_target = target

            # Check if rebalancing is needed
            if self._rebalancer.should_rebalance(portfolio, target, date):
                # Generate and execute orders
                orders = self._allocator.generate_orders(
                    portfolio, target, current_prices,
                )

                for order in orders:
                    price = current_prices.get(order.asset.symbol)
                    if price is None:
                        continue

                    # Gate 1: pre-trade limit check (if configured)
                    if self._limits is not None:
                        check_result = self._limits.check(order, portfolio)
                        if not check_result:
                            logger.warning(
                                "Backtest order rejected by Gate 1: %s %s",
                                order.side.value, order.asset.symbol,
                            )
                            continue

                    cost = self._costs.estimate_cost(order.quantity, price)
                    notional = order.quantity * price

                    if order.side.value == "buy":
                        if portfolio.cash >= notional + cost:
                            # Execute buy
                            portfolio = self._execute_buy(
                                portfolio, order.asset.symbol, order.quantity,
                                price, cost, current_prices,
                            )
                            total_trades += 1
                            total_turnover += notional / portfolio.total_value
                            all_trades.append({
                                "date": str(date.date()),
                                "symbol": order.asset.symbol,
                                "side": "buy",
                                "quantity": order.quantity,
                                "price": price,
                                "cost": cost,
                            })
                    else:
                        # Execute sell
                        portfolio = self._execute_sell(
                            portfolio, order.asset.symbol, order.quantity,
                            price, cost, current_prices,
                        )
                        total_trades += 1
                        total_turnover += notional / max(portfolio.total_value, 1)
                        all_trades.append({
                            "date": str(date.date()),
                            "symbol": order.asset.symbol,
                            "side": "sell",
                            "quantity": order.quantity,
                            "price": price,
                            "cost": cost,
                        })

                self._rebalancer.mark_rebalanced(date)

            # Record state
            equity_values.append(portfolio.total_value)
            equity_dates.append(date)
            weights = portfolio.current_weights()
            weights["_cash"] = portfolio.cash_pct
            weights_records.append(weights)

        # Build results
        equity_curve = pd.Series(equity_values, index=pd.DatetimeIndex(equity_dates))
        weights_df = pd.DataFrame(weights_records, index=pd.DatetimeIndex(equity_dates))

        metrics = compute_metrics(
            equity_curve,
            total_trades=total_trades,
            turnover=total_turnover,
        )

        return BacktestResult(
            strategy_name=strategy.name,
            equity_curve=equity_curve,
            weights_history=weights_df,
            trades=all_trades,
            metrics=metrics,
        )

    @staticmethod
    def _sanitize_rates(rates: pd.Series | None) -> pd.Series | None:
        """Normalize optional rates series for safe date slicing."""
        if rates is None:
            return None

        cleaned = rates.dropna()
        if cleaned.empty:
            return None

        if not isinstance(cleaned.index, pd.DatetimeIndex):
            try:
                idx = pd.to_datetime(cleaned.index, errors="coerce")
            except Exception:
                logger.warning("Ignoring rates with non-datetime index")
                return None
            cleaned = cleaned.copy()
            cleaned.index = idx

        cleaned = cleaned[~pd.isna(cleaned.index)]
        if cleaned.empty:
            return None

        if cleaned.index.tz is not None:
            cleaned = cleaned.copy()
            cleaned.index = cleaned.index.tz_localize(None)

        return cleaned.sort_index()

    @staticmethod
    def _build_date_index(
        prices: dict[str, pd.DataFrame],
        start: str | None,
        end: str | None,
    ) -> pd.DatetimeIndex:
        """Build common date index across all assets."""
        all_dates: set[pd.Timestamp] = set()
        for df in prices.values():
            if not df.empty:
                all_dates.update(df.index)

        if not all_dates:
            return pd.DatetimeIndex([])

        dates = sorted(all_dates)
        idx = pd.DatetimeIndex(dates)

        if start:
            idx = idx[idx >= start]
        if end:
            idx = idx[idx <= end]

        return idx

    @staticmethod
    def _get_prices_at(
        prices: dict[str, pd.DataFrame], date: pd.Timestamp
    ) -> dict[str, float]:
        """Get closing prices for all assets at a given date."""
        result: dict[str, float] = {}
        for sym, df in prices.items():
            if date in df.index:
                result[sym] = float(df.loc[date, "Close"])
            else:
                # Use last available price
                before = df[df.index <= date]
                if not before.empty:
                    result[sym] = float(before["Close"].iloc[-1])
        return result

    @staticmethod
    def _update_prices(
        portfolio: Portfolio, current_prices: dict[str, float]
    ) -> Portfolio:
        """Update position prices in portfolio."""
        new_positions = {}
        for sym, pos in portfolio.positions.items():
            price = current_prices.get(sym, pos.current_price)
            new_positions[sym] = Position(
                asset=pos.asset,
                quantity=pos.quantity,
                avg_cost=pos.avg_cost,
                current_price=price,
            )
        return Portfolio(
            cash=portfolio.cash,
            positions=new_positions,
            risk_limits=portfolio.risk_limits,
        )

    @staticmethod
    def _execute_buy(
        portfolio: Portfolio,
        symbol: str,
        quantity: float,
        price: float,
        cost: float,
        current_prices: dict[str, float],
    ) -> Portfolio:
        """Execute a buy order in the simulated portfolio."""
        new_cash = portfolio.cash - quantity * price - cost
        positions = dict(portfolio.positions)

        if symbol in positions:
            old = positions[symbol]
            new_qty = old.quantity + quantity
            new_avg = (old.avg_cost * old.quantity + price * quantity) / new_qty
            positions[symbol] = Position(
                asset=old.asset,
                quantity=new_qty,
                avg_cost=new_avg,
                current_price=price,
            )
        else:
            positions[symbol] = Position(
                asset=Asset(symbol=symbol, asset_class=AssetClass.EQUITY),
                quantity=quantity,
                avg_cost=price,
                current_price=price,
            )

        return Portfolio(
            cash=new_cash,
            positions=positions,
            risk_limits=portfolio.risk_limits,
        )

    @staticmethod
    def _execute_sell(
        portfolio: Portfolio,
        symbol: str,
        quantity: float,
        price: float,
        cost: float,
        current_prices: dict[str, float],
    ) -> Portfolio:
        """Execute a sell order in the simulated portfolio."""
        new_cash = portfolio.cash + quantity * price - cost
        positions = dict(portfolio.positions)

        if symbol in positions:
            old = positions[symbol]
            new_qty = old.quantity - quantity
            if new_qty <= 0.001:
                del positions[symbol]
            else:
                positions[symbol] = Position(
                    asset=old.asset,
                    quantity=new_qty,
                    avg_cost=old.avg_cost,
                    current_price=price,
                )

        return Portfolio(
            cash=new_cash,
            positions=positions,
            risk_limits=portfolio.risk_limits,
        )
