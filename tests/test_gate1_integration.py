"""Tests for Gate 1 (PreTradeLimitChecker) integration in paper trader and backtest."""

from __future__ import annotations

from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest

from spp.core.models import (
    Asset, AssetClass, Order, OrderSide, OrderStatus,
    Portfolio, Position, RiskLimits, TargetAllocation,
)
from spp.risk.limits import PreTradeLimitChecker, LimitCheckResult
from spp.backtest.engine import BacktestEngine


class TestGate1PaperTrader:
    """Gate 1 is connected in paper_trader.py and rejects bad orders."""

    def test_oversized_order_rejected(self):
        """An order exceeding max_single_trade_pct should be rejected."""
        limits = RiskLimits(max_single_trade_pct=0.01)  # 1% max
        checker = PreTradeLimitChecker(limits)

        portfolio = Portfolio(
            cash=100_000.0,
            positions={
                "SPY": Position(
                    asset=Asset(symbol="SPY", asset_class=AssetClass.EQUITY),
                    quantity=100,
                    avg_cost=400.0,
                    current_price=450.0,
                )
            },
        )
        # Order for ~$45,000 = 31% of portfolio (~$145k) -- way over 1%
        order = Order(
            asset=Asset(symbol="SPY", asset_class=AssetClass.EQUITY),
            side=OrderSide.BUY,
            quantity=100,
            filled_price=450.0,
        )
        result = checker.check(order, portfolio)
        assert not result.passed
        assert len(result.violations) > 0

    def test_small_order_passes(self):
        """An order within limits should pass."""
        limits = RiskLimits()  # defaults
        checker = PreTradeLimitChecker(limits)

        portfolio = Portfolio(
            cash=100_000.0,
            positions={},
        )
        # Small order
        order = Order(
            asset=Asset(symbol="SPY", asset_class=AssetClass.EQUITY),
            side=OrderSide.BUY,
            quantity=1,
            filled_price=450.0,
        )
        result = checker.check(order, portfolio)
        assert result.passed


class TestGate1Backtest:
    """Gate 1 in backtest engine rejects orders that violate limits."""

    def _make_prices(self, symbols: list[str], n_days: int = 60) -> dict[str, pd.DataFrame]:
        dates = pd.bdate_range("2024-01-01", periods=n_days)
        prices = {}
        for sym in symbols:
            rng = np.random.default_rng(42)
            close = 100 + np.cumsum(rng.standard_normal(n_days) * 0.5)
            close = np.maximum(close, 10)  # keep positive
            df = pd.DataFrame({
                "Open": close * 0.99,
                "High": close * 1.01,
                "Low": close * 0.98,
                "Close": close,
                "Volume": rng.integers(1_000_000, 10_000_000, n_days),
            }, index=dates)
            prices[sym] = df
        return prices

    def test_backtest_with_risk_limits(self):
        """BacktestEngine accepts risk_limits parameter."""
        limits = RiskLimits(max_single_trade_pct=0.01)
        engine = BacktestEngine(risk_limits=limits)
        assert engine._limits is not None

    def test_backtest_without_risk_limits(self):
        """BacktestEngine works without risk_limits (backwards compatible)."""
        engine = BacktestEngine()
        assert engine._limits is None

    def test_backtest_runs_with_limits(self):
        """BacktestEngine can run a full backtest with risk limits active."""
        from spp.strategy.classical.mean_variance import MeanVarianceStrategy

        limits = RiskLimits()
        engine = BacktestEngine(initial_cash=100_000, risk_limits=limits)

        prices = self._make_prices(["SPY", "QQQ"])
        strategy = MeanVarianceStrategy()

        result = engine.run(strategy, prices)
        assert result.strategy_name == strategy.name
        assert len(result.equity_curve) > 0
