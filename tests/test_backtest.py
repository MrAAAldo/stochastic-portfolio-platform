"""Tests for backtest engine and metrics."""

import numpy as np
import pandas as pd
import pytest

from spp.backtest.engine import BacktestEngine, BacktestResult
from spp.backtest.metrics import PerformanceMetrics, compute_metrics
from spp.portfolio.costs import CostModel
from spp.portfolio.rebalancer import Rebalancer
from spp.strategy.classical.equal_weight import EqualWeightStrategy


def _fake_prices(symbol: str = "SPY", n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    mu, sigma = 0.10, 0.20
    log_rets = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
    close = 100 * np.exp(np.cumsum(log_rets))
    close = np.insert(close, 0, 100.0)
    dates = pd.bdate_range("2020-01-01", periods=len(close))
    return pd.DataFrame({
        "Open": close * 0.999,
        "High": close * 1.005,
        "Low": close * 0.995,
        "Close": close,
        "Volume": 1000000,
    }, index=dates)


class TestPerformanceMetrics:
    def test_flat_equity(self):
        ec = pd.Series([100.0] * 100, index=pd.bdate_range("2020-01-01", periods=100))
        m = compute_metrics(ec)
        assert m.total_return == pytest.approx(0.0)
        assert m.max_drawdown == pytest.approx(0.0)

    def test_positive_returns(self):
        rng = np.random.default_rng(99)
        values = [100.0]
        for i in range(252):
            values.append(values[-1] * (1 + 0.001 + 0.002 * rng.standard_normal()))
        ec = pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)))
        m = compute_metrics(ec)
        assert m.total_return > 0
        assert m.annualized_return > 0
        assert m.sharpe_ratio > 0

    def test_negative_returns(self):
        values = [100.0]
        for i in range(100):
            values.append(values[-1] * 0.999)
        ec = pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)))
        m = compute_metrics(ec)
        assert m.total_return < 0
        assert m.max_drawdown < 0

    def test_to_dict(self):
        ec = pd.Series(
            [100, 105, 103, 110],
            index=pd.bdate_range("2020-01-01", periods=4),
        )
        m = compute_metrics(ec)
        d = m.to_dict()
        assert "Sharpe Ratio" in d
        assert "Max Drawdown" in d


class TestCostModel:
    def test_zero_cost(self):
        cm = CostModel(commission_per_share=0, spread_bps=0, slippage_bps=0)
        assert cm.estimate_cost(100, 150.0) == 0.0

    def test_standard_cost(self):
        cm = CostModel(spread_bps=2.0, slippage_bps=5.0)
        cost = cm.estimate_cost(100, 150.0)
        # notional = 15000, spread = 15000*2/10000 = 3, slippage = 15000*5/10000 = 7.5
        assert cost == pytest.approx(10.5)


class TestRebalancer:
    def test_first_time_always_rebalances(self):
        reb = Rebalancer()
        from spp.core.models import Portfolio, TargetAllocation
        p = Portfolio(cash=100000)
        t = TargetAllocation(weights={"SPY": 0.6})
        assert reb.should_rebalance(p, t) is True

    def test_no_drift_no_rebalance(self):
        from datetime import datetime, timedelta, UTC
        from spp.core.models import Asset, AssetClass, Portfolio, Position, TargetAllocation

        reb = Rebalancer(threshold_pct=0.05, frequency_days=30)
        now = datetime.now(UTC)
        reb.mark_rebalanced(now)

        spy = Asset(symbol="SPY", asset_class=AssetClass.EQUITY)
        p = Portfolio(
            cash=40000,
            positions={
                "SPY": Position(asset=spy, quantity=100, avg_cost=600, current_price=600),
            },
        )
        t = TargetAllocation(weights={"SPY": 0.60})
        # Current weight of SPY = 60000/100000 = 60%, target = 60% → no drift
        # And only 1 second since last rebalance
        next_check = now + timedelta(seconds=1)
        assert reb.should_rebalance(p, t, next_check) is False


class TestBacktestEngine:
    def test_single_asset_equal_weight(self):
        engine = BacktestEngine(
            initial_cash=100000,
            cost_model=CostModel(spread_bps=0, slippage_bps=0),
        )
        prices = {"SPY": _fake_prices("SPY", n=200)}
        strategy = EqualWeightStrategy()

        result = engine.run(strategy, prices)
        assert isinstance(result, BacktestResult)
        assert len(result.equity_curve) > 0
        assert result.metrics.trading_days > 0
        assert result.strategy_name == "equal_weight"

    def test_multi_asset(self):
        engine = BacktestEngine(initial_cash=100000)
        prices = {
            "SPY": _fake_prices("SPY", seed=1),
            "QQQ": _fake_prices("QQQ", seed=2),
        }
        strategy = EqualWeightStrategy()

        result = engine.run(strategy, prices)
        assert len(result.equity_curve) > 0
        assert result.metrics.total_trades > 0

    def test_result_summary(self):
        engine = BacktestEngine(initial_cash=100000)
        prices = {"SPY": _fake_prices("SPY", n=100)}
        result = engine.run(EqualWeightStrategy(), prices)
        summary = result.summary()
        assert "equal_weight" in summary
        assert "Sharpe" in summary

    def test_empty_prices_raises(self):
        engine = BacktestEngine()
        with pytest.raises(ValueError, match="No common trading dates"):
            engine.run(EqualWeightStrategy(), {})
