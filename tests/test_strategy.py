"""Tests for strategy engine."""

import numpy as np
import pandas as pd
import pytest

from spp.core.models import TargetAllocation
from spp.strategy.analytical.merton_vasicek import MertonVasicekStrategy
from spp.strategy.classical.equal_weight import EqualWeightStrategy
from spp.strategy.classical.mean_variance import MeanVarianceStrategy


def _fake_prices(symbol: str = "SPY", n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate fake OHLCV data."""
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


class TestEqualWeight:
    def test_single_asset(self):
        strat = EqualWeightStrategy()
        prices = {"SPY": _fake_prices("SPY")}
        result = strat.generate_signals(prices)
        assert isinstance(result, TargetAllocation)
        assert result.weights["SPY"] == pytest.approx(1.0)

    def test_multi_asset(self):
        strat = EqualWeightStrategy()
        prices = {
            "SPY": _fake_prices("SPY", seed=1),
            "QQQ": _fake_prices("QQQ", seed=2),
            "TLT": _fake_prices("TLT", seed=3),
        }
        result = strat.generate_signals(prices)
        assert len(result.weights) == 3
        for w in result.weights.values():
            assert w == pytest.approx(1 / 3)

    def test_empty_prices(self):
        strat = EqualWeightStrategy()
        result = strat.generate_signals({})
        assert len(result.weights) == 0

    def test_name(self):
        assert EqualWeightStrategy().name == "equal_weight"


class TestMertonVasicek:
    def test_log_utility(self):
        strat = MertonVasicekStrategy(
            utility_type="log",
            estimate_from_data=True,
            min_weight=0.0,
        )
        prices = {"SPY": _fake_prices("SPY")}
        result = strat.generate_signals(prices)
        # With estimated params, weight could be 0 if mu < r
        assert isinstance(result, TargetAllocation)
        assert result.strategy_name == "merton_vasicek_log"

    def test_crra_utility(self):
        strat = MertonVasicekStrategy(
            utility_type="crra",
            gamma=0.5,
            estimate_from_data=True,
        )
        prices = {"SPY": _fake_prices("SPY")}
        result = strat.generate_signals(prices)
        assert "SPY" in result.weights

    def test_cara_utility(self):
        strat = MertonVasicekStrategy(
            utility_type="cara",
            alpha=0.02,
            estimate_from_data=True,
        )
        prices = {"SPY": _fake_prices("SPY")}
        result = strat.generate_signals(prices)
        assert "SPY" in result.weights

    def test_fixed_parameters(self):
        strat = MertonVasicekStrategy(
            utility_type="log",
            mu=0.10,
            sigma=0.20,
            estimate_from_data=False,
        )
        prices = {"SPY": _fake_prices("SPY")}
        result = strat.generate_signals(prices)
        # π* = (0.10 - 0.03) / 0.20² = 0.07 / 0.04 = 1.75 → clamped to max_weight=1.0
        assert result.weights["SPY"] == pytest.approx(1.0)

    def test_weight_bounds(self):
        strat = MertonVasicekStrategy(
            utility_type="log",
            max_weight=0.5,
            min_weight=0.0,
            estimate_from_data=True,
        )
        prices = {"SPY": _fake_prices("SPY")}
        result = strat.generate_signals(prices)
        assert result.weights["SPY"] <= 0.5

    def test_name_includes_utility(self):
        assert "log" in MertonVasicekStrategy(utility_type="log").name
        assert "crra" in MertonVasicekStrategy(utility_type="crra").name


class TestMeanVariance:
    def test_single_asset(self):
        strat = MeanVarianceStrategy()
        # Use seed that generates positive mean return
        prices = {"SPY": _fake_prices("SPY", seed=99)}
        result = strat.generate_signals(prices)
        assert isinstance(result, TargetAllocation)
        # With a single asset, MV may or may not allocate depending on estimated mu sign

    def test_multi_asset(self):
        strat = MeanVarianceStrategy(max_weight=0.5)
        prices = {
            "SPY": _fake_prices("SPY", seed=1),
            "QQQ": _fake_prices("QQQ", seed=2),
        }
        result = strat.generate_signals(prices)
        # Should allocate to both
        total = sum(result.weights.values())
        assert total <= 1.0 + 1e-9

    def test_insufficient_data(self):
        strat = MeanVarianceStrategy()
        prices = {"SPY": _fake_prices("SPY", n=5)}
        result = strat.generate_signals(prices)
        # Should handle gracefully
        assert isinstance(result, TargetAllocation)
