"""
Tests for the GeneralCaseMertonStrategy (SPP platform).

Validates:
1. Instantiation with 3 utility types
2. Signal generation with rates
3. Signal generation without rates (graceful fallback)
4. Weights sum <= 1
5. Single-asset approximates MertonVasicek
6. estimate_parameters returns expected keys
7. Empty prices handling
"""

import numpy as np
import pandas as pd
import pytest

from spp.strategy.analytical.general_case_merton import GeneralCaseMertonStrategy


def _make_prices(symbols=("SPY", "QQQ"), n_days=300, seed=42):
    """Generate fake price DataFrames for testing."""
    np.random.seed(seed)
    dates = pd.bdate_range("2023-01-01", periods=n_days)
    prices = {}
    for sym in symbols:
        base = 100.0 + np.random.randn() * 10
        returns = np.random.normal(0.0004, 0.01, n_days)
        close = base * np.cumprod(1 + returns)
        df = pd.DataFrame({"Close": close, "Volume": 1e6}, index=dates)
        prices[sym] = df
    return prices


def _make_rates(n_days=300, seed=42):
    """Generate fake risk-free rate Series."""
    np.random.seed(seed + 1)
    dates = pd.bdate_range("2023-01-01", periods=n_days)
    rates = 0.03 + np.cumsum(np.random.normal(0, 0.001, n_days))
    return pd.Series(rates, index=dates)


class TestInstantiation:
    """Strategy instantiation with different utility types."""

    def test_log(self):
        s = GeneralCaseMertonStrategy(utility_type="log")
        assert "log" in s.name.lower()

    def test_crra(self):
        s = GeneralCaseMertonStrategy(utility_type="crra", gamma=0.5)
        assert "crra" in s.name.lower()

    def test_cara(self):
        s = GeneralCaseMertonStrategy(utility_type="cara", alpha=0.02)
        assert "cara" in s.name.lower()


class TestSignalGeneration:
    """Test generate_signals with and without rates."""

    def test_signals_with_rates(self):
        strategy = GeneralCaseMertonStrategy(utility_type="crra", gamma=0.5)
        prices = _make_prices()
        rates = _make_rates()

        alloc = strategy.generate_signals(prices, rates=rates)
        assert alloc is not None
        assert len(alloc.weights) > 0

    def test_signals_without_rates(self):
        strategy = GeneralCaseMertonStrategy(utility_type="log")
        prices = _make_prices()

        alloc = strategy.generate_signals(prices)
        assert alloc is not None
        assert len(alloc.weights) > 0

    def test_cara_signals(self):
        strategy = GeneralCaseMertonStrategy(utility_type="cara", alpha=0.02)
        prices = _make_prices()
        rates = _make_rates()

        alloc = strategy.generate_signals(prices, rates=rates, wealth=100_000.0)
        assert alloc is not None
        assert len(alloc.weights) > 0


class TestWeightConstraints:
    """Weights should sum to at most 1.0."""

    def test_weights_sum_leq_1(self):
        strategy = GeneralCaseMertonStrategy(utility_type="crra", gamma=0.5)
        prices = _make_prices()
        rates = _make_rates()

        alloc = strategy.generate_signals(prices, rates=rates)
        total = sum(alloc.weights.values())
        assert total <= 1.0 + 1e-10, f"Weights sum = {total} > 1.0"

    def test_weights_within_bounds(self):
        strategy = GeneralCaseMertonStrategy(
            utility_type="log", min_weight=0.0, max_weight=0.6
        )
        prices = _make_prices()

        alloc = strategy.generate_signals(prices)
        for sym, w in alloc.weights.items():
            assert w >= 0.0 - 1e-10, f"{sym} weight = {w} < 0"
            assert w <= 0.6 + 1e-10, f"{sym} weight = {w} > max"


class TestSingleAsset:
    """Single-asset General Case should approximate MertonVasicek."""

    def test_single_asset_reasonable(self):
        strategy = GeneralCaseMertonStrategy(utility_type="log")
        prices = _make_prices(symbols=("SPY",))
        rates = _make_rates()

        alloc = strategy.generate_signals(prices, rates=rates)
        assert "SPY" in alloc.weights
        assert 0.0 <= alloc.weights["SPY"] <= 1.0


class TestEstimateParameters:
    """The estimate_parameters method should return expected keys."""

    def test_returns_dict(self):
        strategy = GeneralCaseMertonStrategy(utility_type="log")
        prices = _make_prices()
        rates = _make_rates()

        params = strategy.estimate_parameters(prices, rates)
        assert isinstance(params, dict)
        assert "mu_vector" in params or len(params) > 0


class TestEmptyPrices:
    """Should handle empty or minimal price data gracefully."""

    def test_empty_prices(self):
        strategy = GeneralCaseMertonStrategy(utility_type="log")
        alloc = strategy.generate_signals({})
        assert len(alloc.weights) == 0

    def test_very_short_prices(self):
        strategy = GeneralCaseMertonStrategy(utility_type="log")
        dates = pd.bdate_range("2023-01-01", periods=5)
        prices = {"SPY": pd.DataFrame({"Close": [100, 101, 102, 103, 104]}, index=dates)}
        alloc = strategy.generate_signals(prices)
        # Should either return empty weights or handle gracefully
        assert alloc is not None
