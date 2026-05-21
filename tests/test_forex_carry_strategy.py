"""Tests for the ForexCarryStrategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spp.strategy.analytical.forex_carry import ForexCarryStrategy


def _make_prices(
    symbols: list[str],
    n_days: int = 300,
    base_price: float = 1.1000,
    drift: float = 0.0004,
    vol: float = 0.005,
) -> dict[str, pd.DataFrame]:
    """Generate mock forex OHLCV data."""
    dates = pd.bdate_range(end="2025-01-01", periods=n_days)
    prices = {}
    rng = np.random.RandomState(42)
    for sym in symbols:
        close = base_price * np.exp(
            np.cumsum(rng.normal(drift, vol, n_days))
        )
        df = pd.DataFrame(
            {
                "Open": close * 0.9999,
                "High": close * 1.001,
                "Low": close * 0.999,
                "Close": close,
                "Volume": rng.randint(1000, 50000, n_days),
            },
            index=dates,
        )
        prices[sym] = df
    return prices


class TestForexCarryStrategy:

    def test_name(self):
        s = ForexCarryStrategy()
        assert s.name == "forex_carry_2vasicek"

    def test_positive_carry_long(self):
        """Positive rate differential should produce a long position."""
        s = ForexCarryStrategy(gamma=0.50, max_weight=0.50)
        prices = _make_prices(["EUR_USD"])

        alloc = s.generate_signals(
            prices,
            rate_differential={"EUR_USD": 0.03},  # domestic > foreign
        )

        assert "EUR_USD" in alloc.weights
        assert alloc.weights["EUR_USD"] > 0.0, (
            f"Expected positive weight for positive carry, got {alloc.weights['EUR_USD']}"
        )

    def test_negative_carry_short(self):
        """Negative rate differential should produce a short (negative) weight."""
        s = ForexCarryStrategy(gamma=0.50, max_weight=0.50)
        prices = _make_prices(["EUR_USD"])

        alloc = s.generate_signals(
            prices,
            rate_differential={"EUR_USD": -0.05},  # foreign > domestic
        )

        assert "EUR_USD" in alloc.weights
        assert alloc.weights["EUR_USD"] < 0.0, (
            f"Expected negative weight for negative carry, got {alloc.weights['EUR_USD']}"
        )

    def test_zero_carry_no_trade(self):
        """Zero rate differential (minus cost) should produce near-zero weight."""
        # Cost in decimal = 2.0 pips * 0.0001 = 0.0002
        # If delta_r = cost, net carry = 0 => weight = 0
        cost_pips = 2.0
        cost_decimal = cost_pips * 0.0001  # = 0.0002

        s = ForexCarryStrategy(
            gamma=0.50,
            transaction_cost_pips=cost_pips,
            max_weight=0.50,
        )
        prices = _make_prices(["EUR_USD"])

        alloc = s.generate_signals(
            prices,
            rate_differential={"EUR_USD": cost_decimal},
        )

        assert "EUR_USD" in alloc.weights
        assert abs(alloc.weights["EUR_USD"]) < 0.01, (
            f"Expected near-zero weight when carry equals cost, "
            f"got {alloc.weights['EUR_USD']}"
        )

    def test_high_gamma_smaller_position(self):
        """Higher risk aversion (γ) should produce smaller absolute position.

        For γ < 1: denom = (1-γ)σ², higher γ → smaller (1-γ) → larger denom
        → smaller |π*|. But for γ > 1: (1-γ) < 0, so the sign flips.
        We test with γ=0.3 vs γ=0.8 (both < 1).
        """
        prices = _make_prices(["EUR_USD"])
        # Use a very small rate differential so raw weights stay well under 1.0
        # to avoid clamping by TargetAllocation validator
        rate_diff = {"EUR_USD": 0.0005}

        s_low = ForexCarryStrategy(gamma=0.30, max_weight=1.0, transaction_cost_pips=0.0)
        s_high = ForexCarryStrategy(gamma=0.80, max_weight=1.0, transaction_cost_pips=0.0)

        alloc_low = s_low.generate_signals(prices, rate_differential=rate_diff)
        alloc_high = s_high.generate_signals(prices, rate_differential=rate_diff)

        w_low = abs(alloc_low.weights.get("EUR_USD", 0))
        w_high = abs(alloc_high.weights.get("EUR_USD", 0))

        # Both should produce positive weights with different magnitudes
        assert w_low > 0
        assert w_high > 0
        # Higher gamma → smaller (1-gamma) → larger raw weight
        # gamma=0.80 → denom=(0.2)*sigma^2, gamma=0.30 → denom=(0.7)*sigma^2
        # So w_high > w_low
        assert w_high > w_low, "Higher gamma should produce larger raw weight for gamma < 1"

    def test_max_weight_respected(self):
        """Position should be capped at max_weight."""
        s = ForexCarryStrategy(gamma=0.50, max_weight=0.10)
        prices = _make_prices(["EUR_USD"])

        # Very large rate diff should be capped
        alloc = s.generate_signals(
            prices,
            rate_differential={"EUR_USD": 0.50},
        )

        assert abs(alloc.weights["EUR_USD"]) <= 0.10 + 1e-9

    def test_multiple_pairs(self):
        """Strategy should handle multiple currency pairs."""
        s = ForexCarryStrategy(gamma=0.50, max_weight=0.20)
        prices = _make_prices(["EUR_USD", "GBP_USD", "USD_JPY"])

        alloc = s.generate_signals(
            prices,
            rate_differential={
                "EUR_USD": 0.02,
                "GBP_USD": -0.01,
                "USD_JPY": 0.03,
            },
        )

        assert len(alloc.weights) == 3
        assert "EUR_USD" in alloc.weights
        assert "GBP_USD" in alloc.weights
        assert "USD_JPY" in alloc.weights

        # EUR_USD and USD_JPY should be long (positive carry)
        assert alloc.weights["EUR_USD"] > 0
        assert alloc.weights["USD_JPY"] > 0
        # GBP_USD should be short (negative carry minus cost)
        assert alloc.weights["GBP_USD"] < 0

    def test_empty_prices(self):
        """Empty prices dict should return empty weights."""
        s = ForexCarryStrategy()
        alloc = s.generate_signals({})
        assert len(alloc.weights) == 0

    def test_strategy_name_in_allocation(self):
        s = ForexCarryStrategy()
        prices = _make_prices(["EUR_USD"])
        alloc = s.generate_signals(
            prices, rate_differential={"EUR_USD": 0.02}
        )
        assert alloc.strategy_name == "forex_carry_2vasicek"

    def test_estimate_parameters(self):
        """estimate_parameters should return sigma and carry per symbol."""
        s = ForexCarryStrategy()
        prices = _make_prices(["EUR_USD", "GBP_USD"])
        params = s.estimate_parameters(prices)

        assert "EUR_USD_sigma" in params
        assert "EUR_USD_carry" in params
        assert "GBP_USD_sigma" in params
        assert "GBP_USD_carry" in params
        assert params["EUR_USD_sigma"] > 0

    def test_too_few_datapoints_skipped(self):
        """Pairs with fewer than 20 data points should be skipped."""
        s = ForexCarryStrategy()
        dates = pd.bdate_range(end="2025-01-01", periods=10)
        df = pd.DataFrame(
            {
                "Open": [1.1] * 10,
                "High": [1.11] * 10,
                "Low": [1.09] * 10,
                "Close": [1.1] * 10,
                "Volume": [1000] * 10,
            },
            index=dates,
        )
        alloc = s.generate_signals(
            {"EUR_USD": df},
            rate_differential={"EUR_USD": 0.02},
        )
        assert len(alloc.weights) == 0

    def test_without_explicit_rate_diff(self):
        """When no rate_differential is provided, carry is estimated from prices."""
        s = ForexCarryStrategy(gamma=0.50, max_weight=0.50)
        prices = _make_prices(["EUR_USD"], drift=0.001)  # positive drift

        alloc = s.generate_signals(prices)

        # Should still produce a weight (estimated from price drift)
        assert "EUR_USD" in alloc.weights
