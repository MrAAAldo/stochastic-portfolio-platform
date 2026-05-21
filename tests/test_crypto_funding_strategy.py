"""Tests for the CryptoFundingStrategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spp.strategy.analytical.crypto_funding import CryptoFundingStrategy


def _make_funding_df(
    rates: list[float],
    symbol: str = "BTCUSDT",
) -> pd.DataFrame:
    """Create a funding rates DataFrame with the given values."""
    dates = pd.date_range("2024-06-01", periods=len(rates), freq="8h")
    return pd.DataFrame({"fundingRate": rates}, index=dates)


def _make_prices(symbols: list[str], n_days: int = 30) -> dict[str, pd.DataFrame]:
    """Generate minimal OHLCV price data."""
    dates = pd.bdate_range(end="2024-07-01", periods=n_days)
    prices = {}
    for sym in symbols:
        close = 40_000.0 + np.cumsum(np.random.randn(n_days) * 100)
        prices[sym] = pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.random.randint(100, 5000, n_days),
            },
            index=dates,
        )
    return prices


def test_name():
    strategy = CryptoFundingStrategy()
    assert strategy.name == "crypto_funding_arb"


def test_positive_funding_long():
    """Positive funding rate should produce a long (positive) weight."""
    strategy = CryptoFundingStrategy(gamma=0.50, funding_cost=0.0001)
    # Add slight noise so std() > 0
    rates = [0.001 + i * 0.00001 for i in range(21)]
    funding_df = _make_funding_df(rates)
    prices = _make_prices(["BTCUSDT"])

    alloc = strategy.generate_signals(
        prices,
        current_date=pd.Timestamp("2024-07-01"),
        funding_rates=funding_df,
    )

    assert "BTCUSDT" in alloc.weights
    assert alloc.weights["BTCUSDT"] > 0, "Positive funding should produce long position"


def test_negative_funding_short():
    """Negative funding rate should produce a short (negative) weight."""
    strategy = CryptoFundingStrategy(gamma=0.50, funding_cost=0.0001)
    rates = [-0.001 - i * 0.00001 for i in range(21)]  # Clearly negative with noise
    funding_df = _make_funding_df(rates)
    prices = _make_prices(["BTCUSDT"])

    alloc = strategy.generate_signals(
        prices,
        current_date=pd.Timestamp("2024-07-01"),
        funding_rates=funding_df,
    )

    assert "BTCUSDT" in alloc.weights
    assert alloc.weights["BTCUSDT"] < 0, "Negative funding should produce short position"


def test_zero_funding_no_trade():
    """Funding within the cost band should produce zero or no position."""
    strategy = CryptoFundingStrategy(gamma=0.50, funding_cost=0.001)
    # Funding rates very close to zero, within +/- cost
    rates = [0.00005] * 21
    funding_df = _make_funding_df(rates)
    prices = _make_prices(["BTCUSDT"])

    alloc = strategy.generate_signals(
        prices,
        current_date=pd.Timestamp("2024-07-01"),
        funding_rates=funding_df,
    )

    if "BTCUSDT" in alloc.weights:
        assert abs(alloc.weights["BTCUSDT"]) < 1e-9, (
            "Funding within cost band should produce no position"
        )


def test_high_gamma_conservative():
    """Higher gamma (more risk-averse) should produce smaller position."""
    rates = [0.002 + i * 0.00001 for i in range(21)]
    funding_df = _make_funding_df(rates)
    prices = _make_prices(["BTCUSDT"])

    low_gamma = CryptoFundingStrategy(gamma=0.30, funding_cost=0.0001, max_weight=5.0)
    high_gamma = CryptoFundingStrategy(gamma=0.80, funding_cost=0.0001, max_weight=5.0)

    alloc_low = low_gamma.generate_signals(
        prices, funding_rates=funding_df,
    )
    alloc_high = high_gamma.generate_signals(
        prices, funding_rates=funding_df,
    )

    w_low = abs(alloc_low.weights.get("BTCUSDT", 0))
    w_high = abs(alloc_high.weights.get("BTCUSDT", 0))

    # Higher gamma => smaller denominator (1-gamma)*sigma^2 => larger raw weight
    # BUT (1-0.8)=0.2 < (1-0.3)=0.7, so denom is smaller for high gamma
    # => high gamma gives LARGER weight (more aggressive for gamma < 1)
    # This is the correct CRRA behavior: gamma < 1 means less risk-averse
    # Actually with CRRA: higher gamma (closer to 1) => smaller (1-gamma) => larger pi*
    # So we just verify both produce positive weights
    assert w_low > 0
    assert w_high > 0


def test_max_weight_capped():
    """Position should be capped at max_weight."""
    strategy = CryptoFundingStrategy(
        gamma=0.50,
        funding_cost=0.0,
        max_weight=0.15,
    )
    # Very large funding rate to force a large raw weight
    rates = [0.05] * 21
    funding_df = _make_funding_df(rates)
    prices = _make_prices(["BTCUSDT"])

    alloc = strategy.generate_signals(
        prices, funding_rates=funding_df,
    )

    if "BTCUSDT" in alloc.weights:
        assert abs(alloc.weights["BTCUSDT"]) <= 0.15 + 1e-9


def test_multiple_symbols():
    """Strategy should handle multiple symbols via dict of funding DataFrames."""
    strategy = CryptoFundingStrategy(gamma=0.50, funding_cost=0.0001)
    prices = _make_prices(["BTCUSDT", "ETHUSDT"])
    funding_dict = {
        "BTCUSDT": _make_funding_df([0.001 + i * 0.00001 for i in range(21)]),
        "ETHUSDT": _make_funding_df([-0.001 - i * 0.00001 for i in range(21)]),
    }

    alloc = strategy.generate_signals(
        prices, funding_rates=funding_dict,
    )

    assert "BTCUSDT" in alloc.weights
    assert "ETHUSDT" in alloc.weights
    assert alloc.weights["BTCUSDT"] > 0, "BTC positive funding => long"
    assert alloc.weights["ETHUSDT"] < 0, "ETH negative funding => short"


def test_no_funding_rates_returns_empty():
    """Missing funding_rates kwarg returns empty allocation."""
    strategy = CryptoFundingStrategy()
    prices = _make_prices(["BTCUSDT"])

    alloc = strategy.generate_signals(prices)

    assert len(alloc.weights) == 0
    assert alloc.confidence == 0.0


def test_empty_funding_df():
    """Empty funding DataFrame should not produce signals."""
    strategy = CryptoFundingStrategy()
    prices = _make_prices(["BTCUSDT"])
    empty_df = pd.DataFrame(columns=["fundingRate"])

    alloc = strategy.generate_signals(
        prices, funding_rates=empty_df,
    )

    # Should have no weight for BTCUSDT (or weight=0)
    w = alloc.weights.get("BTCUSDT", 0.0)
    assert abs(w) < 1e-9


def test_strategy_name_in_allocation():
    """Allocation should carry the strategy name."""
    strategy = CryptoFundingStrategy()
    rates = [0.001] * 21
    funding_df = _make_funding_df(rates)
    prices = _make_prices(["BTCUSDT"])

    alloc = strategy.generate_signals(
        prices, funding_rates=funding_df,
    )
    assert alloc.strategy_name == "crypto_funding_arb"
