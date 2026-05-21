"""Tests for the Kelly-CRRA prediction market strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spp.strategy.analytical.prediction_market import PredictionMarketStrategy


def _make_price_df(close_price: float, n_days: int = 30) -> pd.DataFrame:
    """Create a minimal OHLCV DataFrame with constant close price."""
    dates = pd.bdate_range("2024-06-01", periods=n_days, tz="UTC")
    return pd.DataFrame(
        {
            "Open": close_price,
            "High": close_price + 0.01,
            "Low": close_price - 0.01,
            "Close": close_price,
            "Volume": 1000.0,
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


def test_name():
    strategy = PredictionMarketStrategy()
    assert strategy.name == "prediction_market_crra"


def test_optimal_weight_known():
    """p=0.40, q=0.60, gamma=0.50 -> raw = (0.60-0.40)/((1-0.50)*0.40*0.60) = 0.2/0.12 ~ 1.667, clamped to 0.20."""
    strategy = PredictionMarketStrategy(gamma=0.50, max_bet_pct=0.20, min_edge=0.01)
    prices = {"CONTRACT1": _make_price_df(0.40)}

    allocation = strategy.generate_signals(
        prices, current_date=None, beliefs={"CONTRACT1": 0.60}
    )

    assert "CONTRACT1" in allocation.weights
    assert allocation.weights["CONTRACT1"] == pytest.approx(0.20)


def test_no_edge():
    """p=0.50, q=0.50 -> edge=0 -> no bet."""
    strategy = PredictionMarketStrategy(gamma=0.50, max_bet_pct=0.20, min_edge=0.01)
    prices = {"CONTRACT1": _make_price_df(0.50)}

    allocation = strategy.generate_signals(
        prices, current_date=None, beliefs={"CONTRACT1": 0.50}
    )

    # No weight should be assigned (edge = 0)
    assert allocation.weights.get("CONTRACT1", 0.0) == pytest.approx(0.0)


def test_negative_edge():
    """q < p -> negative weight (sell/short the contract)."""
    strategy = PredictionMarketStrategy(gamma=0.50, max_bet_pct=0.20, min_edge=0.01)
    prices = {"CONTRACT1": _make_price_df(0.60)}

    allocation = strategy.generate_signals(
        prices, current_date=None, beliefs={"CONTRACT1": 0.40}
    )

    assert "CONTRACT1" in allocation.weights
    assert allocation.weights["CONTRACT1"] < 0.0
    # Should be clamped to -0.20
    assert allocation.weights["CONTRACT1"] == pytest.approx(-0.20)


def test_edge_below_threshold():
    """|q - p| < min_edge -> no bet."""
    strategy = PredictionMarketStrategy(gamma=0.50, max_bet_pct=0.20, min_edge=0.05)
    prices = {"CONTRACT1": _make_price_df(0.50)}

    allocation = strategy.generate_signals(
        prices, current_date=None, beliefs={"CONTRACT1": 0.52}
    )

    # Edge is 0.02 < min_edge of 0.05
    assert allocation.weights.get("CONTRACT1", 0.0) == pytest.approx(0.0)


def test_extreme_price_near_zero():
    """p -> 0 should return weight 0 (safe behavior)."""
    strategy = PredictionMarketStrategy(gamma=0.50, max_bet_pct=0.20, min_edge=0.01)
    prices = {"CONTRACT1": _make_price_df(0.0005)}

    allocation = strategy.generate_signals(
        prices, current_date=None, beliefs={"CONTRACT1": 0.50}
    )

    # Price too extreme, should return 0
    assert allocation.weights.get("CONTRACT1", 0.0) == pytest.approx(0.0)


def test_extreme_price_near_one():
    """p -> 1 should return weight 0 (safe behavior)."""
    strategy = PredictionMarketStrategy(gamma=0.50, max_bet_pct=0.20, min_edge=0.01)
    prices = {"CONTRACT1": _make_price_df(0.9995)}

    allocation = strategy.generate_signals(
        prices, current_date=None, beliefs={"CONTRACT1": 0.50}
    )

    # Price too extreme, should return 0
    assert allocation.weights.get("CONTRACT1", 0.0) == pytest.approx(0.0)


def test_multiple_contracts():
    """Multiple symbols in prices dict, each with a belief."""
    strategy = PredictionMarketStrategy(gamma=0.50, max_bet_pct=0.15, min_edge=0.01)
    prices = {
        "CONTRACT_A": _make_price_df(0.40),
        "CONTRACT_B": _make_price_df(0.70),
        "CONTRACT_C": _make_price_df(0.50),
    }
    beliefs = {
        "CONTRACT_A": 0.55,  # bullish edge
        "CONTRACT_B": 0.60,  # bearish edge
        "CONTRACT_C": 0.50,  # no edge
    }

    allocation = strategy.generate_signals(
        prices, current_date=None, beliefs=beliefs
    )

    # CONTRACT_A: positive weight (q > p)
    assert allocation.weights.get("CONTRACT_A", 0.0) > 0.0
    # CONTRACT_B: negative weight (q < p)
    assert allocation.weights.get("CONTRACT_B", 0.0) < 0.0
    # CONTRACT_C: no weight (no edge)
    assert allocation.weights.get("CONTRACT_C", 0.0) == pytest.approx(0.0)


def test_gamma_one_handles_log_utility():
    """gamma=1 (log utility) should not raise division by zero."""
    strategy = PredictionMarketStrategy(gamma=1.0, max_bet_pct=0.20, min_edge=0.01)
    prices = {"CONTRACT1": _make_price_df(0.40)}

    # This should not raise
    allocation = strategy.generate_signals(
        prices, current_date=None, beliefs={"CONTRACT1": 0.60}
    )

    # For log utility: pi* = (q - p) / (p * (1 - p)) = 0.2 / 0.24 ~ 0.833, clamped to 0.20
    assert "CONTRACT1" in allocation.weights
    assert allocation.weights["CONTRACT1"] == pytest.approx(0.20)


def test_no_beliefs_no_weights():
    """If no beliefs provided, no weights generated."""
    strategy = PredictionMarketStrategy()
    prices = {"CONTRACT1": _make_price_df(0.50)}

    allocation = strategy.generate_signals(prices, current_date=None)

    assert len(allocation.weights) == 0


def test_empty_prices():
    """Empty prices dict returns empty weights."""
    strategy = PredictionMarketStrategy()

    allocation = strategy.generate_signals({}, current_date=None, beliefs={"X": 0.6})

    assert len(allocation.weights) == 0


def test_estimate_parameters_noop():
    """estimate_parameters is a no-op for prediction strategy."""
    strategy = PredictionMarketStrategy()
    result = strategy.estimate_parameters({})
    assert result == {}
