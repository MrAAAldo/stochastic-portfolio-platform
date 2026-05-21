"""Tests for the paper trading engine."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from spp.core.models import Asset, AssetClass, TargetAllocation
from spp.execution.paper_trader import PaperTrader
from spp.strategy.base import Strategy


class MockStrategy(Strategy):
    """Simple strategy that allocates 60% to first asset."""

    @property
    def name(self) -> str:
        return "mock_60_40"

    def generate_signals(self, prices, current_date=None, **kwargs):
        symbols = list(prices.keys())
        if len(symbols) == 1:
            return TargetAllocation(weights={symbols[0]: 0.6})
        weights = {s: 1.0 / len(symbols) for s in symbols}
        return TargetAllocation(weights=weights)


def _make_mock_df(symbol: str = "SPY", price: float = 500.0) -> pd.DataFrame:
    """Create a minimal price DataFrame."""
    dates = pd.date_range("2024-01-01", periods=252, freq="B")
    np.random.seed(42)
    returns = np.random.normal(0.0004, 0.01, len(dates))
    prices = price * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {"Open": prices, "High": prices * 1.01, "Low": prices * 0.99,
         "Close": prices, "Volume": 1_000_000},
        index=dates,
    )


@pytest.fixture
def tmp_state(tmp_path):
    return tmp_path / "paper_state.json"


@pytest.fixture
def mock_mds():
    """Patch MarketDataService so no real network calls."""
    with patch("spp.execution.paper_trader.MarketDataService") as MockMDS:
        instance = MockMDS.return_value
        instance.fetch.return_value = _make_mock_df()
        instance.fetch_rates.return_value = pd.Series(
            0.04 * np.ones(252),
            index=pd.date_range("2024-01-01", periods=252, freq="B"),
            name="rate",
        )
        yield instance


class TestPaperTrader:

    def test_init(self, tmp_state, mock_mds):
        pt = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            initial_cash=50_000,
            state_path=tmp_state,
        )
        assert pt._active is True
        assert pt._step_count == 0

    def test_step_returns_result(self, tmp_state, mock_mds):
        pt = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            state_path=tmp_state,
        )
        result = pt.step()

        assert "error" not in result
        assert "equity" in result
        assert "step" in result
        assert result["step"] == 0
        assert result["equity"] > 0

    def test_step_increments(self, tmp_state, mock_mds):
        pt = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            state_path=tmp_state,
        )
        pt.step()
        pt.step()
        assert pt._step_count == 2

    def test_status(self, tmp_state, mock_mds):
        pt = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            state_path=tmp_state,
        )
        status = pt.status()
        assert status["active"] is True
        assert status["strategy"] == "mock_60_40"
        assert status["total_equity"] > 0

    def test_stop_and_start(self, tmp_state, mock_mds):
        pt = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            state_path=tmp_state,
        )
        pt.stop()
        assert pt._active is False

        result = pt.step()
        assert "error" in result

        pt.start()
        assert pt._active is True

    def test_state_persistence(self, tmp_state, mock_mds):
        pt = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            state_path=tmp_state,
        )
        pt.step()
        pt.save_state()

        assert tmp_state.exists()
        with open(tmp_state) as f:
            state = json.load(f)
        assert state["step_count"] == 1
        assert state["strategy_name"] == "mock_60_40"

    def test_state_restore(self, tmp_state, mock_mds):
        # First session
        pt1 = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            state_path=tmp_state,
        )
        pt1.step()
        pt1.step()
        pt1.save_state()

        # Second session
        pt2 = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            state_path=tmp_state,
        )
        assert pt2._step_count == 2

    def test_history(self, tmp_state, mock_mds):
        pt = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            state_path=tmp_state,
        )
        pt.step()
        hist = pt.history()
        assert len(hist["equity_history"]) == 1

    def test_kill_switch_trigger(self, tmp_state, mock_mds):
        """Kill switch should halt trading when triggered."""
        pt = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            initial_cash=100_000,
            state_path=tmp_state,
        )
        # Simulate extreme drawdown by forcing kill switch
        pt._kill_switch._hwm = 200_000  # Set high water mark high
        result = pt.step()
        # The equity (~100k) is 50% below hwm (200k) — kill switch triggers
        assert pt._active is False
        assert "error" in result
        assert "kill" in result["error"].lower() or "Kill" in result["error"]

    def test_corrupted_json_restore(self, tmp_state, mock_mds):
        """Corrupted JSON state file should not crash init."""
        tmp_state.write_text("{invalid json!!!")
        pt = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            state_path=tmp_state,
        )
        # Should start fresh despite corrupted file
        assert pt._step_count == 0
        assert pt._active is True

    def test_no_price_data(self, tmp_state, mock_mds):
        """Step returns error when no price data available."""
        mock_mds.fetch.return_value = pd.DataFrame()
        pt = PaperTrader(
            strategy=MockStrategy(),
            assets=["SPY"],
            state_path=tmp_state,
        )
        result = pt.step()
        assert "error" in result
