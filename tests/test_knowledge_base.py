"""Tests for the backtest knowledge base (retrieval learning store)."""

import json
import tempfile
from pathlib import Path

import pytest

from spp.agents.knowledge_base import BacktestKnowledgeBase


@pytest.fixture
def kb(tmp_path):
    """Create a knowledge base with a temporary SQLite DB."""
    db_path = tmp_path / "test_kb.db"
    return BacktestKnowledgeBase(db_path=db_path)


@pytest.fixture
def populated_kb(kb):
    """Knowledge base with some pre-loaded data."""
    # Store several backtests across strategies and regimes
    kb.store_backtest(
        strategy_name="merton_vasicek",
        assets=["SPY"],
        metrics={
            "total_return": 0.15,
            "annualized_return": 0.12,
            "annualized_volatility": 0.18,
            "sharpe_ratio": 0.67,
            "sortino_ratio": 0.85,
            "max_drawdown": -0.08,
            "calmar_ratio": 1.50,
            "var_95": -0.02,
            "cvar_95": -0.03,
            "win_rate": 0.55,
            "total_trades": 12,
        },
        gamma=0.50,
        utility_type="crra",
        market_regime="bull",
    )
    kb.store_backtest(
        strategy_name="equal_weight",
        assets=["SPY", "QQQ"],
        metrics={
            "total_return": 0.10,
            "sharpe_ratio": 0.45,
            "max_drawdown": -0.12,
        },
        market_regime="bull",
    )
    kb.store_backtest(
        strategy_name="merton_vasicek",
        assets=["SPY"],
        metrics={
            "total_return": -0.05,
            "sharpe_ratio": -0.20,
            "max_drawdown": -0.15,
        },
        gamma=0.50,
        utility_type="crra",
        market_regime="bear",
    )
    kb.store_backtest(
        strategy_name="mean_variance",
        assets=["SPY", "TLT"],
        metrics={
            "total_return": 0.08,
            "sharpe_ratio": 0.55,
            "max_drawdown": -0.06,
        },
        market_regime="high_vol",
    )

    # Store market snapshots
    kb.store_market_snapshot("SPY", mu=0.10, sigma=0.18, regime="bull", rho=0.3)
    kb.store_market_snapshot("QQQ", mu=0.15, sigma=0.25, regime="bull")

    return kb


def test_store_and_retrieve_backtest(kb):
    row_id = kb.store_backtest(
        strategy_name="test_strat",
        assets=["SPY"],
        metrics={"total_return": 0.10, "sharpe_ratio": 0.5, "max_drawdown": -0.05},
    )
    assert row_id > 0

    results = kb.retrieve_similar_backtests(strategy_name="test_strat")
    assert len(results) == 1
    assert results[0]["strategy_name"] == "test_strat"
    assert results[0]["total_return"] == pytest.approx(0.10)


def test_retrieve_by_regime(populated_kb):
    bull = populated_kb.retrieve_similar_backtests(market_regime="bull")
    assert len(bull) == 2
    assert all(r["market_regime"] == "bull" for r in bull)


def test_retrieve_by_strategy(populated_kb):
    mv = populated_kb.retrieve_similar_backtests(strategy_name="merton_vasicek")
    assert len(mv) == 2
    assert all(r["strategy_name"] == "merton_vasicek" for r in mv)


def test_retrieve_by_assets(populated_kb):
    spy_only = populated_kb.retrieve_similar_backtests(assets=["SPY"])
    assert len(spy_only) >= 2  # merton_vasicek (2) + equal_weight (1 has SPY) + mean_variance (1 has SPY)


def test_retrieve_best_strategies(populated_kb):
    best = populated_kb.retrieve_best_strategies(metric="sharpe_ratio")
    assert len(best) >= 1
    # Best by Sharpe should be sorted descending
    sharpes = [b["avg_sharpe"] for b in best]
    assert sharpes == sorted(sharpes, reverse=True)


def test_retrieve_best_by_regime(populated_kb):
    best_bull = populated_kb.retrieve_best_strategies(regime="bull")
    assert len(best_bull) >= 1
    # All results should be from bull regime backtests


def test_market_snapshot_store_retrieve(kb):
    kb.store_market_snapshot("AAPL", mu=0.12, sigma=0.22, regime="bull", rho=0.25)
    snap = kb.retrieve_latest_snapshot("AAPL")
    assert snap is not None
    assert snap["symbol"] == "AAPL"
    assert snap["mu"] == pytest.approx(0.12)
    assert snap["sigma"] == pytest.approx(0.22)
    assert snap["regime"] == "bull"


def test_market_snapshot_latest(kb):
    kb.store_market_snapshot("SPY", mu=0.08, sigma=0.15, regime="low_vol")
    kb.store_market_snapshot("SPY", mu=0.12, sigma=0.25, regime="high_vol")
    snap = kb.retrieve_latest_snapshot("SPY")
    assert snap["regime"] == "high_vol"  # Most recent


def test_regime_history(kb):
    kb.store_market_snapshot("SPY", mu=0.10, sigma=0.15, regime="low_vol")
    kb.store_market_snapshot("SPY", mu=0.08, sigma=0.25, regime="high_vol")
    kb.store_market_snapshot("SPY", mu=-0.05, sigma=0.35, regime="crisis")
    history = kb.retrieve_regime_history("SPY")
    assert len(history) == 3


def test_decision_store_and_retrieve(kb):
    dec_id = kb.store_decision(
        question="Should I buy SPY?",
        context_retrieved="Past backtests show...",
        recommendation="Buy SPY with 30% allocation",
    )
    assert dec_id > 0

    decisions = kb.retrieve_decision_history()
    assert len(decisions) == 1
    assert decisions[0]["question"] == "Should I buy SPY?"


def test_decision_outcome_feedback(kb):
    dec_id = kb.store_decision(
        question="Buy or hold?",
        context_retrieved="context",
        recommendation="Buy",
    )
    kb.update_decision_outcome(dec_id, "profitable", 0.05)

    decisions = kb.retrieve_decision_history(with_outcomes=True)
    assert len(decisions) == 1
    assert decisions[0]["outcome"] == "profitable"
    assert decisions[0]["outcome_return"] == pytest.approx(0.05)


def test_decision_accuracy(kb):
    # Store 3 decisions with outcomes
    for i, (outcome, ret) in enumerate([
        ("profitable", 0.05),
        ("loss", -0.02),
        ("profitable", 0.03),
    ]):
        dec_id = kb.store_decision("q", "ctx", "rec")
        kb.update_decision_outcome(dec_id, outcome, ret)

    acc = kb.get_decision_accuracy()
    assert acc["total_evaluated"] == 3
    assert acc["profitable"] == 2
    assert acc["accuracy"] == pytest.approx(2 / 3)


def test_decision_accuracy_empty(kb):
    acc = kb.get_decision_accuracy()
    assert acc["total_evaluated"] == 0


def test_format_context_empty(kb):
    ctx = kb.format_context_for_agent()
    assert "No historical data" in ctx


def test_format_context_with_data(populated_kb):
    ctx = populated_kb.format_context_for_agent(strategy="merton_vasicek")
    assert "Past Backtest Results" in ctx
    assert "merton_vasicek" in ctx


def test_format_context_with_regime(populated_kb):
    ctx = populated_kb.format_context_for_agent(regime="bull")
    assert "bull" in ctx


def test_format_context_with_assets(populated_kb):
    ctx = populated_kb.format_context_for_agent(assets=["SPY"])
    assert "SPY" in ctx


def test_stats(populated_kb):
    stats = populated_kb.stats()
    assert stats["backtests"] == 4
    assert stats["snapshots"] == 2
    assert stats["decisions"] == 0


def test_close(kb):
    kb.store_market_snapshot("TEST", mu=0.1, sigma=0.2)
    kb.close()
    # After close, operations should fail
    with pytest.raises(Exception):
        kb.store_market_snapshot("TEST2", mu=0.1, sigma=0.2)
