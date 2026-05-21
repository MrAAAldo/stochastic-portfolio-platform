"""Tests for the Trading Advisor Agent (RAG-powered decisions)."""

import json
from unittest.mock import MagicMock, patch

import pytest

from spp.agents.knowledge_base import BacktestKnowledgeBase
from spp.agents.advisor import (
    TradingAdvisorAgent,
    _parse_backtest_metrics,
    ADVISOR_SYSTEM_PROMPT,
)


@pytest.fixture
def kb(tmp_path):
    return BacktestKnowledgeBase(db_path=tmp_path / "test_advisor.db")


@pytest.fixture
def populated_kb(kb):
    kb.store_backtest(
        strategy_name="merton_vasicek",
        assets=["SPY"],
        metrics={"total_return": 0.15, "sharpe_ratio": 0.67, "max_drawdown": -0.08},
        gamma=0.50,
        market_regime="bull",
    )
    kb.store_backtest(
        strategy_name="equal_weight",
        assets=["SPY"],
        metrics={"total_return": 0.10, "sharpe_ratio": 0.45, "max_drawdown": -0.12},
        market_regime="bull",
    )
    kb.store_market_snapshot("SPY", mu=0.10, sigma=0.18, regime="bull")
    return kb


def test_parse_backtest_metrics():
    result_str = (
        "Backtest: merton_vasicek_log\n"
        "Assets: SPY\n"
        "Period: 2015-01-02 → 2024-12-31 (2517 days)\n"
        "---\n"
        "Total return:    45.23%\n"
        "Annual return:   12.50%\n"
        "Annual vol:      18.30%\n"
        "Sharpe ratio:    0.683\n"
        "Sortino ratio:   0.912\n"
        "Max drawdown:    8.50%\n"
        "Calmar ratio:    1.471\n"
        "VaR (95%):       2.10%\n"
        "CVaR (95%):      3.20%\n"
        "Win rate:        55.0%\n"
        "Total trades:    24"
    )
    metrics = _parse_backtest_metrics(result_str)
    assert metrics["total_return"] == pytest.approx(0.4523)
    assert metrics["sharpe_ratio"] == pytest.approx(0.683)
    assert metrics["max_drawdown"] == pytest.approx(0.085)
    assert metrics["total_trades"] == pytest.approx(24)


def test_parse_backtest_metrics_empty():
    metrics = _parse_backtest_metrics("No data available")
    assert metrics == {}


def test_advisor_system_prompt_has_placeholder():
    # The system prompt should have a {retrieved_context} placeholder
    assert "{retrieved_context}" in ADVISOR_SYSTEM_PROMPT


def test_advisor_prompt_injection(populated_kb):
    """Verify RAG context is injected into system prompt."""
    with patch("spp.agents.base._get_client", return_value=None):
        mock_ctx = MagicMock()
        advisor = TradingAdvisorAgent(mock_ctx, kb=populated_kb)
        prompt = advisor.system_prompt
        # Should contain data from populated KB
        assert "merton_vasicek" in prompt
        assert "Sharpe" in prompt


def test_advisor_offline_mode(kb):
    """Without API key, advisor returns offline message."""
    with patch("spp.agents.base._get_client", return_value=None):
        mock_ctx = MagicMock()
        advisor = TradingAdvisorAgent(mock_ctx, kb=kb)
        response = advisor.chat("What strategy should I use?")
        assert "Offline" in response or "offline" in response.lower()


def test_advisor_stores_decision(populated_kb):
    """Verify that chat() stores the decision in KB."""
    with patch("spp.agents.base._get_client", return_value=None):
        mock_ctx = MagicMock()
        advisor = TradingAdvisorAgent(mock_ctx, kb=populated_kb)
        advisor.chat("Should I buy SPY?")

        decisions = populated_kb.retrieve_decision_history()
        assert len(decisions) == 1
        assert "SPY" in decisions[0]["question"]


def test_advisor_has_retrieval_tools(kb):
    """Verify advisor has knowledge base tools."""
    with patch("spp.agents.base._get_client", return_value=None):
        mock_ctx = MagicMock()
        advisor = TradingAdvisorAgent(mock_ctx, kb=kb)
        tool_names = [t["name"] for t in advisor.tools]
        assert "retrieve_past_backtests" in tool_names
        assert "retrieve_best_strategies" in tool_names
        assert "get_market_snapshot" in tool_names
        assert "store_backtest_result" in tool_names
        assert "run_and_store_backtest" in tool_names
        assert "get_advisor_track_record" in tool_names
        assert "get_past_decisions" in tool_names


def test_advisor_has_standard_tools(kb):
    """Verify advisor also has all standard CIO tools."""
    with patch("spp.agents.base._get_client", return_value=None):
        mock_ctx = MagicMock()
        advisor = TradingAdvisorAgent(mock_ctx, kb=kb)
        tool_names = [t["name"] for t in advisor.tools]
        assert "fetch_market_data" in tool_names
        assert "run_backtest" in tool_names
        assert "estimate_parameters" in tool_names


def test_advisor_knowledge_base_property(kb):
    with patch("spp.agents.base._get_client", return_value=None):
        mock_ctx = MagicMock()
        advisor = TradingAdvisorAgent(mock_ctx, kb=kb)
        assert advisor.knowledge_base is kb


def test_format_context_shows_track_record(kb):
    """When there are evaluated decisions, context includes track record."""
    for outcome, ret in [("win", 0.05), ("loss", -0.02), ("win", 0.03)]:
        dec_id = kb.store_decision("q", "ctx", "rec")
        kb.update_decision_outcome(dec_id, outcome, ret)

    ctx = kb.format_context_for_agent()
    assert "Track Record" in ctx
    assert "67%" in ctx or "66%" in ctx  # 2/3 accuracy
