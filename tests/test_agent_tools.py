"""Tests for agent tools — all with synthetic data, no API key needed."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from spp.agents.base import BaseAgent, _get_client
from spp.agents.cio import CIOAgent
from spp.agents.analyst import MarketAnalystAgent
from spp.agents.context import PlatformContext
from spp.agents.orchestrator import AgentOrchestrator
from spp.agents.risk import RiskMonitorAgent
from spp.agents.tools import TOOL_DEFINITIONS, make_tool_handlers
from spp.backtest.engine import BacktestEngine
from spp.core.config import PlatformConfig
from spp.core.events import EventBus
from spp.core.logging import AuditLogger
from spp.core.models import (
    Asset,
    AssetClass,
    Portfolio,
    Position,
    RiskLimits,
)
from spp.data.market_data import MarketDataService
from spp.risk.kill_switch import KillSwitch
from spp.risk.limits import PreTradeLimitChecker


# ---- Fixtures ----

def _synthetic_prices(symbol: str = "SPY", n_days: int = 500) -> pd.DataFrame:
    """Generate synthetic OHLCV data with a known drift."""
    np.random.seed(42)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    close = 100 * np.exp(np.cumsum(np.random.normal(0.0004, 0.01, n_days)))
    return pd.DataFrame({
        "Open": close * 0.999,
        "High": close * 1.005,
        "Low": close * 0.995,
        "Close": close,
        "Volume": np.random.randint(1_000_000, 10_000_000, n_days),
    }, index=dates)


def _synthetic_rates(n_days: int = 500) -> pd.Series:
    """Generate synthetic interest rate data."""
    np.random.seed(123)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    rates = 0.03 + np.cumsum(np.random.normal(0, 0.001, n_days))
    rates = np.clip(rates, 0.001, 0.10)
    return pd.Series(rates, index=dates, name="rate")


def _make_ctx(
    cash: float = 100_000.0,
    spy_qty: float = 0,
    spy_price: float = 450.0,
) -> PlatformContext:
    """Build a PlatformContext with pre-cached synthetic data."""
    config = PlatformConfig()
    event_bus = EventBus()
    positions = {}
    if spy_qty > 0:
        positions["SPY"] = Position(
            asset=Asset(symbol="SPY", asset_class=AssetClass.EQUITY),
            quantity=spy_qty,
            avg_cost=spy_price,
            current_price=spy_price,
        )

    ctx = PlatformContext(
        config=config,
        event_bus=event_bus,
        market_data=MarketDataService(),
        kill_switch=KillSwitch(event_bus=event_bus),
        limit_checker=PreTradeLimitChecker(limits=config.risk_limits),
        audit=AuditLogger(log_dir="/tmp/spp_test_agent_logs"),
        portfolio=Portfolio(cash=cash, positions=positions),
        backtest_engine=BacktestEngine(initial_cash=cash),
    )

    # Pre-fill cache so tools don't hit the network
    ctx._price_cache["SPY"] = _synthetic_prices("SPY")
    ctx._price_cache["QQQ"] = _synthetic_prices("QQQ", n_days=500)
    ctx.kill_switch.initialize(ctx.portfolio.total_value)

    return ctx


@pytest.fixture
def ctx():
    return _make_ctx()


@pytest.fixture
def ctx_with_position():
    return _make_ctx(cash=55_000.0, spy_qty=100, spy_price=450.0)


@pytest.fixture
def handlers(ctx):
    return make_tool_handlers(ctx)


# ---- Tool definition tests ----

class TestToolDefinitions:

    def test_seven_tools_defined(self):
        assert len(TOOL_DEFINITIONS) == 7

    def test_all_tools_have_required_fields(self):
        for tool in TOOL_DEFINITIONS:
            assert "name" in tool
            assert "description" in tool
            assert "input_schema" in tool

    def test_tool_names(self):
        names = {t["name"] for t in TOOL_DEFINITIONS}
        expected = {
            "fetch_market_data",
            "estimate_parameters",
            "get_portfolio_status",
            "run_backtest",
            "check_risk_limits",
            "get_kill_switch_status",
            "generate_allocation",
        }
        assert names == expected


# ---- Individual tool handler tests ----

class TestFetchMarketData:

    def test_returns_summary(self, handlers, ctx):
        result = handlers["fetch_market_data"]({"symbol": "SPY"})
        assert "SPY" in result
        assert "Last price" in result
        assert "Total return" in result
        assert "volatility" in result
        assert "Max drawdown" in result

    def test_missing_symbol(self, handlers):
        result = handlers["fetch_market_data"]({"symbol": "NONEXISTENT"})
        assert "No data" in result


class TestEstimateParameters:

    def test_gbm_only(self, handlers):
        result = handlers["estimate_parameters"]({
            "symbol": "SPY", "include_rates": False,
        })
        assert "μ" in result
        assert "σ" in result
        assert "n_obs" in result

    def test_with_rates(self, handlers, ctx):
        # Inject synthetic rates
        with patch.object(ctx, "fetch_rates", return_value=_synthetic_rates()):
            handlers_with_rates = make_tool_handlers(ctx)
            result = handlers_with_rates["estimate_parameters"]({
                "symbol": "SPY", "include_rates": True,
            })
        assert "Vasicek" in result or "rate" in result.lower()


class TestGetPortfolioStatus:

    def test_empty_portfolio(self, handlers):
        result = handlers["get_portfolio_status"]({})
        assert "Portfolio Status" in result
        assert "$100,000" in result

    def test_with_position(self, ctx_with_position):
        handlers = make_tool_handlers(ctx_with_position)
        result = handlers["get_portfolio_status"]({})
        assert "SPY" in result
        assert "100.0 shares" in result


class TestRunBacktest:

    def test_merton_vasicek(self, handlers):
        result = handlers["run_backtest"]({
            "strategy": "merton_vasicek",
            "assets": ["SPY"],
        })
        assert "Sharpe" in result
        assert "Max drawdown" in result

    def test_equal_weight(self, handlers):
        result = handlers["run_backtest"]({
            "strategy": "equal_weight",
            "assets": ["SPY", "QQQ"],
        })
        assert "equal_weight" in result

    def test_unknown_strategy(self, handlers):
        result = handlers["run_backtest"]({
            "strategy": "bogus",
            "assets": ["SPY"],
        })
        assert "Unknown strategy" in result

    def test_no_data(self, handlers):
        result = handlers["run_backtest"]({
            "strategy": "equal_weight",
            "assets": ["NONEXISTENT"],
        })
        assert "No price data" in result


class TestCheckRiskLimits:

    def test_small_trade_passes(self, handlers):
        result = handlers["check_risk_limits"]({
            "symbol": "SPY", "side": "buy", "quantity": 1, "price": 450.0,
        })
        assert "PASSED" in result

    def test_huge_trade_rejected(self, handlers):
        result = handlers["check_risk_limits"]({
            "symbol": "SPY", "side": "buy", "quantity": 1000, "price": 450.0,
        })
        assert "REJECTED" in result


class TestGetKillSwitchStatus:

    def test_inactive(self, handlers):
        result = handlers["get_kill_switch_status"]({})
        assert "INACTIVE" in result
        assert "trading allowed" in result

    def test_active(self, ctx):
        ctx.kill_switch._activate("test trigger")
        handlers = make_tool_handlers(ctx)
        result = handlers["get_kill_switch_status"]({})
        assert "ACTIVE" in result
        assert "HALTED" in result


class TestGenerateAllocation:

    def test_equal_weight(self, handlers):
        result = handlers["generate_allocation"]({
            "strategy": "equal_weight",
            "assets": ["SPY", "QQQ"],
        })
        assert "SPY" in result
        assert "QQQ" in result
        assert "Cash" in result

    def test_unknown_strategy(self, handlers):
        result = handlers["generate_allocation"]({
            "strategy": "bogus",
            "assets": ["SPY"],
        })
        assert "Unknown strategy" in result


# ---- BaseAgent tests ----

class TestBaseAgent:

    def test_offline_mode_no_api_key(self, ctx):
        """Without API key, chat returns offline message."""
        cio = CIOAgent(ctx)
        cio._client = None  # Force offline
        response = cio.chat("Hello")
        assert "Offline mode" in response

    def test_token_usage_starts_zero(self, ctx):
        cio = CIOAgent(ctx)
        assert cio.token_usage["total_tokens"] == 0

    def test_reset_conversation(self, ctx):
        cio = CIOAgent(ctx)
        cio._messages.append({"role": "user", "content": "test"})
        cio.reset_conversation()
        assert len(cio._messages) == 0

    def test_extract_text_empty(self):
        assert BaseAgent._extract_text([]) == "[No text response]"


# ---- Agent tool filtering ----

class TestAgentToolFiltering:

    def test_cio_has_all_tools(self, ctx):
        cio = CIOAgent(ctx)
        assert len(cio.tools) == 7
        assert len(cio.tool_handlers) == 7

    def test_analyst_has_only_data_tools(self, ctx):
        analyst = MarketAnalystAgent(ctx)
        assert len(analyst.tools) == 2
        tool_names = {t["name"] for t in analyst.tools}
        assert tool_names == {"fetch_market_data", "estimate_parameters"}

    def test_risk_has_only_risk_tools(self, ctx):
        risk = RiskMonitorAgent(ctx)
        assert len(risk.tools) == 3
        tool_names = {t["name"] for t in risk.tools}
        assert tool_names == {"get_portfolio_status", "check_risk_limits", "get_kill_switch_status"}


# ---- Orchestrator tests ----

class TestOrchestrator:

    def test_offline_mode(self, ctx):
        orch = AgentOrchestrator(ctx)
        # Force all agents offline
        orch.cio._client = None
        response = orch.analyze("Test question")
        assert "Offline mode" in response

    def test_token_usage_aggregation(self, ctx):
        orch = AgentOrchestrator(ctx)
        usage = orch.token_usage
        assert usage["total_tokens"] == 0

    def test_all_agents_initialized(self, ctx):
        orch = AgentOrchestrator(ctx)
        assert orch.analyst is not None
        assert orch.risk_monitor is not None
        assert orch.cio is not None


# ---- Tool loop mock test ----

class TestToolLoop:

    def test_chat_with_mocked_api(self, ctx):
        """Simulate a full tool-use loop with a mocked Anthropic client."""
        cio = CIOAgent(ctx)

        # Mock the Anthropic client
        mock_client = MagicMock()
        cio._client = mock_client

        # First response: Claude wants to use a tool
        tool_use_block = MagicMock()
        tool_use_block.type = "tool_use"
        tool_use_block.name = "get_kill_switch_status"
        tool_use_block.input = {}
        tool_use_block.id = "tool_123"

        first_response = MagicMock()
        first_response.stop_reason = "tool_use"
        first_response.content = [tool_use_block]
        first_response.usage.input_tokens = 100
        first_response.usage.output_tokens = 50

        # Second response: Final text
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = "The kill switch is inactive. Trading is allowed."

        second_response = MagicMock()
        second_response.stop_reason = "end_turn"
        second_response.content = [text_block]
        second_response.usage.input_tokens = 200
        second_response.usage.output_tokens = 100

        mock_client.messages.create.side_effect = [first_response, second_response]

        result = cio.chat("What is the kill switch status?")
        assert "kill switch" in result.lower()
        assert cio.token_usage["total_tokens"] == 450  # 300 in + 150 out
        assert mock_client.messages.create.call_count == 2

    def test_unknown_tool_handled(self, ctx):
        """Unknown tool returns error message without crashing."""
        cio = CIOAgent(ctx)
        result = cio._execute_tool("nonexistent_tool", {})
        assert "Error: unknown tool" in result
