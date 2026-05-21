"""Tests for PlatformContext creation and strategy factory."""

import pytest

from spp.agents.context import PlatformContext
from spp.backtest.engine import BacktestEngine
from spp.core.config import PlatformConfig
from spp.core.events import EventBus
from spp.core.logging import AuditLogger
from spp.core.models import Portfolio, RiskLimits
from spp.data.market_data import MarketDataService
from spp.risk.kill_switch import KillSwitch
from spp.risk.limits import PreTradeLimitChecker
from spp.strategy.analytical.merton_vasicek import MertonVasicekStrategy
from spp.strategy.classical.equal_weight import EqualWeightStrategy
from spp.strategy.classical.mean_variance import MeanVarianceStrategy


# ---- Helpers ----

def _make_ctx() -> PlatformContext:
    """Build a minimal PlatformContext for testing (no I/O)."""
    config = PlatformConfig()
    event_bus = EventBus()
    return PlatformContext(
        config=config,
        event_bus=event_bus,
        market_data=MarketDataService(),
        kill_switch=KillSwitch(event_bus=event_bus),
        limit_checker=PreTradeLimitChecker(limits=config.risk_limits),
        audit=AuditLogger(log_dir="/tmp/spp_test_logs"),
        portfolio=Portfolio(cash=100_000.0),
        backtest_engine=BacktestEngine(initial_cash=100_000.0),
    )


# ---- PlatformContext ----

class TestPlatformContext:

    def test_create_from_defaults(self):
        """PlatformContext.create() builds a valid context."""
        ctx = PlatformContext.create()
        assert ctx.config is not None
        assert ctx.event_bus is not None
        assert ctx.market_data is not None
        assert ctx.kill_switch is not None
        assert ctx.limit_checker is not None
        assert ctx.portfolio is not None
        assert ctx.backtest_engine is not None

    def test_get_strategy_merton_vasicek(self):
        ctx = _make_ctx()
        strategy = ctx.get_strategy("merton_vasicek")
        assert isinstance(strategy, MertonVasicekStrategy)

    def test_get_strategy_equal_weight(self):
        ctx = _make_ctx()
        strategy = ctx.get_strategy("equal_weight")
        assert isinstance(strategy, EqualWeightStrategy)

    def test_get_strategy_mean_variance(self):
        ctx = _make_ctx()
        strategy = ctx.get_strategy("mean_variance")
        assert isinstance(strategy, MeanVarianceStrategy)

    def test_get_strategy_default(self):
        ctx = _make_ctx()
        strategy = ctx.get_strategy()  # uses config default
        assert isinstance(strategy, MertonVasicekStrategy)

    def test_get_strategy_unknown_raises(self):
        ctx = _make_ctx()
        with pytest.raises(ValueError, match="Unknown strategy"):
            ctx.get_strategy("nonexistent_strategy")

    def test_price_cache(self):
        """Price cache starts empty."""
        ctx = _make_ctx()
        assert ctx._price_cache == {}

    def test_portfolio_initial_state(self):
        ctx = PlatformContext.create()
        assert ctx.portfolio.total_value == ctx.config.model_parameters.X0
        assert ctx.portfolio.cash == ctx.config.model_parameters.X0
        assert len(ctx.portfolio.positions) == 0

    def test_kill_switch_initialized(self):
        ctx = PlatformContext.create()
        status = ctx.kill_switch.status()
        assert status["active"] is False
        assert status["hwm"] > 0
