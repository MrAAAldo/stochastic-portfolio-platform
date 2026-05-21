"""Tests for the multi-market orchestrator."""

from __future__ import annotations

import pytest

from spp.core.models import TargetAllocation
from spp.execution.brokers.simulated import SimulatedBroker
from spp.orchestrator import MarketConfig, Orchestrator
from spp.strategy.base import Strategy


# ---- Mock strategy -------------------------------------------------------

class MockEquityStrategy(Strategy):
    """Simple strategy that allocates 50% to SPY."""

    @property
    def name(self) -> str:
        return "mock_equity"

    def generate_signals(self, prices, current_date=None, **kwargs):
        return TargetAllocation(
            weights={"SPY": 0.50},
            strategy_name=self.name,
        )


class MockCryptoStrategy(Strategy):
    """Simple strategy that allocates 40% to BTC."""

    @property
    def name(self) -> str:
        return "mock_crypto"

    def generate_signals(self, prices, current_date=None, **kwargs):
        return TargetAllocation(
            weights={"BTC": 0.40},
            strategy_name=self.name,
        )


# ---- Fixtures -------------------------------------------------------------

@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "test_orch.db")


@pytest.fixture
def two_market_config():
    return {
        "equity": MarketConfig(
            market_type="equity",
            symbols=["SPY"],
            max_allocation_pct=0.60,
        ),
        "crypto": MarketConfig(
            market_type="crypto",
            symbols=["BTC"],
            max_allocation_pct=0.40,
        ),
    }


@pytest.fixture
def orchestrator(two_market_config, tmp_db):
    orch = Orchestrator(
        markets=two_market_config,
        gamma=0.50,
        total_capital=100_000,
        db_path=tmp_db,
    )

    # Register components
    equity_broker = SimulatedBroker(initial_cash=60_000)
    crypto_broker = SimulatedBroker(initial_cash=40_000)

    orch.register_components(
        "equity",
        broker=equity_broker,
        strategy=MockEquityStrategy(),
    )
    orch.register_components(
        "crypto",
        broker=crypto_broker,
        strategy=MockCryptoStrategy(),
    )

    yield orch
    orch.close()


# ---- Tests ----------------------------------------------------------------

class TestOrchestrator:

    def test_run_cycle_paper(self, orchestrator):
        """A full cycle completes without errors."""
        result = orchestrator.run_cycle()

        assert "cycle" in result
        assert result["cycle"] == 0
        assert "total_value" in result
        assert result["total_value"] == pytest.approx(100_000, abs=1)
        assert result["halted"] is False
        assert "meta_weights" in result

    def test_status_shows_all_markets(self, orchestrator):
        """status() dict has entries for all configured markets."""
        status = orchestrator.status()

        assert "markets" in status
        assert "equity" in status["markets"]
        assert "crypto" in status["markets"]

        eq = status["markets"]["equity"]
        assert eq["type"] == "equity"
        assert eq["enabled"] is True
        assert eq["registered"] is True
        assert eq["broker"] == "simulated"
        assert eq["strategy"] == "mock_equity"

    def test_kill_switch_halts_all(self, tmp_db):
        """Global kill switch triggers → all markets stopped."""
        config = {
            "equity": MarketConfig(market_type="equity", symbols=["SPY"]),
        }
        orch = Orchestrator(
            markets=config,
            total_capital=100_000,
            db_path=tmp_db,
        )

        # Register a broker with much less cash than initial capital
        # so drawdown is immediate
        broker = SimulatedBroker(initial_cash=85_000)
        orch.register_components("equity", broker=broker)

        # Force the internal kill switch HWM high so drawdown triggers
        orch._global_ks._ks._hwm = 200_000
        orch._global_ks._ks._day_start_value = 200_000

        result = orch.run_cycle()
        assert result["halted"] is True
        assert orch._global_ks.is_active

        orch.close()

    def test_meta_weights_applied(self, orchestrator):
        """Per-market weights from the meta-allocator appear in the result."""
        result = orchestrator.run_cycle()

        weights = result.get("meta_weights", {})
        assert "equity" in weights
        assert "crypto" in weights
        assert sum(weights.values()) <= 1.0 + 1e-9

        # Equity (mu=0.10, sig=0.20) should get more than crypto (mu=0.30, sig=0.80)
        # because inverse-variance of equity is much higher
        assert weights["equity"] > weights["crypto"]

    def test_get_portfolio_value(self, orchestrator):
        """get_portfolio_value() sums all markets."""
        value = orchestrator.get_portfolio_value()
        assert value == pytest.approx(100_000, abs=1)

    def test_register_unknown_market_raises(self, tmp_db):
        """Registering components for an unknown market raises ValueError."""
        config = {"equity": MarketConfig(market_type="equity")}
        orch = Orchestrator(markets=config, db_path=tmp_db)

        with pytest.raises(ValueError, match="not in configured markets"):
            orch.register_components("crypto", broker=SimulatedBroker())

        orch.close()

    def test_disabled_market_skipped(self, tmp_db):
        """Disabled markets are not included in the cycle."""
        config = {
            "equity": MarketConfig(market_type="equity", enabled=True),
            "crypto": MarketConfig(market_type="crypto", enabled=False),
        }
        orch = Orchestrator(markets=config, total_capital=50_000, db_path=tmp_db)
        orch.register_components("equity", broker=SimulatedBroker(initial_cash=50_000))
        orch.register_components("crypto", broker=SimulatedBroker(initial_cash=30_000))

        result = orch.run_cycle()
        # crypto should not appear in the markets result
        assert "crypto" not in result["markets"]
        assert "equity" in result["markets"]

        orch.close()

    def test_cycle_count_increments(self, orchestrator):
        """Cycle counter increments on each run_cycle()."""
        r1 = orchestrator.run_cycle()
        r2 = orchestrator.run_cycle()

        assert r1["cycle"] == 0
        assert r2["cycle"] == 1

    def test_update_market_prices(self, orchestrator):
        """update_market_prices stores prices on the component."""
        orchestrator.update_market_prices("equity", {"SPY": 500.0})
        comp = orchestrator._components["equity"]
        assert comp.last_prices == {"SPY": 500.0}
