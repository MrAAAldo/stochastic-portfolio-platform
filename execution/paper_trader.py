"""Paper trading engine.

Uses real market data with simulated execution. Persists state to JSON
so sessions survive restarts.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ..core.config import load_config, get_default_config_path, PlatformConfig
from ..core.models import (
    Asset,
    AssetClass,
    Order,
    OrderSide,
    OrderStatus,
    Portfolio,
    Position,
    TargetAllocation,
)
from ..data.market_data import MarketDataService
from ..execution.brokers.simulated import SimulatedBroker
from ..portfolio.allocator import Allocator
from ..portfolio.costs import CostModel
from ..portfolio.rebalancer import Rebalancer
from ..risk.kill_switch import KillSwitch
from ..risk.limits import PreTradeLimitChecker
from ..strategy.base import Strategy

logger = logging.getLogger(__name__)

_DEFAULT_STATE_PATH = Path("data/paper_trade_state.json")


class PaperTrader:
    """Paper trading engine with state persistence.

    Usage:
        pt = PaperTrader(strategy=my_strategy, assets=["SPY", "QQQ"])
        pt.step()          # Run one evaluation cycle
        pt.status()        # Show current state
        pt.save_state()    # Persist to disk
    """

    def __init__(
        self,
        strategy: Strategy,
        assets: list[str],
        initial_cash: float = 100_000.0,
        config: PlatformConfig | None = None,
        state_path: str | Path = _DEFAULT_STATE_PATH,
    ) -> None:
        self._config = config or load_config(get_default_config_path())
        self._strategy = strategy
        self._assets = assets
        self._state_path = Path(state_path)
        self._state_path.parent.mkdir(parents=True, exist_ok=True)

        self._mds = MarketDataService()
        self._broker = SimulatedBroker(initial_cash=initial_cash)
        self._allocator = Allocator()
        self._rebalancer = Rebalancer(
            threshold_pct=self._config.strategy.rebalance_threshold_pct,
            frequency_days=self._config.strategy.rebalance_frequency_days,
        )
        self._costs = CostModel()
        self._limits = PreTradeLimitChecker(self._config.risk_limits)
        self._kill_switch = KillSwitch(
            max_drawdown_pct=self._config.risk_limits.max_drawdown_pct,
        )

        # Lookback: fetch last N days of data for strategy signals
        lookback_days = self._config.strategy.lookback_days
        from datetime import timedelta
        self._lookback_start = str(
            (datetime.now(UTC) - timedelta(days=lookback_days + 60)).date()
        )

        # State
        self._equity_history: list[dict[str, Any]] = []
        self._trade_history: list[dict[str, Any]] = []
        self._step_count = 0
        self._active = True

        # Try to restore saved state
        self._load_state()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self) -> dict[str, Any]:
        """Execute one evaluation cycle: fetch prices, evaluate, trade if needed."""
        if not self._active:
            return {"error": "Paper trading stopped (kill switch or manual stop)"}

        # Fetch latest prices
        prices: dict[str, pd.DataFrame] = {}
        current_prices: dict[str, float] = {}
        for sym in self._assets:
            df = self._mds.fetch(sym, start=self._lookback_start, use_cache=True)
            if not df.empty:
                prices[sym] = df
                current_prices[sym] = float(df["Close"].iloc[-1])

        if not current_prices:
            return {"error": "No price data available"}

        # Fetch rates
        rates = self._mds.fetch_rates(start=self._lookback_start)

        # Build portfolio snapshot
        portfolio = self._build_portfolio(current_prices)

        # Kill switch check (returns False if halted)
        equity = portfolio.total_value
        if not self._kill_switch.check(equity):
            self._active = False
            logger.warning("Kill switch triggered at equity %.2f", equity)
            return {"error": "Kill switch triggered", "equity": equity}

        # Generate strategy signals
        target = self._strategy.generate_signals(
            prices, current_date=pd.Timestamp.now(), rates=rates,
        )

        # Check rebalance
        now = pd.Timestamp.now()
        result: dict[str, Any] = {
            "step": self._step_count,
            "timestamp": str(now),
            "equity": equity,
            "cash": self._broker.get_cash(),
            "positions": {s: p.quantity for s, p in self._broker.get_positions().items()},
            "target_weights": target.weights,
            "rebalanced": False,
        }

        if self._rebalancer.should_rebalance(portfolio, target, now):
            orders = self._allocator.generate_orders(portfolio, target, current_prices)
            executed = []
            rejected = []
            for order in orders:
                price = current_prices.get(order.asset.symbol)
                if price is None:
                    continue
                # Gate 1: pre-trade limit check
                check_result = self._limits.check(order, portfolio)
                if not check_result:
                    logger.warning(
                        "Order rejected by Gate 1: %s %s — %s",
                        order.side.value, order.asset.symbol, check_result,
                    )
                    rejected.append({
                        "symbol": order.asset.symbol,
                        "side": order.side.value,
                        "reason": str(check_result),
                    })
                    continue
                filled_order = order.model_copy(update={"filled_price": price})
                filled_order = self._broker.submit_order(filled_order)
                if filled_order.status.value == "filled":
                    trade = {
                        "step": self._step_count,
                        "timestamp": str(now),
                        "symbol": order.asset.symbol,
                        "side": order.side.value,
                        "quantity": order.quantity,
                        "price": price,
                    }
                    self._trade_history.append(trade)
                    executed.append(trade)

            self._rebalancer.mark_rebalanced(now)
            result["rebalanced"] = True
            result["trades_executed"] = executed
            result["rejected_orders"] = rejected

        # Record equity
        self._equity_history.append({
            "step": self._step_count,
            "timestamp": str(now),
            "equity": equity,
        })

        self._step_count += 1
        self.save_state()
        return result

    def status(self) -> dict[str, Any]:
        """Return current paper trading status."""
        positions = self._broker.get_positions()
        cash = self._broker.get_cash()
        pos_value = sum(p.market_value for p in positions.values())
        return {
            "active": self._active,
            "strategy": self._strategy.name,
            "assets": self._assets,
            "step_count": self._step_count,
            "cash": cash,
            "positions_value": pos_value,
            "total_equity": cash + pos_value,
            "positions": {
                sym: {
                    "quantity": p.quantity,
                    "avg_cost": p.avg_cost,
                    "current_price": p.current_price,
                    "pnl": p.unrealized_pnl,
                }
                for sym, p in positions.items()
            },
            "total_trades": len(self._trade_history),
            "kill_switch": "triggered" if not self._active else "ok",
        }

    def history(self) -> dict[str, Any]:
        """Return trade and equity history."""
        return {
            "equity_history": self._equity_history,
            "trade_history": self._trade_history,
        }

    def stop(self) -> None:
        """Stop paper trading and save state."""
        self._active = False
        self.save_state()
        logger.info("Paper trading stopped.")

    def start(self) -> None:
        """Resume paper trading."""
        self._active = True
        self.save_state()
        logger.info("Paper trading resumed.")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_state(self) -> None:
        """Save current state to JSON."""
        state = {
            "strategy_name": self._strategy.name,
            "assets": self._assets,
            "active": self._active,
            "step_count": self._step_count,
            "cash": self._broker.get_cash(),
            "positions": {
                sym: {
                    "symbol": p.asset.symbol,
                    "quantity": p.quantity,
                    "avg_cost": p.avg_cost,
                    "current_price": p.current_price,
                }
                for sym, p in self._broker.get_positions().items()
            },
            "equity_history": self._equity_history,
            "trade_history": self._trade_history,
        }
        with open(self._state_path, "w") as f:
            json.dump(state, f, indent=2)

    def _load_state(self) -> None:
        """Restore state from JSON if it exists."""
        if not self._state_path.exists():
            return

        try:
            with open(self._state_path) as f:
                state = json.load(f)

            # Only restore if same strategy and assets
            if (
                state.get("strategy_name") == self._strategy.name
                and set(state.get("assets", [])) == set(self._assets)
            ):
                self._active = state.get("active", True)
                self._step_count = state.get("step_count", 0)
                self._equity_history = state.get("equity_history", [])
                self._trade_history = state.get("trade_history", [])

                # Restore broker state by re-creating with saved cash
                saved_cash = state.get("cash", self._broker.get_cash())
                self._broker = SimulatedBroker(initial_cash=saved_cash)
                for sym, pos_data in state.get("positions", {}).items():
                    # Simulate a buy to restore position
                    asset = Asset(symbol=sym, asset_class=AssetClass.EQUITY)
                    order = Order(
                        asset=asset,
                        side=OrderSide.BUY,
                        quantity=pos_data["quantity"],
                        filled_price=pos_data["avg_cost"],
                    )
                    self._broker.submit_order(order)

                logger.info(
                    "Restored paper trading state: step=%d, equity=%.2f",
                    self._step_count, self._broker.get_cash(),
                )
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            logger.warning("Failed to restore paper trading state", exc_info=True)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_portfolio(self, current_prices: dict[str, float]) -> Portfolio:
        """Build a Portfolio snapshot from current broker state."""
        positions = {}
        for sym, pos in self._broker.get_positions().items():
            price = current_prices.get(sym, pos.current_price)
            positions[sym] = Position(
                asset=pos.asset,
                quantity=pos.quantity,
                avg_cost=pos.avg_cost,
                current_price=price,
            )
        return Portfolio(
            cash=self._broker.get_cash(),
            positions=positions,
            risk_limits=self._config.risk_limits,
        )
