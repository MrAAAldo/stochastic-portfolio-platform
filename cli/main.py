"""CLI interface for the Stochastic Portfolio Platform.

Commands:
    data fetch    — Download market data
    backtest      — Run backtest
    paper-trade   — Start paper trading (Fase 3)
    dashboard     — Launch dashboard (Fase 4)
"""

from __future__ import annotations

import sys
from pathlib import Path

import click


def _load_dotenv() -> None:
    """Load .env file from project root if available."""
    for candidate in [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent.parent / ".env",
    ]:
        if candidate.exists():
            import os
            with open(candidate) as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip())
            break


_load_dotenv()


@click.group()
@click.version_option(version="0.1.0", prog_name="spp")
def cli():
    """Stochastic Portfolio Platform — Multi-asset investment with stochastic control + AI."""
    pass


# ---- Data Commands ----

@cli.group()
def data():
    """Data pipeline commands."""
    pass


@data.command("fetch")
@click.argument("symbols", nargs=-1, required=True)
@click.option("--start", default="2020-01-01", help="Start date (YYYY-MM-DD)")
@click.option("--end", default=None, help="End date (YYYY-MM-DD)")
@click.option("--provider", default="yahoo", help="Data provider: yahoo, fred, crypto")
def data_fetch(symbols: tuple[str, ...], start: str, end: str | None, provider: str):
    """Fetch market data for one or more symbols.

    Examples:
        spp data fetch SPY QQQ --start 2020-01-01
        spp data fetch BTC/USDT --provider crypto
    """
    from ..data.market_data import MarketDataService

    mds = MarketDataService()
    for symbol in symbols:
        click.echo(f"Fetching {symbol}...")
        df = mds.fetch(symbol, start=start, end=end)
        if df.empty:
            click.echo(f"  No data found for {symbol}")
        else:
            click.echo(
                f"  {len(df)} rows: {df.index[0].date()} → {df.index[-1].date()}"
            )
            click.echo(
                f"  Last close: {df['Close'].iloc[-1]:.2f}"
            )


@data.command("estimate")
@click.argument("symbol")
@click.option("--start", default="2020-01-01", help="Start date")
@click.option("--end", default=None, help="End date")
def data_estimate(symbol: str, start: str, end: str | None):
    """Estimate GBM parameters (μ, σ) for a symbol.

    Example:
        spp data estimate SPY --start 2020-01-01
    """
    from ..data.features import estimate_gbm
    from ..data.market_data import MarketDataService

    mds = MarketDataService()
    df = mds.fetch(symbol, start=start, end=end)
    if df.empty:
        click.echo(f"No data for {symbol}")
        return

    params = estimate_gbm(df["Close"])
    click.echo(f"GBM Parameters for {symbol}:")
    click.echo(f"  μ (drift):      {params.mu:.4f}")
    click.echo(f"  σ (volatility): {params.sigma:.4f}")
    click.echo(f"  n observations: {params.n_obs}")


# ---- Backtest Commands ----

@cli.command("backtest")
@click.option("--strategy", default="merton_vasicek", help="Strategy: merton_vasicek, equal_weight, mean_variance")
@click.option("--asset", "-a", multiple=True, default=["SPY"], help="Assets to trade")
@click.option("--start", default="2015-01-01", help="Start date")
@click.option("--end", default=None, help="End date")
@click.option("--cash", default=100000.0, help="Initial cash")
@click.option("--utility", default="log", help="Utility type: log, crra, cara")
@click.option("--report", default=None, help="Output HTML report path")
@click.option("--compare", is_flag=True, help="Compare all strategies")
@click.option(
    "--regime",
    default="long_only",
    help="Regulatory regime: unrestricted, long_only, mx_siefore_inicial, "
         "mx_siefore_pension, mx_fpb. Affects how raw weights are truncated.",
)
@click.option(
    "--explain",
    is_flag=True,
    help="Show derivation details (formula, parameters, truncation reason) "
         "for each recommendation.",
)
def backtest(
    strategy: str,
    asset: tuple[str, ...],
    start: str,
    end: str | None,
    cash: float,
    utility: str,
    report: str | None,
    compare: bool,
    regime: str,
    explain: bool,
):
    """Run a backtest.

    Examples:
        spp backtest --strategy merton_vasicek --asset SPY --start 2015-01-01
        spp backtest --compare --asset SPY QQQ
    """
    from ..backtest.engine import BacktestEngine
    from ..backtest.report import generate_html_report
    from ..data.market_data import MarketDataService
    from ..strategy.analytical.merton_vasicek import MertonVasicekStrategy
    from ..strategy.classical.equal_weight import EqualWeightStrategy
    from ..strategy.classical.mean_variance import MeanVarianceStrategy

    # Fetch data
    click.echo("Fetching data...")
    mds = MarketDataService()
    prices = {}
    for sym in asset:
        df = mds.fetch(sym, start=start, end=end)
        if not df.empty:
            prices[sym] = df
            click.echo(f"  {sym}: {len(df)} days")

    if not prices:
        click.echo("No data available. Aborting.")
        return

    # Fetch rates
    rates = mds.fetch_rates(start=start, end=end)
    click.echo(f"  Rates: {len(rates)} observations")

    # Build strategies
    strategies_map = {
        "merton_vasicek": MertonVasicekStrategy(
            utility_type=utility, regime=regime,
        ),
        "equal_weight": EqualWeightStrategy(),
        "mean_variance": MeanVarianceStrategy(),
    }
    click.echo(f"  Regime: {regime}")

    if compare:
        strats = list(strategies_map.values())
    else:
        if strategy not in strategies_map:
            click.echo(f"Unknown strategy: {strategy}")
            return
        strats = [strategies_map[strategy]]

    # Run backtests
    engine = BacktestEngine(initial_cash=cash)
    results = []

    for strat in strats:
        click.echo(f"\nRunning {strat.name}...")
        result = engine.run(strat, prices, rates=rates)
        results.append(result)
        click.echo(result.summary())

    # Generate report
    if report or compare:
        path = report or "backtest_report.html"
        generate_html_report(results, path)
        click.echo(f"\nReport saved to {path}")


# ---- Agent Commands ----

@cli.group()
def agent():
    """AI agent commands — Claude-powered investment analysis."""
    pass


@agent.command("chat")
def agent_chat():
    """Interactive chat with the CIO agent.

    Example:
        spp agent chat
    """
    from ..agents.cio import CIOAgent
    from ..agents.context import PlatformContext

    click.echo("Initializing CIO agent...")
    ctx = PlatformContext.create()
    cio = CIOAgent(ctx)
    click.echo("CIO agent ready. Type 'quit' to exit, 'reset' to clear history.\n")

    while True:
        try:
            user_input = click.prompt("You", prompt_suffix="> ")
        except (EOFError, KeyboardInterrupt):
            click.echo("\nGoodbye.")
            break

        if user_input.strip().lower() == "quit":
            break
        if user_input.strip().lower() == "reset":
            cio.reset_conversation()
            click.echo("[Conversation reset]\n")
            continue
        if not user_input.strip():
            continue

        click.echo("\nCIO is thinking...\n")
        response = cio.chat(user_input)
        click.echo(f"CIO> {response}\n")

    usage = cio.token_usage
    if usage["total_tokens"] > 0:
        click.echo(
            f"\nTokens used — input: {usage['input_tokens']:,}, "
            f"output: {usage['output_tokens']:,}, "
            f"total: {usage['total_tokens']:,}"
        )


@agent.command("analyze")
@click.argument("symbol")
@click.option("--start", default="2020-01-01", help="Start date")
def agent_analyze(symbol: str, start: str):
    """Quick analysis of an asset using the Market Analyst agent.

    Example:
        spp agent analyze SPY
    """
    from ..agents.analyst import MarketAnalystAgent
    from ..agents.context import PlatformContext

    click.echo(f"Analyzing {symbol}...")
    ctx = PlatformContext.create()
    analyst = MarketAnalystAgent(ctx)
    response = analyst.chat(
        f"Analyze {symbol} starting from {start}. "
        "Estimate GBM and Vasicek parameters, interpret the results, "
        "and identify the current market regime."
    )
    click.echo(f"\n{response}")


@agent.command("risk-report")
def agent_risk_report():
    """Generate a risk report using the Risk Monitor agent.

    Example:
        spp agent risk-report
    """
    from ..agents.context import PlatformContext
    from ..agents.risk import RiskMonitorAgent

    click.echo("Generating risk report...")
    ctx = PlatformContext.create()
    risk = RiskMonitorAgent(ctx)
    response = risk.chat(
        "Generate a comprehensive risk report. "
        "Check portfolio status, kill switch, and all risk limits. "
        "Flag anything approaching thresholds."
    )
    click.echo(f"\n{response}")


@agent.command("compare")
@click.option("--asset", "-a", multiple=True, default=["SPY"], help="Assets to compare")
@click.option("--start", default="2015-01-01", help="Start date")
def agent_compare(asset: tuple[str, ...], start: str):
    """Compare strategies using the CIO agent.

    Example:
        spp agent compare -a SPY -a QQQ -a TLT
    """
    from ..agents.cio import CIOAgent
    from ..agents.context import PlatformContext

    assets_str = ", ".join(asset)
    click.echo(f"Comparing strategies for {assets_str}...")
    ctx = PlatformContext.create()
    cio = CIOAgent(ctx)
    response = cio.chat(
        f"Compare merton_vasicek, mean_variance, and equal_weight strategies "
        f"for assets [{assets_str}] starting from {start}. "
        "Run backtests for each, then recommend the best strategy with reasoning."
    )
    click.echo(f"\n{response}")

    usage = cio.token_usage
    if usage["total_tokens"] > 0:
        click.echo(
            f"\nTokens used — input: {usage['input_tokens']:,}, "
            f"output: {usage['output_tokens']:,}, "
            f"total: {usage['total_tokens']:,}"
        )


# ---- Paper Trading ----

# ---- Advisor (RAG-powered) ----

@agent.command("advisor")
def agent_advisor():
    """Interactive chat with the Trading Advisor (RAG-powered).

    The advisor learns from past backtest results and uses retrieval
    to ground recommendations in historical evidence.

    Example:
        spp agent advisor
    """
    from ..agents.advisor import TradingAdvisorAgent
    from ..agents.context import PlatformContext
    from ..agents.knowledge_base import BacktestKnowledgeBase

    click.echo("Initializing Trading Advisor with knowledge base...")
    ctx = PlatformContext.create()
    kb = BacktestKnowledgeBase()
    stats = kb.stats()
    click.echo(
        f"Knowledge base: {stats['backtests']} backtests, "
        f"{stats['snapshots']} snapshots, {stats['decisions']} decisions"
    )
    advisor = TradingAdvisorAgent(ctx, kb=kb)
    click.echo("Advisor ready. Type 'quit' to exit.\n")

    while True:
        try:
            user_input = click.prompt("You", prompt_suffix="> ")
        except (EOFError, KeyboardInterrupt):
            click.echo("\nGoodbye.")
            break

        if user_input.strip().lower() == "quit":
            break
        if not user_input.strip():
            continue

        click.echo("\nAdvisor is thinking...\n")
        response = advisor.chat(user_input)
        click.echo(f"Advisor> {response}\n")

    usage = advisor.token_usage
    if usage["total_tokens"] > 0:
        click.echo(
            f"\nTokens used — input: {usage['input_tokens']:,}, "
            f"output: {usage['output_tokens']:,}, "
            f"total: {usage['total_tokens']:,}"
        )


@agent.command("build-knowledge")
@click.option("--asset", "-a", multiple=True, default=["SPY", "QQQ", "TLT"], help="Assets")
@click.option("--start", default="2015-01-01", help="Start date")
@click.option("--regime", default="unknown", help="Current market regime label")
def agent_build_knowledge(asset: tuple[str, ...], start: str, regime: str):
    """Run backtests across strategies and store results in knowledge base.

    This builds the advisor's experience. Run periodically to keep
    the knowledge base current.

    Example:
        spp agent build-knowledge -a SPY -a QQQ --regime bull
    """
    from ..agents.knowledge_base import BacktestKnowledgeBase
    from ..backtest.engine import BacktestEngine
    from ..data.features import estimate_gbm, estimate_vasicek, estimate_correlation
    from ..data.market_data import MarketDataService
    from ..strategy.analytical.merton_vasicek import MertonVasicekStrategy
    from ..strategy.classical.equal_weight import EqualWeightStrategy
    from ..strategy.classical.mean_variance import MeanVarianceStrategy

    kb = BacktestKnowledgeBase()
    mds = MarketDataService()

    # Fetch data
    click.echo("Fetching data...")
    prices = {}
    for sym in asset:
        df = mds.fetch(sym, start=start)
        if not df.empty:
            prices[sym] = df
            click.echo(f"  {sym}: {len(df)} days")

    if not prices:
        click.echo("No data available.")
        return

    rates = mds.fetch_rates(start=start)

    # Store market snapshots
    click.echo("\nEstimating parameters...")
    for sym in prices:
        try:
            gbm = estimate_gbm(prices[sym]["Close"])
            rho_val = 0.0
            vas_a, vas_b, vas_eta = 0.0, 0.0, 0.0
            if not rates.empty:
                rho_val = estimate_correlation(prices[sym]["Close"], rates)
                vas = estimate_vasicek(rates)
                vas_a, vas_b, vas_eta = vas.a, vas.b, vas.eta
            kb.store_market_snapshot(
                sym, mu=gbm.mu, sigma=gbm.sigma, regime=regime,
                a=vas_a, b=vas_b, eta=vas_eta, rho=rho_val,
            )
            click.echo(f"  {sym}: mu={gbm.mu:.4f}, sigma={gbm.sigma:.4f}")
        except Exception as e:
            click.echo(f"  {sym}: estimation failed ({e})")

    # Run backtests
    strategies = {
        "merton_vasicek": MertonVasicekStrategy(utility_type="log"),
        "merton_vasicek_crra": MertonVasicekStrategy(utility_type="crra"),
        "equal_weight": EqualWeightStrategy(),
        "mean_variance": MeanVarianceStrategy(),
    }
    engine = BacktestEngine(initial_cash=100_000)

    click.echo("\nRunning backtests...")
    for name, strat in strategies.items():
        try:
            result = engine.run(strat, prices, rates=rates)
            m = result.metrics
            metrics_dict = {
                "total_return": m.total_return,
                "annualized_return": m.annualized_return,
                "annualized_volatility": m.annualized_volatility,
                "sharpe_ratio": m.sharpe_ratio,
                "sortino_ratio": m.sortino_ratio,
                "max_drawdown": m.max_drawdown,
                "calmar_ratio": m.calmar_ratio,
                "var_95": m.var_95,
                "cvar_95": m.cvar_95,
                "win_rate": m.win_rate,
                "total_trades": m.total_trades,
                "start_date": str(m.start_date),
                "end_date": str(m.end_date),
            }
            kb.store_backtest(
                strategy_name=name,
                assets=list(asset),
                metrics=metrics_dict,
                market_regime=regime,
            )
            click.echo(f"  {name}: Sharpe={m.sharpe_ratio:.3f}, Return={m.total_return:.2%}")
        except Exception as e:
            click.echo(f"  {name}: failed ({e})")

    stats = kb.stats()
    click.echo(
        f"\nKnowledge base updated: {stats['backtests']} backtests, "
        f"{stats['snapshots']} snapshots"
    )


# ---- Data Commands (new markets) ----

@data.command("fetch-pm")
@click.argument("query")
@click.option("--limit", default=10, help="Max results")
def data_fetch_polymarket(query: str, limit: int):
    """Search Polymarket for prediction markets.

    Example:
        spp data fetch-pm "bitcoin" --limit 5
    """
    from ..data.providers.polymarket import PolymarketProvider

    provider = PolymarketProvider()
    click.echo(f"Searching Polymarket for '{query}'...")
    markets = provider.fetch_markets(query=query, limit=limit)
    if not markets:
        click.echo("No markets found.")
        return

    for m in markets:
        click.echo(
            f"  {m.get('question', m.get('condition_id', ''))[:80]}\n"
            f"    Price: {m.get('price', 'N/A')} | Volume: {m.get('volume', 0):,}\n"
        )


# ---- Orchestrator Commands ----

@cli.group("orchestrator")
def orchestrator_group():
    """Multi-market orchestrator commands."""
    pass


@orchestrator_group.command("run")
@click.option("--paper/--live", default=True, help="Paper or live mode")
@click.option("--cycles", default=1, help="Number of cycles to run")
def orchestrator_run(paper: bool, cycles: int):
    """Run the multi-market orchestrator.

    Example:
        spp orchestrator run --paper --cycles 1
    """
    from ..orchestrator import Orchestrator
    from ..core.config import load_config, get_default_config_path

    config = load_config(get_default_config_path())
    click.echo(f"Orchestrator starting ({'paper' if paper else 'LIVE'} mode)...")

    try:
        orch = Orchestrator.from_config(config, paper=paper)
    except Exception as e:
        click.echo(f"Failed to initialize orchestrator: {e}")
        return

    for i in range(cycles):
        click.echo(f"\nCycle {i + 1}/{cycles}...")
        result = orch.run_cycle()
        if "error" in result:
            click.echo(f"  Error: {result['error']}")
        else:
            click.echo(f"  Total value: ${result.get('total_value', 0):,.2f}")
            for mkt, val in result.get("market_values", {}).items():
                weight = result.get("meta_weights", {}).get(mkt, 0)
                click.echo(f"  {mkt}: ${val:,.2f} ({weight:.1%})")


@orchestrator_group.command("status")
def orchestrator_status():
    """Show current orchestrator status."""
    from ..orchestrator import Orchestrator
    from ..core.config import load_config, get_default_config_path

    config = load_config(get_default_config_path())
    try:
        orch = Orchestrator.from_config(config)
        status = orch.status()
        click.echo(f"\nOrchestrator Status")
        click.echo(f"  Total value: ${status.get('total_value', 0):,.2f}")
        click.echo(f"  Markets: {', '.join(status.get('markets', {}).keys())}")
        click.echo(f"  Kill switch: {status.get('kill_switch', 'unknown')}")
    except Exception as e:
        click.echo(f"Cannot get status: {e}")


# ---- Bot Commands ----

@cli.group("bot")
def bot():
    """Daily trading bot commands."""
    pass


@bot.command("run-once")
@click.option("--paper/--live", default=True, help="Paper or live mode")
def bot_run_once(paper: bool):
    """Execute one trading cycle and send Telegram report.

    Example:
        spp bot run-once --paper
    """
    from ..core.config import load_config, get_default_config_path
    from ..orchestrator import Orchestrator
    from ..notifications.telegram import TelegramNotifier
    from ..scheduler.daily_runner import DailyRunner

    config = load_config(get_default_config_path())

    click.echo("Initializing bot...")
    try:
        orch = Orchestrator.from_config(config, paper=paper)
    except Exception as e:
        click.echo(f"Failed: {e}")
        return

    notifier = TelegramNotifier(
        bot_token=config.telegram.bot_token,
        chat_id=config.telegram.chat_id,
    )
    runner = DailyRunner(orchestrator=orch, notifier=notifier)

    click.echo("Running cycle...")
    result = runner.run_once()

    if "error" in result:
        click.echo(f"Error: {result['error']}")
    else:
        click.echo(f"Done. Portfolio value: ${result.get('total_value', 0):,.2f}")
        if notifier.is_configured:
            click.echo("Telegram report sent.")
        else:
            click.echo("Telegram not configured (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID).")


@bot.command("status")
def bot_status():
    """Show bot status and last run info."""
    from ..persistence.state_db import StateDB

    try:
        db = StateDB()
        snapshot = db.get_latest_snapshot()
        if snapshot:
            click.echo(f"\nLast snapshot: {snapshot.get('date', 'N/A')}")
            click.echo(f"  Portfolio value: ${snapshot.get('total_portfolio_value', 0):,.2f}")
        else:
            click.echo("No snapshots found. Run 'spp bot run-once' first.")
        db.close()
    except Exception as e:
        click.echo(f"Cannot get status: {e}")


def _build_strategy(name: str, utility: str = "log"):
    """Build a strategy instance by name. Shared across all paper-trade subcommands."""
    from ..strategy.analytical.merton_vasicek import MertonVasicekStrategy
    from ..strategy.classical.equal_weight import EqualWeightStrategy
    from ..strategy.classical.mean_variance import MeanVarianceStrategy

    strategies_map = {
        "merton_vasicek": MertonVasicekStrategy(utility_type=utility),
        "equal_weight": EqualWeightStrategy(),
        "mean_variance": MeanVarianceStrategy(),
    }

    # Lazy-load new market strategies
    if name == "prediction_market":
        from ..strategy.analytical.prediction_market import PredictionMarketStrategy
        strategies_map["prediction_market"] = PredictionMarketStrategy()
    elif name == "crypto_funding":
        from ..strategy.analytical.crypto_funding import CryptoFundingStrategy
        strategies_map["crypto_funding"] = CryptoFundingStrategy()
    elif name == "forex_carry":
        from ..strategy.analytical.forex_carry import ForexCarryStrategy
        strategies_map["forex_carry"] = ForexCarryStrategy()

    return strategies_map.get(name)


def _get_paper_trader(strategy: str, asset: tuple[str, ...], utility: str, cash: float = 100_000.0):
    """Build a PaperTrader instance. Shared across subcommands."""
    from ..execution.paper_trader import PaperTrader

    strat = _build_strategy(strategy, utility)
    if strat is None:
        click.echo(f"Unknown strategy: {strategy}")
        return None
    return PaperTrader(strategy=strat, assets=list(asset), initial_cash=cash)


@cli.group("paper-trade")
def paper_trade():
    """Paper trading commands."""
    pass


@paper_trade.command("start")
@click.option("--strategy", default="merton_vasicek", help="Strategy: merton_vasicek, equal_weight, mean_variance")
@click.option("--asset", "-a", multiple=True, default=["SPY"], help="Assets to trade")
@click.option("--cash", default=100000.0, help="Initial cash")
@click.option("--utility", default="log", help="Utility type: log, crra, cara")
def paper_trade_start(strategy: str, asset: tuple[str, ...], cash: float, utility: str):
    """Initialize and run one step of paper trading.

    Example:
        spp paper-trade start --strategy merton_vasicek -a SPY -a QQQ --cash 100000
    """
    pt = _get_paper_trader(strategy, asset, utility, cash)
    if pt is None:
        return
    click.echo(f"Paper trading initialized: {strategy}, assets={list(asset)}, cash=${cash:,.0f}")
    result = pt.step()
    _print_step_result(result)


@paper_trade.command("step")
@click.option("--strategy", default="merton_vasicek", help="Strategy")
@click.option("--asset", "-a", multiple=True, default=["SPY"], help="Assets")
@click.option("--utility", default="log", help="Utility type")
def paper_trade_step(strategy: str, asset: tuple[str, ...], utility: str):
    """Run one evaluation cycle.

    Example:
        spp paper-trade step --strategy merton_vasicek -a SPY
    """
    pt = _get_paper_trader(strategy, asset, utility)
    if pt is None:
        return
    _print_step_result(pt.step())


@paper_trade.command("status")
@click.option("--strategy", default="merton_vasicek", help="Strategy")
@click.option("--asset", "-a", multiple=True, default=["SPY"], help="Assets")
@click.option("--utility", default="log", help="Utility type")
def paper_trade_status(strategy: str, asset: tuple[str, ...], utility: str):
    """Show current paper trading status.

    Example:
        spp paper-trade status
    """
    pt = _get_paper_trader(strategy, asset, utility)
    if pt is None:
        return
    status = pt.status()

    click.echo(f"\nPaper Trading Status")
    click.echo(f"  Strategy:    {status['strategy']}")
    click.echo(f"  Active:      {status['active']}")
    click.echo(f"  Steps:       {status['step_count']}")
    click.echo(f"  Cash:        ${status['cash']:,.2f}")
    click.echo(f"  Positions:   ${status['positions_value']:,.2f}")
    click.echo(f"  Total Equity: ${status['total_equity']:,.2f}")
    click.echo(f"  Trades:      {status['total_trades']}")
    click.echo(f"  Kill Switch: {status['kill_switch']}")

    if status['positions']:
        click.echo(f"\n  Positions:")
        for sym, pos in status['positions'].items():
            click.echo(
                f"    {sym}: {pos['quantity']:.2f} shares @ ${pos['avg_cost']:.2f} "
                f"(now ${pos['current_price']:.2f}, PnL: ${pos['pnl']:.2f})"
            )


@paper_trade.command("history")
@click.option("--strategy", default="merton_vasicek", help="Strategy")
@click.option("--asset", "-a", multiple=True, default=["SPY"], help="Assets")
@click.option("--utility", default="log", help="Utility type")
def paper_trade_history(strategy: str, asset: tuple[str, ...], utility: str):
    """Show trade history.

    Example:
        spp paper-trade history
    """
    pt = _get_paper_trader(strategy, asset, utility)
    if pt is None:
        return
    hist = pt.history()

    trades = hist["trade_history"]
    if not trades:
        click.echo("No trades yet.")
        return

    click.echo(f"\nTrade History ({len(trades)} trades):")
    for t in trades[-20:]:  # Show last 20
        click.echo(
            f"  [{t['timestamp'][:19]}] {t['side'].upper()} {t['quantity']:.2f} "
            f"{t['symbol']} @ ${t['price']:.2f}"
        )


@paper_trade.command("stop")
@click.option("--strategy", default="merton_vasicek", help="Strategy")
@click.option("--asset", "-a", multiple=True, default=["SPY"], help="Assets")
@click.option("--utility", default="log", help="Utility type")
def paper_trade_stop(strategy: str, asset: tuple[str, ...], utility: str):
    """Stop paper trading and save state."""
    pt = _get_paper_trader(strategy, asset, utility)
    if pt is None:
        return
    pt.stop()
    click.echo("Paper trading stopped. State saved.")


def _print_step_result(result: dict):
    """Pretty-print a paper trading step result."""
    if "error" in result:
        click.echo(f"  Error: {result['error']}")
        return

    click.echo(f"\n  Step {result['step']}:")
    click.echo(f"  Equity: ${result['equity']:,.2f}")
    click.echo(f"  Cash:   ${result['cash']:,.2f}")
    click.echo(f"  Rebalanced: {result['rebalanced']}")

    if result.get("trades_executed"):
        click.echo(f"  Trades:")
        for t in result["trades_executed"]:
            click.echo(
                f"    {t['side'].upper()} {t['quantity']:.2f} {t['symbol']} @ ${t['price']:.2f}"
            )


# ---- Dashboard ----

@cli.command("dashboard")
@click.option("--port", default=8501, help="Port number")
def dashboard(port: int):
    """Launch Streamlit dashboard.

    Example:
        spp dashboard --port 8501
    """
    import subprocess
    from pathlib import Path

    app_path = Path(__file__).parent.parent / "dashboard" / "app.py"
    if not app_path.exists():
        click.echo("Dashboard app not found.")
        return

    click.echo(f"Launching dashboard on port {port}...")
    subprocess.run(["streamlit", "run", str(app_path), "--server.port", str(port)])


if __name__ == "__main__":
    cli()
