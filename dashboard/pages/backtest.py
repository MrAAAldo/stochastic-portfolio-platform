"""Backtest & Compare page."""

from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.graph_objects as go


def render():
    st.title("Backtest & Compare")

    from spp.core.config import load_config, get_default_config_path

    config = load_config(get_default_config_path())
    default_assets = [a.symbol for a in config.universe.assets] or ["SPY", "QQQ", "TLT"]

    # Controls
    col1, col2, col3 = st.columns(3)
    with col1:
        assets = st.multiselect(
            "Assets", options=default_assets,
            default=["SPY"] if "SPY" in default_assets else default_assets[:1],
        )
    with col2:
        start_date = st.date_input("Start Date", value=pd.Timestamp("2015-01-01"))
    with col3:
        initial_cash = st.number_input("Initial Cash ($)", value=100_000, step=10_000)

    strategies_selected = st.multiselect(
        "Strategies",
        options=["Merton-Vasicek", "Mean-Variance", "Equal-Weight"],
        default=["Merton-Vasicek", "Equal-Weight"],
    )

    utility = st.selectbox("Utility (for Merton-Vasicek)", ["log", "crra", "cara"])

    if not assets or not strategies_selected:
        st.info("Select at least one asset and one strategy.")
        return

    if st.button("Run Backtest", type="primary"):
        _run_backtest(assets, strategies_selected, str(start_date), initial_cash, utility)


def _run_backtest(
    assets: list[str],
    strategy_names: list[str],
    start: str,
    initial_cash: float,
    utility: str,
):
    from spp.backtest.engine import BacktestEngine
    from spp.data.market_data import MarketDataService
    from spp.strategy.analytical.merton_vasicek import MertonVasicekStrategy
    from spp.strategy.classical.equal_weight import EqualWeightStrategy
    from spp.strategy.classical.mean_variance import MeanVarianceStrategy

    strategy_map = {
        "Merton-Vasicek": MertonVasicekStrategy(utility_type=utility),
        "Mean-Variance": MeanVarianceStrategy(),
        "Equal-Weight": EqualWeightStrategy(),
    }

    mds = MarketDataService()

    with st.spinner("Fetching data..."):
        prices = {}
        try:
            for sym in assets:
                df = mds.fetch(sym, start=start)
                if not df.empty:
                    prices[sym] = df

            rates = mds.fetch_rates(start=start)
        except Exception as e:
            st.error(f"Error fetching data: {e}")
            return

    if not prices:
        st.error("No data available.")
        return

    engine = BacktestEngine(initial_cash=initial_cash)
    results = []

    progress = st.progress(0)
    for i, name in enumerate(strategy_names):
        strat = strategy_map.get(name)
        if strat is None:
            continue
        with st.spinner(f"Running {name}..."):
            result = engine.run(strat, prices, rates=rates)
            results.append(result)
        progress.progress((i + 1) / len(strategy_names))

    if not results:
        st.error("No results.")
        return

    # Equity curve chart
    st.subheader("Equity Curves")
    fig = go.Figure()
    for result in results:
        fig.add_trace(go.Scatter(
            x=result.equity_curve.index,
            y=result.equity_curve.values,
            name=result.strategy_name,
            mode="lines",
        ))

    fig.update_layout(
        yaxis_title="Portfolio Value ($)",
        xaxis_title="Date",
        hovermode="x unified",
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Metrics comparison table
    st.subheader("Performance Metrics")
    metrics_data = []
    for result in results:
        row = result.metrics.to_dict()
        row["Strategy"] = result.strategy_name
        metrics_data.append(row)

    df_metrics = pd.DataFrame(metrics_data)
    cols = ["Strategy"] + [c for c in df_metrics.columns if c != "Strategy"]
    st.dataframe(df_metrics[cols], use_container_width=True, hide_index=True)

    # Weights over time
    st.subheader("Portfolio Weights Over Time")
    for result in results:
        with st.expander(f"{result.strategy_name} — Weight History"):
            wh = result.weights_history.drop(columns=["_cash"], errors="ignore")
            if not wh.empty:
                fig_w = go.Figure()
                for col in wh.columns:
                    fig_w.add_trace(go.Scatter(
                        x=wh.index, y=wh[col], name=col,
                        mode="lines", stackgroup="one",
                    ))
                fig_w.update_layout(yaxis_title="Weight", height=350)
                st.plotly_chart(fig_w, use_container_width=True)

    # Trade log
    st.subheader("Trade Log")
    for result in results:
        if result.trades:
            with st.expander(f"{result.strategy_name} — {len(result.trades)} trades"):
                st.dataframe(pd.DataFrame(result.trades), use_container_width=True, hide_index=True)
