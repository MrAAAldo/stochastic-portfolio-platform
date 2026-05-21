"""Portfolio Overview page."""

from __future__ import annotations

import logging

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

logger = logging.getLogger(__name__)


def render():
    st.title("Portfolio Overview")

    # Config
    from spp.core.config import load_config, get_default_config_path

    config = load_config(get_default_config_path())
    default_assets = [a.symbol for a in config.universe.assets] or ["SPY", "QQQ", "TLT", "GLD"]

    # Asset selection
    col1, col2 = st.columns([2, 1])
    with col1:
        assets = st.multiselect(
            "Select Assets",
            options=default_assets,
            default=default_assets[:3] if len(default_assets) >= 3 else default_assets,
        )
    with col2:
        start_date = st.date_input("Start Date", value=pd.Timestamp("2020-01-01"))

    if not assets:
        st.warning("Select at least one asset.")
        return

    # Fetch data
    from spp.data.market_data import MarketDataService

    mds = MarketDataService()

    with st.spinner("Fetching market data..."):
        prices = {}
        try:
            for sym in assets:
                df = mds.fetch(sym, start=str(start_date))
                if not df.empty:
                    prices[sym] = df
        except Exception as e:
            st.error(f"Error fetching data: {e}")
            return

    if not prices:
        st.error("No data available for selected assets.")
        return

    # Price chart
    st.subheader("Price History")
    fig = go.Figure()
    for sym, df in prices.items():
        normalized = df["Close"] / df["Close"].iloc[0] * 100
        fig.add_trace(go.Scatter(x=df.index, y=normalized, name=sym, mode="lines"))

    fig.update_layout(
        yaxis_title="Normalized Price (base=100)",
        xaxis_title="Date",
        hovermode="x unified",
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Parameter estimation
    st.subheader("Parameter Estimates")
    from spp.data.features import estimate_gbm, estimate_vasicek, estimate_correlation

    param_rows = []
    for sym, df in prices.items():
        gbm = estimate_gbm(df["Close"])
        param_rows.append({
            "Asset": sym,
            "μ (drift)": f"{gbm.mu:.4f}",
            "σ (vol)": f"{gbm.sigma:.4f}",
            "Observations": gbm.n_obs,
        })

    st.dataframe(pd.DataFrame(param_rows), use_container_width=True, hide_index=True)

    # Vasicek estimation from rates
    rates = mds.fetch_rates(start=str(start_date))
    if rates is not None and len(rates) > 20:
        st.subheader("Interest Rate (Vasicek) Estimates")
        vas = estimate_vasicek(rates)
        col1, col2, col3 = st.columns(3)
        col1.metric("a (mean reversion)", f"{vas.a:.4f}")
        col2.metric("b (long-term mean)", f"{vas.b:.4f}")
        col3.metric("η (rate vol)", f"{vas.eta:.4f}")

        # Correlation
        if assets:
            first_sym = list(prices.keys())[0]
            try:
                corr = estimate_correlation(prices[first_sym]["Close"], rates)
                st.metric(f"ρ ({first_sym} vs rates)", f"{corr:.4f}")
            except Exception:
                logger.warning("Failed to estimate correlation for %s", first_sym, exc_info=True)

    # Summary stats table
    st.subheader("Summary Statistics")
    stats_rows = []
    for sym, df in prices.items():
        returns = df["Close"].pct_change().dropna()
        stats_rows.append({
            "Asset": sym,
            "Last Price": f"${df['Close'].iloc[-1]:.2f}",
            "Total Return": f"{(df['Close'].iloc[-1] / df['Close'].iloc[0] - 1):.2%}",
            "Ann. Vol": f"{returns.std() * (252**0.5):.2%}",
            "Sharpe": f"{(returns.mean() * 252) / (returns.std() * (252**0.5)):.3f}" if returns.std() > 0 else "N/A",
            "Max Drawdown": f"{((df['Close'] / df['Close'].cummax()) - 1).min():.2%}",
        })
    st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)
