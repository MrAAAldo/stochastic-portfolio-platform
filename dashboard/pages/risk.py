"""Risk Monitor page."""

from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go


def render():
    st.title("Risk Monitor")

    from spp.core.config import load_config, get_default_config_path

    config = load_config(get_default_config_path())

    # Risk limits display
    st.subheader("Risk Limits Configuration")
    limits = config.risk_limits
    col1, col2, col3 = st.columns(3)
    col1.metric("Max Position", f"{limits.max_position_pct:.0%}")
    col2.metric("Max Drawdown (Kill Switch)", f"{limits.max_drawdown_pct:.0%}")
    col3.metric("Min Cash Reserve", f"{limits.min_cash_pct:.0%}")

    col4, col5, col6 = st.columns(3)
    col4.metric("Max Leverage", f"{limits.max_leverage:.1f}x")
    col5.metric("Long Only", "Yes" if limits.long_only else "No")
    col6.metric("Max Assets", str(limits.max_assets))

    st.markdown("---")

    # Asset selection for risk analysis
    default_assets = [a.symbol for a in config.universe.assets] or ["SPY", "QQQ"]
    assets = st.multiselect(
        "Assets to Analyze",
        options=default_assets,
        default=default_assets[:2] if len(default_assets) >= 2 else default_assets,
    )
    start_date = st.date_input("Start Date", value=pd.Timestamp("2020-01-01"))

    if not assets:
        st.info("Select at least one asset.")
        return

    # Fetch data
    from spp.data.market_data import MarketDataService

    mds = MarketDataService()
    prices = {}
    with st.spinner("Fetching data..."):
        try:
            for sym in assets:
                df = mds.fetch(sym, start=str(start_date))
                if not df.empty:
                    prices[sym] = df
        except Exception as e:
            st.error(f"Error fetching data: {e}")
            return

    if not prices:
        st.error("No data available.")
        return

    # Drawdown chart
    st.subheader("Drawdown Analysis")
    fig_dd = go.Figure()
    for sym, df in prices.items():
        cummax = df["Close"].cummax()
        drawdown = (df["Close"] - cummax) / cummax
        fig_dd.add_trace(go.Scatter(
            x=df.index, y=drawdown, name=sym, mode="lines",
            fill="tozeroy",
        ))

    # Add kill switch threshold
    fig_dd.add_hline(
        y=-limits.max_drawdown_pct,
        line_dash="dash", line_color="red",
        annotation_text=f"Kill Switch ({limits.max_drawdown_pct:.0%})",
    )
    fig_dd.update_layout(
        yaxis_title="Drawdown",
        yaxis_tickformat=".0%",
        height=400,
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    # Rolling volatility
    st.subheader("Rolling Volatility (21-day)")
    fig_vol = go.Figure()
    for sym, df in prices.items():
        returns = df["Close"].pct_change().dropna()
        rolling_vol = returns.rolling(21).std() * np.sqrt(252)
        fig_vol.add_trace(go.Scatter(
            x=rolling_vol.index, y=rolling_vol, name=sym, mode="lines",
        ))

    fig_vol.update_layout(
        yaxis_title="Annualized Volatility",
        yaxis_tickformat=".0%",
        height=400,
    )
    st.plotly_chart(fig_vol, use_container_width=True)

    # Rolling Sharpe
    st.subheader("Rolling Sharpe Ratio (63-day)")
    fig_sharpe = go.Figure()
    for sym, df in prices.items():
        returns = df["Close"].pct_change().dropna()
        rolling_mean = returns.rolling(63).mean() * 252
        rolling_std = returns.rolling(63).std() * np.sqrt(252)
        rolling_sharpe = rolling_mean / rolling_std
        fig_sharpe.add_trace(go.Scatter(
            x=rolling_sharpe.index, y=rolling_sharpe, name=sym, mode="lines",
        ))

    fig_sharpe.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_sharpe.update_layout(yaxis_title="Sharpe Ratio", height=400)
    st.plotly_chart(fig_sharpe, use_container_width=True)

    # VaR / CVaR table
    st.subheader("Risk Metrics")
    risk_rows = []
    for sym, df in prices.items():
        returns = df["Close"].pct_change().dropna()
        var_95 = np.percentile(returns, 5)
        cvar_95 = returns[returns <= var_95].mean() if len(returns[returns <= var_95]) > 0 else var_95
        risk_rows.append({
            "Asset": sym,
            "Ann. Volatility": f"{returns.std() * np.sqrt(252):.2%}",
            "VaR (95%)": f"{var_95:.2%}",
            "CVaR (95%)": f"{cvar_95:.2%}",
            "Max Drawdown": f"{((df['Close'] / df['Close'].cummax()) - 1).min():.2%}",
            "Worst Day": f"{returns.min():.2%}",
            "Best Day": f"{returns.max():.2%}",
        })
    st.dataframe(pd.DataFrame(risk_rows), use_container_width=True, hide_index=True)
