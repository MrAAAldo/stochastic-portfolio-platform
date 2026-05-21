"""SPP Dashboard — Streamlit application.

Launch with:
    streamlit run spp/dashboard/app.py

Or from CLI:
    python -m spp.dashboard.app
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on path
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import streamlit as st

st.set_page_config(
    page_title="SPP — Stochastic Portfolio Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar navigation
st.sidebar.title("SPP Dashboard")
page = st.sidebar.radio(
    "Navigation",
    ["Portfolio Overview", "Backtest & Compare", "Risk Monitor"],
)

if page == "Portfolio Overview":
    from spp.dashboard.pages.portfolio import render
    render()
elif page == "Backtest & Compare":
    from spp.dashboard.pages.backtest import render
    render()
elif page == "Risk Monitor":
    from spp.dashboard.pages.risk import render
    render()

# Footer
st.sidebar.markdown("---")
st.sidebar.caption("Stochastic Portfolio Platform v0.1.0")
st.sidebar.caption("Tesis: Control Estocástico en Optimización de Portafolios")


if __name__ == "__main__":
    import subprocess
    subprocess.run(["streamlit", "run", __file__])
