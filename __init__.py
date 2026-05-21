"""Stochastic Portfolio Platform — Multi-asset investment with stochastic control + AI.

Install:
    pip install -e .              # core only
    pip install -e '.[data]'      # + data providers (yfinance, fredapi, ...)
    pip install -e '.[strategy]'  # + scipy, scikit-learn
    pip install -e '.[all]'       # everything

Run:
    spp --help
    spp data fetch SPY --start 2020-01-01
    spp backtest --strategy merton_vasicek --asset SPY
"""

__version__ = "0.1.0"

__all__ = [
    "__version__",
]
