# Stochastic Portfolio Platform (SPP)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-590%20passing-brightgreen.svg)](#tests)

**Operational implementation of stochastic control for portfolio optimization
with regulatory constraints.** Multi-asset CLI platform that materializes the
mathematical framework (HJB equation, verification theorem, HARA Stone-Geary
solver) into a reproducible engine with backtest, paper trading and risk gates.

This is the operational artifact of the thesis
*Control Estocástico en Optimización de Portafolios de Inversión*
(A. Mendoza Rebollar, FCFM-BUAP, 2026). See [Citation](#citation) below.

---

## Install

```bash
pip install -e '.[all]'           # everything (providers, RL, dashboard)

# Or selective installs:
pip install -e .                  # core only (numpy, pandas, click, scipy)
pip install -e '.[data]'          # + yfinance, fredapi, alpaca, ccxt
pip install -e '.[strategy]'      # + scikit-learn (Ledoit-Wolf covariance)
pip install -e '.[rl]'            # + PyTorch, stable-baselines3
pip install -e '.[dashboard]'     # + Streamlit, Plotly
```

Requires Python 3.10+.

## Quick Start

```bash
# Fetch market data
spp data fetch SPY QQQ TLT --start 2020-01-01

# Estimate model parameters
spp data estimate SPY --start 2020-01-01

# Run backtest (single strategy)
spp backtest --strategy merton_vasicek --asset SPY

# Compare strategies
spp backtest --compare --asset SPY QQQ --report report.html

# Paper trading
spp paper-trade start --asset SPY --strategy merton_vasicek
spp paper-trade status
```

## Strategies

| Strategy | Type | Description |
|----------|------|-------------|
| `merton_vasicek` | Analytical | Merton optimal policy with Vasicek stochastic rate |
| `multi_asset_merton` | Analytical | Multi-asset Merton with covariance estimation |
| `general_case` | Analytical | n risky assets + Vasicek (Case General) |
| `hara_stone_geary` | Analytical | HARA Stone-Geary with subsistence floor (pension floor formulation) |
| `equal_weight` | Classical | 1/N equal allocation benchmark |
| `mean_variance` | Classical | Markowitz mean-variance optimization |

## Architecture

```
Data Providers → MarketDataService → Strategy Engine → Allocator → Risk Gates → Broker
     │                                     │                          │
  Yahoo, FRED,                      Merton-Vasicek,            PreTradeLimits,
  Alpaca, Banxico,                  HARA Stone-Geary,          Rebalancer,
  CONSAR, ...                       Mean-Variance              KillSwitch
```

Three sequential risk gates: `PreTradeLimitChecker` → `Rebalancer` → `KillSwitch`.

## Market Universes

The solver is jurisdiction-agnostic. Two pre-configured universes ship with
the platform:

### International universe
- **Providers:** Yahoo, FRED, Alpha Vantage, Finnhub, Alpaca, Binance,
  OANDA, Polymarket, Kalshi.
- **Constraint modes:** `unrestricted` (theoretical), `long_only`
  (operational).

### Mexican universe (SAR / CONSAR regime)
- **Providers:** `banxico` (Cetes 28d, Bonos M, FIX, INPC), `consar`
  (AFORE × SIEFORE returns, AUM, fees, regulatory bounds).
- **Feasible set:** `K_CONSAR` per-SIEFORE generational regime, encoded
  as `ConsarConstraintSet` with `project(weights)` method.
- **Constraint modes:** `mx_siefore_inicial`, `mx_fpb`.

| Universe          | μ     | σ      | a     | b      | η      | ρ      | Source           |
|-------------------|-------|--------|-------|--------|--------|--------|------------------|
| US (SPY/Treasury) | 0.141 | 0.178  | 0.22  | 0.035  | 0.009  | 0.16   | Yahoo + FRED     |
| MX (NAFTRAC/Cetes)| 0.110 | 0.144  | 1.06  | 0.118  | 0.012  | -0.04  | Yahoo + Banxico  |

## Pension guarantee module (preliminary artifact)

The `pension_guarantee/` module operationalizes §10.12 of the thesis
(contingent claim formulation of the Mexican Fondo de Pensiones para el
Bienestar). It is a **preliminary reproducibility artifact**, not the
full contingent valuation: the complete framework (probabilistic
distribution of the state put, VaR/CVaR, bifurcation frontier
calibration) is reserved for a forthcoming publication.

## Configuration

Default config: `config/default.yaml`. Override via environment:

```bash
export SPP_MODEL_PARAMETERS__GAMMA=2.0
export SPP_DATA__FRED_ENABLED=true
export FRED_API_KEY=your_key_here
```

Data is stored in `~/.spp/` (cache + SQLite metadata).

## Tests

```bash
python -m pytest tests/ -v
```

590 tests pass. Tests requiring API keys or network are skipped
gracefully when credentials are not configured.

## Citation

If you use this software in academic work, please cite the underlying
thesis:

```bibtex
@thesis{mendoza2026stochastic,
  author    = {Aldo Mendoza Rebollar},
  title     = {Control Estocástico en Optimización de Portafolios de Inversión:
               Aplicación al Régimen de Inversión CONSAR y al Fondo de Pensiones
               para el Bienestar},
  type      = {Tesis de Licenciatura en Actuaría},
  institution = {Facultad de Ciencias Físico Matemáticas, Benemérita
                 Universidad Autónoma de Puebla},
  year      = {2026},
  note      = {Software available at \url{https://github.com/MrAAAldo/stochastic-portfolio-platform}}
}
```

A `CITATION.cff` file is also provided for automatic citation tooling
(GitHub "Cite this repository" button).

## License

MIT License — see [LICENSE](LICENSE).

## Disclaimer

This software is provided for academic, research and educational purposes.
It implements paper-trading simulations and backtest analyses; it has
**never been used to execute real money transactions** by the author.
Use in production environments is the sole responsibility of the user.
No financial advice is provided.
