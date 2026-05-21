#!/usr/bin/env python3
"""TESIS-APP — Interactive CLI interface for iPhone/Termius.

Run: python3 -m spp.cli.tui
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "portfolio-optimization-thesis"))


def clear():
    os.system("clear" if os.name != "nt" else "cls")


def header():
    print("\033[1;36m")  # cyan bold
    print("  ╔══════════════════════════════════════════╗")
    print("  ║          TESIS-APP  v0.1.0               ║")
    print("  ║  Control Estocastico de Portafolios      ║")
    print("  ║  Aldo Mendoza — FCFM-BUAP 2026          ║")
    print("  ╚══════════════════════════════════════════╝")
    print("\033[0m")  # reset


def menu():
    print("\033[1;33m  DATOS\033[0m")
    print("    1  Precio actual de un activo")
    print("    2  Estimar parametros (mu, sigma)")
    print("    3  Estimar Vasicek (a, b, eta, rho)")
    print()
    print("\033[1;33m  ESTRATEGIA\033[0m")
    print("    4  Politica optima pi* (Log/CRRA/CARA)")
    print("    5  Backtest una estrategia")
    print("    6  Comparar 3 estrategias")
    print()
    print("\033[1;33m  TESIS\033[0m")
    print("    7  Parametros Tabla 1")
    print("    8  Resolver ODE (A,B,C)")
    print("    9  Correr tests (521)")
    print()
    print("\033[1;33m  SISTEMA\033[0m")
    print("    0  Salir")
    print()


def prompt(text, default=""):
    val = input(f"\033[1;37m  {text}\033[0m [{default}]: ").strip()
    return val if val else default


def show_result(data: dict, indent=2):
    prefix = " " * indent
    for k, v in data.items():
        if isinstance(v, dict):
            print(f"{prefix}\033[1;37m{k}:\033[0m")
            show_result(v, indent + 2)
        else:
            print(f"{prefix}\033[1;37m{k}:\033[0m {v}")


def wait():
    input("\n  \033[2mEnter para continuar...\033[0m")


# ---- Actions ----

def action_price():
    symbol = prompt("Simbolo", "SPY")
    start = prompt("Desde", "2024-01-01")
    print(f"\n  Buscando {symbol}...\n")
    try:
        from spp.data.market_data import MarketDataService
        mds = MarketDataService()
        df = mds.fetch(symbol, start=start)
        if df.empty:
            print(f"  Sin datos para {symbol}")
            return
        last = df.iloc[-1]
        ret = (last["Close"] / df["Close"].iloc[0] - 1) * 100
        show_result({
            "Simbolo": symbol,
            "Ultimo cierre": f"${last['Close']:.2f}",
            "Fecha": str(df.index[-1].date()),
            "Dias": len(df),
            "Max 52w": f"${df['Close'].max():.2f}",
            "Min 52w": f"${df['Close'].min():.2f}",
            "Retorno periodo": f"{ret:.1f}%",
        })
    except Exception as e:
        print(f"  Error: {e}")


def action_estimate_gbm():
    symbol = prompt("Simbolo", "SPY")
    start = prompt("Desde", "2020-01-01")
    print(f"\n  Estimando parametros GBM para {symbol}...\n")
    try:
        from spp.data.features import estimate_gbm
        from spp.data.market_data import MarketDataService
        mds = MarketDataService()
        df = mds.fetch(symbol, start=start)
        if df.empty:
            print(f"  Sin datos para {symbol}")
            return
        gbm = estimate_gbm(df["Close"])
        show_result({
            "Simbolo": symbol,
            "mu (drift anual)": f"{gbm.mu:.6f}",
            "sigma (vol anual)": f"{gbm.sigma:.6f}",
            "Observaciones": gbm.n_obs,
        })
    except Exception as e:
        print(f"  Error: {e}")


def action_estimate_vasicek():
    symbol = prompt("Simbolo", "SPY")
    start = prompt("Desde", "2020-01-01")
    print(f"\n  Estimando parametros completos para {symbol}...\n")
    try:
        from spp.data.features import estimate_gbm, estimate_vasicek, estimate_correlation
        from spp.data.market_data import MarketDataService
        mds = MarketDataService()
        df = mds.fetch(symbol, start=start)
        if df.empty:
            print(f"  Sin datos para {symbol}")
            return
        gbm = estimate_gbm(df["Close"])
        result = {
            "Simbolo": symbol,
            "mu": f"{gbm.mu:.6f}",
            "sigma": f"{gbm.sigma:.6f}",
        }
        rates = mds.fetch_rates(start=start)
        if not rates.empty:
            vas = estimate_vasicek(rates)
            rho = estimate_correlation(df["Close"], rates)
            result.update({
                "a (mean reversion)": f"{vas.a:.6f}",
                "b (long-term mean)": f"{vas.b:.6f}",
                "eta (rate vol)": f"{vas.eta:.6f}",
                "rho (correlacion)": f"{rho:.6f}",
            })
        else:
            result["Vasicek"] = "Sin datos de tasas"
        show_result(result)
    except Exception as e:
        print(f"  Error: {e}")


def action_policy():
    symbol = prompt("Simbolo", "SPY")
    utility = prompt("Utilidad (log/crra/cara)", "log")
    start = prompt("Desde", "2020-01-01")

    if utility == "crra":
        gamma = float(prompt("gamma", "0.5"))
    elif utility == "cara":
        alpha = float(prompt("alpha", "0.02"))

    print(f"\n  Calculando pi* optimo para {symbol} ({utility})...\n")
    try:
        from spp.data.features import estimate_gbm, estimate_vasicek, estimate_correlation
        from spp.data.market_data import MarketDataService
        from src.analytical_solutions import LogarithmicUtility, CRRA_Utility, CARA_Utility

        mds = MarketDataService()
        df = mds.fetch(symbol, start=start)
        if df.empty:
            print(f"  Sin datos para {symbol}")
            return

        gbm = estimate_gbm(df["Close"])
        mu, sigma = gbm.mu, gbm.sigma

        rates = mds.fetch_rates(start=start)
        a, b, eta, rho = None, None, None, 0.0
        current_r = 0.05
        if not rates.empty:
            vas = estimate_vasicek(rates)
            a, b, eta = vas.a, vas.b, vas.eta
            rho = estimate_correlation(df["Close"], rates)
            current_r = float(rates.iloc[-1]) / 100.0

        if utility == "log":
            u = LogarithmicUtility(mu=mu, sigma=sigma, a=a, b=b, eta=eta, rho=rho)
            pi = u.optimal_policy(current_r)
            hedging = 0.0
        elif utility == "crra":
            u = CRRA_Utility(gamma=gamma, mu=mu, sigma=sigma, a=a, b=b, eta=eta, rho=rho)
            pi = u.get_policy_at(0.0, current_r, T=1.0)
            myopic = (mu - current_r) / ((1 - gamma) * sigma**2)
            hedging = pi - myopic
        elif utility == "cara":
            u = CARA_Utility(alpha=alpha, mu=mu, sigma=sigma, a=a, b=b, eta=eta, rho=rho)
            pi = u.optimal_policy_full(0.0, 100_000, current_r, T=1.0)
            myopic = (mu - current_r) / (alpha * sigma**2)
            hedging = pi - myopic

        print(f"\033[1;32m  ┌──────────────────────────────────┐\033[0m")
        print(f"\033[1;32m  │  pi* = {pi:.4f}  ({pi*100:.1f}% en {symbol})  │\033[0m")
        print(f"\033[1;32m  │  risk-free: {(1-pi)*100:.1f}%               │\033[0m")
        print(f"\033[1;32m  └──────────────────────────────────┘\033[0m")
        print()
        show_result({
            "Componente miopica": f"{(pi - hedging):.4f}",
            "Componente hedging": f"{hedging:.4f}",
            "Tasa actual r": f"{current_r:.4f}",
            "mu estimado": f"{mu:.4f}",
            "sigma estimado": f"{sigma:.4f}",
            "rho estimado": f"{rho:.4f}" if rho else "N/A",
        })
    except Exception as e:
        print(f"  Error: {e}")


def action_backtest():
    strategy = prompt("Estrategia (merton_vasicek/equal_weight/mean_variance)", "merton_vasicek")
    symbol = prompt("Activo", "SPY")
    utility = prompt("Utilidad", "log")
    start = prompt("Desde", "2015-01-01")
    cash = float(prompt("Capital inicial", "100000"))

    print(f"\n  Corriendo backtest {strategy} en {symbol}...\n")
    try:
        from spp.backtest.engine import BacktestEngine
        from spp.data.market_data import MarketDataService
        from spp.strategy.analytical.merton_vasicek import MertonVasicekStrategy
        from spp.strategy.classical.equal_weight import EqualWeightStrategy
        from spp.strategy.classical.mean_variance import MeanVarianceStrategy

        mds = MarketDataService()
        df = mds.fetch(symbol, start=start)
        if df.empty:
            print(f"  Sin datos para {symbol}")
            return

        rates = mds.fetch_rates(start=start)

        strats = {
            "merton_vasicek": MertonVasicekStrategy(utility_type=utility),
            "equal_weight": EqualWeightStrategy(),
            "mean_variance": MeanVarianceStrategy(),
        }
        strat = strats.get(strategy)
        if not strat:
            print(f"  Estrategia desconocida: {strategy}")
            return

        engine = BacktestEngine(initial_cash=cash)
        result = engine.run(strat, {symbol: df}, rates=rates)
        m = result.metrics

        print(f"\033[1;32m  Resultados: {strat.name}\033[0m\n")
        show_result({
            "Retorno total": f"{m.total_return*100:.2f}%",
            "Retorno anualizado": f"{m.annualized_return*100:.2f}%",
            "Volatilidad anual": f"{m.annualized_volatility*100:.2f}%",
            "Sharpe ratio": f"{m.sharpe_ratio:.3f}",
            "Sortino ratio": f"{m.sortino_ratio:.3f}",
            "Max drawdown": f"{m.max_drawdown*100:.2f}%",
            "Calmar ratio": f"{m.calmar_ratio:.3f}",
            "VaR 95%": f"{m.var_95*100:.2f}%",
            "Win rate": f"{m.win_rate*100:.1f}%",
            "Trades": m.total_trades,
            "Periodo": f"{m.start_date} → {m.end_date}",
        })
    except Exception as e:
        print(f"  Error: {e}")


def action_compare():
    symbol = prompt("Activo", "SPY")
    utility = prompt("Utilidad", "log")
    start = prompt("Desde", "2015-01-01")

    print(f"\n  Comparando 3 estrategias en {symbol}...\n")
    try:
        from spp.backtest.engine import BacktestEngine
        from spp.data.market_data import MarketDataService
        from spp.strategy.analytical.merton_vasicek import MertonVasicekStrategy
        from spp.strategy.classical.equal_weight import EqualWeightStrategy
        from spp.strategy.classical.mean_variance import MeanVarianceStrategy

        mds = MarketDataService()
        df = mds.fetch(symbol, start=start)
        if df.empty:
            print(f"  Sin datos")
            return
        rates = mds.fetch_rates(start=start)

        strategies = [
            MertonVasicekStrategy(utility_type=utility),
            EqualWeightStrategy(),
            MeanVarianceStrategy(),
        ]
        engine = BacktestEngine(initial_cash=100_000)

        print(f"  {'Estrategia':<25} {'Return':>8} {'Sharpe':>8} {'MaxDD':>8} {'Sortino':>8}")
        print(f"  {'─'*25} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")

        best_sharpe = -999
        best_name = ""

        for strat in strategies:
            try:
                result = engine.run(strat, {symbol: df}, rates=rates)
                m = result.metrics
                print(
                    f"  {strat.name:<25} "
                    f"{m.annualized_return*100:>7.1f}% "
                    f"{m.sharpe_ratio:>8.3f} "
                    f"{m.max_drawdown*100:>7.1f}% "
                    f"{m.sortino_ratio:>8.3f}"
                )
                if m.sharpe_ratio > best_sharpe:
                    best_sharpe = m.sharpe_ratio
                    best_name = strat.name
            except Exception as e:
                print(f"  {strat.name:<25} Error: {e}")

        print(f"\n\033[1;32m  Recomendada: {best_name} (Sharpe {best_sharpe:.3f})\033[0m")
    except Exception as e:
        print(f"  Error: {e}")


def action_params():
    print()
    show_result({
        "mu": "0.10  (retorno esperado)",
        "sigma": "0.20  (volatilidad)",
        "a": "0.50  (mean reversion Vasicek)",
        "b": "0.05  (media largo plazo)",
        "eta": "0.02  (vol tasa)",
        "rho": "0.30  (correlacion)",
        "gamma": "0.50  (coef. CRRA)",
        "alpha": "2.00  (coef. CARA)",
        "X0": "100   (riqueza inicial)",
        "r0": "0.03  (tasa inicial)",
        "T": "1.0   (horizonte anos)",
    })


def action_ode():
    utility = prompt("Utilidad (log/crra/cara)", "log")
    T = float(prompt("Horizonte T", "1.0"))

    print(f"\n  Resolviendo ODE para {utility}...\n")
    try:
        from src.analytical_solutions import LogarithmicUtility, CRRA_Utility, CARA_Utility

        params = dict(mu=0.10, sigma=0.20, a=0.50, b=0.05, eta=0.02, rho=0.30)

        if utility == "log":
            u = LogarithmicUtility(**params)
        elif utility == "crra":
            gamma = float(prompt("gamma", "0.5"))
            u = CRRA_Utility(gamma=gamma, **params)
        elif utility == "cara":
            alpha = float(prompt("alpha", "0.02"))
            u = CARA_Utility(alpha=alpha, **params)
        else:
            print("  Utilidad no valida")
            return

        times, A, B, C = u.solve_ode_system(T=T, n_points=100)

        print(f"  {'t':>6} {'A(t)':>12} {'B(t)':>12} {'C(t)':>12}")
        print(f"  {'─'*6} {'─'*12} {'─'*12} {'─'*12}")
        for i in [0, 20, 40, 60, 80, 99]:
            print(f"  {times[i]:>6.3f} {A[i]:>12.6f} {B[i]:>12.6f} {C[i]:>12.6f}")

        print(f"\n  Terminal: A(T)={A[-1]:.2e}, B(T)={B[-1]:.2e}, C(T)={C[-1]:.2e}")
    except Exception as e:
        print(f"  Error: {e}")


def action_tests():
    print("\n  Corriendo 521 tests...\n")
    os.system(f"cd {PROJECT_ROOT} && python3 -m pytest portfolio-optimization-thesis/tests/ spp/tests/ -q --tb=line 2>&1 | tail -5")


# ---- Main Loop ----

def main():
    actions = {
        "1": action_price,
        "2": action_estimate_gbm,
        "3": action_estimate_vasicek,
        "4": action_policy,
        "5": action_backtest,
        "6": action_compare,
        "7": action_params,
        "8": action_ode,
        "9": action_tests,
    }

    while True:
        clear()
        header()
        menu()
        choice = input("  \033[1;37m>\033[0m ").strip()

        if choice == "0" or choice.lower() in ("q", "quit", "exit"):
            print("\n  Adios.\n")
            break

        action = actions.get(choice)
        if action:
            print()
            action()
            wait()
        else:
            print("  Opcion no valida")
            wait()


if __name__ == "__main__":
    main()
