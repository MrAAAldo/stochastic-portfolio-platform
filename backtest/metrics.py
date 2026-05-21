"""Performance metrics for backtesting.

All standard quant metrics: Sharpe, Sortino, MaxDD, CVaR, Calmar, etc.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PerformanceMetrics:
    """Comprehensive performance metrics."""

    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    var_95: float
    cvar_95: float
    win_rate: float
    total_trades: int
    turnover: float
    start_date: str
    end_date: str
    trading_days: int

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "Total Return": f"{self.total_return:.2%}",
            "Ann. Return": f"{self.annualized_return:.2%}",
            "Ann. Volatility": f"{self.annualized_volatility:.2%}",
            "Sharpe Ratio": f"{self.sharpe_ratio:.3f}",
            "Sortino Ratio": f"{self.sortino_ratio:.3f}",
            "Max Drawdown": f"{self.max_drawdown:.2%}",
            "Calmar Ratio": f"{self.calmar_ratio:.3f}",
            "VaR (95%)": f"{self.var_95:.2%}",
            "CVaR (95%)": f"{self.cvar_95:.2%}",
            "Win Rate": f"{self.win_rate:.1%}",
            "Total Trades": self.total_trades,
            "Turnover": f"{self.turnover:.2%}",
            "Start": self.start_date,
            "End": self.end_date,
            "Trading Days": self.trading_days,
        }


def compute_metrics(
    equity_curve: pd.Series,
    risk_free_rate: float = 0.0,
    total_trades: int = 0,
    turnover: float = 0.0,
) -> PerformanceMetrics:
    """Compute all performance metrics from an equity curve.

    Args:
        equity_curve: Series of portfolio values indexed by date.
        risk_free_rate: Annualized risk-free rate for Sharpe calculation.
        total_trades: Total number of trades executed.
        turnover: Total portfolio turnover.
    """
    returns = equity_curve.pct_change().dropna()
    n_days = len(returns)

    if n_days == 0:
        return PerformanceMetrics(
            total_return=0, annualized_return=0, annualized_volatility=0,
            sharpe_ratio=0, sortino_ratio=0, max_drawdown=0, calmar_ratio=0,
            var_95=0, cvar_95=0, win_rate=0, total_trades=0, turnover=0,
            start_date="", end_date="", trading_days=0,
        )

    # Total and annualized returns
    total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1)
    years = n_days / 252
    ann_return = float((1 + total_return) ** (1 / max(years, 1e-6)) - 1)

    # Volatility
    ann_vol = float(returns.std() * np.sqrt(252))

    # Sharpe
    excess = returns.mean() * 252 - risk_free_rate
    sharpe = float(excess / ann_vol) if ann_vol > 0 else 0.0

    # Sortino (downside deviation)
    downside = returns[returns < 0]
    downside_std = float(downside.std() * np.sqrt(252)) if len(downside) > 1 else 1e-6
    sortino = float(excess / downside_std) if downside_std > 0 else 0.0

    # Max Drawdown
    cummax = equity_curve.cummax()
    drawdowns = (equity_curve - cummax) / cummax
    max_dd = float(drawdowns.min())

    # Calmar
    calmar = float(ann_return / abs(max_dd)) if abs(max_dd) > 0 else 0.0

    # VaR and CVaR (95%)
    var_95 = float(np.percentile(returns, 5))
    cvar_95 = float(returns[returns <= var_95].mean()) if len(returns[returns <= var_95]) > 0 else var_95

    # Win rate
    winning_days = (returns > 0).sum()
    win_rate = float(winning_days / n_days) if n_days > 0 else 0.0

    return PerformanceMetrics(
        total_return=total_return,
        annualized_return=ann_return,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        calmar_ratio=calmar,
        var_95=var_95,
        cvar_95=cvar_95,
        win_rate=win_rate,
        total_trades=total_trades,
        turnover=turnover,
        start_date=str(equity_curve.index[0].date()),
        end_date=str(equity_curve.index[-1].date()),
        trading_days=n_days,
    )
