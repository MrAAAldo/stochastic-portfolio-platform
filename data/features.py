"""Feature engineering for market data.

Computes returns, volatility, rolling statistics, and bridges to the
thesis parameter estimation (GBM/Vasicek).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class GBMParams:
    """Estimated GBM parameters."""
    mu: float
    sigma: float
    n_obs: int


@dataclass
class VasicekParams:
    """Estimated Vasicek parameters."""
    a: float
    b: float
    eta: float
    n_obs: int


def log_returns(prices: pd.Series) -> pd.Series:
    """Compute log returns from a price series."""
    return np.log(prices / prices.shift(1)).dropna()


def simple_returns(prices: pd.Series) -> pd.Series:
    """Compute simple returns from a price series."""
    return prices.pct_change().dropna()


def rolling_volatility(prices: pd.Series, window: int = 21) -> pd.Series:
    """Annualized rolling volatility from daily returns."""
    rets = log_returns(prices)
    return rets.rolling(window).std() * np.sqrt(252)


def rolling_mean_return(prices: pd.Series, window: int = 252) -> pd.Series:
    """Annualized rolling mean return."""
    rets = log_returns(prices)
    return rets.rolling(window).mean() * 252


def rolling_sharpe(
    prices: pd.Series, window: int = 252, risk_free: float = 0.0
) -> pd.Series:
    """Rolling Sharpe ratio."""
    rets = log_returns(prices)
    mu = rets.rolling(window).mean() * 252
    sigma = rets.rolling(window).std() * np.sqrt(252)
    return (mu - risk_free) / sigma


def max_drawdown(prices: pd.Series) -> float:
    """Maximum drawdown from peak."""
    cummax = prices.cummax()
    drawdown = (prices - cummax) / cummax
    return float(drawdown.min())


def estimate_gbm(prices: pd.Series | np.ndarray, dt: float = 1.0 / 252) -> GBMParams:
    """Estimate GBM parameters via MLE on log returns.

    Mirrors thesis src/data_estimation.py ParameterEstimator.estimate_gbm_parameters
    """
    if isinstance(prices, pd.Series):
        prices = prices.dropna().values

    log_rets = np.diff(np.log(prices))
    n = len(log_rets)

    sigma = float(np.std(log_rets, ddof=1) / np.sqrt(dt))
    mu = float(np.mean(log_rets) / dt + 0.5 * sigma ** 2)

    return GBMParams(mu=mu, sigma=sigma, n_obs=n)


def estimate_vasicek(rates: pd.Series | np.ndarray, dt: float = 1.0 / 252) -> VasicekParams:
    """Estimate Vasicek parameters via OLS regression.

    Mirrors thesis src/data_estimation.py ParameterEstimator.estimate_vasicek_parameters

    Model: r_{t+1} = alpha + beta * r_t + epsilon
    Then: a = (1 - beta) / dt, b = alpha / (a * dt), eta = std(eps) / sqrt(dt)
    """
    if isinstance(rates, pd.Series):
        rates = rates.dropna().values

    r_t = rates[:-1]
    r_next = rates[1:]
    n = len(r_t)

    # OLS: r_next = alpha + beta * r_t
    X = np.column_stack([np.ones(n), r_t])
    coeffs = np.linalg.lstsq(X, r_next, rcond=None)[0]
    alpha, beta = coeffs

    residuals = r_next - (alpha + beta * r_t)

    a = float((1 - beta) / dt)
    b = float(alpha / (a * dt)) if abs(a * dt) > 1e-10 else float(np.mean(rates))
    eta = float(np.std(residuals, ddof=1) / np.sqrt(dt))

    return VasicekParams(a=a, b=b, eta=eta, n_obs=n)


def estimate_correlation(
    prices: pd.Series, rates: pd.Series
) -> float:
    """Estimate correlation between stock returns and rate changes.

    Mirrors thesis src/data_estimation.py ParameterEstimator.estimate_correlation
    """
    rets = log_returns(prices)
    rate_changes = rates.diff().dropna()

    # Align on common dates
    common = rets.index.intersection(rate_changes.index)
    if len(common) < 10:
        logger.warning("Too few overlapping observations for correlation: %d", len(common))
        return 0.0

    return float(np.corrcoef(rets[common].values, rate_changes[common].values)[0, 1])


def compute_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute standard features from OHLCV data.

    Args:
        prices: DataFrame with at least a 'Close' column.

    Returns:
        DataFrame with additional feature columns.
    """
    close = prices["Close"]

    features = pd.DataFrame(index=prices.index)
    features["close"] = close
    features["log_return"] = log_returns(close)
    features["simple_return"] = simple_returns(close)
    features["vol_21d"] = rolling_volatility(close, 21)
    features["vol_63d"] = rolling_volatility(close, 63)
    features["mean_return_252d"] = rolling_mean_return(close, 252)
    features["sharpe_252d"] = rolling_sharpe(close, 252)

    return features
