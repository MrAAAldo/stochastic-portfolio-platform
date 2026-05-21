"""Tests for feature engineering and parameter estimation."""

import numpy as np
import pandas as pd
import pytest

from spp.data.features import (
    GBMParams,
    VasicekParams,
    compute_features,
    estimate_gbm,
    estimate_vasicek,
    log_returns,
    max_drawdown,
    rolling_volatility,
    simple_returns,
)


def _fake_gbm_prices(n: int = 500, mu: float = 0.10, sigma: float = 0.20, seed: int = 42) -> pd.Series:
    """Generate fake GBM prices for testing."""
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    S0 = 100.0
    log_rets = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
    prices = S0 * np.exp(np.cumsum(log_rets))
    prices = np.insert(prices, 0, S0)
    dates = pd.bdate_range("2020-01-01", periods=len(prices))
    return pd.Series(prices, index=dates)


def _fake_vasicek_rates(n: int = 500, a: float = 0.5, b: float = 0.05, eta: float = 0.02, seed: int = 42) -> pd.Series:
    """Generate fake Vasicek rates."""
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    rates = [0.03]
    for _ in range(n):
        r = rates[-1]
        dr = a * (b - r) * dt + eta * np.sqrt(dt) * rng.standard_normal()
        rates.append(r + dr)
    dates = pd.bdate_range("2020-01-01", periods=len(rates))
    return pd.Series(rates, index=dates)


class TestReturns:
    def test_log_returns(self):
        prices = pd.Series([100, 110, 105, 120])
        rets = log_returns(prices)
        assert len(rets) == 3
        assert rets.iloc[0] == pytest.approx(np.log(1.1))

    def test_simple_returns(self):
        prices = pd.Series([100, 110, 105])
        rets = simple_returns(prices)
        assert len(rets) == 2
        assert rets.iloc[0] == pytest.approx(0.10)

    def test_rolling_vol(self):
        prices = _fake_gbm_prices(100)
        vol = rolling_volatility(prices, window=21)
        assert not vol.dropna().empty
        # Vol should be reasonable (0.05 to 0.60)
        assert vol.dropna().mean() > 0.05
        assert vol.dropna().mean() < 0.60


class TestMaxDrawdown:
    def test_basic(self):
        prices = pd.Series([100, 110, 90, 95, 100])
        mdd = max_drawdown(prices)
        # Max drawdown is (90-110)/110 = -18.18%
        assert mdd == pytest.approx(-0.1818, abs=0.01)

    def test_monotonic_increasing(self):
        prices = pd.Series([100, 110, 120, 130])
        mdd = max_drawdown(prices)
        assert mdd == 0.0


class TestEstimateGBM:
    def test_recovery(self):
        """GBM estimation should approximately recover known parameters."""
        prices = _fake_gbm_prices(5000, mu=0.10, sigma=0.20, seed=123)
        params = estimate_gbm(prices)
        assert isinstance(params, GBMParams)
        # Sigma is more reliably estimated than mu
        assert params.sigma == pytest.approx(0.20, abs=0.04)
        # Mu estimation is noisy, just check it's finite and reasonable
        assert -0.5 < params.mu < 0.5

    def test_accepts_numpy(self):
        prices = _fake_gbm_prices(200)
        params = estimate_gbm(prices.values)
        assert params.sigma > 0

    def test_short_series(self):
        prices = pd.Series([100, 101, 102])
        params = estimate_gbm(prices)
        assert params.n_obs == 2


class TestEstimateVasicek:
    def test_recovery(self):
        """Vasicek estimation should approximately recover known parameters."""
        rates = _fake_vasicek_rates(2000, a=0.5, b=0.05, eta=0.02)
        params = estimate_vasicek(rates)
        assert isinstance(params, VasicekParams)
        # Vasicek parameters are harder to estimate precisely
        assert params.a > 0  # Mean reversion speed should be positive
        assert params.eta > 0  # Volatility should be positive

    def test_accepts_numpy(self):
        rates = _fake_vasicek_rates(200)
        params = estimate_vasicek(rates.values)
        assert params.a > 0


class TestComputeFeatures:
    def test_output_columns(self):
        prices = _fake_gbm_prices(300)
        ohlcv = pd.DataFrame({
            "Open": prices, "High": prices * 1.01,
            "Low": prices * 0.99, "Close": prices, "Volume": 1000,
        })
        features = compute_features(ohlcv)
        assert "log_return" in features.columns
        assert "vol_21d" in features.columns
        assert "sharpe_252d" in features.columns
