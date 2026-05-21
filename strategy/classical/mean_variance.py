"""Mean-Variance (Markowitz) optimization with Ledoit-Wolf shrinkage.

Classic portfolio optimization with practical improvements:
- Shrinkage estimator for covariance stability
- Long-only constraint
- Position size bounds
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...core.models import TargetAllocation
from ..base import Strategy

logger = logging.getLogger(__name__)


class MeanVarianceStrategy(Strategy):
    """Markowitz mean-variance optimization."""

    def __init__(
        self,
        risk_aversion: float = 1.0,
        lookback_days: int = 252,
        shrinkage: bool = True,
        long_only: bool = True,
        max_weight: float = 0.30,
        min_weight: float = 0.0,
    ) -> None:
        self._risk_aversion = risk_aversion
        self._lookback = lookback_days
        self._shrinkage = shrinkage
        self._long_only = long_only
        self._max_weight = max_weight
        self._min_weight = min_weight

    @property
    def name(self) -> str:
        return "mean_variance"

    def generate_signals(
        self,
        prices: dict[str, pd.DataFrame],
        current_date: pd.Timestamp | None = None,
        **kwargs: Any,
    ) -> TargetAllocation:
        # Build return matrix
        returns_dict: dict[str, pd.Series] = {}
        for symbol, df in prices.items():
            if df.empty or len(df) < 20:
                continue
            if current_date is not None:
                df = df[df.index <= current_date]
            close = df["Close"].tail(self._lookback)
            rets = np.log(close / close.shift(1)).dropna()
            returns_dict[symbol] = rets

        if len(returns_dict) < 1:
            return TargetAllocation(strategy_name=self.name)

        # Align returns to common dates
        returns_df = pd.DataFrame(returns_dict).dropna()

        if len(returns_df) < 20:
            return TargetAllocation(strategy_name=self.name)

        symbols = list(returns_df.columns)
        n = len(symbols)

        # Annualized expected returns
        mu = returns_df.mean().values * 252

        # Covariance matrix (annualized)
        if self._shrinkage and n > 1:
            cov = self._ledoit_wolf(returns_df.values) * 252
        else:
            cov = returns_df.cov().values * 252

        # Solve for optimal weights
        weights = self._optimize(mu, cov, n)

        return TargetAllocation(
            weights={symbols[i]: float(weights[i]) for i in range(n) if weights[i] > 1e-6},
            strategy_name=self.name,
        )

    def _optimize(self, mu: np.ndarray, cov: np.ndarray, n: int) -> np.ndarray:
        """Simple quadratic optimization for mean-variance.

        Closed-form: w* = (1/λ) Σ^{-1} μ, then project to constraints.
        """
        try:
            cov_inv = np.linalg.inv(cov + np.eye(n) * 1e-8)
        except np.linalg.LinAlgError:
            return np.ones(n) / n

        w = cov_inv @ mu / self._risk_aversion

        # Project to constraints
        if self._long_only:
            w = np.maximum(w, self._min_weight)
        w = np.minimum(w, self._max_weight)

        # Normalize to sum <= 1
        total = w.sum()
        if total > 1.0:
            w = w / total

        return w

    @staticmethod
    def _ledoit_wolf(returns: np.ndarray) -> np.ndarray:
        """Ledoit-Wolf shrinkage estimator for covariance.

        Shrinks sample covariance toward the identity matrix.
        """
        n, p = returns.shape
        sample_cov = np.cov(returns, rowvar=False)
        trace = np.trace(sample_cov) / p
        target = np.eye(p) * trace

        # Compute shrinkage intensity
        X = returns - returns.mean(axis=0)
        sum_sq = 0.0
        for i in range(n):
            xi = X[i : i + 1].T
            sum_sq += np.sum((xi @ xi.T - sample_cov) ** 2)
        shrinkage = sum_sq / (n ** 2) / np.sum((sample_cov - target) ** 2 + 1e-10)
        shrinkage = max(0.0, min(1.0, shrinkage))

        return (1 - shrinkage) * sample_cov + shrinkage * target
