"""Multi-Asset Merton strategy — Case 1 from thesis Chapter 5.1.

Implements the optimal portfolio allocation for n risky assets using
the closed-form matrix solutions: π* = Σ⁻¹μ (scaled) + budget correction.

Thesis reference: Chapter 5, Section 5.1 (Caso 1: Portafolio Multi-Activo).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...core.models import TargetAllocation
from ...data.features import estimate_gbm
from ..base import Strategy

logger = logging.getLogger(__name__)

_THESIS_SRC = Path(__file__).resolve().parents[3] / "portfolio-optimization-thesis" / "src"


def _get_multi_asset_class(utility_type: str):
    """Dynamically import the thesis multi-asset utility class."""
    if str(_THESIS_SRC) not in sys.path:
        sys.path.insert(0, str(_THESIS_SRC))

    from multi_asset import (
        MultiAssetCARA_Utility,
        MultiAssetCRRA_Utility,
        MultiAssetLogUtility,
    )

    mapping = {
        "log": MultiAssetLogUtility,
        "crra": MultiAssetCRRA_Utility,
        "cara": MultiAssetCARA_Utility,
    }
    if utility_type not in mapping:
        raise ValueError(f"Unknown utility type: {utility_type}. Use: {list(mapping.keys())}")
    return mapping[utility_type]


class MultiAssetMertonStrategy(Strategy):
    """Optimal multi-asset allocation (Case 1: all risky, no risk-free).

    Uses closed-form matrix solutions from thesis:
    - Log:  π* = Σ⁻¹μ + budget correction
    - CRRA: π* = Σ⁻¹μ/(1-γ) + budget correction
    - CARA: π* = Σ⁻¹μ/(αx·exp(β(T-t))) + budget correction

    Budget constraint: 1ᵀπ = 1 (fully invested).
    """

    def __init__(
        self,
        utility_type: str = "log",
        gamma: float = 0.5,
        alpha: float = 0.02,
        T: float = 1.0,
        lookback_days: int = 252,
        estimate_from_data: bool = True,
        mu_vector: Optional[np.ndarray] = None,
        cov_matrix: Optional[np.ndarray] = None,
        min_weight: float = 0.0,
        max_weight: float = 1.0,
        shrinkage: bool = True,
    ):
        self._utility_type = utility_type
        self._gamma = gamma
        self._alpha = alpha
        self._T = T
        self._lookback = lookback_days
        self._estimate = estimate_from_data
        self._fixed_mu = mu_vector
        self._fixed_cov = cov_matrix
        self._min_w = min_weight
        self._max_w = max_weight
        self._shrinkage = shrinkage

    @property
    def name(self) -> str:
        return f"MultiAssetMerton-{self._utility_type.upper()}"

    def generate_signals(
        self,
        prices: dict[str, pd.DataFrame],
        current_date: pd.Timestamp | None = None,
        **kwargs: Any,
    ) -> TargetAllocation:
        symbols = sorted(prices.keys())
        n = len(symbols)

        if n < 1:
            return TargetAllocation(
                weights={}, strategy_name=self.name, confidence=0.0
            )

        if self._estimate and self._fixed_mu is None:
            mu_vec, cov_mat = self._estimate_parameters(prices, symbols, current_date)
        else:
            mu_vec = self._fixed_mu if self._fixed_mu is not None else np.full(n, 0.10)
            cov_mat = self._fixed_cov if self._fixed_cov is not None else np.eye(n) * 0.04

        try:
            cov_mat = self._ensure_positive_definite(cov_mat)
            UtilityClass = _get_multi_asset_class(self._utility_type)

            if self._utility_type == "log":
                util = UtilityClass(mu=mu_vec, cov_matrix=cov_mat, T=self._T)
                pi_star = util.optimal_policy()

            elif self._utility_type == "crra":
                util = UtilityClass(
                    mu=mu_vec, cov_matrix=cov_mat, gamma=self._gamma, T=self._T
                )
                pi_star = util.optimal_policy()

            elif self._utility_type == "cara":
                wealth = kwargs.get("wealth", 100_000.0)
                t = kwargs.get("t", 0.0)
                util = UtilityClass(
                    mu=mu_vec, cov_matrix=cov_mat, alpha=self._alpha, T=self._T
                )
                pi_star = util.optimal_policy(t=t, x=wealth)

            else:
                raise ValueError(f"Unknown utility: {self._utility_type}")

            pi_star = np.clip(pi_star, self._min_w, self._max_w)
            total = pi_star.sum()
            if total > 0:
                pi_star = pi_star / total

            weights = {sym: float(pi_star[i]) for i, sym in enumerate(symbols)}
            confidence = 0.9 if self._estimate else 1.0

        except Exception as e:
            logger.warning("MultiAssetMerton failed: %s. Falling back to 1/N.", e)
            weights = {sym: 1.0 / n for sym in symbols}
            confidence = 0.3

        return TargetAllocation(
            weights=weights, strategy_name=self.name, confidence=confidence
        )

    def _estimate_parameters(
        self,
        prices: dict[str, pd.DataFrame],
        symbols: list[str],
        current_date: pd.Timestamp | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(symbols)
        mu_vec = np.zeros(n)
        log_returns_list = []

        for i, sym in enumerate(symbols):
            df = prices[sym]
            if current_date is not None:
                df = df[df.index <= current_date]
            df = df.tail(self._lookback)

            if len(df) < 30:
                mu_vec[i] = 0.10
                log_returns_list.append(np.zeros(min(self._lookback, 252)))
                continue

            close = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
            gbm_params = estimate_gbm(close)
            mu_vec[i] = gbm_params.mu

            lr = np.log(close / close.shift(1)).dropna().values
            log_returns_list.append(lr)

        min_len = min(len(lr) for lr in log_returns_list)
        returns_matrix = np.column_stack([lr[-min_len:] for lr in log_returns_list])

        cov_mat = np.cov(returns_matrix, rowvar=False) * 252

        if self._shrinkage and n > 1:
            try:
                from sklearn.covariance import LedoitWolf
                lw = LedoitWolf().fit(returns_matrix)
                cov_mat = lw.covariance_ * 252
            except ImportError:
                pass

        return mu_vec, cov_mat

    @staticmethod
    def _ensure_positive_definite(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        eigvals = np.linalg.eigvalsh(cov)
        if eigvals.min() < eps:
            cov = cov + (eps - eigvals.min()) * np.eye(cov.shape[0])
        return cov

    def estimate_parameters(
        self,
        prices: dict[str, pd.DataFrame],
        rates: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        symbols = sorted(prices.keys())
        if not symbols:
            return {}
        mu_vec, cov_mat = self._estimate_parameters(prices, symbols, None)
        return {"mu_vector": mu_vec.tolist(), "cov_matrix": cov_mat.tolist()}
