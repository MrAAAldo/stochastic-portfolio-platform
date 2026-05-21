"""Tests for the regime + AllocationExplanation system.

These tests verify that:
  (i) The Merton-Vasicek strategy produces an AllocationExplanation
      for every recommended weight,
  (ii) Truncations are visible (truncated=True, reason populated),
  (iii) The raw weight is preserved even after truncation,
  (iv) Different regimes produce different final weights for the same data,
  (v) The leverage scenario from the thesis ((mu-r)/sigma^2 = 1.75) is
      correctly flagged when running under a long-only regime.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spp.core.models import AllocationExplanation, TargetAllocation
from spp.core.regime import (
    LONG_ONLY,
    MX_FPB,
    MX_SIEFORE_INICIAL,
    MX_SIEFORE_PENSION,
    UNRESTRICTED,
    custom_regime,
    get_regime,
)
from spp.strategy.analytical.merton_vasicek import MertonVasicekStrategy


# ---------------------------------------------------------------------------
# Synthetic data: mimics SPY with mu ≈ 0.10, sigma ≈ 0.20
# ---------------------------------------------------------------------------

def _synthetic_prices(
    n_days: int = 300, mu: float = 0.10, sigma: float = 0.20, seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    z = rng.standard_normal(n_days)
    returns = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    log_prices = np.cumsum(returns)
    prices = 100 * np.exp(log_prices)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    return pd.DataFrame({"Close": prices}, index=dates)


def _synthetic_rates(n_days: int = 300, level: float = 0.03) -> pd.Series:
    """Constant rate at `level` to make the math predictable in tests."""
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    return pd.Series(np.full(n_days, level), index=dates)


# ---------------------------------------------------------------------------
# Regime catalog
# ---------------------------------------------------------------------------

class TestRegimeCatalog:

    def test_unrestricted_does_not_truncate(self):
        final, truncated, reason = UNRESTRICTED.truncate(1.75)
        assert final == 1.75
        assert truncated is False
        assert reason == ""

    def test_long_only_truncates_leverage(self):
        final, truncated, reason = LONG_ONLY.truncate(1.75)
        assert final == 1.0
        assert truncated is True
        assert "apalancamiento" in reason.lower()
        assert "75" in reason  # 75% leverage

    def test_long_only_truncates_short(self):
        final, truncated, reason = LONG_ONLY.truncate(-0.25)
        assert final == 0.0
        assert truncated is True
        assert "corta" in reason.lower()

    def test_mx_siefore_pension_caps_at_25pct(self):
        # SIEFORE Pensión: max 25% renta variable
        final, truncated, reason = MX_SIEFORE_PENSION.truncate(0.50)
        assert final == 0.25
        assert truncated is True
        assert "consar" in reason.lower() or "regulación" in reason.lower() or "régimen" in reason.lower()

    def test_mx_siefore_inicial_allows_60pct(self):
        # SIEFORE Inicial: hasta 60% renta variable
        final, truncated, _ = MX_SIEFORE_INICIAL.truncate(0.55)
        assert final == 0.55
        assert truncated is False

    def test_get_regime_unknown_raises(self):
        with pytest.raises(KeyError):
            get_regime("does_not_exist")

    def test_custom_regime(self):
        reg = custom_regime(min_weight=0.10, max_weight=0.80)
        final, truncated, _ = reg.truncate(1.0)
        assert final == 0.80
        assert truncated is True


# ---------------------------------------------------------------------------
# AllocationExplanation surface
# ---------------------------------------------------------------------------

class TestAllocationExplanation:

    def test_explanation_carries_raw_and_final(self):
        expl = AllocationExplanation(
            raw_weight=1.75,
            final_weight=1.00,
            formula="pi = (mu - r) / sigma^2",
            parameters={"mu": 0.10, "sigma": 0.20, "r": 0.03},
            regime="long_only",
            truncated=True,
            truncation_reason="leverage truncated",
        )
        assert expl.raw_weight == 1.75
        assert expl.final_weight == 1.00
        assert expl.truncated is True

    def test_target_allocation_has_truncations(self):
        ta = TargetAllocation(
            weights={"SPY": 1.0},
            explanations={
                "SPY": AllocationExplanation(
                    raw_weight=1.75, final_weight=1.0, truncated=True,
                ),
            },
        )
        assert ta.has_truncations() is True
        summary = ta.truncation_summary()
        assert "SPY" in summary
        assert "1.7500" in summary or "1.75" in summary


# ---------------------------------------------------------------------------
# End-to-end: strategy + regime + explanation
# ---------------------------------------------------------------------------

class TestMertonVasicekWithRegime:

    def _setup_strategy(self, regime: str | None = None, **kwargs):
        # Use fixed parameters that produce the famous π* = 1.75 leverage scenario:
        # mu = 0.10, sigma = 0.20, r = 0.03 → (0.10 - 0.03) / 0.04 = 1.75
        return MertonVasicekStrategy(
            utility_type="log",
            mu=0.10, sigma=0.20,
            estimate_from_data=False,
            regime=regime,
            **kwargs,
        )

    def test_unrestricted_returns_raw_175(self):
        strat = self._setup_strategy(regime="unrestricted")
        prices = {"SPY": _synthetic_prices()}
        rates = _synthetic_rates(level=0.03)
        ta = strat.generate_signals(prices, rates=rates)

        # With unrestricted regime, the raw 1.75 is preserved
        # (TargetAllocation validator caps at 1.0 globally, so we check
        # the explanation, which is the audit trail)
        expl = ta.explanations["SPY"]
        assert abs(expl.raw_weight - 1.75) < 0.01
        # Note: TargetAllocation.weights validator clamps to ≤1.0; the explanation
        # is the source of truth for the unrestricted recommendation.

    def test_long_only_truncates_with_explanation(self):
        strat = self._setup_strategy(regime="long_only")
        prices = {"SPY": _synthetic_prices()}
        rates = _synthetic_rates(level=0.03)
        ta = strat.generate_signals(prices, rates=rates)

        expl = ta.explanations["SPY"]
        assert expl.truncated is True
        assert abs(expl.raw_weight - 1.75) < 0.01
        assert expl.final_weight == 1.0
        assert "apalancamiento" in expl.truncation_reason.lower()
        assert ta.weights["SPY"] == 1.0

    def test_mx_siefore_pension_caps_at_25pct(self):
        strat = self._setup_strategy(regime="mx_siefore_pension")
        prices = {"SPY": _synthetic_prices()}
        rates = _synthetic_rates(level=0.03)
        ta = strat.generate_signals(prices, rates=rates)

        expl = ta.explanations["SPY"]
        assert expl.truncated is True
        assert expl.final_weight == 0.25
        assert "siefore" in expl.regime.lower() or "pension" in expl.regime.lower()

    def test_explanation_contains_formula_and_thesis_ref(self):
        strat = self._setup_strategy(regime="long_only")
        prices = {"SPY": _synthetic_prices()}
        rates = _synthetic_rates(level=0.03)
        ta = strat.generate_signals(prices, rates=rates)

        expl = ta.explanations["SPY"]
        # Formula present
        assert "pi" in expl.formula.lower() or "mu" in expl.formula.lower()
        # Parameters present
        assert "mu" in expl.parameters
        assert "sigma" in expl.parameters
        assert "r" in expl.parameters
        # Thesis reference present
        assert "tesis" in expl.thesis_reference.lower() or "§" in expl.thesis_reference

    def test_legacy_constructor_without_regime_still_works(self):
        # Backward-compat: old code constructing without regime= should still work
        strat = MertonVasicekStrategy(
            utility_type="log",
            mu=0.10, sigma=0.20,
            estimate_from_data=False,
            max_weight=1.0, min_weight=0.0,
        )
        prices = {"SPY": _synthetic_prices()}
        rates = _synthetic_rates(level=0.03)
        ta = strat.generate_signals(prices, rates=rates)

        # Behaves like long-only via the legacy custom regime
        assert ta.weights["SPY"] == 1.0
        assert ta.has_truncations()

    def test_low_rate_environment_still_explains(self):
        # Even when the recommendation is feasible, the explanation should be there
        strat = self._setup_strategy(regime="long_only")
        prices = {"SPY": _synthetic_prices()}
        # r close to mu makes (mu - r)/sigma^2 small and feasible
        rates = _synthetic_rates(level=0.09)
        ta = strat.generate_signals(prices, rates=rates)

        expl = ta.explanations["SPY"]
        assert expl.truncated is False
        assert 0 <= expl.final_weight <= 1.0
        assert expl.raw_weight == expl.final_weight
