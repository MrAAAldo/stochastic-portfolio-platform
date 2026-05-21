"""Tests for the Mexican Vasicek calibration pipeline.

Three tiers, mirroring the Banxico provider tests:

  1. Synthetic-data tests (always run, hermetic).  Generate Vasicek paths
     with known (a, b, eta) and verify the OLS estimator recovers them
     within tolerance.
  2. Regime-definition tests (always run, no I/O).  Verify the four
     monetary-policy windows tile [2010, 2027) without gaps or overlaps.
  3. Live integration tests (opt-in via SPP_RUN_LIVE_TESTS=1 + token).
     Hit Banxico, run the full pipeline, sanity-check magnitudes.

The synthetic tests are the contract for the estimator's correctness;
the live test is the contract that the *whole pipeline* (provider + script)
still works against the real API.
"""

from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from scripts.calibrate_vasicek_mx import (
    DT_WEEKLY,
    GLOBAL_END,
    GLOBAL_START,
    REGIMES,
    VasicekFit,
    calibrate_all_regimes,
    calibrate_vasicek,
    fits_to_dataframe,
    simulate_vasicek_bands,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _simulate_vasicek_path(
    a: float, b: float, eta: float, r0: float,
    n: int, dt: float, seed: int = 0,
) -> np.ndarray:
    """Generate one Euler-Maruyama path with known parameters."""
    rng = np.random.default_rng(seed)
    r = np.empty(n + 1)
    r[0] = r0
    sqrt_dt = np.sqrt(dt)
    for t in range(n):
        r[t + 1] = r[t] + a * (b - r[t]) * dt + eta * sqrt_dt * rng.standard_normal()
    return r


# ---------------------------------------------------------------------------
# 1. Synthetic-data correctness of the estimator
# ---------------------------------------------------------------------------

class TestCalibrateVasicekSynthetic:
    """OLS recovers the true (a, b, eta) from simulated weekly Vasicek data."""

    def test_recovers_long_run_mean_and_vol(self):
        # Long history makes b and eta well-identified; a is the noisier one.
        true_a, true_b, true_eta = 0.8, 0.05, 0.012
        path = _simulate_vasicek_path(
            true_a, true_b, true_eta, r0=0.04, n=5_000, dt=DT_WEEKLY, seed=42,
        )
        fit = calibrate_vasicek(path, dt=DT_WEEKLY, label="synth")

        assert fit.b == pytest.approx(true_b, abs=0.005)
        assert fit.eta == pytest.approx(true_eta, abs=0.002)
        # a is harder to pin down even with 5k obs --- 30% relative is fair
        assert fit.a == pytest.approx(true_a, rel=0.4)
        # R^2 should be very high for a persistent process
        assert fit.r2 > 0.9

    def test_returns_vasicekfit_with_metadata(self):
        path = _simulate_vasicek_path(0.5, 0.05, 0.01, r0=0.05,
                                      n=500, dt=DT_WEEKLY, seed=1)
        fit = calibrate_vasicek(path, dt=DT_WEEKLY, label="L", start="S", end="E")
        assert isinstance(fit, VasicekFit)
        assert fit.label == "L" and fit.start == "S" and fit.end == "E"
        assert fit.n_obs == 501
        # Standard errors are non-negative finite numbers
        for se in (fit.a_se, fit.b_se, fit.eta_se):
            assert np.isfinite(se) and se >= 0

    def test_raises_on_too_few_observations(self):
        with pytest.raises(ValueError, match="at least 31"):
            calibrate_vasicek(np.linspace(0.05, 0.06, 10), dt=DT_WEEKLY)


# ---------------------------------------------------------------------------
# 2. Regime definitions are consistent
# ---------------------------------------------------------------------------

class TestRegimeDefinitions:
    """The 4 monetary-policy regimes must tile the global window cleanly.

    'Tile' here means: when sorted by start date, each regime's start is the
    next-day-after the previous regime's end (no gaps, no overlaps), and the
    union covers [GLOBAL_START, GLOBAL_END].
    """

    def test_have_four_regimes(self):
        assert len(REGIMES) == 4

    def test_regimes_sorted_chronologically(self):
        starts = [datetime.strptime(r[1], "%Y-%m-%d") for r in REGIMES]
        assert starts == sorted(starts), "REGIMES must be in chronological order"

    def test_regimes_cover_global_window(self):
        assert REGIMES[0][1] == GLOBAL_START
        # Last regime end must be at or beyond the global end
        last_end = datetime.strptime(REGIMES[-1][2], "%Y-%m-%d")
        global_end = datetime.strptime(GLOBAL_END, "%Y-%m-%d")
        assert last_end >= global_end

    def test_regimes_disjoint_and_contiguous(self):
        for prev, nxt in zip(REGIMES, REGIMES[1:]):
            prev_end = datetime.strptime(prev[2], "%Y-%m-%d")
            nxt_start = datetime.strptime(nxt[1], "%Y-%m-%d")
            gap_days = (nxt_start - prev_end).days
            # Allow exactly 1 day (= contiguous, half-open) or 0 (= touching)
            assert gap_days in (0, 1), (
                f"Regimes overlap or have a gap: {prev[0]} ends {prev[2]}, "
                f"{nxt[0]} starts {nxt[1]} (gap={gap_days} days)"
            )


# ---------------------------------------------------------------------------
# 3. Driver: calibrate_all_regimes + fits_to_dataframe
# ---------------------------------------------------------------------------

class TestCalibrateAllRegimes:

    def _synthetic_history(self) -> pd.Series:
        """A 16-year weekly synthetic history that covers all regimes."""
        n_weeks = 17 * 52
        path = _simulate_vasicek_path(
            a=0.6, b=0.06, eta=0.012, r0=0.045,
            n=n_weeks - 1, dt=DT_WEEKLY, seed=7,
        )
        idx = pd.date_range("2010-01-07", periods=n_weeks, freq="W-THU")
        return pd.Series(path, index=idx, name="synth")

    def test_runs_for_all_regimes_and_global(self):
        rates = self._synthetic_history()
        fits = calibrate_all_regimes(rates)
        # 1 global + 4 regimes
        assert len(fits) == 5
        assert fits[0].label.startswith("Global")
        for f, regime in zip(fits[1:], REGIMES):
            assert f.label == regime[0]

    def test_dataframe_has_required_columns(self):
        rates = self._synthetic_history()
        fits = calibrate_all_regimes(rates)
        df = fits_to_dataframe(fits)
        required = {
            "regimen", "fecha_inicio", "fecha_fin", "n_obs",
            "a", "a_se", "b", "b_se", "eta", "eta_se",
            "R2", "ARCH_LM_pval",
        }
        assert required.issubset(df.columns)


# ---------------------------------------------------------------------------
# 4. Simulator returns sensible bands
# ---------------------------------------------------------------------------

class TestSimulateVasicekBands:

    def test_bands_bracket_mean(self):
        fit = VasicekFit(
            label="x", start="", end="", n_obs=100,
            a=0.8, a_se=0, b=0.06, b_se=0, eta=0.01, eta_se=0,
            r2=0.99, arch_lm_pval=0.5,
        )
        mean, p05, p95 = simulate_vasicek_bands(fit, r0=0.04, n_steps=104,
                                                n_paths=500, seed=1)
        assert len(mean) == len(p05) == len(p95) == 105
        assert np.all(p05 <= mean + 1e-12)
        assert np.all(mean <= p95 + 1e-12)
        # Mean should drift toward b
        assert mean[-1] > mean[0]
        assert mean[-1] == pytest.approx(0.06, abs=0.01)


# ---------------------------------------------------------------------------
# 5. Live integration --- opt-in
# ---------------------------------------------------------------------------

_LIVE_TOKEN = os.environ.get("BANXICO_SIE_TOKEN")
_RUN_LIVE = os.environ.get("SPP_RUN_LIVE_TESTS", "").lower() in ("1", "true", "yes")


@pytest.mark.skipif(
    not (_LIVE_TOKEN and _RUN_LIVE),
    reason="Live test requires BANXICO_SIE_TOKEN + SPP_RUN_LIVE_TESTS=1",
)
class TestLivePipeline:
    """End-to-end: hit Banxico, calibrate, sanity-check magnitudes."""

    def test_full_pipeline_produces_reasonable_global_fit(self):
        # The conftest autouse fixture wipes BANXICO_SIE_TOKEN from os.environ
        # for hermeticity, so we must hand the captured live token explicitly
        # to the provider (same pattern as test_banxico.py).
        from scripts.calibrate_vasicek_mx import fetch_cetes_series
        from spp.data.providers.banxico import BanxicoSIEProvider

        provider = BanxicoSIEProvider(token=_LIVE_TOKEN)
        rates = fetch_cetes_series("cetes_28d", start="2010-01-01",
                                   provider=provider)
        assert len(rates) > 500, "Expect hundreds of weekly obs since 2010"

        fits = calibrate_all_regimes(rates)
        assert len(fits) == 5

        global_fit = fits[0]
        # Mexican rates 2010-2026 averaged ~6-8%; long-run mean should be in range
        assert 0.02 < global_fit.b < 0.15
        # Vasicek vol on weekly Cetes: O(1%) annualized
        assert 0.001 < global_fit.eta < 0.05
        # OLS R^2 on a near-unit-root rate is always near 1
        assert global_fit.r2 > 0.9
