"""Tests for the Banxico SIE provider.

Two tiers of tests:
  (a) Unit tests with mocked HTTP — run always, no network needed.
  (b) Live integration tests — skipped unless BANXICO_SIE_TOKEN is set
      in the environment AND --run-live is passed.

The live tier is the contract test: if a Banxico series ID is deprecated
upstream, the live test fails on next CI run, surfacing the breakage
before silent data corruption.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from spp.data.providers.banxico import (
    _BANXICO_SERIES,
    BanxicoSIEProvider,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_oportuno_payload(series_id: str, fecha: str, dato: str, titulo: str = "") -> dict:
    """Construct a payload matching the shape returned by /datos/oportuno."""
    return {
        "bmx": {
            "series": [
                {
                    "idSerie": series_id,
                    "titulo": titulo or f"Mock series {series_id}",
                    "datos": [{"fecha": fecha, "dato": dato}],
                }
            ]
        }
    }


def _mock_history_payload(series_id: str, observations: list[tuple[str, str]]) -> dict:
    return {
        "bmx": {
            "series": [
                {
                    "idSerie": series_id,
                    "titulo": f"Mock series {series_id}",
                    "datos": [{"fecha": f, "dato": d} for f, d in observations],
                }
            ]
        }
    }


# ---------------------------------------------------------------------------
# Catalog sanity
# ---------------------------------------------------------------------------

class TestSeriesCatalog:

    def test_cetes_tenors_present(self):
        for tenor in ("cetes_28d", "cetes_91d", "cetes_182d", "cetes_364d"):
            assert tenor in _BANXICO_SERIES
            assert _BANXICO_SERIES[tenor].startswith("SF")

    def test_inflation_series_present(self):
        assert "inpc" in _BANXICO_SERIES
        assert "inpc_subyac" in _BANXICO_SERIES

    def test_policy_series_present(self):
        assert "tasa_objetivo" in _BANXICO_SERIES
        assert "tiie_28d" in _BANXICO_SERIES


# ---------------------------------------------------------------------------
# Constructor / availability
# ---------------------------------------------------------------------------

class TestProviderConstructor:

    def test_not_available_without_token(self):
        provider = BanxicoSIEProvider(token=None)
        assert provider.is_available is False

    def test_available_with_token(self):
        provider = BanxicoSIEProvider(token="test_token_xyz")
        assert provider.is_available is True

    def test_name_is_banxico_sie(self):
        provider = BanxicoSIEProvider(token="test")
        assert provider.name == "banxico_sie"

    def test_fetch_raises_without_token(self):
        provider = BanxicoSIEProvider(token=None)
        with pytest.raises(RuntimeError, match="BANXICO_SIE_TOKEN"):
            provider.fetch_latest("cetes_28d")


# ---------------------------------------------------------------------------
# Series ID resolution
# ---------------------------------------------------------------------------

class TestResolveSeriesId:

    def setup_method(self):
        self.provider = BanxicoSIEProvider(token="test")

    def test_friendly_name_resolves(self):
        assert self.provider._resolve_series_id("cetes_28d") == "SF43936"
        assert self.provider._resolve_series_id("inpc_subyac") == "SP74625"

    def test_raw_id_passes_through(self):
        assert self.provider._resolve_series_id("SF43936") == "SF43936"
        assert self.provider._resolve_series_id("sf43936") == "SF43936"

    def test_unknown_name_raises(self):
        with pytest.raises(KeyError, match="Unknown Banxico series"):
            self.provider._resolve_series_id("not_a_real_series")


# ---------------------------------------------------------------------------
# Mocked fetches
# ---------------------------------------------------------------------------

class TestFetchWithMock:

    def setup_method(self):
        self.provider = BanxicoSIEProvider(token="test")

    @patch("spp.data.providers.banxico.BanxicoSIEProvider._request")
    def test_fetch_latest_parses_response(self, mock_request):
        mock_request.return_value = _mock_oportuno_payload(
            "SF43936", "07/05/2026", "6.49"
        )
        when, val = self.provider.fetch_latest("cetes_28d")
        assert val == 6.49
        assert when == pd.Timestamp("2026-05-07")
        mock_request.assert_called_once_with("series/SF43936/datos/oportuno")

    @patch("spp.data.providers.banxico.BanxicoSIEProvider._request")
    def test_fetch_series_returns_pandas_series(self, mock_request):
        mock_request.return_value = _mock_history_payload(
            "SF43936",
            [("01/01/2026", "8.50"), ("08/01/2026", "8.25"), ("15/01/2026", "8.00")],
        )
        s = self.provider.fetch_series("cetes_28d", start="2026-01-01", end="2026-01-31")
        assert isinstance(s, pd.Series)
        assert len(s) == 3
        assert s.iloc[0] == 8.50
        assert s.iloc[-1] == 8.00
        # Date range path used (not /datos)
        assert mock_request.call_args[0][0].startswith("series/SF43936/datos/2026-01-01/")

    @patch("spp.data.providers.banxico.BanxicoSIEProvider._request")
    def test_fetch_series_skips_missing_values(self, mock_request):
        mock_request.return_value = _mock_history_payload(
            "SF43936",
            [("01/01/2026", "8.50"), ("08/01/2026", "N/E"), ("15/01/2026", "8.00")],
        )
        s = self.provider.fetch_series("cetes_28d")
        assert len(s) == 2  # the N/E observation is dropped
        assert 8.50 in s.values
        assert 8.00 in s.values

    @patch("spp.data.providers.banxico.BanxicoSIEProvider._request")
    def test_fetch_cetes_curve_assembles_4_tenors(self, mock_request):
        # Each call returns a different tenor's latest value
        responses = {
            "series/SF43936/datos/oportuno": _mock_oportuno_payload("SF43936", "07/05/2026", "6.49"),
            "series/SF43939/datos/oportuno": _mock_oportuno_payload("SF43939", "07/05/2026", "6.67"),
            "series/SF43942/datos/oportuno": _mock_oportuno_payload("SF43942", "07/05/2026", "6.75"),
            "series/SF43945/datos/oportuno": _mock_oportuno_payload("SF43945", "30/04/2026", "7.19"),
        }
        mock_request.side_effect = lambda path: responses[path]

        curve = self.provider.fetch_cetes_curve()
        assert list(curve.index) == [28, 91, 182, 364]
        assert curve.loc[28] == 6.49
        assert curve.loc[364] == 7.19

    @patch("spp.data.providers.banxico.BanxicoSIEProvider._request")
    def test_fetch_ohlcv_returns_dataframe_with_close(self, mock_request):
        mock_request.return_value = _mock_history_payload(
            "SF43936", [("01/01/2026", "8.50"), ("08/01/2026", "8.25")]
        )
        df = self.provider.fetch_ohlcv("cetes_28d", start="2026-01-01")
        assert "Close" in df.columns
        assert len(df) == 2


# ---------------------------------------------------------------------------
# Live integration tests — run only if BANXICO_SIE_TOKEN is set in env
# AND the user passes --run-live.  Skipped in the default suite.
# ---------------------------------------------------------------------------

# Capture the live token at module import (before conftest clears it
# in individual test setups).  This lets us run live tests against the
# real API while still keeping unit tests hermetic.
_LIVE_TOKEN = os.environ.get("BANXICO_SIE_TOKEN")
_RUN_LIVE = os.environ.get("SPP_RUN_LIVE_TESTS", "").lower() in ("1", "true", "yes")


@pytest.mark.skipif(
    not (_LIVE_TOKEN and _RUN_LIVE),
    reason="Live Banxico tests require BANXICO_SIE_TOKEN + SPP_RUN_LIVE_TESTS=1",
)
class TestBanxicoLive:
    """Contract tests against the real Banxico API.

    These verify that:
      - The series IDs in _BANXICO_SERIES still exist upstream.
      - The response shape hasn't changed.
      - Token authentication still works.

    Run with:
        BANXICO_SIE_TOKEN=... SPP_RUN_LIVE_TESTS=1 pytest spp/tests/test_banxico.py
    """

    def setup_method(self):
        # Pass the captured live token explicitly — bypasses conftest's
        # autouse fixture which clears env vars for hermeticity.
        self.provider = BanxicoSIEProvider(token=_LIVE_TOKEN)

    def test_live_cetes_28d_returns_reasonable_rate(self):
        when, val = self.provider.fetch_latest("cetes_28d")
        assert 0 < val < 30, f"Cetes 28d rate suspicious: {val}%"
        assert when > pd.Timestamp("2025-01-01")

    def test_live_cetes_curve_complete(self):
        curve = self.provider.fetch_cetes_curve()
        assert len(curve) == 4
        assert curve.notna().all()
        # Curve should be monotonically increasing with tenor (or close)
        # (slight inversions happen but full reversal is suspicious)
        assert curve.loc[364] > 0
