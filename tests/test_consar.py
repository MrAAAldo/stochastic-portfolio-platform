"""Tests for CONSAR provider and K_CONSAR constraints.

Two tiers:
  (a) Unit tests with mocked HTTP / fixture data — always run, no network.
  (b) Live tier — opt-in via SPP_RUN_LIVE_TESTS=1, hits repodatos CONSAR.

The live tier is the contract test: if CONSAR moves URLs or changes the
CSV schema, it fails immediately and surfaces the breakage.
"""

from __future__ import annotations

import io
import os
from unittest.mock import patch

import pandas as pd
import pytest

from spp.core.consar_constraints import (
    CONSAR_ASSET_CLASSES,
    SB_95_99,
    SB_PENSIONES,
    ConsarConstraintSet,
    get_siefore_constraints,
    list_siefores,
)
from spp.data.providers.consar import (
    _CONSAR_DATASETS,
    CONSAR_AFORES,
    CONSARProvider,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_MOCK_CSV = """fecha,tipo_recurso,plazo,afore,monto
2024-01-01,sb 95-99 promedio ponderado,12 meses,profuturo,15.32
2024-01-01,sb 95-99 promedio ponderado,12 meses,xxi banorte,14.81
2024-01-01,sb 95-99 promedio ponderado,12 meses,sb 95-99 promedio ponderado,15.05
2024-02-01,sb 95-99 promedio ponderado,12 meses,profuturo,16.10
2024-02-01,sb pensiones promedio ponderado,12 meses,profuturo,12.45
"""


# ---------------------------------------------------------------------------
# Catalog sanity
# ---------------------------------------------------------------------------

class TestProviderCatalog:

    def test_datasets_present(self):
        for d in (
            "rendimientos_afore",
            "precios_bolsa_siefore",
            "precios_gestion_siefore",
            "activos_netos_siefore",
            "comisiones_siefore",
        ):
            assert d in _CONSAR_DATASETS

    def test_dataset_url_is_repodatos(self):
        for d in _CONSAR_DATASETS.values():
            assert "repodatos.atdt.gob.mx" in d.csv_url, (
                f"Dataset {d.name} should use repodatos URL"
            )

    def test_aforesemiquoted(self):
        # Sanity: las 10 AFOREs operativas
        assert "profuturo" in CONSAR_AFORES
        assert "xxi banorte" in CONSAR_AFORES
        assert "pensionissste" in CONSAR_AFORES


# ---------------------------------------------------------------------------
# Provider behavior with mocked download
# ---------------------------------------------------------------------------

class TestProviderMocked:

    @pytest.fixture
    def provider(self, tmp_path):
        return CONSARProvider(cache_dir=tmp_path)

    def _mock_download(self, dest):
        """Helper that writes the mock CSV into the provider's cache dest."""
        dest.write_text(_MOCK_CSV)

    def test_fetch_parses_dates_and_numeric(self, provider):
        with patch.object(provider, "_download", side_effect=lambda url, dest: self._mock_download(dest)):
            df = provider.fetch("rendimientos_afore")

        assert len(df) == 5
        assert pd.api.types.is_datetime64_any_dtype(df["fecha"])
        assert pd.api.types.is_float_dtype(df["monto"])
        assert df["afore"].iloc[0] == "profuturo"  # lowercased

    def test_fetch_uses_cache(self, provider, tmp_path):
        """Second call should not re-download if cache is valid."""
        with patch.object(provider, "_download", side_effect=lambda url, dest: self._mock_download(dest)) as mock_dl:
            provider.fetch("rendimientos_afore")
            provider.fetch("rendimientos_afore")
            assert mock_dl.call_count == 1, "cache should prevent second download"

    def test_force_refresh_redownloads(self, provider):
        with patch.object(provider, "_download", side_effect=lambda url, dest: self._mock_download(dest)) as mock_dl:
            provider.fetch("rendimientos_afore")
            provider.fetch("rendimientos_afore", force_refresh=True)
            assert mock_dl.call_count == 2

    def test_fetch_siefore_returns_filters(self, provider):
        with patch.object(provider, "_download", side_effect=lambda url, dest: self._mock_download(dest)):
            df = provider.fetch_siefore_returns("sb 95-99")

        # 4 obs en mock para SB 95-99 (3 en enero + 1 en febrero, todas plazo 12m)
        assert len(df) == 4
        assert df["tipo_recurso"].str.contains("95-99").all()

    def test_fetch_siefore_returns_with_afore_filter(self, provider):
        with patch.object(provider, "_download", side_effect=lambda url, dest: self._mock_download(dest)):
            df = provider.fetch_siefore_returns("sb 95-99", afore="profuturo")

        # 2 obs (enero + febrero) para SB 95-99 × profuturo
        assert len(df) == 2
        assert df["afore"].str.contains("profuturo").all()

    def test_unknown_dataset_raises(self, provider):
        with pytest.raises(KeyError, match="Unknown CONSAR dataset"):
            provider.fetch("dataset_que_no_existe")


# ---------------------------------------------------------------------------
# K_CONSAR constraint set
# ---------------------------------------------------------------------------

class TestKConsar:

    def test_catalog_has_5_siefores_representativas(self):
        names = list_siefores()
        assert len(names) == 5
        # Cubre desde los más jóvenes hasta los pensionados
        assert "sb_95_99" in names      # los más jóvenes
        assert "sb_pensiones" in names  # los jubilados

    def test_get_siefore_constraints(self):
        sb = get_siefore_constraints("sb_95_99")
        assert sb.max_per_class["renta_variable_nacional"] == 0.40

    def test_get_unknown_siefore_raises(self):
        with pytest.raises(KeyError, match="desconocida"):
            get_siefore_constraints("sb_inventada")

    def test_feasibility_passes_for_compliant_weights(self):
        weights = {
            "renta_variable_nacional": 0.30,
            "renta_variable_internacional": 0.20,
            "deuda_gubernamental": 0.50,
        }
        feasible, violations = SB_95_99.is_feasible(weights)
        assert feasible
        assert violations == []

    def test_feasibility_fails_for_overcap(self):
        # SB Pensiones: cap RV total = 0.15
        weights = {
            "renta_variable_nacional": 0.20,  # >> cap individual 0.10
            "deuda_gubernamental": 0.80,
        }
        feasible, violations = SB_PENSIONES.is_feasible(weights)
        assert not feasible
        assert any("renta_variable_nacional" in v for v in violations)

    def test_feasibility_fails_for_short_position(self):
        weights = {
            "renta_variable_nacional": 0.30,
            "deuda_gubernamental": 0.80,
            "fibras": -0.10,  # short
        }
        feasible, violations = SB_95_99.is_feasible(weights)
        assert not feasible
        assert any("corta" in v.lower() or "negativ" in v.lower() for v in violations)

    def test_feasibility_fails_for_leverage(self):
        weights = {
            "renta_variable_nacional": 0.40,
            "deuda_gubernamental": 0.80,  # suma 1.20 = apalancamiento
        }
        feasible, violations = SB_95_99.is_feasible(weights)
        assert not feasible
        assert any("apalancamiento" in v.lower() or "1.0" in v for v in violations)

    def test_projection_clips_overcap(self):
        weights = {
            "renta_variable_nacional": 0.50,  # cap individual 0.10 en SB Pensiones
            "deuda_gubernamental": 0.50,
        }
        projected, notes = SB_PENSIONES.project(weights)
        # RV nacional debió clamparse al cap individual
        assert projected["renta_variable_nacional"] == 0.10
        # La suma no excede 1
        assert sum(projected.values()) <= 1.0 + 1e-9
        assert len(notes) > 0

    def test_projection_clips_negatives(self):
        weights = {
            "renta_variable_nacional": -0.20,  # short
            "deuda_gubernamental": 0.80,
        }
        projected, notes = SB_95_99.project(weights)
        assert projected["renta_variable_nacional"] == 0.0
        assert any("shorts" in n for n in notes)

    def test_projection_scales_when_total_exceeds_one(self):
        weights = {
            "renta_variable_nacional": 0.30,
            "renta_variable_internacional": 0.20,
            "deuda_gubernamental": 0.80,  # total = 1.30 → debe escalarse
        }
        projected, notes = SB_95_99.project(weights)
        assert sum(projected.values()) == pytest.approx(1.0, abs=1e-9)

    def test_composite_cap_applied(self):
        # SB Pensiones: composite RV nacional + internacional ≤ 0.15
        weights = {
            "renta_variable_nacional": 0.10,  # OK individual
            "renta_variable_internacional": 0.05,  # OK individual
            "deuda_gubernamental": 0.20,
        }
        # Suma RV = 0.15, justo en el cap
        feasible, _ = SB_PENSIONES.is_feasible(weights)
        assert feasible

        # Ahora con suma RV = 0.18, debe fallar
        weights["renta_variable_nacional"] = 0.13
        feasible2, violations2 = SB_PENSIONES.is_feasible(weights)
        assert not feasible2
        assert any("renta_variable" in v for v in violations2)


# ---------------------------------------------------------------------------
# Live integration tests
# ---------------------------------------------------------------------------

_RUN_LIVE = os.environ.get("SPP_RUN_LIVE_TESTS", "").lower() in ("1", "true", "yes")


@pytest.mark.skipif(not _RUN_LIVE, reason="Set SPP_RUN_LIVE_TESTS=1 to enable")
class TestCONSARLive:
    """Hits real CONSAR endpoints. Run with SPP_RUN_LIVE_TESTS=1."""

    def test_live_rendimientos_afore_works(self, tmp_path):
        provider = CONSARProvider(cache_dir=tmp_path)
        df = provider.fetch("rendimientos_afore")
        assert len(df) > 1000  # mucho más que el mock
        assert "fecha" in df.columns
        assert df["fecha"].max() > pd.Timestamp("2024-01-01")

    def test_live_sb_95_99_returns(self, tmp_path):
        provider = CONSARProvider(cache_dir=tmp_path)
        df = provider.fetch_siefore_returns("sb 95-99")
        assert len(df) > 100
        assert df["monto"].notna().sum() > 0
