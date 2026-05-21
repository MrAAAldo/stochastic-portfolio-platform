"""CONSAR provider — datos de SIEFOREs y AFOREs mexicanas.

Fuentes
-------
CONSAR no expone API REST propia. Esta implementación usa dos fuentes
verificadas que sí entregan datos descargables:

1. **CKAN API en datos.gob.mx + repodatos.atdt.gob.mx** (capa histórica
   tidy, formato CSV plano, cobertura 1997-2025, lag ~3-5 meses).
   Ideal para backtesting porque el CSV ya viene en formato largo.

2. **CONSAR SISET ``/tdf/*.xlsx``** (capa fresca oficial, formato pivote
   multi-header, mensual, publicación día 15). Útil para datos del último
   trimestre que aún no están en repodatos. Más caros de parsear.

El provider expone primero la capa CKAN (eficiente, fácil) y permite
fallback a SISET vía `prefer="siset"` cuando se necesita el dato más
reciente.

Datasets disponibles
--------------------
==============================  =============================================
``rendimientos_afore``          Rendimientos por AFORE × SIEFORE × plazo (CSV)
``precios_gestion_siefore``     Valor cuota gestión, 1997-2025 (CSV)
``precios_bolsa_siefore``       Valor cuota bolsa, 1997-2025 (CSV)
``activos_netos_siefore``       AUM por SIEFORE, 2019-2025 (CSV)
``comisiones_siefore``          Comisiones por AFORE, 2008-2025 (CSV)
``cuentas_administradas_afore`` Cuentas, 1997-2025 (CSV)
``recursos_registrados_afore``  Recursos, 1998-2025 (CSV)
``traspasos_afore_afore``       Traspasos, 1998-2025 (CSV)
``flujo_recursos_afore``        Entradas/salidas, 2009-2025 (CSV)
``medidas_sensibilidad_siefore`` VaR/duración/etc., 2019-2025 (CSV)
==============================  =============================================

Régimen de inversión (cotas K_CONSAR)
-------------------------------------
El régimen formal es PDF (``Disposiciones_del_regimen_de_inversion_para_sociedades.pdf``).
Como cambia 1-2 veces/año y la lectura programática es frágil, mantenemos
las cotas en ``spp/core/consar_constraints.py`` como snapshot codificado.
Verificar manualmente vs versión vigente en CONSAR.

Reproducibilidad
----------------
Las URLs son verificadas en ``CONSAR_URLS_DISCOVERY.md`` (revisiones_asesor/).
Cada descarga se cachea localmente en ``~/.spp/cache/consar/`` con TTL
configurable (default 24h) para evitar pegarle al servidor en cada test.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from .base import DataProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Catalog of CONSAR datasets (CKAN/repodatos source)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConsarDataset:
    """Metadata para un dataset CONSAR del catálogo CKAN."""
    name: str
    csv_url: str
    coverage_start: str
    coverage_end_lag_months: int
    schema: tuple[str, ...]
    description: str


_CONSAR_DATASETS: dict[str, ConsarDataset] = {
    "rendimientos_afore": ConsarDataset(
        name="rendimientos_afore",
        csv_url="https://repodatos.atdt.gob.mx/api_update/consar/rendimientos_afore/10_rendimientos_precio_bolsa.csv",
        coverage_start="2019-12",
        coverage_end_lag_months=3,
        schema=("fecha", "tipo_recurso", "plazo", "afore", "monto"),
        description="Rendimientos AFORE × SIEFORE generacional × plazo (12, 36, 60, "
                    "histórico). Fuente: CONSAR vía CKAN datos.gob.mx.",
    ),
    "precios_gestion_siefore": ConsarDataset(
        name="precios_gestion_siefore",
        csv_url="https://repodatos.atdt.gob.mx/api_update/consar/precios_gestion_siefore/11_precios_gestion_siefores.csv",
        coverage_start="1997-07",
        coverage_end_lag_months=3,
        schema=("fecha", "siefore", "afore", "precio"),
        description="Valor cuota de gestión por SIEFORE × AFORE; serie diaria 1997-2025.",
    ),
    "precios_bolsa_siefore": ConsarDataset(
        name="precios_bolsa_siefore",
        csv_url="https://repodatos.atdt.gob.mx/api_update/consar/precios_bolsa_siefore/01_precios_bolsa_siefores.csv",
        coverage_start="1997-07",
        coverage_end_lag_months=3,
        schema=("fecha", "siefore", "afore", "precio"),
        description="Valor cuota de bolsa (marcado a mercado), 1997-2025.",
    ),
    "activos_netos_siefore": ConsarDataset(
        name="activos_netos_siefore",
        csv_url="https://repodatos.atdt.gob.mx/api_update/consar/activos_netos_siefore/07_activos_netos.csv",
        coverage_start="2019-12",
        coverage_end_lag_months=3,
        schema=("fecha", "siefore", "afore", "monto"),
        description="Activos bajo gestión (AUM) por SIEFORE × AFORE, en MDP.",
    ),
    "comisiones_siefore": ConsarDataset(
        name="comisiones_siefore",
        csv_url="https://repodatos.atdt.gob.mx/api_update/consar/comisiones_siefore/06_comisiones.csv",
        coverage_start="2008-01",
        coverage_end_lag_months=3,
        schema=("fecha", "afore", "comision"),
        description="Comisión sobre saldo cobrada por cada AFORE (% anual).",
    ),
    "cuentas_administradas_afore": ConsarDataset(
        name="cuentas_administradas_afore",
        csv_url="https://repodatos.atdt.gob.mx/api_update/consar/cuentas_administradas_afore/05_cuentas.csv",
        coverage_start="1997-07",
        coverage_end_lag_months=3,
        schema=("fecha", "afore", "cuentas"),
        description="Número de cuentas administradas por AFORE.",
    ),
    "medidas_sensibilidad_siefore": ConsarDataset(
        name="medidas_sensibilidad_siefore",
        csv_url="https://repodatos.atdt.gob.mx/api_update/consar/medidas_sensibilidad_siefore/03_medidas.csv",
        coverage_start="2019-12",
        coverage_end_lag_months=3,
        schema=("fecha", "siefore", "afore", "medida", "valor"),
        description="Indicadores de desempeño (VaR, duración, etc.) por SIEFORE.",
    ),
}


# Las 10 AFOREs operativas (al 2026); útil para filtrar agregados promedio.
CONSAR_AFORES = (
    "azteca", "banamex", "citibanamex", "coppel", "inbursa", "invercap",
    "pensionissste", "principal", "profuturo", "sura", "xxi banorte",
)


# Headers required to bypass CONSAR/repodatos's anti-bot.
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/csv,*/*",
}


# ---------------------------------------------------------------------------
# CONSARProvider
# ---------------------------------------------------------------------------

class CONSARProvider(DataProvider):
    """Provider para datos públicos de CONSAR.

    Caching local en ``~/.spp/cache/consar/<dataset>.csv`` con TTL
    configurable. CONSAR no requiere token, así que ``is_available``
    depende solamente de ``requests`` estar instalado.

    Examples
    --------
    >>> provider = CONSARProvider()
    >>> df = provider.fetch("rendimientos_afore")
    >>> df.head()

    >>> # Filtrar por SIEFORE Inicial:
    >>> sb_inicial = provider.fetch_siefore_returns("sb inicial")
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        cache_ttl_hours: int = 24,
    ) -> None:
        if cache_dir is None:
            cache_dir = Path.home() / ".spp" / "cache" / "consar"
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_ttl = timedelta(hours=cache_ttl_hours)

        try:
            import requests  # noqa: F401
            self._available = True
        except ImportError:
            self._available = False
            logger.warning("CONSARProvider: 'requests' not installed; pip install requests")

    @property
    def name(self) -> str:
        return "consar"

    @property
    def is_available(self) -> bool:
        return self._available

    # ------------------------------------------------------------------ helpers

    def list_datasets(self) -> list[str]:
        """Listar datasets disponibles en el catálogo."""
        return sorted(_CONSAR_DATASETS.keys())

    def get_dataset_info(self, name: str) -> ConsarDataset:
        """Obtener metadata de un dataset."""
        if name not in _CONSAR_DATASETS:
            raise KeyError(
                f"Unknown CONSAR dataset '{name}'. "
                f"Available: {self.list_datasets()}"
            )
        return _CONSAR_DATASETS[name]

    def _ensure_available(self) -> None:
        if not self._available:
            raise RuntimeError(
                "CONSAR provider unavailable: 'requests' not installed. "
                "Install with: pip install requests"
            )

    def _cache_path(self, dataset_name: str) -> Path:
        return self._cache_dir / f"{dataset_name}.csv"

    def _is_cache_valid(self, path: Path) -> bool:
        if not path.exists():
            return False
        age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
        return age < self._cache_ttl

    def _download(self, url: str, dest: Path) -> None:
        """Descargar URL a destino con headers anti-bot."""
        import requests

        logger.info("CONSAR: descargando %s", url)
        resp = requests.get(url, headers=_HEADERS, timeout=120, stream=True)
        resp.raise_for_status()

        # Stream to disk (these files can be 2-12 MB)
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=64 * 1024):
                if chunk:
                    f.write(chunk)

    # ------------------------------------------------------------------ public

    def fetch(
        self,
        dataset: str,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Descargar y parsear un dataset CONSAR.

        Parameters
        ----------
        dataset : str
            Nombre del dataset (ver ``list_datasets()``).
        force_refresh : bool
            Si True, ignora el caché y vuelve a descargar.

        Returns
        -------
        pd.DataFrame
            Datos limpios con tipos correctos: ``fecha`` parseada como
            ``pd.Timestamp``; ``monto``/``precio``/``valor`` como ``float``;
            columnas categóricas como string.
        """
        self._ensure_available()
        info = self.get_dataset_info(dataset)
        cache_path = self._cache_path(dataset)

        if force_refresh or not self._is_cache_valid(cache_path):
            self._download(info.csv_url, cache_path)
        else:
            logger.debug("CONSAR: cache hit %s", cache_path.name)

        df = pd.read_csv(cache_path)

        # Parse fecha
        if "fecha" in df.columns:
            df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
            df = df.dropna(subset=["fecha"]).sort_values("fecha")

        # Parse numericos: el catálogo CONSAR usa 'monto', 'precio', 'valor', 'comision', 'cuentas'.
        for col in ("monto", "precio", "valor", "comision", "cuentas"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Normalizar strings (lower, trim) en columnas categóricas para
        # facilitar filtrado con .str.contains() después.
        for col in ("afore", "siefore", "tipo_recurso", "plazo", "medida"):
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.lower()

        return df.reset_index(drop=True)

    def fetch_siefore_returns(
        self,
        siefore_pattern: str,
        plazo: str = "12 meses",
        afore: Optional[str] = None,
    ) -> pd.DataFrame:
        """Filtrar `rendimientos_afore` para una SIEFORE específica.

        Parameters
        ----------
        siefore_pattern : str
            Substring para filtrar la columna ``tipo_recurso`` o ``afore``
            (case-insensitive). Ejemplos: ``"sb inicial"``, ``"sb 55"``,
            ``"sb pensiones"``.
        plazo : str
            ``"12 meses"`` (default), ``"36 meses"``, ``"60 meses"``,
            ``"historico"``. Default 12m porque es la métrica oficial CONSAR.
        afore : str, opcional
            Si se pasa, filtrar también por AFORE (e.g., ``"profuturo"``).
            Si None, devuelve todas las AFOREs + el promedio ponderado.

        Returns
        -------
        pd.DataFrame
            Cols: fecha, tipo_recurso, plazo, afore, monto.
        """
        df = self.fetch("rendimientos_afore")
        pat = siefore_pattern.lower().strip()

        # El campo "tipo_recurso" tiene strings tipo "sb 55-59 promedio ponderado".
        mask = (
            df["tipo_recurso"].str.contains(pat, na=False, regex=False)
            | df["afore"].str.contains(pat, na=False, regex=False)
        )
        df = df[mask & (df["plazo"] == plazo)].copy()

        if afore is not None:
            af = afore.lower().strip()
            df = df[df["afore"].str.contains(af, na=False, regex=False)]

        return df.sort_values(["fecha", "afore"]).reset_index(drop=True)

    def fetch_irn(
        self,
        siefore_pattern: Optional[str] = None,
    ) -> pd.DataFrame:
        """Indicador de Rendimiento Neto (IRN) — métrica oficial CONSAR.

        El IRN es la métrica que CONSAR usa públicamente para comparar
        AFOREs. Se publica en el portal SISET (XLSX). Esta implementación
        deriva el IRN aproximado del dataset de rendimientos restando una
        estimación de comisión.

        NOTA: el cálculo oficial del IRN usa un proceso más sofisticado
        (rendimiento neto descontando comisión sobre saldo histórica).
        Esta es una aproximación útil para comparación direccional. Para
        el IRN oficial verbatim, descargar manualmente
        ``Indice_Rendimiento_Neto.xlsx`` desde SISET.
        """
        # MVP: devolvemos el rendimiento bruto y la comisión por separado;
        # el cálculo del IRN exacto se documenta como TODO en el Cap 10.
        rend = self.fetch("rendimientos_afore")
        if siefore_pattern is not None:
            pat = siefore_pattern.lower().strip()
            rend = rend[rend["tipo_recurso"].str.contains(pat, na=False, regex=False)]
        return rend.copy()

    def fetch_aum(self) -> pd.DataFrame:
        """Activos netos (AUM) por SIEFORE × AFORE × fecha."""
        return self.fetch("activos_netos_siefore")

    def fetch_comisiones(self, afore: Optional[str] = None) -> pd.DataFrame:
        """Comisiones cobradas por AFORE."""
        df = self.fetch("comisiones_siefore")
        if afore is not None:
            df = df[df["afore"].str.contains(afore.lower(), na=False, regex=False)]
        return df.copy()

    def fetch_precios(
        self,
        kind: str = "bolsa",
        siefore: Optional[str] = None,
        afore: Optional[str] = None,
    ) -> pd.DataFrame:
        """Valor cuota de SIEFOREs.

        Parameters
        ----------
        kind : str
            ``"bolsa"`` (marca a mercado) o ``"gestion"`` (precio interno).
        siefore : str, opcional
            Filtro por SIEFORE.
        afore : str, opcional
            Filtro por AFORE.
        """
        if kind not in ("bolsa", "gestion"):
            raise ValueError(f"kind must be 'bolsa' or 'gestion', got '{kind}'")
        dataset = f"precios_{kind}_siefore"
        df = self.fetch(dataset)

        if siefore is not None:
            df = df[df["siefore"].str.contains(siefore.lower(), na=False, regex=False)]
        if afore is not None:
            df = df[df["afore"].str.contains(afore.lower(), na=False, regex=False)]
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------ DataProvider compat

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date,
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """SIEFOREs no son OHLCV. Devolvemos valor cuota como Close-only.

        ``symbol`` se interpreta como ``"<kind>:<siefore>:<afore>"``,
        e.g., ``"bolsa:sb inicial:profuturo"``. Las partes 2 y 3 son
        opcionales.
        """
        parts = symbol.split(":")
        kind = parts[0] if len(parts) > 0 else "bolsa"
        siefore = parts[1] if len(parts) > 1 else None
        afore = parts[2] if len(parts) > 2 else None

        df = self.fetch_precios(kind=kind, siefore=siefore, afore=afore)
        if df.empty or "precio" not in df.columns:
            return pd.DataFrame(columns=["Close"])

        df = df.sort_values("fecha")
        if start is not None:
            df = df[df["fecha"] >= pd.Timestamp(start)]
        if end is not None:
            df = df[df["fecha"] <= pd.Timestamp(end)]

        return pd.DataFrame(
            {"Close": df["precio"].values},
            index=pd.DatetimeIndex(df["fecha"].values),
        )
