"""Banxico SIE (Sistema de Información Económica) provider.

Fetches Mexican macroeconomic time series from Banxico's public REST API:
Cetes (sovereign bills), TIIE, target rate, INPC (inflation), and others.

These series are the foundation for calibrating Vasicek to Mexican rates
and for any analysis of SIEFOREs / FPB in Capítulo 10.

Reference
---------
Public catalog:    https://www.banxico.org.mx/SieAPIRest
Series search:     https://www.banxico.org.mx/SieInternet/consultarDirectorioInternetAction.do
Token registration https://www.banxico.org.mx/SieAPIRest/service/v1/token

Notes on series IDs
-------------------
Banxico SIE series IDs differ from FRED.  The `_BANXICO_SERIES` dict below
maps human-readable names to the exact series IDs.  Every series mapping is
verified by an integration test that hits the live API; if a series ID is
deprecated upstream, the test fails and surfaces the breakage immediately.

The "datos/oportuno" endpoint returns just the most recent observation,
useful for quick checks; full history is fetched via the date range
endpoint.

Authentication
--------------
Banxico requires a free API token sent in the `Bmx-Token` header.  Register
at the URL above; the token does not expire but should be rotated if leaked.
The provider reads the token from `BANXICO_SIE_TOKEN` env var or accepts it
explicitly via the constructor.
"""

from __future__ import annotations

import logging
import os
from datetime import date, datetime
from typing import Optional

import pandas as pd

from .base import DataProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Catalog of Banxico SIE series used by SPP
# ---------------------------------------------------------------------------
# Each entry maps a human-readable name (used by SPP code and CLI) to the
# Banxico SIE series ID.  Verified live against the API on 2026-05-09.
_BANXICO_SERIES: dict[str, str] = {
    # Cetes — sovereign zero-coupon bills, the canonical risk-free proxy in
    # Mexican fixed income.  Weekly subasta primaria results.
    "cetes_28d":     "SF43936",
    "cetes_91d":     "SF43939",
    "cetes_182d":    "SF43942",
    "cetes_364d":    "SF43945",

    # Banxico monetary policy
    "tasa_objetivo": "SF61745",  # Tasa objetivo (overnight target)
    "tiie_28d":      "SF60648",  # TIIE 28d (interbank rate, daily fix)

    # Inflation indices
    "inpc":          "SP1",      # Índice Nacional de Precios al Consumidor
    "inpc_subyac":   "SP74625",  # INPC Subyacente (core inflation)

    # Curva de Bonos M (deuda soberana plazos largos) — secundario PiP/Banxico
    # SF30057: yield Bonos M tasa de rendimiento 10 años, mercado secundario.
    # Usado para construir retorno total bond proxy vía duration approximation
    # en cap10_01_panel_maestro.py (Caso 1 Cap 10 multi-clase).
    "bonos_m_10y":   "SF30057",
    # Nota: SF30060 (intento udibonos 10y) devuelve serie vacía vía API;
    # no se incluye en el catálogo hasta identificar el ID correcto.

    # Tipo de cambio FIX (peso/dólar) — referencia oficial Banxico, diario hábil
    # Usado para convertir retornos IVV (USD) a MXN en versión no cubierta FX.
    "fix_usdmxn":    "SF43718",
}


_BASE_URL = "https://www.banxico.org.mx/SieAPIRest/service/v1"


class BanxicoSIEProvider(DataProvider):
    """Banxico SIE API client.

    Public API; requires a free token from
    https://www.banxico.org.mx/SieAPIRest/service/v1/token

    The provider supports both single-shot ("oportuno", latest value) and
    historical date-range queries.  All numerical values are returned as
    `float`; dates are parsed to `pd.Timestamp` (Mexico City local time).
    """

    def __init__(self, token: Optional[str] = None) -> None:
        self._token = token or os.environ.get("BANXICO_SIE_TOKEN")
        try:
            import requests  # noqa: F401
            self._available = self._token is not None
        except ImportError:
            self._available = False
            logger.warning(
                "BanxicoSIEProvider: 'requests' not installed; pip install requests"
            )

    @property
    def name(self) -> str:
        return "banxico_sie"

    @property
    def is_available(self) -> bool:
        return self._available

    # ------------------------------------------------------------------ helpers

    def _resolve_series_id(self, symbol: str) -> str:
        """Translate a friendly name to a Banxico series ID.

        Accepts both human names ('cetes_28d') and raw series IDs ('SF43936').
        Raw IDs are passed through; unknown human names raise KeyError.
        """
        if symbol in _BANXICO_SERIES:
            return _BANXICO_SERIES[symbol]
        if symbol.upper().startswith(("SF", "SP", "SG", "SR")):
            return symbol.upper()
        raise KeyError(
            f"Unknown Banxico series '{symbol}'. "
            f"Known names: {sorted(_BANXICO_SERIES.keys())}, "
            f"or pass a raw series ID like 'SF43936'."
        )

    def _ensure_available(self) -> None:
        if not self._available:
            if not self._token:
                raise RuntimeError(
                    "Banxico provider unavailable: BANXICO_SIE_TOKEN not set. "
                    "Get a free token at "
                    "https://www.banxico.org.mx/SieAPIRest/service/v1/token"
                )
            raise RuntimeError(
                "Banxico provider unavailable: 'requests' library missing. "
                "Install with: pip install requests"
            )

    def _request(self, path: str) -> dict:
        """Issue a GET to the Banxico SIE API and return parsed JSON."""
        import requests

        url = f"{_BASE_URL}/{path}"
        resp = requests.get(
            url,
            headers={"Bmx-Token": self._token},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _parse_value(raw: str) -> float:
        """Banxico encodes missing as 'N/E' or 'N/A'; values may use '.' decimal."""
        if raw is None or raw in ("N/E", "N/A", ""):
            return float("nan")
        return float(raw)

    @staticmethod
    def _parse_date(raw: str) -> pd.Timestamp:
        """Banxico returns dates as 'DD/MM/YYYY'."""
        return pd.Timestamp(datetime.strptime(raw, "%d/%m/%Y"))

    # ------------------------------------------------------------------ public

    def fetch_latest(self, symbol: str) -> tuple[pd.Timestamp, float]:
        """Fetch the most recent observation for a series.

        Examples
        --------
        >>> provider = BanxicoSIEProvider()
        >>> when, rate = provider.fetch_latest("cetes_28d")
        >>> rate
        6.49
        """
        self._ensure_available()
        sid = self._resolve_series_id(symbol)
        payload = self._request(f"series/{sid}/datos/oportuno")
        series = payload["bmx"]["series"][0]
        if not series.get("datos"):
            raise RuntimeError(f"No observations available for {sid}")
        obs = series["datos"][0]
        return self._parse_date(obs["fecha"]), self._parse_value(obs["dato"])

    def fetch_series(
        self,
        symbol: str,
        start: str | date | None = None,
        end: str | date | None = None,
    ) -> pd.Series:
        """Fetch a historical time series.

        Parameters
        ----------
        symbol : str
            Friendly name (e.g. 'cetes_28d') or raw series ID (e.g. 'SF43936').
        start, end : str | date | None
            Date range. Strings must be 'YYYY-MM-DD'. If both None, fetches
            the full available history.

        Returns
        -------
        pd.Series
            Indexed by pd.DatetimeIndex with float values. Series name is
            the friendly symbol (or raw ID if no friendly name was given).
        """
        self._ensure_available()
        sid = self._resolve_series_id(symbol)

        if start is None and end is None:
            path = f"series/{sid}/datos"
        else:
            s = pd.Timestamp(start).strftime("%Y-%m-%d") if start else "2000-01-01"
            e = pd.Timestamp(end).strftime("%Y-%m-%d") if end else \
                pd.Timestamp.today().strftime("%Y-%m-%d")
            path = f"series/{sid}/datos/{s}/{e}"

        payload = self._request(path)
        series = payload["bmx"]["series"][0]
        observations = series.get("datos", [])

        if not observations:
            return pd.Series(dtype=float, name=symbol)

        idx = [self._parse_date(o["fecha"]) for o in observations]
        vals = [self._parse_value(o["dato"]) for o in observations]
        s = pd.Series(vals, index=pd.DatetimeIndex(idx), name=symbol)
        return s.dropna().sort_index()

    def fetch_cetes_curve(
        self,
        when: str | date | None = None,
    ) -> pd.Series:
        """Fetch the Cetes yield curve (28, 91, 182, 364 days) for a date.

        If `when` is None, returns the latest observations from each tenor
        (note: each tenor publishes weekly, so "latest" dates may differ
        slightly across tenors).

        Returns
        -------
        pd.Series
            Indexed by tenor in days [28, 91, 182, 364] with yields in
            percentage points.
        """
        tenors = {28: "cetes_28d", 91: "cetes_91d", 182: "cetes_182d", 364: "cetes_364d"}
        rows: dict[int, float] = {}
        for days, name in tenors.items():
            if when is None:
                _, val = self.fetch_latest(name)
            else:
                hist = self.fetch_series(name, start=when, end=when)
                val = float(hist.iloc[-1]) if len(hist) else float("nan")
            rows[days] = val
        return pd.Series(rows, name="cetes_curve")

    # ------------------------------------------------------------------ DataProvider compatibility

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str | date,
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Banxico series are scalar (no OHLCV); we materialize as a DataFrame
        with Close-only column for compatibility with `MarketDataService`.
        """
        s = self.fetch_series(symbol, start=start, end=end)
        return pd.DataFrame({"Close": s.values}, index=s.index)
