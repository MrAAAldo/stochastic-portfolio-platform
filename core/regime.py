"""Regulatory regimes for portfolio allocation.

A *regime* encodes which transformations the analytical optimal weight π*
must undergo to be implementable in a particular regulatory environment.
The Merton-Vasicek solution naturally produces unrestricted weights that
may include leverage (π > 1) or short positions (π < 0); these are
defensible academically but cannot be executed under most real-world
mandates.  This module formalizes the truncation step so that:

  1. The raw recommendation is preserved (in AllocationExplanation.raw_weight),
  2. The final weight respects the regulatory regime,
  3. The reason for truncation is explicit and auditable.

Available regimes
-----------------

unrestricted
    No truncation.  The raw analytical weight is returned as-is.
    Appropriate for academic exposition or proprietary capital with no
    regulatory limits.

long_only
    π ∈ [0, 1].  Forbids leverage and short positions.  Appropriate for
    most retail products and US mutual funds.

mx_siefore
    π ∈ [0, max_equity_pct] where max_equity_pct depends on the SIEFORE
    Básica generation.  Encodes CONSAR's regimen de inversión:
    - SB Inicial / SB 90-94: hasta 60% renta variable
    - SB 85-89:               hasta 55%
    - SB 80-84:               hasta 50%
    - SB 75-79:               hasta 40%
    - SB Pensión:             hasta 25%
    Default values are placeholders; real values must be calibrated
    against the current CONSAR Disposiciones de Carácter General.

mx_fpb
    π ∈ [0, max_risky] for the Fondo de Pensiones para el Bienestar.
    Currently set conservatively given the operational profile (96% of
    2024 disbursements were refunds, not investments).

custom
    User-supplied [min, max] bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


RegimeName = Literal[
    "unrestricted",
    "long_only",
    "mx_siefore",
    "mx_fpb",
    "custom",
]


@dataclass(frozen=True)
class Regime:
    """A regulatory regime with explicit allocation bounds."""

    name: str
    min_weight: float
    max_weight: float
    description: str
    allows_leverage: bool
    allows_shorts: bool
    legal_basis: str = ""

    def truncate(self, raw_weight: float) -> tuple[float, bool, str]:
        """Apply the regime's bounds to a raw weight.

        Returns
        -------
        final_weight : float
            The weight after truncation.
        truncated : bool
            True if the raw weight had to be modified.
        reason : str
            Human-readable explanation of any truncation, in Spanish for
            consistency with the thesis.  Empty string if no truncation.
        """
        if self.min_weight <= raw_weight <= self.max_weight:
            return raw_weight, False, ""

        final = max(self.min_weight, min(self.max_weight, raw_weight))

        if raw_weight > self.max_weight:
            leverage_pct = (raw_weight - 1.0) * 100
            if leverage_pct > 0:
                reason = (
                    f"Recomendación irrestricta {raw_weight:.4f} implica "
                    f"apalancamiento del {leverage_pct:.1f}%. "
                    f"Truncada a {final:.4f} por régimen '{self.name}': "
                    f"{self.description}"
                )
            else:
                reason = (
                    f"Recomendación irrestricta {raw_weight:.4f} excede el "
                    f"máximo permitido ({self.max_weight:.4f}) por régimen "
                    f"'{self.name}'. Truncada a {final:.4f}. "
                    f"{self.description}"
                )
        else:  # raw_weight < min_weight (typically a short)
            reason = (
                f"Recomendación irrestricta {raw_weight:.4f} implica posición "
                f"corta. Truncada a {final:.4f} por régimen '{self.name}' que "
                f"no permite ventas en corto. {self.description}"
            )

        return final, True, reason


# ---------------------------------------------------------------------------
# Catalog of standard regimes
# ---------------------------------------------------------------------------

UNRESTRICTED = Regime(
    name="unrestricted",
    min_weight=-10.0,
    max_weight=10.0,
    description="Sin restricciones; refleja la solución analítica pura.",
    allows_leverage=True,
    allows_shorts=True,
    legal_basis="N/A (académico).",
)


LONG_ONLY = Regime(
    name="long_only",
    min_weight=0.0,
    max_weight=1.0,
    description="Solo posiciones largas, sin apalancamiento.",
    allows_leverage=False,
    allows_shorts=False,
    legal_basis="Estándar de fondos mutuos retail (US 1940 Act, equivalentes).",
)


# CONSAR Disposiciones — placeholder values; calibrate against current regulation.
MX_SIEFORE_INICIAL = Regime(
    name="mx_siefore_inicial",
    min_weight=0.0,
    max_weight=0.60,
    description="SIEFORE Básica Inicial / 90-94 (jóvenes ≤29 años): máximo 60% "
                "renta variable según régimen CONSAR.",
    allows_leverage=False,
    allows_shorts=False,
    legal_basis="Disposiciones de Carácter General CONSAR (verificar versión vigente).",
)

MX_SIEFORE_PENSION = Regime(
    name="mx_siefore_pension",
    min_weight=0.0,
    max_weight=0.25,
    description="SIEFORE Pensión (jubilados): máximo 25% renta variable según "
                "régimen CONSAR (perfil conservador).",
    allows_leverage=False,
    allows_shorts=False,
    legal_basis="Disposiciones de Carácter General CONSAR (verificar versión vigente).",
)

MX_FPB = Regime(
    name="mx_fpb",
    min_weight=0.0,
    max_weight=0.30,
    description="Fondo de Pensiones para el Bienestar: perfil conservador "
                "consistente con su mandato operativo (cobertura de devoluciones "
                "y complementos a adultos mayores).",
    allows_leverage=False,
    allows_shorts=False,
    legal_basis="Decreto creación FPB (mayo 2024); operación Banco del Bienestar.",
)


_REGISTRY: dict[str, Regime] = {
    "unrestricted": UNRESTRICTED,
    "long_only": LONG_ONLY,
    "mx_siefore_inicial": MX_SIEFORE_INICIAL,
    "mx_siefore_pension": MX_SIEFORE_PENSION,
    "mx_fpb": MX_FPB,
}


def get_regime(name: str) -> Regime:
    """Look up a regime by name. Raises KeyError if not found."""
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown regime '{name}'. Available: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[name]


def custom_regime(min_weight: float, max_weight: float, description: str = "") -> Regime:
    """Create an ad-hoc regime with user-supplied bounds."""
    return Regime(
        name="custom",
        min_weight=min_weight,
        max_weight=max_weight,
        description=description or f"Cotas personalizadas [{min_weight}, {max_weight}].",
        allows_leverage=max_weight > 1.0,
        allows_shorts=min_weight < 0.0,
        legal_basis="Configuración del usuario.",
    )
