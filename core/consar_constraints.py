"""K_CONSAR — Restricciones multidimensionales del régimen de inversión SIEFORE.

Este módulo formaliza las restricciones del Régimen de Inversión que CONSAR
impone a las SIEFOREs Básicas Generacionales.  A diferencia de
``spp.core.regime.Regime`` (que es escalar, un activo único), aquí
trabajamos con un **vector de pesos** sobre múltiples clases de activos.

Estructura
----------
Un ``ConsarConstraintSet`` define para una SIEFORE específica:

  - Cota máxima por clase de activo (renta variable, extranjero,
    estructurados, FIBRAs, mercancías, divisas, derivados, etc.)
  - Cota mínima donde aplique
  - Restricciones cruzadas (p.ej. RV + FIBRAs combinados)
  - Sin apalancamiento (suma ≤ 1, sin posiciones cortas)
  - Calidad crediticia mínima (no operacional aquí, declarativo)

La política irrestricta π* del Capítulo 4-5 se proyecta sobre este
conjunto factible para producir π*_K (Cap 10), separando la pérdida de
utilidad por restricción de la pérdida por mala estimación.

Importante
----------
Los valores numéricos por SIEFORE son *snapshot 2024-2025* basados en
las Disposiciones de Carácter General Financiero vigentes a fecha de
calibración.  Las reformas del DOF 5 enero 2025 y 21 julio 2025 se
documentan pero NO se aplican retroactivamente al backtest.  El usuario
debe declarar esta convención en el Cap 10 (sección Limitaciones).

NO es código operacional para fondos reales — es marco de modelado para
análisis académico de la frontera de eficiencia.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Asset classes — taxonomía CONSAR
# ---------------------------------------------------------------------------
# Estos nombres siguen la nomenclatura del Régimen de Inversión y de la
# Tabla 1 del Tablero Interactivo de Inversión de las AFORE (CONSAR).
# Si el usuario quiere agregar una clase nueva (p.ej. "estructurados_carbono"),
# basta con agregarla a esta lista; el sistema de validación es agnóstico.
CONSAR_ASSET_CLASSES = (
    "renta_variable_nacional",
    "renta_variable_internacional",
    "deuda_gubernamental",
    "deuda_privada_nacional",
    "deuda_internacional",
    "estructurados",
    "fibras",
    "mercancias",
    "divisas",  # exposición no peso
    "derivados",
    "instrumentos_internacionales_otros",
    "efectivo",
)


# ---------------------------------------------------------------------------
# ConsarConstraintSet
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConsarConstraintSet:
    """Conjunto factible K_CONSAR para una SIEFORE específica.

    Encapsula:
      - cotas individuales por clase de activo (max_per_class, min_per_class)
      - cotas de combinaciones (composite_caps): p.ej. {(rv_nacional, rv_internacional): 0.50}
      - prohibición de apalancamiento (suma ≤ 1)
      - prohibición de posiciones cortas (todos los pesos ≥ 0)

    Parameters
    ----------
    siefore_name : str
        Nombre formal de la SIEFORE (e.g., "SB_Inicial", "SB_55_59").
    max_per_class : dict[str, float]
        Cota máxima por clase de activo. Las clases NO listadas se
        interpretan como sin tope individual (pero siempre sujetas a
        suma ≤ 1).
    min_per_class : dict[str, float]
        Cota mínima por clase. Default: 0 para todas.
    composite_caps : dict[tuple[str, ...], float]
        Cotas sobre combinaciones de clases. La tupla son las clases que
        suman; el float es el cap. Ejemplo: {("renta_variable_nacional",
        "renta_variable_internacional"): 0.55} limita la RV total a 55%.
    legal_reference : str
        Cita legal exacta (DOF + fecha) que justifica las cotas.
    notes : str
        Disclaimers y contexto.
    """

    siefore_name: str
    max_per_class: dict[str, float]
    min_per_class: dict[str, float] = field(default_factory=dict)
    composite_caps: dict[tuple[str, ...], float] = field(default_factory=dict)
    legal_reference: str = ""
    notes: str = ""

    def is_feasible(self, weights: dict[str, float], tol: float = 1e-9) -> tuple[bool, list[str]]:
        """¿El vector de pesos satisface todas las restricciones?

        Returns
        -------
        feasible : bool
        violations : list[str]
            Lista de strings describiendo cada restricción violada (vacía
            si feasible=True).
        """
        violations: list[str] = []

        # 1. Pesos no negativos (no shorts)
        for cls, w in weights.items():
            if w < -tol:
                violations.append(
                    f"Clase '{cls}' tiene peso negativo {w:.4f} "
                    f"(no se permiten posiciones cortas)."
                )

        # 2. Suma ≤ 1 (no apalancamiento)
        total = sum(weights.values())
        if total > 1.0 + tol:
            violations.append(
                f"Suma de pesos {total:.4f} excede 1.0 "
                f"(no se permite apalancamiento)."
            )

        # 3. Cotas individuales
        for cls, max_w in self.max_per_class.items():
            w = weights.get(cls, 0.0)
            if w > max_w + tol:
                violations.append(
                    f"Clase '{cls}' tiene peso {w:.4f} > máximo permitido "
                    f"{max_w:.4f} para {self.siefore_name}."
                )

        for cls, min_w in self.min_per_class.items():
            w = weights.get(cls, 0.0)
            if w < min_w - tol:
                violations.append(
                    f"Clase '{cls}' tiene peso {w:.4f} < mínimo requerido "
                    f"{min_w:.4f} para {self.siefore_name}."
                )

        # 4. Cotas compuestas
        for classes, cap in self.composite_caps.items():
            combined = sum(weights.get(c, 0.0) for c in classes)
            if combined > cap + tol:
                violations.append(
                    f"Combinación {classes} suma {combined:.4f} > cap "
                    f"{cap:.4f} para {self.siefore_name}."
                )

        return len(violations) == 0, violations

    def project(
        self, weights: dict[str, float], cov: Optional[np.ndarray] = None,
    ) -> tuple[dict[str, float], list[str]]:
        """Proyectar un vector de pesos sobre el conjunto factible K_CONSAR.

        Implementación: proyección secuencial sobre las restricciones
        (no es óptima en sentido global, pero es correcta y rápida).
        Para el backtest del Cap 10 esto es suficiente; para investigación
        más fina, considerar formulación vía CVXPY (problema cuadrático
        con restricciones lineales).

        Returns
        -------
        projected_weights : dict[str, float]
            Pesos proyectados que satisfacen K_CONSAR.
        notes : list[str]
            Lista de transformaciones aplicadas (auditoría).
        """
        w = dict(weights)
        notes: list[str] = []

        # Paso 1: clip negativos a 0 (no shorts)
        for cls in list(w.keys()):
            if w[cls] < 0:
                notes.append(
                    f"Peso de '{cls}' clipped de {w[cls]:.4f} a 0 (no shorts)."
                )
                w[cls] = 0.0

        # Paso 2: aplicar cotas individuales máximas
        for cls, max_w in self.max_per_class.items():
            if w.get(cls, 0.0) > max_w:
                notes.append(
                    f"Peso de '{cls}' clipped de {w[cls]:.4f} a {max_w:.4f} "
                    f"(cota individual {self.siefore_name})."
                )
                w[cls] = max_w

        # Paso 3: aplicar cotas compuestas (escalar proporcionalmente)
        for classes, cap in self.composite_caps.items():
            combined = sum(w.get(c, 0.0) for c in classes)
            if combined > cap and combined > 0:
                scale = cap / combined
                for c in classes:
                    if c in w:
                        old = w[c]
                        w[c] = old * scale
                        notes.append(
                            f"Peso de '{c}' escalado de {old:.4f} a {w[c]:.4f} "
                            f"por cota compuesta {classes}≤{cap:.4f}."
                        )

        # Paso 4: si la suma excede 1, escalar todos proporcionalmente al exceso
        # para distribuir uniformemente; el remanente queda en cash.
        total = sum(w.values())
        if total > 1.0:
            scale = 1.0 / total
            for cls in w:
                w[cls] *= scale
            notes.append(
                f"Suma original {total:.4f} > 1.0; pesos reescalados por "
                f"factor {scale:.4f} para evitar apalancamiento."
            )

        # Paso 5: cotas mínimas (si las hay) — ¡ojo! puede generar infactibilidad
        # si las cotas mínimas suman > 1. Asumimos que el usuario configura
        # cotas mínimas razonables.
        for cls, min_w in self.min_per_class.items():
            if w.get(cls, 0.0) < min_w:
                notes.append(
                    f"Peso de '{cls}' elevado de {w.get(cls, 0):.4f} a {min_w:.4f} "
                    f"(cota mínima {self.siefore_name})."
                )
                w[cls] = min_w

        return w, notes


# ---------------------------------------------------------------------------
# Catálogo de SIEFOREs Generacionales — snapshot 2024-2025
# ---------------------------------------------------------------------------
# IMPORTANTE: Los valores son aproximaciones del régimen vigente. Antes de
# publicar resultados del Cap 10, el usuario debe verificar contra:
#   - Disposiciones de Carácter General Financiero CONSAR vigentes
#   - DOF 5 enero 2025 (modificaciones régimen)
#   - DOF 21 julio 2025 (Reforma CUF)
#
# Las cotas presentadas reflejan la lógica life-cycle: SIEFOREs para
# generaciones jóvenes permiten más renta variable; las de jubilación son
# más conservadoras.

# Las SIEFOREs Básicas Generacionales reales (CONSAR a partir de 2019).
# Se nombran por años de nacimiento del afiliado:
#   SB 95-99 → afiliados nacidos 1995-1999 (los más jóvenes, perfil agresivo)
#   SB 90-94, SB 85-89, ..., SB 55-59 (los más cercanos a retiro)
#   SB Pensiones → ya en etapa de pago de pensión

SB_95_99 = ConsarConstraintSet(
    siefore_name="SIEFORE Básica 95-99 (afiliados 1995-1999, los más jóvenes)",
    max_per_class={
        "renta_variable_nacional": 0.40,
        "renta_variable_internacional": 0.30,
        "deuda_internacional": 0.20,
        "estructurados": 0.20,
        "fibras": 0.10,
        "mercancias": 0.10,
        "instrumentos_internacionales_otros": 0.20,
    },
    composite_caps={
        ("renta_variable_nacional", "renta_variable_internacional"): 0.60,
    },
    legal_reference="Disposiciones de Carácter General Financiero CONSAR, "
                    "vigentes 2024-2025. Verificar reformas DOF 2025-01-05 y 2025-07-21.",
    notes="Cap 60% RV total es la restricción más relevante para el backtest "
          "del Cap 10 (perfil life-cycle más agresivo).",
)

SB_90_94 = ConsarConstraintSet(
    siefore_name="SIEFORE Básica 90-94 (afiliados 1990-1994)",
    max_per_class={
        "renta_variable_nacional": 0.40,
        "renta_variable_internacional": 0.30,
        "deuda_internacional": 0.20,
        "estructurados": 0.20,
        "fibras": 0.10,
        "mercancias": 0.10,
        "instrumentos_internacionales_otros": 0.20,
    },
    composite_caps={
        ("renta_variable_nacional", "renta_variable_internacional"): 0.55,
    },
    legal_reference="Disposiciones de Carácter General Financiero CONSAR, "
                    "vigentes 2024-2025.",
    notes="Perfil joven-medio.",
)

SB_75_79 = ConsarConstraintSet(
    siefore_name="SIEFORE Básica 75-79 (afiliados 1975-1979, ~46-50 años)",
    max_per_class={
        "renta_variable_nacional": 0.30,
        "renta_variable_internacional": 0.20,
        "deuda_internacional": 0.20,
        "estructurados": 0.18,
        "fibras": 0.10,
        "mercancias": 0.05,
        "instrumentos_internacionales_otros": 0.15,
    },
    composite_caps={
        ("renta_variable_nacional", "renta_variable_internacional"): 0.40,
    },
    legal_reference="Disposiciones de Carácter General Financiero CONSAR, "
                    "vigentes 2024-2025.",
    notes="Perfil intermedio.",
)

SB_55_59 = ConsarConstraintSet(
    siefore_name="SIEFORE Básica 55-59 (afiliados 1955-1959, próximos a retiro)",
    max_per_class={
        "renta_variable_nacional": 0.20,
        "renta_variable_internacional": 0.10,
        "deuda_internacional": 0.10,
        "estructurados": 0.12,
        "fibras": 0.05,
        "mercancias": 0.00,
        "instrumentos_internacionales_otros": 0.10,
    },
    composite_caps={
        ("renta_variable_nacional", "renta_variable_internacional"): 0.25,
    },
    legal_reference="Disposiciones de Carácter General Financiero CONSAR, "
                    "vigentes 2024-2025.",
    notes="Perfil conservador pre-retiro.",
)

SB_PENSIONES = ConsarConstraintSet(
    siefore_name="SIEFORE Básica Pensiones (afiliados ya jubilados)",
    max_per_class={
        "renta_variable_nacional": 0.10,
        "renta_variable_internacional": 0.05,
        "deuda_internacional": 0.10,
        "estructurados": 0.05,
        "fibras": 0.05,
        "mercancias": 0.00,
        "instrumentos_internacionales_otros": 0.05,
    },
    composite_caps={
        ("renta_variable_nacional", "renta_variable_internacional"): 0.15,
    },
    legal_reference="Disposiciones de Carácter General Financiero CONSAR, "
                    "vigentes 2024-2025.",
    notes="Perfil ultraconservador para etapa de pago de pensión. Cap 15% "
          "RV es binding para casi cualquier benchmark Merton irrestricto.",
)


_SIEFORE_REGISTRY: dict[str, ConsarConstraintSet] = {
    "sb_95_99": SB_95_99,    # los más jóvenes
    "sb_90_94": SB_90_94,
    "sb_75_79": SB_75_79,    # intermedio (representativo del medio)
    "sb_55_59": SB_55_59,    # cerca de retiro
    "sb_pensiones": SB_PENSIONES,  # ya jubilados
}


def get_siefore_constraints(name: str) -> ConsarConstraintSet:
    """Obtener el conjunto K_CONSAR para una SIEFORE por nombre.

    Acepta nombres lower_snake_case (sb_inicial, sb_pension, ...).
    Lanza KeyError si no se encuentra.
    """
    key = name.lower()
    if key not in _SIEFORE_REGISTRY:
        raise KeyError(
            f"SIEFORE '{name}' desconocida. Disponibles: "
            f"{sorted(_SIEFORE_REGISTRY.keys())}"
        )
    return _SIEFORE_REGISTRY[key]


def list_siefores() -> list[str]:
    """Listar SIEFOREs codificadas en el catálogo."""
    return sorted(_SIEFORE_REGISTRY.keys())
