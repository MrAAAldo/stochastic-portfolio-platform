"""spp.pension_guarantee — Valuación de garantías públicas de pensión.

Módulo AISLADO y aditivo: ningún otro paquete de SPP lo importa, así
que no puede romper la suite existente. Reproducible sin datos
externos (degrada a demografía sintética declarada si no se pasa
`data_dir`). No escribe dentro del paquete.

Aparato v4 (método actuarial correcto, construido por fases con loop
de validación dura). El resultado NO es un número: es una BIFURCACIÓN
del riesgo gobernada por el retorno real (no observable). Caso base
México (FPB); presets Colombia/Chile para contraste conceptual.

Uso mínimo:
    from spp.pension_guarantee import loop_validacion, bifurcacion_retorno
    print(loop_validacion()["modelo_usable"])
"""
from .engine import (
    PAIS,
    PAIS_MX,
    PAIS_CO,
    PAIS_CL,
    PAISES,
    bifurcacion_retorno,
    loop_validacion,
    pasivo_determinista,
    validar_fase1,
)

__all__ = [
    "PAIS",
    "PAIS_MX",
    "PAIS_CO",
    "PAIS_CL",
    "PAISES",
    "bifurcacion_retorno",
    "loop_validacion",
    "pasivo_determinista",
    "validar_fase1",
]
