"""Familia HARA paramétrica (Hyperbolic Absolute Risk Aversion).

Implementa la utilidad HARA general y la política óptima bajo dinámica
Geometric Brownian Motion + Vasicek (caso 2 multi-clase del Capítulo 5).

Forma canónica HARA:
    U(W) = ((1-η)/η) * (a*W/(1-η) + b)^η
    con parámetros (η, a, b).

Casos especiales (todos casos límite de HARA):
    Log:          η → 0,         a = 1, b = 0       (aversión relativa = 1)
    CRRA(γ):      η = 1 - γ,     a = 1, b = 0       (aversión relativa = γ)
    CARA(α):      η → -∞,        b/(1-η) → 1/α      (aversión absoluta = α)
    Stone-Geary:  η = 1 - γ,     a = 1, b ≠ 0       (CRRA con subsistencia)

Política óptima multi-activo bajo HARA general con Vasicek:
    π*(W, t) = (1/(1-η)) * Σ^{-1}*(μ - r·1) * (W - W_ref(t))/W
              + (1/(1-η)) * Σ^{-1}*Λ * B(t)·(W - W_ref(t))/W

donde W_ref(t) = b/a * exp(-r*(T-t)) es la "riqueza de referencia" descontada
(valor presente del piso de subsistencia b, equivalente a una pensión mínima
garantizada en horizonte pensionario).

Cuando b = 0 (CRRA puro) la política colapsa a la fracción Merton estándar:
    π*_CRRA = (1/γ) * Σ^{-1}*(μ - r·1)

Referencias:
- Mossin (1968), Aspects of Rational Insurance Purchasing.
- Merton (1971), Optimum Consumption and Portfolio Rules in a Continuous-Time Model.
- Pham (2009), Continuous-time Stochastic Control and Optimization.
- Wachter (2002), Portfolio and Consumption Decisions Under Mean-Reverting Returns.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np


# ────────────────────────────────────────────────────────────────────
# Parametrización HARA
# ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HARAParams:
    """Parámetros de la familia HARA.

    Convención:
    - eta in (-inf, 1) excluyendo eta = 1 (singular).
    - a > 0 (factor de escala).
    - b puede ser cualquier real (riqueza de subsistencia, 0 = CRRA puro).

    Para evitar el caso singular eta = 0 numéricamente, usar
    LOG_TOLERANCE: si |eta| < LOG_TOLERANCE se trata como logaritmo.
    """

    eta: float
    a: float = 1.0
    b: float = 0.0

    LOG_TOLERANCE: float = 1e-6

    def is_log(self) -> bool:
        """¿Es el caso log (γ = 1, η → 0)?"""
        return abs(self.eta) < self.LOG_TOLERANCE and self.b == 0.0

    def is_crra(self) -> bool:
        """¿Es CRRA puro (b = 0)?"""
        return self.b == 0.0

    def is_stone_geary(self) -> bool:
        """¿Es Stone-Geary (b ≠ 0)?"""
        return self.b != 0.0

    def gamma(self) -> float:
        """Aversión relativa CRRA equivalente: γ = 1 - η."""
        return 1.0 - self.eta


# ────────────────────────────────────────────────────────────────────
# Constructores de casos especiales
# ────────────────────────────────────────────────────────────────────

def log_utility() -> HARAParams:
    """Utilidad logarítmica U(W) = log(W). Equivale a HARA(η=0, a=1, b=0)."""
    return HARAParams(eta=0.0, a=1.0, b=0.0)


def crra(gamma: float) -> HARAParams:
    """CRRA con aversión γ. U(W) = W^(1-γ)/(1-γ).

    γ > 0, γ ≠ 1. γ = 1 colapsa a log.
    """
    if gamma <= 0:
        raise ValueError(f"γ debe ser positivo, got {gamma}")
    if abs(gamma - 1.0) < 1e-9:
        return log_utility()
    return HARAParams(eta=1.0 - gamma, a=1.0, b=0.0)


def cara(alpha: float) -> HARAParams:
    """CARA con aversión absoluta α. U(W) = -exp(-αW)/α.

    Implementación: η → -inf con b/(1-η) → 1/α. Aproximamos con η muy negativo
    y b = (1-η)/α. Esto es CARA en el límite.
    """
    if alpha <= 0:
        raise ValueError(f"α debe ser positivo, got {alpha}")
    eta_proxy = -1e3  # η muy negativo aproxima CARA
    return HARAParams(eta=eta_proxy, a=1.0, b=(1.0 - eta_proxy) / alpha)


def stone_geary(gamma: float, b: float) -> HARAParams:
    """Stone-Geary: CRRA con riqueza de subsistencia.

    U(W) = (W - b)^(1-γ) / (1-γ), válido para W > b.

    Reparametrizado HARA: η = 1-γ, a = 1, b general.
    """
    if gamma <= 0:
        raise ValueError(f"γ debe ser positivo, got {gamma}")
    return HARAParams(eta=1.0 - gamma, a=1.0, b=b)


# ────────────────────────────────────────────────────────────────────
# Utilidad evaluable
# ────────────────────────────────────────────────────────────────────

def hara_utility(W: Union[float, np.ndarray], params: HARAParams) -> Union[float, np.ndarray]:
    """Evaluar U(W) bajo HARA.

    Convención: para W ≤ b cuando b > 0, devolver -inf (zona infactible).
    """
    eta, a, b = params.eta, params.a, params.b
    if params.is_log():
        if np.any(np.asarray(W) <= 0):
            # Caja: si W ≤ 0, U(W) = -inf
            res = np.full_like(np.asarray(W, dtype=float), -np.inf)
            res[np.asarray(W) > 0] = np.log(np.asarray(W)[np.asarray(W) > 0])
            return float(res) if np.isscalar(W) else res
        return np.log(W)

    # Caso general HARA
    inner = a * np.asarray(W) / (1.0 - eta) + b
    if np.any(inner <= 0):
        # Zona infactible (W debajo del piso de subsistencia)
        res = np.full_like(np.asarray(W, dtype=float), -np.inf)
        mask = inner > 0
        res[mask] = ((1.0 - eta) / eta) * (inner[mask] ** eta)
        return float(res) if np.isscalar(W) else res
    return ((1.0 - eta) / eta) * (inner ** eta)


def hara_marginal(W: Union[float, np.ndarray], params: HARAParams) -> Union[float, np.ndarray]:
    """U'(W) bajo HARA."""
    if params.is_log():
        return 1.0 / np.asarray(W)
    eta, a, b = params.eta, params.a, params.b
    inner = a * np.asarray(W) / (1.0 - eta) + b
    return a * (inner ** (eta - 1.0))


def hara_absolute_risk_aversion(W: Union[float, np.ndarray], params: HARAParams) -> Union[float, np.ndarray]:
    """A(W) = -U''(W)/U'(W).

    En HARA general A(W) = (1-η) / (a*W/(1-η) + b) = (1-η)/(a*W + (1-η)*b).
    Casos:
    - CRRA puro (b=0): A(W) = (1-η)/(a*W) = γ/W (decrece con W).
    - CARA: η → -inf, A(W) → α (constante).
    """
    if params.is_log():
        return 1.0 / np.asarray(W)
    eta, a, b = params.eta, params.a, params.b
    return (1.0 - eta) / (a * np.asarray(W) + (1.0 - eta) * b)


# ────────────────────────────────────────────────────────────────────
# Política óptima HARA multi-activo (caso GBM puro, Vasicek opcional)
# ────────────────────────────────────────────────────────────────────

def pi_star_hara(
    mu: np.ndarray, Sigma: np.ndarray, r: float, params: HARAParams,
    W: float = 1.0, T_minus_t: float = 0.0,
) -> np.ndarray:
    """Política óptima HARA multi-activo bajo GBM puro.

    π* = (1/(1-η)) * Σ^{-1} * (μ - r·1) * (W - W_ref) / W
    con W_ref = b/a * exp(-r*(T-t)).

    Para b = 0 (CRRA puro): π* = (1/γ) Σ^{-1} (μ - r·1).
    Para b ≠ 0 (Stone-Geary): la fracción escala con (W - W_ref)/W.

    Parameters
    ----------
    mu : np.ndarray (n,)
        Vector de retornos esperados anualizados.
    Sigma : np.ndarray (n, n)
        Matriz de covarianzas anualizada.
    r : float
        Tasa libre anualizada.
    params : HARAParams
        Parámetros HARA.
    W : float, default 1.0
        Riqueza actual del agente. Solo relevante si b ≠ 0.
    T_minus_t : float, default 0.0
        Tiempo al horizonte (años). Solo relevante si b ≠ 0.

    Returns
    -------
    pi : np.ndarray (n,)
        Pesos óptimos en activos riesgosos. Residual 1-sum(π) en cash.
    """
    if params.is_log():
        # η = 0, γ = 1 → 1/(1-η) = 1
        coef = 1.0
    else:
        coef = 1.0 / (1.0 - params.eta)

    excess = mu - r
    Sigma_inv_excess = np.linalg.solve(Sigma, excess)
    pi_base = coef * Sigma_inv_excess

    if params.is_crra():
        # No subsistencia: política independiente de W
        return pi_base

    # Stone-Geary / HARA general: escalar por (W - W_ref)/W
    if T_minus_t <= 0:
        T_minus_t = 0.0
    W_ref = (params.b / params.a) * math.exp(-r * T_minus_t)
    if W <= W_ref:
        # Riqueza debajo del piso: política infactible / cero RV
        return np.zeros_like(mu)
    scaling = (W - W_ref) / W
    return pi_base * scaling


# ────────────────────────────────────────────────────────────────────
# Herramientas para barrido (Fase 2 del Cap 10)
# ────────────────────────────────────────────────────────────────────

def grid_hara_3d(
    eta_grid: np.ndarray, a_grid: np.ndarray, b_grid: np.ndarray,
) -> list[HARAParams]:
    """Genera lista de HARAParams sobre la grilla 3D."""
    out = []
    for eta in eta_grid:
        for a in a_grid:
            for b in b_grid:
                out.append(HARAParams(eta=float(eta), a=float(a), b=float(b)))
    return out


def gamma_from_hara(params: HARAParams) -> float:
    """Aversión relativa γ equivalente al CRRA cuando b=0; usa 1-η general."""
    return params.gamma()
