"""Mean-variance optimizer (pure domain, cvxpy isolated here)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from portfolio_opt.domain.errors import (
    InfeasibleConstraintsError,
    SolverFailureError,
    ValidationError,
)

FloatArray = NDArray[np.float64]

SOLVER_TIMEOUT_SECONDS: float = 5.0
WEIGHT_CLIP_TOLERANCE: float = 1e-8
WEIGHT_ZERO_TOLERANCE: float = 1e-6
WEIGHT_SUM_TOLERANCE: float = 1e-9
OPTIMAL_STATUSES = {"optimal", "optimal_inaccurate"}


def optimize_mean_variance(
    mu: FloatArray,
    sigma: FloatArray,
    risk_aversion: float,
    max_weight: float,
    solver_timeout_seconds: float = SOLVER_TIMEOUT_SECONDS,
) -> FloatArray:
    """Solve long-only mean-variance allocation.

    maximize    mu' w - (lambda / 2) * w' Sigma w
    subject to  sum(w) = 1, 0 <= w_i <= max_weight
    """
    mu_vec = np.asarray(mu, dtype=np.float64).reshape(-1)
    sigma_mat = np.asarray(sigma, dtype=np.float64)
    n_assets = mu_vec.size

    _validate_inputs(mu_vec, sigma_mat, risk_aversion, max_weight, n_assets)

    min_feasible = 1.0 / n_assets
    if max_weight * n_assets < 1.0 - 1e-12:
        raise InfeasibleConstraintsError(
            "La restricción max_weight es inviable para la cantidad de activos disponibles "
            f"(N={n_assets}). El valor mínimo factible es {min_feasible:.6f}."
        )

    if n_assets == 1:
        return np.array([1.0], dtype=np.float64)

    # Fast path: only feasible allocation is equal weights.
    if abs(max_weight - min_feasible) <= 1e-12:
        return np.full(n_assets, min_feasible, dtype=np.float64)

    import cvxpy as cp  # isolated to this module

    weights = cp.Variable(n_assets)
    risk_term = cp.quad_form(weights, sigma_mat)
    objective = cp.Maximize(mu_vec @ weights - (risk_aversion / 2.0) * risk_term)
    constraints = [cp.sum(weights) == 1.0, weights >= 0.0, weights <= max_weight]
    problem = cp.Problem(objective, constraints)

    last_error: Exception | None = None
    for solver_name, options in (
        (cp.OSQP, {"eps_abs": 1e-8, "eps_rel": 1e-8, "max_iter": 20000, "polishing": True}),
        (cp.CLARABEL, {"time_limit": solver_timeout_seconds}),
    ):
        try:
            problem.solve(solver=solver_name, verbose=False, **options)
            status = str(problem.status)
            if status in OPTIMAL_STATUSES and weights.value is not None:
                result = np.asarray(weights.value, dtype=np.float64).reshape(-1)
                return _post_process_weights(result, max_weight=max_weight)
        except (cp.SolverError, Exception) as exc:  # noqa: BLE001
            last_error = exc
            continue

    if last_error is not None:
        raise SolverFailureError(
            "No se pudo resolver la optimización del portafolio."
        ) from last_error
    raise SolverFailureError("No se pudo encontrar una solución óptima para el portafolio.")


def _validate_inputs(
    mu: FloatArray,
    sigma: FloatArray,
    risk_aversion: float,
    max_weight: float,
    n_assets: int,
) -> None:
    if n_assets < 1:
        raise ValidationError("Se requiere al menos un activo para optimizar.")
    if sigma.shape != (n_assets, n_assets):
        raise ValidationError("La matriz de covarianza no coincide con la cantidad de activos.")
    if not np.isfinite(risk_aversion) or risk_aversion <= 0:
        raise ValidationError("El parámetro risk_level debe ser un número finito mayor que 0.")
    if not np.isfinite(max_weight) or not 0 < max_weight <= 1:
        raise ValidationError("El parámetro max_weight debe estar en el rango (0, 1].")
    if not np.all(np.isfinite(mu)):
        raise ValidationError("Los retornos esperados contienen valores no finitos.")
    if not np.all(np.isfinite(sigma)):
        raise ValidationError("La matriz de covarianza contiene valores no finitos.")
    if not np.allclose(sigma, sigma.T, atol=1e-10):
        raise ValidationError("La matriz de covarianza debe ser simétrica.")


def _post_process_weights(weights: FloatArray, max_weight: float) -> FloatArray:
    cleaned = np.where(weights < -WEIGHT_CLIP_TOLERANCE, weights, np.maximum(weights, 0.0))
    cleaned = np.where(np.abs(cleaned) < WEIGHT_ZERO_TOLERANCE, 0.0, cleaned)
    cleaned = np.clip(cleaned, 0.0, max_weight)

    total = float(np.sum(cleaned))
    if not np.isfinite(total) or total <= 0:
        raise SolverFailureError("La optimización produjo pesos inválidos.")

    cleaned = cleaned / total
    cleaned = np.clip(cleaned, 0.0, max_weight)
    total = float(np.sum(cleaned))
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        cleaned = cleaned / total

    # final exactness nudge within tolerance
    residual = 1.0 - float(np.sum(cleaned))
    if abs(residual) > 0:
        idx = int(np.argmax(cleaned))
        cleaned[idx] = min(max_weight, max(cleaned[idx] + residual, 0.0))
        # if capping blocked the nudge, distribute over free capacity
        residual = 1.0 - float(np.sum(cleaned))
        if abs(residual) > WEIGHT_SUM_TOLERANCE:
            free = np.where(cleaned < max_weight - 1e-12)[0]
            if free.size == 0:
                raise SolverFailureError("No se pudo normalizar la solución del portafolio.")
            cleaned[int(free[0])] += residual

    if not np.isclose(np.sum(cleaned), 1.0, atol=1e-8):
        raise SolverFailureError("No se pudo normalizar la solución del portafolio.")
    if np.any(cleaned < -1e-9) or np.any(cleaned > max_weight + 1e-9):
        raise SolverFailureError("La optimización produjo pesos fuera de los límites.")

    return np.asarray(cleaned, dtype=np.float64)
