"""Application use case: optimize portfolio from CSV returns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from portfolio_opt.domain.constants import DELTA, MAX_RISK_LEVEL, MIN_RISK_LEVEL
from portfolio_opt.domain.errors import InfeasibleConstraintsError, ValidationError
from portfolio_opt.domain.estimators import estimate_covariance, estimate_expected_returns
from portfolio_opt.domain.models import CleanReturns, OptimizationResult
from portfolio_opt.domain.optimizer import optimize_mean_variance


class ReturnsParser(Protocol):
    def __call__(self, content: bytes) -> CleanReturns: ...


class Optimizer(Protocol):
    def __call__(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        risk_aversion: float,
        max_weight: float,
    ) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class OptimizePortfolioRequest:
    csv_content: bytes
    risk_level: float
    max_weight: float


class OptimizePortfolio:
    """Orchestrates parse -> estimate -> optimize."""

    def __init__(
        self,
        parser: ReturnsParser,
        optimizer: Optimizer | None = None,
        delta: float = DELTA,
    ) -> None:
        self._parser = parser
        self._optimizer = optimizer or optimize_mean_variance
        self._delta = delta

    def execute(self, request: OptimizePortfolioRequest) -> OptimizationResult:
        risk_level = _validate_risk_level(request.risk_level)
        max_weight = _validate_max_weight(request.max_weight)

        clean = self._parser(request.csv_content)
        min_feasible = 1.0 / clean.n_assets
        if max_weight * clean.n_assets < 1.0 - 1e-12:
            raise InfeasibleConstraintsError(
                "La restricción max_weight es inviable para la cantidad de activos disponibles "
                f"(N={clean.n_assets}). El valor mínimo factible es {min_feasible:.6f}."
            )

        mu = estimate_expected_returns(clean.returns, delta=self._delta)
        sigma = estimate_covariance(clean.returns)
        weights = self._optimizer(
            mu=mu, sigma=sigma, risk_aversion=risk_level, max_weight=max_weight
        )

        return OptimizationResult(weights=weights, tickers=clean.tickers, warnings=clean.warnings)


def _validate_risk_level(value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
        raise ValidationError("El parámetro risk_level debe ser un número finito.")
    risk = float(value)
    if risk < MIN_RISK_LEVEL or risk > MAX_RISK_LEVEL:
        raise ValidationError(
            f"El parámetro risk_level debe estar entre {MIN_RISK_LEVEL:g} y {MAX_RISK_LEVEL:g}."
        )
    return risk


def _validate_max_weight(value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
        raise ValidationError("El parámetro max_weight debe ser un número finito.")
    max_weight = float(value)
    if not 0.0 < max_weight <= 1.0:
        raise ValidationError("El parámetro max_weight debe estar en el rango (0, 1].")
    return max_weight
