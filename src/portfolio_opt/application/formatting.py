"""Response formatting helpers."""

from __future__ import annotations

import numpy as np

from portfolio_opt.domain.models import OptimizationResult


def format_optimal_portfolio(result: OptimizationResult) -> dict[str, object]:
    """Format domain result to API JSON shape.

    Includes all cleaned tickers (including 0.0 weights) with exact original names.
    """
    rounded = np.round(result.weights.astype(np.float64), 6)
    residual = 1.0 - float(np.sum(rounded))
    if abs(residual) > 0:
        largest = int(np.argmax(result.weights))
        rounded[largest] = round(float(rounded[largest] + residual), 6)
        # if adjustment pushed negative due to edge case, re-normalize simply
        if rounded[largest] < 0:
            rounded = np.round(result.weights.astype(np.float64), 6)
            rounded[largest] = round(float(rounded[largest] + (1.0 - float(np.sum(rounded)))), 6)

    portfolio = {
        ticker: float(weight) for ticker, weight in zip(result.tickers, rounded, strict=True)
    }
    payload: dict[str, object] = {"optimal_portfolio": portfolio}
    if result.warnings:
        payload["warnings"] = result.warnings
    return payload
