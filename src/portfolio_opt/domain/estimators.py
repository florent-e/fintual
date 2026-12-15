"""Return and risk estimators (pure domain)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf

TRADING_DAYS_PER_YEAR: int = 252
DELTA: float = 0.5  # shrinkage of expected returns toward cross-sectional mean
MIN_EIGENVALUE: float = 1e-12

FloatArray = NDArray[np.float64]


def estimate_covariance(returns: pd.DataFrame) -> FloatArray:
    """Estimate annualized covariance with Ledoit-Wolf shrinkage.

    Args:
        returns: Daily simple returns (rows=observations, cols=assets).

    Returns:
        Annualized covariance matrix, shape (n_assets, n_assets).
    """
    values = returns.to_numpy(dtype=np.float64)
    estimator = LedoitWolf().fit(values)
    covariance = np.asarray(estimator.covariance_, dtype=np.float64) * TRADING_DAYS_PER_YEAR
    # numerical safety: enforce symmetry and strictly positive eigenvalues
    covariance = (covariance + covariance.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if np.any(eigenvalues <= MIN_EIGENVALUE):
        eigenvalues = np.clip(eigenvalues, MIN_EIGENVALUE, None)
        covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
        covariance = (covariance + covariance.T) / 2.0
    return np.asarray(covariance, dtype=np.float64)


def estimate_expected_returns(returns: pd.DataFrame, delta: float = DELTA) -> FloatArray:
    """Estimate annualized expected returns with cross-sectional shrinkage.

    mu_shrunk = (1 - delta) * mu_sample + delta * mean(mu_sample)

    Args:
        returns: Daily simple returns (rows=observations, cols=assets).
        delta: Shrinkage intensity toward the cross-sectional mean (0..1).

    Returns:
        Annualized expected return vector, shape (n_assets,).
    """
    if not 0.0 <= delta <= 1.0:
        raise ValueError("delta must be between 0 and 1")
    sample_mean_daily = returns.mean(axis=0).to_numpy(dtype=np.float64)
    sample_mean_annual = sample_mean_daily * TRADING_DAYS_PER_YEAR
    cross_sectional_mean = float(np.mean(sample_mean_annual))
    shrunk = (1.0 - delta) * sample_mean_annual + delta * cross_sectional_mean
    return np.asarray(shrunk, dtype=np.float64)
