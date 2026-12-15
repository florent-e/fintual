"""Domain data models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CleanReturns:
    """Validated returns matrix ready for estimation."""

    returns: pd.DataFrame
    tickers: list[str]
    warnings: list[str] = field(default_factory=list)

    @property
    def n_assets(self) -> int:
        return len(self.tickers)

    @property
    def n_observations(self) -> int:
        return len(self.returns)


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Optimization output in domain form."""

    weights: FloatArray
    tickers: list[str]
    warnings: list[str] = field(default_factory=list)
