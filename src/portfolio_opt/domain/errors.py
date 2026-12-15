"""Domain errors for portfolio optimization."""


class PortfolioOptimizationError(Exception):
    """Base domain error."""


class ValidationError(PortfolioOptimizationError):
    """Input data is invalid."""


class InfeasibleConstraintsError(PortfolioOptimizationError):
    """Constraints cannot be satisfied."""


class InsufficientDataError(PortfolioOptimizationError):
    """Not enough valid data to optimize."""


class SolverFailureError(PortfolioOptimizationError):
    """Optimization solver failed or timed out."""
