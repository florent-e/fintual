from pathlib import Path

import pytest

from portfolio_opt.adapters.csv_parser import parse_returns_csv
from portfolio_opt.application.optimize_portfolio import (
    OptimizePortfolio,
    OptimizePortfolioRequest,
)
from portfolio_opt.domain.errors import InfeasibleConstraintsError, ValidationError

FIXTURE = Path("tests/fixtures/returns_sample.csv")


def test_rejects_risk_level_out_of_range() -> None:
    use_case = OptimizePortfolio(parser=parse_returns_csv)
    with pytest.raises(ValidationError):
        use_case.execute(
            OptimizePortfolioRequest(FIXTURE.read_bytes(), risk_level=0.01, max_weight=0.2)
        )


def test_rejects_infeasible_max_weight_with_n_and_min() -> None:
    use_case = OptimizePortfolio(parser=parse_returns_csv)
    with pytest.raises(InfeasibleConstraintsError) as err:
        use_case.execute(
            OptimizePortfolioRequest(FIXTURE.read_bytes(), risk_level=1.0, max_weight=0.05)
        )
    msg = str(err.value)
    assert "N=12" in msg
    assert "0.083333" in msg
