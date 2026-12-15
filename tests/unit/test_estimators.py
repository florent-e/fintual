import numpy as np
import pandas as pd

from portfolio_opt.domain.estimators import (
    DELTA,
    TRADING_DAYS_PER_YEAR,
    estimate_covariance,
    estimate_expected_returns,
)


def test_estimate_covariance_is_annualized_symmetric_positive_definite() -> None:
    rng = np.random.default_rng(42)
    returns = pd.DataFrame(rng.normal(0, 0.01, size=(300, 3)), columns=["A", "B", "C"])

    cov = estimate_covariance(returns)

    assert cov.shape == (3, 3)
    assert np.allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    # annualization scales daily covariance by 252
    daily = np.cov(returns.to_numpy(), rowvar=False, ddof=1)
    assert np.allclose(np.diag(cov) / np.diag(daily), TRADING_DAYS_PER_YEAR, rtol=0.2)


def test_estimate_expected_returns_shrinks_toward_cross_sectional_mean() -> None:
    # A has much higher sample mean than B; shrinking should pull them together.
    returns = pd.DataFrame(
        {
            "A": [0.01] * 100,
            "B": [0.0] * 100,
        }
    )

    mu = estimate_expected_returns(returns, delta=DELTA)
    sample = returns.mean().to_numpy() * TRADING_DAYS_PER_YEAR
    cross = float(np.mean(sample))
    expected = (1 - DELTA) * sample + DELTA * cross

    assert np.allclose(mu, expected)
    # shrunk mean of A is below sample, B above sample
    assert mu[0] < sample[0]
    assert mu[1] > sample[1]
    assert np.isclose(float(np.mean(mu)), cross)
