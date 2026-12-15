import numpy as np
import pytest

from portfolio_opt.domain.errors import InfeasibleConstraintsError, ValidationError
from portfolio_opt.domain.optimizer import optimize_mean_variance


def test_high_risk_aversion_prefers_lower_volatility_asset() -> None:
    # Asset A lower vol, B higher vol, equal expected return.
    mu = np.array([0.10, 0.10], dtype=np.float64)
    sigma = np.array([[0.04, 0.0], [0.0, 0.09]], dtype=np.float64)  # vols 20%, 30%

    weights = optimize_mean_variance(mu=mu, sigma=sigma, risk_aversion=100.0, max_weight=1.0)

    assert weights.shape == (2,)
    assert np.isclose(weights.sum(), 1.0)
    assert weights[0] > weights[1]
    assert weights[0] > 0.65


def test_low_risk_aversion_concentrates_in_highest_return_up_to_cap() -> None:
    mu = np.array([0.20, 0.05, 0.01], dtype=np.float64)
    sigma = np.array(
        [[0.04, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.04]],
        dtype=np.float64,
    )

    weights = optimize_mean_variance(mu=mu, sigma=sigma, risk_aversion=0.1, max_weight=0.6)

    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= -1e-9)
    assert np.all(weights <= 0.6 + 1e-9)
    assert weights[0] == pytest.approx(0.6, abs=1e-4)
    assert weights[1] >= weights[2]


def test_equal_weight_when_max_weight_is_inverse_n() -> None:
    mu = np.array([0.10, 0.20, 0.15], dtype=np.float64)
    sigma = np.eye(3, dtype=np.float64) * 0.04

    weights = optimize_mean_variance(mu=mu, sigma=sigma, risk_aversion=5.0, max_weight=1 / 3)

    assert np.allclose(weights, np.array([1 / 3, 1 / 3, 1 / 3]), atol=1e-6)


def test_infeasible_when_max_weight_too_small() -> None:
    mu = np.array([0.1, 0.1, 0.1], dtype=np.float64)
    sigma = np.eye(3, dtype=np.float64) * 0.04

    with pytest.raises(InfeasibleConstraintsError) as err:
        optimize_mean_variance(mu=mu, sigma=sigma, risk_aversion=1.0, max_weight=0.2)

    assert "0.333333" in str(err.value) or "0.3334" in str(err.value)


def test_rejects_invalid_shapes_or_parameters() -> None:
    mu = np.array([0.1, 0.1], dtype=np.float64)
    sigma = np.eye(3, dtype=np.float64)

    with pytest.raises(ValidationError):
        optimize_mean_variance(mu=mu, sigma=sigma, risk_aversion=1.0, max_weight=0.5)
