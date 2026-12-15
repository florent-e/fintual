import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from portfolio_opt.domain.optimizer import optimize_mean_variance


@settings(max_examples=25, deadline=None)
@given(
    n_assets=st.integers(min_value=2, max_value=8),
    n_obs=st.integers(min_value=60, max_value=120),
    seed=st.integers(min_value=0, max_value=10_000),
    risk_level=st.floats(min_value=0.1, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_optimizer_properties_hold(n_assets: int, n_obs: int, seed: int, risk_level: float) -> None:
    rng = np.random.default_rng(seed)
    # generate returns
    raw = rng.normal(0, 0.01, size=(n_obs, n_assets))
    # make valid covariance/means from random data
    mu = raw.mean(axis=0) * 252
    cov = np.cov(raw, rowvar=False, ddof=1) * 252
    cov = (cov + cov.T) / 2
    # ensure PD
    eig = np.linalg.eigvalsh(cov)
    min_eig = float(np.min(eig))
    if min_eig <= 1e-8:
        cov = cov + np.eye(n_assets) * (abs(min_eig) + 1e-6)

    max_weight = max(1.0 / n_assets + 0.01, 0.2)
    max_weight = min(max_weight, 1.0)

    w = optimize_mean_variance(mu=mu, sigma=cov, risk_aversion=risk_level, max_weight=max_weight)

    assert w.shape == (n_assets,)
    assert np.all(np.isfinite(w))
    assert np.all(w >= -1e-9)
    assert np.all(w <= max_weight + 1e-9)
    assert abs(float(np.sum(w)) - 1.0) <= 1e-6

    w2 = optimize_mean_variance(mu=mu, sigma=cov, risk_aversion=risk_level, max_weight=max_weight)
    assert np.allclose(w, w2)
