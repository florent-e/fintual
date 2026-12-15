from pathlib import Path

from fastapi.testclient import TestClient

from portfolio_opt.adapters.http.app import create_app

FIXTURE = Path("tests/fixtures/returns_sample.csv")


def client() -> TestClient:
    return TestClient(create_app())


def post_sample(risk_level: str = "1.0", max_weight: str = "0.15") -> object:
    with FIXTURE.open("rb") as f:
        return client().post(
            "/optimize-portfolio",
            data={"risk_level": risk_level, "max_weight": max_weight},
            files={"file": ("returns.csv", f, "text/csv")},
        )


def test_health() -> None:
    response = client().get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_optimize_portfolio_sample_returns_valid_weights_and_warnings() -> None:
    response = post_sample()
    assert response.status_code == 200
    body = response.json()
    assert "optimal_portfolio" in body
    weights = body["optimal_portfolio"]
    assert list(weights.keys()) == [
        "SPY US Equity",
        "FTEC US Equity",
        "KOMP US Equity",
        "QQQM US Equity",
        "SOXX US Equity",
        "FLCH US Equity",
        "VUG US Equity",
        "IAUM US Equity",
        "FLIN US Equity",
        "XLY US Equity",
        "BIL US Equity",
        "CEMB US Equity",
    ]
    values = list(weights.values())
    assert abs(sum(values) - 1.0) <= 1e-6
    assert all(0.0 <= v <= 0.15 + 1e-9 for v in values)
    assert "warnings" in body
    assert any("2023-05-15" in w for w in body["warnings"])


def test_infeasible_max_weight_returns_422_with_n_and_min() -> None:
    response = post_sample(max_weight="0.05")
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "N=12" in detail
    assert "0.083333" in detail


def test_missing_file_returns_422_spanish() -> None:
    response = client().post(
        "/optimize-portfolio", data={"risk_level": "1.0", "max_weight": "0.15"}
    )
    assert response.status_code == 422
    assert "file" in response.json()["detail"].lower()


def test_missing_risk_level_returns_422_spanish() -> None:
    with FIXTURE.open("rb") as f:
        response = client().post(
            "/optimize-portfolio",
            data={"max_weight": "0.15"},
            files={"file": ("returns.csv", f, "text/csv")},
        )
    assert response.status_code == 422
    assert "risk_level" in response.json()["detail"]


def test_oversized_upload_returns_413() -> None:
    from portfolio_opt.settings import Settings

    small = TestClient(create_app(Settings(max_upload_bytes=100)))
    with FIXTURE.open("rb") as f:
        response = small.post(
            "/optimize-portfolio",
            data={"risk_level": "1.0", "max_weight": "0.15"},
            files={"file": ("returns.csv", f, "text/csv")},
        )
    assert response.status_code == 413
