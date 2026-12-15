from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from portfolio_opt.adapters.http.app import create_app

FIXTURE = Path("tests/fixtures/returns_sample.csv")


def client() -> TestClient:
    return TestClient(create_app())


def post_csv_bytes(content: bytes, risk_level: str = "1.0", max_weight: str = "0.15"):
    return client().post(
        "/optimize-portfolio",
        data={"risk_level": risk_level, "max_weight": max_weight},
        files={"file": ("returns.csv", content, "text/csv")},
    )


def test_rejects_percent_scale_values() -> None:
    df = pd.read_csv(FIXTURE)
    # convert decimals to percent-like values
    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce") * 100
    response = post_csv_bytes(df.to_csv(index=False).encode("utf-8"))
    assert response.status_code == 422
    assert "decimal" in response.json()["detail"].lower()


def test_rejects_abs_return_greater_than_one() -> None:
    df = pd.read_csv(FIXTURE)
    df.loc[1, "SPY US Equity"] = 1.5
    response = post_csv_bytes(df.to_csv(index=False).encode("utf-8"))
    assert response.status_code == 422
    assert "1.0" in response.json()["detail"]


def test_rejects_invalid_risk_level_range() -> None:
    response = post_csv_bytes(FIXTURE.read_bytes(), risk_level="0.01")
    assert response.status_code == 422
    assert "risk_level" in response.json()["detail"]


def test_rejects_nan_risk_level() -> None:
    response = post_csv_bytes(FIXTURE.read_bytes(), risk_level="nan")
    assert response.status_code == 422


def test_rejects_invalid_max_weight() -> None:
    response = post_csv_bytes(FIXTURE.read_bytes(), max_weight="0")
    assert response.status_code == 422
    assert "max_weight" in response.json()["detail"]


def test_rejects_empty_file() -> None:
    response = post_csv_bytes(b"")
    assert response.status_code == 422
    assert "vac" in response.json()["detail"].lower()


def test_rejects_bad_encoding() -> None:
    response = post_csv_bytes(b"\xff\xfehola")
    assert response.status_code == 422
    assert "codificaci" in response.json()["detail"].lower()


def test_rejects_unknown_format() -> None:
    response = post_csv_bytes(b"foo,bar\n1,2\n3,4\n")
    assert response.status_code == 422
    assert "formato" in response.json()["detail"].lower()


def test_method_not_allowed_returns_spanish() -> None:
    response = client().get("/optimize-portfolio")
    assert response.status_code == 405
    assert (
        "método" in response.json()["detail"].lower()
        or "metodo" in response.json()["detail"].lower()
    )


def test_not_found_returns_spanish() -> None:
    response = client().get("/nope")
    assert response.status_code == 404
    assert "no existe" in response.json()["detail"].lower()
