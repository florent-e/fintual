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


def test_result_is_deterministic_for_same_input() -> None:
    content = FIXTURE.read_bytes()
    a = post_csv_bytes(content)
    b = post_csv_bytes(content)
    assert a.status_code == 200
    assert b.status_code == 200
    assert a.json() == b.json()


def test_formula_injection_ticker_name_rejected() -> None:
    bad = FIXTURE.read_bytes().replace(b"SPY US Equity", b"=HYPERLINK()", 1)
    response = post_csv_bytes(bad)
    assert response.status_code == 422
    assert "prefijo" in response.json()["detail"].lower()


def test_duplicate_dates_rejected() -> None:
    df = pd.read_csv(FIXTURE)
    dup = pd.concat([df.iloc[:1], df], ignore_index=True)
    response = post_csv_bytes(dup.to_csv(index=False).encode("utf-8"))
    assert response.status_code == 422
    assert "duplicadas" in response.json()["detail"].lower()


def test_too_few_rows_rejected() -> None:
    df = pd.read_csv(FIXTURE).head(11)
    response = post_csv_bytes(df.to_csv(index=False).encode("utf-8"))
    assert response.status_code == 422
    assert "observaciones" in response.json()["detail"].lower()


def test_non_numeric_value_returns_422_no_traceback() -> None:
    bad = FIXTURE.read_bytes().replace(b"0.0012163173652695036", b"oops", 1)
    response = post_csv_bytes(bad)
    assert response.status_code == 422
    body = response.json()
    assert "detail" in body
    assert "traceback" not in str(body).lower()
