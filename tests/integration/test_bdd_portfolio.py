"""BDD-style scenarios (Given/When/Then) for the portfolio optimization API."""

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from portfolio_opt.adapters.http.app import create_app

FIXTURE = Path("tests/fixtures/returns_sample.csv")


def client() -> TestClient:
    return TestClient(create_app())


def post_csv(content: bytes, *, risk_level: str = "1.0", max_weight: str = "0.15"):  # type: ignore[no-untyped-def]
    return client().post(
        "/optimize-portfolio",
        data={"risk_level": risk_level, "max_weight": max_weight},
        files={"file": ("returns.csv", content, "text/csv")},
    )


def test_given_sample_csv_when_optimize_then_returns_valid_portfolio() -> None:
    # Given the sample CSV, risk_level=1.0, max_weight=0.15
    content = FIXTURE.read_bytes()

    # When I POST /optimize-portfolio
    response = post_csv(content, risk_level="1.0", max_weight="0.15")

    # Then status is 200, weights sum to 1, each <= 0.15, and all 12 keys are valid original ticker names.
    assert response.status_code == 200
    body = response.json()
    weights = body["optimal_portfolio"]
    assert len(weights) == 12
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


def test_given_sample_csv_when_max_weight_infeasible_then_422_mentions_n_and_min() -> None:
    # Given the sample CSV and max_weight=0.05
    response = post_csv(FIXTURE.read_bytes(), risk_level="1.0", max_weight="0.05")

    # Then status is 422 and the message mentions 12 assets and 0.0833.
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "12" in detail
    assert "0.083333" in detail


def test_given_sample_csv_without_empty_first_row_then_result_identical() -> None:
    # Given the sample CSV with the first row removed (the empty row)
    original = FIXTURE.read_bytes()
    df = pd.read_csv(FIXTURE)
    without_empty = df.iloc[1:].to_csv(index=False).encode("utf-8")

    # When optimizing both
    res_original = post_csv(original)
    res_without_empty = post_csv(without_empty)

    # Then the result is identical (the empty row must not change the optimum)
    assert res_original.status_code == 200
    assert res_without_empty.status_code == 200
    body_original = res_original.json()
    body_without = res_without_empty.json()
    assert body_original["optimal_portfolio"] == body_without["optimal_portfolio"]
    # warnings may differ because the removed row warning is no longer present
    assert "warnings" not in body_without or all(
        "2023-05-15" not in w for w in body_without.get("warnings", [])
    )


def test_given_csv_with_text_value_then_422_without_stack_trace() -> None:
    # Given a CSV with a text value in one cell
    bad = FIXTURE.read_bytes().replace(b"0.0012163173652695036", b"oops", 1)
    response = post_csv(bad)

    # Then 422 without a stack trace.
    assert response.status_code == 422
    body = response.json()
    assert "detail" in body
    assert "Traceback" not in str(body)


def test_given_csv_with_formula_ticker_then_422() -> None:
    bad = FIXTURE.read_bytes().replace(b"SPY US Equity", b"=HYPERLINK(...)", 1)
    response = post_csv(bad)
    assert response.status_code == 422


def test_given_csv_with_duplicate_dates_then_422() -> None:
    df = pd.read_csv(FIXTURE)
    dup = pd.concat([df.iloc[:1], df], ignore_index=True)
    response = post_csv(dup.to_csv(index=False).encode("utf-8"))
    assert response.status_code == 422


def test_given_csv_too_large_then_413() -> None:
    from portfolio_opt.settings import Settings

    small = TestClient(create_app(Settings(max_upload_bytes=100)))
    with FIXTURE.open("rb") as f:
        response = small.post(
            "/optimize-portfolio",
            data={"risk_level": "1.0", "max_weight": "0.15"},
            files={"file": ("returns.csv", f, "text/csv")},
        )
    assert response.status_code == 413


def test_given_missing_file_field_then_422() -> None:
    response = client().post(
        "/optimize-portfolio", data={"risk_level": "1.0", "max_weight": "0.15"}
    )
    assert response.status_code == 422


def test_given_missing_risk_level_then_422() -> None:
    with FIXTURE.open("rb") as f:
        response = client().post(
            "/optimize-portfolio",
            data={"max_weight": "0.15"},
            files={"file": ("returns.csv", f, "text/csv")},
        )
    assert response.status_code == 422


def test_given_tiny_file_then_422_too_few_observations() -> None:
    df = pd.read_csv(FIXTURE).head(11)
    response = post_csv(df.to_csv(index=False).encode("utf-8"))
    assert response.status_code == 422
    assert "observaciones" in response.json()["detail"].lower()
