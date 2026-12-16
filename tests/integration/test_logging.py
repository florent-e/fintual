import json
from pathlib import Path

from fastapi.testclient import TestClient

from portfolio_opt.adapters.http.app import create_app

FIXTURE = Path("tests/fixtures/returns_sample.csv")


def _json_lines(text: str) -> list[dict[str, object]]:
    lines: list[dict[str, object]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return lines


def test_optimize_request_logs_parameters_without_file_contents(capsys) -> None:
    client = TestClient(create_app())

    with FIXTURE.open("rb") as f:
        response = client.post(
            "/optimize-portfolio",
            data={"risk_level": "1.0", "max_weight": "0.15"},
            files={"file": ("returns.csv", f, "text/csv")},
        )

    assert response.status_code == 200
    captured = capsys.readouterr()
    records = _json_lines(captured.out + "\n" + captured.err)

    received = next(r for r in records if r.get("event") == "optimize_portfolio_request_received")
    assert received["risk_level"] == 1.0
    assert received["max_weight"] == 0.15
    assert received["upload_filename_present"] is True
    assert "request_id" in received
    # never log file contents / tickers
    assert "SPY US Equity" not in json.dumps(records, ensure_ascii=False)

    completed = next(r for r in records if r.get("event") == "optimize_portfolio_request_completed")
    assert completed["assets_count"] == 12
    assert completed["warnings_count"] >= 1
    assert completed["risk_level"] == 1.0
    assert completed["max_weight"] == 0.15


def test_error_is_logged(capsys) -> None:
    client = TestClient(create_app())

    with FIXTURE.open("rb") as f:
        response = client.post(
            "/optimize-portfolio",
            data={"risk_level": "1.0", "max_weight": "0.05"},  # infeasible
            files={"file": ("returns.csv", f, "text/csv")},
        )

    assert response.status_code == 422
    captured = capsys.readouterr()
    records = _json_lines(captured.out + "\n" + captured.err)
    errors = [r for r in records if r.get("event") == "http_error"]
    assert errors
    err = errors[-1]
    assert err["error_code"] == "infeasible_constraints"
    assert err["status_code"] == 422
    assert err["path"] == "/optimize-portfolio"
