from pathlib import Path

import pandas as pd
import pytest

from portfolio_opt.adapters.csv_parser import parse_returns_csv
from portfolio_opt.domain.errors import InsufficientDataError, ValidationError

FIXTURE = Path("tests/fixtures/returns_sample.csv")


def load_sample() -> bytes:
    return FIXTURE.read_bytes()


def test_parse_sample_drops_single_all_empty_row_and_keeps_12_tickers() -> None:
    result = parse_returns_csv(load_sample())

    assert result.tickers == [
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
    assert result.n_assets == 12
    assert result.n_observations == 501
    assert "2023-05-15" not in result.returns.index.astype(str).tolist()
    assert any("2023-05-15" in w for w in result.warnings)


def test_rejects_non_numeric_value_with_location_and_no_stack_trace_content() -> None:
    bad = load_sample().replace(b"0.0012163173652695036", b"oops", 1)
    with pytest.raises(ValidationError) as err:
        parse_returns_csv(bad)
    msg = str(err.value)
    assert "no numérico" in msg.lower() or "no numerico" in msg.lower()
    assert "fila" in msg.lower()


def test_rejects_formula_ticker_name() -> None:
    bad = load_sample().replace(b"SPY US Equity", b"=HYPERLINK()", 1)
    with pytest.raises(ValidationError) as err:
        parse_returns_csv(bad)
    assert "prefijo no permitido" in str(err.value).lower()


def test_rejects_duplicate_dates() -> None:
    df = pd.read_csv(FIXTURE)
    dup = pd.concat([df.iloc[:1], df], ignore_index=True)
    with pytest.raises(ValidationError) as err:
        parse_returns_csv(dup.to_csv(index=False).encode("utf-8"))
    assert "duplicadas" in str(err.value).lower()


def test_rejects_too_few_observations() -> None:
    df = pd.read_csv(FIXTURE).head(11)  # 10 data rows max-ish
    with pytest.raises(InsufficientDataError) as err:
        parse_returns_csv(df.to_csv(index=False).encode("utf-8"))
    assert "observaciones" in str(err.value).lower()


def test_rejects_non_utf8() -> None:
    with pytest.raises(ValidationError) as err:
        parse_returns_csv(b"\xff\xfe\x00\x00")
    assert "codificaci" in str(err.value).lower()


def test_rejects_unknown_format() -> None:
    csv = b"foo,bar\n1,2\n3,4\n"
    with pytest.raises(ValidationError) as err:
        parse_returns_csv(csv)
    assert "formato" in str(err.value).lower()


def test_rejects_remaining_nan_rows() -> None:
    df = pd.read_csv(FIXTURE)
    # make a single cell missing (not full row)
    df["SPY US Equity"] = df["SPY US Equity"].astype(object)
    df.loc[5, "SPY US Equity"] = ""
    with pytest.raises(ValidationError) as err:
        parse_returns_csv(df.to_csv(index=False).encode("utf-8"))
    assert "faltantes" in str(err.value).lower()
