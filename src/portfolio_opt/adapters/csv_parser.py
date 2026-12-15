"""CSV parsing and validation for portfolio returns (adapter)."""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_opt.domain.constants import (
    MAX_ABS_RETURN,
    MAX_ASSETS_DEFAULT,
    MAX_MISSING_RATIO_DEFAULT,
    MAX_ROWS_DEFAULT,
    MEDIAN_ABS_RETURN_DECIMAL_LIMIT,
    MIN_ASSETS,
    MIN_OBSERVATIONS,
)
from portfolio_opt.domain.errors import InsufficientDataError, ValidationError
from portfolio_opt.domain.models import CleanReturns

DATE_ALIASES = {"date", "fecha", "dates", "index"}
TICKER_NAME_PATTERN = re.compile(r"^[A-Za-z0-9 ._/\-]{1,40}$")
FORBIDDEN_TICKER_PREFIXES = ("=", "+", "-", "@")


@dataclass(frozen=True, slots=True)
class ParserLimits:
    max_rows: int = MAX_ROWS_DEFAULT
    max_assets: int = MAX_ASSETS_DEFAULT
    max_missing_ratio: float = MAX_MISSING_RATIO_DEFAULT
    min_observations: int = MIN_OBSERVATIONS
    min_assets: int = MIN_ASSETS


def parse_returns_csv(content: bytes, limits: ParserLimits | None = None) -> CleanReturns:
    """Parse and validate a CSV of returns into a clean returns matrix."""
    limits = limits or ParserLimits()
    text = _decode_content(content)
    frame = _read_csv(text)
    frame = _normalize_format(frame)
    frame = _validate_and_clean_dates(frame)

    if len(frame) > limits.max_rows:
        raise ValidationError(f"El archivo excede el máximo permitido de {limits.max_rows} filas.")

    warnings: list[str] = []
    frame, row_warnings = _drop_all_empty_rows(frame)
    warnings.extend(row_warnings)

    _validate_ticker_names(list(frame.columns))

    if len(frame.columns) > limits.max_assets:
        raise ValidationError(
            f"El archivo excede el máximo permitido de {limits.max_assets} activos."
        )

    numeric = _coerce_numeric(frame)
    _validate_return_values(numeric)

    numeric, missing_warnings = _handle_missing_values(numeric, limits.max_missing_ratio)
    warnings.extend(missing_warnings)

    numeric, constant_warnings = _drop_constant_columns(numeric)
    warnings.extend(constant_warnings)

    if numeric.shape[1] < limits.min_assets:
        raise InsufficientDataError(
            f"Se requieren al menos {limits.min_assets} activos válidos después de la limpieza."
        )
    if numeric.shape[0] < limits.min_observations:
        raise InsufficientDataError(
            "Se requieren al menos "
            f"{limits.min_observations} observaciones válidas después de la limpieza."
        )

    tickers = [str(col) for col in numeric.columns]
    _validate_ticker_names(tickers)
    return CleanReturns(returns=numeric, tickers=tickers, warnings=warnings)


def _decode_content(content: bytes) -> str:
    if not content:
        raise ValidationError("El archivo CSV está vacío.")
    # tolerate UTF-8 BOM; reject clearly invalid encodings
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationError("La codificación del archivo no es válida. Usa UTF-8.") from exc


def _read_csv(text: str) -> pd.DataFrame:
    try:
        frame = pd.read_csv(io.StringIO(text), sep=",", dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValidationError("El archivo CSV está vacío.") from exc
    except pd.errors.ParserError as exc:
        raise ValidationError("El archivo CSV tiene un formato inválido.") from exc
    if frame.empty and len(frame.columns) == 0:
        raise ValidationError("El archivo CSV está vacío.")
    return frame


def _normalize_format(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [str(col) for col in frame.columns]
    if not columns:
        raise ValidationError("El archivo CSV no contiene columnas.")

    normalized = [col.strip() for col in columns]
    lower = [col.lower() for col in normalized]
    first = lower[0]

    # Long format: date,ticker,return (any order)
    if {"date", "ticker", "return"}.issubset(set(lower)) or {
        "fecha",
        "ticker",
        "return",
    }.issubset(set(lower)):
        return _pivot_long_format(frame, normalized)

    # Wide format: first column is date index (blank or date-like)
    if first == "" or first in DATE_ALIASES or first.startswith("unnamed"):
        out = frame.copy()
        out.columns = normalized
        date_col = normalized[0]
        renamed = {date_col: "__date__"}
        out = out.rename(columns=renamed)
        return out

    # Heuristic: if first column looks like dates, accept as wide.
    sample = frame.iloc[: min(10, len(frame)), 0].astype(str).str.strip()
    if sample.map(_looks_like_iso_date).all() and len(sample) > 0:
        out = frame.copy()
        out.columns = normalized
        out = out.rename(columns={normalized[0]: "__date__"})
        return out

    raise ValidationError(
        "Formato de CSV no reconocido. Usa formato ancho (fecha + columnas por ticker) "
        "o formato largo (date,ticker,return)."
    )


def _pivot_long_format(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    lower_map = {col.lower(): col for col in columns}
    date_key = "date" if "date" in lower_map else "fecha"
    if date_key not in lower_map or "ticker" not in lower_map or "return" not in lower_map:
        raise ValidationError("El formato largo debe incluir columnas date, ticker y return.")
    renamed = frame.copy()
    renamed.columns = columns
    renamed = renamed.rename(
        columns={
            lower_map[date_key]: "__date__",
            lower_map["ticker"]: "__ticker__",
            lower_map["return"]: "__value__",
        }
    )
    pivot = renamed.pivot_table(
        index="__date__",
        columns="__ticker__",
        values="__value__",
        aggfunc="first",
    )
    pivot = pivot.reset_index()
    pivot.columns = [str(c) for c in pivot.columns]
    return pivot


def _looks_like_iso_date(value: str) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value))


def _validate_and_clean_dates(frame: pd.DataFrame) -> pd.DataFrame:
    if "__date__" not in frame.columns:
        raise ValidationError("No se encontró la columna de fechas en el CSV.")

    out = frame.copy()
    raw_dates = out["__date__"].astype(str).str.strip()
    if (raw_dates == "").any():
        bad = int(raw_dates[raw_dates == ""].index[0]) + 2
        raise ValidationError(f"La columna de fechas contiene un valor vacío en la fila {bad}.")

    parsed = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    if parsed.isna().any():
        bad_idx = int(np.where(parsed.isna())[0][0]) + 2
        raise ValidationError(
            f"La fecha en la fila {bad_idx} no tiene el formato válido YYYY-MM-DD."
        )

    out["__date__"] = parsed.dt.date.astype(str)
    duplicates = out["__date__"].duplicated(keep=False)
    if duplicates.any():
        dup_value = str(out.loc[duplicates, "__date__"].iloc[0])
        raise ValidationError(f"El archivo contiene fechas duplicadas: {dup_value}.")

    out = out.sort_values("__date__").set_index("__date__")
    out.index.name = "date"
    return out


def _drop_all_empty_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    data = frame.copy()
    # treat empty strings as missing for row-emptiness check
    as_text = data.astype(str).apply(lambda col: col.str.strip())
    empty_rows = as_text.eq("").all(axis=1)
    warnings: list[str] = []
    if empty_rows.any():
        for date_value in data.index[empty_rows]:
            warnings.append(f"Se eliminó 1 fila sin datos ({date_value}).")
        data = data.loc[~empty_rows]
    if data.empty:
        raise InsufficientDataError("El archivo no contiene filas de datos válidas.")
    return data, warnings


def _validate_ticker_names(tickers: list[str]) -> None:
    if not tickers:
        raise ValidationError("El archivo no contiene columnas de activos.")
    seen: set[str] = set()
    for ticker in tickers:
        name = str(ticker)
        if name.strip() == "" or name.lower() == "nan":
            raise ValidationError("El archivo contiene un nombre de activo vacío.")
        if name.startswith(FORBIDDEN_TICKER_PREFIXES):
            raise ValidationError(
                "El archivo contiene un nombre de activo con un prefijo no permitido."
            )
        if not TICKER_NAME_PATTERN.fullmatch(name):
            raise ValidationError(
                "El archivo contiene un nombre de activo con caracteres no permitidos."
            )
        if name in seen:
            raise ValidationError(f"El archivo contiene tickers duplicados: {name}.")
        seen.add(name)


def _coerce_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.columns = [str(c) for c in out.columns]
    for column in out.columns:
        series = out[column].astype(str).str.strip()
        missing_tokens = ["", "nan", "NaN", "NULL", "null"]
        series = series.mask(series.isin(missing_tokens))
        numeric = pd.to_numeric(series, errors="coerce")
        # values that were non-empty but became NaN are invalid non-numeric tokens
        bad_mask = series.notna() & numeric.isna()
        if bad_mask.any():
            row_idx = int(np.where(bad_mask.to_numpy())[0][0])
            row_label = str(out.index[row_idx])
            raise ValidationError(
                "El archivo contiene un valor no numérico en la fila con fecha "
                f"{row_label}, columna '{column}'."
            )
        out[column] = numeric
    return out.astype(np.float64)


def _validate_return_values(frame: pd.DataFrame) -> None:
    values = frame.to_numpy(dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise InsufficientDataError("El archivo no contiene valores numéricos válidos.")
    median_abs = float(np.median(np.abs(finite)))
    if not math.isfinite(median_abs):
        raise ValidationError("El archivo contiene valores de retorno no válidos.")
    if median_abs > MEDIAN_ABS_RETURN_DECIMAL_LIMIT:
        raise ValidationError(
            "Los valores parecen no estar en formato decimal (por ejemplo 0.01 = 1%). "
            "Revisa la escala de los retornos."
        )
    if np.any(np.abs(finite) > MAX_ABS_RETURN):
        raise ValidationError(
            "El archivo contiene retornos con valor absoluto mayor a 1.0, "
            "lo que sugiere datos corruptos."
        )


def _handle_missing_values(
    frame: pd.DataFrame, max_missing_ratio: float
) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    out = frame.copy()

    missing_ratio = out.isna().mean(axis=0)
    to_drop = [str(col) for col, ratio in missing_ratio.items() if float(ratio) > max_missing_ratio]
    if to_drop:
        out = out.drop(columns=to_drop)
        for col in to_drop:
            warnings.append(
                "Se excluyó el activo "
                f"'{col}' porque supera el máximo permitido de datos faltantes."
            )

    if out.shape[1] == 0:
        raise InsufficientDataError(
            "No quedan activos válidos después de la limpieza de datos faltantes."
        )

    remaining_missing = out.isna().any(axis=1)
    if remaining_missing.any():
        missing_dates = [str(idx) for idx in out.index[remaining_missing]]
        # Spec (default combo) says any remaining NaN => 422
        preview = ", ".join(missing_dates[:3])
        raise ValidationError(
            f"El archivo contiene datos faltantes en filas no vacías. Revisa las fechas: {preview}."
        )

    return out, warnings


def _drop_constant_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    nunique = frame.nunique(dropna=False)
    constant = [str(col) for col, count in nunique.items() if int(count) <= 1]
    if constant:
        out = frame.drop(columns=constant)
        for col in constant:
            warnings.append(f"Se excluyó el activo '{col}' porque no presenta variación.")
        return out, warnings
    return frame, warnings
