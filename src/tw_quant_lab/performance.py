"""Columnar query helpers and deterministic source versioning for the dashboard."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa

_DATA_SUFFIXES = {".csv", ".json", ".parquet"}
_SAFE_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def source_fingerprint(input_dir: str | Path) -> tuple[tuple[str, int, int], ...]:
    """Return a cheap cache key that changes when dashboard artifacts change."""
    source = Path(input_dir).expanduser().resolve()
    if not source.exists():
        return (("__missing__", 0, 0),)
    files = (
        path
        for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in _DATA_SUFFIXES
    )
    return tuple(
        (path.relative_to(source).as_posix(), path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(files)
    )


def dataframe_to_arrow(frame: pd.DataFrame) -> pa.Table:
    """Convert a Pandas result once so Streamlit can use Arrow serialization directly."""
    return pa.Table.from_pandas(frame, preserve_index=False, safe=True)


def _quoted_identifier(column: str) -> str:
    if not _SAFE_IDENTIFIER.fullmatch(column):
        raise ValueError(f"Unsafe column identifier: {column!r}")
    return f'"{column}"'


def query_time_series_arrow(
    source_path: str | Path,
    start: date | datetime | str,
    end: date | datetime | str,
    columns: Sequence[str],
    *,
    date_column: str = "date",
) -> pa.Table:
    """Filter a CSV/Parquet time series in DuckDB and return an Arrow table.

    Values are bound parameters and identifiers are validated before being interpolated,
    keeping the helper suitable for user-selected date windows and column projections.
    """
    source = Path(source_path).expanduser().resolve(strict=True)
    suffix = source.suffix.lower()
    if suffix not in {".csv", ".parquet"}:
        raise ValueError("DuckDB time-series sources must be CSV or Parquet")
    if not columns:
        raise ValueError("At least one projected column is required")

    date_identifier = _quoted_identifier(date_column)
    projected = ", ".join(_quoted_identifier(column) for column in columns)
    reader = "read_parquet(?)" if suffix == ".parquet" else "read_csv_auto(?, header=true)"
    statement = (
        f"SELECT {projected} FROM {reader} "
        f"WHERE CAST({date_identifier} AS DATE) BETWEEN ? AND ? "
        f"ORDER BY {date_identifier}"
    )
    parameters: list[Any] = [str(source), str(start), str(end)]
    with duckdb.connect(database=":memory:") as connection:
        return connection.sql(statement, params=parameters).to_arrow_table()
