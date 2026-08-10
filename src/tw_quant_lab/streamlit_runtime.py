"""Streamlit cache boundaries for data and long-lived process resources."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pyarrow as pa
import streamlit as st

from tw_quant_lab.async_jobs import JobManager
from tw_quant_lab.dashboard import load_dashboard_payload
from tw_quant_lab.performance import query_time_series_arrow, source_fingerprint

DATA_CACHE_TTL_SECONDS = 15 * 60


@st.cache_data(ttl=DATA_CACHE_TTL_SECONDS, max_entries=16, show_spinner=False)
def cached_dashboard_payload(
    input_dir: str,
    source_version: tuple[tuple[str, int, int], ...],
) -> dict[str, object]:
    """Cache trusted local research artifacts while retaining file-change invalidation."""
    del source_version
    return load_dashboard_payload(input_dir)


def load_dashboard_payload_for_ui(input_dir: str | Path) -> dict[str, object]:
    """Resolve the source and include file metadata in the Streamlit cache key."""
    source = Path(input_dir).expanduser().resolve()
    return cached_dashboard_payload(str(source), source_fingerprint(source))


@st.cache_data(ttl=5 * 60, max_entries=64, show_spinner=False)
def cached_time_series_arrow(
    source_path: str,
    start: str,
    end: str,
    columns: tuple[str, ...],
    source_mtime_ns: int,
) -> pa.Table:
    """Cache a predicate-pushed DuckDB query and its Arrow-native result."""
    del source_mtime_ns
    return query_time_series_arrow(source_path, start, end, columns)


def load_time_series_arrow_for_ui(
    source_path: str | Path,
    start: date | datetime | str,
    end: date | datetime | str,
    columns: tuple[str, ...],
) -> pa.Table:
    """Add source versioning to the cached DuckDB/Arrow query boundary."""
    source = Path(source_path).expanduser().resolve(strict=True)
    return cached_time_series_arrow(
        str(source),
        str(start),
        str(end),
        columns,
        source.stat().st_mtime_ns,
    )


@st.cache_resource
def get_background_job_manager(max_workers: int = 2) -> JobManager:
    """Create one thread-safe executor/registry per Streamlit process."""
    return JobManager(max_workers=max_workers)
