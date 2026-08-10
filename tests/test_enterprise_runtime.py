from __future__ import annotations

import time
from pathlib import Path
from threading import Event

import pandas as pd

from tw_quant_lab.async_jobs import JobManager, monte_carlo_terminal_statistics
from tw_quant_lab.performance import query_time_series_arrow, source_fingerprint
from tw_quant_lab.security import public_error_message


def test_source_fingerprint_changes_with_artifact(tmp_path: Path) -> None:
    artifact = tmp_path / "daily.csv"
    artifact.write_text("date,value\n2024-01-01,1\n", encoding="utf-8")
    original = source_fingerprint(tmp_path)
    artifact.write_text("date,value\n2024-01-01,10\n", encoding="utf-8")
    assert source_fingerprint(tmp_path) != original


def test_duckdb_query_returns_filtered_arrow_table(tmp_path: Path) -> None:
    source = tmp_path / "daily.parquet"
    pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5),
            "equity": [1.0, 1.1, 1.2, 1.3, 1.4],
            "private_column": [10, 20, 30, 40, 50],
        }
    ).to_parquet(source, index=False)

    table = query_time_series_arrow(
        source,
        "2024-01-02",
        "2024-01-04",
        ("date", "equity"),
    )

    assert table.column_names == ["date", "equity"]
    assert table.num_rows == 3


def test_duckdb_query_rejects_identifier_injection(tmp_path: Path) -> None:
    source = tmp_path / "daily.csv"
    source.write_text("date,equity\n2024-01-01,1\n", encoding="utf-8")
    try:
        query_time_series_arrow(source, "2024-01-01", "2024-01-02", ("equity; DROP",))
    except ValueError as error:
        assert "Unsafe column" in str(error)
    else:
        raise AssertionError("Unsafe identifier was accepted")


def test_background_manager_returns_without_blocking() -> None:
    manager = JobManager(max_workers=1)
    release = Event()

    def delayed_result() -> int:
        release.wait(timeout=2)
        return 42

    job_id = manager.submit(delayed_result)
    assert manager.snapshot(job_id).status == "running"
    release.set()
    snapshot = manager.snapshot(job_id)
    deadline = time.monotonic() + 2
    while snapshot.status == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
        snapshot = manager.snapshot(job_id)
    manager.shutdown()
    assert snapshot.status == "completed"
    assert snapshot.result == 42


def test_monte_carlo_is_deterministic_and_bounded() -> None:
    first = monte_carlo_terminal_statistics(1_000, 20, 0.08, 0.2, seed=7)
    second = monte_carlo_terminal_statistics(1_000, 20, 0.08, 0.2, seed=7)
    assert first == second
    assert 0 <= first["loss_probability"] <= 1
    assert first["p05_return"] < first["median_return"] < first["p95_return"]


def test_public_error_message_does_not_include_internal_details() -> None:
    message = public_error_message("abc123")
    assert "abc123" in message
    assert "database" not in message.lower()


def test_self_hosted_html_has_only_core_preloads_and_gated_telemetry() -> None:
    template = (
        Path(__file__).parents[1] / "deploy" / "web" / "index.html"
    ).read_text(encoding="utf-8")
    assert template.count('rel="modulepreload"') == 4
    assert "__STREAMLIT_APP_CONTEXT_JS__" in template
    assert "errorDetails" not in template
    assert "confirmationModal" not in template
    assert "window.ENABLE_TELEMETRY !== true" in template
    assert '<template id="telemetry-resource-hints">' in template
