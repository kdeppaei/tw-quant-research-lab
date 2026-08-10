from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from tw_quant_lab.streamlit_ui import filter_period, monthly_returns, period_metrics


def _daily_frame(periods: int = 65, scale: float = 1.0) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=periods)
    step = pd.Series(range(periods), dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "equity": 1 + scale * step / 100,
            "benchmark": 1 + step / 200,
            "drawdown": 0.0,
            "turnover": 0.1,
            "cost": 0.0003,
            "exposure": 0.9,
        }
    )


def _write_daily(path: Path, scale: float) -> None:
    frame = _daily_frame(scale=scale).rename(
        columns={"benchmark": "benchmark_equity", "cost": "transaction_cost"}
    )
    frame.drop(columns="drawdown").to_csv(path, index=False)


def test_period_filter_rebases_equity_and_recalculates_metrics() -> None:
    selected = filter_period(_daily_frame(), date(2024, 1, 15), date(2024, 2, 15))
    metrics = period_metrics(selected)
    assert selected["equity"].iloc[0] == 1.0
    assert selected["benchmark"].iloc[0] == 1.0
    assert metrics["total_return"] > metrics["benchmark_return"] > 0
    assert metrics["turnover"] == len(selected) * 0.1


def test_monthly_returns_builds_year_by_month_table() -> None:
    table = monthly_returns(_daily_frame())
    assert list(table.columns) == list(range(1, 13))
    assert 2024 in table.index
    assert table.notna().sum().sum() >= 2


def test_streamlit_app_loads_and_switches_strategy(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "real"
    source.mkdir()
    metrics = pd.DataFrame(
        [
            {"total_return": 0.4, "benchmark_total_return": 0.2},
            {"total_return": -0.1, "benchmark_total_return": 0.2},
        ],
        index=["momentum", "logistic"],
    )
    metrics.index.name = "strategy"
    metrics.to_csv(source / "strategy_metrics.csv")
    for name, scale in (("momentum", 1.0), ("logistic", -0.2)):
        (source / name).mkdir()
        _write_daily(source / name / "daily_results.csv", scale)
    (source / "run_manifest.json").write_text(
        json.dumps(
            {
                "data_start": "2024-01-02",
                "data_end": "2024-04-01",
                "symbols": ["0050.TW", "2330.TW"],
                "common_sessions": 65,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TW_QUANT_DASHBOARD_INPUT", str(source))

    cloud_entrypoint = Path(__file__).parents[1] / "streamlit_app.py"
    app = AppTest.from_file(cloud_entrypoint, default_timeout=15).run()
    assert not app.exception
    assert app.selectbox[0].value == "momentum"
    assert len(app.metric) == 9
    app.selectbox[0].select("logistic").run()
    assert not app.exception
    assert app.selectbox[0].value == "logistic"
    assert app.metric[0].value.startswith("-")
