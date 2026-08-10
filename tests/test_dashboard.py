from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from tw_quant_lab.dashboard import build_dashboard, load_dashboard_payload


def _write_daily(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2024-01-02", periods=8)
    pd.DataFrame(
        {
            "date": dates,
            "equity": [1.0, 1.01, 1.02, 1.00, 1.04, 1.05, 1.03, 1.08],
            "daily_return": [0.0, 0.01, 0.0099, -0.0196, 0.04, 0.0096, -0.019, 0.0485],
            "benchmark_equity": [1.0, 1.0, 1.01, 1.02, 1.03, 1.04, 1.04, 1.05],
            "exposure": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "turnover": [0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
            "transaction_cost": [0.0, 0.002, 0.0, 0.0, 0.001, 0.0, 0.0, 0.0],
            "trade_count": [0, 2, 0, 0, 1, 0, 0, 0],
        }
    ).to_csv(path, index=False)


def _metrics() -> dict[str, float | int]:
    return {
        "total_return": 0.08,
        "benchmark_total_return": 0.05,
        "cagr": 0.12,
        "sharpe_ratio": 0.8,
        "maximum_drawdown": -0.0196,
        "turnover": 1.5,
        "transaction_cost": 0.003,
        "exposure": 0.875,
        "number_of_trades": 3,
    }


def test_single_strategy_dashboard_is_standalone(tmp_path: Path) -> None:
    source = tmp_path / "generated"
    _write_daily(source / "daily_results.csv")
    (source / "metrics.json").write_text(json.dumps(_metrics()), encoding="utf-8")
    output = build_dashboard(source, tmp_path / "dashboard" / "index.html", "Test Lab")
    html = output.read_text(encoding="utf-8")
    assert "Test Lab" in html
    assert "Synthetic offline engineering demo" in html
    assert '"total_return":0.08' in html
    assert "<script src=" not in html
    assert "<link rel=\"stylesheet\"" not in html
    assert output.stat().st_size > 10_000


def test_multi_strategy_payload_loads_all_strategy_directories(tmp_path: Path) -> None:
    source = tmp_path / "real"
    source.mkdir()
    metrics = pd.DataFrame([_metrics(), _metrics()], index=["momentum", "logistic"])
    metrics.index.name = "strategy"
    metrics.to_csv(source / "strategy_metrics.csv")
    _write_daily(source / "momentum" / "daily_results.csv")
    _write_daily(source / "logistic" / "daily_results.csv")
    payload = load_dashboard_payload(source)
    assert list(payload["strategies"]) == ["momentum", "logistic"]
    assert len(payload["strategies"]["momentum"]["daily"]) == 8
