"""Build a self-contained static research dashboard from generated experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from tw_quant_lab.metrics import drawdown_series


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _load_daily(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    daily = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    required = {
        "date",
        "equity",
        "benchmark_equity",
        "turnover",
        "transaction_cost",
        "exposure",
    }
    missing = required - set(daily.columns)
    if missing:
        raise ValueError(f"Missing dashboard daily columns in {path}: {sorted(missing)}")
    daily["drawdown"] = drawdown_series(daily["equity"])
    records = []
    for row in daily.itertuples(index=False):
        records.append(
            {
                "date": row.date.strftime("%Y-%m-%d"),
                "equity": _json_value(row.equity),
                "benchmark": _json_value(row.benchmark_equity),
                "drawdown": _json_value(row.drawdown),
                "turnover": _json_value(row.turnover),
                "cost": _json_value(row.transaction_cost),
                "exposure": _json_value(row.exposure),
            }
        )
    monthly = daily.set_index("date")["equity"].resample("ME").last().pct_change().dropna()
    monthly_records = [
        {"year": int(date.year), "month": int(date.month), "return": float(value)}
        for date, value in monthly.items()
    ]
    return records, monthly_records


def _load_metrics(path: Path) -> dict[str, Any]:
    return {
        key: _json_value(value)
        for key, value in json.loads(path.read_text(encoding="utf-8")).items()
    }


def load_dashboard_payload(input_dir: str | Path) -> dict[str, Any]:
    """Load either a single-strategy smoke output or a multi-strategy real-data output."""
    source = Path(input_dir)
    if not source.exists():
        raise FileNotFoundError(f"Dashboard input directory does not exist: {source}")
    strategy_metrics = source / "strategy_metrics.csv"
    strategies: dict[str, dict[str, Any]] = {}
    metadata: dict[str, Any] = {"source": str(source.as_posix())}

    if strategy_metrics.exists():
        metric_table = pd.read_csv(strategy_metrics, index_col=0)
        for name, metric_row in metric_table.iterrows():
            daily_path = source / str(name) / "daily_results.csv"
            daily, monthly = _load_daily(daily_path)
            strategies[str(name)] = {
                "metrics": {key: _json_value(value) for key, value in metric_row.items()},
                "daily": daily,
                "monthly": monthly,
            }
        manifest_path = source / "run_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metadata.update(
                {
                    "kind": "Real-data walk-forward research",
                    "data_start": manifest.get("data_start"),
                    "data_end": manifest.get("data_end"),
                    "evaluation_start": manifest.get("evaluation_start"),
                    "symbol_count": len(manifest.get("symbols", [])),
                    "session_count": manifest.get("common_sessions"),
                }
            )
    else:
        daily_path = source / "daily_results.csv"
        metrics_path = source / "metrics.json"
        if not daily_path.exists() or not metrics_path.exists():
            raise FileNotFoundError(
                "Dashboard input needs metrics.json + daily_results.csv or strategy_metrics.csv"
            )
        daily, monthly = _load_daily(daily_path)
        strategies["momentum"] = {
            "metrics": _load_metrics(metrics_path),
            "daily": daily,
            "monthly": monthly,
        }
        metadata.update(
            {
                "kind": "Synthetic offline engineering demo",
                "data_start": daily[0]["date"],
                "data_end": daily[-1]["date"],
                "evaluation_start": daily[0]["date"],
                "symbol_count": 9,
                "session_count": len(daily),
            }
        )
    if not strategies:
        raise ValueError("No dashboard strategies were found")
    return {"metadata": metadata, "strategies": strategies}


def build_dashboard(
    input_dir: str | Path,
    output_path: str | Path,
    title: str = "Taiwan Equity Quantitative Research Lab",
) -> Path:
    """Generate one standalone HTML file with inline data, CSS, SVG, and JavaScript."""
    payload = load_dashboard_payload(input_dir)
    template_path = Path(__file__).parent / "templates" / "dashboard.html"
    template = template_path.read_text(encoding="utf-8")
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = template.replace("__DASHBOARD_TITLE__", title).replace(
        "__DASHBOARD_DATA__", serialized.replace("</", "<\\/")
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8")
    if destination.stat().st_size == 0:
        raise RuntimeError("Dashboard file is empty")
    return destination
