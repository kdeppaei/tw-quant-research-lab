"""Regenerate plots and Markdown from saved experiment tables without rerunning data work."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tw_quant_lab.backtest import BacktestResult
from tw_quant_lab.config import load_config
from tw_quant_lab.reporting import save_report_artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output = Path(config.output_dir)
    daily = pd.read_csv(output / "daily_results.csv", parse_dates=["date"]).set_index("date")
    rebalances = pd.read_csv(output / "rebalances.csv", parse_dates=["date"]).set_index("date")
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    save_report_artifacts(
        BacktestResult(daily=daily, rebalances=rebalances),
        metrics,
        output,
        dataset_label="synthetic (offline MVP)",
    )
    print(f"Regenerated report artifacts in {output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
