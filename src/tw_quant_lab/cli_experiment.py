"""Run the offline momentum MVP and save exact, reproducible outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tw_quant_lab.backtest import make_rebalance_dates, momentum_scores, run_backtest
from tw_quant_lab.config import load_config
from tw_quant_lab.data import load_ohlcv
from tw_quant_lab.features import FEATURE_COLUMNS, build_features
from tw_quant_lab.metrics import calculate_metrics
from tw_quant_lab.portfolio import TransactionCostModel
from tw_quant_lab.reporting import save_report_artifacts
from tw_quant_lab.targets import build_forward_targets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    source_path = Path(config.data.path)
    if not source_path.exists():
        raise FileNotFoundError(
            f"Missing {source_path}. Run `python -m tw_quant_lab.cli_data` first."
        )

    market = load_ohlcv(source_path)
    features = build_features(market, benchmark=config.data.benchmark)
    targets = build_forward_targets(
        market, benchmark=config.data.benchmark, horizon=config.target.horizon
    )
    research_panel = features.merge(targets, on=["date", "symbol"], validate="one_to_one")
    signal_dates = make_rebalance_dates(
        research_panel["date"].drop_duplicates(), config.backtest.rebalance_frequency
    )
    scores = momentum_scores(
        research_panel,
        signal_dates,
        benchmark=config.data.benchmark,
        feature_name="return_20d",
    )
    costs = TransactionCostModel(
        commission_bps=config.costs.commission_bps,
        sell_tax_bps=config.costs.sell_tax_bps,
        slippage_bps=config.costs.slippage_bps,
    )
    result = run_backtest(
        market,
        scores,
        benchmark=config.data.benchmark,
        top_k=config.portfolio.top_k,
        max_weight=config.portfolio.max_weight,
        allow_cash=config.portfolio.allow_cash,
        cost_model=costs,
    )
    metrics = calculate_metrics(
        result,
        annualization_factor=config.backtest.annualization_factor,
        risk_free_rate=config.backtest.risk_free_rate,
    )
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panel_columns = [
        "date",
        "symbol",
        *FEATURE_COLUMNS,
        f"forward_return_{config.target.horizon}d",
        f"forward_excess_return_{config.target.horizon}d",
        f"target_up_{config.target.horizon}d",
    ]
    research_panel.loc[:, panel_columns].to_parquet(
        output / "research_panel.parquet", index=False
    )
    save_report_artifacts(result, metrics, output, dataset_label="synthetic (offline MVP)")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
