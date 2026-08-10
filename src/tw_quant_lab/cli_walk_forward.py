"""Run real-data momentum and purged expanding-window model comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tw_quant_lab.backtest import make_rebalance_dates, momentum_scores, run_backtest
from tw_quant_lab.config import load_config
from tw_quant_lab.data import align_complete_calendar, load_ohlcv
from tw_quant_lab.features import FEATURE_COLUMNS, build_features
from tw_quant_lab.metrics import calculate_metrics
from tw_quant_lab.models import walk_forward_predict
from tw_quant_lab.portfolio import TransactionCostModel
from tw_quant_lab.reporting import save_report_artifacts, save_strategy_comparison
from tw_quant_lab.targets import build_forward_targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/real_data.yaml")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    raw = load_ohlcv(config.data.path)
    market, coverage = align_complete_calendar(
        raw, minimum_symbol_coverage=config.data.minimum_symbol_coverage
    )
    features = build_features(market, benchmark=config.data.benchmark)
    targets = build_forward_targets(
        market, benchmark=config.data.benchmark, horizon=config.target.horizon
    )
    panel = features.merge(targets, on=["date", "symbol"], validate="one_to_one")
    target_column = f"target_up_{config.target.horizon}d"
    purge_dates = config.target.horizon + 1
    model_runs = {
        name: walk_forward_predict(
            panel,
            FEATURE_COLUMNS,
            target_column,
            model_name=name,
            benchmark=config.data.benchmark,
            min_train_dates=config.model.min_train_dates,
            prediction_window_dates=config.model.prediction_window_dates,
            purge_dates=purge_dates,
            random_state=config.model.random_state,
        )
        for name in ("logistic", "hist_gradient_boosting")
    }
    first_prediction = max(run.scores.index.min() for run in model_runs.values())
    all_rebalance_dates = make_rebalance_dates(
        market["date"].drop_duplicates(), config.backtest.rebalance_frequency
    )
    evaluation_dates = all_rebalance_dates[all_rebalance_dates >= first_prediction]
    score_tables = {
        "momentum": momentum_scores(
            panel,
            evaluation_dates,
            benchmark=config.data.benchmark,
            feature_name="return_20d",
        ),
        **{name: run.scores.reindex(evaluation_dates) for name, run in model_runs.items()},
    }
    costs = TransactionCostModel(
        commission_bps=config.costs.commission_bps,
        sell_tax_bps=config.costs.sell_tax_bps,
        slippage_bps=config.costs.slippage_bps,
    )

    def run_period(selected_dates: object) -> tuple[dict[str, object], dict[str, dict]]:
        period_dates = pd.DatetimeIndex(selected_dates)
        period_market = market.loc[market["date"].ge(period_dates.min())]
        period_results = {
            name: run_backtest(
                period_market,
                scores.reindex(period_dates),
                benchmark=config.data.benchmark,
                top_k=config.portfolio.top_k,
                max_weight=config.portfolio.max_weight,
                allow_cash=config.portfolio.allow_cash,
                cost_model=costs,
            )
            for name, scores in score_tables.items()
        }
        period_metrics = {
            name: calculate_metrics(
                result,
                annualization_factor=config.backtest.annualization_factor,
                risk_free_rate=config.backtest.risk_free_rate,
            )
            for name, result in period_results.items()
        }
        return period_results, period_metrics

    results, metrics = run_period(evaluation_dates)
    fold_count = len(model_runs["logistic"].folds)
    first_test_fold = max(1, int(fold_count * 0.8))
    test_start = model_runs["logistic"].folds.iloc[first_test_fold]["prediction_start"]
    for run in model_runs.values():
        run.folds["partition"] = "development"
        run.folds.loc[run.folds["fold"].ge(first_test_fold), "partition"] = "test"
    test_dates = evaluation_dates[evaluation_dates >= test_start]
    test_results, test_metrics = run_period(test_dates)
    evaluation_market = market.loc[market["date"].ge(evaluation_dates.min())]
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(output / "research_panel.parquet", index=False)
    for name, result in results.items():
        save_report_artifacts(
            result,
            metrics[name],
            output / name,
            dataset_label=f"Yahoo adjusted daily OHLCV; strategy={name}",
        )
    save_strategy_comparison(
        results,
        metrics,
        {name: run.folds for name, run in model_runs.items()},
        model_runs["logistic"].coefficients,
        coverage,
        output,
        dataset_label="Yahoo adjusted daily OHLCV",
    )
    test_output = output / "test"
    for name, result in test_results.items():
        save_report_artifacts(
            result,
            test_metrics[name],
            test_output / name,
            dataset_label=f"final sequential test; strategy={name}",
        )
    save_strategy_comparison(
        test_results,
        test_metrics,
        {
            name: run.folds.loc[run.folds["partition"].eq("test")]
            for name, run in model_runs.items()
        },
        model_runs["logistic"].coefficients.loc[
            model_runs["logistic"].coefficients["fold"].ge(first_test_fold)
        ],
        coverage,
        test_output,
        dataset_label="final sequential test only",
    )
    manifest = {
        "data_start": str(market["date"].min().date()),
        "data_end": str(market["date"].max().date()),
        "evaluation_start": str(evaluation_dates.min().date()),
        "evaluation_end": str(evaluation_market["date"].max().date()),
        "test_start": str(pd.Timestamp(test_start).date()),
        "test_end": str(evaluation_market["date"].max().date()),
        "development_folds": first_test_fold,
        "test_folds": fold_count - first_test_fold,
        "symbols": sorted(market["symbol"].unique().tolist()),
        "common_sessions": int(market["date"].nunique()),
        "feature_columns": list(FEATURE_COLUMNS),
        "target": target_column,
        "purge_dates": purge_dates,
        "metrics": metrics,
        "test_metrics": test_metrics,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
