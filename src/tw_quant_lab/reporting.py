"""Deterministic tabular and graphical experiment reporting."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tw_quant_lab.backtest import BacktestResult
from tw_quant_lab.metrics import drawdown_series


def monthly_returns(equity: pd.Series) -> pd.DataFrame:
    monthly = equity.resample("ME").last().pct_change().dropna()
    table = monthly.to_frame("return")
    table["year"] = table.index.year
    table["month"] = table.index.month
    return table.pivot(index="year", columns="month", values="return")


def save_report_artifacts(
    result: BacktestResult,
    metrics: dict[str, float | int],
    output_dir: str | Path,
    dataset_label: str,
) -> list[Path]:
    """Save exact experiment outputs and a report that labels the data source."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    metrics_path = output / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    paths.append(metrics_path)
    daily_path = output / "daily_results.csv"
    result.daily.to_csv(daily_path, date_format="%Y-%m-%d")
    paths.append(daily_path)
    rebalance_path = output / "rebalances.csv"
    result.rebalances.to_csv(rebalance_path, date_format="%Y-%m-%d")
    paths.append(rebalance_path)
    monthly_path = output / "monthly_returns.csv"
    monthly = monthly_returns(result.daily["equity"])
    monthly.to_csv(monthly_path)
    paths.append(monthly_path)

    figure, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(result.daily.index, result.daily["equity"], label="Momentum strategy")
    axes[0].plot(result.daily.index, result.daily["benchmark_equity"], label="Benchmark")
    axes[0].set_ylabel("Growth of 1.0")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].fill_between(
        result.daily.index,
        drawdown_series(result.daily["equity"]),
        0,
        alpha=0.4,
        color="tab:red",
    )
    axes[1].set_ylabel("Drawdown")
    axes[1].grid(alpha=0.25)
    figure.suptitle(f"Backtest overview ({dataset_label})")
    figure.tight_layout()
    overview_path = output / "equity_and_drawdown.png"
    figure.savefig(overview_path, dpi=150)
    plt.close(figure)
    paths.append(overview_path)

    figure, axis = plt.subplots(figsize=(10, 4))
    axis.bar(result.daily.index, result.daily["turnover"], label="Turnover", alpha=0.7)
    axis.plot(
        result.daily.index,
        result.daily["transaction_cost"].cumsum(),
        color="tab:red",
        label="Cumulative cost fraction",
    )
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    cost_path = output / "turnover_and_costs.png"
    figure.savefig(cost_path, dpi=150)
    plt.close(figure)
    paths.append(cost_path)

    def percent(key: str) -> str:
        value = float(metrics[key])
        return "nan" if np.isnan(value) else f"{value:.2%}"

    report = f"""# Generated Research Report

**Data:** {dataset_label}

This file is generated from the saved backtest output. Synthetic-data figures are
engineering evidence only and must not be interpreted as Taiwan-equity performance.

## Result snapshot

| Metric | Value |
|---|---:|
| Total return | {percent('total_return')} |
| Benchmark total return | {percent('benchmark_total_return')} |
| CAGR | {percent('cagr')} |
| Annualized volatility | {percent('annualized_volatility')} |
| Sharpe ratio | {float(metrics['sharpe_ratio']):.3f} |
| Maximum drawdown | {percent('maximum_drawdown')} |
| Turnover | {float(metrics['turnover']):.3f} |
| Number of trades | {int(metrics['number_of_trades'])} |

## Timing convention

Scores use data through close(t), target weights execute at open(t+1), and daily
portfolio returns are measured open-to-open. Proportional fees, sell tax, and
slippage are deducted on every rebalance.
"""
    report_path = output / "research_report.md"
    report_path.write_text(report, encoding="utf-8")
    paths.append(report_path)
    return paths


def save_strategy_comparison(
    results: dict[str, BacktestResult],
    metrics: dict[str, dict[str, float | int]],
    fold_tables: dict[str, pd.DataFrame],
    logistic_coefficients: pd.DataFrame,
    coverage: pd.DataFrame,
    output_dir: str | Path,
    dataset_label: str,
) -> list[Path]:
    """Save multi-strategy walk-forward diagnostics and comparison charts."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    summary = pd.DataFrame(metrics).T
    summary.index.name = "strategy"
    summary_path = output / "strategy_metrics.csv"
    summary.to_csv(summary_path)
    paths.append(summary_path)
    coverage_path = output / "data_coverage.csv"
    coverage.to_csv(coverage_path, index=False)
    paths.append(coverage_path)

    figure, axis = plt.subplots(figsize=(11, 6))
    first = next(iter(results.values()))
    axis.plot(
        first.daily.index,
        first.daily["benchmark_equity"],
        label="0050 benchmark",
        color="black",
        linewidth=1.4,
    )
    for name, result in results.items():
        axis.plot(result.daily.index, result.daily["equity"], label=name)
    axis.set_title(f"Strategy comparison ({dataset_label})")
    axis.set_ylabel("Growth of 1.0")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    comparison_path = output / "strategy_comparison.png"
    figure.savefig(comparison_path, dpi=150)
    plt.close(figure)
    paths.append(comparison_path)

    combined_folds: list[pd.DataFrame] = []
    for name, table in fold_tables.items():
        labeled = table.copy()
        labeled.insert(0, "model", name)
        combined_folds.append(labeled)
    fold_data = pd.concat(combined_folds, ignore_index=True)
    folds_path = output / "walk_forward_folds.csv"
    fold_data.to_csv(folds_path, index=False, date_format="%Y-%m-%d")
    paths.append(folds_path)
    figure, axis = plt.subplots(figsize=(11, 4))
    for name, table in fold_tables.items():
        axis.plot(table["prediction_start"], table["roc_auc"], marker="o", label=name)
    axis.axhline(0.5, color="black", linewidth=1, linestyle="--")
    axis.set_ylabel("Fold ROC AUC")
    axis.set_ylim(0.35, 0.65)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    folds_figure_path = output / "walk_forward_auc.png"
    figure.savefig(folds_figure_path, dpi=150)
    plt.close(figure)
    paths.append(folds_figure_path)

    if not logistic_coefficients.empty:
        coefficients_path = output / "logistic_coefficients.csv"
        logistic_coefficients.to_csv(coefficients_path, index=False)
        paths.append(coefficients_path)
        average = (
            logistic_coefficients.groupby("feature")["coefficient"]
            .mean()
            .sort_values()
        )
        figure, axis = plt.subplots(figsize=(9, 6))
        axis.barh(average.index, average.to_numpy())
        axis.axvline(0, color="black", linewidth=1)
        axis.set_title("Mean standardized Logistic Regression coefficient")
        axis.grid(axis="x", alpha=0.25)
        figure.tight_layout()
        coefficients_figure_path = output / "logistic_coefficients.png"
        figure.savefig(coefficients_figure_path, dpi=150)
        plt.close(figure)
        paths.append(coefficients_figure_path)
    return paths


def save_frequency_hypothesis_report(
    results: dict[str, BacktestResult],
    metrics: dict[str, dict[str, float | int]],
    signal_counts: dict[str, int],
    output_dir: str | Path,
    analysis_start: str,
    analysis_end_exclusive: str,
) -> list[Path]:
    """Save a development-only frequency comparison without confirmatory language."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    summary = pd.DataFrame(metrics).T
    summary["signal_count"] = pd.Series(signal_counts)
    summary.index.name = "frequency"
    metrics_path = output / "hypothesis_metrics.csv"
    summary.to_csv(metrics_path)
    paths.append(metrics_path)

    figure, axis = plt.subplots(figsize=(11, 6))
    first = next(iter(results.values()))
    axis.plot(
        first.daily.index,
        first.daily["benchmark_equity"],
        label="0050 benchmark",
        color="black",
        linewidth=1.4,
    )
    for name, result in results.items():
        axis.plot(result.daily.index, result.daily["equity"], label=name)
    axis.set_title("Exploratory development-only rebalance-frequency comparison")
    axis.set_ylabel("Growth of 1.0")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure_path = output / "hypothesis_comparison.png"
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)
    paths.append(figure_path)

    weekly = metrics["weekly"]
    monthly = metrics["monthly"]
    turnover_reduction = 1.0 - float(monthly["turnover"]) / float(weekly["turnover"])
    cost_reduction = 1.0 - float(monthly["transaction_cost"]) / float(
        weekly["transaction_cost"]
    )
    weekly_row = (
        f"| Weekly | {float(weekly['total_return']):.2%} | "
        f"{float(weekly['sharpe_ratio']):.3f} | {float(weekly['turnover']):.2f} | "
        f"{float(weekly['transaction_cost']):.2f} | {signal_counts['weekly']} |"
    )
    monthly_row = (
        f"| Monthly | {float(monthly['total_return']):.2%} | "
        f"{float(monthly['sharpe_ratio']):.3f} | {float(monthly['turnover']):.2f} | "
        f"{float(monthly['transaction_cost']):.2f} | {signal_counts['monthly']} |"
    )
    report = f"""# Lower-turnover hypothesis (exploratory)

**Development interval:** {analysis_start} to {analysis_end_exclusive} (exclusive)

The frozen final test beginning 2024-11-06 was not read by this comparison. The
hypothesis is that monthly momentum rebalancing reduces turnover and modeled cost versus
weekly rebalancing while retaining enough ranking information to merit future testing.

| Rule | Return | Sharpe | Turnover | Cost fractions | Signals |
|---|---:|---:|---:|---:|---:|
{weekly_row}
{monthly_row}

Monthly rebalancing reduced two-way turnover by {turnover_reduction:.1%} and the sum of
per-rebalance modeled cost fractions by {cost_reduction:.1%} on development data.

**Status:** exploratory only. Confirmation requires observations after 2026-08-10 or a
separately acquired untouched dataset. The existing final test must not be reused to
claim confirmation.
"""
    report_path = output / "hypothesis_report.md"
    report_path.write_text(report, encoding="utf-8")
    paths.append(report_path)
    return paths
