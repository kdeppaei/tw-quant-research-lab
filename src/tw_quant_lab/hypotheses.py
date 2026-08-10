"""Bounded exploratory hypotheses that never reuse the frozen final test."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tw_quant_lab.backtest import (
    BacktestResult,
    make_rebalance_dates,
    momentum_scores,
    run_backtest,
)
from tw_quant_lab.data import validate_ohlcv
from tw_quant_lab.features import build_features
from tw_quant_lab.metrics import calculate_metrics
from tw_quant_lab.portfolio import TransactionCostModel


@dataclass(frozen=True)
class FrequencyComparison:
    results: dict[str, BacktestResult]
    metrics: dict[str, dict[str, float | int]]
    signal_counts: dict[str, int]


def compare_momentum_rebalance_frequencies(
    frame: pd.DataFrame,
    benchmark: str,
    analysis_start: str,
    analysis_end_exclusive: str,
    frequencies: dict[str, str],
    top_k: int,
    max_weight: float,
    allow_cash: bool,
    cost_model: TransactionCostModel,
    annualization_factor: int = 252,
    risk_free_rate: float = 0.0,
) -> FrequencyComparison:
    """Compare frozen momentum rules on a development-only date interval."""
    if not frequencies:
        raise ValueError("At least one rebalance frequency is required")
    clean = validate_ohlcv(frame)
    start = pd.Timestamp(analysis_start)
    end = pd.Timestamp(analysis_end_exclusive)
    if start >= end:
        raise ValueError("analysis_start must precede analysis_end_exclusive")
    evaluation_market = clean.loc[clean["date"].ge(start) & clean["date"].lt(end)]
    if evaluation_market["date"].nunique() < 20:
        raise ValueError("Development interval is too short")

    features = build_features(clean, benchmark=benchmark)
    results: dict[str, BacktestResult] = {}
    metrics: dict[str, dict[str, float | int]] = {}
    signal_counts: dict[str, int] = {}
    evaluation_sessions = evaluation_market["date"].drop_duplicates()
    for label, frequency in frequencies.items():
        signal_dates = make_rebalance_dates(evaluation_sessions, frequency)
        scores = momentum_scores(features, signal_dates, benchmark=benchmark)
        result = run_backtest(
            evaluation_market,
            scores,
            benchmark=benchmark,
            top_k=top_k,
            max_weight=max_weight,
            allow_cash=allow_cash,
            cost_model=cost_model,
        )
        results[label] = result
        metrics[label] = calculate_metrics(
            result,
            annualization_factor=annualization_factor,
            risk_free_rate=risk_free_rate,
        )
        signal_counts[label] = len(signal_dates)
    return FrequencyComparison(results=results, metrics=metrics, signal_counts=signal_counts)
