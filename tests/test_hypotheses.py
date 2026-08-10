from __future__ import annotations

import pandas as pd

from tw_quant_lab.hypotheses import compare_momentum_rebalance_frequencies
from tw_quant_lab.portfolio import TransactionCostModel


def test_monthly_hypothesis_uses_fewer_signals_and_respects_end_date(
    synthetic_ohlcv: pd.DataFrame,
) -> None:
    dates = synthetic_ohlcv["date"].drop_duplicates().sort_values().reset_index(drop=True)
    end = dates.iloc[160]
    comparison = compare_momentum_rebalance_frequencies(
        synthetic_ohlcv,
        benchmark="0050.TW",
        analysis_start=str(dates.iloc[80].date()),
        analysis_end_exclusive=str(end.date()),
        frequencies={"weekly": "W-FRI", "monthly": "M"},
        top_k=2,
        max_weight=0.5,
        allow_cash=True,
        cost_model=TransactionCostModel(0.0, 0.0, 0.0),
    )
    assert comparison.signal_counts["monthly"] < comparison.signal_counts["weekly"]
    for result in comparison.results.values():
        assert result.daily.index.max() < end
