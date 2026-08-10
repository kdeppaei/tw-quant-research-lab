from __future__ import annotations

import pandas as pd
from pandas.testing import assert_frame_equal

from tw_quant_lab.backtest import momentum_scores
from tw_quant_lab.features import FEATURE_COLUMNS, build_features
from tw_quant_lab.targets import build_forward_targets


def test_future_price_changes_do_not_change_past_features_or_signals(
    synthetic_ohlcv: pd.DataFrame,
) -> None:
    dates = synthetic_ohlcv["date"].drop_duplicates().sort_values().reset_index(drop=True)
    cutoff = dates.iloc[120]
    original = build_features(synthetic_ohlcv)

    changed = synthetic_ohlcv.copy()
    future = changed["date"].gt(cutoff)
    changed.loc[future, ["open", "high", "low", "close"]] *= 1.75
    changed.loc[future, "volume"] *= 3
    recalculated = build_features(changed)

    columns = ["date", "symbol", *FEATURE_COLUMNS]
    original_past = original.loc[original["date"].le(cutoff), columns].reset_index(drop=True)
    changed_past = recalculated.loc[recalculated["date"].le(cutoff), columns].reset_index(
        drop=True
    )
    assert_frame_equal(original_past, changed_past)

    signal_dates = dates.loc[dates.le(cutoff)].iloc[::5]
    original_scores = momentum_scores(original, signal_dates)
    changed_scores = momentum_scores(recalculated, signal_dates)
    assert_frame_equal(original_scores, changed_scores)


def test_target_starts_at_next_open(synthetic_ohlcv: pd.DataFrame) -> None:
    horizon = 5
    targets = build_forward_targets(synthetic_ohlcv, horizon=horizon)
    symbol = "1101.TW"
    prices = synthetic_ohlcv.loc[synthetic_ohlcv["symbol"].eq(symbol)].sort_values("date")
    first_expected = prices.iloc[horizon + 1]["open"] / prices.iloc[1]["open"] - 1.0
    first_actual = targets.loc[targets["symbol"].eq(symbol), f"forward_return_{horizon}d"].iloc[
        0
    ]
    assert first_actual == first_expected


def test_forward_target_does_not_exist_near_sample_end(synthetic_ohlcv: pd.DataFrame) -> None:
    targets = build_forward_targets(synthetic_ohlcv, horizon=5)
    tail = targets.loc[targets["symbol"].eq("1101.TW")].tail(6)
    assert tail["forward_return_5d"].isna().all()
    assert tail["target_up_5d"].isna().all()
