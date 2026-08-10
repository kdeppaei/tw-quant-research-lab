from __future__ import annotations

import pandas as pd

from tw_quant_lab.features import FEATURE_COLUMNS, build_features
from tw_quant_lab.models import walk_forward_predict
from tw_quant_lab.targets import build_forward_targets


def _research_panel(market: pd.DataFrame) -> pd.DataFrame:
    return build_features(market).merge(
        build_forward_targets(market, horizon=5),
        on=["date", "symbol"],
        validate="one_to_one",
    )


def test_walk_forward_uses_purged_expanding_windows(synthetic_ohlcv: pd.DataFrame) -> None:
    panel = _research_panel(synthetic_ohlcv)
    result = walk_forward_predict(
        panel,
        FEATURE_COLUMNS,
        "target_up_5d",
        model_name="logistic",
        benchmark="0050.TW",
        min_train_dates=80,
        prediction_window_dates=20,
        purge_dates=6,
        random_state=11,
    )
    dates = pd.DatetimeIndex(panel["date"].drop_duplicates().sort_values())
    positions = pd.Series(range(len(dates)), index=dates)
    gaps = result.folds.apply(
        lambda row: positions[row["prediction_start"]] - positions[row["train_end"]], axis=1
    )
    assert gaps.ge(7).all()
    assert result.folds["train_rows"].is_monotonic_increasing
    assert result.scores.index.min() == dates[86]
    assert result.scores.columns.tolist() == ["1101.TW", "2330.TW", "2454.TW"]
    assert set(result.coefficients["feature"]) == set(FEATURE_COLUMNS)


def test_nonlinear_walk_forward_returns_probabilities(synthetic_ohlcv: pd.DataFrame) -> None:
    panel = _research_panel(synthetic_ohlcv)
    result = walk_forward_predict(
        panel,
        FEATURE_COLUMNS,
        "target_up_5d",
        model_name="hist_gradient_boosting",
        benchmark="0050.TW",
        min_train_dates=80,
        prediction_window_dates=40,
        purge_dates=6,
    )
    assert result.scores.stack().between(0.0, 1.0).all()
    assert result.coefficients.empty
    assert result.folds["roc_auc"].notna().all()
