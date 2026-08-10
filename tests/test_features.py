from __future__ import annotations

import numpy as np
import pandas as pd

from tw_quant_lab.features import FEATURE_COLUMNS, build_features


def test_feature_set_is_present_and_finite_after_warmup(synthetic_ohlcv: pd.DataFrame) -> None:
    features = build_features(synthetic_ohlcv)
    assert set(FEATURE_COLUMNS).issubset(features.columns)
    mature = features.groupby("symbol", sort=False).nth(80)
    assert mature[list(FEATURE_COLUMNS)].notna().all().all()
    assert np.isfinite(mature[list(FEATURE_COLUMNS)].to_numpy(dtype=float)).all()


def test_rolling_features_keep_warmup_missing(synthetic_ohlcv: pd.DataFrame) -> None:
    features = build_features(synthetic_ohlcv)
    first = features.groupby("symbol", sort=False).head(1)
    assert first["return_1d"].isna().all()
    assert first["ma_distance_60"].isna().all()
    assert not first["ma_distance_60"].eq(0.0).any()
