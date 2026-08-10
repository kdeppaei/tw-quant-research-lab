"""Causal features computed from observations available by each close."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tw_quant_lab.data import normalize_taiwan_symbol, validate_ohlcv

FEATURE_COLUMNS = (
    "return_1d",
    "return_5d",
    "return_20d",
    "volatility_20d",
    "ma_distance_5",
    "ma_distance_20",
    "ma_distance_60",
    "rsi_14",
    "atr_14_pct",
    "volume_change_5d",
    "volume_zscore_20d",
    "relative_return_5d",
    "market_trend_60d",
)


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    change = close.diff()
    average_gain = change.clip(lower=0).rolling(window, min_periods=window).mean()
    average_loss = (-change.clip(upper=0)).rolling(window, min_periods=window).mean()
    denominator = average_gain + average_loss
    rsi = 100.0 * average_gain / denominator
    return rsi.where(denominator.ne(0), 50.0)


def _single_symbol_features(group: pd.DataFrame) -> pd.DataFrame:
    ordered = group.sort_values("date").copy()
    close = ordered["close"]
    return_1d = close.pct_change(fill_method=None)
    ordered["return_1d"] = return_1d
    ordered["return_5d"] = close.pct_change(5, fill_method=None)
    ordered["return_20d"] = close.pct_change(20, fill_method=None)
    ordered["volatility_20d"] = return_1d.rolling(20, min_periods=20).std() * np.sqrt(252)
    for window in (5, 20, 60):
        moving_average = close.rolling(window, min_periods=window).mean()
        ordered[f"ma_distance_{window}"] = close / moving_average - 1.0
    ordered["rsi_14"] = _rsi(close)

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            ordered["high"] - ordered["low"],
            (ordered["high"] - previous_close).abs(),
            (ordered["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    ordered["atr_14_pct"] = true_range.rolling(14, min_periods=14).mean() / close
    ordered["volume_change_5d"] = ordered["volume"].pct_change(5, fill_method=None)
    rolling_volume = ordered["volume"].rolling(20, min_periods=20)
    volume_std = rolling_volume.std().replace(0.0, np.nan)
    ordered["volume_zscore_20d"] = (ordered["volume"] - rolling_volume.mean()) / volume_std
    return ordered


def build_features(frame: pd.DataFrame, benchmark: str = "0050.TW") -> pd.DataFrame:
    """Build a long feature panel; values at t use only observations through t."""
    clean = validate_ohlcv(frame)
    benchmark = normalize_taiwan_symbol(benchmark)
    if benchmark not in set(clean["symbol"]):
        raise ValueError(f"Benchmark {benchmark} is absent from the data")

    featured = pd.concat(
        [_single_symbol_features(group) for _, group in clean.groupby("symbol", sort=False)],
        ignore_index=True,
    )
    benchmark_rows = featured.loc[featured["symbol"].eq(benchmark)].set_index("date")
    benchmark_return = benchmark_rows["return_5d"]
    benchmark_trend = benchmark_rows["ma_distance_60"]
    featured["relative_return_5d"] = (
        featured["return_5d"] - featured["date"].map(benchmark_return)
    )
    featured["market_trend_60d"] = featured["date"].map(benchmark_trend)
    return featured.sort_values(["date", "symbol"], ignore_index=True)
