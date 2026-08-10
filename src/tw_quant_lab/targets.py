"""Forward targets with an explicit next-bar execution convention."""

from __future__ import annotations

import pandas as pd

from tw_quant_lab.data import normalize_taiwan_symbol, validate_ohlcv


def build_forward_targets(
    frame: pd.DataFrame, benchmark: str = "0050.TW", horizon: int = 5
) -> pd.DataFrame:
    """Calculate next-open-to-open forward excess return and its sign.

    A row dated t represents a signal formed after close(t). Entry is open(t+1),
    and exit is open(t+horizon+1), so the target never assumes a close(t) fill.
    """
    if horizon < 1:
        raise ValueError("horizon must be positive")
    clean = validate_ohlcv(frame)
    benchmark = normalize_taiwan_symbol(benchmark)
    targets: list[pd.DataFrame] = []
    for symbol, group in clean.groupby("symbol", sort=False):
        ordered = group.sort_values("date")
        entry_open = ordered["open"].shift(-1)
        exit_open = ordered["open"].shift(-(horizon + 1))
        targets.append(
            pd.DataFrame(
                {
                    "date": ordered["date"].to_numpy(),
                    "symbol": symbol,
                    f"forward_return_{horizon}d": (exit_open / entry_open - 1.0).to_numpy(),
                }
            )
        )
    result = pd.concat(targets, ignore_index=True)
    return_column = f"forward_return_{horizon}d"
    benchmark_return = result.loc[result["symbol"].eq(benchmark)].set_index("date")[
        return_column
    ]
    result[f"forward_excess_return_{horizon}d"] = (
        result[return_column] - result["date"].map(benchmark_return)
    )
    excess = result[f"forward_excess_return_{horizon}d"]
    result[f"target_up_{horizon}d"] = excess.gt(0).astype("Int64").where(excess.notna())
    return result.sort_values(["date", "symbol"], ignore_index=True)
