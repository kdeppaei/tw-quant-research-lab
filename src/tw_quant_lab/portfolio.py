"""Long-only portfolio construction and Taiwan transaction costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TransactionCostModel:
    """Simple proportional cost model expressed in basis points."""

    commission_bps: float = 14.25
    sell_tax_bps: float = 30.0
    slippage_bps: float = 5.0

    def __post_init__(self) -> None:
        if min(self.commission_bps, self.sell_tax_bps, self.slippage_bps) < 0:
            raise ValueError("Transaction-cost assumptions must be non-negative")

    def estimate(self, old_weights: pd.Series, new_weights: pd.Series) -> dict[str, float]:
        index = old_weights.index.union(new_weights.index)
        change = new_weights.reindex(index, fill_value=0.0) - old_weights.reindex(
            index, fill_value=0.0
        )
        buy_turnover = float(change.clip(lower=0.0).sum())
        sell_turnover = float(-change.clip(upper=0.0).sum())
        commission = (buy_turnover + sell_turnover) * self.commission_bps / 10_000
        sell_tax = sell_turnover * self.sell_tax_bps / 10_000
        slippage = (buy_turnover + sell_turnover) * self.slippage_bps / 10_000
        return {
            "buy_turnover": buy_turnover,
            "sell_turnover": sell_turnover,
            "turnover": buy_turnover + sell_turnover,
            "commission": commission,
            "sell_tax": sell_tax,
            "slippage": slippage,
            "total_cost": commission + sell_tax + slippage,
        }


def top_k_equal_weights(
    scores: pd.Series, top_k: int, max_weight: float, allow_cash: bool = True
) -> pd.Series:
    """Select finite top-K scores and assign capped equal long-only weights."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be in (0, 1]")
    valid = scores.replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
    selected = valid.head(top_k)
    result = pd.Series(0.0, index=scores.index, dtype=float)
    if selected.empty:
        return result
    equal_weight = min(1.0 / len(selected), max_weight)
    result.loc[selected.index] = equal_weight
    if not allow_cash and result.sum() < 1.0 - 1e-12:
        raise ValueError("Weight cap prevents full investment while cash is disabled")
    return result
