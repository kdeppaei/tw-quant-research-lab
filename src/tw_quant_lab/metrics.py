"""Strategy performance metrics with explicit edge-case handling."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from tw_quant_lab.backtest import BacktestResult


def drawdown_series(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return equity / peak - 1.0


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else math.nan


def calculate_metrics(
    result: BacktestResult, annualization_factor: int = 252, risk_free_rate: float = 0.0
) -> dict[str, float | int]:
    """Calculate common performance, risk, activity, and benchmark statistics."""
    daily = result.daily
    if daily.empty:
        raise ValueError("Backtest result is empty")
    returns = daily["daily_return"].iloc[1:]
    equity = daily["equity"]
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    years = max(len(returns) / annualization_factor, 1.0 / annualization_factor)
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)
    annualized_volatility = float(returns.std(ddof=1) * np.sqrt(annualization_factor))
    annualized_return = float(returns.mean() * annualization_factor)
    sharpe = _safe_ratio(annualized_return - risk_free_rate, annualized_volatility)
    downside = returns.clip(upper=0.0)
    downside_deviation = float(np.sqrt((downside**2).mean()) * np.sqrt(annualization_factor))
    sortino = _safe_ratio(annualized_return - risk_free_rate, downside_deviation)
    max_drawdown = float(drawdown_series(equity).min())
    calmar = _safe_ratio(cagr, abs(max_drawdown))
    active_returns = returns.loc[returns.ne(0.0)]
    win_rate = float(active_returns.gt(0.0).mean()) if not active_returns.empty else math.nan
    benchmark_total_return = float(
        daily["benchmark_equity"].iloc[-1] / daily["benchmark_equity"].iloc[0] - 1.0
    )
    return {
        "total_return": total_return,
        "cagr": cagr,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "maximum_drawdown": max_drawdown,
        "calmar_ratio": calmar,
        "win_rate": win_rate,
        "turnover": float(daily["turnover"].sum()),
        "exposure": float(daily["exposure"].mean()),
        "number_of_trades": int(daily["trade_count"].sum()),
        "transaction_cost": float(daily["transaction_cost"].sum()),
        "benchmark_total_return": benchmark_total_return,
        "excess_total_return": total_return - benchmark_total_return,
    }
