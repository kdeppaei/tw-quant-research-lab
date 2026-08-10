"""Daily open-to-open backtest with next-bar execution and explicit costs."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tw_quant_lab.data import normalize_taiwan_symbol, validate_ohlcv
from tw_quant_lab.portfolio import TransactionCostModel, top_k_equal_weights


@dataclass(frozen=True)
class BacktestResult:
    daily: pd.DataFrame
    rebalances: pd.DataFrame


def make_rebalance_dates(dates: pd.Index, frequency: str = "W-FRI") -> pd.DatetimeIndex:
    """Return the last available session in each calendar period."""
    sessions = pd.DatetimeIndex(pd.to_datetime(dates)).sort_values().unique()
    if sessions.empty:
        return sessions
    periods = sessions.to_period(frequency)
    selected = pd.Series(sessions, index=periods).groupby(level=0).max()
    return pd.DatetimeIndex(selected.to_numpy())


def momentum_scores(
    features: pd.DataFrame,
    signal_dates: pd.Index,
    benchmark: str = "0050.TW",
    feature_name: str = "return_20d",
) -> pd.DataFrame:
    """Create a transparent cross-sectional score matrix from one causal feature."""
    benchmark = normalize_taiwan_symbol(benchmark)
    if feature_name not in features:
        raise ValueError(f"Missing score feature: {feature_name}")
    scores = features.pivot(index="date", columns="symbol", values=feature_name)
    scores = scores.reindex(pd.DatetimeIndex(signal_dates))
    return scores.drop(columns=[benchmark], errors="ignore")


def run_backtest(
    frame: pd.DataFrame,
    scores: pd.DataFrame,
    benchmark: str = "0050.TW",
    top_k: int = 3,
    max_weight: float = 0.35,
    allow_cash: bool = True,
    cost_model: TransactionCostModel | None = None,
) -> BacktestResult:
    """Run scores formed at close(t) and execute target weights at open(t+1)."""
    clean = validate_ohlcv(frame)
    benchmark = normalize_taiwan_symbol(benchmark)
    cost_model = cost_model or TransactionCostModel()
    opens = clean.pivot(index="date", columns="symbol", values="open").sort_index()
    if opens.isna().any().any():
        raise ValueError(
            "The MVP requires a complete panel; missing prices are never filled with zero"
        )
    if benchmark not in opens:
        raise ValueError(f"Benchmark {benchmark} is absent from prices")

    prices_dates = opens.index
    scores = scores.copy()
    scores.index = pd.to_datetime(scores.index)
    investable = pd.Index([column for column in scores.columns if column != benchmark])
    unknown = investable.difference(opens.columns)
    if not unknown.empty:
        raise ValueError(f"Scores contain symbols without prices: {unknown.tolist()}")

    target_by_execution: dict[pd.Timestamp, tuple[pd.Timestamp, pd.Series]] = {}
    for signal_date, row in scores.sort_index().iterrows():
        location = prices_dates.searchsorted(signal_date, side="right")
        if location < len(prices_dates):
            execution_date = prices_dates[location]
            target_by_execution[execution_date] = (
                pd.Timestamp(signal_date),
                top_k_equal_weights(row, top_k, max_weight, allow_cash),
            )

    current_weights = pd.Series(0.0, index=investable, dtype=float)
    equity = 1.0
    prior_open: pd.Series | None = None
    prior_recorded_equity: float | None = None
    daily_rows: list[dict[str, object]] = []
    rebalance_rows: list[dict[str, object]] = []

    for date, todays_open in opens.iterrows():
        if prior_open is not None and not current_weights.empty:
            asset_returns = todays_open.reindex(investable) / prior_open.reindex(investable) - 1.0
            if asset_returns[current_weights.ne(0.0)].isna().any():
                raise ValueError(f"Missing held-asset return at {date.date()}")
            cash_weight = max(0.0, 1.0 - float(current_weights.sum()))
            grown_assets = current_weights * (1.0 + asset_returns)
            gross_growth = cash_weight + float(grown_assets.sum())
            if gross_growth <= 0:
                raise RuntimeError("Portfolio value became non-positive")
            equity *= gross_growth
            current_weights = grown_assets / gross_growth

        turnover = 0.0
        total_cost = 0.0
        trade_count = 0
        signal_date: pd.Timestamp | None = None
        if date in target_by_execution:
            signal_date, target = target_by_execution[date]
            target = target.reindex(investable, fill_value=0.0)
            cost = cost_model.estimate(current_weights, target)
            turnover = cost["turnover"]
            total_cost = cost["total_cost"]
            trade_count = int((target - current_weights).abs().gt(1e-12).sum())
            equity_before_cost = equity
            equity *= 1.0 - total_cost
            current_weights = target
            rebalance_rows.append(
                {
                    "date": date,
                    "signal_date": signal_date,
                    "equity_before_cost": equity_before_cost,
                    **cost,
                    "trade_count": trade_count,
                    "exposure": float(current_weights.sum()),
                }
            )

        daily_return = (
            0.0 if prior_recorded_equity is None else equity / prior_recorded_equity - 1.0
        )
        daily_rows.append(
            {
                "date": date,
                "equity": equity,
                "daily_return": daily_return,
                "benchmark_equity": todays_open[benchmark] / opens.iloc[0][benchmark],
                "exposure": float(current_weights.sum()),
                "turnover": turnover,
                "transaction_cost": total_cost,
                "trade_count": trade_count,
                "signal_date": signal_date,
            }
        )
        prior_open = todays_open
        prior_recorded_equity = equity

    daily = pd.DataFrame(daily_rows).set_index("date")
    rebalances = pd.DataFrame(rebalance_rows)
    if not rebalances.empty:
        rebalances = rebalances.set_index("date")
    return BacktestResult(daily=daily, rebalances=rebalances)
