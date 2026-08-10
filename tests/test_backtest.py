from __future__ import annotations

import pandas as pd
import pytest

from tw_quant_lab.backtest import run_backtest
from tw_quant_lab.data import align_complete_calendar
from tw_quant_lab.portfolio import TransactionCostModel


def _small_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=4)
    values = {
        "0050.TW": [100.0, 101.0, 102.0, 103.0],
        "1101.TW": [50.0, 50.0, 55.0, 55.0],
        "2330.TW": [200.0, 200.0, 190.0, 190.0],
    }
    rows = []
    for symbol, opens in values.items():
        for date, open_price in zip(dates, opens, strict=True):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": open_price,
                    "high": open_price * 1.01,
                    "low": open_price * 0.99,
                    "close": open_price,
                    "volume": 1_000_000,
                }
            )
    return pd.DataFrame(rows)


def test_signal_at_close_executes_at_next_open() -> None:
    panel = _small_panel()
    dates = panel["date"].drop_duplicates().sort_values().to_list()
    scores = pd.DataFrame(
        {"1101.TW": [2.0], "2330.TW": [1.0]}, index=pd.DatetimeIndex([dates[0]])
    )
    no_cost = TransactionCostModel(0.0, 0.0, 0.0)
    result = run_backtest(panel, scores, top_k=1, max_weight=1.0, cost_model=no_cost)

    assert result.daily.loc[dates[0], "exposure"] == 0.0
    assert result.daily.loc[dates[0], "equity"] == 1.0
    assert result.daily.loc[dates[1], "exposure"] == 1.0
    assert result.daily.loc[dates[1], "equity"] == 1.0
    assert result.daily.loc[dates[2], "equity"] == pytest.approx(1.1)
    assert result.daily.loc[dates[1], "signal_date"] == dates[0]


def test_transaction_cost_reduces_equity_on_execution() -> None:
    panel = _small_panel()
    first_date = panel["date"].min()
    scores = pd.DataFrame({"1101.TW": [1.0]}, index=pd.DatetimeIndex([first_date]))
    cost_model = TransactionCostModel(commission_bps=10.0, sell_tax_bps=0.0, slippage_bps=0.0)
    result = run_backtest(
        panel, scores, top_k=1, max_weight=1.0, cost_model=cost_model
    )
    execution_date = panel["date"].drop_duplicates().sort_values().iloc[1]
    assert result.daily.loc[execution_date, "equity"] == pytest.approx(0.999)
    assert result.daily.loc[execution_date, "transaction_cost"] == pytest.approx(0.001)


def test_incomplete_price_panel_is_rejected() -> None:
    panel = _small_panel()
    missing_row = panel.index[
        (panel["symbol"].eq("1101.TW")) & (panel["date"].eq(panel["date"].max()))
    ]
    panel = panel.drop(missing_row)
    scores = pd.DataFrame(
        {"1101.TW": [1.0]}, index=pd.DatetimeIndex([panel["date"].min()])
    )
    with pytest.raises(ValueError, match="complete panel"):
        run_backtest(panel, scores)


def test_asynchronous_session_is_removed_without_zero_imputation(
    synthetic_ohlcv: pd.DataFrame,
) -> None:
    missing_date = synthetic_ohlcv["date"].drop_duplicates().iloc[50]
    asynchronous = synthetic_ohlcv.loc[
        ~(
            synthetic_ohlcv["symbol"].eq("1101.TW")
            & synthetic_ohlcv["date"].eq(missing_date)
        )
    ]
    aligned, coverage = align_complete_calendar(asynchronous, minimum_symbol_coverage=0.99)
    assert missing_date not in set(aligned["date"])
    assert aligned.groupby("symbol")["date"].nunique().nunique() == 1
    assert aligned[["open", "high", "low", "close"]].notna().all().all()
    assert coverage["dropped_union_sessions"].eq(1).all()


def test_low_coverage_symbol_is_rejected(synthetic_ohlcv: pd.DataFrame) -> None:
    dates = synthetic_ohlcv["date"].drop_duplicates().sort_values()
    truncated = synthetic_ohlcv.loc[
        ~(
            synthetic_ohlcv["symbol"].eq("1101.TW")
            & synthetic_ohlcv["date"].isin(dates.iloc[:30])
        )
    ]
    with pytest.raises(ValueError, match="below minimum calendar coverage"):
        align_complete_calendar(truncated, minimum_symbol_coverage=0.95)
