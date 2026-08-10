from __future__ import annotations

import pandas as pd
import pytest

from tw_quant_lab.backtest import BacktestResult
from tw_quant_lab.metrics import calculate_metrics, drawdown_series


def test_drawdown_and_core_metrics() -> None:
    dates = pd.bdate_range("2024-01-02", periods=5)
    daily = pd.DataFrame(
        {
            "equity": [1.0, 1.1, 0.99, 1.0395, 1.091475],
            "daily_return": [0.0, 0.1, -0.1, 0.05, 0.05],
            "benchmark_equity": [1.0, 1.01, 1.00, 1.02, 1.03],
            "turnover": [0.0, 1.0, 0.0, 0.5, 0.0],
            "transaction_cost": [0.0, 0.002, 0.0, 0.001, 0.0],
            "exposure": [0.0, 1.0, 1.0, 1.0, 1.0],
            "trade_count": [0, 2, 0, 1, 0],
        },
        index=dates,
    )
    result = BacktestResult(daily=daily, rebalances=pd.DataFrame())
    metrics = calculate_metrics(result)
    assert drawdown_series(daily["equity"]).min() == pytest.approx(-0.1)
    assert metrics["total_return"] == pytest.approx(0.091475)
    assert metrics["maximum_drawdown"] == pytest.approx(-0.1)
    assert metrics["turnover"] == pytest.approx(1.5)
    assert metrics["number_of_trades"] == 3
    assert metrics["benchmark_total_return"] == pytest.approx(0.03)
