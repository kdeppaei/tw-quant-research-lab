from __future__ import annotations

import pandas as pd
import pytest

from tw_quant_lab.portfolio import TransactionCostModel, top_k_equal_weights


def test_taiwan_cost_model_charges_sell_tax_only_on_sales() -> None:
    old = pd.Series({"A": 0.5, "B": 0.0})
    new = pd.Series({"A": 0.0, "B": 0.5})
    result = TransactionCostModel(
        commission_bps=14.25, sell_tax_bps=30.0, slippage_bps=5.0
    ).estimate(old, new)
    assert result["buy_turnover"] == pytest.approx(0.5)
    assert result["sell_turnover"] == pytest.approx(0.5)
    assert result["commission"] == pytest.approx(0.001425)
    assert result["sell_tax"] == pytest.approx(0.0015)
    assert result["slippage"] == pytest.approx(0.0005)
    assert result["total_cost"] == pytest.approx(0.003425)


def test_top_k_weights_respect_cap_and_leave_cash() -> None:
    scores = pd.Series({"A": 3.0, "B": 2.0, "C": 1.0})
    weights = top_k_equal_weights(scores, top_k=2, max_weight=0.4, allow_cash=True)
    assert weights.to_dict() == {"A": 0.4, "B": 0.4, "C": 0.0}
    assert weights.sum() == pytest.approx(0.8)
