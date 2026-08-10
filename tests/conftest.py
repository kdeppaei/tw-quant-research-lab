from __future__ import annotations

import pandas as pd
import pytest

from tw_quant_lab.data import generate_synthetic_ohlcv


@pytest.fixture
def synthetic_ohlcv() -> pd.DataFrame:
    return generate_synthetic_ohlcv(
        ["0050.TW", "1101.TW", "2330.TW", "2454.TW"],
        periods=180,
        seed=7,
        benchmark="0050.TW",
    )
