"""Typed configuration for experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    source: str = "sample"
    path: str = "data/sample/synthetic_ohlcv.csv"
    benchmark: str = "0050.TW"
    symbols: tuple[str, ...] = (
        "0050.TW",
        "1101.TW",
        "1216.TW",
        "1301.TW",
        "2303.TW",
        "2330.TW",
        "2454.TW",
        "2881.TW",
        "2882.TW",
    )
    start: str = "2022-01-03"
    end: str | None = None
    periods: int = 520
    random_seed: int = 42
    minimum_symbol_coverage: float = 0.95


@dataclass(frozen=True)
class TargetConfig:
    horizon: int = 5


@dataclass(frozen=True)
class PortfolioConfig:
    top_k: int = 3
    max_weight: float = 0.35
    allow_cash: bool = True


@dataclass(frozen=True)
class CostConfig:
    commission_bps: float = 14.25
    sell_tax_bps: float = 30.0
    slippage_bps: float = 5.0


@dataclass(frozen=True)
class BacktestConfig:
    rebalance_frequency: str = "W-FRI"
    annualization_factor: int = 252
    risk_free_rate: float = 0.0


@dataclass(frozen=True)
class ModelConfig:
    min_train_dates: int = 504
    prediction_window_dates: int = 63
    random_state: int = 42


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    output_dir: str = "reports/generated"


def _construct(cls: type[Any], values: dict[str, Any] | None) -> Any:
    values = dict(values or {})
    if cls is DataConfig and "symbols" in values:
        values["symbols"] = tuple(values["symbols"])
    return cls(**values)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment configuration without silently accepting unknown keys."""
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    allowed = {"data", "target", "portfolio", "costs", "backtest", "model", "output_dir"}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
    return ExperimentConfig(
        data=_construct(DataConfig, raw.get("data")),
        target=_construct(TargetConfig, raw.get("target")),
        portfolio=_construct(PortfolioConfig, raw.get("portfolio")),
        costs=_construct(CostConfig, raw.get("costs")),
        backtest=_construct(BacktestConfig, raw.get("backtest")),
        model=_construct(ModelConfig, raw.get("model")),
        output_dir=raw.get("output_dir", "reports/generated"),
    )
