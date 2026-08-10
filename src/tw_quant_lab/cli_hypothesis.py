"""Run the registered lower-turnover hypothesis on development data only."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from tw_quant_lab.config import load_config
from tw_quant_lab.data import align_complete_calendar, load_ohlcv
from tw_quant_lab.hypotheses import compare_momentum_rebalance_frequencies
from tw_quant_lab.portfolio import TransactionCostModel
from tw_quant_lab.reporting import save_frequency_hypothesis_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hypothesis", default="configs/lower_turnover_hypothesis.yaml")
    args = parser.parse_args(argv)
    with Path(args.hypothesis).open(encoding="utf-8") as handle:
        hypothesis = yaml.safe_load(handle)
    required = {
        "data_config",
        "analysis_start",
        "analysis_end_exclusive",
        "frequencies",
        "output_dir",
    }
    missing = required - set(hypothesis)
    if missing:
        raise ValueError(f"Missing hypothesis settings: {sorted(missing)}")
    config = load_config(hypothesis["data_config"])
    raw = load_ohlcv(config.data.path)
    market, _ = align_complete_calendar(
        raw, minimum_symbol_coverage=config.data.minimum_symbol_coverage
    )
    comparison = compare_momentum_rebalance_frequencies(
        market,
        benchmark=config.data.benchmark,
        analysis_start=hypothesis["analysis_start"],
        analysis_end_exclusive=hypothesis["analysis_end_exclusive"],
        frequencies=hypothesis["frequencies"],
        top_k=config.portfolio.top_k,
        max_weight=config.portfolio.max_weight,
        allow_cash=config.portfolio.allow_cash,
        cost_model=TransactionCostModel(
            commission_bps=config.costs.commission_bps,
            sell_tax_bps=config.costs.sell_tax_bps,
            slippage_bps=config.costs.slippage_bps,
        ),
        annualization_factor=config.backtest.annualization_factor,
        risk_free_rate=config.backtest.risk_free_rate,
    )
    save_frequency_hypothesis_report(
        comparison.results,
        comparison.metrics,
        comparison.signal_counts,
        hypothesis["output_dir"],
        hypothesis["analysis_start"],
        hypothesis["analysis_end_exclusive"],
    )
    for name, values in comparison.metrics.items():
        print(
            f"{name}: return={float(values['total_return']):.2%}, "
            f"turnover={float(values['turnover']):.2f}, "
            f"cost={float(values['transaction_cost']):.2f}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
