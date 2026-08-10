"""Command-line entry point for reproducible sample or Yahoo data preparation."""

from __future__ import annotations

import argparse
from pathlib import Path

from tw_quant_lab.config import load_config
from tw_quant_lab.data import download_yahoo_ohlcv, generate_synthetic_ohlcv, save_ohlcv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--source", choices=("sample", "yahoo"), default=None)
    parser.add_argument("--end", default=None, help="Exclusive Yahoo end date")
    parser.add_argument("--output", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    source = args.source or config.data.source
    output = Path(args.output or config.data.path)
    if source == "sample":
        frame = generate_synthetic_ohlcv(
            config.data.symbols,
            start=config.data.start,
            periods=config.data.periods,
            seed=config.data.random_seed,
            benchmark=config.data.benchmark,
        )
        label = "deterministic synthetic data"
    else:
        frame = download_yahoo_ohlcv(
            config.data.symbols, start=config.data.start, end=args.end or config.data.end
        )
        label = "Yahoo Finance daily data"
    saved = save_ohlcv(frame, output)
    print(f"Saved {len(frame):,} rows of {label} to {saved}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
