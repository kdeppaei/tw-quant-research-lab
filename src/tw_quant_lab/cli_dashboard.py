"""Generate a self-contained HTML research dashboard that opens without a server."""

from __future__ import annotations

import argparse

from tw_quant_lab.dashboard import build_dashboard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="reports/generated")
    parser.add_argument("--output", default="reports/dashboard/index.html")
    parser.add_argument("--title", default="Taiwan Equity Quantitative Research Lab")
    args = parser.parse_args(argv)
    output = build_dashboard(args.input, args.output, args.title)
    print(f"Dashboard written to {output.resolve()}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
