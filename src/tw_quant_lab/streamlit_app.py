"""Streamlit entry point for the interactive research dashboard."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from tw_quant_lab.streamlit_ui import render_app


def _default_input() -> str:
    configured = os.environ.get("TW_QUANT_DASHBOARD_INPUT")
    if configured:
        return configured
    real_data = Path("reports/real_data_generated")
    return str(real_data if real_data.exists() else Path("reports/generated"))


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input", default=_default_input())
    args, _ = parser.parse_known_args()
    render_app(args.input)


if __name__ == "__main__":
    main()
