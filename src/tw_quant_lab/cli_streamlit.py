"""Launch the interactive Streamlit research dashboard."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="Generated report directory")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--headless", action="store_true", help="Do not open a browser")
    args = parser.parse_args(argv)

    app_path = Path(__file__).with_name("streamlit_app.py")
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
        "--server.headless",
        str(args.headless).lower(),
    ]
    if args.input:
        command.extend(["--", "--input", args.input])
    return subprocess.call(command)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
