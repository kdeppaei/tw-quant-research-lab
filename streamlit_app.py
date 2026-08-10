"""Community Cloud entry point for the interactive research dashboard."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

main = import_module("tw_quant_lab.streamlit_app").main


if __name__ == "__main__":
    main()
