"""Taiwan Equity Quantitative Research Lab."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tw-quant-research-lab")
except PackageNotFoundError:  # pragma: no cover - source checkout without installation
    __version__ = "0.0.0"

__all__ = ["__version__"]
