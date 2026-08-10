"""Market-data validation, synthetic fixtures, caching, and optional Yahoo download."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REQUIRED_COLUMNS = ("date", "symbol", "open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close")


def normalize_taiwan_symbol(symbol: str) -> str:
    """Normalize a Taiwan ticker while preserving explicit TW/TWO suffixes."""
    value = str(symbol).strip().upper()
    if value.endswith((".TW", ".TWO")):
        return value
    if value.isdigit() and 4 <= len(value) <= 6:
        return f"{value}.TW"
    raise ValueError(f"Unsupported Taiwan symbol: {symbol!r}")


def validate_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted, typed OHLCV frame or raise on ambiguous/bad observations."""
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")

    result = frame.loc[:, REQUIRED_COLUMNS].copy()
    result["date"] = pd.to_datetime(result["date"], errors="raise").dt.tz_localize(None)
    result["symbol"] = result["symbol"].map(normalize_taiwan_symbol)
    for column in (*PRICE_COLUMNS, "volume"):
        result[column] = pd.to_numeric(result[column], errors="raise")

    if result.duplicated(["date", "symbol"]).any():
        duplicates = result.loc[result.duplicated(["date", "symbol"], keep=False)]
        raise ValueError(f"Duplicate date/symbol rows detected: {len(duplicates)}")
    if result[list(PRICE_COLUMNS)].isna().any().any():
        raise ValueError("Price columns may not contain missing values")
    if (result[list(PRICE_COLUMNS)] <= 0).any().any():
        raise ValueError("Prices must be strictly positive")
    if (result["volume"] < 0).any():
        raise ValueError("Volume must be non-negative")
    if (result["high"] < result[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("High price is inconsistent with OHLC values")
    if (result["low"] > result[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Low price is inconsistent with OHLC values")
    return result.sort_values(["date", "symbol"], ignore_index=True)


def align_complete_calendar(
    frame: pd.DataFrame, minimum_symbol_coverage: float = 0.95
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align symbols on their common sessions without imputing prices or zero returns.

    The coverage table is calculated before alignment. Symbols with poor coverage fail
    loudly; isolated asynchronous/missing sessions are removed for every symbol so an
    open-to-open return spans real observed prices on both endpoints.
    """
    if not 0 < minimum_symbol_coverage <= 1:
        raise ValueError("minimum_symbol_coverage must be in (0, 1]")
    clean = validate_ohlcv(frame)
    total_sessions = clean["date"].nunique()
    counts = clean.groupby("symbol")["date"].nunique().sort_index()
    coverage = pd.DataFrame(
        {
            "observed_sessions": counts,
            "total_union_sessions": total_sessions,
            "coverage": counts / total_sessions,
        }
    )
    insufficient = coverage.index[coverage["coverage"].lt(minimum_symbol_coverage)]
    if not insufficient.empty:
        values = coverage.loc[insufficient, "coverage"].round(4).to_dict()
        raise ValueError(f"Symbols below minimum calendar coverage: {values}")

    symbol_count = clean["symbol"].nunique()
    counts_by_date = clean.groupby("date")["symbol"].nunique()
    common_dates = counts_by_date.index[counts_by_date.eq(symbol_count)]
    aligned = clean.loc[clean["date"].isin(common_dates)].reset_index(drop=True)
    if aligned["date"].nunique() < 80:
        raise ValueError("Fewer than 80 complete sessions remain after calendar alignment")
    coverage["common_sessions"] = len(common_dates)
    coverage["dropped_union_sessions"] = total_sessions - len(common_dates)
    return aligned, coverage.reset_index()


def generate_synthetic_ohlcv(
    symbols: Iterable[str],
    start: str = "2022-01-03",
    periods: int = 520,
    seed: int = 42,
    benchmark: str = "0050.TW",
) -> pd.DataFrame:
    """Generate deterministic, correlated data solely for offline tests and demos."""
    normalized = tuple(dict.fromkeys(normalize_taiwan_symbol(item) for item in symbols))
    benchmark = normalize_taiwan_symbol(benchmark)
    if benchmark not in normalized:
        raise ValueError("Benchmark must be included in symbols")
    if periods < 80:
        raise ValueError("At least 80 periods are required for 60-day features")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=periods)
    market_returns = rng.normal(0.00025, 0.009, periods)
    rows: list[pd.DataFrame] = []

    for position, symbol in enumerate(normalized):
        beta = 1.0 if symbol == benchmark else 0.75 + 0.08 * (position % 5)
        idiosyncratic_scale = 0.003 if symbol == benchmark else 0.009
        idiosyncratic = rng.normal(0.0, idiosyncratic_scale, periods)
        drift = 0.00002 * (position - len(normalized) / 2)
        log_returns = beta * market_returns + idiosyncratic + drift
        initial_price = 100.0 if symbol == benchmark else 35.0 + 12.0 * position
        close = initial_price * np.exp(np.cumsum(log_returns))
        overnight = rng.normal(0.0, 0.0025, periods)
        open_price = np.r_[initial_price, close[:-1]] * np.exp(overnight)
        intraday_range = np.abs(rng.normal(0.008, 0.003, periods))
        high = np.maximum(open_price, close) * (1.0 + intraday_range)
        low = np.minimum(open_price, close) * np.maximum(0.5, 1.0 - intraday_range)
        volume = rng.lognormal(mean=15.0 + 0.03 * position, sigma=0.35, size=periods)
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": symbol,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": np.round(volume),
                }
            )
        )
    return validate_ohlcv(pd.concat(rows, ignore_index=True))


def save_ohlcv(frame: pd.DataFrame, path: str | Path) -> Path:
    """Validate and persist OHLCV as CSV or Parquet based on the suffix."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    clean = validate_ohlcv(frame)
    if destination.suffix.lower() == ".parquet":
        clean.to_parquet(destination, index=False)
    elif destination.suffix.lower() == ".csv":
        clean.to_csv(destination, index=False, date_format="%Y-%m-%d")
    else:
        raise ValueError("Data path must end with .csv or .parquet")
    return destination


def load_ohlcv(path: str | Path) -> pd.DataFrame:
    """Load and validate a local CSV or Parquet cache."""
    source = Path(path)
    if source.suffix.lower() == ".parquet":
        frame = pd.read_parquet(source)
    elif source.suffix.lower() == ".csv":
        frame = pd.read_csv(source)
    else:
        raise ValueError("Data path must end with .csv or .parquet")
    return validate_ohlcv(frame)


def download_yahoo_ohlcv(
    symbols: Iterable[str], start: str, end: str | None = None
) -> pd.DataFrame:
    """Download adjusted Yahoo chart data. This path is never used by offline tests.

    Yahoo's adjusted-close factor is applied to all four price columns. The direct chart
    endpoint avoids a curl CA-file issue seen when Windows environment paths contain
    non-ASCII text; normal TLS certificate verification remains enabled.
    """
    start_timestamp = int(datetime.fromisoformat(start).replace(tzinfo=UTC).timestamp())
    end_value = end or datetime.now(tz=UTC).date().isoformat()
    end_timestamp = int(datetime.fromisoformat(end_value).replace(tzinfo=UTC).timestamp())
    frames: list[pd.DataFrame] = []
    for item in symbols:
        symbol = normalize_taiwan_symbol(item)
        response = requests.get(
            f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={
                "period1": start_timestamp,
                "period2": end_timestamp,
                "interval": "1d",
                "events": "history",
            },
            headers={"User-Agent": "Mozilla/5.0 tw-quant-research-lab/0.1"},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        chart = payload.get("chart", {})
        if chart.get("error") or not chart.get("result"):
            raise RuntimeError(
                f"Yahoo returned no chart result for {symbol}: {chart.get('error')}"
            )
        result = chart["result"][0]
        quote = result["indicators"]["quote"][0]
        adjusted = result["indicators"].get("adjclose", [{}])[0].get("adjclose")
        raw = pd.DataFrame(
            {
                "date": pd.to_datetime(result["timestamp"], unit="s", utc=True)
                .tz_convert("Asia/Taipei")
                .tz_localize(None)
                .normalize(),
                "open": quote["open"],
                "high": quote["high"],
                "low": quote["low"],
                "close": quote["close"],
                "volume": quote["volume"],
            }
        )
        if adjusted is not None:
            factor = pd.Series(adjusted, dtype=float) / raw["close"]
            raw.loc[:, PRICE_COLUMNS] = raw.loc[:, PRICE_COLUMNS].mul(factor, axis=0)
        raw["symbol"] = symbol
        raw = raw.dropna(subset=[*PRICE_COLUMNS, "volume"])
        if raw.empty:
            raise RuntimeError(f"Yahoo returned no usable rows for {symbol}")
        frames.append(raw.loc[:, REQUIRED_COLUMNS])
    return validate_ohlcv(pd.concat(frames, ignore_index=True))
