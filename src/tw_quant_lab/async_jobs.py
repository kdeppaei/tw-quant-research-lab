"""Thread-safe background jobs for rerun-based Streamlit applications."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import RLock
from typing import Any
from uuid import uuid4

import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobSnapshot:
    """Serializable view of a background job without exposing its Future."""

    job_id: str
    status: str
    result: Any = None


class JobManager:
    """Bounded, thread-safe registry backed by a shared executor."""

    def __init__(self, max_workers: int = 2, max_jobs: int = 64) -> None:
        if max_workers < 1 or max_jobs < 1:
            raise ValueError("max_workers and max_jobs must be positive")
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="tw-quant-background",
        )
        self._max_jobs = max_jobs
        self._jobs: dict[str, Future[Any]] = {}
        self._lock = RLock()

    def submit(self, function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> str:
        """Submit work and return immediately with a non-guessable job identifier."""
        with self._lock:
            completed = [job_id for job_id, future in self._jobs.items() if future.done()]
            while len(self._jobs) >= self._max_jobs and completed:
                self._jobs.pop(completed.pop(0), None)
            if len(self._jobs) >= self._max_jobs:
                raise RuntimeError("Background job capacity is full")
            job_id = uuid4().hex
            self._jobs[job_id] = self._executor.submit(function, *args, **kwargs)
            return job_id

    def snapshot(self, job_id: str) -> JobSnapshot:
        """Return current state while keeping exception details in server logs only."""
        with self._lock:
            future = self._jobs.get(job_id)
        if future is None:
            return JobSnapshot(job_id=job_id, status="missing")
        if not future.done():
            return JobSnapshot(job_id=job_id, status="running")
        try:
            return JobSnapshot(job_id=job_id, status="completed", result=future.result())
        except Exception:
            LOGGER.exception("Background job %s failed", job_id)
            return JobSnapshot(job_id=job_id, status="failed")

    def shutdown(self, *, wait: bool = True) -> None:
        """Release worker threads; intended for tests and controlled process shutdown."""
        self._executor.shutdown(wait=wait, cancel_futures=True)


def monte_carlo_terminal_statistics(
    paths: int,
    sessions: int,
    annual_return: float,
    annual_volatility: float,
    seed: int = 42,
) -> dict[str, float | int]:
    """Run a chunked geometric-Brownian stress simulation without a giant path matrix."""
    if not 1_000 <= paths <= 250_000:
        raise ValueError("paths must be between 1,000 and 250,000")
    if not 2 <= sessions <= 2_520:
        raise ValueError("sessions must be between 2 and 2,520")
    if annual_volatility < 0:
        raise ValueError("annual_volatility cannot be negative")

    generator = np.random.default_rng(seed)
    daily_drift = (annual_return - 0.5 * annual_volatility**2) / 252
    daily_volatility = annual_volatility / np.sqrt(252)
    terminal_returns: list[np.ndarray] = []
    maximum_drawdowns: list[np.ndarray] = []

    for offset in range(0, paths, 4_096):
        chunk_size = min(4_096, paths - offset)
        shocks = generator.normal(
            loc=daily_drift,
            scale=daily_volatility,
            size=(chunk_size, sessions),
        )
        equity = np.exp(np.cumsum(shocks, axis=1))
        peaks = np.maximum(1.0, np.maximum.accumulate(equity, axis=1))
        terminal_returns.append(equity[:, -1] - 1)
        maximum_drawdowns.append(np.min(equity / peaks - 1, axis=1))

    returns = np.concatenate(terminal_returns)
    drawdowns = np.concatenate(maximum_drawdowns)
    return {
        "paths": paths,
        "p05_return": float(np.quantile(returns, 0.05)),
        "median_return": float(np.median(returns)),
        "p95_return": float(np.quantile(returns, 0.95)),
        "loss_probability": float(np.mean(returns < 0)),
        "median_max_drawdown": float(np.median(drawdowns)),
    }
