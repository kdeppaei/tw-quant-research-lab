"""Chronological and expanding-window split utilities."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChronologicalSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def chronological_split(
    n_samples: int, train_fraction: float = 0.6, validation_fraction: float = 0.2
) -> ChronologicalSplit:
    """Create ordered train/validation/test positions with no shuffling."""
    if n_samples < 3:
        raise ValueError("At least three samples are required")
    if not 0 < train_fraction < 1 or not 0 <= validation_fraction < 1:
        raise ValueError("Split fractions are outside their valid ranges")
    train_end = int(n_samples * train_fraction)
    validation_end = train_end + int(n_samples * validation_fraction)
    if train_end < 1 or validation_end >= n_samples:
        raise ValueError("Split fractions leave an empty partition")
    indices = np.arange(n_samples)
    return ChronologicalSplit(
        train=indices[:train_end],
        validation=indices[train_end:validation_end],
        test=indices[validation_end:],
    )


class ExpandingWindowSplitter:
    """Yield expanding train windows followed by untouched test windows."""

    def __init__(self, min_train_size: int, test_size: int, step_size: int | None = None):
        if min_train_size < 1 or test_size < 1:
            raise ValueError("Window sizes must be positive")
        self.min_train_size = min_train_size
        self.test_size = test_size
        self.step_size = step_size or test_size
        if self.step_size < 1:
            raise ValueError("step_size must be positive")

    def split(self, samples: object) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n_samples = len(samples)  # type: ignore[arg-type]
        train_end = self.min_train_size
        while train_end + self.test_size <= n_samples:
            yield np.arange(train_end), np.arange(train_end, train_end + self.test_size)
            train_end += self.step_size

    def get_n_splits(self, samples: object) -> int:
        return sum(1 for _ in self.split(samples))
