"""Walk-forward validation over ordered units (cycles or runs of cycles).

Splits never shuffle: every training fold ends strictly before its test fold, and an
optional ``gap`` of units is left between them to absorb autocorrelation.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass
class WalkForward:
    """Expanding (or sliding) window splitter over an ordered key.

    Parameters
    ----------
    n_splits: number of test folds.
    min_train: minimum number of units in the first training fold.
    test_size: units per test fold (default: the rest split evenly).
    gap: units skipped between train and test.
    max_train: if set, sliding window of at most this many units.
    """

    n_splits: int = 5
    min_train: int = 10
    test_size: int | None = None
    gap: int = 0
    max_train: int | None = None

    def split(self, order_key) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (train_idx, test_idx) row indices.

        ``order_key`` is an array with one value per row giving the unit (e.g. a run
        or cycle id) whose order defines time. Rows of the same unit always fall on
        the same side.
        """
        key = np.asarray(order_key)
        units = _ordered_unique(key)
        n = len(units)
        avail = n - self.min_train - self.gap
        if avail < self.n_splits:
            raise ValueError(f"not enough units ({n}) for {self.n_splits} splits")
        size = self.test_size or avail // self.n_splits
        first_test = n - self.n_splits * size
        pos = {u: i for i, u in enumerate(units)}
        upos = np.array([pos[k] for k in key])
        for s in range(self.n_splits):
            t0 = first_test + s * size
            t1 = t0 + size
            tr_end = t0 - self.gap
            tr_start = 0 if self.max_train is None else max(0, tr_end - self.max_train)
            train = np.where((upos >= tr_start) & (upos < tr_end))[0]
            test = np.where((upos >= t0) & (upos < t1))[0]
            yield train, test

    def get_n_splits(self, *_, **__) -> int:
        return self.n_splits


def _ordered_unique(a: np.ndarray) -> list:
    seen, out = set(), []
    for x in a:
        if x not in seen:
            seen.add(x)
            out.append(x)
    if not all(out[i] <= out[i + 1] for i in range(len(out) - 1)):
        raise ValueError("order_key must be sorted (non-decreasing) in time")
    return out
