"""Sequential or multi-process execution on one machine (the reference backend)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.base import clone


def _fit_one(args):
    g, template, X, y = args
    return g, clone(template).fit(X, y)


class LocalBackend:
    """``n_jobs=1`` runs sequentially (the baseline for scaling measurements)."""

    def __init__(self, n_jobs: int = 1):
        self.n_jobs = n_jobs

    def map_runs(self, fn: Callable[[str, str], pd.DataFrame], items: Iterable[tuple[str, str]]
                 ) -> pd.DataFrame:
        """Apply ``fn(run_id, path) -> cycle table`` to every run and concatenate."""
        items = list(items)
        if self.n_jobs == 1:
            parts = [fn(r, p) for r, p in items]
        else:
            with ProcessPoolExecutor(self.n_jobs) as ex:
                parts = list(ex.map(fn, *zip(*items, strict=True)))
        parts = [p for p in parts if p is not None and len(p)]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def fit_groups(self, X, y, labels, template) -> dict:
        """Fit ``clone(template)`` on the rows of each label."""
        X, y, labels = np.asarray(X), np.asarray(y), np.asarray(labels)
        jobs = [(int(g), template, X[labels == g], y[labels == g]) for g in np.unique(labels)]
        if self.n_jobs == 1:
            return dict(_fit_one(j) for j in jobs)
        with ProcessPoolExecutor(self.n_jobs) as ex:
            return dict(ex.map(_fit_one, jobs))
