"""Forecasters: baselines and the cycle-regime model (cluster, then one model per group).

All estimators follow the scikit-learn API (``fit``/``predict``) and take plain
feature matrices, so they work with :mod:`cyclecast.validation` and with any
backend in :mod:`cyclecast.backends`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def default_regressor():
    return make_pipeline(StandardScaler(), SVR(C=1.0, epsilon=0.01))


class Persistence(BaseEstimator, RegressorMixin):
    """Predicts the last observed value of the target (column ``col``)."""

    def __init__(self, col: int = 0):
        self.col = col

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return np.asarray(X, float)[:, self.col]


class GlobalModel(BaseEstimator, RegressorMixin):
    """One regressor trained on every cycle, ignoring regimes."""

    def __init__(self, regressor=None):
        self.regressor = regressor

    def fit(self, X, y):
        self.model_ = clone(self.regressor or default_regressor()).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class CycleRegimeForecaster(BaseEstimator, RegressorMixin):
    """Cluster cycles by a representation of their recent dynamics, then fit one
    regressor per cluster.

    Parameters
    ----------
    n_clusters: number of regimes ``k``; ``"auto"`` picks it from ``k_range`` by
        silhouette on the training representation.
    represent: columns of ``X`` used for clustering (default: all). Use only
        information available before the target cycle.
    regressor: template regressor cloned for each group.
    min_group: groups with fewer training rows fall back to the global model.
    fit_groups: optional callable ``(X, y, labels, template) -> dict[label, model]``
        used to train the per-group models; a distributed backend plugs in here.
    """

    def __init__(self, n_clusters="auto", k_range=(2, 3, 4, 5, 6), represent=None,
                 regressor=None, min_group: int = 20, random_state: int = 0,
                 fit_groups: Callable | None = None):
        self.n_clusters = n_clusters
        self.k_range = k_range
        self.represent = represent
        self.regressor = regressor
        self.min_group = min_group
        self.random_state = random_state
        self.fit_groups = fit_groups

    def _rep(self, X):
        X = np.asarray(X, float)
        return X if self.represent is None else X[:, list(self.represent)]

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        R = self._rep(X)
        self.scaler_ = StandardScaler().fit(R)
        Z = self.scaler_.transform(R)
        k = self.n_clusters
        if k == "auto":
            k = select_k(Z, self.k_range, self.random_state).best_k
        self.k_ = int(k)
        self.clusterer_ = KMeans(self.k_, n_init=10, random_state=self.random_state).fit(Z)
        labels = self.clusterer_.labels_
        template = self.regressor or default_regressor()
        self.global_ = clone(template).fit(X, y)
        fitter = self.fit_groups or _fit_groups_local
        models = fitter(X, y, labels, template)
        counts = np.bincount(labels, minlength=self.k_)
        self.models_ = {g: m for g, m in models.items() if counts[g] >= self.min_group}
        self.group_sizes_ = counts
        return self

    def assign(self, X) -> np.ndarray:
        return self.clusterer_.predict(self.scaler_.transform(self._rep(X)))

    def predict(self, X):
        X = np.asarray(X, float)
        labels = self.assign(X)
        out = self.global_.predict(X)
        for g, m in self.models_.items():
            mask = labels == g
            if mask.any():
                out[mask] = m.predict(X[mask])
        return out


def _fit_groups_local(X, y, labels, template):
    return {int(g): clone(template).fit(X[labels == g], y[labels == g])
            for g in np.unique(labels)}


@dataclass
class KSelection:
    best_k: int
    silhouette: dict = field(default_factory=dict)


def select_k(Z, k_range=(2, 3, 4, 5, 6), random_state: int = 0,
             sample: int = 5000) -> KSelection:
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(Z), size=min(sample, len(Z)), replace=False)
    scores = {}
    for k in k_range:
        if k >= len(idx):
            continue
        lab = KMeans(k, n_init=10, random_state=random_state).fit_predict(Z[idx])
        scores[k] = float(silhouette_score(Z[idx], lab))
    best = max(scores, key=scores.get)
    return KSelection(best, scores)


def cluster_stability(Z, k: int, n_boot: int = 20, frac: float = 0.8,
                      random_state: int = 0) -> float:
    """Mean adjusted Rand index between clusterings of bootstrap subsamples,
    compared on the rows they share. Near 1 = stable regimes."""
    rng = np.random.default_rng(random_state)
    n = len(Z)
    ref = KMeans(k, n_init=10, random_state=random_state).fit(Z)
    aris = []
    for b in range(n_boot):
        idx = rng.choice(n, size=int(frac * n), replace=False)
        km = KMeans(k, n_init=10, random_state=random_state + b + 1).fit(Z[idx])
        aris.append(adjusted_rand_score(ref.labels_[idx], km.labels_))
    return float(np.mean(aris))
