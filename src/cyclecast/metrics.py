"""Forecast accuracy metrics and the Diebold-Mariano test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def rmse(y_true, y_pred) -> float:
    e = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.sqrt(np.mean(e**2)))


def mae(y_true, y_pred) -> float:
    e = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.mean(np.abs(e)))


def mase(y_true, y_pred, y_naive) -> float:
    """MAE scaled by the MAE of a naive (persistence) forecast on the same points."""
    denom = mae(y_true, y_naive)
    return float(mae(y_true, y_pred) / denom) if denom > 0 else float("nan")


@dataclass(frozen=True)
class DMResult:
    statistic: float
    pvalue: float
    mean_loss_diff: float
    n: int
    horizon: int

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (f"DM={self.statistic:.3f} p={self.pvalue:.4f} "
                f"mean(dL)={self.mean_loss_diff:.4g} n={self.n} h={self.horizon}")


def diebold_mariano(e1, e2, h: int = 1, power: int = 2,
                    alternative: str = "two-sided") -> DMResult:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    ``e1`` and ``e2`` are forecast errors of two competing models on the same targets.
    The loss is ``|e|**power``. ``alternative="less"`` tests whether model 1 has
    lower expected loss than model 2. Autocovariances up to lag ``h-1`` enter the
    long-run variance, as in the original test for ``h``-step forecasts.
    """
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    if e1.shape != e2.shape:
        raise ValueError("e1 and e2 must have the same shape")
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = d.size
    if n < 3:
        raise ValueError("need at least 3 paired errors")
    dbar = d.mean()
    dc = d - dbar
    gamma = [np.dot(dc[k:], dc[: n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        var = gamma[0] / n
    dm = dbar / np.sqrt(var) if var > 0 else 0.0
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(dm * hln)
    df = n - 1
    if alternative == "two-sided":
        p = 2 * stats.t.sf(abs(stat), df)
    elif alternative == "less":
        p = stats.t.cdf(stat, df)
    elif alternative == "greater":
        p = stats.t.sf(stat, df)
    else:
        raise ValueError("alternative must be 'two-sided', 'less' or 'greater'")
    return DMResult(stat, float(p), float(dbar), n, h)
