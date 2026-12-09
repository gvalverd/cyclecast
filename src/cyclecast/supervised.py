"""Turn a per-cycle table into a supervised forecasting problem without leakage.

Every feature for target cycle ``c + h`` uses only cycles ``<= c`` of the same unit
(run). Lags never cross a unit boundary, so a cleaning or restart resets history.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def make_supervised(cycles: pd.DataFrame, target: str, features: Sequence[str] | None = None,
                    lags: int = 3, horizon: int = 1, unit: str = "run",
                    order: str = "cycle", keep: Sequence[str] = (),
                    delta: bool = False) -> pd.DataFrame:
    """Return a frame with lagged features ``<col>_lag{k}`` and ``y`` (target h ahead).

    ``keep`` lists columns known in advance for the target cycle (e.g. the set point
    of the operating protocol) that are copied as they are, without lag.

    ``delta=True`` makes the problem level-free, for units whose levels differ (each
    membrane module has its own resistance): ``y`` becomes the change from the last
    observed value, and every feature gets differences ``<col>_diff{k} = lag0 - lag{k}``.
    The level forecast is ``y_persist + prediction``; ``y_level`` keeps the true level.
    """
    features = list(features) if features is not None else [target]
    df = cycles.sort_values([unit, order]).reset_index(drop=True)
    g = df.groupby(unit, sort=False)
    out = df[[unit, order, *keep]].copy()
    for col in features:
        for k in range(lags):
            out[f"{col}_lag{k}"] = g[col].shift(k)
    out["y"] = g[target].shift(-horizon)
    out["y_persist"] = df[target]  # persistence forecast: last observed value
    if delta:
        for col in features:
            for k in range(1, lags):
                out[f"{col}_diff{k}"] = out[f"{col}_lag0"] - out[f"{col}_lag{k}"]
        out["y_level"] = out["y"]
        out["y"] = out["y"] - out["y_persist"]
    out["target_cycle"] = g[order].shift(-horizon)
    out = out.dropna().reset_index(drop=True)
    return out


def feature_columns(sup: pd.DataFrame, unit: str = "run", order: str = "cycle") -> list[str]:
    drop = {unit, order, "y", "y_persist", "y_level", "target_cycle"}
    return [c for c in sup.columns if c not in drop]
