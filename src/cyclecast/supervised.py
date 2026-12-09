"""Turn a per-cycle table into a supervised forecasting problem without leakage.

Every feature for target cycle ``c + h`` uses only cycles ``<= c`` of the same unit
(run). Lags never cross a unit boundary, so a cleaning or restart resets history.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def make_supervised(cycles: pd.DataFrame, target: str, features: Sequence[str] | None = None,
                    lags: int = 3, horizon: int = 1, unit: str = "run",
                    order: str = "cycle", keep: Sequence[str] = ()) -> pd.DataFrame:
    """Return a frame with lagged features ``<col>_lag{k}`` and ``y`` (target h ahead).

    ``keep`` lists columns known in advance for the target cycle (e.g. the set point
    of the operating protocol) that are copied as they are, without lag.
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
    out["target_cycle"] = g[order].shift(-horizon)
    out = out.dropna().reset_index(drop=True)
    return out


def feature_columns(sup: pd.DataFrame, unit: str = "run", order: str = "cycle") -> list[str]:
    drop = {unit, order, "y", "y_persist", "target_cycle"}
    return [c for c in sup.columns if c not in drop]
