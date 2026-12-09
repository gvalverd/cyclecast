"""Synthetic fouling logs with known regimes, for tests and scaling benchmarks.

Each run alternates filtration and backwash. Resistance grows within a cycle at a
rate set by the run's regime; the backwash removes a regime-dependent share of it,
so the irreversible part accumulates cycle after cycle. Cycle length varies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGIMES = {  # (fouling rate per minute, share recovered by backwash, cycle minutes)
    0: (0.0010, 0.90, (14, 21)),
    1: (0.0030, 0.75, (10, 15)),
    2: (0.0060, 0.60, (6, 10)),
}


def make_run(seed: int, regime: int | None = None, n_cycles: int = 40, dt_s: float = 60.0,
             noise: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    regime = int(rng.integers(len(REGIMES))) if regime is None else regime
    rate, recov, (lo, hi) = REGIMES[regime]
    r_irrev, rows, t = 0.30, [], 0.0
    temp = rng.uniform(14, 22)
    for _ in range(n_cycles):
        r = r_irrev
        minutes = int(rng.integers(lo, hi + 1))
        for _m in range(int(minutes * 60 / dt_s)):
            flow = 19 + rng.normal(0, 0.2)
            r += rate * dt_s / 60
            tmp = r * flow * 1.0
            rows.append((t, flow, 0.0, 10 + tmp + rng.normal(0, noise * 3), 10.0, temp))
            t += dt_s
        for _b in range(max(1, int(75 / dt_s))):
            rows.append((t, 0.0, 30.0, 2.0, 2.0, temp))
            t += dt_s
        r_irrev = r_irrev + (r - r_irrev) * (1 - recov)
    df = pd.DataFrame(rows, columns=["elapsed_s", "feed_flow", "backwash_flow",
                                     "uf_inlet_p", "uf_filtrate_p", "temperature"])
    df.attrs["regime"] = regime
    return df


def synthetic_cycle_table(run: str, seed: str, n_cycles: int = 12) -> pd.DataFrame:
    """Map step for synthetic runs (``seed`` plays the role of the file path); used by
    the backend tests and the scaling benchmark."""
    from .cycles import cycle_table, segment_cycles
    return cycle_table(segment_cycles(make_run(int(seed), n_cycles=n_cycles)), run=run)


def make_runs(n_runs: int = 12, seed: int = 0, **kw) -> dict[str, pd.DataFrame]:
    return {f"run{i:04d}": make_run(seed + i, **kw) for i in range(n_runs)}
