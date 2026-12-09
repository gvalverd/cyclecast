"""Cycle segmentation and the per-cycle table.

A *cycle* is one filtration phase between two backwashes. Within a run, cycles are
numbered in order; a run is one continuous log. Each cycle becomes one row with its
duration, flux, pressures and a temperature-corrected resistance index, which is the
degradation signal that the forecasters predict cycle after cycle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def water_viscosity(temp_c):
    """Dynamic viscosity of water in mPa·s (Vogel equation), for temperature correction."""
    t = np.asarray(temp_c, float)
    return 0.02939 * np.exp(507.88 / (t + 273.15 - 149.3))


PSI_TO_PA = 6894.757
GPM_TO_M3S = 6.30902e-5


def resistance_m1(tmp_psi, flow_gpm, temp_c, area_m2: float = 150.0):
    """Hydraulic resistance in m⁻¹ from Darcy's law, R = ΔP / (μ J), with J = Q / A.

    Default area: three inside-out multibore modules of 50 m² each (Gu, UCLA PhD
    thesis, 2017). ``temp_c`` sets the water viscosity.
    """
    mu = water_viscosity(temp_c) * 1e-3  # Pa·s
    j = np.asarray(flow_gpm, float) * GPM_TO_M3S / area_m2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(tmp_psi, float) * PSI_TO_PA / (mu * j)


def segment_cycles(df: pd.DataFrame, bw_threshold: float = 15.0, feed_threshold: float = 5.0,
                   min_duration_s: float = 120.0) -> pd.DataFrame:
    """Label each row with ``phase`` (``filtration``, ``backwash`` or ``idle``) and
    ``cycle`` (1, 2, ... for filtration rows; NaN elsewhere).

    A backwash is any row with ``backwash_flow > bw_threshold`` gpm (the threshold
    used by Khaled et al., arXiv:2602.00659). A filtration cycle is a run of rows with
    ``feed_flow > feed_threshold`` and no backwash; cycles shorter than
    ``min_duration_s`` are discarded as transients.
    """
    out = df.copy()
    bw = out["backwash_flow"].fillna(0).to_numpy() > bw_threshold
    filt = (out["feed_flow"].fillna(0).to_numpy() > feed_threshold) & ~bw
    out["phase"] = np.where(bw, "backwash", np.where(filt, "filtration", "idle"))
    start = filt & ~np.r_[False, filt[:-1]]
    seg = np.cumsum(start)
    seg = np.where(filt, seg, 0)
    t = out["elapsed_s"].to_numpy(float)
    keep = {}
    for s in np.unique(seg[seg > 0]):
        idx = np.flatnonzero(seg == s)
        if t[idx[-1]] - t[idx[0]] >= min_duration_s:
            keep[s] = len(keep) + 1
    out["cycle"] = pd.Series(seg).map(keep).astype(float).to_numpy()
    return out


def _edge(x: pd.Series, n: int, end: bool) -> float:
    x = x.dropna()
    if len(x) == 0:
        return np.nan
    return float((x.iloc[-n:] if end else x.iloc[:n]).median())


def cycle_table(df: pd.DataFrame, run: str | None = None, edge_frac: float = 0.15,
                skip_s: float = 60.0) -> pd.DataFrame:
    """One row per filtration cycle of a segmented run.

    ``tmp`` is the transmembrane pressure ``uf_inlet_p - uf_filtrate_p`` (psi) and
    ``r_index = tmp * mu(T)/mu(20 °C) / feed_flow`` a resistance index corrected for
    temperature and flux (membrane area is constant, so it is proportional to the
    hydraulic resistance). ``*_start`` and ``*_end`` are medians over the first and
    last ``edge_frac`` of the cycle, after skipping the first ``skip_s`` seconds of
    ramp-up. ``r_end - r_start`` is the fouling within the cycle; ``r_start`` against
    the previous cycle's ``r_end`` measures what the backwash recovered.
    """
    if "cycle" not in df:
        df = segment_cycles(df)
    d = df[df["cycle"].notna()].copy()
    d["tmp"] = d["uf_inlet_p"] - d["uf_filtrate_p"]
    mu = water_viscosity(d["temperature"]) / water_viscosity(20.0) if "temperature" in d else 1.0
    d["r_index"] = d["tmp"] * mu / d["feed_flow"].where(d["feed_flow"] > 0)
    rows = []
    for c, g in d.groupby("cycle", sort=True):
        t0 = g["elapsed_s"].iloc[0]
        g2 = g[g["elapsed_s"] - t0 >= skip_s]
        if len(g2) < 3:
            g2 = g
        n = max(1, int(round(edge_frac * len(g2))))
        row = dict(cycle=int(c), start_s=float(t0),
                   duration_s=float(g["elapsed_s"].iloc[-1] - t0),
                   n_obs=len(g),
                   feed_flow=float(g2["feed_flow"].median()),
                   tmp_start=_edge(g2["tmp"], n, False), tmp_end=_edge(g2["tmp"], n, True),
                   r_start=_edge(g2["r_index"], n, False), r_end=_edge(g2["r_index"], n, True))
        for col in ("temperature", "turbidity", "coagulant_dose", "orp", "r0_reported"):
            if col in g2:
                row[col] = float(g2[col].median())
        if "time" in g:
            row["time"] = g["time"].iloc[0]
        rows.append(row)
    ct = pd.DataFrame(rows)
    if ct.empty:
        return ct
    ct["r_fouling"] = ct["r_end"] - ct["r_start"]
    ct["r_rate"] = ct["r_fouling"] / (ct["duration_s"] / 3600.0)  # per hour of filtration
    ct["r_recovery"] = ct["r_end"].shift(1) - ct["r_start"]
    ct["gap_s"] = ct["start_s"] - (ct["start_s"] + ct["duration_s"]).shift(1)
    if run is not None:
        ct.insert(0, "run", run)
    return ct
