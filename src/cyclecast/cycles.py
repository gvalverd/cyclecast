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


MODULE_FLOWS = ("e1_flow", "e2_flow", "e3_flow")


def module_cycle_table(df: pd.DataFrame, run: str | None = None,
                       modules: tuple[str, ...] = MODULE_FLOWS, flow_threshold: float = 3.0,
                       min_duration_s: float = 120.0, edge_frac: float = 0.15,
                       skip_s: float = 60.0) -> pd.DataFrame:
    """One row per filtration cycle **of each module**.

    Multi-module skids often backwash one module while the others keep filtering, so
    the system-level cycles of :func:`cycle_table` interleave modules. Here a module's
    cycle is a contiguous stretch with its own inflow above ``flow_threshold`` gpm, and
    its resistance index uses its own flow: modules in parallel share the
    transmembrane pressure, so ``r = tmp * mu(T)/mu(20) / flow_module``.
    """
    d = df.copy()
    d["tmp"] = d["uf_inlet_p"] - d["uf_filtrate_p"]
    mu = pd.Series(water_viscosity(d["temperature"]) / water_viscosity(20.0)
                   if "temperature" in d else 1.0, index=d.index)
    rows = []
    t = d["elapsed_s"].to_numpy(float)
    for m in modules:
        if m not in d or d[m].fillna(0).max() < flow_threshold:
            continue
        act = d[m].fillna(0).to_numpy() > flow_threshold
        start = act & ~np.r_[False, act[:-1]]
        seg = np.where(act, np.cumsum(start), 0)
        k = 0
        for s in np.unique(seg[seg > 0]):
            idx = np.flatnonzero(seg == s)
            if t[idx[-1]] - t[idx[0]] < min_duration_s:
                continue
            g = d.iloc[idx]
            g2 = g[g["elapsed_s"] - g["elapsed_s"].iloc[0] >= skip_s]
            if len(g2) < 3:
                g2 = g
            r = g2["tmp"] * mu.loc[g2.index] / g2[m].where(g2[m] > 0)
            n = max(1, int(round(edge_frac * len(g2))))
            k += 1
            row = dict(module=m.split("_")[0], mcycle=k, start_s=float(t[idx[0]]),
                       duration_s=float(t[idx[-1]] - t[idx[0]]), n_obs=len(idx),
                       flow=float(g2[m].median()),
                       tmp_start=_edge(g2["tmp"], n, False), tmp_end=_edge(g2["tmp"], n, True),
                       r_start=_edge(r, n, False), r_end=_edge(r, n, True))
            for col in ("temperature", "turbidity", "coagulant_dose", "feed_flow"):
                if col in g2:
                    row[col] = float(g2[col].median())
            if "time" in g:
                row["time"] = g["time"].iloc[0]
            rows.append(row)
    mt = pd.DataFrame(rows)
    if mt.empty:
        return mt
    mt = mt.sort_values(["module", "mcycle"]).reset_index(drop=True)
    mt["r_fouling"] = mt["r_end"] - mt["r_start"]
    mt["r_rate"] = mt["r_fouling"] / (mt["duration_s"] / 3600.0)
    g = mt.groupby("module")
    mt["r_recovery"] = g["r_end"].shift(1) - mt["r_start"]
    mt["backwash_eff"] = g["r_end"].shift(1) / mt["r_start"]   # >1: backwash removed resistance
    if run is not None:
        mt.insert(0, "run", run)
        mt.insert(1, "unit", run + ":" + mt["module"])
    return mt


SIGNATURE_VARS = ("r", "tmp", "flow", "temperature", "turbidity")


def _window_signature(t_min: np.ndarray, V: dict[str, np.ndarray], prefix: str) -> dict:
    """Parameters of the stochastic process over a window, without absolute levels:
    drift (OLS slope per minute), diffusion (std of increments per sqrt-minute),
    persistence (lag-1 autocorrelation of increments), relative drift of the
    resistance and cross-correlation of resistance increments with each variable."""
    out = {}
    dt = np.diff(t_min)
    dt[dt <= 0] = np.nan
    inc = {}
    for v, x in V.items():
        ok = np.isfinite(x)
        if ok.sum() < 5:
            continue
        tt, xx = t_min[ok], x[ok]
        slope = np.polyfit(tt - tt[0], xx, 1)[0] if np.ptp(tt) > 0 else np.nan
        d = np.diff(x) / np.sqrt(dt)
        d = d[np.isfinite(d)]
        inc[v] = np.diff(x)
        out[f"{prefix}{v}_drift"] = float(slope)
        out[f"{prefix}{v}_diff"] = float(np.std(d)) if len(d) > 2 else np.nan
        out[f"{prefix}{v}_ac1"] = (float(np.corrcoef(d[:-1], d[1:])[0, 1])
                                   if len(d) > 4 and np.std(d) > 0 else np.nan)
    if "r" in V and np.isfinite(V["r"]).sum() >= 5:
        r0 = np.nanmedian(V["r"][: max(3, len(V["r"]) // 10)])
        out[f"{prefix}r_rel_drift"] = out.get(f"{prefix}r_drift", np.nan) / r0 if r0 else np.nan
        for v in V:
            if v != "r" and v in inc and "r" in inc:
                a, b = inc["r"], inc[v]
                ok = np.isfinite(a) & np.isfinite(b)
                out[f"{prefix}xc_r_{v}"] = (float(np.corrcoef(a[ok], b[ok])[0, 1])
                                            if ok.sum() > 4 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0
                                            else np.nan)
    return out


def module_cycle_signatures(df: pd.DataFrame, run: str | None = None,
                            windows_min: tuple[float, ...] = (3, 5, 10, 20),
                            modules: tuple[str, ...] = MODULE_FLOWS, flow_threshold: float = 3.0,
                            min_duration_s: float = 120.0, skip_s: float = 30.0) -> pd.DataFrame:
    """Signature of the **first T minutes** of each module cycle, for every T in
    ``windows_min``: the same window length for every cycle, so that the signature
    cannot encode the cycle's length. Columns ``w{T}_<var>_<param>``; a window is
    left empty when the cycle is shorter than ``skip_s + T``. Rows align with
    :func:`module_cycle_table` (same ``module`` and ``mcycle``)."""
    d = df.copy()
    d["tmp"] = d["uf_inlet_p"] - d["uf_filtrate_p"]
    mu = pd.Series(water_viscosity(d["temperature"]) / water_viscosity(20.0)
                   if "temperature" in d else 1.0, index=d.index)
    t = d["elapsed_s"].to_numpy(float)
    rows = []
    for m in modules:
        if m not in d or d[m].fillna(0).max() < flow_threshold:
            continue
        act = d[m].fillna(0).to_numpy() > flow_threshold
        start = act & ~np.r_[False, act[:-1]]
        seg = np.where(act, np.cumsum(start), 0)
        k = 0
        for s in np.unique(seg[seg > 0]):
            idx = np.flatnonzero(seg == s)
            if t[idx[-1]] - t[idx[0]] < min_duration_s:
                continue
            k += 1
            g = d.iloc[idx]
            rel = (g["elapsed_s"].to_numpy(float) - t[idx[0]] - skip_s) / 60.0
            row = {"module": m.split("_")[0], "mcycle": k}
            V_all = {"r": (g["tmp"] * mu.loc[g.index] / g[m].where(g[m] > 0)).to_numpy(float),
                     "tmp": g["tmp"].to_numpy(float), "flow": g[m].to_numpy(float)}
            for v in ("temperature", "turbidity"):
                if v in g:
                    V_all[v] = g[v].to_numpy(float)
            for T in windows_min:
                w = (rel >= 0) & (rel <= T)
                if rel.max() < T or w.sum() < 5:
                    continue
                row.update(_window_signature(rel[w], {v: x[w] for v, x in V_all.items()},
                                             prefix=f"w{T:g}_"))
            rows.append(row)
    out = pd.DataFrame(rows)
    if run is not None and len(out):
        out.insert(0, "run", run)
        out.insert(1, "unit", run + ":" + out["module"])
    return out


def module_cycle_trajectories(df: pd.DataFrame, run: str | None = None, step_s: float = 60.0,
                              modules: tuple[str, ...] = MODULE_FLOWS, flow_threshold: float = 3.0,
                              min_duration_s: float = 120.0, skip_s: float = 30.0) -> pd.DataFrame:
    """Within-cycle trajectories of each module cycle on a regular grid.

    Long format, one row per (module cycle, grid step): ``t_min`` from the start of the
    cycle (after ``skip_s`` of ramp-up), the module resistance index ``r`` and the
    exogenous variables (``tmp``, ``flow``, ``temperature``, ``turbidity``), each the
    median of the raw samples in the step. Each cycle is one realisation of the
    stochastic process of its regime; the rows feed pooled autoregressive models.
    """
    d = df.copy()
    d["tmp"] = d["uf_inlet_p"] - d["uf_filtrate_p"]
    mu = pd.Series(water_viscosity(d["temperature"]) / water_viscosity(20.0)
                   if "temperature" in d else 1.0, index=d.index)
    t = d["elapsed_s"].to_numpy(float)
    parts = []
    for m in modules:
        if m not in d or d[m].fillna(0).max() < flow_threshold:
            continue
        act = d[m].fillna(0).to_numpy() > flow_threshold
        start = act & ~np.r_[False, act[:-1]]
        seg = np.where(act, np.cumsum(start), 0)
        k = 0
        for s in np.unique(seg[seg > 0]):
            idx = np.flatnonzero(seg == s)
            if t[idx[-1]] - t[idx[0]] < min_duration_s:
                continue
            k += 1
            g = d.iloc[idx]
            rel = g["elapsed_s"].to_numpy(float) - t[idx[0]] - skip_s
            keep = rel >= 0
            if keep.sum() < 3:
                continue
            g = g[keep]
            step = np.floor(rel[keep] / step_s).astype(int)
            cols = {"r": (g["tmp"] * mu.loc[g.index] / g[m].where(g[m] > 0)).to_numpy(float),
                    "tmp": g["tmp"].to_numpy(float), "flow": g[m].to_numpy(float)}
            for v in ("temperature", "turbidity"):
                if v in g:
                    cols[v] = g[v].to_numpy(float)
            gr = pd.DataFrame(cols).groupby(step).median()
            gr.index.name = "step"
            gr = gr.reset_index()
            gr.insert(0, "mcycle", k)
            gr.insert(0, "module", m.split("_")[0])
            gr["t_min"] = (gr["step"] + 0.5) * step_s / 60.0
            parts.append(gr)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    if run is not None:
        out.insert(0, "run", run)
        out.insert(1, "unit", run + ":" + out["module"])
    return out
