import numpy as np
import pandas as pd
import pytest

from cyclecast import (
    CycleRegimeForecaster,
    GlobalModel,
    Persistence,
    WalkForward,
    cycle_table,
    diebold_mariano,
    feature_columns,
    make_supervised,
    rmse,
    segment_cycles,
)
from cyclecast.backends import LocalBackend
from cyclecast.synthetic import make_run, make_runs


def table(n_runs=12, seed=0):
    runs = make_runs(n_runs, seed=seed)
    parts = []
    for r, df in runs.items():
        ct = cycle_table(segment_cycles(df), run=r)
        ct["regime"] = df.attrs["regime"]
        parts.append(ct)
    return pd.concat(parts, ignore_index=True)


def test_segmentation_counts_cycles():
    df = make_run(1, regime=0, n_cycles=10)
    seg = segment_cycles(df)
    assert seg["cycle"].max() == 10
    assert set(seg["phase"]) <= {"filtration", "backwash", "idle"}


def test_cycle_table_shows_fouling_and_accumulation():
    ct = cycle_table(segment_cycles(make_run(2, regime=2, n_cycles=15)))
    assert (ct["r_fouling"] > 0).mean() > 0.9           # resistance grows within cycles
    assert ct["r_start"].iloc[-1] > ct["r_start"].iloc[0]  # irreversible part accumulates
    assert ct["duration_s"].nunique() > 1               # cycles are not homogeneous


def test_supervised_has_no_cross_run_leakage():
    ct = table(4)
    sup = make_supervised(ct, target="r_start", features=["r_start", "r_fouling"], lags=2)
    for _, g in sup.groupby("run"):
        assert (g["target_cycle"] > g["cycle"]).all()
    assert "r_start_lag1" in feature_columns(sup)


def test_walkforward_is_ordered_and_disjoint():
    key = np.repeat(np.arange(30), 3)
    wf = WalkForward(n_splits=4, min_train=10, gap=1)
    n = 0
    for tr, te in wf.split(key):
        assert key[tr].max() < key[te].min() - 1
        n += 1
    assert n == 4
    with pytest.raises(ValueError):
        list(WalkForward().split(np.array([3, 1, 2])))


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(0)
    e_good, e_bad = rng.normal(0, 1, 300), rng.normal(0, 2, 300)
    assert diebold_mariano(e_good, e_bad, alternative="less").pvalue < 0.01
    assert diebold_mariano(e_good, e_good + 1e-9).pvalue > 0.5


def test_regimes_are_recovered_and_models_beat_persistence():
    from sklearn.metrics import adjusted_rand_score
    ct = table(18)
    sup = make_supervised(ct, target="r_start", features=["r_start", "r_rate", "duration_s"],
                          lags=2, horizon=1, keep=["regime"])
    cols = [c for c in feature_columns(sup) if c != "regime"]
    order = sup["run"].astype("category").cat.codes
    sup = sup.assign(_o=order).sort_values(["_o", "cycle"])
    X, y = sup[cols].to_numpy(), sup["y"].to_numpy()
    tr = sup["_o"].to_numpy() < 12
    te = ~tr
    rep = [cols.index("r_rate_lag0"), cols.index("duration_s_lag0")]
    reg = CycleRegimeForecaster(n_clusters=3, represent=rep, min_group=10).fit(X[tr], y[tr])
    ari = adjusted_rand_score(sup["regime"].to_numpy(), reg.assign(X))
    assert ari > 0.6                                    # clustering finds the true regimes
    glob = GlobalModel().fit(X[tr], y[tr])
    pers = Persistence(col=cols.index("r_start_lag0")).fit(X[tr], y[tr])
    e = {n: rmse(y[te], m.predict(X[te])) for n, m in
         [("regime", reg), ("global", glob), ("persistence", pers)]}
    # which model wins is the empirical question of the paper, not a unit test;
    # here only that every model runs and the learnt global model beats persistence
    assert all(np.isfinite(v) for v in e.values())
    assert e["global"] < e["persistence"]


def test_local_backend_matches_sequential():
    ct = table(6)
    sup = make_supervised(ct, target="r_start", features=["r_start", "r_fouling"], lags=2)
    X, y = sup[feature_columns(sup)].to_numpy(), sup["y"].to_numpy()
    a = CycleRegimeForecaster(n_clusters=2, min_group=5).fit(X, y).predict(X)
    b = CycleRegimeForecaster(n_clusters=2, min_group=5,
                              fit_groups=LocalBackend(n_jobs=2).fit_groups).fit(X, y).predict(X)
    np.testing.assert_allclose(a, b, rtol=1e-9)


def test_resistance_units():
    from cyclecast.cycles import resistance_m1
    r = resistance_m1(10.0, 20.0, 20.0)  # 10 psi, 20 gpm over 150 m2 at 20 °C
    assert 5e12 < r < 1e13               # order of magnitude of a fouled UF membrane


def test_module_cycles_separate_interleaved_modules():
    from cyclecast import module_cycle_table
    # three modules in rotation: each filters for two slots, then backwashes for one
    rows, t = [], 0.0
    rng = np.random.default_rng(0)
    r = {"e1": 0.3, "e2": 0.5, "e3": 0.7}            # different resistance per module
    for slot in range(30):
        off = ("e1", "e2", "e3")[slot % 3]
        for _ in range(10):
            fl = {m: (0.0 if m == off else 10.0) for m in r}
            tmp = 10 * np.mean([r[m] for m in r if m != off])
            rows.append(dict(elapsed_s=t, feed_flow=20.0, backwash_flow=30.0,
                             uf_inlet_p=10 + tmp + rng.normal(0, .01), uf_filtrate_p=10.0,
                             temperature=20.0, e1_flow=fl["e1"], e2_flow=fl["e2"], e3_flow=fl["e3"]))
            t += 60
    mt = module_cycle_table(pd.DataFrame(rows), run="x")
    assert set(mt["module"]) == {"e1", "e2", "e3"}
    assert mt.groupby("module").size().min() >= 8
    assert mt["duration_s"].median() >= 19 * 60       # a module filters for two slots


def test_delta_framing_reconstructs_levels():
    ct = table(4)
    lev = make_supervised(ct, target="r_start", features=["r_start", "r_rate"], lags=2)
    dl = make_supervised(ct, target="r_start", features=["r_start", "r_rate"], lags=2, delta=True)
    np.testing.assert_allclose(dl["y"] + dl["y_persist"], lev["y"])
    assert "r_start_diff1" in feature_columns(dl) and "y_level" not in feature_columns(dl)


def test_signatures_use_fixed_window_and_no_length():
    from cyclecast import module_cycle_signatures
    rows, t = [], 0.0
    for slot in range(12):
        off = ("e1", "e2", "e3")[slot % 3]
        for i in range(600):                             # 10 min per slot at 1 s
            fl = {m: (0.0 if m == off else 10.0) for m in ("e1", "e2", "e3")}
            rows.append(dict(elapsed_s=t, uf_inlet_p=15 + 0.001 * i, uf_filtrate_p=10.0,
                             temperature=20.0, e1_flow=fl["e1"], e2_flow=fl["e2"], e3_flow=fl["e3"]))
            t += 1
    sig = module_cycle_signatures(pd.DataFrame(rows), run="x", windows_min=(3, 30))
    assert "w3_r_drift" in sig and sig["w3_r_drift"].notna().all()
    assert not any("duration" in c for c in sig.columns)
    assert "w30_r_drift" not in sig or sig["w30_r_drift"].isna().all()   # cycles are 20 min


def test_trajectories_grid():
    from cyclecast import module_cycle_trajectories
    rows, t = [], 0.0
    for slot in range(6):
        off = ("e1", "e2", "e3")[slot % 3]
        for i in range(600):
            fl = {m: (0.0 if m == off else 10.0) for m in ("e1", "e2", "e3")}
            rows.append(dict(elapsed_s=t, uf_inlet_p=15 + 0.001 * i, uf_filtrate_p=10.0,
                             temperature=20.0, e1_flow=fl["e1"], e2_flow=fl["e2"], e3_flow=fl["e3"]))
            t += 1
    tr = module_cycle_trajectories(pd.DataFrame(rows), run="x")
    assert {"unit", "mcycle", "step", "t_min", "r", "flow"} <= set(tr.columns)
    assert tr.groupby(["unit", "mcycle"]).step.apply(lambda s: (s.diff().dropna() == 1).all()).all()
