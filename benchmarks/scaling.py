"""Scaling benchmark: time of the map step (raw run -> cycle table) and the reduce step
(one model per regime) against workers and number of runs, local vs Spark.

Run on the machine you want to measure (the cloud sandbox has 2 cores; numbers there
mean little). Results are appended to a CSV with the machine description.
"""

from __future__ import annotations

import argparse
import functools
import os
import platform
import time

import pandas as pd

from cyclecast import CycleRegimeForecaster, feature_columns, make_supervised
from cyclecast.backends.local import LocalBackend
from cyclecast.synthetic import synthetic_cycle_table


def timed(fn, *args, **kw):
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    return out, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, nargs="+", default=[50, 100, 200, 400])
    ap.add_argument("--workers", type=int, nargs="+", default=None)
    ap.add_argument("--cycles", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-spark", action="store_true")
    ap.add_argument("--out", default="benchmarks/results.csv")
    a = ap.parse_args()
    ncpu = os.cpu_count() or 1
    workers = a.workers or sorted({1, 2, 4, 8, ncpu} & set(range(1, ncpu + 1)))
    rows = []
    spark_be = {}
    for n in a.runs:
        items = [(f"r{i:05d}", str(i)) for i in range(n)]
        fn = functools.partial(synthetic_cycle_table, n_cycles=a.cycles)
        backends = [("local", w, LocalBackend(w)) for w in workers]
        if not a.no_spark:
            from cyclecast.backends.spark import SparkBackend
            for w in workers:
                if w not in spark_be:
                    spark_be[w] = SparkBackend(master=f"local[{w}]", partitions=w)
            backends += [("spark", w, spark_be[w]) for w in workers]
        for name, w, be in backends:
            for rep in range(a.repeats):
                ct, t_map = timed(be.map_runs, fn, items)
                sup = make_supervised(ct, "r_start", ["r_start", "r_rate", "duration_s"], lags=3)
                X, y = sup[feature_columns(sup)].to_numpy(), sup["y"].to_numpy()
                model = CycleRegimeForecaster(n_clusters=3, fit_groups=be.fit_groups)
                _, t_red = timed(model.fit, X, y)
                rows.append(dict(backend=name, workers=w, runs=n, cycles=len(ct), repeat=rep,
                                 t_map=t_map, t_reduce=t_red))
                print(rows[-1], flush=True)
            if name == "spark":
                spark_be[w].spark.catalog.clearCache()
    df = pd.DataFrame(rows)
    df["machine"] = f"{platform.node()} {platform.processor() or platform.machine()} {ncpu}cpu"
    df.to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
    print(df.groupby(["backend", "workers", "runs"])[["t_map", "t_reduce"]].median().round(2))
    for be in spark_be.values():
        be.stop()


if __name__ == "__main__":
    main()
