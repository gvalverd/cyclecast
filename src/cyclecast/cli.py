"""Command line: ``cyclecast uf-download``, ``cyclecast uf-cycles``."""

from __future__ import annotations

import argparse
import sys
import time

from .data import uf


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cyclecast")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("uf-download", help="download and extract the UCLA UF dataset")
    d.add_argument("dest")
    c = sub.add_parser("uf-cycles", help="build the per-cycle table of every UF run")
    c.add_argument("root", help="folder with training/ and test/ (or a parent of it)")
    c.add_argument("out", help="output CSV")
    c.add_argument("--backend", choices=["local", "spark"], default="local")
    c.add_argument("--n-jobs", type=int, default=1)
    c.add_argument("--master", default="local[*]")
    c.add_argument("--level", choices=["system", "module", "signature", "trajectory"], default="module",
                   help="system cycles, or one row per cycle of each module (default)")
    a = ap.parse_args(argv)

    if a.cmd == "uf-download":
        root = uf.download(a.dest)
        print(f"data in {root}\n{uf.CITATION}")
        return 0

    root = uf.find_root(a.root)
    if root is None:
        print("no training/ and test/ under", a.root, file=sys.stderr)
        return 1
    runs = uf.list_runs(root)
    items = list(zip(runs["run"], runs["path"], strict=True))
    if a.backend == "spark":
        from .backends.spark import SparkBackend
        be = SparkBackend(master=a.master)
    else:
        from .backends.local import LocalBackend
        be = LocalBackend(a.n_jobs)
    t0 = time.perf_counter()
    fn = {"module": uf.run_module_table, "system": uf.run_cycle_table,
          "signature": uf.run_module_signatures,
          "trajectory": uf.run_module_trajectories}[a.level]
    table = be.map_runs(fn, items)
    dt = time.perf_counter() - t0
    split = dict(zip(runs["run"], runs["split"], strict=True))
    table.insert(1, "split", table["run"].map(split))
    table.to_csv(a.out, index=False)
    print(f"{len(table)} cycles from {table['run'].nunique()} runs in {dt:.1f} s -> {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
