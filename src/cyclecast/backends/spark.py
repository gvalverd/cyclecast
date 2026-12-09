"""Spark backend: the same map and reduce steps, distributed with PySpark.

Map: ``groupBy("run").applyInPandas`` sends each run's raw rows to one task, which
segments its cycles and returns the per-cycle table.

Reduce: the training rows are keyed by regime label; ``groupBy("label").applyInPandas``
fits one model per regime on the executors and returns it pickled, so the driver only
collects ``k`` small models.

Install with ``pip install cyclecast[spark]`` (needs Java 17+).
"""

from __future__ import annotations

import os
import pickle
import sys
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import types as T
except ImportError as e:  # pragma: no cover
    raise ImportError("SparkBackend needs pyspark: pip install 'cyclecast[spark]'") from e


class SparkBackend:
    def __init__(self, spark: SparkSession | None = None, master: str = "local[*]",
                 partitions: int | None = None):
        # executors must use this interpreter, where cyclecast is installed
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        self.spark = spark or (SparkSession.builder.master(master)
                               .appName("cyclecast")
                               .config("spark.sql.execution.arrow.pyspark.enabled", "true")
                               .config("spark.ui.enabled", "false")
                               .config("spark.sql.session.timeZone", "UTC")
                               .getOrCreate())
        self.partitions = partitions or self.spark.sparkContext.defaultParallelism

    # ------------------------------------------------------------------ map
    def map_runs(self, fn: Callable[[str, str], pd.DataFrame], items, schema: str | None = None
                 ) -> pd.DataFrame:
        """Apply ``fn(run_id, path)`` to every run on the executors.

        Each task reads its own file (paths must be visible to the executors, e.g. a
        shared or distributed file system). ``schema`` is the Spark DDL of the cycle
        table; if omitted it is inferred by running ``fn`` once on the driver.
        """
        items = list(items)
        if schema is None:
            probe = next(fn(r, p) for r, p in items)
            schema = _ddl(probe)
        sdf = self.spark.createDataFrame(pd.DataFrame(items, columns=["run", "path"]))
        sdf = sdf.repartition(min(self.partitions, len(items)), "run")
        cols = [f.split()[0] for f in schema.split(", ")]
        ts_cols = [f.split()[0] for f in schema.split(", ") if f.split()[1] == "timestamp"]

        def task(pdf: pd.DataFrame) -> pd.DataFrame:
            out = fn(pdf["run"].iloc[0], pdf["path"].iloc[0])
            if out is None or not len(out):
                return pd.DataFrame(columns=cols)
            out = out.reindex(columns=cols)
            for c in ts_cols:  # missing clocks arrive as NaN; Arrow wants microseconds
                out[c] = pd.to_datetime(out[c]).dt.floor("s")
            return out

        return sdf.groupBy("run").applyInPandas(task, schema=schema).toPandas()

    # --------------------------------------------------------------- reduce
    def fit_groups(self, X, y, labels, template) -> dict:
        X, y, labels = np.asarray(X, float), np.asarray(y, float), np.asarray(labels)
        p = X.shape[1]
        pdf = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
        pdf["y"], pdf["label"] = y, labels.astype(int)
        sdf = self.spark.createDataFrame(pdf).repartition(self.partitions, "label")
        blob = pickle.dumps(template)
        out_schema = T.StructType([T.StructField("label", T.IntegerType()),
                                   T.StructField("model", T.BinaryType()),
                                   T.StructField("n", T.LongType())])

        def fit(g: pd.DataFrame) -> pd.DataFrame:
            tmpl = pickle.loads(blob)
            m = clone(tmpl).fit(g[[f"x{j}" for j in range(p)]].to_numpy(), g["y"].to_numpy())
            return pd.DataFrame({"label": [int(g["label"].iloc[0])],
                                 "model": [pickle.dumps(m)], "n": [len(g)]})

        res = sdf.groupBy("label").applyInPandas(fit, schema=out_schema).collect()
        return {int(r["label"]): pickle.loads(r["model"]) for r in res}

    def stop(self):
        self.spark.stop()


def _ddl(df: pd.DataFrame) -> str:
    def t(dtype) -> str:
        if pd.api.types.is_integer_dtype(dtype):
            return "bigint"
        if pd.api.types.is_float_dtype(dtype):
            return "double"
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return "timestamp"
        return "string"
    return ", ".join(f"{c} {t(dt)}" for c, dt in df.dtypes.items())
