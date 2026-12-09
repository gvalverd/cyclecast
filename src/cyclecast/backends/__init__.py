"""Execution backends for the two parallel steps of the method.

* **map**: raw log of one run -> its per-cycle table (embarrassingly parallel by run);
* **reduce**: rows of one regime -> a fitted model (parallel by group).

``LocalBackend`` runs both with a process pool; ``SparkBackend`` runs them on a Spark
cluster (``groupBy(...).applyInPandas`` for the map, ``reduceByKey``-free grouping by
regime for the reduce). Both return the same objects, so results do not depend on the
backend.
"""

from .local import LocalBackend

__all__ = ["LocalBackend", "SparkBackend"]


def __getattr__(name):  # lazy: pyspark is an optional dependency
    if name == "SparkBackend":
        from .spark import SparkBackend
        return SparkBackend
    raise AttributeError(name)
