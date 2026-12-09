
import numpy as np
import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")

from cyclecast import (  # noqa: E402
    CycleRegimeForecaster,
    feature_columns,
    make_supervised,
)
from cyclecast.backends.local import LocalBackend  # noqa: E402
from cyclecast.synthetic import synthetic_cycle_table as synth_cycles  # noqa: E402

pytestmark = pytest.mark.spark




@pytest.fixture(scope="module")
def spark_backend():
    from cyclecast.backends.spark import SparkBackend
    be = SparkBackend(master="local[2]", partitions=2)
    yield be
    be.stop()


def test_spark_map_equals_local(spark_backend):
    items = [(f"r{i}", str(i)) for i in range(6)]
    loc = LocalBackend().map_runs(synth_cycles, items).sort_values(["run", "cycle"])
    spk = spark_backend.map_runs(synth_cycles, items).sort_values(["run", "cycle"])
    cols = ["run", "cycle", "r_start", "r_end", "duration_s"]
    pd.testing.assert_frame_equal(loc[cols].reset_index(drop=True),
                                  spk[cols].reset_index(drop=True), check_dtype=False)


def test_spark_reduce_equals_local(spark_backend):
    items = [(f"r{i}", str(i)) for i in range(8)]
    ct = LocalBackend().map_runs(synth_cycles, items)
    sup = make_supervised(ct, target="r_start", features=["r_start", "r_fouling"], lags=2)
    X, y = sup[feature_columns(sup)].to_numpy(), sup["y"].to_numpy()
    a = CycleRegimeForecaster(n_clusters=2, min_group=5).fit(X, y).predict(X)
    b = CycleRegimeForecaster(n_clusters=2, min_group=5,
                              fit_groups=spark_backend.fit_groups).fit(X, y).predict(X)
    np.testing.assert_allclose(a, b, rtol=1e-7)
