"""cyclecast: forecasting degradation in non-homogeneous cycles.

Cycles (fouling followed by cleaning) differ in length and dynamics. cyclecast
segments them, builds one row per cycle, groups cycles by the regime that generates
them and fits one model per group, with walk-forward evaluation over cycles and a
Spark backend that runs the same map/reduce steps on a cluster.
"""

from .cycles import (
    cycle_table,
    module_cycle_signatures,
    module_cycle_table,
    module_cycle_trajectories,
    resistance_m1,
    segment_cycles,
)
from .metrics import diebold_mariano, mae, mase, rmse
from .models import CycleRegimeForecaster, GlobalModel, Persistence, cluster_stability, select_k
from .supervised import feature_columns, make_supervised
from .validation import WalkForward

__version__ = "0.1.0"

__all__ = [
    "CycleRegimeForecaster", "GlobalModel", "Persistence", "WalkForward",
    "cluster_stability", "cycle_table", "diebold_mariano", "feature_columns",
    "mae", "make_supervised", "mase", "module_cycle_signatures", "module_cycle_table",
    "module_cycle_trajectories", "resistance_m1", "rmse",
    "segment_cycles", "select_k",
]
