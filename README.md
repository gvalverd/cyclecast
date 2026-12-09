# cyclecast

Forecasting degradation in **non-homogeneous cycles**: processes that foul and are
cleaned again and again (membranes, heat exchangers, filters), where every cycle has
its own length and dynamics.

cyclecast turns raw sensor logs into **one row per cycle**, builds a leakage-free
supervised problem over cycles, groups cycles by the regime that generates them, fits
**one model per regime** and evaluates everything **walk-forward**, with persistence and
a global model as baselines and the Diebold-Mariano test to compare them. The two
parallel steps (log → cycle table, regime → model) run on one machine or on
**Spark** with the same API and identical results.

## Install

```bash
pip install "cyclecast @ git+https://github.com/gvalverd/cyclecast"          # core
pip install "cyclecast[spark] @ git+https://github.com/gvalverd/cyclecast"   # + PySpark (needs Java 17+)
```

For development:

```bash
git clone https://github.com/gvalverd/cyclecast && cd cyclecast
make install   # venv + editable install with dev and spark extras
make check     # ruff + pytest
```

On Windows use WSL (Ubuntu): `sudo apt install openjdk-17-jdk unar` and then the same commands.

## Quick start

```python
import pandas as pd
from cyclecast import (CycleRegimeForecaster, GlobalModel, Persistence, WalkForward,
                       cycle_table, segment_cycles, make_supervised, feature_columns,
                       rmse, diebold_mariano)
from cyclecast.synthetic import make_runs

# 1. one row per cycle
parts = [cycle_table(segment_cycles(df), run=r) for r, df in make_runs(20).items()]
cycles = pd.concat(parts)

# 2. forecast the resistance at the start of the next cycle from past cycles only
sup = make_supervised(cycles, target="r_start", features=["r_start", "r_rate", "duration_s"], lags=3)
X, y = sup[feature_columns(sup)].to_numpy(), sup["y"].to_numpy()

# 3. regimes -> one model per regime
model = CycleRegimeForecaster(n_clusters="auto").fit(X, y)
```

## The UCLA ultrafiltration dataset

```bash
cyclecast uf-download data/uf                       # ~356 MB from Zenodo, MD5-checked
cyclecast uf-cycles data/uf cycles.csv --n-jobs 4   # local, 4 processes, one row per module cycle
cyclecast uf-cycles data/uf cycles.csv --backend spark --master "local[*]"
```

The UF skid filters with two of its three modules while the third backwashes, so
system-level cycles interleave modules; `--level module` (default) builds each
module's own cycles from its own inflow. The loader reads the six formats that the archive mixes (raw logs with or without a
header, whitespace exports, processed sheets, `.xlsx` saved as `.csv`) and skips the
reverse-osmosis logs. Data: Zhou, Khan, Gu, Christofides and Cohen, *Performance data
for ultrafiltration treatment of seawater reverse osmosis feedwater*, Dryad,
[doi:10.5068/D1310B](https://doi.org/10.5068/D1310B), CC0 1.0.

## What is in the box

| Module | What it does |
|---|---|
| `cycles` | `segment_cycles` (filtration / backwash / idle), `cycle_table` (system cycles), `module_cycle_table` (one row per cycle **of each module**, for skids that backwash modules in rotation), `resistance_m1` (Darcy resistance in m⁻¹) |
| `supervised` | lags within each run only; target `h` cycles ahead; persistence column |
| `validation` | `WalkForward` over ordered runs or cycles, with gap and sliding window |
| `models` | `Persistence`, `GlobalModel`, `CycleRegimeForecaster`, `select_k`, `cluster_stability` |
| `metrics` | RMSE, MAE, MASE, Diebold-Mariano with the HLN correction |
| `backends` | `LocalBackend` (processes) and `SparkBackend` (`groupBy().applyInPandas` map and reduce) |
| `synthetic` | fouling runs with known regimes for tests and scaling benchmarks |

## Citing

If you use cyclecast, please cite the software (see `CITATION.cff`) and the dataset above.

## Licence

MIT.
