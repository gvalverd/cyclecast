"""Format tests for the UF loader on small hand-made files, plus an optional check on
the real dataset when ``CYCLECAST_UF_ROOT`` points to it."""

import os

import pytest

from cyclecast.data import uf

RAW = """Time,Time Elapsed,FE/FT-100,FE/FT-101,FE/FT-102,FE/FT-103,FE/FT-104,pH/pHT-100,ORP/ORPT-100,PT-100,PT-101,PT-102,PT-103,PT-104,PT-100x,Tu/TuT-100,VFD-100-FB,TE/TT-100
Stamp,(sec),GPM,GPM,GPM,GPM,GPM,pH,mV,PSIG,PSIG,PSIG,PSIG,PSI,PSIG,NTU,RPM,deg_C
41081.47,0,30.2,0,0,0,0.006,1.45,-1750,10.9,5.6,5.0,5.4,0.19,2.06,-2.5,0.24,16.5
41081.48,1,30.1,0,0,0,0.006,1.45,-1750,10.9,5.7,5.0,5.4,0.20,2.06,-2.5,0.24,16.5
"""
HEADERLESS = """41821.67,0,42.6,0.1,0,0.01,0.003,-3.5,-1750,19.3,12.1,11.0,12.9,4.6,0.08,-2.5,0.9,22.9
41821.68,10,33.9,0.08,0,0.01,0.004,-3.5,-1750,19.2,12.0,11.2,11.9,5.6,0.29,-2.5,0.9,22.9
"""
SPACED = """TIME      FE/FT-100      FE/FT-104      PT-101      PT-104      TE/TT-100
41000.1   20.0   0.0   8.0   2.0   18.0
41000.2   20.1   0.0   8.1   2.0   18.0
"""
RO = """TIME      FE/FT-202      FE/FT-205      PT-200
41000.1   1.0   2.0   3.0
"""


@pytest.mark.parametrize("text,expect", [(RAW, 18), (HEADERLESS, 18), (SPACED, 6)])
def test_formats(tmp_path, text, expect):
    p = tmp_path / "x.csv"
    p.write_text(text)
    df = uf.load_run(p)
    assert len(df) == 2
    assert {"feed_flow", "elapsed_s"} <= set(df.columns)
    assert df["feed_flow"].iloc[0] > 19


def test_raw_maps_pressures(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text(RAW)
    df = uf.load_run(p)
    assert df["uf_inlet_p"].iloc[0] == pytest.approx(5.6)
    assert df["uf_filtrate_p"].iloc[0] == pytest.approx(0.19)
    assert "time" in df


def test_ro_log_is_skipped(tmp_path):
    p = tmp_path / "ro.csv"
    p.write_text(RO)
    with pytest.raises(uf.SkipRun):
        uf.load_run(p)


@pytest.mark.data
@pytest.mark.skipif(not os.environ.get("CYCLECAST_UF_ROOT"), reason="set CYCLECAST_UF_ROOT")
def test_real_dataset_loads():
    root = uf.find_root(os.environ["CYCLECAST_UF_ROOT"])
    runs, rep = uf.load_all(root)
    assert len(rep) == 180
    assert (rep["skipped"] == "").sum() >= 170
