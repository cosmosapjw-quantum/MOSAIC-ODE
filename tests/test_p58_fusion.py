"""Tests for three-way process evidence. Synthetic P is used only for corruption tests."""
import json
from pathlib import Path

import pytest

from benchmarks.p56_campaign import digest
from benchmarks.p58_fusion import GRIDS, ORDERS, review

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"research/p58_shared_20270101"


def synthetic():
    ref=json.loads((HERE/"cold/4096.json").read_text())["rows"][0]
    start=1
    rows=[]
    for i,order in enumerate(ORDERS):
        z={}
        for k in order:
            m=dict(ref[k if k in "AB" else "A"])
            m.update(role=k,label=f"f{i}",start_ns=start,end_ns=start+m["outer_ns"])
            if k=="P":
                m["endpoint_eta"]=0.
            z[k]=m
            start=m["end_ns"]+1
        rows.append(z)
    return rows


def test_unmatched_baseline_retained_without_claim():
    rows=synthetic()
    assert review(4096,rows)["PA"]["matched"]
    for z in rows:
        z["P"]["errors"]=[1e-6,1e-6]
    r=review(4096,rows)
    assert r["AB"]["matched"]
    for key in ("PA","PB"):
        assert r[key]==dict(matched=False,speedup=None,wins=None,strict_08=False)


@pytest.mark.parametrize("key,value",[
    ("endpoint_eta",1.),("y_sha","wrong"),("output_sha","wrong"),("start_ns",0),
    ("accepted",0),("cells",12288),("rtol",1e-6),("outer_ns",42),
])
def test_bad_p03(key,value):
    rows=synthetic()
    rows[-1]["P"][key]=value
    with pytest.raises(ValueError):
        review(4096,rows)


def test_observations():
    data=json.loads((HERE/"FUSION.json").read_text())
    assert data["gpu_forced"] is True and data["release_eligible"] is False
    assert set(data["cells"])==set(map(str,GRIDS))
    for name in ("benchmarks/p58_recovery.cpp","benchmarks/p58_fusion.py",
                 "benchmarks/cohort_cowork_v10p.cpp","cpp/integrators/rodas5p_causal.cpp"):
        assert digest(ROOT/name)==data["files"][Path(name).name]
    prior=json.loads((HERE/"cold/COLD.json").read_text())["inputs"]["files"]
    end=0
    for n in GRIDS:
        for method in ("Radau","BDF"):
            key=f"{n}-{method}.npy"
            assert data["files"][key]==prior[key]
        cell=data["cells"][str(n)]
        assert len(cell["loads"])==len(ORDERS)
        assert review(n,cell["rows"])==cell["summary"]
        assert cell["rows"][0][ORDERS[0][0]]["start_ns"]>end
        end=cell["rows"][-1][ORDERS[-1][-1]]["end_ns"]
