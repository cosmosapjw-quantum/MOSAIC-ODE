"""Regenerate forecasts from prior pairs, verify cost/PI links and reject corruptions."""
from pathlib import Path
import json
import subprocess

import numpy as np
import pytest

from benchmarks.p56_campaign import digest
from benchmarks.p56_review import read
from benchmarks.p58_campaign import GRIDS, plan
from benchmarks.p58_review import CONTROLS, verify
from benchmarks.p58_geo import ORDERS, problem, encode

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/"research/p58_shared_20270101"
COLD = HERE/"cold"


def test_cold():
    report = read(COLD/"COLD.json")
    assert report["inputs"]["files"] == report["done"]["files"]
    pins=report["inputs"]["files"]
    assert len(pins)==len(set(pins.values()))==24
    for k,v in pins.items():
        if k.endswith(".py"):
            assert digest(ROOT/"benchmarks"/k)==v
    assert set(report["controls"])==set(CONTROLS)
    assert set(report["files"])==set(report["summary"])==set(map(str,GRIDS))
    end=0
    count=0
    ledgers=[]
    for n in GRIDS:
        path=COLD/f"{n}.json"
        assert digest(path)==report["files"][str(n)]
        data=read(path)
        summary,end=verify(n,data,end)
        assert summary==report["summary"][str(n)]
        assert len(data["loads"])==len(data["rows"])==8
        count+=sum(len(order) for _,order in plan(n))
        ledgers.extend(data["replay"].values())
    for n in GRIDS:
        data=read(COLD/f"{n}.json")
        for k in "ABV":
            m=data["audit"][k]
            assert end<m["start_ns"]
            end=m["end_ns"]
    for k,(rc,join) in CONTROLS.items():
        z=report["controls"][k]
        m=z["row"]
        assert m["role"]==k and m["code"]==rc and m["join_after"]==join
        assert m["shadow"] and end<m["start_ns"] and m["hash"]==z["replay"]["fingerprint"]
        if rc:
            assert m["fallback"] and not m["gpu"] and m["launches"]==int(rc==-92)
            assert m["output_sha"]==read(COLD/"4096.json")["audit"]["A"]["output_sha"]
        else:
            assert m["gpu"] and m["prefix_prev_rejected"]
        end=m["end_ns"]
        ledgers.append(z["replay"])
    assert count==208 and len(ledgers)==28 and report["release_eligible"] is False
    assert all(z["passed"] and not z["false_acceptances"] and not z["violations_count"]
               and z["outputs"]==101 for z in ledgers)


@pytest.mark.parametrize("key",["prefix_h","packet","prefix_hash","prefix_prev_rejected",
                                "profile_sha","outer_ns","gpu_hi","output_sha","label"])
def test_bad_abstention(key):
    c=read(COLD/"4096.json")
    c["rows"][4]["V"][key]=0 if key!="prefix_prev_rejected" else 42
    with pytest.raises(ValueError):
        verify(4096,c)


def test_replay_not_just_timing():
    c=read(COLD/"4096.json")
    c["replay"]["V"]["passed"]=False
    with pytest.raises(ValueError):
        verify(4096,c)


def test_geometric_clocks():
    first=read(HERE/"GEO.json")
    last=read(HERE/"GEO_FINAL.json")
    assert set(first["cases"])==set(last["cases"])=={"s2","cart2","cart3"}
    for name,pin in last["files"].items():
        if name.endswith(".py"):
            assert digest(ROOT/"benchmarks"/name)==pin
    end=0
    for study in (first,last):
        assert study["orders"]==list(ORDERS)
        for name,c in study["cases"].items():
            _,info=encode(*problem(name))
            assert info["m"]==c["m"] and c["tail_bound"]<=1e-12
            assert first["cases"][name]["input_sha"]==last["cases"][name]["input_sha"]
            for p,order in zip(c["pairs"],ORDERS,strict=True):
                assert p["order"]==order and p["linf_ab"]<=1e-11
                for r in order:
                    m=p[r]
                    assert m["meta"]["gpu"]==int(r=="B") and m["role"]==r
                    assert m["start_ns"]>end
                    assert 0<m["meta"]["core_ns"]<m["outer_ns"]==m["end_ns"]-m["start_ns"]
                    assert m["linf"]<=1e-8 and m["mass_drift"]<=1e-10 and m["minimum"]>=0
                    end=m["end_ns"]
                a,b=(p[k]["outer_ns"] for k in "AB")
                assert p["net"]==(b<a) and p["save20"]==(5*b<=4*a) and p["speedup"]==a/b


def test_partial():
    z=read(HERE/"PARTIAL.json")
    assert {r["lib"] for r in z["runs"]}=={"p57.so","p58.so","reg.so"}
    assert len({r["out"] for r in z["runs"]})==1
    for r in z["runs"]:
        m=r["meta"]
        assert m["cells"]==4095 and m["gpu"] and m["echo"]==m["packet"]


def test_bad_calibration_count(tmp_path):
    exe=ROOT/"build-verify/mosaic_p58_cohort"
    if not exe.exists():
        pytest.skip("opt-in P58 executable")
    def invoke(path):
        p=subprocess.run([str(exe),"auto","16","1e-9","1.0000000000000001e-11",
                          "/nonexistent/absent.so",str(path),"-","4"],
                         input=np.tile([1.,3.],16).tobytes(),capture_output=True,check=True)
        return json.loads(p.stderr)
    path=tmp_path/"budget"
    gate=invoke(path)["gate_hash"]
    for count in (3,4,8,9,999999):
        path.write_text(f"p58v1 16 1e-9 1.0000000000000001e-11 {count} {gate} 160 5 "
                        "100000000000 1 1 1 1\n")
        m=invoke(path)
        assert m["selected"]==m["fallback"]==int(count in (4,8))
        assert not m["gpu"]
