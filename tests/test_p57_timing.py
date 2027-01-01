"""Rebuild all clocks and budget decisions, including the strict gate."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from benchmarks.p56_campaign import digest
from benchmarks.p56_review import read
from benchmarks.p57_campaign import GRIDS, VALID, CAL, ABLATE
from benchmarks.p57_refine import SMALL, REPEAT
from benchmarks.p57_review import budget, verify_cell, route, compare
from benchmarks.p57_strict import ORDERS, fixed
from benchmarks.p57_validate_refine import verify_repeat

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"research/p57_cold_crossover_20270101"


def test_p57_all_clocks_and_binary_identities():
    first,extra,strict=[read(HERE/n) for n in ("RESULTS.json","REFINEMENT.json","STRICT.json")]
    cells={**first["cells"],**extra["cells"]}
    assert set(cells)==set(map(str,GRIDS+SMALL))
    f,e,s=[x["inputs"]["files"] for x in (first,extra,strict)]
    assert s["reviewed.json"]==digest(HERE/"RESULTS.json")
    assert s["follow.json"]==digest(HERE/"REFINEMENT.json")
    for k in ("cohort57","p57.so","p57_campaign.py"):
        assert f[k]==e[k]==s[k]
    for k,expected in (("p57_campaign.py",f),("p57_strict.py",s),("p57_refine.py",e)):
        assert expected[k]==digest(ROOT/"benchmarks"/k)
    for n in GRIDS+SMALL:
        for method in ("Radau","BDF"):
            key=f"{n}-{method}.npy"
            assert s[key]==(f if n in GRIDS else e)[key]
    old=read(ROOT/"research/p56_schur_pi_20270101/RESULTS.json")["inputs"]["files"]
    for k in ("cohort","p56.so"):
        assert old[k]==e[k]
    assert first["timed"]==124 and extra["timed"]==48 and strict["timed"]==64
    assert verify_repeat(extra["repeat"],cells["8192"])==extra["summary"]
    checked=[]
    end=0
    def timeline(rows,orders):
        nonlocal end
        for block,order in zip(rows,orders,strict=True):
            assert set(block)==set(order)
            for r in order:
                m=block[r]
                assert end<m["start_ns"]<m["end_ns"]
                assert m["end_ns"]-m["start_ns"]==m["outer_ns"]
                end=m["end_ns"]
                checked.append(m)
    for n in (8192,16384):
        timeline(cells[str(n)]["d"],ABLATE)
    for grids in (GRIDS,SMALL):
        for stage,orders in (("c",CAL),("v",VALID)):
            for n in grids:
                timeline(cells[str(n)][stage],orders)
    timeline(extra["repeat"],REPEAT)
    audits=[x["replay"] for x in first["controls"].values()]
    for n in sorted(GRIDS+SMALL):
        cell=cells[str(n)]
        assert cell["summary"]==verify_cell(n,cell)
        audits.extend(cell["replay"].values())
        t=strict["cells"][str(n)]
        costs=fixed(cell,n)
        assert strict["inputs"]["profiles"][str(n)]==hashlib.sha256(costs[-1]).hexdigest()
        route(t["audit"],costs,4)
        audits.append(t["replay"])
        timeline(t["rows"],ORDERS)
        for row in t["rows"]:
            route(row["A"],costs)
            route(row["V"],costs,4)
            for r,m in row.items():
                ref=t["audit"] if r=="V" else cell["audit"]["A"]
                for k in ("hash","output_sha","packet","prefix_hash","echo","errors","gap","y_sha"):
                    assert m[k]==ref[k]
        assert compare(t["rows"],"V")==t["summary"]
    assert len(checked)==236 and len(audits)==38
    assert all(a["passed"] and a["outputs"]==101 and a["false_acceptances"]==0
               and a["max_state_delta"]<=1e-11 for a in audits)
    assert all(x["release_eligible"] is False for x in (first,extra,strict))


def test_p57_tampering():
    c=read(HERE/"RESULTS.json")["cells"]["8192"]
    v=c["v"][0]["V"]
    costs=budget(8192,c["c"])
    for patch in (dict(outer_ns=v["ns"]),dict(outer_ns=10**27),dict(paid_ns=0),
                  dict(start_ns=v["start_ns"]+1),dict(overlap_ns=0),dict(gate_num=4),
                  dict(join_after=4),dict(cpu_lo=True),dict(profile_sha="x")):
        with pytest.raises(ValueError):
            route({**v,**patch},costs)
    small=read(HERE/"RESULTS.json")["cells"]["4096"]
    small["v"][0]["V"]["packet"]+=1
    with pytest.raises(ValueError):
        verify_cell(4096,small)


def test_p57_native_stale_table(tmp_path):
    exe=ROOT/"build-verify/mosaic_p57_cohort"
    if not exe.exists():
        pytest.skip("build the Linux mosaic_p57_cohort target")
    x=np.arange(1,17)/17.
    ic=np.column_stack([1+np.sin(2*np.pi*x),3*np.ones_like(x)]).ravel()
    table=tmp_path/"cost"
    def run():
        r=subprocess.run([exe,"auto","16","1e-6","1e-8",tmp_path/"missing.so",table,"-","4"],
                         input=ic.tobytes(),capture_output=True,timeout=20,check=True)
        return json.loads(r.stderr),r.stdout
    first,out=run()
    for prefix,tail in ((0,""),(first["gate_hash"]," trailing")):
        table.write_text(f"p57v1 16 1e-6 1e-8 3 {prefix} 100 5 10000000000 1{tail}\n")
        m,raw=run()
        assert out==raw and not any(m[k] for k in (
            "paid_ns","cpu_lo","gpu_hi","selected","gpu","dl_ns","boot_start","launches"))
