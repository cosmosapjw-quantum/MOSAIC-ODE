"""One tolerance transfer from 4096 cells. No second calibration."""
import json
import pytest

from benchmarks.p58_transfer import (CAL, GRIDS, ORDERS, PIN, calibration, digest,
                                     review, tolerance)


def test_single_transfer():
    d=calibration()
    rt=tolerance(d)
    assert rt==4.2774058320230893e-10
    d["cells"]={"4096":d["cells"]["4096"]}
    for row in d["cells"]["4096"]["rows"]:
        del row["B"]
        for k in "AP":
            del row[k]["outer_ns"]
    assert tolerance(d)==rt
    d["cells"]["4096"]["rows"][0]["A"]["errors"]=[0.,0.]
    with pytest.raises(ValueError):
        tolerance(d)


def test_parent_cannot_substitute_for_transfer():
    prior=calibration()
    for n in GRIDS:
        with pytest.raises(ValueError, match="same IVP"):
            review(n,prior["cells"][str(n)]["rows"])


def test_transfer_observations():
    base=CAL.parents[2]
    data=json.loads((CAL.parent/"TRANSFER.json").read_text())
    parent=calibration()
    assert (data["parent"],data["p03_rtol"],data["primary"])==(PIN,tolerance(parent),"AB")
    assert data["gpu_forced"] is True and data["release_eligible"] is False
    assert data["calibrated_at"]==4096
    assert set(data["cells"])==set(map(str,GRIDS))
    for name in ("benchmarks/p58_transfer.cpp","benchmarks/p58_transfer.py",
                 "benchmarks/cohort_cowork_v10p.cpp","cpp/integrators/rodas5p_causal.cpp"):
        assert digest(base/name)==data["files"][(base/name).name]
    for key,value in parent["files"].items():
        if key.startswith("4096-") or key in ("p58_fusion.py","p58_recovery.cpp","mosaic_p58_recovery"):
            continue
        assert data["files"][key]==value
    end=max(z["end_ns"] for c in parent["cells"].values() for row in c["rows"] for z in row.values())
    for n in GRIDS:
        pre=parent["cells"][str(n)]["rows"][0]
        cell=data["cells"][str(n)]
        assert len(cell["loads"])==len(ORDERS)
        assert review(n,cell["rows"])==cell["summary"]
        assert cell["rows"][0][ORDERS[0][0]]["start_ns"]>end
        for k in "AB":
            assert pre[k]["output_sha"]==cell["rows"][0][k]["output_sha"]
        assert pre["P"]["y_sha"]==cell["rows"][0]["P"]["y_sha"]
        end=cell["rows"][-1][ORDERS[-1][-1]]["end_ns"]
