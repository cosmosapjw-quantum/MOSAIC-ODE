"""Reference refinement cannot replace timing data or its original gates."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import p58_resolution as rr


def test_reassessment_is_pure_and_still_rejects_mismatches():
    studies=rr.parents()
    old=copy.deepcopy(studies)
    for name,d in studies.items():
        for n in rr.GRIDS:
            c=d["cells"][str(n)]
            first=c["rows"][0]
            errs={k:m["errors"] for k,m in first.items()}
            assert rr.revised(n,name,c,errs,first["A"]["gap"])==c["summary"]
            r=rr.revised(n,name,c,errs,[1e-7,1e-7])
            assert all(r[k]["speedup"] is None for k in ("PA","PB","AB"))
    assert old==studies


def test_original_bytes_required():
    raw=np.ones((101,4),dtype="<f8").tobytes()
    pin=rr.sha(raw)
    assert rr.trajectory(raw,raw[:32],2,pin).shape==(101,4)
    for bad,ic in [(raw[:-8],raw[:32]),(raw,bytes(32)),(bytes(len(raw)),raw[:32])]:
        with pytest.raises(ValueError):
            rr.trajectory(bad,ic,2,pin)


def test_resolution():
    data=json.loads((rr.ROOT/"RESOLUTION.json").read_text())
    assert data["post_hoc"] and not data["release_eligible"] and data["new_timings"]==0
    assert (data["parents"],data["driver"])==(rr.PINS,rr.digest(Path(rr.__file__)))
    assert (data["reference_rtol"],data["reference_atol"])==(1e-13,1e-15)
    assert set(data["cells"])==set(map(str,rr.GRIDS))
    for n in rr.GRIDS:
        item=data["cells"][str(n)]
        assert item["FUSION"]["errors"]["A"]==item["TRANSFER"]["errors"]["A"]
        assert item["FUSION"]["errors"]["B"]==item["TRANSFER"]["errors"]["B"]
        for name,study in rr.parents().items():
            source=study["cells"][str(n)]
            m=item[name]
            exe="mosaic_p58_"+("recovery" if name=="FUSION" else "transfer")
            assert study["files"][exe]==m["binary"]
            assert set(item["refs"])=={f"{n}-Radau.npy",f"{n}-BDF.npy"}
            for k,v in item["refs"].items():
                assert len(bytes.fromhex(v))==32 and study["files"][k]!=v
            for row in source["rows"]:
                for k in "PAB":
                    assert m["output_sha"][k]==row[k]["output_sha"]
                    assert item["y_sha"]==row[k]["y_sha"]
            assert m["original"]==source["summary"]
            assert m["resolved"]==rr.revised(n,name,source,m["errors"],item["gap"])
            assert m["resolved"]["median_ns"]==m["original"]["median_ns"]
