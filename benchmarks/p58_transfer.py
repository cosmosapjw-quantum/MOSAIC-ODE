"""Compare the P03 banded CPU, P58 block CPU and deliberately forced P58 GPU.

All clocks include spawn, stdin, stdout, stderr, cleanup and process exit.
Preserve unmatched arms in the evidence. This is outside P08/P10.
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

import numpy as np

from benchmarks.p56_campaign import check, digest, save, sha, snapshot
from benchmarks.p57_campaign import AT, RT, TARGET, run_arm, paths, stop
from benchmarks.p57_review import route
from benchmarks.qualification import errors, matching

GRIDS = (8192,12288)
CAL = Path(__file__).resolve().parents[1]/"research/p58_shared_20270101/FUSION.json"
PIN = "321653e0653078a5b0c296185b87e8b837ad4e938b78c43e2fa918d5ce771b30"


def tolerance(data):
    # A once-only transfer, using the geometric mean of the two error ratios.
    # The earlier 8192 and 12288 measurements are public to this experiment
    # and are not blind test cells. No timings enter the calibration.
    rows=data["cells"]["4096"]["rows"]
    for k in "AP":
        e=rows[0][k]["errors"]
        check(len(e)==2 and all(math.isfinite(v) and v>0 for v in e) and
              len(rows)==4 and all(z[k]["errors"]==e and z[k]["rtol"]==RT for z in rows),
              "calibration")
    return RT*math.sqrt(math.prod(rows[0]["A"]["errors"])/math.prod(rows[0]["P"]["errors"]))


def calibration():
    check(digest(CAL)==PIN,"changed parent")
    return json.loads(CAL.read_text())


ORDERS = ("PAB","BAP","ABP","PBA")


def production(a,n,label):
    rad,bdf=(np.load(p,mmap_mode="r",allow_pickle=False) for p in paths(a,n))
    ic=rad[0].tobytes()
    check(rad.shape==bdf.shape==(101,2*n) and bdf[0].tobytes()==ic,"reference")
    cmd=[str(a.recovery.resolve()),str(n)]
    env=dict(os.environ,CUDA_DEVICE_MAX_CONNECTIONS="1")
    for k in ("CUDA_DEVICE_MAX_COPY_CONNECTIONS","CUDA_SCALE_LAUNCH_QUEUES",
              "CUDA_DISABLE_JIT","CUDA_FORCE_PRELOAD_LIBRARIES"):
        env.pop(k,None)
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        env["CUDA_CACHE_PATH"]=str(Path(tmp).resolve())
        start=time.monotonic_ns()
        p=subprocess.run(cmd,input=ic,capture_output=True,env=env,timeout=120,check=True)
        end=time.monotonic_ns()
    m=json.loads(p.stderr)
    y=np.frombuffer(p.stdout,dtype="<f8").reshape(rad.shape)
    check(y[0].tobytes()==ic and np.isfinite(y).all(),"P03 trajectory")
    check((m["rtol"],m["atol"])==(a.rt,.01*a.rt),"wrong executable")
    m.update(cells=n,role="P",label=label,target=TARGET,
             start_ns=start,end_ns=end,outer_ns=end-start,y_sha=sha(ic),
             output_sha=sha(p.stdout),errors=errors(y,rad),gap=errors(bdf,rad))
    save(a.out/f"{n}-{label}-P.json",m)
    return m


def review(n,rows):
    check(n in GRIDS and len(rows)==len(ORDERS),"design")
    rt=tolerance(calibration())
    end=0
    for i,(z,order) in enumerate(zip(rows,ORDERS,strict=True)):
        check(set(z)==set(order),"arms")
        for k in order:
            m=z[k]
            check(m["cells"]==n and m["role"]==k and m["label"]==f"f{i}" and
                  m["start_ns"]>end and 0<m["ns"]<m["outer_ns"]==
                  m["end_ns"]-m["start_ns"]<=120_000_000_000,"identity/clock")
            end=m["end_ns"]
            expected=(rt,.01*rt) if k=="P" else (RT,AT)
            check((m["rtol"],m["atol"])==expected and m["target"]==TARGET
                  and m["gap"]==rows[0]["A"]["gap"] and m["y_sha"]==rows[0]["A"]["y_sha"]
                  and len(m["errors"])==len(m["gap"])==2,"same IVP")
            check(all(rows[0][k][t]==m[t] for t in
                      ("accepted","rejected","errors","output_sha")),"run drift")
            if k=="P":
                check(m["accepted"]>=100 and m["rejected"]>=0 and
                      0<=m["endpoint_eta"]<=1e-11,"production CPU endpoint")
            else:
                check(m["shadow"] is False,"audit clock")
                route(m,(0,0,rows[0]["B"]["gate_hash"],stop(n),b""))
    times={k:[z[k]["outer_ns"] for z in rows] for k in "PAB"}
    result=dict(median_ns={k:median(v) for k,v in times.items()})
    for x,y in ("PA","PB","AB"):
        matched=all(matching(TARGET,*v) for v in zip(
            rows[0][x]["errors"],rows[0][y]["errors"],rows[0][x]["gap"],strict=True))
        a,b=times[x],times[y]
        result[x+y]=dict(matched=matched,speedup=median(a)/median(b) if matched else None,
                         strict_08=matched and 5*max(b)<=4*min(a),
                         wins=sum(i>j for i,j in zip(a,b,strict=True)) if matched else None)
    return result


def campaign(a):
    a.out.mkdir(parents=True,exist_ok=False)
    files=[a.binary,a.library,a.recovery,Path(__file__),Path("benchmarks/p58_transfer.cpp"),
           Path("benchmarks/cohort_cowork_v10p.cpp"),Path("cpp/integrators/rodas5p_causal.cpp"),
           *(p for n in GRIDS for p in paths(a,n))]
    pins={p.name:digest(p) for p in files}
    check(len(pins)==len(files),"file identity")
    earlier=calibration()
    a.rt=tolerance(earlier)
    for p in [a.binary,a.library,*files[5:]]:
        check(earlier["files"][p.name]==pins[p.name],"drift from first comparison")
    data=dict(files=pins,cells={},release_eligible=False,gpu_forced=True,parent=PIN,
              calibrated_at=4096,p03_rtol=a.rt,primary="AB")
    for n in GRIDS:
        rows=[]
        loads=[]
        for i,order in enumerate(ORDERS):
            label=f"f{i}"
            loads.append(snapshot())
            z={k:production(a,n,label) if k=="P" else run_arm(a,n,k,label) for k in order}
            print(n,label,*(f"{k}={m['outer_ns']//10**6}" for k,m in z.items()),flush=True)
            rows.append(z)
        data["cells"][n]=dict(rows=rows,loads=loads,summary=review(n,rows))
        print(n,data["cells"][n]["summary"],flush=True)
    check(pins=={p.name:digest(p) for p in files},"input drift")
    (a.out/"TRANSFER.json").write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("recovery","binary","library","refs","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    campaign(parser.parse_args())
