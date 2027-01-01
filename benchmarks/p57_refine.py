"""Post-primary follow-up. Never refit the previous 8192 policy."""
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from benchmarks.p56_campaign import check, digest, save, sha, snapshot
from benchmarks.p56_review import read
from benchmarks.p57_campaign import (AT,CAL,RT,TARGET,VALID,parser,paths,profile,run_arm)
from benchmarks.qualification import errors

SMALL=(6144,7168)
REPEAT=("AVO","OVA","OAV","VAO")


def original(a, label):
    n=8192
    rad,bdf=(np.load(p,mmap_mode="r") for p in paths(a,n))
    ic=rad[0].tobytes()
    cmd=[str(a.old_binary.resolve()),"train",str(n),repr(RT),repr(AT),str(a.old_lib.resolve()),"-","-"]
    with tempfile.TemporaryDirectory(dir=a.out) as temp:
        env=dict(os.environ,CUDA_CACHE_PATH=str(Path(temp).resolve()))
        env.pop("CUDA_DEVICE_MAX_CONNECTIONS",None)
        start=time.monotonic_ns()
        proc=subprocess.run(cmd,env=env,input=ic,capture_output=True,timeout=120,check=True)
        end=time.monotonic_ns()
    m=json.loads(proc.stderr)
    out=np.frombuffer(proc.stdout,dtype="<f8").reshape(rad.shape)
    m.update(role="O",label=label,start_ns=start,end_ns=end,outer_ns=end-start,
             shadow=False,target=TARGET,rtol=RT,atol=AT,output_sha=sha(proc.stdout),
             y_sha=sha(ic),errors=errors(out,rad),gap=errors(bdf,rad))
    save(a.out/f"8192-{label}-O.json",m)
    check(m["gpu"]==1 and not m["code"] and not m["fallback"],"P56 pilot")
    return m


def files(a):
    return {p.name:digest(p) for p in (a.old_binary,a.old_lib,a.binary,a.library,
        Path(__file__),Path(__file__).with_name("p57_campaign.py"),
        *[p for n in SMALL+(8192,) for p in paths(a,n)])}


def run(a):
    a.out.mkdir(exist_ok=False,parents=True)
    pins=files(a)
    save(a.out/"inputs.json",dict(files=pins,start=snapshot(),cpus=sorted(os.sched_getaffinity(0))))
    old=read(a.primary/"inputs.json")["files"]
    for p in (a.binary,a.library,*paths(a,8192)):
        check(pins[p.name]==old[p.name],"primary change")
    p56=read(a.old_report)["inputs"]["files"]
    for p in (a.old_binary,a.old_lib):
        check(pins[p.name]==p56[p.name],"legacy binary changed")
    seal={8192:read(a.primary/"freeze.json")["8192"]}
    frozen=a.out/"8192.profile"
    frozen.write_bytes((a.primary/"8192.profile").read_bytes())
    check(digest(frozen)==seal[8192],"prior policy")
    for stage,grids,orders in (("c",SMALL,CAL),("v",SMALL,VALID),("r",(8192,),REPEAT)):
        for n in grids:
            blocks=[]
            for i,order in enumerate(orders):
                label=f"{stage}{i}"
                row={r:(original(a,label) if r=="O" else run_arm(a,n,r,label,seal.get(n))) for r in order}
                print(stage,n,order,[(r,x["outer_ns"]//1000000,x["gpu"]) for r,x in row.items()],flush=True)
                blocks.append(row)
            if stage=="c":
                path=a.out/f"{n}.profile"
                path.write_text(profile(n,blocks))
                seal[n]=digest(path)
            save(a.out/f"load-{stage}-{n}.json",snapshot())
        if stage=="c":
            save(a.out/"freeze.json",seal)
    check(files(a)==pins,"drift")
    save(a.out/"done.json",dict(files=pins,end=snapshot()))
    for n in SMALL:
        for r in "ABV":
            run_arm(a,n,r,"audit",seal[n],True)


def options():
    p=parser()
    for k in ("primary","old_binary","old_lib","old_report"):
        p.add_argument("--"+k,type=Path,required=True)
    return p


if __name__=="__main__":
    run(options().parse_args())
