"""P02 Python audit versus P06 native snapshot/restore for all P58 shadow ledgers."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from benchmarks.p56_campaign import check, digest, save
from benchmarks.p56_replay import TRACE
from benchmarks.p56_review import read
from tools.replay_recovery_evidence import compute_step_fingerprint

COLD=Path(__file__).resolve().parents[1]/"research/p58_shared_20270101/cold"


def entries():
    summary=read(COLD/"COLD.json")
    for n,h in summary["files"].items():
        path=COLD/f"{n}.json"
        check(digest(path)==h,"shadow digest")
        c=read(path)
        for k,m in c["audit"].items():
            yield m,c["replay"][k]
    for item in summary["controls"].values():
        yield item["row"],item["replay"]


def cross(binary, folder, m, replay):
    f=folder/m["ledger"]
    check(f.parent==folder and digest(f)==m["ledger_sha"] and
          replay["passed"] and not replay["false_acceptances"] and
          replay["fingerprint"]==m["hash"],"unreviewed state")
    k=m["accepted"]+m["rejected"]
    n=m["cells"]*2
    split=m["prefix_accepted"]
    check(f.stat().st_size==k*(48+8*n),"ledger extent")
    steps=np.memmap(f,mode="r",dtype=TRACE,shape=(k,))
    u=np.memmap(f,mode="r",offset=k*48,dtype="<f8",shape=(k,n))
    records=[]
    for i,s in enumerate(steps):
        if s["accept"]:
            t1=float(steps[i+1]["t"]) if i+1<k else 10.
            records.append(dict(step_id=len(records),t0=float(s["t"]),t1=t1,dim=n,y1=u[i]))
    end=compute_step_fingerprint(records)
    first=(compute_step_fingerprint(records[:split]) if split else
           hashlib.sha256(b"MOSAIC-STEP-FP-V1\0").hexdigest())
    proc=subprocess.run([str(binary.resolve())],input=struct.pack("<iii",n,k,split)+f.read_bytes(),
                        capture_output=True,check=True,timeout=120)
    z=json.loads(proc.stdout)
    check((z["prefix"],z["chain"],z["count"],z["split"])==
          (first,end,m["accepted"],split),"P02/P06 disagreement")
    return dict(**z,ledger_sha=m["ledger_sha"],attempt_hash=m["hash"],packet=m["packet"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("binary","folder","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    results={m["ledger"]:cross(args.binary,args.folder,m,r) for m,r in entries()}
    check(len(results)==28,"denominator")
    save(args.out,dict(binary=digest(args.binary),ledgers=results,live_controller_switch=False))
