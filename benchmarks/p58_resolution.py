"""Post hoc reference resolution for the two frozen P58 fusion campaigns.

No new timing observations. Four CPU trajectory reproductions are untimed.
BDF-Radau disagreement is a numerical check, not a certified error bound.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import scipy
from scipy.integrate import solve_ivp

from benchmarks import p58_fusion, p58_transfer
from benchmarks.p56_campaign import check, digest, save, sha
from benchmarks.qualification import errors
from benchmarks.reaction_reference import problem

ROOT=p58_transfer.CAL.parent
PINS={"FUSION":p58_transfer.PIN,
      "TRANSFER":"61ad03738b5439bd08f23cec03c80a309ea98002e6bba52e48a0a5a3da185383"}
RT,AT=1e-13,1e-15
GRIDS=(8192,12288)


def generate(n,directory):
    """Rebuild in a fresh location. Never overwrite the original references."""
    check(n in GRIDS,"grid")
    directory.mkdir(exist_ok=True,parents=True)
    y,f,pattern,t=problem("brusselator",2*n)
    for method in ("BDF","Radau"):
        path=directory/f"{n}-{method}.npy"
        check(not path.exists(),"immutable reference")
        s=solve_ivp(f,(0.,10.),y,t_eval=t[1:],jac_sparsity=pattern,
                    rtol=RT,atol=AT,method=method)
        check(s.success and np.array_equal(t[1:],s.t) and np.isfinite(s.y).all(),"solve")
        with path.open("xb") as stream:
            np.save(stream,np.vstack([y,s.y.T]))


def parents():
    data={}
    for name,pin in PINS.items():
        p=ROOT/f"{name}.json"
        check(digest(p)==pin,"parent changed")
        data[name]=json.loads(p.read_text())
    return data


def revised(n,name,cell,measures,gap):
    # Reuse the exact same gate and immutable clocks. Only the reference changes.
    review={"FUSION":p58_fusion.review,"TRANSFER":p58_transfer.review}[name]
    rows=cell["rows"]
    check(review(n,rows)==cell["summary"],"initial verdict changed")
    candidate=[{k:dict(m,errors=measures[k],gap=gap) for k,m in row.items()} for row in rows]
    return review(n,candidate)


def trajectory(raw,ic,n,pin):
    check(sha(raw)==pin and raw.startswith(ic) and len(raw)==101*len(ic)==101*16*n,
          "output bytes")
    z=np.frombuffer(raw,dtype="<f8").reshape(101,2*n)
    check(np.isfinite(z).all(),"trajectory")
    return z


def resolve(a):
    studies=parents()
    cold=json.loads((ROOT/"cold/COLD.json").read_text())
    bins={"FUSION":a.recovery,"TRANSFER":a.transfer}
    report=dict(post_hoc=True,new_timings=0,release_eligible=False,parents=PINS,
                reference_rtol=RT,reference_atol=AT,numpy=np.__version__,
                scipy=scipy.__version__,driver=digest(Path(__file__)),cells={})
    for n in GRIDS:
        files=[a.refs/f"{n}-{method}.npy" for method in ("Radau","BDF")]
        refs={p.name:digest(p) for p in files}
        check(all(cold["inputs"]["files"][k]!=v for k,v in refs.items()),"original reference")
        rad,bdf=(np.load(p,mmap_mode="r",allow_pickle=False) for p in files)
        ic=rad[0].tobytes()
        check(rad.dtype==bdf.dtype==np.dtype("<f8") and rad.shape==bdf.shape==(101,2*n)
              and bdf[0].tobytes()==ic,"input")
        p=ROOT/f"cold/{n}.json"
        check(digest(p)==cold["files"][str(n)],"cold metadata")
        audit=json.loads(p.read_text())["audit"]
        gap=errors(bdf,rad)
        item=report["cells"][str(n)]=dict(refs=refs,gap=gap,y_sha=sha(ic))
        ab={}
        for k in "AB":
            m=audit[k]
            check(m["ledger"]==f"{n}-audit-{k}.ledger" and m["y_sha"]==sha(ic),"audit")
            raw=(a.series/m["ledger"]).with_suffix(".out").read_bytes()
            ab[k]=errors(trajectory(raw,ic,n,m["output_sha"]),rad)
        for name,data in studies.items():
            exe=bins[name]
            binary=data["files"][exe.name]
            check(digest(exe)==binary,"executable drift")
            cell=data["cells"][str(n)]
            m=cell["rows"][0]["P"]
            pins={k:audit[k]["output_sha"] for k in "AB"}
            pins["P"]=m["output_sha"]
            check(all(row[k]["y_sha"]==sha(ic) and row[k]["output_sha"]==pins[k]
                      for row in cell["rows"] for k in "PAB"),"identity")
            proc=subprocess.run([str(exe.resolve()),str(n)],input=ic,capture_output=True,
                                check=True,timeout=120)
            meta=json.loads(proc.stderr)
            fields=("accepted","rejected","endpoint_eta")
            if name=="TRANSFER":
                fields+=("rtol","atol")
            check(all(meta[t]==m[t] for t in fields) and digest(exe)==binary,"reproduction")
            measured=dict(ab,P=errors(trajectory(proc.stdout,ic,n,pins["P"]),rad))
            result=revised(n,name,cell,measured,gap)
            item[name]=dict(binary=binary,output_sha=pins,errors=measured,
                            original=cell["summary"],resolved=result)
            print(n,name,gap,result,flush=True)
        check(refs=={p.name:digest(p) for p in files},"reference changed")
    save(a.out,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("recovery","transfer","series","refs","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    resolve(parser.parse_args())
