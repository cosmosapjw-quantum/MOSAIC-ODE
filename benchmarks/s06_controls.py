"""Post-audit, balanced CPU, same-residual and JIT preload comparisons.

Use only the single-process RODAS/ERK calibration executable compiled for sm_86.
No process-global driver changes. Each child gets its own empty JIT cache.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import statistics
import time

from benchmarks.s06_device import launch, write, grid, snapshot, sp, digest
from benchmarks.s06_independent import _metadata


def sequence():
    rng = random.Random(6032)
    for block in range(4):
        if block % 2 == 0:
            ids = list(grid())
            rng.shuffle(ids)
            orders = {}
            for cid in ids:
                ids_here = ["A", "V", "D", "J"] + (["L8"] if grid()[cid]["cal_case"]<2 else [])
                rng.shuffle(ids_here)
                orders[cid] = ids_here
        for cid in (reversed(ids) if block % 2 else ids):
            for k, name in enumerate(reversed(orders[cid]) if block % 2 else orders[cid]):
                yield cid, block, k, name


def run(build, audit, out):
    out.mkdir(parents=True, exist_ok=False)
    proof = {(r["cell"], r["arm"]): r for r in
             map(json.loads, (audit / "audit.jsonl").read_text().splitlines())}
    for env in ("CUDA_FORCE_PRELOAD_LIBRARIES","CUDA_DISABLE_JIT","CUDA_MODULE_LOADING"):
        sp.require(env not in os.environ, "requires default runtime environment")
    plans = list(sequence())
    sp.write(out/"design.json",dict(plan=plans, before=snapshot(), evidence=sp.digest(audit/"audit.jsonl"),
                                    source=sp.digest(Path(__file__)),policy_use=False))
    cells = grid()
    for cid, block, slot, label in plans:
        c = cells[cid]
        i = c["cal_case"]
        if slot == 0:
            write(out/"load.jsonl", dict(cell=cid,block=block, **snapshot()))
        key = "LH" if i < 2 else "L"
        if label == "V":
            # Same improved CPU algorithm with the CPU-only selection path.
            args = argparse.Namespace(mode="orbit-control" if i>=2 else "cpu-abstain",
                                      binary=build/"s06",cuda_lib=None)
            now = time.time_ns()
            meta, y = sp.run_arm(args, c, "B")
            r = dict(cell=cid,arm="V",meta=meta,process_ns=meta["process_ns"],
                     utc_ns=now,stdout_sha256=digest(y.tobytes()),
                     library=None,binary=sp.digest(args.binary))
            sp.require(meta["gpu"] is False and not meta["launch_count"] and not meta["fallbacks"]
                       and not meta["fallback_triggered"] and not meta["gpu_error_fallbacks"],
                       "cost of CPU-only path")
            base = proof[cid, "A"]
        else:
            arm = label if label in ("A", "L8") else key
            if label == "J":
                os.environ["CUDA_FORCE_PRELOAD_LIBRARIES"]="0"
            try:
                r, y = launch(build, c, arm)
            finally:
                os.environ.pop("CUDA_FORCE_PRELOAD_LIBRARIES", None)
            if arm == "L8":
                sp.require(r["meta"]["hybrid_tag"]==6008, "missing all-RHS PCR marker")
                # All other fields have the same contract as full PCR.
                normalized=copy.deepcopy(r)
                normalized["arm"]="L"
                normalized["meta"]["hybrid_tag"]=0
                _metadata(normalized, c)
                base = proof[cid, "L"]
                sp.require(r["library"] != base["library"], "P8 library alias")
            else:
                _metadata(r, c)
                base = proof[cid, arm]
                sp.require(r["library"] == base["library"], "library identity")
        sp.require(r["binary"]==base["binary"] and r["stdout_sha256"]==base["stdout_sha256"]
                   and r["meta"]["traj_sha256"]==base["meta"]["traj_sha256"],
                   "output does not match prior audit")
        r.update(block=block, slot=slot, label=label, preload="0" if label=="J" else "default")
        write(out/"controls.jsonl", r)
        print(cid,block,slot,label,r["meta"]["seconds"],flush=True)
    write(out/"load.jsonl", dict(final=True, **snapshot()))


def analyze(path, audit):
    runs = list(map(json.loads, path.read_text().splitlines()))
    proofs = {(r["cell"], r["arm"]):r for r in map(json.loads,audit.read_text().splitlines())}
    sp.require(len(runs)==216 and len(proofs)==48, "coverage")
    data = {}
    p8 = set()
    for (cid,b,s,k),r in zip(sequence(),runs,strict=True):
        spec=grid()[cid]
        stiff=spec["cal_case"]<2
        sp.require((cid,b,s,k)==(r["cell"],r["block"],r["slot"],r["label"]) and
                   r["preload"]==("0" if k=="J" else "default"), "schedule drift")
        m=r["meta"]
        expected={"A":"A","V":"A","L8":"L"}.get(k, "LH" if stiff else "L")
        ref=proofs[cid,expected]
        sp.require(r["binary"]==ref["binary"] and r["stdout_sha256"]==ref["stdout_sha256"]
                   and m["traj_sha256"]==ref["meta"]["traj_sha256"]
                   and type(r["process_ns"]) is int and r["process_ns"] >= round(m["seconds"]*1e9)>0,
                   "trajectory or process mismatch")
        if k=="V":
            sp.require(r["arm"]=="V" and r["library"] is None and m["gpu"] is False and
                       m["cold_mode"]=="cpu-abstain" and m["orbit_dof"]==ref["meta"]["orbit_dof"]
                       and not any(m[j] for j in ("launch_count","fallbacks","fallback_triggered",
                                                  "gpu_error_fallbacks","h2d_count","d2h_count")),
                       "V path")
        elif k=="L8":
            sp.require(r["arm"]=="L8" and m["hybrid_tag"]==6008 and stiff, "P8 marker")
            p8.add(r["library"])
            x=copy.deepcopy(r)
            x["arm"]="L"
            x["meta"]["hybrid_tag"]=0
            _metadata(x,spec)
        else:
            sp.require(r["arm"]==expected and r["library"]==ref["library"], "unpaired control")
            _metadata(r,spec)
        data[cid,b,k]=dict(wall=round(m["seconds"]*1e9),process=r["process_ns"],
                            init=m.get("companion_load_ns",0)+m.get("workspace_create_ns",0),
                            body=m.get("gpu_suffix_ns",0))
    sp.require(len(p8)==1 and p8.isdisjoint({r["library"] for r in proofs.values()}), "P8 identity")
    out=dict(rows=len(runs), release_eligible=False, p8=next(iter(p8)), comparisons={})
    for a,z,metrics in [("D","J",("wall","process","init","body")),
                        ("L8","D",("wall","process","body")),
                        ("A","V",("wall","process")),("A","J",("wall","process"))]:
        comparisons={}
        for name in metrics:
            points=[(data[c,b,a][name],data[c,b,z][name]) for c,b,k in data if k==a]
            comparisons[name]=dict(n=len(points),wins=sum(x>y for x,y in points),
                                    ratio=statistics.geometric_mean(x/y for x,y in points),
                                    median_ms=[statistics.median(q)/1e6 for q in zip(*points)])
        out["comparisons"][a+"_over_"+z]=comparisons
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=Path)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.build:
        run(a.build.resolve(),a.audit,a.out)
    print(json.dumps(analyze(a.out/"controls.jsonl",a.audit/"audit.jsonl"),indent=2))
