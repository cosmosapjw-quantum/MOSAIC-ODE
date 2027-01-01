"""P58 shared-host cold-process comparison. Run from project root."""
import argparse
import os
from pathlib import Path

from benchmarks.p56_campaign import check, digest, save, sha, snapshot
from benchmarks.p57_campaign import AT, RT, TARGET, paths, run_arm, stop
from benchmarks.p58_risk import update
from benchmarks.qualification import matching

GRIDS = (1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
# New executable for all arms. O uses the frozen P57 DSO, B the new DSO.
CAL = ("AB", "BA", "AB", "BA")
VALID = ("AVBWO", "OWBVA", "BOWAV", "VAWOB")
RATIO = {"V": 5, "W": 4}


def plan(n):
    for i, order in enumerate(CAL + VALID):
        yield str(i), order if n <= 4096 else order.replace("O", "")


def identity(a):
    files = [a.binary, a.library, a.old, Path(__file__),
             *map(Path, ("benchmarks/p58_risk.py", "benchmarks/p57_campaign.py",
                         "benchmarks/p56_campaign.py", "benchmarks/qualification.py")),
             *(p for n in GRIDS for p in paths(a,n))]
    return {p.name: digest(p) for p in files}


def profile(state, num):
    n, rt, at, tau, _, conn, join, gate = state.key
    check((rt, at, tau, conn, join) == (RT, AT, TARGET, "1", stop(n)), "workload key")
    h = state.slope
    return (f"p58v1 {n} {rt} {at} {state.samples} {gate} {join} {num} {state.cpu_lo} "
            f"{state.maxima[0]} {sum(state.maxima[1:])} {h.numerator} {h.denominator}\n")


def arm(a, n, label, key, state, audit=False):
    opt = argparse.Namespace(**vars(a))
    seal = None
    role = key
    if key in RATIO:
        role = "V"
        line = profile(state, RATIO[key])
        (a.out/f"{n}.profile").write_text(line)
        (a.out/f"{n}-{label}{key}.profile").open("x").write(line)
        seal = sha(line.encode())
        label += key
    if key == "O":
        role, label, opt.library = "B", label+"O", a.old
    return run_arm(opt,n,role,label,seal,audit=audit)


def campaign(a):
    a.out.mkdir(exist_ok=False,parents=True)
    inputs = identity(a)
    save(a.out/"inputs.json",dict(files=inputs,host=snapshot(),cpus=sorted(os.sched_getaffinity(0))))
    for n in GRIDS:
        state = None
        for label, order in plan(n):
            save(a.out/f"host-{n}-{label}.json",snapshot())
            row = {r:arm(a,n,label,r,state) for r in order}
            for m in row.values():
                check(all(matching(TARGET,*x) for x in
                          zip(row["A"]["errors"],m["errors"],m["gap"],strict=True)), "accuracy")
            print(n,label,*(f"{r}={m['outer_ns']//10**6}/{m['gpu']}" for r,m in row.items()),flush=True)
            state = update(state,row["A"],row["B"])
        check(inputs==identity(a), "input change")
    save(a.out/"done.json",dict(files=inputs,host=snapshot()))


def shadows(a):
    import json
    check(identity(a)==json.loads((a.out/"done.json").read_text())["files"], "input drift")
    for n in GRIDS:
        state = None
        for label,_ in plan(n):
            state = update(state, *(json.loads((a.out/f"{n}-{label}-{r}.json").read_text())
                                    for r in "AB"))
        for key in "ABV":
            m = arm(a,n,"audit",key,state,True)
            print(n,key,m["gpu"],m["join_after"],flush=True)
    for key in ("drop","missing","reject","async_missing"):
        m = arm(a,4096,"ctrl",key,None,True)
        print(key,m["code"],m["prefix_prev_rejected"],flush=True)


def parser():
    p = argparse.ArgumentParser()
    for name in ("binary","library","old","refs","out"):
        p.add_argument("--"+name,type=Path,required=True)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("action", choices=["campaign","shadows"])
    args = p.parse_args()
    {"campaign":campaign,"shadows":shadows}[args.action](args)
