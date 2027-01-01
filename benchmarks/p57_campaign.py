"""Single-IVP subprocess crossover study. Run from the project root."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from benchmarks.p56_campaign import check, digest, save, sha, snapshot
from benchmarks.qualification import errors, matching

GRIDS = (4096, 8192, 10240, 12288, 14336, 16384)
ROLES = dict(A="cpu", B="train", D="train", S="train", V="auto",
             async_missing="train", drop="discard-test", missing="discard-test", reject="reject-test")
RT = 1e-9
AT = .01*RT
TARGET = 1e-8
CAL = ("AB", "BA", "AB")
VALID = ("AVB", "BVA", "BAV", "VAB")
ABLATE = ("DS", "SD", "SD", "DS")


def stop(n):
    return min(160, 4 + 1_000_000//n)


def paths(args, n):
    return [args.refs/f"{n}-{method}.npy" for method in ("Radau", "BDF")]


def identity(args):
    files = [args.binary, args.library, Path(__file__), *[p for n in GRIDS for p in paths(args,n)]]
    return {p.name: digest(p) for p in files}


def run_arm(args, n, role, label, sealed=None, audit=False):
    name = f"{n}-{label}-{role}"
    base = args.out/name
    ledger = base.with_suffix(".ledger")
    profile = args.out/f"{n}.profile"
    check(not base.with_suffix(".json").exists() and not ledger.exists(), "immutable record")
    if role == "V":
        check(sealed and digest(profile) == sealed, "unsealed profile")
    rad, bdf = (np.load(p, mmap_mode="r", allow_pickle=False) for p in paths(args,n))
    ic = rad[0].tobytes()
    check(rad.shape == bdf.shape == (101, 2*n) and ic == bdf[0].tobytes(), "reference")
    env = dict(os.environ)
    for k in ("CUDA_DEVICE_MAX_CONNECTIONS", "CUDA_DEVICE_MAX_COPY_CONNECTIONS",
              "CUDA_SCALE_LAUNCH_QUEUES", "CUDA_DISABLE_JIT","CUDA_FORCE_PRELOAD_LIBRARIES"):
        env.pop(k, None)
    if role != "D":
        env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    cmd = [str(args.binary.resolve()), ROLES[role], str(n), repr(RT), repr(AT),
           "/nonexistent/absent.so" if role in ("missing","async_missing") else str(args.library.resolve()),
           str(profile) if role=="V" else "-", str(ledger) if audit else "-",
           str(stop(n) if role in ("B","async_missing") else 4)]
    with tempfile.TemporaryDirectory(dir=args.out) as fresh:
        env["CUDA_CACHE_PATH"] = str(Path(fresh).resolve())
        start = time.monotonic_ns()
        p = subprocess.run(cmd,input=ic,capture_output=True,timeout=120,env=env)
        end = time.monotonic_ns()
    if p.returncode:
        save(base.with_suffix(".failure"),dict(rc=p.returncode,stderr=p.stderr[:1500].decode(errors="replace")))
        raise RuntimeError(name)
    m = json.loads(p.stderr)
    out = np.frombuffer(p.stdout, dtype="<f8").reshape(rad.shape)
    check(out[0].tobytes() == ic and np.isfinite(out).all(), "output")
    m.update(start_ns=start, end_ns=end, outer_ns=end-start, role=role, label=label,
             connections=env.get("CUDA_DEVICE_MAX_CONNECTIONS"), shadow=audit,
             profile_sha=sealed if role=="V" else None, rtol=RT, atol=AT, target=TARGET,
             output_sha=sha(p.stdout), y_sha=sha(ic), errors=errors(out,rad), gap=errors(bdf,rad))
    if audit:
        base.with_suffix(".out").write_bytes(p.stdout)
        m.update(ledger=ledger.name,ledger_sha=digest(ledger))
    save(base.with_suffix(".json"),m)
    check(m["mode"] == ROLES[role] and 0 < m["ns"] < end-start <= 120_000_000_000, name)
    if role in ("B","D","S","reject"):
        check(m["gpu"] and m["selected"] and m["launches"]==1, "device "+name)
    if role in ("A","B","V","D","S"):
        check(not (m["code"] or m["fallback"]), "failure "+name)
    return m


def profile(n, pairs):
    check(len(pairs)==3, "calibration size")
    gate = pairs[0]["B"]["gate_hash"]
    for i, pair in enumerate(pairs):
        a,b=pair["A"], pair["B"]
        check(a["role"]=="A" and b["role"]=="B" and a["label"]==b["label"]==f"c{i}" and
              a["cells"]==b["cells"]==n and a["y_sha"]==b["y_sha"] and
              b["gate_hash"]==gate and b["join_after"]==stop(n) and b["gpu"]==1 and
              all(matching(TARGET,*x) for x in zip(a["errors"],b["errors"],a["gap"],strict=True)),
              "invalid training pair")
    lo = min(p["A"]["outer_ns"] for p in pairs)
    hi = max(p["B"]["outer_ns"]-p["B"]["prefix_ns"] for p in pairs)
    return f"p57v1 {n} {RT} {AT} 3 {gate} {stop(n)} 5 {lo} {hi}\n"


def campaign(a):
    a.out.mkdir(exist_ok=False,parents=True)
    files = identity(a)
    save(a.out/"inputs.json",dict(files=files,host=snapshot(),cpus=sorted(os.sched_getaffinity(0))))
    frozen = {}
    for stage,orders in (("d",ABLATE),("c",CAL),("v",VALID)):
        for n in ((8192,16384) if stage=="d" else GRIDS):
            pairs = []
            for i,order in enumerate(orders):
                block = {r:run_arm(a,n,r,stage+str(i),frozen.get(n)) for r in order}
                print(stage,n,i,order,*[(r,int(m["outer_ns"]/1e6),m["gpu"]) for r,m in block.items()],flush=True)
                pairs.append(block)
            if stage=="c":
                path = a.out/f"{n}.profile"
                path.write_text(profile(n,pairs))
                frozen[n] = digest(path)
            save(a.out/f"load-{stage}-{n}.json",snapshot())
        check(files == identity(a), "build or input drift")
        if stage=="c":
            save(a.out/"freeze.json", frozen)
    save(a.out/"done.json",dict(files=files,host=snapshot()))


def shadows(a):
    check(identity(a)==json.loads((a.out/"done.json").read_text())["files"], "source changed")
    frozen=json.loads((a.out/"freeze.json").read_text())
    for n in GRIDS:
        roles="ABV" + ("S" if n in (8192,16384) else "")
        for role in roles:
            m=run_arm(a,n,role,"audit",frozen[str(n)],True)
            print(n,role,m["gpu"],m["join_after"],flush=True)
    for role,label in (("drop","discard"),("missing","missing"),("reject","rejection"),
                       ("async_missing","async_missing")):
        m=run_arm(a,4096,role,label,audit=True)
        print(role,m["code"],m["prefix_prev_rejected"],flush=True)


def parser():
    p=argparse.ArgumentParser()
    for k in ("binary","library","refs","out"):
        p.add_argument("--"+k,type=Path,required=True)
    return p


if __name__=="__main__":
    p=parser()
    p.add_argument("action",choices=["campaign","shadows"])
    a=p.parse_args()
    {"campaign":campaign,"shadows":shadows}[a.action](a)
