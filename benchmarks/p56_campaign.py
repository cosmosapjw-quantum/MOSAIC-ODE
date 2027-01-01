"""Shared-host, one-process-per-arm spatial scaling diagnostic. See DESIGN.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np

from benchmarks.qualification import errors, matching

KEYS = [(n, p) for n in (512, 4096, 8192, 16384) for p in (6, 9)]
CPU, TRAIN, AUTO = "cpu", "train", "auto"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def snapshot():
    z = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.free,"
                                 "utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    return dict(load1=os.getloadavg()[0], utc_ns=time.time_ns(), gpu=z.strip())


def refs(args, n):
    stem = args.cal/"cal-1" if n == 512 else args.refs/str(n)
    return [Path(f"{stem}-{m}.npy") for m in ("Radau", "BDF")]


def identity(args):
    files = [args.binary, args.library, Path(__file__), *[p for n, k in KEYS if k == 6 for p in refs(args, n)]]
    return {p.name: digest(p) for p in files}


def solve(args, n, k, mode, label, *, shadow=False, expected=None, library=None):
    rt = 10.**-k
    key = f"{n}-{k}"
    target = 1.e-6 if k == 6 else 1.e-8
    base = args.out / f"{key}-{label}-{mode}"
    audit = Path(f"{base}.ledger")
    profile = args.out / f"{key}.profile"
    if mode == AUTO:
        check(expected and digest(profile) == expected, "changed profile")
    rad, bdf = (np.load(p, mmap_mode="r") for p in refs(args, n))
    ic = rad[0].tobytes()
    check(rad.shape == (101, 2*n) and rad[0].tobytes() == bdf[0].tobytes(), "reference")
    argv = [str(args.binary.resolve()), mode, str(n), repr(rt), repr(.01*rt),
            str(library or args.library.resolve()), str(profile) if mode == AUTO else "-",
            str(audit) if shadow else "-"]
    if shadow:
        check(not audit.exists(), "ledger exists")
    with tempfile.TemporaryDirectory(dir=args.out) as empty:
        env = dict(os.environ, CUDA_CACHE_PATH=str(Path(empty).resolve()))
        start = time.perf_counter_ns()
        p = subprocess.run(argv, input=ic, capture_output=True, timeout=120, env=env)
        outer = time.perf_counter_ns()-start
    if p.returncode:
        raise RuntimeError((argv, p.returncode, p.stderr[:1000]))
    m = json.loads(p.stderr)
    trajectory = np.frombuffer(p.stdout, dtype=np.float64).reshape(101, 2*n)
    check(trajectory[0].tobytes() == ic and np.isfinite(trajectory).all(), "trajectory")
    m.update(label=label, shadow=shadow, outer_ns=outer, target=target, rtol=rt, atol=.01*rt,
             y_sha=sha(ic), output_sha=sha(p.stdout), errors=errors(trajectory, rad),
             gap=errors(bdf, rad), key=key, profile_sha=expected)
    if shadow:
        Path(f"{base}.out").write_bytes(p.stdout)
        m.update(ledger=audit.name, ledger_sha=digest(audit))
    save(Path(f"{base}.json"), m)
    check(m["cells"] == n and m["mode"] == mode and 0 < m["ns"] <= outer and
          0 <= m["max_eta"] <= 1.e-11 and m["accepted"] >= 100, "result")
    if mode in (TRAIN, AUTO) and m["selected"]:
        check(m["gpu"] and m["launches"] == 1 and m["echo"] == m["packet"] and
              m["prefix_accepted"] == 4 and m["gpu_accepted"] == m["accepted"]-4 and
              m["prefix_prev"] >= 0 and m["blocks"] == (n+127)//128 and
              m["capacity"] >= m["blocks"] and not m["code"] and not m["fallback"], "GPU")
    elif mode in (CPU, AUTO):
        check(not any(m[x] for x in ("gpu", "launches", "dl_ns", "fallback", "code")), "abstention")
    return m


def paired(a, b):
    return (a["y_sha"] == b["y_sha"] and a["key"] == b["key"] and
            a["gap"] == b["gap"] and all(matching(a["target"], *v) for v in
            zip(a["errors"], b["errors"], a["gap"], strict=True)))


def train_profile(pairs):
    check(len(pairs) == 3 and all(paired(a,b) and b["gpu"] and b["mode"] == TRAIN
          and a["mode"] == CPU and a["label"] == b["label"] == f"c{i}"
          for i,(a,b) in enumerate(pairs)), "training evidence")
    b = pairs[0][1]
    for group in zip(*pairs, strict=True):
        for key in ("key", "prefix_hash", "y_sha", "hash", "output_sha", "accepted", "rejected"):
            check(len({v[key] for v in group}) == 1, f"non-reproducible {key}")
    lo = min(a["ns"] for a,_ in pairs)
    hi = max(z["ns"] - z["prefix_ns"] for _,z in pairs)
    return "p56v1 {cells} {rtol} {atol} 3 {prefix_hash} ".format(**b) + f"{lo} {hi}\n"


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = identity(args)
    save(args.out/"inputs.json", dict(files=inputs, platform=platform.platform(), start=snapshot()))
    frozen = {}
    for stage, orders in (("c", ("AB", "BA", "AB")), ("v", ("AB", "BA", "BA", "AB"))):
        for n,k in KEYS:
            key = f"{n}-{k}"
            pairs = []
            for i, order in enumerate(orders):
                row = {}
                for which in order:
                    mode = CPU if which == "A" else TRAIN if stage == "c" else AUTO
                    row[which] = solve(args,n,k,mode,stage+str(i),
                                       expected=frozen[key] if mode == AUTO else None)
                a,b = row["A"], row["B"]
                check(paired(a,b), "achieved errors")
                if stage == "v":
                    check(b["prefix_hash"] == int((args.out/f"{key}.profile").read_text().split()[5])
                          and b["paid_ns"] >= b["prefix_ns"] > 0 and
                          b["selected"] == int(5*(b["paid_ns"]+b["gpu_hi"]) <= 4*b["cpu_lo"]),
                          "gate disagreement")
                pairs.append((a,b))
                print(stage,key,i,order,a["ns"],b["ns"],b["gpu"],flush=True)
            if stage == "c":
                p = args.out/f"{key}.profile"
                p.write_text(train_profile(pairs))
                frozen[key] = digest(p)
            save(args.out/f"{key}-{stage}-load.json", snapshot())
        check(inputs == identity(args), "executable or input drift")
        if stage == "c":
            save(args.out/"freeze.json", frozen)
    save(args.out/"complete.json", dict(files=inputs, end=snapshot()))


def shadows(args):
    check(identity(args) == json.loads((args.out/"complete.json").read_text())["files"], "build drift")
    frozen = json.loads((args.out/"freeze.json").read_text())
    for n,k in KEYS:
        key = f"{n}-{k}"
        for mode in (CPU, TRAIN, AUTO):
            row = solve(args,n,k,mode,"audit",shadow=True,expected=frozen[key] if mode == AUTO else None)
            print("shadow",key,mode,row["gpu"],row["accepted"],flush=True)


def controls(args):
    args.out.mkdir(parents=True, exist_ok=False)
    cpu = solve(args,512,6,CPU,"ref")
    for what, mode in (("discard","discard-test"),("missing",TRAIN),("rejection","reject-test")):
        if what == "missing":
            # Missing companion is tested as a failed diagnostic with intact checkpoint.
            mode = "discard-test"
        b = solve(args,512,6,mode,what,shadow=True,
                  library="/nonexistent/p56.so" if what=="missing" else None)
        if what == "rejection":
            check(b["gpu"] and b["prefix_prev_rejected"] == 1 and b["echo"] == b["packet"], what)
        else:
            check(b["fallback"] and b["output_sha"] == cpu["output_sha"] and
                  b["hash"] == cpu["hash"] and b["code"] == (-90 if what=="missing" else -92), what)
        print(what,b["code"],b["prefix_prev_rejected"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["run","shadows","controls"])
    for arg in ("binary","library","refs","cal","out"):
        p.add_argument("--"+arg, required=True, type=Path)
    a = p.parse_args()
    {"run":run,"shadows":shadows,"controls":controls}[a.action](a)
