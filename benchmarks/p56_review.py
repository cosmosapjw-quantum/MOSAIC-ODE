"""Recompute P56 path eligibility, all PI trials and both independent errors."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.p56_campaign import KEYS, check, digest, identity, refs, save, sha
from benchmarks.p56_replay import replay
from benchmarks.qualification import errors, matching


def unique(items):
    obj = dict(items)
    check(len(obj) == len(items), "duplicate key")
    return obj


def read(path):
    obj = json.loads(path.read_text(), object_pairs_hook=unique)
    json.dumps(obj, allow_nan=False)
    return obj


def verify_join(m, budget=None):
    cpu, auto = m["mode"] == "cpu", m["mode"] == "auto"
    for k in ("selected", "gpu", "fallback", "pivots_fallback", "code", "launches", "blocks",
              "capacity", "hash", "echo", "packet", "accepted", "rejected", "cpu_lo",
              "gpu_hi", "prefix_ns", "paid_ns", "ns", "outer_ns", "prefix_hash"):
        check(type(m[k]) is int and m[k] >= 0, k)
    check(0 < m["ns"] <= min(m["outer_ns"], 120_000_000_000), "clock")
    check(m["selected"] == m["gpu"] == m["launches"] == int(not cpu and m["selected"] == 1)
          and not (m["fallback"] or m["code"] or m["pivots_fallback"]), "fallback")
    if not cpu:
        check(m["prefix_accepted"] == 4 and m["prefix_prev"] >= 0 and
              0 < m["prefix_ns"] < m["ns"], "prefix")
    if auto:
        lo, hi, ck, sealed = budget
        check(m["profile_sha"] == sealed and m["prefix_hash"] == ck and
              m["cpu_lo"] == lo and m["gpu_hi"] == hi and
              m["prefix_ns"] <= m["paid_ns"] <= m["ns"] and
              m["selected"] == int(5*(m["paid_ns"]+hi) <= 4*lo), "calibration drift")
    else:
        check(m["selected"] == int(not cpu) and m["profile_sha"] is None, "selection")
    fields = ("dl_ns", "setup_ns", "h2d_ns", "kernel_ns", "d2h_ns", "release_ns", "close_ns")
    check(all(type(m[f]) is int and (m[f] > 0 if m["gpu"] else m[f] == 0) for f in fields)
          and sum(m[f] for f in fields) + m["prefix_ns"] <= m["ns"], "timing components")
    if m["gpu"]:
        check(m["echo"] == m["packet"] and m["blocks"] == (m["cells"]+127)//128 <= m["capacity"]
              and m["gpu_accepted"] == m["accepted"] - 4 > 0, "handoff")
    else:
        check(not any(m[k] for k in ("gpu_accepted","blocks","echo","capacity")), "CPU path")


def shadow_check(path, m, ref, bdf):
    p = path / m["ledger"]
    check(p.parent == path and digest(p) == m["ledger_sha"], "ledger changed")
    output = p.with_suffix(".out")
    check(digest(output) == m["output_sha"] and m["y_sha"] == sha(ref[0].tobytes()), "digest")
    out = np.fromfile(output, dtype="<f8").reshape(ref.shape)
    check(errors(out, ref) == m["errors"] and errors(bdf,ref) == m["gap"], "error drift")
    return replay(ref[0], out, p, m, m["rtol"], m["atol"])


def summary(args):
    d = args.out
    inp = read(d/"inputs.json")
    check(identity(args) == inp["files"] == read(d/"complete.json")["files"], "source changed")
    profiles = read(d/"freeze.json")
    report = {"inputs": inp, "cells": {}, "controls": [], "release_eligible": False}
    rows, shadows = 0, 0
    for n,k in KEYS:
        key = f"{n}-{k}"
        rad, bdf = (np.load(p, mmap_mode="r") for p in refs(args,n))
        x = np.arange(1,n+1)/(n+1.)
        y = np.column_stack([1+np.sin(2*np.pi*x), 3*np.ones(n)]).ravel()
        check(rad.shape == bdf.shape == (101,2*n) and np.array_equal(rad[0],bdf[0])
              and np.max(abs(rad[0]-y)) < 1e-14, "initial data")
        def load(label, mode):
            m = read(d/f"{key}-{label}-{mode}.json")
            rt = 10.**-k
            check(m["mode"] == mode and m["key"] == key and m["cells"] == n and m["label"] == label
                  and m["shadow"] is (label == "audit") and m["rtol"] == rt and m["atol"] == .01*rt
                  and m["target"] == (1.e-6 if k==6 else 1.e-8), "design")
            return m
        train = [(load("c"+str(i),"cpu"), load("c"+str(i),"train")) for i in range(3)]
        valid = [(load("v"+str(i),"cpu"), load("v"+str(i),"auto")) for i in range(4)]
        lo = min(a["ns"] for a,b in train)
        hi = max(b["ns"]-b["prefix_ns"] for a,b in train)
        ck = train[0][1]["prefix_hash"]
        line = f"p56v1 {n} {10.**-k} {.01*10.**-k} 3 {ck} {lo} {hi}\n"
        check(line.encode() == (d/f"{key}.profile").read_bytes() and sha(line.encode()) == profiles[key],
              "profile does not reproduce")
        budget = lo,hi,ck,profiles[key]
        shadow, tests = {}, {}
        for mode in ("cpu","train","auto"):
            m = shadow[mode] = load("audit",mode)
            verify_join(m, budget)
            tests[mode] = shadow_check(d,m,rad,bdf)
            print(key, mode, tests[mode]["passed"], tests[mode]["examples"], flush=True)
            shadows += 1
        same = ("output_sha","y_sha","errors","gap","hash","prefix_hash","prefix_h","prefix_next",
                "prefix_t","prefix_prev","prefix_prev_rejected","prefix_accepted","prefix_rejected",
                "gpu_accepted","gpu","selected","packet","echo","accepted","rejected","max_eta",
                "blocks","launches","mode","cells","rtol","atol","profile_sha")
        for a,b in train+valid:
            for row in (a,b):
                verify_join(row,budget)
                check(all(row[i] == shadow[row["mode"]][i] for i in same), "unbound timing "+key)
                rows += 1
            check(all(matching(a["target"],*vs) for vs in zip(a["errors"],b["errors"],b["gap"],strict=True)),
                  "unmatched accuracy")
        val = dict(cpu_ns=[a["ns"] for a,b in valid], policy_ns=[b["ns"] for a,b in valid],
                   cpu_outer_ns=[a["outer_ns"] for a,b in valid], policy_outer_ns=[b["outer_ns"] for a,b in valid],
                   gpu_count=sum(b["gpu"] for _,b in valid),
                   speedup=median(a["ns"] for a,b in valid)/median(b["ns"] for a,b in valid),
                   outer_speedup=median(a["outer_ns"] for a,b in valid)/median(b["outer_ns"] for a,b in valid),
                   measured_08=5*max(b["ns"] for a,b in valid)<=4*min(a["ns"] for a,b in valid),
                   calibration_08=5*max(b["ns"] for a,b in train)<=4*min(a["ns"] for a,b in train),
                   suffix_overruns=sum(b["gpu"] and b["ns"]-b["paid_ns"]>hi for a,b in valid),
                   cpu_below_min=sum(a["ns"]<lo for a,b in valid))
        report["cells"][key] = dict(validation=val, replay=tests, shadow=shadow,
            pair_records=train+valid, loads=[read(d/f"{key}-{stage}-load.json") for stage in "cv"])
    ctl = d.with_name(d.name+"-ctl")
    rad,bdf = (np.load(p, mmap_mode="r") for p in refs(args,512))
    base = read(ctl/"512-6-ref-cpu.json")
    for name, mode, rc in (("discard","discard-test",-92), ("missing","discard-test",-90),
                           ("rejection","reject-test",0)):
        m = read(ctl/f"512-6-{name}-{mode}.json")
        check(m["code"] == rc and m["fallback"] == int(rc!=0), "fault result")
        if rc:
            check(m["hash"] == base["hash"] and m["output_sha"] == base["output_sha"]
                  and m["launches"] == int(rc==-92), "recovery drift")
        else:
            check(m["prefix_prev_rejected"] == 1 and m["gpu"] == 1 and m["packet"] == m["echo"], "rejection")
        report["controls"].append(dict(row=m, replay=shadow_check(ctl,m,rad,bdf)))
    check(rows == 112 and shadows == 24, "denominator")
    report["timed_arms"], report["shadows"] = rows, shadows
    audits = [a for c in report["cells"].values() for a in c["replay"].values()] + [
        c["replay"] for c in report["controls"]]
    report["all_replayed"] = all(a["passed"] for a in audits)
    report["accepted"], report["rejected"] = [sum(a["audited_"+k+"_count"] for a in audits)
                                               for k in ("accept","reject")]
    report["false_acceptances"] = sum(a["false_acceptances"] for a in audits) if report["all_replayed"] else None
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for f in ("binary","library","refs","cal","out","report"):
        parser.add_argument("--"+f, type=Path, required=True)
    args = parser.parse_args()
    result = summary(args)
    save(args.report,result)
    check(result["all_replayed"], "numerical review failed")
