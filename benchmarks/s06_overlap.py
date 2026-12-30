"""Secondary natural handoff observation. No delay, no forced prefix in timings.

A is the same improved CPU as in the serial trial. B is the existing overlap
driver with full-grid prefix (also for ERK) and a lean companion. Shadow audit
uses the measured boundary only after the timing block has finished.
"""
import argparse
import gzip
import json
import random
from pathlib import Path
import shutil
import statistics
import time

from benchmarks.s06_device import digest, launch, sp, snapshot, write
from benchmarks.s06_independent import grid, _same, _match, _metadata


def design():
    rng = random.Random(6033)
    for b in range(4):
        if b % 2 == 0:
            ids = list(grid())
            rng.shuffle(ids)
            orders = {cid: rng.choice(("AB", "BA")) for cid in ids}
        for cid in (ids if b % 2 == 0 else reversed(ids)):
            yield b, cid, orders[cid][::(1 if b % 2 == 0 else -1)]


def run(root, build, audit):
    root.mkdir(exist_ok=False, parents=True)
    proof = {(r["cell"], r["arm"]): r for r in map(json.loads, audit.read_text().splitlines())}
    args = argparse.Namespace(binary=build/"s06", mode="overlap-cowork")
    pending = {}
    sp.write(root/"design.json", dict(plan=list(design()), source=sp.digest(Path(__file__)),
                                      audit=sp.digest(audit), policy_use=False))
    for b, cid, order in design():
        c = grid()[cid]
        arm = "LH" if c["cal_case"] < 2 else "L"
        args.cuda_lib = build/(arm+".so")
        r = dict(block=b, cell=cid, order=order, cpu_orbit=proof[cid,"A"]["meta"]["orbit_dof"],
                 binary=sp.digest(args.binary), library=sp.digest(args.cuda_lib), before=snapshot())
        sp.require(r["binary"] == proof[cid, arm]["binary"]
                   and r["library"] == proof[cid, arm]["library"], "build mismatch")
        for k in order:
            r[k+"_utc_ns"] = time.time_ns()
            if k == "A":
                a, _ = launch(build, c, "A")
                _metadata(a, c)
                _same(a, proof[cid, "A"])
                r["A"] = dict(seconds=a["meta"]["seconds"], process_ns=a["process_ns"],
                              trajectory=a["meta"]["traj_sha256"])
            else:
                m, y = sp.run_arm(args, c, "B")
                r["B"] = m
                r["output_sha"] = digest(y.tobytes())
                key = (cid, m["cpu_prefix_steps"], m["traj_sha256"])
                r["proof"] = pending.setdefault(key, (len(pending), c, m, y, args.cuda_lib))[0]
        write(root/"pairs.jsonl", r)
    references = {}
    for idx, c, m, y, lib in pending.values():
        cid = c["cell_id"]
        i = c["cal_case"]
        args.cuda_lib = lib
        if i not in references:
            references[i] = sp.references(c)
        ref, gap, t = references[i]
        path = root/f"shadow-{idx}.jsonl"
        check = sp.audit(args, c, "B", m, y, t, path)
        rec = dict(check, proof=idx, cell=cid, trajectory=m["traj_sha256"],
                   prefix=m["cpu_prefix_steps"], output_sha=digest(y.tobytes()),
                   errors=sp.errors(y,ref), gap=gap)
        _match(proof[cid,"A"], rec, c["tau"])
        write(root/"checks.jsonl", rec)
        with path.open("rb") as src, gzip.open(str(path)+".gz", "xb", compresslevel=1) as dest:
            shutil.copyfileobj(src, dest)
        with gzip.open(str(path)+".gz") as f:
            sp.require(digest(f.read()) == check["ledger_sha256"], "saved shadow digest")
        path.unlink()


def analyze(root, audit):
    prior = {(r["cell"], r["arm"]): r for r in map(json.loads, audit.read_text().splitlines())}
    plan = json.loads((root/"design.json").read_text())
    sp.require(plan["source"] == sp.digest(Path(__file__)) and plan["audit"] == sp.digest(audit)
               and plan["plan"] == list(map(list, design())) and plan["policy_use"] is False, "plan")
    rows = list(map(json.loads, (root/"pairs.jsonl").read_text().splitlines()))
    checks = list(map(json.loads, (root/"checks.jsonl").read_text().splitlines()))
    sp.require(set(r["proof"] for r in rows) == set(range(len(checks))), "shadow coverage")
    end, handoffs, finished, wins, process = 0, 0, 0, 0, 0
    ratios = []
    for r, key in zip(rows, design(), strict=True):
        cid, m, a = r["cell"], r["B"], r["A"]
        c = grid()[cid]
        ref = prior[cid, "A"]
        other = prior[cid, "LH" if c["cal_case"] < 2 else "L"]
        sp.require((r["block"], cid, r["order"]) == key and end < r["before"]["utc_ns"]
                   and r["binary"] == ref["binary"] and r["library"] == other["library"]
                   and r["cpu_orbit"] == ref["meta"]["orbit_dof"]
                   and a["trajectory"] == ref["meta"]["traj_sha256"], "pair")
        end = r["before"]["utc_ns"]
        for k in r["order"]:
            sp.require(r[k+"_utc_ns"] >= end and
                       r[k]["process_ns"] >= round(r[k]["seconds"] * 1e9) > 0, "overlap clock")
            end = r[k+"_utc_ns"] + r[k]["process_ns"]
        z = checks[r["proof"]]
        sp.require((z["cell"], z["proof"], z["trajectory"], z["prefix"], z["output_sha"]) ==
                   (cid, r["proof"], m["traj_sha256"], m["cpu_prefix_steps"], r["output_sha"])
                   and z["audited"] == m["accepted"] > 0 and z["false_acceptances"] == 0
                   and m["cold_mode"] == "overlap-cowork" and m["orbit_dof"] == 0
                   and m["route"] == c["route"], "shadow identity")
        _match(ref, z, c["tau"])
        if sp.device_observed(m, "overlap-cowork"):
            handoffs += 1
        else:
            sp.require(m["kernel_family"] == "cpu_finished_before_gpu_ready" and
                       m["cpu_prefix_steps"] == m["accepted"] and not any(m[k] for k in
                       ("gpu", "handoff_occurred", "gpu_suffix_steps", "launch_count",
                        "h2d_count", "d2h_count", "gpu_error_fallbacks", "fallback_triggered",
                        "fallbacks", "discarded_gpu_steps", "cpu_fallback_steps")), "unknown outcome")
            finished += 1
        wins += a["seconds"] > m["seconds"]
        process += a["process_ns"] > m["process_ns"]
        ratios.append(a["seconds"]/m["seconds"])
    return dict(pairs=len(rows), actual_handoffs=handoffs, cpu_finished=finished,
                solver_wins=wins, process_wins=process, cpu_over_overlap=statistics.geometric_mean(ratios),
                proofs=len(checks), audited=sum(z["audited"] for z in checks), release_eligible=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--build", type=Path)
    opts = p.parse_args()
    if opts.build:
        run(opts.out, opts.build.resolve(), opts.audit)
    print(json.dumps(analyze(opts.out, opts.audit), indent=2))
