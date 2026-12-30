"""Recompute the S06 shared-host diagnostic, including unfavorable controls.

Reads the committed evidence only. No hardware access, fit, or route changes.
The separate --raw verification is required to repeat decompressed hashes.
"""
import hashlib
import json
from pathlib import Path
from statistics import geometric_mean, median

from benchmarks import s06_independent as audit
from benchmarks import s06_controls as control
from benchmarks import s06_context as context

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "research/s06_cuda_20261230"
need = audit._require


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def span(seq):
    vals = list(seq)
    return [min(vals), median(vals), max(vals)]


def phases(r):
    m = r["meta"]
    return (round(m["seconds"]*1e9),
            m.get("workspace_create_ns", 0) + m.get("companion_load_ns", 0),
            m.get("gpu_suffix_ns", 0), m.get("teardown_ns", 0), r["process_ns"])


def paired(values, key_a, key_b, phase):
    ratios = [v[key_a][phase]/v[key_b][phase] for v in values if key_a in v and key_b in v]
    return dict(n=len(ratios), faster_second=sum(x > 1 for x in ratios),
                geometric_ratio=geometric_mean(ratios))


def grouped(rows, label):
    d = {}
    for r in rows:
        d.setdefault((r["cell"], r["block"]), {})[r[label]] = phases(r)
    return d


def comparison(rows, label, arms):
    groups = grouped(rows, label)
    pairs = [(cell, block, k, v["A"], v[k]) for (cell, block), v in groups.items()
             for k in arms if k in v]
    cells = {}
    exceptions = []
    for cid, block, k, cpu, gpu in pairs:
        cells.setdefault((cid, k), []).append((cpu, gpu))
        if gpu[2] < cpu[0]:
            exceptions.append(dict(cell=cid, block=block, arm=k, cpu_ns=cpu[0],
                                   gpu_body_ns=gpu[2], gpu_teardown_ns=gpu[3]))
    results = {}
    for (cid, k), arr in cells.items():
        need(len(arr) == 4, "incomplete cell")
        cpus, devs = zip(*arr)
        record = audit._compare(cpus, devs)
        record.update(medians_ms=[median(times)/1e6 for times in zip(*devs)],
                      cpu_median_ms=median(c[0] for c in cpus)/1e6)
        results[cid+"_"+k] = record
    vals = list(results.values())
    return dict(pairs=len(pairs), cells=results,
                solver_wins=sum(r["paired_solver_wins"] for r in vals),
                process_wins=sum(r["paired_process_wins"] for r in vals),
                strict=sum(r["empirical_wall_and_components"] for r in vals),
                least_init_to_max_cpu=min(r["init_min_ns"]/r["cpu_max_ns"] for r in vals),
                least_body_to_max_cpu=min(r["suffix_min_ns"]/r["cpu_max_ns"] for r in vals),
                after_removing_init=sum(g[0]-g[1] < c[0] for *_, c, g in pairs),
                body_plus_teardown_wins=sum(g[2]+g[3] < c[0] for *_, c, g in pairs),
                body_only_exceptions=exceptions)


def controls(runs, design, snapshots, refs):
    need(design["policy_use"] is False and design["plan"] ==
         [[r["cell"], r["block"], r["slot"], r["label"]] for r in runs] ==
         list(map(list, control.sequence())), "control schedule")
    need(len(snapshots) == 49 and snapshots[-1]["final"] is True, "control snapshots")
    end = audit._snapshot(design["before"])
    frames = iter(snapshots[:-1])
    for r in runs:
        spec = audit.grid()[r["cell"]]
        if not r["slot"]:
            snap = next(frames)
            need((snap["cell"], snap["block"]) == (r["cell"], r["block"])
                 and end <= audit._snapshot(snap) < r["utc_ns"], "control snapshot order")
        need(r["utc_ns"] >= end, "overlapping children")
        end = r["utc_ns"] + audit._uint(r["process_ns"], 1)
        arm, m = r["arm"], r["meta"]
        need(r["preload"] == ("0" if r["label"] == "J" else "default"), "preload label")
        if arm == "V":
            base = refs[r["cell"], "A"]
            need(m["accepted"] == base["audited"] and m["route"] == spec["route"]
                 and not m["handoff_occurred"] and m["kernel_family"] == "cpu"
                 and m["process_ns"] == r["process_ns"], "CPU control identity")
        elif arm == "L8":
            base = refs[r["cell"], "L"]
            need(m["hybrid_tag"] == 6008 and m["counters"]["accepted_steps"] == base["audited"]
                 and m["counters"]["rejected_steps"] == base["meta"]["counters"]["rejected_steps"]
                 and r["library"] != base["library"], "all-residual control identity")
        else:
            audit._same(r, refs[r["cell"], arm])
    need(audit._snapshot(snapshots[-1]) >= end, "missing final observation")
    groups = grouped(runs, "label")
    sub = [v for v in groups.values() if "L8" in v]
    order = {}
    for first in ("D", "L8"):
        group = [g for g in sub if next(k for k in g if k in ("L8", "D")) == first]
        need(len(group) == 12, "unbalanced PCR comparison")
        order[first+"_first"] = [paired(group, "L8", "D", i) for i in (0, 2, 4)]
    return order


def profiles(rows, refs):
    expect = {(f"cal-{i}:1e-08", a, j) for i in range(4)
              for a in audit._arms(i)[1:] for j in range(3)}
    shares, fences, buckets = [], [], {}
    for r in rows:
        cid, arm = r["cell"], r["arm"]
        spec = audit.grid()[cid]
        tag = cid, arm, r["trial"]
        need(tag in expect, "profile identity")
        expect.remove(tag)
        _, init, body, _ = audit._metadata(r, spec)
        audit._same(r, refs[cid, arm])
        x, y = r["phases"]
        stiff, lean = spec["cal_case"] < 2, "L" in arm
        need(x["event"] == "init" and y["event"] == ("rodas" if stiff else "erk")
             and x["unit"] == y["unit"] == "ns" and x["lean"] == y["lean"] == int(lean)
             and x["global_r"] == int(stiff and not lean)
             and x["erk_workspace"] == int(not stiff or not lean), "profile path")
        cols = ("get_device", "attributes", "occupancy", "dynamic", "stream")
        cost = sum(audit._uint(x[c]) for c in cols)
        need(cost + sum(audit._uint(x[c]) for c in ("pinned", "device_alloc_upload", "fence"))
             <= init and sum(audit._uint(y[c]) for c in
                             ("pack_h2d", "setup_launch", "d2h_enqueue", "fence")) <= body,
             "impossible trace duration")
        shares.append(cost/init)
        if stiff:
            fences.append(y["fence"]/body)
        buckets.setdefault(cid+"_"+arm, []).append(x)
    need(not expect, "incomplete profiles")
    return dict(n=len(rows), startup_fraction=span(shares), stiff_fence_fraction=span(fences),
                startup_median_ms={k: {c: median(x[c] for x in v)/1e6 for c in cols}
                                   for k, v in buckets.items()})


def summarize():
    data = HERE/"data"
    root = audit.check(data)
    runs, load, extra, snaps, replay, traces = (
        audit._rows(data, n)[0] for n in ("runs", "load", "controls", "controls-load",
                                         "audit", "profile"))
    refs = {(r["cell"], r["arm"]): r for r in replay}
    design = json.loads((data/"controls-design.json").read_bytes())
    need(design["source"] == digest(ROOT/"benchmarks/s06_controls.py") and
         design["evidence"] == root["audit_sha256"] and
         json.loads((data/"plan.json").read_bytes())["harness"] ==
         digest(ROOT/"benchmarks/s06_device.py"), "collection source")
    tests = json.loads((HERE/"CUDA_CHECKS.json").read_bytes())
    need(digest(ROOT/"tests/cuda/test_s06_block_cr.cu") == tests["fixture"]
         and len(tests["scoped_driver_memcheck"]) == 4, "fixture identity")
    for x in tests["scoped_driver_memcheck"]:
        ref = refs[x["cell"], x["arm"]]["meta"]
        need(x["trajectory"] == ref["traj_sha256"] and x["tag"] == ref["hybrid_tag"]
             and x["report"][-1].endswith("SUMMARY: 0 errors"), "integration memcheck")
    check = control.analyze(data/"controls.jsonl", data/"audit.jsonl")
    order = controls(extra, design, snaps, refs)
    groups = list(grouped(runs, "arm").values())
    def summary(s):
        return dict(load1=span(r["load"][0] for r in s),
                    free_MiB=span(int(r["gpu"].split(", ")[2]) for r in s),
                    gpu_util=span(int(r["gpu"].split(", ")[3]) for r in s))
    return dict(release_eligible=False, policy_use=False,
                data_sha256={p.name: digest(p) for p in sorted(data.glob("*.json*"))},
                load=[summary(load), summary(snaps)],
                driver_median_ms=context.analyze(data/"driver.jsonl"),
                main=comparison(runs, "arm", ("P", "L", "H", "LH")),
                additional=comparison(extra, "label", ("D", "J", "L8")),
                profiles=profiles(traces, refs), control_sha=check["p8"], order=order,
                init=[paired(groups, a, b, 1) for a, b in (("P", "L"), ("H", "LH"))],
                body=[paired(groups, a, b, 2) for a, b in (("P", "H"), ("L", "LH"))],
                maxima={k: max(r["verification"][k] for r in replay) for k in
                        ("max_replayed_wrms", "max_state_diff", "max_replayed_bwd_err")},
                dense_max=max(r["dense_max"] for r in replay),
                reported_backward={k: max(r["meta"]["max_backward_error"] for r in
                    runs+extra if r["arm"] == k) for k in ("P", "L", "H", "LH", "L8")})


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2, allow_nan=False))
