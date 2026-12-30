"""Verify previously collected paired timings and optionally check every raw RK dump.

Run once with --primary DIR --reverse DIR --archive NEW_DIR to make the portable
evidence. Run again with only --archive DIR to check the published statistics.
No CUDA measurements or qualification decisions are made by this program.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import geometric_mean

from benchmarks import shared_probe as p
from benchmarks.replay_shared_cost import INPUTS


def _ratio(x, key):
    if key == "solver":
        return x["seconds"]
    if key == "process_and_replay":
        return x["process_ns"] + x["audit_ns"]
    if key == "process":
        return x["process_ns"]
    return x["child_cpu_ns"]


def aggregate(archive, primary=None, reverse=None):
    p.require((primary is None) == (reverse is None), "need both raw directories")
    if primary:
        archive.mkdir(parents=True, exist_ok=False)
    p.require(p.digest(p.CONFIG) == INPUTS["shared_host"][1], "input changed")
    cells = {x["cell_id"]: x for x in json.loads(p.CONFIG.read_text())["cells"]
             if x["cal_case"] in (2, 3)}
    p.require(len(cells) == 6, "missing cells")
    baseline, identifiers = {}, {}
    tested = set()
    files = {}
    total = 0
    pairs = 0
    result = dict(scope="CPU calibration, no inference on GPU eligibility", release_eligible=False)
    for phase, source, seed in (("primary", primary, 20261230), ("reverse", reverse, 20261248)):
        keys = ["solver", "process", "process_and_replay"]
        if phase == "reverse":
            keys.append("child_cpu")
        for mode in ("cpu-orbit", "orbit-control"):
            name = phase + "-" + mode
            records = {}
            portable = archive / (name + ".jsonl")
            if source is None:
                saved = [json.loads(line) for line in portable.read_text().splitlines()]
                p.require(len(saved) == len(cells), "incorrect archive length")
            else:
                saved = []
            for ix, (cid, spec) in enumerate(cells.items()):
                if source:
                    path = source / mode / cid.replace(":", "_")
                    x = json.loads((path / "result.json").read_text())
                    saved.append(x)
                    p.require(json.loads((path / "plan.json").read_text()) == x["contract"]
                              and not (path / "failure.json").exists(), "partial run")
                else:
                    x = saved[ix]
                c = x["contract"]
                plan = p.orders(4, seed)
                rows = x["rows"]
                p.require(c["cell"] == {k: spec[k] for k in
                          ("cell_id","cal_case","dim","tau","route","rtol","atol")}
                          and c["seed"] == seed and c["plan"] == plan and c["mode"] == mode
                          and c["source_config"] == p.digest(p.CONFIG)
                          and c["release_eligible"] is False and c["cuda_lib"] is None
                          and x["pairs"] == len(rows) == len(plan) and x["gpu_pairs"] == 0
                          and not x["complete_gpu_coverage"] and x["controls_only"], "bad plan")
                for field in ("binary", "numpy", "scipy", "python", "source_config", "sources"):
                    key = phase if field == "sources" else "common"
                    group = baseline.setdefault(key, {})
                    p.require(group.setdefault(field, c[field]) == c[field], "source drift")
                replayed = 0
                for j, r in enumerate(rows):
                    if source:
                        p.require(json.loads((path / f"pair-{j:03}.json").read_text()) == r,
                                  "raw pair changed")
                    stamp = (r["before"]["utc_ns"], r["after"]["utc_ns"])
                    p.require(stamp[1] > stamp[0] and stamp not in tested, "reused pair")
                    tested.add(stamp)
                    for label in "AB":
                        a = r[label]
                        width = (72 if spec["cal_case"] == 2 else 153) if (
                            label == "B" or mode == "orbit-control") else 0
                        p.require(a["gpu"] is False and a["full_rk"] is True
                                  and a["route"] == spec["route"] and a["orbit_dof"] == width
                                  and a["seconds"] == r[label.lower()]
                                  and type(a["audited"]) is int and a["accepted"] == a["audited"] > 0
                                  and all(type(a[k]) is int and a[k] == 0 for k in
                                          ("false_acceptances", "fallbacks", "fallback_triggered",
                                           "gpu_error_fallbacks", "discarded_gpu_steps", "h2d_count",
                                           "d2h_count", "launch_count", "gpu_suffix_steps"))
                                  and a["ledger_bytes"] == 8*a["accepted"]*(10+9*(width or spec["dim"]))
                                  and a["audit_ns"] > 0, "bad telemetry")
                        if source:
                            raw = path / f"{j:03}-{label}.f64"
                            p.require(p.digest(raw) == a["ledger_sha256"] and
                                      raw.stat().st_size == a["ledger_bytes"], "ledger mismatch")
                        key = (cid, width)
                        value = (a["traj_sha256"], a["ledger_sha256"], a["accepted"],
                                 a["errors"], x["reference_gap"])
                        p.require(identifiers.setdefault(key, value) == value, "numerical drift")
                        replayed += a["audited"]
                    p.require(all(p.matching(spec["tau"], *z) for z in zip(
                        r["A"]["errors"], r["B"]["errors"], x["reference_gap"], strict=True)),
                        "accuracy mismatch")
                    p.require(0 <= r["max_abs_delta"] < math.inf and
                              (mode == "cpu-orbit" or r["max_abs_delta"] == 0), "control drift")
                p.require(replayed == x["total_replayed"], "replay count")
                total += replayed
                pairs += len(rows)
                rec = dict(accepted=rows[0]["A"]["accepted"], replayed=replayed,
                           max_delta=max(r["max_abs_delta"] for r in rows))
                for k in keys:
                    summary = p.summarize([dict(r, a=_ratio(r["A"], k), b=_ratio(r["B"], k))
                                           for r in rows], plan)
                    expected = x["summary"] if k == "solver" else x["summary"][k]
                    p.require(all(math.isclose(u, v, rel_tol=1e-12) for u, v in zip(
                        [summary["ratio"], *summary["interval"], *summary["order_ratio"].values()],
                        [expected["ratio"], *expected["interval"], *expected["order_ratio"].values()],
                        strict=True)), "summary changed")
                    rec[k] = summary["ratio"]
                    if k == "solver":
                        rec["interval"] = summary["interval"]
                        rec["by_order"] = summary["order_ratio"]
                    rec[k+"_ms"] = [geometric_mean(_ratio(r[z], k) for r in rows)
                                    * (1e3 if k == "solver" else 1e-6) for z in "AB"]
                records[cid] = rec
            if source:
                with portable.open("x") as f:
                    for x in saved:
                        f.write(json.dumps(x, separators=(",", ":"), allow_nan=False)+"\n")
            files[portable.name] = p.digest(portable)
            result[name] = dict(cells=records, equal_cell_geomean={
                k: geometric_mean(r[k] for r in records.values()) for k in keys})
    return dict(result, pairs=pairs, accepted_step_replays=total, distinct_paths=len(identifiers),
                sources=baseline, sha256=files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "reverse", "archive"):
        parser.add_argument("--" + name, type=Path, required=name == "archive")
    print(json.dumps(aggregate(**vars(parser.parse_args())), indent=2, allow_nan=False))
