"""Read-only S06 forced-serial audit. Standard library only.

Check one separate numerical replay per deterministic (cell, arm) against
every fresh process. Validate logged identities, metadata and accuracy.
This cannot replace raw-array replay, prove which driver ran or qualify an
automatic policy. Cost comparisons are diagnostics even for a fast arm.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct

_CONFIG = (Path(__file__).resolve().parents[1] /
           "research/mosaic_v10q_qualification/N06/COST_DIAGNOSTIC_CONTENDED.json")
_GRID_SHA = "04bfb251e8cf5884e01d06939fd747bf7aecb5f9a0954eab93ef80369679efae"
_CLAIMS = ("release_eligible", "policy_use", "automatic", "confirmed", "qualification_pass")
_ZERO_FIELDS = (
    "fallback_triggered", "fallback_reason", "cpu_fallback_steps", "cpu_fallback_rejected_steps",
    "gpu_error_fallbacks", "discarded_gpu_steps", "cpu_prefix_steps", "cpu_prefix_ns",
    "test_init_delay_us", "test_cpu_step_delay_us", "test_inject_gpu_suffix_fail",
    "handoff_output_idx", "init_thread_total_ns",
)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _uint(x, low=0):
    _require(type(x) is int and low <= x < 2**64, f"integer expected >= {low}")
    return x


def _real(x):
    _require(type(x) in (int, float) and math.isfinite(x) and x >= 0, "invalid nonnegative number")
    return x


def _sha(x):
    _require(type(x) is str and re.fullmatch("[0-9a-f]{64}", x), "invalid SHA-256")
    return x


def _pairs(items):
    d = dict(items)
    _require(len(d) == len(items), "duplicate JSON key")
    return d


def _invalid(x):
    raise ValueError(f"nonfinite JSON number {x}")


def _rows(root, name):
    data = (Path(root) / (name + ".jsonl")).read_bytes()
    return [json.loads(line, object_pairs_hook=_pairs, parse_constant=_invalid)
            for line in data.splitlines()], hashlib.sha256(data).hexdigest()


def grid():
    raw = _CONFIG.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == _GRID_SHA, "calibration SHA-256")
    return {c["cell_id"]: c for c in json.loads(raw)["cells"]}


def _arms(i):
    return ("A", "P", "L", "H", "LH") if i < 2 else ("A", "P", "L")


def _metadata(r, spec):
    m, arm, i = r["meta"], r["arm"], spec["cal_case"]
    gpu, hybrid = arm != "A", arm in ("H", "LH")
    counts = m["counters"]
    _require(all(o.get(k, False) is False for o in (r, m) for k in _CLAIMS), "unearned claim")
    _require(m["success"] is True and _uint(m["status"]) == 0 and m["error"] == ""
             and m["is_cal_case"] is True and m["route"] == spec["route"]
             and _uint(m["outputs"]) == 101, "execution")
    _require(m["gpu"] is gpu and m["companion_loaded"] is gpu and
             m["cold_mode"] == ("serial-gpu" if gpu else "gate")
             and m["gate_decision"] == ("FastCudaDeviceResident" if gpu else "CpuOnly")
             and m["enabled_flags"] == ("BA" if gpu else "B"), "device path")
    _require(_uint(m["orbit_dof"]) == (0 if gpu else (0, 0, 72, 153)[i]), "CPU baseline")
    family = "cpu"
    if gpu:
        if i < 2:
            family = "brusselator_1d_rodas5p_" + ("cr_warp_pcr" if hybrid else "pcr")
        else:
            model = "gray_scott_2d_" if i == 2 else "allen_cahn_2d_"
            family = model + spec["route"].split("_")[0].lower() + "_halo"
    _require(_uint(m["hybrid_tag"]) == (6032 if hybrid else 0)
             and m["kernel_family"] == family, "kernel path")
    _require(m["handoff_occurred"] is False and m["audit_prefix"] == -1 and
             _real(m["handoff_t"]) == _real(m["handoff_h_proposed"]) == 0 and
             all(_uint(m[k]) == 0 for k in _ZERO_FIELDS), "injection, handoff or fallback")
    _require(all(_uint(counts[k]) == 0 for k in ("fallbacks", "fd_rhs_evals",
                                                  "hot_loop_heap_allocs")), "unauthorized work")
    accepted = _uint(counts["accepted_steps"], 1)
    attempts = accepted + _uint(counts["rejected_steps"])
    _require(_uint(m["total_work_accepted_steps"]) == accepted
             and _uint(m["gpu_suffix_steps"]) == (accepted if gpu else 0), "step counts")
    _require(_uint(counts["rhs_evals"]) > 0 and
             _uint(counts["linear_factorizations"]) == (attempts if i < 2 else 0) and
             _uint(counts["linear_solves"]) == (8 * attempts if i < 2 else 0), "stage counts")
    _require(_real(m["max_backward_error"]) <= 1e-11, "backward error")
    _require(all(_uint(m[k]) == int(gpu) for k in ("h2d_count", "d2h_count", "launch_count"))
             and _uint(counts["cuda_kernel_launches"]) == int(gpu)
             and (_uint(counts["cuda_h2d_bytes"]) > 0) == gpu
             and (_uint(counts["cuda_d2h_bytes"]) > 0) == gpu, "device transfers")
    coop, blocks = _uint(m["cooperative_launch"]), _uint(m["grid_blocks"])
    _require((blocks > 0) == gpu and coop == int(blocks > 1)
             and (not hybrid or blocks == 1), "launch geometry")
    # The driver prints seconds with exactly 9 fractional places.
    elapsed = _real(m["seconds"])
    _require(0 < elapsed <= 120 and round(elapsed, 9) == elapsed, "invalid wall clock")
    wall = round(elapsed * 1_000_000_000)
    init = _uint(m["companion_load_ns"]) + _uint(m["workspace_create_ns"])
    body, teardown = _uint(m["gpu_suffix_ns"]), _uint(m["teardown_ns"])
    _require(all((n > 0) == gpu for n in (init, body, teardown))
             and init + body + teardown <= wall, "invalid phase clock")
    _sha(m["traj_sha256"])
    _sha(r["binary"])
    _sha(r["stdout_sha256"])
    if gpu:
        _sha(r["library"])
    else:
        _require(r["library"] is None, "library on CPU")
    return wall, init, body, teardown


def _match(cpu, dev, tau):
    _require(cpu["gap"] == dev["gap"], "different references")
    for x in (cpu["gap"], dev["gap"], cpu["errors"], dev["errors"]):
        _require(type(x) is list and len(x) == 2, "expected two metrics")
        for v in x:
            _real(v)
    for a, b, gap in zip(cpu["errors"], dev["errors"], cpu["gap"], strict=True):
        lo, hi = min(a, b) - gap, max(a, b) + gap
        _require(0 < lo and hi <= tau and gap <= tau/100 and hi <= 1.25*lo, "error mismatch")


def _same(r, proof):
    _require(all(r[k] == proof[k] for k in ("binary", "library", "stdout_sha256")), "arm identity")
    m, p = r["meta"], proof["meta"]
    for key in ("traj_sha256", "grid_blocks", "kernel_family", "max_backward_error"):
        _require(m[key] == p[key], "replay disagreement " + key)
    for key in ("accepted_steps", "rejected_steps", "rhs_evals", "linear_solves", "linear_factorizations"):
        _require(m["counters"][key] == p["counters"][key], "work drift " + key)


def _verification(row, wall):
    n = _uint(row["audited"], 1)
    v = row["verification"]
    _require(n == row["meta"]["counters"]["accepted_steps"] and
             all(_uint(v[k]) == n for k in ("expected_accept_count", "audited_accept_count", "record_count"))
             and _uint(row["false_acceptances"]) == _uint(v["false_acceptances"]) == 0
             and _uint(v["violations_count"]) == 0 and v["violations"] == []
             and row["passed"] is True and v["passed"] is True
             and v["step_id_set_exact_match"] is True and v["step_id_order_exact_match"] is True
             and v["audit_kind"] == "independent_fp64_replay"
             and v["traj_sha256"] in (None, row["meta"]["traj_sha256"])
             and _real(v["max_replayed_wrms"]) <= 1
             and _real(v["max_replayed_bwd_err"]) <= 1e-11, "failed audit")
    _real(v["max_state_diff"])
    _real(row["dense_max"])
    _uint(row["utc_ns"], 1)
    _require(_uint(row["audit_ns"]) >= _uint(row["process_ns"]) >= wall, "audit clock")
    size = _uint(row["ledger_bytes"], 1)
    width = row["meta"]["orbit_dof"]
    if width:
        _require(size == n * (10+9*width)*8, "orbit ledger length")
    return n


def _compare(cpu, dev):
    low = min(r[0] for r in cpu)
    high = max(r[0] for r in cpu)
    min_init, min_body = [min(r[j] for r in dev) for j in (1, 2)]
    wall, init, body, end = [max(r[j] for r in dev) for j in range(4)]
    # Each phase maximum may come from a different repetition.
    upper = max(wall, init + body + end)
    delta5 = 5*upper - 4*low
    def ratio(i):
        return statistics.geometric_mean(a[i]/b[i] for a, b in zip(cpu, dev, strict=True))
    return dict(cpu_min_ns=low, cpu_max_ns=high, wall_max_ns=wall,
                init_min_ns=min_init, init_max_ns=init, suffix_min_ns=min_body, suffix_max_ns=body,
                init_alone_over_target=5*min_init > 4*high,
                suffix_alone_over_target=5*min_body > 4*high,
                teardown_max_ns=end, component_upper_ns=init+body+end, strict_upper_ns=upper,
                empirical_wall_and_components=delta5 <= 0, deficit_ms=delta5/5e6,
                solver_ratio=ratio(0), process_ratio=ratio(4),
                paired_process_wins=sum(a[4] > b[4] for a, b in zip(cpu, dev, strict=True)),
                paired_solver_wins=sum(a[0] > b[0] for a, b in zip(cpu, dev, strict=True)))


def _review(runs, audits):
    specs = grid()
    keys = {(cid, arm) for cid, spec in specs.items() for arm in _arms(spec["cal_case"])}
    _require(len(audits) == len(keys) == 48 and len(runs) == 4*len(keys), "coverage")
    proofs, libs, binaries = {}, {}, set()
    total = 0
    for r in audits:
        cid, arm = key = (r["cell"], r["arm"])
        _require(key in keys and key not in proofs, "unexpected or repeated audit")
        wall, *_ = _metadata(r, specs[cid])
        _sha(r["ledger_sha256"])
        total += _verification(r, wall)
        proofs[key] = r
        _require(libs.setdefault(arm, r["library"]) == r["library"], "library drift")
        binaries.add(r["binary"])
    _require(len(binaries) == 1 and len(set(libs.values())) == 5, "build drift or aliased library")
    times, layouts, timestamps = {}, {}, {r["utc_ns"] for r in audits}
    _require(len(timestamps) == len(audits), "duplicate audit timestamp")
    previous_end = 0
    for r in runs:
        cid, arm = key = (r["cell"], r["arm"])
        _require(key in keys, "unknown run")
        spec = specs[cid]
        block, slot = _uint(r["block"]), _uint(r["slot"])
        _require(block < 4 and slot < len(_arms(spec["cal_case"])), "block range")
        k = (cid, arm, block)
        position = (cid, block, slot)
        stamp = _uint(r["utc_ns"], 1)
        _require(stamp >= previous_end, "run order or overlapping children")
        _require(k not in times and position not in layouts and stamp not in timestamps,
                 "duplicated arm, slot or timestamp")
        timestamps.add(stamp)
        layout = _metadata(r, spec)
        _same(r, proofs[key])
        process = _uint(r["process_ns"], 1)
        previous_end = stamp + process
        _require(process >= layout[0], "process shorter than solver")
        times[k] = (*layout, process)
        layouts[position] = (arm, stamp)
    cells = {}
    for cid, spec in specs.items():
        arms = _arms(spec["cal_case"])
        order = []
        for block in range(4):
            sequence = [layouts[cid, block, j] for j in range(len(arms))]
            stamps = [x[1] for x in sequence]
            _require(stamps == sorted(stamps), "wrong chronological order")
            order.append([x[0] for x in sequence])
        _require(order[0] == order[1][::-1] and order[2] == order[3][::-1], "unbalanced order")
        cpu = [times[cid, "A", j] for j in range(4)]
        cells[cid] = {}
        for arm in arms[1:]:
            _match(proofs[cid, "A"], proofs[cid, arm], spec["tau"])
            cells[cid][arm] = _compare(cpu, [times[cid, arm, j] for j in range(4)])
    return dict(scope="Per-arm numerical audit and four forced-serial observations per cell",
                release_eligible=False, policy_use=False, runs=len(runs), audits=len(audits),
                steps_replayed=total, binary=next(iter(binaries)), libraries=libs, cells=cells)


def review(runs, audits):
    try:
        return _review(runs, audits)
    except (KeyError, IndexError, TypeError, OverflowError) as error:
        raise ValueError(f"incomplete or malformed evidence {error}") from error


def _snapshot(record):
    _require(type(record["gpu"]) is str and record["gpu"].strip()
             and len(record["load"]) == 3, "missing snapshot")
    for v in record["load"]:
        _real(v)
    return _uint(record["utc_ns"], 1)


def _schedule(directory, runs):
    result = {}
    plan = directory/"plan.json"
    if plan.exists():
        raw = plan.read_bytes()
        p = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_invalid)
        _require(p["source_config"] == _GRID_SHA and p["single_ivp"] is True and
                 p["release_eligible"] is False and p["policy_use"] is False, "invalid plan")
        _sha(p["harness"])
        _require(_snapshot(p["first"]) < runs[0]["utc_ns"], "first snapshot")
        seq = [[r["block"], r["slot"], r["cell"], r["arm"]] for r in runs]
        _require(p["schedule"] == seq, "schedule mismatch")
        result["plan_sha256"] = hashlib.sha256(raw).hexdigest()
    if (directory/"load.jsonl").exists():
        records, result["load_sha256"] = _rows(directory, "load")
        starts = [j for j, row in enumerate(runs) if row["slot"] == 0]
        _require(len(records) == len(starts)+1 == 49, "incomplete snapshots")
        for record, j in zip(records[:-1], starts, strict=True):
            r = runs[j]
            prev = runs[j-1]["utc_ns"] if j else 0
            _require(prev < _snapshot(record) < r["utc_ns"] and record["cell"] == r["cell"]
                     and _uint(record["block"]) == r["block"], "snapshot order")
        _require(records[-1]["final"] is True and
                 _snapshot(records[-1]) > runs[-1]["utc_ns"], "last snapshot")
        result["snapshots"] = len(records)
    return result


def _raw_digests(directory, proofs):
    """Bind compressed ledgers and dense outputs. No hidden stages are inferred."""
    specs = grid()
    for p in proofs:
        n = specs[p["cell"]]["dim"]
        ext = ".f64" if p["meta"]["orbit_dof"] else ".jsonl"
        name = p["cell"].replace(":", "_") + "-" + p["arm"] + ext
        with gzip.open(directory/(name+".gz"), "rb") as f:
            digest, size = hashlib.sha256(), 0
            while chunk := f.read(1 << 20):
                digest.update(chunk)
                size += len(chunk)
            _require(size == p["ledger_bytes"] and digest.hexdigest() == p["ledger_sha256"],
                     "ledger digest mismatch " + name)
        with gzip.open(directory/(name+".outputs.gz"), "rb") as f:
            data = f.read(101*n*8 + 1)
        header = struct.pack("<QQQ", n, 101, p["audited"])
        _require(len(data) == 101*n*8 and hashlib.sha256(data).hexdigest() == p["stdout_sha256"]
                 and hashlib.sha256(header+data).hexdigest() == p["meta"]["traj_sha256"]
                 and all(math.isfinite(x) for x, in struct.iter_unpack("<d", data)),
                 "trajectory digest mismatch " + name)
    return len(proofs)


def check(directory, raw=None):
    runs, r_hash = _rows(directory, "runs")
    proofs, a_hash = _rows(directory, "audit")
    result = dict(review(runs, proofs), runs_sha256=r_hash, audit_sha256=a_hash,
                  raw_digest_pairs=0)
    result.update(_schedule(Path(directory), runs))
    if raw is not None:
        result["raw_digest_pairs"] = _raw_digests(Path(raw), proofs)
    return result


def self_test(directory):
    """Mutate copies only. A broken control must prevent any reported success."""
    runs, _ = _rows(directory, "runs")
    proofs, _ = _rows(directory, "audit")
    review(runs, proofs)
    g = next(i for i, x in enumerate(runs) if x["arm"] == "H")
    changes = [
        lambda x, y: x.pop(),
        lambda x, y: y.pop(),
        lambda x, y: x[g].update(release_eligible=True),
        lambda x, y: x[g]["meta"].update(hybrid_tag=0),
        lambda x, y: x[g]["meta"].update(cpu_fallback_steps=1),
        lambda x, y: x[g]["meta"].update(gpu_suffix_ns=2**62),
        lambda x, y: x[g]["meta"].update(launch_count=0),
        lambda x, y: x[g]["meta"].update(test_init_delay_us=1),
        lambda x, y: x[g].update(process_ns=0),
        lambda x, y: x[g].update(stdout_sha256="bad"),
        lambda x, y: y[0].update(false_acceptances=False),
        lambda x, y: y[0].update(gap=[1.0, 1.0]),
        lambda x, y: y[0].update(audited=0),
        lambda x, y: y[0]["verification"].update(max_replayed_wrms=1.001),
        lambda x, y: y[0]["verification"].update(step_id_set_exact_match=False),
    ]
    for idx, change in enumerate(changes):
        x, y = copy.deepcopy((runs, proofs))
        change(x, y)
        try:
            review(x, y)
        except ValueError:
            continue
        raise AssertionError(f"negative control {idx} accepted")
    return len(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--raw", type=Path, help="Also check compressed ledger and output digests")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = check(args.directory, raw=args.raw)
    if args.self_test:
        result["negative_controls"] = self_test(args.directory)
    print(json.dumps(result, indent=2, allow_nan=False))
