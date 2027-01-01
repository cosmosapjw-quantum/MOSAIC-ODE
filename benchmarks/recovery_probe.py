"""One calibration cell. Positive probe budget is deliberately synthetic."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from benchmarks import run_shared_cost as r

LIMITS = ["--probe-prefix-budget", "--cpu-est-ns", "100000000000", "--gpu-est-ns",
          "10000000", "--cold-init-ns", "1000000000"]


def run(binary, library, refs, out):
    out.mkdir(exist_ok=False)
    spec = r._load_cell_specs(r.DEFAULT_S04_CONFIG)[1]
    if spec["cell_id"] != "cal-0:1e-06":
        raise ValueError("wrong calibration cell")
    manifest = json.loads(r.DEFAULT_S04_CONFIG.read_text())["disjointness"]["cal_ref_sha256"]
    files = {"binary": binary, "companion": library, "config": r.DEFAULT_S04_CONFIG,
             **{k: refs/k for k in ("cal-0-Radau.npy", "cal-0-BDF.npy")}}
    hashes = {k: r._sha256_file(f) for k, f in files.items()}
    if hashes["config"] != r.Q_CONFIG_SHA256 or any(hashes[k] != manifest[k] for k in list(files)[3:]):
        raise ValueError("calibration reference drift")
    radau = np.load(files["cal-0-Radau.npy"], allow_pickle=False)
    gap = r.errors(np.load(files["cal-0-BDF.npy"], allow_pickle=False), radau)
    records = {}
    routes = {"cpu-abstain": ["--arm", "A"], "serial-gpu": ["--arm", "B", "--cold-mode", "serial-gpu"],
              "probe": ["--arm", "B", "--cold-mode", "causal-gate", *LIMITS]}
    f, jac = r._oracle_callables(0, True)
    for shadow in (False, True):
        for k, flags in routes.items():
            label = k + ("-shadow" if shadow else "")
            cache = out / (label + "-cache")
            cache.mkdir()
            cmd = [str(binary), "--phase", "cold", "--cal-case", "0", "--route", spec["route"],
                   "--rtol", repr(spec["rtol"]), "--atol", repr(spec["atol"]), *flags]
            if k != "cpu-abstain":
                cmd += ["--lib", str(library)]
            path = out / (label + ".jsonl")
            if shadow:
                cmd += ["--audit-ledger", str(path)]
            p = subprocess.run(cmd, capture_output=True, timeout=120,
                               env=dict(os.environ, CUDA_CACHE_PATH=str(cache.resolve())))
            (out/(label + ".json")).write_bytes(p.stderr)
            (out/(label + ".bin")).write_bytes(p.stdout)
            p.check_returncode()
            meta = json.loads(p.stderr, object_pairs_hook=r.oracle._no_duplicate_keys,
                              parse_constant=r.oracle._reject_json_constant)
            traj = np.frombuffer(p.stdout, dtype=np.float64).reshape(101, spec["dim"])
            r._validate_traj(spec, meta, traj)
            if not shadow:
                records[k] = dict(meta=meta, errors=r.errors(traj, radau),
                                  valid_standard_route=r._path_valid(meta, k) if k != "probe" else None)
                continue
            ledger = r.oracle.load_step_ledger(path)
            replay = r.oracle.replay_step_ledger(
                ledger, rhs=f, rodas_W_banded=jac, expected_accept_count=meta["counters"]["accepted_steps"],
                expected_rtol=spec["rtol"], expected_atol=spec["atol"], require_wrms_match=True)
            plain = records[k]["meta"]
            records[k].update(
                shadow_same=(r._identity(plain) == r._identity(meta) and
                             p.stdout == (out/(k + ".bin")).read_bytes()),
                shadow_valid_standard_route=r._path_valid(meta, k) if k != "probe" else None,
                ledger_sha256=r._sha256_file(path), replay={j: replay[j] for j in
                ("passed", "audited_accept_count", "false_acceptances", "violations_count",
                 "step_id_order_exact_match", "step_id_set_exact_match")},
                matches_cpu=all(r.matching(spec["tau"], *q) for q in
                                zip(records["cpu-abstain"]["errors"], records[k]["errors"], gap, strict=True)))
    if hashes != {k: r._sha256_file(f) for k, f in files.items()}:
        raise ValueError("input drift")
    return dict(scope="one calibration cell, fixed order, synthetic restart probe, no policy inference",
                spec=spec, injected_cli=LIMITS, hashes=hashes, reference_gap=gap, records=records,
                confirmation_launches=0, release_eligible=False)


def verify_saved(out, refs):
    """Replay the raw diagnostic. An observed restart never certifies automatic routing."""
    result = json.loads((out / "PROBE.json").read_bytes(), object_pairs_hook=r.oracle._no_duplicate_keys,
                        parse_constant=r.oracle._reject_json_constant)
    spec = r._load_cell_specs(r.DEFAULT_S04_CONFIG)[1]
    if (result["spec"] != spec or result["injected_cli"] != LIMITS
            or result["release_eligible"] is not False or result["confirmation_launches"] != 0
            or set(result["records"]) != {"probe", "cpu-abstain", "serial-gpu"}):
        raise ValueError("wrong scope")
    digest = json.loads(r.DEFAULT_S04_CONFIG.read_text())["disjointness"]["cal_ref_sha256"]
    for name in ("cal-0-Radau.npy", "cal-0-BDF.npy"):
        if not (r._sha256_file(refs/name) == digest[name] == result["hashes"][name]):
            raise ValueError("wrong reference")
    radau = np.load(refs/"cal-0-Radau.npy", allow_pickle=False)
    gap = r.errors(np.load(refs/"cal-0-BDF.npy", allow_pickle=False), radau)
    if gap != result["reference_gap"]:
        raise ValueError("reference disagreement drift")
    f, jac = r._oracle_callables(0, True)
    total = 0
    for mode, row in result["records"].items():
        p = out / (mode + "-shadow.jsonl")
        if r._sha256_file(p) != row["ledger_sha256"]:
            raise ValueError("ledger drift")
        steps = r.oracle.load_step_ledger(p)
        count = len(steps)
        replay = r.oracle.replay_step_ledger(
            steps, rhs=f, rodas_W_banded=jac, expected_accept_count=count,
            expected_rtol=spec["rtol"], expected_atol=spec["atol"], require_wrms_match=True)
        if (not count or not replay["passed"] or replay["audited_accept_count"] != count or
                replay["false_acceptances"] != 0 or replay["violations_count"] != 0
                or row["replay"] != {k: replay[k] for k in ("passed", "audited_accept_count",
                    "false_acceptances", "violations_count", "step_id_order_exact_match",
                    "step_id_set_exact_match")} or not row["shadow_same"] or not row["matches_cpu"]):
            raise ValueError("step mismatch")
        total += count
        # RODAS5P clips each accepted interval at the next scheduled output.
        points = [steps[0]["y0"]]
        for t in np.linspace(.1, 10., 100):
            hit = [s["y1"] for s in steps if abs(s["t1"]-t) <= 1e-12]
            if len(hit) != 1:
                raise ValueError("missing or duplicate scheduled endpoint")
            points.append(hit[0])
        for suffix in ("", "-shadow"):
            stem = mode + suffix
            meta = json.loads((out / (stem + ".json")).read_bytes(),
                              object_pairs_hook=r.oracle._no_duplicate_keys,
                              parse_constant=r.oracle._reject_json_constant)
            data = (out / (stem + ".bin")).read_bytes()
            traj = np.frombuffer(data, dtype=np.float64).reshape(101, spec["dim"])
            r._validate_traj(spec, meta, traj)
            err = r.errors(traj, radau)
            if (data != np.asarray(points, dtype=np.float64).tobytes() or
                    (not suffix and row["meta"] != meta) or meta["counters"]["accepted_steps"] != count
                    or r._identity(row["meta"]) != r._identity(meta)
                    or not np.allclose(row["errors"], err, rtol=1e-12, atol=0)
                    or not all(r.matching(spec["tau"], *q) for q in zip(
                        result["records"]["cpu-abstain"]["errors"], err, gap, strict=True))):
                raise ValueError("output mismatch")
            if mode != "probe":
                if not r._path_valid(meta, mode):
                    raise ValueError("standard path mismatch")
            elif (meta["gate_decision"] != "PrefixProbeGpuAttempt" or
                  meta["cold_mode"] != "prefix-budget-probe" or not meta["handoff_occurred"]
                  or not meta["success"] or not meta["gpu"] or meta["cpu_prefix_steps"] != 4
                  or not meta["gpu_suffix_steps"] == count-4 > 0 or meta["counters"]["fallbacks"]
                  or any(meta[k] != 1 for k in ("h2d_count", "d2h_count", "launch_count"))
                  or meta["handoff_t"] != steps[3]["t1"] or meta["handoff_t"] != steps[4]["t0"]
                  or not np.array_equal(steps[3]["y1"], steps[4]["y0"])):
                raise ValueError("prefix mismatch")
    print(f"replayed {total} shadow steps, 3x101 outputs, diagnostic only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    for arg in ("binary", "library", "refs", "out"):
        parser.add_argument("--" + arg, required=arg in ("refs", "out"), type=Path)
    args = parser.parse_args()
    if args.verify:
        verify_saved(args.out, args.refs)
        raise SystemExit(0)
    if not args.binary or not args.library:
        parser.error("--binary and --library are required for new measurements")
    result = run(args.binary, args.library, args.refs, args.out)
    (args.out / "PROBE.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key, row in result["records"].items():
        m = row["meta"]
        print(key, m["seconds"], m["gpu"], m["gpu_error_fallbacks"], row["shadow_same"],
              row["valid_standard_route"], row["shadow_valid_standard_route"], row["replay"],
              row["matches_cpu"])
    verify_saved(args.out, args.refs)
