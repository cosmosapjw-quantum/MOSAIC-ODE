"""M10R-N06 Qualification Campaign: 180 Cold + 180 Warm AB/BA, High-Dim PCR Crossover & SciPy Comparison.

Enforces frozen policy_sha256 from M10R-N05, honest /proc/loadavg host classification,
per-arm empty temporary PTX/JIT cache directories (deleted immediately after each arm),
strict error matching against build-verify/references/, and verbatim
benchmarks.qualification.assess(cold_rows) execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.qualification import CELLS, assess, errors, matching, numeric
from benchmarks.reaction_reference import CASES, problem

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = ROOT / "build-verify/mosaic_cohort_cowork_v10r"
DEFAULT_CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
DEFAULT_POLICY = ROOT / "research/mosaic_v10r_promote/N05/FROZEN_CONFIRMATION_POLICY.json"
DEFAULT_REF_DIR = ROOT / "build-verify/references"
DEFAULT_OUT_DIR = ROOT / "research/mosaic_v10r_promote/N06"

EXPECTED_N05_POLICY_SHA = "7fd5d6f3246ce37a33a3b77acca34e6c8f85b74b402610075a4c3e1213a2a757"
EXPECTED_N01_POLICY_SHA = "fb8d4da749974605267195b3e3bbd73ed428c479b9a43d4e1fa38547b714d72c"

BOOTSTRAP_SEED = 20261214
BOOTSTRAP_DRAWS = 10000
ARM_TIMEOUT_S = 120
CAMPAIGN_TIMEOUT_S = 7200


def read_loadavg() -> tuple[list[float], str]:
    text = Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    vals = [float(x) for x in text.split()[:3]]
    host_class = "shared_host" if (vals[0] >= 1.0 or vals[1] >= 1.0) else "dedicated_host"
    return vals, host_class


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_policy(policy_path: Path) -> dict:
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    computed = canonical_policy_sha256(policy)
    if computed != policy.get("policy_sha256"):
        raise ValueError(
            f"policy_sha256 mismatch: computed={computed} file={policy.get('policy_sha256')}"
        )
    if computed != EXPECTED_N05_POLICY_SHA:
        raise ValueError(
            f"unexpected N05 policy_sha256: {computed} != {EXPECTED_N05_POLICY_SHA}"
        )
    if policy.get("upstream_calibration_policy_sha256") != EXPECTED_N01_POLICY_SHA:
        raise ValueError("upstream N01 calibration policy_sha256 mismatch")
    return policy


def preconfirm_estimates_ns(policy: dict, case_id: int, tau: float) -> tuple[float, float, float]:
    """Compute pre-confirmation cold-gate inputs strictly from frozen N05/N01 policy."""
    cold_init_ns = float(policy["arm_b_policy"]["cold_gate"]["cold_init_ns_measured_median"])
    cal_spec = policy["arm_a_routes"][f"{case_id}:{tau:.0e}"]
    # Scale half-grid calibration median strictly by dimension ratio (2x 1D, 4x 2D).
    scale = 2.0 if case_id < 2 else 4.0
    cpu_est_ns = float(cal_spec["median_s"]) * 1e9 * scale
    if case_id < 2:
        ba_act = float(policy["arm_b_policy"]["decision_basis"]["ba_active_median_s"])
        base_med = float(policy["arm_b_policy"]["decision_basis"]["brusselator_512_base_median_s"])
        ratio = max(0.25, min(1.5, ba_act / base_med)) if base_med > 0.0 else 0.5
        gpu_est_ns = cpu_est_ns * ratio
    else:
        gpu_est_ns = cpu_est_ns
    return cold_init_ns, cpu_est_ns, gpu_est_ns


def paired_bootstrap_summary(rows: list[dict], *, expected_cells: tuple, required_phase: str, allow_shared: bool) -> dict:
    """Paired log-ratio bootstrap matching VALIDATION_PROTOCOL §4.3 exactly."""
    pairs: dict[tuple[tuple, int], tuple[float, float, bool]] = {}
    failures: list[list] = []
    for pos, row in enumerate(rows):
        try:
            cell = tuple(row["cell"])
            i = row["block"]
            if cell not in expected_cells or type(i) is not int or not 0 <= i < 15 or (cell, i) in pairs:
                raise ValueError("unexpected or duplicate pair")
            if row["order"] != ("AB" if i % 2 == 0 else "BA") or row["phase"] != required_phase:
                raise ValueError("order or phase mismatch")
            if not allow_shared and row["host"] != "dedicated_host":
                raise ValueError("non-dedicated host")
            a, b = row["A"], row["B"]
            for arm in (a, b):
                if not numeric(arm["seconds"]) or not 0 < arm["seconds"] <= ARM_TIMEOUT_S or arm["outputs"] != 101:
                    raise ValueError("time or trajectory")
                if arm.get("complete") is not True:
                    raise ValueError("incomplete")
            if not all(matching(cell[2], a[k], b[k], row["disagreement"][k]) for k in ("l2", "wrms")):
                raise ValueError("unmatched")
            pairs[cell, i] = (
                math.log(a["seconds"]) - math.log(b["seconds"]),
                a["seconds"] - b["seconds"],
                bool(b["gpu"]),
            )
        except Exception as exc:
            failures.append([pos, str(exc)])

    missing = [[list(c), i] for c in expected_cells for i in range(15) if (c, i) not in pairs]
    out: dict = {
        "official": False,
        "valid": len(pairs),
        "expected_pairs": len(expected_cells) * 15,
        "missing": missing,
        "failures": failures,
    }
    if failures or missing:
        out["passed_error_matched_criteria"] = False
        return out

    data = np.array([[pairs[c, i] for i in range(15)] for c in expected_cells])
    logs = data[:, :, 0]
    n_cells = len(expected_cells)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draw = rng.integers(0, 15, size=(BOOTSTRAP_DRAWS, n_cells, 15))
    samples = logs[np.arange(n_cells)[:, None], draw].mean(axis=(1, 2))
    low, high = np.percentile(np.exp(samples), [2.5, 97.5], method="linear")
    families: dict[str, list[float]] = defaultdict(list)
    for (model, _, _), row_logs in zip(expected_cells, logs):
        families[model].append(float(row_logs.mean()))
    ratios = {k: math.exp(float(np.mean(v))) for k, v in families.items()}
    gpu_pairs = int(data[:, :, 2].sum())
    mean_saved_ms = (1000.0 * data[:, :, 1].mean(axis=1)).tolist()
    cell_ratios = [
        {"cell": list(c), "geomean_speedup": math.exp(float(r.mean())), "mean_saved_ms": float(ms)}
        for c, r, ms in zip(expected_cells, logs, mean_saved_ms, strict=True)
    ]
    out.update(
        {
            "speed": math.exp(float(logs.mean())),
            "ci95": [float(low), float(high)],
            "families": ratios,
            "gpu_pairs": gpu_pairs,
            "passed_error_matched_criteria": bool(low > 1.0 and min(ratios.values()) >= 1.0 and gpu_pairs > 0),
            "mean_saved_ms_by_cell": mean_saved_ms,
            "per_cell": cell_ratios,
        }
    )
    return out


def run_cold_arm(
    binary: Path,
    cuda_lib: Path,
    arm: str,
    case_id: int,
    route: str,
    rtol: float,
    atol: float,
    y0: np.ndarray,
    radau: np.ndarray,
    disagreement: dict[str, float],
    block: int,
    cold_init_ns: float,
    cpu_est_ns: float,
    gpu_est_ns: float,
) -> dict:
    cache_dir = tempfile.mkdtemp(prefix="mosaic_ptx_cache_")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_CACHE_PATH"] = cache_dir
    env["CUDA_CACHE_DISABLE"] = "0"
    env["CUDA_CACHE_MAXSIZE"] = "2147483648"
    env["MOSAIC_CUDA_FAST_LIB"] = str(cuda_lib.resolve())

    cmd = [
        str(binary),
        "--arm", arm,
        "--phase", "cold",
        "--case", str(case_id),
        "--route", route,
        "--rtol", f"{rtol:.16g}",
        "--atol", f"{atol:.16g}",
        "--cold-init-ns", f"{cold_init_ns:.16g}",
        "--cpu-est-ns", f"{cpu_est_ns:.16g}",
        "--gpu-est-ns", f"{gpu_est_ns:.16g}",
        "--lib", str(cuda_lib.resolve()),
    ]
    uid = uuid.uuid4().hex
    t_wall0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        proc_id = f"{uid}-pid{proc.pid}-{arm}-c{case_id}-b{block}"
        try:
            stdout_bytes, stderr_bytes = proc.communicate(input=y0.tobytes(), timeout=ARM_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return {
                "complete": False,
                "error": f"timeout after {ARM_TIMEOUT_S}s",
                "process": proc_id,
                "seconds": float(time.perf_counter() - t_wall0),
                "process_wall_seconds": float(time.perf_counter() - t_wall0),
                "outputs": 0,
                "empty_cache": True,
                "initialization_included": True,
                "synchronized": False,
                "gpu": False,
            }
        proc_wall_s = float(time.perf_counter() - t_wall0)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        return {
            "complete": False,
            "error": f"rc={proc.returncode}: {stderr_text}",
            "process": proc_id,
            "seconds": proc_wall_s,
            "process_wall_seconds": proc_wall_s,
            "outputs": 0,
            "empty_cache": True,
            "initialization_included": True,
            "synchronized": False,
            "gpu": False,
        }

    meta = json.loads(stderr_text)
    arr = np.frombuffer(stdout_bytes, dtype=np.float64)
    expected = 101 * y0.size
    if arr.size != expected:
        raise ValueError(f"incomplete cold trajectory: {arr.size} != {expected}")
    arr = arr.reshape(101, y0.size)
    if not np.array_equal(arr[0], y0):
        raise ValueError(f"cold initial state mismatch for case={case_id} arm={arm}")
    l2_err, wrms_err = errors(arr, radau)
    return {
        "seconds": float(meta["seconds"]),
        "process_wall_seconds": proc_wall_s,
        "outputs": int(meta["outputs"]),
        "complete": bool(meta["success"]),
        "empty_cache": True,
        "initialization_included": True,
        "synchronized": True,
        "gpu": bool(meta["gpu"]),
        "companion_loaded": bool(meta["companion_loaded"]),
        "gate_decision": meta["gate_decision"],
        "enabled_flags": meta["enabled_flags"],
        "route": meta["route"],
        "companion_load_ns": int(meta["companion_load_ns"]),
        "workspace_create_ns": int(meta["workspace_create_ns"]),
        "teardown_ns": int(meta["teardown_ns"]),
        "pcr_steps": int(meta["pcr_steps"]),
        "pcr_fallbacks": int(meta["pcr_fallbacks"]),
        "false_acceptances": int(meta["false_acceptances"]),
        "cuda_sync_ns": int(meta["cuda_sync_ns"]),
        "counters": meta["counters"],
        "process": proc_id,
        "l2": float(l2_err),
        "wrms": float(wrms_err),
    }


def run_cold_campaign(
    binary: Path,
    cuda_lib: Path,
    policy: dict,
    ref_dir: Path,
    out_dir: Path,
    blocks: int,
    t_campaign_start: float,
) -> tuple[list[dict], dict[str, str], dict[int, dict[str, float]]]:
    policy_sha = policy["policy_sha256"]
    load_start, host_start = read_loadavg()
    ref_hashes: dict[str, str] = {}
    cases_data: dict[int, tuple[np.ndarray, np.ndarray, dict[str, float]]] = {}
    dis_map: dict[int, dict[str, float]] = {}

    for cid, (model, n) in enumerate(CASES):
        y0, _, _, _ = problem(model, n)
        radau_path = ref_dir / f"{cid}-Radau.npy"
        bdf_path = ref_dir / f"{cid}-BDF.npy"
        radau = np.load(radau_path, allow_pickle=False)
        bdf = np.load(bdf_path, allow_pickle=False)
        ref_hashes[f"{cid}-Radau"] = sha256_file(radau_path)
        ref_hashes[f"{cid}-BDF"] = sha256_file(bdf_path)
        dl2, dwrms = errors(bdf, radau)
        dis = {"l2": float(dl2), "wrms": float(dwrms)}
        cases_data[cid] = (y0, radau, dis)
        dis_map[cid] = dis

    rows: list[dict] = []
    out_path = out_dir / "cold_pairs.jsonl"
    # Note: host classification reflects live loadavg honestly at each arm window!
    with out_path.open("w", encoding="utf-8") as fh:
        for cell in CELLS:
            if time.perf_counter() - t_campaign_start > CAMPAIGN_TIMEOUT_S:
                raise TimeoutError("campaign timeout exceeded during cold campaign")
            model, n, tau = cell
            cid = CASES.index((model, n))
            spec = policy["arm_a_routes"][f"{cid}:{tau:.0e}"]
            route = spec["route"]
            rtol = float(spec["rtol"])
            atol = float(spec["atol"])
            y0, radau, dis = cases_data[cid]
            cold_init_ns, cpu_est_ns, gpu_est_ns = preconfirm_estimates_ns(policy, cid, tau)
            for block in range(blocks):
                order = "AB" if block % 2 == 0 else "BA"
                load_b, host_b = read_loadavg()
                # If campaign started shared, keep shared conservatively (or per-row live max).
                host_label = "shared_host" if (host_start == "shared_host" or host_b == "shared_host") else "dedicated_host"
                pair_arms: dict[str, dict] = {}
                for arm_key in order:
                    pair_arms[arm_key] = run_cold_arm(
                        binary=binary,
                        cuda_lib=cuda_lib,
                        arm=arm_key,
                        case_id=cid,
                        route=route,
                        rtol=rtol,
                        atol=atol,
                        y0=y0,
                        radau=radau,
                        disagreement=dis,
                        block=block,
                        cold_init_ns=cold_init_ns,
                        cpu_est_ns=cpu_est_ns,
                        gpu_est_ns=gpu_est_ns,
                    )
                row = {
                    "cell": [model, n, tau],
                    "block": block,
                    "order": order,
                    "phase": "cold_single_ivp",
                    "host": host_label,
                    "loadavg_block": load_b,
                    "policy_sha256": policy_sha,
                    "route": route,
                    "rtol": rtol,
                    "atol": atol,
                    "disagreement": dis,
                    "A": pair_arms["A"],
                    "B": pair_arms["B"],
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                rows.append(row)
                fh.write(json.dumps(row, allow_nan=False) + "\n")
                fh.flush()
            print(f"[cold] finished cell={list(cell)} ({blocks} pairs)", flush=True)

    load_end, host_end = read_loadavg()
    if host_end == "shared_host" and host_start != "shared_host":
        # Upgrade retroactively only if load spiked during run; never downgrade shared -> dedicated!
        for r in rows:
            r["host"] = "shared_host"
        out_path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8")

    return rows, ref_hashes, dis_map


def run_warm_campaign(
    binary: Path,
    cuda_lib: Path,
    policy: dict,
    ref_dir: Path,
    out_dir: Path,
    blocks: int,
    warmups: int,
) -> list[dict]:
    policy_sha = policy["policy_sha256"]
    load_start, host_start = read_loadavg()
    warm_rows: list[dict] = []
    out_path = out_dir / "warm_pairs.jsonl"

    with out_path.open("w", encoding="utf-8") as fh:
        for cell in CELLS:
            model, n, tau = cell
            cid = CASES.index((model, n))
            spec = policy["arm_a_routes"][f"{cid}:{tau:.0e}"]
            route = spec["route"]
            rtol = float(spec["rtol"])
            atol = float(spec["atol"])
            y0, _, _, _ = problem(model, n)
            radau = np.load(ref_dir / f"{cid}-Radau.npy", allow_pickle=False)
            bdf = np.load(ref_dir / f"{cid}-BDF.npy", allow_pickle=False)
            dl2, dwrms = errors(bdf, radau)
            dis = {"l2": float(dl2), "wrms": float(dwrms)}

            fd, tmp_jsonl_str = tempfile.mkstemp(prefix="mosaic_warm_pairs_", suffix=".jsonl")
            os.close(fd)
            tmp_jsonl = Path(tmp_jsonl_str)
            cache_dir = tempfile.mkdtemp(prefix="mosaic_ptx_warm_")
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["CUDA_CACHE_PATH"] = cache_dir
            env["MOSAIC_CUDA_FAST_LIB"] = str(cuda_lib.resolve())

            cmd = [
                str(binary),
                "--phase", "warm-pairs",
                "--case", str(cid),
                "--route", route,
                "--rtol", f"{rtol:.16g}",
                "--atol", f"{atol:.16g}",
                "--blocks", str(blocks),
                "--warmups", str(warmups),
                "--lib", str(cuda_lib.resolve()),
                "--out-jsonl", str(tmp_jsonl),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    input=y0.tobytes(),
                    capture_output=True,
                    env=env,
                    timeout=600,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"warm-pairs failed cell={cell} rc={proc.returncode}: "
                        f"{proc.stderr.decode('utf-8', errors='replace')}"
                    )
                raw_lines = [
                    json.loads(line)
                    for line in tmp_jsonl.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            finally:
                tmp_jsonl.unlink(missing_ok=True)
                shutil.rmtree(cache_dir, ignore_errors=True)

            if len(raw_lines) != blocks:
                raise ValueError(f"warm-pairs count mismatch for {cell}: {len(raw_lines)} != {blocks}")
            trajs = np.frombuffer(proc.stdout, dtype=np.float64)
            expected_doubles = blocks * 2 * 101 * n
            if trajs.size != expected_doubles:
                raise ValueError(f"warm-pairs trajectory stream mismatch: {trajs.size} != {expected_doubles}")
            trajs = trajs.reshape(blocks, 2, 101, n)

            load_c, host_c = read_loadavg()
            host_label = "shared_host" if (host_start == "shared_host" or host_c == "shared_host") else "dedicated_host"
            for blk, rec in enumerate(raw_lines):
                arr_a = trajs[blk, 0]
                arr_b = trajs[blk, 1]
                if not np.array_equal(arr_a[0], y0) or not np.array_equal(arr_b[0], y0):
                    raise ValueError(f"warm initial state mismatch cell={cell} block={blk}")
                a_l2, a_wrms = errors(arr_a, radau)
                b_l2, b_wrms = errors(arr_b, radau)
                rec["A"].update({"complete": bool(rec["A"]["success"]), "l2": float(a_l2), "wrms": float(a_wrms)})
                rec["B"].update({"complete": bool(rec["B"]["success"]), "l2": float(b_l2), "wrms": float(b_wrms)})
                row = {
                    "cell": [model, n, tau],
                    "block": int(rec["block"]),
                    "order": rec["order"],
                    "phase": "warm_single_ivp",
                    "host": host_label,
                    "loadavg_cell": load_c,
                    "policy_sha256": policy_sha,
                    "route": route,
                    "rtol": rtol,
                    "atol": atol,
                    "warmups": warmups,
                    "init_companion_load_ns": int(rec["init_companion_load_ns"]),
                    "init_workspace_create_ns": int(rec["init_workspace_create_ns"]),
                    "disagreement": dis,
                    "A": rec["A"],
                    "B": rec["B"],
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                warm_rows.append(row)
                fh.write(json.dumps(row, allow_nan=False) + "\n")
                fh.flush()
            print(
                f"[warm] finished cell={list(cell)} gpu_b={sum(1 for r in warm_rows[-blocks:] if r['B']['gpu'])}/{blocks}",
                flush=True,
            )
    return warm_rows


def run_high_dim_crossover(binary: Path, cuda_lib: Path, out_dir: Path) -> dict:
    load_start, host_start = read_loadavg()
    cache_dir = tempfile.mkdtemp(prefix="mosaic_ptx_hd_")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_CACHE_PATH"] = cache_dir
    env["MOSAIC_CUDA_FAST_LIB"] = str(cuda_lib.resolve())
    try:
        proc = subprocess.run(
            [
                str(binary), "--high-dim-pcr",
                "--lib", str(cuda_lib.resolve()),
                "--steps", "10", "--repeats", "5",
                "--h", "1e-3", "--rtol", "1e-8", "--atol", "1e-10",
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
            check=True,
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
    load_end, host_end = read_loadavg()
    data = json.loads(proc.stdout)
    cross_1step = next((r["n"] for r in data["rows"] if r["speedup_1step"] > 1.0), None)
    cross_ms = next((r["n"] for r in data["rows"] if r["speedup_multistep"] > 1.0), None)
    data.update(
        {
            "host_loadavg": {
                "start": load_start,
                "end": load_end,
                "classification": "shared_host" if ("shared_host" in (host_start, host_end)) else "dedicated_host",
            },
            "binary_sha256": sha256_file(binary),
            "cuda_lib_sha256": sha256_file(cuda_lib),
            "empirical_crossover_n_1step": cross_1step,
            "empirical_crossover_n_multistep": cross_ms,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    (out_dir / "high_dim_crossover.json").write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"[high_dim_pcr] crossover 1step={cross_1step} multistep={cross_ms}", flush=True)
    return data


def run_external_scipy(ref_dir: Path, out_dir: Path, cold_rows: list[dict]) -> dict:
    """Strict separated SciPy external comparison on the 4 confirmation cases."""
    load_start, host_start = read_loadavg()
    arm_a_meds: dict[tuple, tuple[float, float, float]] = {}
    by_cell: dict[tuple, list[dict]] = defaultdict(list)
    for r in cold_rows:
        by_cell[tuple(r["cell"])].append(r)
    for cell, c_rows in by_cell.items():
        arm_a_meds[cell] = (
            float(statistics.median(r["A"]["seconds"] for r in c_rows)),
            float(statistics.median(r["A"]["l2"] for r in c_rows)),
            float(statistics.median(r["A"]["wrms"] for r in c_rows)),
        )

    entries: list[dict] = []
    for cid, (model, n) in enumerate(CASES):
        y0, rhs, pattern, t_eval = problem(model, n)
        radau = np.load(ref_dir / f"{cid}-Radau.npy", allow_pickle=False)
        bdf = np.load(ref_dir / f"{cid}-BDF.npy", allow_pickle=False)
        dl2, dwrms = errors(bdf, radau)
        dis = {"l2": float(dl2), "wrms": float(dwrms)}
        methods = ("Radau", "BDF") if cid < 2 else ("Radau", "BDF", "DOP853")

        for tau in (1e-4, 1e-6, 1e-8):
            cell = (model, n, tau)
            a_sec, a_l2, a_wrms = arm_a_meds.get(cell, (None, None, None))
            for method in methods:
                kwargs: dict = {"t_eval": t_eval, "method": method}
                if method in ("Radau", "BDF"):
                    kwargs["jac_sparsity"] = pattern
                chosen = None
                attempts = []
                for k in range(5):
                    rtol = tau * (0.1 ** k)
                    atol = rtol / 100.0
                    t0 = time.perf_counter()
                    sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), y0, rtol=rtol, atol=atol, **kwargs)
                    elapsed = float(time.perf_counter() - t0)
                    if not sol.success or sol.y.shape != (n, 101) or not np.isfinite(sol.y).all():
                        attempts.append({"rtol": rtol, "atol": atol, "success": False, "message": sol.message, "seconds": elapsed})
                        continue
                    l2_e, wrms_e = errors(sol.y.T, radau)
                    meets_tau = (
                        l2_e - dl2 > 0.0 and wrms_e - dwrms > 0.0
                        and dl2 <= tau / 100.0 and dwrms <= tau / 100.0
                        and l2_e + dl2 <= tau and wrms_e + dwrms <= tau
                    )
                    matched_a = (
                        a_l2 is not None
                        and matching(tau, a_l2, l2_e, dl2)
                        and matching(tau, a_wrms, wrms_e, dwrms)
                    )
                    rec = {
                        "rtol": rtol,
                        "atol": atol,
                        "success": True,
                        "seconds": elapsed,
                        "nfev": int(sol.nfev),
                        "njev": int(sol.njev),
                        "nlu": int(sol.nlu),
                        "l2": float(l2_e),
                        "wrms": float(wrms_e),
                        "meets_tau": bool(meets_tau),
                        "matched_vs_arm_a": bool(matched_a),
                    }
                    attempts.append(rec)
                    if meets_tau:
                        chosen = rec
                        break
                entry = {
                    "cell": [model, n, tau],
                    "method": method,
                    "uses_jac_sparsity": method in ("Radau", "BDF"),
                    "disagreement": dis,
                    "arm_a_cold_median_s": a_sec,
                    "arm_a_median_errors": [a_l2, a_wrms] if a_l2 is not None else None,
                    "selected": chosen,
                    "speedup_arm_a_over_scipy": (
                        float(chosen["seconds"] / a_sec) if (chosen and a_sec and chosen["matched_vs_arm_a"]) else None
                    ),
                    "raw_time_ratio_scipy_over_arm_a": (
                        float(chosen["seconds"] / a_sec) if (chosen and a_sec) else None
                    ),
                    "attempts": attempts,
                }
                entries.append(entry)
                print(
                    f"[scipy] {model}:{n} tau={tau:.0e} {method}: "
                    f"{'OK' if chosen else 'MISS'} "
                    f"{chosen['seconds']:.4f}s matched_A={chosen['matched_vs_arm_a'] if chosen else False}",
                    flush=True,
                )

    load_end, host_end = read_loadavg()
    import scipy
    out = {
        "diagnostic_only": True,
        "strictly_separated_from_assess": True,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "host_loadavg": {
            "start": load_start,
            "end": load_end,
            "classification": "shared_host" if ("shared_host" in (host_start, host_end)) else "dedicated_host",
        },
        "entries": entries,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "external_scipy.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--cuda-lib", type=Path, default=DEFAULT_CUDA_LIB)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--blocks", type=int, default=15)
    parser.add_argument("--warmups", type=int, default=3)
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    policy = verify_frozen_policy(args.policy)
    load_start, host_start = read_loadavg()

    cold_rows, ref_hashes, _ = run_cold_campaign(
        args.binary, args.cuda_lib, policy, args.ref_dir, args.out_dir, args.blocks, t_start
    )
    warm_rows = run_warm_campaign(
        args.binary, args.cuda_lib, policy, args.ref_dir, args.out_dir, args.blocks, args.warmups
    )
    hd_data = run_high_dim_crossover(args.binary, args.cuda_lib, args.out_dir)
    scipy_data = run_external_scipy(args.ref_dir, args.out_dir, cold_rows)

    cold_official = assess(cold_rows)
    cold_diag = paired_bootstrap_summary(
        cold_rows, expected_cells=CELLS, required_phase="cold_single_ivp", allow_shared=True
    )
    non_official_reasons = []
    if any(r["host"] != "dedicated_host" for r in cold_rows):
        non_official_reasons.append("shared_host")
    if cold_diag.get("gpu_pairs", 0) == 0:
        non_official_reasons.append("gpu_pairs_zero_cold_gate_abstained_to_cpu")
    cold_diag["non_official_reasons"] = non_official_reasons
    cold_diag["abstentions_cpu_only"] = sum(1 for r in cold_rows if r["B"].get("gate_decision") == "CpuOnly")
    cold_diag["fallbacks_total"] = sum(int(r["B"].get("counters", {}).get("fallbacks", 0)) for r in cold_rows)
    cold_diag["false_acceptances_total"] = sum(
        int(r["A"].get("false_acceptances", 0)) + int(r["B"].get("false_acceptances", 0)) for r in cold_rows
    )
    cold_diag["all_error_matched_180"] = (cold_diag["valid"] == 180 and not cold_diag["failures"] and not cold_diag["missing"])

    warm_all = paired_bootstrap_summary(
        warm_rows, expected_cells=CELLS, required_phase="warm_single_ivp", allow_shared=True
    )
    bruss_cells = tuple(c for c in CELLS if c[0] == "brusselator")
    warm_gpu_only = paired_bootstrap_summary(
        [r for r in warm_rows if r["cell"][0] == "brusselator"],
        expected_cells=bruss_cells,
        required_phase="warm_single_ivp",
        allow_shared=True,
    )
    warm_gpu_only["false_acceptances_total"] = sum(
        int(r["A"].get("false_acceptances", 0)) + int(r["B"].get("false_acceptances", 0))
        for r in warm_rows
        if r["cell"][0] == "brusselator"
    )
    warm_gpu_only["pcr_steps_total"] = sum(
        int(r["B"].get("pcr_steps", 0)) for r in warm_rows if r["cell"][0] == "brusselator"
    )
    warm_gpu_only["pcr_fallbacks_total"] = sum(
        int(r["B"].get("pcr_fallbacks", 0)) for r in warm_rows if r["cell"][0] == "brusselator"
    )

    load_end, host_end = read_loadavg()
    host_overall = "shared_host" if ("shared_host" in (host_start, host_end) or any(r["host"] != "dedicated_host" for r in cold_rows)) else "dedicated_host"

    scipy_summary = {
        "total_entries": len(scipy_data["entries"]),
        "meets_tau_count": sum(1 for e in scipy_data["entries"] if e["selected"] is not None),
        "matched_vs_arm_a_count": sum(1 for e in scipy_data["entries"] if e["selected"] and e["selected"]["matched_vs_arm_a"]),
        "unmatched_vs_arm_a_count": sum(1 for e in scipy_data["entries"] if e["selected"] and not e["selected"]["matched_vs_arm_a"]),
        "misses": [
            {"cell": e["cell"], "method": e["method"]}
            for e in scipy_data["entries"]
            if e["selected"] is None
        ],
    }

    if cold_official["passed"] is True:
        provisional_decision = "PRODUCTION_RELEASE"
    elif (
        cold_diag["all_error_matched_180"]
        and cold_diag["false_acceptances_total"] == 0
        and warm_all["valid"] == 180
        and warm_gpu_only["gpu_pairs"] == 90
        and warm_gpu_only["false_acceptances_total"] == 0
    ):
        provisional_decision = "SCOPED_RC"
    else:
        provisional_decision = "HOLD"

    qualification = {
        "schema_version": 1,
        "plan_id": "MOSAIC-V10R-PROMOTE-20261225",
        "node_id": "M10R-N06",
        "git_commit_base": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "policy_sha256": policy["policy_sha256"],
        "upstream_calibration_policy_sha256": policy["upstream_calibration_policy_sha256"],
        "upstream_interaction_ledger_sha256": policy["upstream_interaction_ledger_sha256"],
        "binary_path": str(args.binary.relative_to(ROOT)),
        "binary_sha256": sha256_file(args.binary),
        "cuda_lib_path": str(args.cuda_lib.relative_to(ROOT)),
        "cuda_lib_sha256": sha256_file(args.cuda_lib),
        "reference_sha256": ref_hashes,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "rng": "PCG64"},
        "host_loadavg": {
            "start": load_start,
            "end": load_end,
            "classification": host_overall,
        },
        "cold_pairs_jsonl_sha256": sha256_file(args.out_dir / "cold_pairs.jsonl"),
        "warm_pairs_jsonl_sha256": sha256_file(args.out_dir / "warm_pairs.jsonl"),
        "high_dim_crossover_json_sha256": sha256_file(args.out_dir / "high_dim_crossover.json"),
        "external_scipy_json_sha256": sha256_file(args.out_dir / "external_scipy.json"),
        "cold_official": cold_official,
        "cold_error_matched_diagnostic": cold_diag,
        "warm_summary": {
            "all_12_cells_180_pairs": warm_all,
            "brusselator_gpu_only_6_cells_90_pairs": warm_gpu_only,
        },
        "high_dim_crossover_summary": {
            "empirical_crossover_n_1step": hd_data["empirical_crossover_n_1step"],
            "empirical_crossover_n_multistep": hd_data["empirical_crossover_n_multistep"],
            "rows": hd_data["rows"],
        },
        "external_scipy_summary": scipy_summary,
        "provisional_release_decision": provisional_decision,
        "elapsed_seconds": float(time.perf_counter() - t_start),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.out_dir / "QUALIFICATION.json").write_text(
        json.dumps(qualification, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "cold_official_passed": cold_official["passed"],
                "cold_official_valid": cold_official["valid"],
                "cold_diag_speed": cold_diag.get("speed"),
                "cold_diag_ci95": cold_diag.get("ci95"),
                "cold_gpu_pairs": cold_diag.get("gpu_pairs"),
                "warm_bruss_gpu_pairs": warm_gpu_only.get("gpu_pairs"),
                "warm_bruss_speed": warm_gpu_only.get("speed"),
                "warm_bruss_ci95": warm_gpu_only.get("ci95"),
                "provisional_release_decision": provisional_decision,
                "host_overall": host_overall,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
