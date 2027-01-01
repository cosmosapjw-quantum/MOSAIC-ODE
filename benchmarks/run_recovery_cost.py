"""MOSAIC-RECOVERY-20270101 P08 freeze-and-resume calibration & temporal holdout cost gate.

Strictly disjoint from confirmation grids (`--cal-case` only; never touches `--case 0..3`).
Uses single-arm non-overlapping execution with a fresh empty CUDA_CACHE_PATH per arm,
`--emit-step-fp 1` on every timed run, shadow ledger verification via both
`benchmarks/step_oracle.py` and the standalone P02 verifier
`tools/replay_recovery_evidence.py`, and separate reporting for V abstain and
unforced natural-selection holdout runs.

Never grants release or confirmation-launch authority.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import __version__ as scipy_version

from benchmarks import recovery_loco
from benchmarks import step_oracle as oracle
from benchmarks.calibrate_v10q_cost import CAL_SPECS, COST_MARGIN, TARGETS
from benchmarks.qualification import errors, matching
from benchmarks.recovery_loco import T_SPANS, causal_work_covariate
from benchmarks.run_v10q_campaign import _oracle_callables
from tools import replay_recovery_evidence as p02

ROOT = Path(__file__).resolve().parents[1]
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
CONFIRM_REF_DIR = ROOT / "build-verify/references"
DEFAULT_CONFIG = ROOT / "research/mosaic_v10q_qualification/N06/COST_DIAGNOSTIC_CONTENDED.json"
DEFAULT_BINARY = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
DEFAULT_CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
DEFAULT_OUT_DIR = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P08")
DEFAULT_SUMMARY = ROOT / "research/production_recovery_20270101/P08/COST.json"
NONEXISTENT_LIB = "/nonexistent/mosaic-no-companion.so"
LEGACY_S06_COST = ROOT / "research/mosaic_shared_20261230/S06/COST.json"

LOCKED_BINARY_SHA256 = "2548abf526beaa00a97b79bb93e8028a8040209216be32c480e56f149bc57310"
LOCKED_CUDA_LIB_SHA256 = "6f0cc0865b636e1f795603e0e7c982bc5f8e75370d493345e5d1aa430f03a031"
EXPECTED_CONFIG_SHA256 = "04bfb251e8cf5884e01d06939fd747bf7aecb5f9a0954eab93ef80369679efae"
EXPECTED_PARENT_RECEIPTS: dict[str, str] = {
    "P02": "58eaaa6c8751acecb4f989349ddbe2292824dc752fed3aa7eb76883d48bcbc81",
    "P03": "6c6b68e1be0a2918f62d30abaef0a3e692139d45680264e9fd005d2084437c74",
    "P05": "bc31ab2c068e47ac53db0a1aaa8b14c4a476622e7ae978b34187c14446e8a8af",
    "P06": "7e03d62db04d53f1c05b05f458c48cc93745854ece025e2e264fd1844dbe6755",
    "P07": "2c9f447cdd45e613a4411a40a5def6fa429c5feca26abd9f33d10f137d7b60ee",
}
MODES = ("A", "serial-gpu", "overlap-cowork")
MAX_ARM_SECONDS = 120.0
DEFAULT_INTER_BLOCK_SLEEP_S = 30.0
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.fullmatch(value))


def _uint(value: Any) -> bool:
    return type(value) is int and 0 <= value < 2**64


def _write_new_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fh:
        fh.write(data)


def _write_new_json(path: Path, obj: Any) -> str:
    data = (json.dumps(obj, indent=2, sort_keys=False, allow_nan=False) + "\n").encode("utf-8")
    _write_new_bytes(path, data)
    return _sha256_bytes(data)


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _strict_load_json(path: Path) -> Any:
    return p02.strict_json_load(path)


def _guard_raw_dir(out_dir: Path, *, allow_existing: bool) -> None:
    out_r = out_dir.resolve()
    for base in (ROOT / "research", ROOT / "docs", ROOT / ".git", ROOT / "build-verify/references"):
        if out_r.is_relative_to(base.resolve()):
            raise ValueError(f"raw --out-dir refused inside protected archive: {out_r}")
    if not allow_existing and (out_dir.exists() or out_dir.is_symlink()):
        raise FileExistsError(f"refused existing --out-dir: {out_dir}")


def _git_identity() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    return {"branch": branch, "source_commit": commit, "source_tree": tree}


def _host_snapshot() -> dict[str, Any]:
    snap: dict[str, Any] = {
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "utc_ns": time.time_ns(),
        "loadavg": list(os.getloadavg()),
        "mem_available_kb": None,
        "gpu": None,
        "compute_apps": None,
    }
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                snap["mem_available_kb"] = int(line.split()[1])
                break
    except (OSError, ValueError):
        pass
    if shutil.which("nvidia-smi"):
        try:
            q = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total,clocks.gr,clocks.mem",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            gpus = []
            for line in q.stdout.splitlines():
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                gpus.append({
                    "name": parts[0],
                    "utilization_gpu_pct": int(parts[1]),
                    "memory_used_mib": int(parts[2]),
                    "memory_free_mib": int(parts[3]),
                    "memory_total_mib": int(parts[4]),
                    "clock_gr_mhz": int(parts[5]),
                    "clock_mem_mhz": int(parts[6]),
                })
            snap["gpu"] = gpus
            apps = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            snap["compute_apps"] = [ln.strip() for ln in apps.stdout.splitlines() if ln.strip()]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return snap


def _verify_preflight(binary: Path, cuda_lib: Path, config_path: Path) -> dict[str, Any]:
    if not binary.is_file():
        raise FileNotFoundError(f"missing binary: {binary}")
    if not cuda_lib.is_file():
        raise FileNotFoundError(f"missing cuda lib: {cuda_lib}")
    if not config_path.is_file():
        raise FileNotFoundError(f"missing config: {config_path}")

    bin_sha = _sha256_file(binary)
    lib_sha = _sha256_file(cuda_lib)
    cfg_sha = _sha256_file(config_path)
    if bin_sha != LOCKED_BINARY_SHA256:
        raise ValueError(f"binary SHA-256 mismatch: {bin_sha} != {LOCKED_BINARY_SHA256}")
    if lib_sha != LOCKED_CUDA_LIB_SHA256:
        raise ValueError(f"cuda lib SHA-256 mismatch: {lib_sha} != {LOCKED_CUDA_LIB_SHA256}")
    if cfg_sha != EXPECTED_CONFIG_SHA256:
        raise ValueError(f"config SHA-256 mismatch: {cfg_sha} != {EXPECTED_CONFIG_SHA256}")

    cfg = _strict_load_json(config_path)
    expected_cal_refs = cfg["disjointness"]["cal_ref_sha256"]
    actual_cal_refs = {name: _sha256_file(CAL_REF_DIR / name) for name in sorted(expected_cal_refs)}
    if len(actual_cal_refs) != 8 or actual_cal_refs != expected_cal_refs:
        raise ValueError("calibration reference SHA-256 drift against frozen config")

    confirm_shas = {p.name: _sha256_file(p) for p in sorted(CONFIRM_REF_DIR.glob("*.npy"))}
    overlap = sorted(set(actual_cal_refs.values()) & set(confirm_shas.values()))
    if overlap:
        raise ValueError(f"calibration/confirmation reference SHA overlap: {overlap}")

    parent_receipts: dict[str, str] = {}
    for nid, exp_sha in EXPECTED_PARENT_RECEIPTS.items():
        rpath = ROOT / f"research/production_recovery_20270101/{nid}/NODE_CLOSEOUT.json"
        if not rpath.is_file():
            raise FileNotFoundError(f"missing parent receipt: {rpath}")
        got_sha = _sha256_file(rpath)
        if got_sha != exp_sha:
            raise ValueError(f"parent receipt {nid} SHA mismatch: {got_sha} != {exp_sha}")
        receipt_obj = _strict_load_json(rpath)
        if receipt_obj.get("status") != "achieved":
            raise ValueError(f"parent receipt {nid} not achieved: {receipt_obj.get('status')!r}")
        parent_receipts[nid] = got_sha

    legacy_s06_sha = _sha256_file(LEGACY_S06_COST) if LEGACY_S06_COST.is_file() else None
    git_id = _git_identity()
    return {
        **git_id,
        "binary_path": str(binary),
        "binary_sha256": bin_sha,
        "cuda_lib_path": str(cuda_lib),
        "cuda_lib_sha256": lib_sha,
        "config_path": str(config_path),
        "config_sha256": cfg_sha,
        "cal_ref_sha256": actual_cal_refs,
        "confirm_ref_sha256_count": len(confirm_shas),
        "confirm_ref_sha256_disjoint_overlap": len(overlap),
        "parent_receipts": parent_receipts,
        "legacy_s06_cost_sha256": legacy_s06_sha,
    }


def _load_cell_specs(config_path: Path) -> list[dict[str, Any]]:
    raw = _strict_load_json(config_path)
    by_id = {c["cell_id"]: c for c in raw["cells"]}
    specs: list[dict[str, Any]] = []
    for sp in CAL_SPECS:
        cid_int = int(sp["cal_case"])
        for tau in TARGETS:
            cell_id = f"cal-{cid_int}:{tau:.0e}"
            src = by_id[cell_id]
            specs.append({
                "cell_id": cell_id,
                "cal_case": cid_int,
                "model": sp["model"],
                "dim": int(sp["dim"]),
                "t_span": float(T_SPANS[cid_int]),
                "kernel_family": sp["kernel_family"],
                "tau": float(tau),
                "route": str(src["route"]),
                "rtol": float(src["rtol"]),
                "atol": float(src["atol"]),
                "x": causal_work_covariate(int(sp["dim"]), float(T_SPANS[cid_int]), float(tau)),
            })
    return specs


def _expected_kernel_family(spec: dict[str, Any], mode: str) -> str:
    i = spec["cal_case"]
    if mode == "A":
        return "cpu"
    if mode in ("v-abstain", "causal-gate"):
        return "cpu_causal_gate_abstain"
    if i < 2:
        return "brusselator_1d_rodas5p_pcr" + ("_overlap" if mode == "overlap-cowork" else "")
    model = "gray_scott_2d" if i == 2 else "allen_cahn_2d"
    if mode == "overlap-cowork":
        return model + "_overlap"
    return model + "_" + spec["route"].split("_")[0].lower() + "_halo"


def _ns_from_meta(meta: dict[str, Any], key: str) -> int:
    if key == "total_ns":
        sec = meta["seconds"]
        if type(sec) not in (int, float) or not math.isfinite(sec) or not (0.0 < sec <= MAX_ARM_SECONDS):
            raise ValueError(f"invalid seconds: {sec!r}")
        if round(sec, 9) != sec:
            raise ValueError(f"seconds exceeds nanosecond precision: {sec!r}")
        return round(sec * 1e9)
    val = meta.get(key)
    if not _uint(val):
        raise ValueError(f"invalid uint64 ns field {key}: {val!r}")
    return int(val)


def _check_path_valid(r: dict[str, Any], mode: str) -> bool:
    try:
        return _check_path_strict(r, mode)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _check_path_strict(r: dict[str, Any], mode: str) -> bool:
    zero = (
        "fallback_triggered",
        "fallback_reason",
        "cpu_fallback_steps",
        "cpu_fallback_rejected_steps",
        "gpu_error_fallbacks",
        "test_init_delay_us",
        "test_cpu_step_delay_us",
        "test_inject_gpu_suffix_fail",
    )
    if any(not _uint(r.get(k)) or r[k] != 0 for k in zero):
        return False
    counted = (
        "launch_count",
        "h2d_count",
        "d2h_count",
        "cpu_prefix_steps",
        "gpu_suffix_steps",
        "handoff_output_idx",
        "grid_blocks",
        "cooperative_launch",
        "fp_steps",
    )
    if any(not _uint(r.get(k)) for k in counted):
        return False
    if any(k in r and (not _uint(r[k]) or r[k] != 0) for k in ("discarded_gpu_steps", "fallbacks")):
        return False
    c = r["counters"]
    req_c = (
        "accepted_steps",
        "rejected_steps",
        "fallbacks",
        "hot_loop_heap_allocs",
        "fd_rhs_evals",
        "cuda_kernel_launches",
        "cuda_h2d_bytes",
        "cuda_d2h_bytes",
        "libtorch_op_launches",
        "rhs_evals",
        "jacobian_evals",
        "linear_factorizations",
        "linear_solves",
    )
    if not all(_uint(c.get(k)) for k in req_c):
        return False
    n = c["accepted_steps"]
    if (
        n == 0
        or c["rhs_evals"] == 0
        or c["fallbacks"] != 0
        or c["hot_loop_heap_allocs"] != 0
        or c["fd_rhs_evals"] != 0
        or c["libtorch_op_launches"] != 0
        or r["fp_steps"] != n
        or not _is_hex64(r.get("step_fingerprint"))
    ):
        return False
    err = r["max_backward_error"]
    if not (
        r["success"] is True
        and _uint(r["status"])
        and r["status"] == 0
        and r["error"] == ""
        and r["is_cal_case"] is True
        and _uint(r["outputs"])
        and r["outputs"] == 101
        and type(err) in (int, float)
        and math.isfinite(err)
        and 0.0 <= err <= 1e-11
    ):
        return False

    if mode in ("v-abstain", "causal-gate-abstain"):
        return (
            r["gpu"] is False
            and r["companion_loaded"] is False
            and r["handoff_occurred"] is False
            and r["cold_mode"] == "causal-gate"
            and r["enabled_flags"] == "B"
            and r["natural_selection_eligible"] is True
            and r["gate_decision"] in ("CausalGateCpuAbstain", "CausalGateCpuComplete")
            and r["launch_count"] == 0
            and r["h2d_count"] == 0
            and r["d2h_count"] == 0
            and c["cuda_kernel_launches"] == 0
            and c["cuda_h2d_bytes"] == 0
            and c["cuda_d2h_bytes"] == 0
            and _ns_from_meta(r, "companion_load_ns") == 0
            and _ns_from_meta(r, "workspace_create_ns") == 0
            and _ns_from_meta(r, "total_ns") > 0
        )

    gpu = mode in ("serial-gpu", "overlap-cowork")
    overlap = mode == "overlap-cowork"
    if (
        r["gpu"] is not gpu
        or r["companion_loaded"] is not gpu
        or r["handoff_occurred"] is not overlap
        or r["cold_mode"] != (mode if gpu else "gate")
        or r["enabled_flags"] != ("BA" if gpu else "B")
        or r["gate_decision"] != (
            "OverlapCowork" if overlap else "FastCudaDeviceResident" if gpu else "CpuOnly"
        )
    ):
        return False
    if gpu and r.get("natural_selection_eligible") is not False:
        return False
    if not gpu and r.get("natural_selection_eligible") is not True:
        return False
    # With --emit-step-fp 1 (MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS), GPU trajectory runs
    # perform 1 trajectory D2H + 2 fingerprint-buffer D2H transfers (meta + y1) in
    # cuda/device_trajectory_kernels.cu:3698 -> exact d2h_count == 3 (1 without fp).
    expected_d2h = (3 if r["fp_steps"] > 0 else 1) if gpu else 0
    if (
        r["launch_count"] != int(gpu)
        or r["h2d_count"] != int(gpu)
        or r["d2h_count"] != expected_d2h
        or c["cuda_kernel_launches"] != int(gpu)
        or any((c[k] > 0) != gpu for k in ("cuda_h2d_bytes", "cuda_d2h_bytes"))
        or (r["grid_blocks"] > 0) != gpu
        or r["cooperative_launch"] != int(r["grid_blocks"] > 1)
    ):
        return False

    load, ws, body, td, prefix, thread = (
        _ns_from_meta(r, k)
        for k in (
            "companion_load_ns",
            "workspace_create_ns",
            "gpu_suffix_ns",
            "teardown_ns",
            "cpu_prefix_ns",
            "init_thread_total_ns",
        )
    )
    if any((x > 0) != gpu for x in (load, ws, body, td)):
        return False
    if (r["cpu_prefix_steps"] > 0) != overlap or (r["gpu_suffix_steps"] > 0) != gpu:
        return False
    if gpu and r["cpu_prefix_steps"] + r["gpu_suffix_steps"] != n:
        return False
    if any(
        type(x) not in (int, float) or not math.isfinite(x) or x < 0.0 or (x > 0.0) != overlap
        for x in (r["handoff_t"], r["handoff_h_proposed"])
    ):
        return False
    if overlap:
        if not (0 < r["handoff_output_idx"] < 101 and prefix > 0 and thread >= load + ws):
            return False
    elif prefix != 0 or thread != 0 or r["handoff_output_idx"] != 0:
        return False
    return max(prefix, thread, load + ws) + body + td <= _ns_from_meta(r, "total_ns")


def _identity(r: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "traj_sha256",
        "step_fingerprint",
        "route",
        "cold_mode",
        "gpu",
        "kernel_family",
        "handoff_occurred",
        "handoff_output_idx",
        "handoff_t",
        "handoff_h_proposed",
        "cpu_prefix_steps",
        "gpu_suffix_steps",
        "grid_blocks",
        "cooperative_launch",
    )
    counts = (
        "accepted_steps",
        "rejected_steps",
        "linear_factorizations",
        "linear_solves",
        "rhs_evals",
        "jacobian_evals",
        "fd_rhs_evals",
    )
    return {k: r[k] for k in fields} | {k: r["counters"][k] for k in counts}


def _evaluate_cell_cost_gate(
    cpu_runs: list[dict[str, Any]],
    serial_runs: list[dict[str, Any]],
    overlap_runs: list[dict[str, Any]],
    *,
    natural_handoffs: int = 0,
    natural_serial_gpu_count: int = 0,
) -> dict[str, Any]:
    """Exact integer-nanosecond P08 0.8 cost gate.

    Serial component sum explicitly includes teardown + residual/unattributed overhead:
      D_i = teardown_ns_i + max(0, total_ns_i - (init_ns_i + gpu_suffix_ns_i + teardown_ns_i))
      serial_comp_sum_hi = I_hi + G_hi + D_hi
      serial_eff_hi = max(max(T_serial), serial_comp_sum_hi)
    Legacy teardown-only component sum is also emitted for transparent S06 comparison.
    Overlap requires real GPU work AND unforced natural handoff (`natural_handoffs > 0`)
    to pass `overlap_pass_08`; forced-only cost pass is emitted separately.
    """
    if not cpu_runs or not serial_runs or not overlap_runs:
        raise ValueError("missing mode runs")
    if type(natural_handoffs) is not int or natural_handoffs < 0:
        raise ValueError("invalid natural_handoffs")
    if type(natural_serial_gpu_count) is not int or natural_serial_gpu_count < 0:
        raise ValueError("invalid natural_serial_gpu_count")

    balanced = len(cpu_runs) == len(serial_runs) == len(overlap_runs) >= 3
    cpu_totals = [_ns_from_meta(r, "total_ns") for r in cpu_runs]
    c_lo = min(cpu_totals)
    budget_floor_ns = (4 * c_lo) // 5

    s_totals = [_ns_from_meta(r, "total_ns") for r in serial_runs]
    s_load = [_ns_from_meta(r, "companion_load_ns") for r in serial_runs]
    s_ws = [_ns_from_meta(r, "workspace_create_ns") for r in serial_runs]
    s_init = [ld + ws for ld, ws in zip(s_load, s_ws, strict=True)]
    s_body = [_ns_from_meta(r, "gpu_suffix_ns") for r in serial_runs]
    s_td = [_ns_from_meta(r, "teardown_ns") for r in serial_runs]
    s_unattr_signed = [t - (i + b + td) for t, i, b, td in zip(s_totals, s_init, s_body, s_td, strict=True)]
    s_d_incl = [td + max(0, u) for td, u in zip(s_td, s_unattr_signed, strict=True)]

    i_hi = max(s_init)
    g_hi = max(s_body)
    td_only_hi = max(s_td)
    unattr_hi = max(s_unattr_signed)
    d_incl_hi = max(s_d_incl)
    s_wall_hi = max(s_totals)
    s_comp_td_only_hi = i_hi + g_hi + td_only_hi
    s_comp_incl_hi = i_hi + g_hi + d_incl_hi
    s_eff_hi = max(s_wall_hi, s_comp_incl_hi)

    cpu_ok = balanced and all(_check_path_valid(r, "A") for r in cpu_runs)
    s_all_gpu = balanced and all(_check_path_valid(r, "serial-gpu") for r in serial_runs)
    serial_cost_pass_08 = bool(cpu_ok and s_all_gpu and (5 * s_eff_hi <= 4 * c_lo))

    o_totals = [_ns_from_meta(r, "total_ns") for r in overlap_runs]
    o_wall_hi = max(o_totals)
    o_forced_handoffs = sum(_check_path_valid(r, "overlap-cowork") for r in overlap_runs)
    o_all_forced_handoff = balanced and (o_forced_handoffs == len(overlap_runs))
    overlap_forced_cost_pass_08 = bool(cpu_ok and o_all_forced_handoff and (5 * o_wall_hi <= 4 * c_lo))
    overlap_pass_08 = bool(overlap_forced_cost_pass_08 and natural_handoffs > 0)

    # Diagnostic only: NEVER counts as a pass!
    zero_init_res_max = max(t - i for t, i in zip(s_totals, s_init, strict=True))
    zero_init_headroom_us = (4 * c_lo - 5 * zero_init_res_max) / 5000.0
    zero_init_positive = bool(zero_init_headroom_us > 0.0)
    cpu_proc_lo_ms = (
        min(r["process_seconds"] for r in cpu_runs) * 1e3
        if all(type(r.get("process_seconds")) in (int, float) and math.isfinite(r["process_seconds"]) for r in cpu_runs)
        else None
    )
    serial_proc_hi_ms = (
        max(r["process_seconds"] for r in serial_runs) * 1e3
        if all(type(r.get("process_seconds")) in (int, float) and math.isfinite(r["process_seconds"]) for r in serial_runs)
        else None
    )
    overlap_proc_hi_ms = (
        max(r["process_seconds"] for r in overlap_runs) * 1e3
        if all(type(r.get("process_seconds")) in (int, float) and math.isfinite(r["process_seconds"]) for r in overlap_runs)
        else None
    )

    return {
        "cpu_baseline_valid": cpu_ok,
        "cpu_lo_ms": c_lo * 1e-6,
        "cpu_hi_ms": max(cpu_totals) * 1e-6,
        "cpu_process_lo_ms": cpu_proc_lo_ms,
        "budget_ms": (4 * c_lo) / 5e6,
        "budget_floor_ns": budget_floor_ns,
        "companion_load_hi_ms": max(s_load) * 1e-6,
        "workspace_create_hi_ms": max(s_ws) * 1e-6,
        "init_hi_ms": i_hi * 1e-6,
        "gpu_hi_ms": g_hi * 1e-6,
        "teardown_only_hi_ms": td_only_hi * 1e-6,
        "unattributed_overhead_hi_ms": unattr_hi * 1e-6,
        "d_incl_unattributed_hi_ms": d_incl_hi * 1e-6,
        "serial_component_sum_td_only_hi_ms": s_comp_td_only_hi * 1e-6,
        "serial_component_sum_hi_ms": s_comp_incl_hi * 1e-6,
        "serial_wall_hi_ms": s_wall_hi * 1e-6,
        "serial_effective_hi_ms": s_eff_hi * 1e-6,
        "serial_process_hi_ms": serial_proc_hi_ms,
        "overlap_wall_hi_ms": o_wall_hi * 1e-6,
        "overlap_process_hi_ms": overlap_proc_hi_ms,
        "serial_deficit_ms": (s_eff_hi - 0.8 * c_lo) * 1e-6,
        "overlap_deficit_ms": (o_wall_hi - 0.8 * c_lo) * 1e-6,
        "init_to_budget": (5 * i_hi) / (4 * c_lo),
        "gpu_to_cpu": g_hi / c_lo if c_lo > 0 else math.inf,
        "zero_init_headroom_us": zero_init_headroom_us,
        "zero_init_positive_diagnostic_only": zero_init_positive,
        "zero_init_counts_as_pass": False,
        "serial_all_gpu": s_all_gpu,
        "serial_pass_08": serial_cost_pass_08,
        "serial_natural_gpu_count": natural_serial_gpu_count,
        "overlap_forced_handoffs": o_forced_handoffs,
        "overlap_total_runs": len(overlap_runs),
        "overlap_all_forced_handoff": o_all_forced_handoff,
        "overlap_forced_cost_pass_08": overlap_forced_cost_pass_08,
        "overlap_natural_handoffs": natural_handoffs,
        "overlap_pass_08": overlap_pass_08,
    }


def _evaluate_loco_and_gate_cell(
    margin: dict[str, Any],
    loco_cell: dict[str, Any],
    *,
    accuracy_matched: bool,
    serial_bound: bool,
    overlap_bound: bool,
) -> dict[str, bool]:
    """Combine Criterion E, shadow binding, direct 0.8 gate, frozen LOCO PI95, and natural handoff."""
    pi_cpu = loco_cell.get("pi_cpu_ms")
    pi_cpu_pos = isinstance(pi_cpu, list) and len(pi_cpu) == 2 and pi_cpu[0] > 0.0
    serial_ok = bool(
        accuracy_matched
        and serial_bound
        and pi_cpu_pos
        and margin["serial_all_gpu"]
        and margin["serial_pass_08"]
        and loco_cell.get("serial_pi_pass_08") is True
    )
    overlap_forced_ok = bool(
        accuracy_matched
        and overlap_bound
        and pi_cpu_pos
        and margin["overlap_all_forced_handoff"]
        and margin["overlap_forced_cost_pass_08"]
        and loco_cell.get("overlap_pi_pass_08") is True
    )
    overlap_ok = bool(overlap_forced_ok and margin["overlap_natural_handoffs"] > 0)
    return {
        "serial_admissible": serial_ok,
        "overlap_forced_cost_only_admissible": overlap_forced_ok,
        "overlap_admissible": overlap_ok,
    }


def _save_dedup_traj(out_dir: Path, traj: np.ndarray) -> tuple[str, Path]:
    raw_bytes = np.ascontiguousarray(traj, dtype="<f8").tobytes()
    raw_sha = _sha256_bytes(raw_bytes)
    tdir = out_dir / "trajectories"
    tdir.mkdir(parents=True, exist_ok=True)
    tpath = tdir / f"{raw_sha}.f64"
    if not tpath.exists():
        _write_new_bytes(tpath, raw_bytes)
    return raw_sha, tpath


def _run_native_arm(
    binary: Path,
    cuda_lib: Path,
    spec: dict[str, Any],
    mode: str,
    *,
    out_dir: Path,
    audit_ledger: Path | None = None,
) -> tuple[dict[str, Any], np.ndarray, str, Path]:
    """Run a single non-overlapping subprocess with a fresh empty CUDA_CACHE_PATH."""
    if mode == "A":
        arm = "A"
        cmd = [
            str(binary),
            "--arm", arm,
            "--phase", "cold",
            "--cal-case", str(spec["cal_case"]),
            "--route", spec["route"],
            "--rtol", repr(spec["rtol"]),
            "--atol", repr(spec["atol"]),
            "--emit-step-fp", "1",
        ]
    elif mode in ("v-abstain", "causal-gate-natural"):
        lib = NONEXISTENT_LIB if mode == "v-abstain" else str(cuda_lib)
        cmd = [
            str(binary),
            "--arm", "B",
            "--phase", "cold",
            "--cal-case", str(spec["cal_case"]),
            "--route", spec["route"],
            "--rtol", repr(spec["rtol"]),
            "--atol", repr(spec["atol"]),
            "--cold-mode", "causal-gate",
            "--lib", lib,
            "--emit-step-fp", "1",
        ]
    elif mode in ("serial-gpu", "overlap-cowork"):
        cmd = [
            str(binary),
            "--arm", "B",
            "--phase", "cold",
            "--cal-case", str(spec["cal_case"]),
            "--route", spec["route"],
            "--rtol", repr(spec["rtol"]),
            "--atol", repr(spec["atol"]),
            "--cold-mode", mode,
            "--lib", str(cuda_lib),
            "--emit-step-fp", "1",
        ]
    else:
        raise ValueError(f"unsupported mode: {mode!r}")

    if audit_ledger is not None:
        cmd += ["--audit-ledger", str(audit_ledger)]

    jit_root = out_dir / "tmp_jit"
    jit_root.mkdir(parents=True, exist_ok=True)
    cache_dir = jit_root / f"jit_{time.monotonic_ns()}"
    cache_dir.mkdir(parents=True, exist_ok=False)
    try:
        env = dict(
            os.environ,
            CUDA_CACHE_PATH=str(cache_dir),
            PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        t0 = time.perf_counter_ns()
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            timeout=MAX_ARM_SECONDS,
            check=False,
        )
        t1 = time.perf_counter_ns()
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        raise RuntimeError(
            f"native arm failed rc={proc.returncode} cell={spec['cell_id']} mode={mode} stderr={stderr_txt[:1000]}"
        )
    meta = p02.strict_json_loads(stderr_txt)
    if not isinstance(meta, dict):
        raise RuntimeError(f"non-object metadata from native arm: {spec['cell_id']} {mode}")
    traj = np.frombuffer(proc.stdout, dtype="<f8").reshape(101, spec["dim"]).copy()
    if not np.all(np.isfinite(traj)):
        raise ValueError(f"non-finite trajectory in {spec['cell_id']} {mode}")
    n_acc = meta["counters"]["accepted_steps"]
    if not _uint(n_acc) or n_acc == 0 or meta["route"] != spec["route"]:
        raise ValueError(f"invalid accepted_steps or route mismatch in {spec['cell_id']} {mode}")
    if oracle.compute_traj_sha256(spec["dim"], 101, n_acc, traj) != meta["traj_sha256"]:
        raise ValueError(f"traj_sha256 mismatch in {spec['cell_id']} {mode}")
    if not _is_hex64(meta.get("step_fingerprint")) or meta.get("fp_steps") != n_acc:
        raise ValueError(f"missing or mismatched step_fingerprint in {spec['cell_id']} {mode}")

    meta["process_seconds"] = (t1 - t0) * 1e-9
    meta["accepted_steps"] = n_acc
    raw_sha, tpath = _save_dedup_traj(out_dir, traj)
    meta["raw_traj_sha256"] = raw_sha
    return meta, traj, raw_sha, tpath


def _load_refs(cal_case: int) -> tuple[np.ndarray, list[float], dict[str, str]]:
    radau_p = CAL_REF_DIR / f"cal-{cal_case}-Radau.npy"
    bdf_p = CAL_REF_DIR / f"cal-{cal_case}-BDF.npy"
    r = np.load(radau_p, allow_pickle=False)
    b = np.load(bdf_p, allow_pickle=False)
    return r, errors(b, r), {radau_p.name: _sha256_file(radau_p), bdf_p.name: _sha256_file(bdf_p)}


def _replay_shadow_ledger(
    spec: dict[str, Any],
    mode: str,
    shadow_meta: dict[str, Any],
    shadow_traj: np.ndarray,
    traj_bin_path: Path,
    ledger_path: Path,
    preflight: dict[str, Any],
    ref_hashes: dict[str, str],
) -> dict[str, Any]:
    """Run BOTH step_oracle and standalone P02 replay_recovery_evidence on a shadow ledger."""
    recs = oracle.load_step_ledger(ledger_path)
    f, jac = _oracle_callables(spec["cal_case"], True)
    cnt = shadow_meta["counters"]["accepted_steps"]
    so_res = oracle.replay_step_ledger(
        recs,
        rhs=f,
        rodas_W_banded=jac,
        expected_accept_count=cnt,
        wrms_slack=0.0,
        expected_rtol=spec["rtol"],
        expected_atol=spec["atol"],
        require_wrms_match=True,
    )
    so_ok = (
        so_res["passed"] is True
        and so_res["step_id_set_exact_match"] is True
        and so_res["step_id_order_exact_match"] is True
        and so_res["violations_count"] == 0
        and type(so_res["false_acceptances"]) is int
        and so_res["false_acceptances"] == 0
        and _uint(so_res["audited_accept_count"])
        and so_res["audited_accept_count"] == cnt
    )
    if not so_ok:
        raise RuntimeError(f"step_oracle audit failed cell={spec['cell_id']} mode={mode}: {so_res}")

    # Enriched verification metadata (raw stderr JSON stays untouched).
    verify_meta = dict(shadow_meta)
    verify_meta["source_tree"] = preflight["source_tree"]
    verify_meta["binary_sha256"] = preflight["binary_sha256"]
    verify_meta["t_end"] = spec["t_span"]
    verify_meta["reference_sha256"] = ref_hashes
    ref_paths = {name: CAL_REF_DIR / name for name in ref_hashes}
    t_eval = np.linspace(0.0, spec["t_span"], 101, dtype=np.float64)
    is_rodas = spec["cal_case"] < 2
    p02_res = p02.verify_ledger_and_outputs(
        ledger_path,
        traj_bin_path,
        ref_paths,
        verify_meta,
        expected_source_tree=preflight["source_tree"],
        binary_path=preflight["binary_path"],
        expected_binary_sha256=preflight["binary_sha256"],
        expected_reference_sha256=ref_hashes,
        expected_step_fingerprint=shadow_meta["step_fingerprint"],
        expected_derivative_policy="PROVIDED_ONLY" if is_rodas else None,
        t_eval=t_eval,
        require_exact_endpoints=True,
        require_timed_fingerprint=True,
        require_binary_bytes=True,
        require_traj_sha256=True,
        require_gpu=bool(shadow_meta.get("gpu")),
        rhs=p02.brusselator_1d_rhs if is_rodas else None,
        rodas_W_banded=p02.brusselator_1d_W_banded if is_rodas else None,
    )
    err_codes = sorted({e["code"] for e in p02_res["errors"]})
    only_missing_dense = (not is_rodas) and (err_codes == ["missing_dense_coefficients"])
    p02_acceptable = bool(p02_res["passed"] is True or only_missing_dense)
    if not p02_acceptable:
        raise RuntimeError(
            f"P02 replay failed cell={spec['cell_id']} mode={mode} codes={err_codes} errors={p02_res['errors'][:5]}"
        )
    if (
        p02_res["step_fingerprint_matches_meta"] is not True
        or p02_res["shadow_fingerprint_matches_expected"] is not True
        or p02_res["step_id_order_exact_match"] is not True
        or p02_res["false_acceptances"] != 0
        or p02_res["binary_bytes_hashed"] is not True
        or p02_res["accepted_steps"] != cnt
        or p02_res["audited_steps"] != cnt
        or p02_res["unique_step_ids"] != cnt
    ):
        raise RuntimeError(f"P02 binding invariant failed cell={spec['cell_id']} mode={mode}: {p02_res}")

    # Verify trajectory endpoints match ledger endpoints directly.
    if (
        not recs
        or len(recs) != cnt
        or recs[0]["t0"] != 0.0
        or not math.isclose(recs[-1]["t1"], spec["t_span"], rel_tol=1e-13)
        or not np.allclose(recs[0]["y0"], shadow_traj[0], atol=1e-13, rtol=1e-13)
        or not np.allclose(recs[-1]["y1"], shadow_traj[-1], atol=1e-12, rtol=1e-12)
    ):
        raise RuntimeError(f"ledger endpoints mismatch cell={spec['cell_id']} mode={mode}")

    return {
        "ledger_path": str(ledger_path),
        "ledger_sha256": _sha256_file(ledger_path),
        "step_fingerprint": shadow_meta["step_fingerprint"],
        "traj_sha256": shadow_meta["traj_sha256"],
        "raw_traj_sha256": shadow_meta["raw_traj_sha256"],
        "accepted_steps": cnt,
        "audited_steps": int(so_res["audited_accept_count"]),
        "false_acceptances": 0,
        "step_oracle_passed": True,
        "p02_strict_passed": bool(p02_res["passed"]),
        "p02_only_missing_dense_coefficients": bool(only_missing_dense),
        "p02_error_codes": err_codes,
        "p02_output_reconstruction_modes": p02_res["output_reconstruction_modes"],
        "p02_ode_equations_replayed": bool(p02_res["ode_equations_replayed"]),
        "p02_binary_bytes_hashed": bool(p02_res["binary_bytes_hashed"]),
        "identity": _identity(shadow_meta),
        "audit_gpu": bool(shadow_meta.get("gpu")),
        "audit_handoff_occurred": bool(shadow_meta.get("handoff_occurred")),
        "audit_cpu_prefix_steps": int(shadow_meta.get("cpu_prefix_steps", 0)),
        "audit_gpu_suffix_steps": int(shadow_meta.get("gpu_suffix_steps", 0)),
    }


def _cell_observation(cell: dict[str, Any]) -> dict[str, Any]:
    m = cell["margin"]
    cpu_ok = (
        m["cpu_baseline_valid"]
        and cell["modes"]["A"]["shadow_binding"]["all_reps_bound"]
        and cell["accuracy_matched_serial"] is not None
    )
    serial_ok = (
        cpu_ok
        and m["serial_all_gpu"]
        and cell["modes"]["serial-gpu"]["shadow_binding"]["all_reps_bound"]
        and cell["accuracy_matched_serial"]
    )
    overlap_ok = (
        cpu_ok
        and m["overlap_all_forced_handoff"]
        and cell["modes"]["overlap-cowork"]["shadow_binding"]["all_reps_bound"]
        and cell["accuracy_matched_overlap"]
    )
    return {
        "cell_id": cell["cell_id"],
        "cal_case": cell["cal_case"],
        "dim": cell["dim"],
        "tau": cell["tau"],
        "kernel_family": cell["kernel_family"],
        "route": cell["route"],
        "rtol": cell["rtol"],
        "atol": cell["atol"],
        "x": cell["x"],
        "targets": {
            "cpu": m["cpu_lo_ms"] if cpu_ok else None,
            "serial_wall": m["serial_wall_hi_ms"] if serial_ok else None,
            "serial_comp": m["serial_component_sum_hi_ms"] if serial_ok else None,
            "overlap": m["overlap_wall_hi_ms"] if overlap_ok else None,
        },
    }


def _compact_run(r: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "rep",
        "seconds",
        "process_seconds",
        "gpu",
        "companion_loaded",
        "gate_decision",
        "enabled_flags",
        "cold_mode",
        "kernel_family",
        "natural_selection_eligible",
        "handoff_occurred",
        "handoff_t",
        "handoff_output_idx",
        "handoff_h_proposed",
        "cpu_prefix_steps",
        "gpu_suffix_steps",
        "companion_load_ns",
        "workspace_create_ns",
        "gpu_suffix_ns",
        "teardown_ns",
        "cpu_prefix_ns",
        "init_thread_total_ns",
        "launch_count",
        "h2d_count",
        "d2h_count",
        "grid_blocks",
        "cooperative_launch",
        "fallback_triggered",
        "fallback_reason",
        "cpu_fallback_steps",
        "cpu_fallback_rejected_steps",
        "gpu_error_fallbacks",
        "step_fingerprint",
        "fp_steps",
        "fp_overhead_ns",
        "traj_sha256",
        "raw_traj_sha256",
        "accepted_steps",
        "max_backward_error",
        "errors_l2_wrms",
    )
    out = {k: r.get(k) for k in keep}
    out["counters"] = {
        k: r["counters"][k]
        for k in (
            "accepted_steps",
            "rejected_steps",
            "rhs_evals",
            "jacobian_evals",
            "linear_factorizations",
            "linear_solves",
            "cuda_kernel_launches",
            "cuda_h2d_bytes",
            "cuda_d2h_bytes",
            "libtorch_op_launches",
            "fallbacks",
            "hot_loop_heap_allocs",
            "fd_rhs_evals",
        )
    }
    return out


def _run_block(
    block_name: str,
    specs: list[dict[str, Any]],
    preflight: dict[str, Any],
    *,
    reps: int,
    out_dir: Path,
    frozen_folds: dict[str, Any] | None = None,
    calibration_sha256: str | None = None,
    run_v_abstain: bool = False,
    run_natural_holdout: bool = False,
) -> dict[str, Any]:
    if block_name not in ("cal_block", "holdout_block"):
        raise ValueError(f"invalid block_name: {block_name}")
    if (block_name == "cal_block") != (frozen_folds is None):
        raise ValueError("only cal_block may fit LOCO folds")

    binary = Path(preflight["binary_path"])
    cuda_lib = Path(preflight["cuda_lib_path"])
    block_dir = out_dir / block_name
    ledger_dir = block_dir / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=False)

    snap_start = _host_snapshot()
    cells_out: list[dict[str, Any]] = []
    v_abstain_out: dict[str, Any] | None = None
    nat_holdout_out: dict[str, Any] | None = None
    total_timed = 0
    total_bound = 0
    total_shadow_runs = 0
    total_audited_steps = 0
    total_fa = 0
    missing_dense_cells: list[str] = []

    for sp in specs:
        ref, dis, ref_hashes = _load_refs(sp["cal_case"])
        mode_map: dict[str, Any] = {}

        for mode in MODES:
            runs: list[dict[str, Any]] = []
            for rep in range(reps):
                meta, traj, _, _ = _run_native_arm(binary, cuda_lib, sp, mode, out_dir=block_dir)
                if not np.allclose(traj[0], ref[0], rtol=1e-13, atol=1e-13):
                    raise ValueError(f"initial state mismatch in {sp['cell_id']} {mode} rep {rep}")
                meta["errors_l2_wrms"] = errors(traj, ref)
                meta["rep"] = rep
                runs.append(meta)
                total_timed += 1

            # Shadow audit ledger(s): bind EVERY single timed rep by step_fingerprint + identity!
            shadow_records: list[dict[str, Any]] = []
            shadows_by_fp: dict[str, dict[str, Any]] = {}
            rep_bindings: list[dict[str, Any]] = []
            max_shadow_attempts = reps
            for s_idx in range(max_shadow_attempts):
                unmatched_fps = {
                    r["step_fingerprint"] for r in runs if r["step_fingerprint"] not in shadows_by_fp
                }
                if s_idx > 0 and not unmatched_fps:
                    break
                lp = ledger_dir / f"{sp['cell_id'].replace(':', '_')}_{mode}_s{s_idx}.jsonl"
                s_meta, s_traj, _, s_tpath = _run_native_arm(
                    binary, cuda_lib, sp, mode, out_dir=block_dir, audit_ledger=lp
                )
                total_shadow_runs += 1
                if not np.allclose(s_traj[0], ref[0], rtol=1e-13, atol=1e-13):
                    raise ValueError(f"shadow initial state mismatch in {sp['cell_id']} {mode}")
                sh_info = _replay_shadow_ledger(
                    sp, mode, s_meta, s_traj, s_tpath, lp, preflight, ref_hashes
                )
                shadow_records.append(sh_info)
                shadows_by_fp[sh_info["step_fingerprint"]] = sh_info
                total_audited_steps += sh_info["audited_steps"]
                total_fa += sh_info["false_acceptances"]
                if sh_info["p02_only_missing_dense_coefficients"] and sp["cell_id"] not in missing_dense_cells:
                    missing_dense_cells.append(sp["cell_id"])
                # Non-overlap modes are deterministic; only retry if an unmatched fp remains (e.g. overlap race).
                if mode != "overlap-cowork":
                    break

            matched_reps = 0
            for r in runs:
                sh = shadows_by_fp.get(r["step_fingerprint"])
                exact_ok = bool(sh is not None and _identity(r) == sh["identity"] and _check_path_valid(r, mode))
                fp_only_ok = bool(sh is not None and r["traj_sha256"] == sh["traj_sha256"])
                if exact_ok:
                    matched_reps += 1
                    total_bound += 1
                rep_bindings.append({
                    "rep": r["rep"],
                    "step_fingerprint": r["step_fingerprint"],
                    "matched_shadow_ledger": sh["ledger_sha256"] if sh is not None else None,
                    "bound_exact": exact_ok,
                    "bound_fp_and_traj": fp_only_ok,
                    "path_valid": _check_path_valid(r, mode),
                })

            mode_map[mode] = {
                "runs": runs,
                "shadow_audits": shadow_records,
                "shadow_binding": {
                    "reps_total": len(runs),
                    "reps_bound_exact": matched_reps,
                    "all_reps_bound": matched_reps == len(runs),
                    "rep_bindings": rep_bindings,
                },
            }

        # Strict Criterion E matching across all A x serial and A x overlap pairs.
        serial_ok_cnt = 0
        serial_tot_cnt = 0
        overlap_ok_cnt = 0
        overlap_tot_cnt = 0
        for ca in mode_map["A"]["runs"]:
            for sg in mode_map["serial-gpu"]["runs"]:
                serial_tot_cnt += 1
                if all(
                    matching(sp["tau"], *triple)
                    for triple in zip(ca["errors_l2_wrms"], sg["errors_l2_wrms"], dis, strict=True)
                ):
                    serial_ok_cnt += 1
            for ov in mode_map["overlap-cowork"]["runs"]:
                overlap_tot_cnt += 1
                if all(
                    matching(sp["tau"], *triple)
                    for triple in zip(ca["errors_l2_wrms"], ov["errors_l2_wrms"], dis, strict=True)
                ):
                    overlap_ok_cnt += 1

        margin = _evaluate_cell_cost_gate(
            mode_map["A"]["runs"],
            mode_map["serial-gpu"]["runs"],
            mode_map["overlap-cowork"]["runs"],
            natural_handoffs=0,
            natural_serial_gpu_count=0,
        )
        cells_out.append({
            **sp,
            "disagreement_l2_wrms": dis,
            "accuracy_matched_serial": serial_ok_cnt == serial_tot_cnt,
            "accuracy_matched_serial_counts": [serial_ok_cnt, serial_tot_cnt],
            "accuracy_matched_overlap": overlap_ok_cnt == overlap_tot_cnt,
            "accuracy_matched_overlap_counts": [overlap_ok_cnt, overlap_tot_cnt],
            "modes": mode_map,
            "margin": margin,
        })

    if run_v_abstain:
        v_abstain_out = _run_v_abstain_suite(specs, cells_out, binary, cuda_lib, reps=reps, block_dir=block_dir)

    if run_natural_holdout:
        nat_holdout_out = _run_natural_selection_holdout(specs, cells_out, binary, cuda_lib, block_dir=block_dir)
        by_cid = {r["cell_id"]: r for r in nat_holdout_out["cells"]}
        for c in cells_out:
            nr = by_cid[c["cell_id"]]
            nat_ho = int(
                nr["natural_selection_eligible"] is True
                and nr["gpu"] is True
                and nr["handoff_occurred"] is True
                and nr["fallback_triggered"] == 0
                and nr["launch_count"] > 0
            )
            nat_sg = int(
                nr["natural_selection_eligible"] is True
                and nr["gpu"] is True
                and nr["fallback_triggered"] == 0
                and nr["launch_count"] > 0
            )
            c["margin"] = _evaluate_cell_cost_gate(
                c["modes"]["A"]["runs"],
                c["modes"]["serial-gpu"]["runs"],
                c["modes"]["overlap-cowork"]["runs"],
                natural_handoffs=nat_ho,
                natural_serial_gpu_count=nat_sg,
            )

    obs_rows = [_cell_observation(c) for c in cells_out]
    loco = recovery_loco.evaluate(
        obs_rows,
        frozen=frozen_folds,
        calibration_sha256=calibration_sha256,
    )

    admissible_serial: list[str] = []
    admissible_overlap_forced_cost_only: list[str] = []
    admissible_overlap: list[str] = []
    for c in cells_out:
        cid = c["cell_id"]
        verdict = _evaluate_loco_and_gate_cell(
            c["margin"],
            loco["cells"][cid],
            accuracy_matched=bool(c["accuracy_matched_serial"]),
            serial_bound=bool(c["modes"]["serial-gpu"]["shadow_binding"]["all_reps_bound"]),
            overlap_bound=bool(c["modes"]["overlap-cowork"]["shadow_binding"]["all_reps_bound"]),
        )
        # Re-check overlap accuracy separately in case overlap differed from serial.
        if not c["accuracy_matched_overlap"]:
            verdict["overlap_forced_cost_only_admissible"] = False
            verdict["overlap_admissible"] = False
        c["verdict"] = verdict
        if verdict["serial_admissible"]:
            admissible_serial.append(cid)
        if verdict["overlap_forced_cost_only_admissible"]:
            admissible_overlap_forced_cost_only.append(cid)
        if verdict["overlap_admissible"]:
            admissible_overlap.append(cid)

    snap_end = _host_snapshot()
    block_full = {
        "block_name": block_name,
        "reps_per_mode": reps,
        "host_start": snap_start,
        "host_end": snap_end,
        "counts": {
            "timed_runs": total_timed,
            "timed_runs_bound_exact": total_bound,
            "shadow_runs": total_shadow_runs,
            "total_audited_steps": total_audited_steps,
            "total_false_acceptances": total_fa,
        },
        "all_accuracy_matched_serial": all(c["accuracy_matched_serial"] for c in cells_out),
        "all_accuracy_matched_overlap": all(c["accuracy_matched_overlap"] for c in cells_out),
        "p02_missing_dense_coefficient_cells": sorted(missing_dense_cells),
        "observation_rows": obs_rows,
        "causal_loco_95": loco,
        "admissible_serial_cells": sorted(admissible_serial),
        "admissible_overlap_forced_cost_only_cells": sorted(admissible_overlap_forced_cost_only),
        "admissible_overlap_cells": sorted(admissible_overlap),
        "admissible_any_cells": sorted(set(admissible_serial) | set(admissible_overlap)),
        "cells": cells_out,
        "v_abstain_block": v_abstain_out,
        "natural_selection_holdout": nat_holdout_out,
    }
    raw_sha = _write_new_json(block_dir / "block_raw.json", block_full)
    block_full["block_raw_path"] = str(block_dir / "block_raw.json")
    block_full["block_raw_sha256"] = raw_sha
    return block_full


def _run_v_abstain_suite(
    specs: list[dict[str, Any]],
    cal_cells: list[dict[str, Any]],
    binary: Path,
    cuda_lib: Path,
    *,
    reps: int,
    block_dir: Path,
) -> dict[str, Any]:
    """Run separate V abstain suite (nonexistent companion lib, zero GPU)."""
    by_cid = {c["cell_id"]: c for c in cal_cells}
    cells_res: list[dict[str, Any]] = []
    violations: list[str] = []
    total_runs = 0
    parity_matches = 0
    deltas_solver_ms: list[float] = []
    deltas_proc_ms: list[float] = []
    prefix_ms: list[float] = []

    for sp in specs:
        ref, _, _ = _load_refs(sp["cal_case"])
        a_runs = by_cid[sp["cell_id"]]["modes"]["A"]["runs"]
        v_runs: list[dict[str, Any]] = []
        for rep in range(reps):
            meta, traj, _, _ = _run_native_arm(binary, cuda_lib, sp, "v-abstain", out_dir=block_dir)
            meta["rep"] = rep
            meta["errors_l2_wrms"] = errors(traj, ref)
            total_runs += 1
            if not _check_path_valid(meta, "v-abstain"):
                violations.append(f"{sp['cell_id']}:rep{rep}:invalid_v_abstain_path")
            a0 = a_runs[rep]
            same_fp = meta["step_fingerprint"] == a0["step_fingerprint"]
            same_traj = meta["traj_sha256"] == a0["traj_sha256"]
            same_steps = meta["accepted_steps"] == a0["accepted_steps"]
            if same_fp and same_traj and same_steps:
                parity_matches += 1
            else:
                violations.append(f"{sp['cell_id']}:rep{rep}:parity_mismatch")
            deltas_solver_ms.append((meta["seconds"] - a0["seconds"]) * 1e3)
            deltas_proc_ms.append((meta["process_seconds"] - a0["process_seconds"]) * 1e3)
            prefix_ms.append(meta["cpu_prefix_ns"] * 1e-6)
            v_runs.append(_compact_run(meta))
        cells_res.append({
            "cell_id": sp["cell_id"],
            "route": sp["route"],
            "dim": sp["dim"],
            "tau": sp["tau"],
            "runs": v_runs,
            "v_solver_ms_min_med_max": [
                min(r["seconds"] for r in v_runs) * 1e3,
                statistics.median(r["seconds"] for r in v_runs) * 1e3,
                max(r["seconds"] for r in v_runs) * 1e3,
            ],
            "a_solver_ms_min_med_max": [
                min(r["seconds"] for r in a_runs) * 1e3,
                statistics.median(r["seconds"] for r in a_runs) * 1e3,
                max(r["seconds"] for r in a_runs) * 1e3,
            ],
        })

    return {
        "label": "V_abstain_separate_from_A",
        "lib_arg": NONEXISTENT_LIB,
        "runs_total": total_runs,
        "parity_matches_with_A": parity_matches,
        "zero_gpu_all": len(violations) == 0,
        "violations": violations,
        "v_minus_a_solver_ms_min_med_max": [
            min(deltas_solver_ms), statistics.median(deltas_solver_ms), max(deltas_solver_ms)
        ],
        "v_minus_a_process_ms_min_med_max": [
            min(deltas_proc_ms), statistics.median(deltas_proc_ms), max(deltas_proc_ms)
        ],
        "cpu_prefix_ms_min_med_max": [
            min(prefix_ms), statistics.median(prefix_ms), max(prefix_ms)
        ],
        "cells": cells_res,
    }


def _run_natural_selection_holdout(
    specs: list[dict[str, Any]],
    holdout_cells: list[dict[str, Any]],
    binary: Path,
    cuda_lib: Path,
    *,
    block_dir: Path,
) -> dict[str, Any]:
    """Pre-registered unforced causal-gate runs with real companion lib path (NO forced flags)."""
    by_cid = {c["cell_id"]: c for c in holdout_cells}
    rows: list[dict[str, Any]] = []
    gpu_count = 0
    handoff_count = 0
    companion_loaded_count = 0
    eligible_count = 0
    parity_matches = 0
    for sp in specs:
        ref, _, _ = _load_refs(sp["cal_case"])
        meta, traj, _, _ = _run_native_arm(binary, cuda_lib, sp, "causal-gate-natural", out_dir=block_dir)
        meta["errors_l2_wrms"] = errors(traj, ref)
        a0 = by_cid[sp["cell_id"]]["modes"]["A"]["runs"][0]
        parity_ok = (
            meta["step_fingerprint"] == a0["step_fingerprint"]
            and meta["traj_sha256"] == a0["traj_sha256"]
            and meta["accepted_steps"] == a0["accepted_steps"]
        )
        if parity_ok:
            parity_matches += 1
        if meta["natural_selection_eligible"] is True:
            eligible_count += 1
        if meta["companion_loaded"] is True:
            companion_loaded_count += 1
        if meta["gpu"] is True:
            gpu_count += 1
        if meta["handoff_occurred"] is True:
            handoff_count += 1
        rows.append({
            "cell_id": sp["cell_id"],
            "route": sp["route"],
            "dim": sp["dim"],
            "tau": sp["tau"],
            "gate_decision": meta["gate_decision"],
            "gpu": meta["gpu"],
            "companion_loaded": meta["companion_loaded"],
            "handoff_occurred": meta["handoff_occurred"],
            "natural_selection_eligible": meta["natural_selection_eligible"],
            "launch_count": meta["launch_count"],
            "h2d_count": meta["h2d_count"],
            "d2h_count": meta["d2h_count"],
            "cpu_prefix_steps": meta["cpu_prefix_steps"],
            "cpu_prefix_ns": meta["cpu_prefix_ns"],
            "companion_load_ns": meta["companion_load_ns"],
            "workspace_create_ns": meta["workspace_create_ns"],
            "seconds": meta["seconds"],
            "process_seconds": meta["process_seconds"],
            "step_fingerprint": meta["step_fingerprint"],
            "traj_sha256": meta["traj_sha256"],
            "parity_with_holdout_A": parity_ok,
            "errors_l2_wrms": meta["errors_l2_wrms"],
        })
    return {
        "label": "unforced_causal_gate_holdout",
        "forced_flags_used": False,
        "lib_arg": str(cuda_lib),
        "total_cells": len(rows),
        "natural_selection_eligible_count": eligible_count,
        "companion_loaded_count": companion_loaded_count,
        "gpu_count": gpu_count,
        "natural_handoff_count": handoff_count,
        "parity_with_holdout_A_count": parity_matches,
        "cells": rows,
    }


def write_freeze_manifest(
    out_dir: Path,
    preflight: dict[str, Any],
    cal_block: dict[str, Any],
) -> tuple[Path, str]:
    manifest = {
        "schema_version": 1,
        "plan_id": "MOSAIC-RECOVERY-20270101",
        "node_id": "P08",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "temporal_separation_label": "short_window_temporal_holdout",
        "source_commit": preflight["source_commit"],
        "source_tree": preflight["source_tree"],
        "binary_path": preflight["binary_path"],
        "binary_sha256": preflight["binary_sha256"],
        "cuda_lib_path": preflight["cuda_lib_path"],
        "cuda_lib_sha256": preflight["cuda_lib_sha256"],
        "config_path": preflight["config_path"],
        "config_sha256": preflight["config_sha256"],
        "cal_ref_sha256": preflight["cal_ref_sha256"],
        "parent_receipts": preflight["parent_receipts"],
        "covariate_definition": cal_block["causal_loco_95"]["covariate"],
        "calibration_folds_sha256": cal_block["causal_loco_95"]["calibration_sha256"],
        "frozen_folds": cal_block["causal_loco_95"]["frozen_folds"],
        "calibration_rows": cal_block["observation_rows"],
        "design": [
            {
                "cell_id": r["cell_id"],
                "cal_case": r["cal_case"],
                "dim": r["dim"],
                "tau": r["tau"],
                "kernel_family": r["kernel_family"],
                "route": r["route"],
                "rtol": r["rtol"],
                "atol": r["atol"],
                "x": r["x"],
            }
            for r in cal_block["observation_rows"]
        ],
        "cal_block_raw_sha256": cal_block["block_raw_sha256"],
    }
    mpath = out_dir / "freeze_manifest.json"
    msha_path = out_dir / "freeze_manifest.sha256"
    raw_bytes = _canonical_json_bytes(manifest)
    _write_new_bytes(mpath, raw_bytes)
    msha = _sha256_bytes(raw_bytes)
    _write_new_bytes(msha_path, f"{msha}  freeze_manifest.json\n".encode("utf-8"))
    return mpath, msha


def verify_freeze_manifest(out_dir: Path, preflight: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Fail-closed SHA-256 & identity verification of freeze_manifest.json before Block 2."""
    mpath = out_dir / "freeze_manifest.json"
    msha_path = out_dir / "freeze_manifest.sha256"
    if not mpath.is_file() or not msha_path.is_file():
        raise FileNotFoundError(f"missing freeze manifest or checksum file under {out_dir}")
    expected_line = msha_path.read_text(encoding="utf-8").strip()
    parts = expected_line.split()
    if len(parts) != 2 or parts[1] != "freeze_manifest.json" or not _is_hex64(parts[0]):
        raise ValueError(f"malformed freeze_manifest.sha256: {expected_line!r}")
    expected_sha = parts[0]
    actual_sha = _sha256_file(mpath)
    if actual_sha != expected_sha:
        raise ValueError(f"freeze_manifest.json SHA-256 tampered: {actual_sha} != {expected_sha}")
    manifest = _strict_load_json(mpath)
    if not isinstance(manifest, dict):
        raise ValueError("freeze_manifest.json must be a JSON object")
    for k in ("binary_sha256", "cuda_lib_sha256", "config_sha256", "source_tree"):
        if manifest.get(k) != preflight[k]:
            raise ValueError(f"freeze manifest drift in {k}: {manifest.get(k)!r} != {preflight[k]!r}")
    if manifest.get("cal_ref_sha256") != preflight["cal_ref_sha256"]:
        raise ValueError("freeze manifest cal_ref_sha256 drift")
    folds = manifest["frozen_folds"]
    folds_sha = _sha256_bytes(recovery_loco.freeze_bytes(folds))
    if folds_sha != manifest.get("calibration_folds_sha256"):
        raise ValueError(f"frozen_folds SHA mismatch: {folds_sha} != {manifest.get('calibration_folds_sha256')!r}")
    cal_raw_path = out_dir / "cal_block/block_raw.json"
    if not cal_raw_path.is_file() or _sha256_file(cal_raw_path) != manifest.get("cal_block_raw_sha256"):
        raise ValueError("cal_block/block_raw.json missing or tampered vs freeze manifest")
    return manifest, actual_sha


def _compact_block(blk: dict[str, Any]) -> dict[str, Any]:
    return {
        "block_name": blk["block_name"],
        "reps_per_mode": blk["reps_per_mode"],
        "host_start": blk["host_start"],
        "host_end": blk["host_end"],
        "counts": blk["counts"],
        "all_accuracy_matched_serial": blk["all_accuracy_matched_serial"],
        "all_accuracy_matched_overlap": blk["all_accuracy_matched_overlap"],
        "p02_missing_dense_coefficient_cells": blk["p02_missing_dense_coefficient_cells"],
        "admissible_serial_cells": blk["admissible_serial_cells"],
        "admissible_overlap_forced_cost_only_cells": blk["admissible_overlap_forced_cost_only_cells"],
        "admissible_overlap_cells": blk["admissible_overlap_cells"],
        "admissible_any_cells": blk["admissible_any_cells"],
        "causal_loco_95": blk["causal_loco_95"],
        "block_raw_path": blk["block_raw_path"],
        "block_raw_sha256": blk["block_raw_sha256"],
        "cells": {
            c["cell_id"]: {
                "cal_case": c["cal_case"],
                "dim": c["dim"],
                "tau": c["tau"],
                "route": c["route"],
                "rtol": c["rtol"],
                "atol": c["atol"],
                "x": c["x"],
                "accuracy_matched_serial": c["accuracy_matched_serial"],
                "accuracy_matched_serial_counts": c["accuracy_matched_serial_counts"],
                "accuracy_matched_overlap": c["accuracy_matched_overlap"],
                "accuracy_matched_overlap_counts": c["accuracy_matched_overlap_counts"],
                "margin": c["margin"],
                "verdict": c["verdict"],
                "shadow_binding": {
                    m: {
                        "reps_total": c["modes"][m]["shadow_binding"]["reps_total"],
                        "reps_bound_exact": c["modes"][m]["shadow_binding"]["reps_bound_exact"],
                        "all_reps_bound": c["modes"][m]["shadow_binding"]["all_reps_bound"],
                        "ledger_sha256s": [s["ledger_sha256"] for s in c["modes"][m]["shadow_audits"]],
                        "step_fingerprints": [s["step_fingerprint"] for s in c["modes"][m]["shadow_audits"]],
                        "p02_strict_passed": all(s["p02_strict_passed"] for s in c["modes"][m]["shadow_audits"]),
                        "p02_only_missing_dense_coefficients": any(
                            s["p02_only_missing_dense_coefficients"] for s in c["modes"][m]["shadow_audits"]
                        ),
                        "p02_error_codes": sorted(
                            {code for s in c["modes"][m]["shadow_audits"] for code in s["p02_error_codes"]}
                        ),
                    }
                    for m in MODES
                },
                "runs_summary": {
                    m: [_compact_run(r) for r in c["modes"][m]["runs"]]
                    for m in MODES
                },
            }
            for c in blk["cells"]
        },
    }


def determine_p08_status(
    *,
    cal_block: dict[str, Any],
    holdout_block: dict[str, Any],
    p02_loco_cal: dict[str, Any],
    p02_loco_holdout: dict[str, Any],
    admissible_any_both: list[str],
    expected_reps: int,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    expected_timed = 12 * len(MODES) * expected_reps
    for name, blk in (("cal_block", cal_block), ("holdout_block", holdout_block)):
        if blk["counts"]["timed_runs"] != expected_timed:
            reasons.append(f"{name}:missing_timed_runs:{blk['counts']['timed_runs']}/{expected_timed}")
        if blk["counts"]["total_false_acceptances"] != 0:
            reasons.append(f"{name}:false_acceptances:{blk['counts']['total_false_acceptances']}")
    if cal_block.get("v_abstain_block") is None or cal_block["v_abstain_block"]["runs_total"] != 12 * expected_reps:
        reasons.append("v_abstain_block:incomplete")
    elif not cal_block["v_abstain_block"]["zero_gpu_all"]:
        reasons.append("v_abstain_block:zero_gpu_or_parity_violation")
    if holdout_block.get("natural_selection_holdout") is None or holdout_block["natural_selection_holdout"]["total_cells"] != 12:
        reasons.append("natural_selection_holdout:incomplete")
    if not p02_loco_cal.get("passed"):
        reasons.append(f"p02_loco_cal_failed:{[e['code'] for e in p02_loco_cal.get('errors', [])]}")
    if not p02_loco_holdout.get("passed"):
        reasons.append(f"p02_loco_holdout_failed:{[e['code'] for e in p02_loco_holdout.get('errors', [])]}")
    if reasons:
        return "blocked", reasons
    if len(admissible_any_both) >= 1:
        return "achieved", []
    return "refuted_within_scope", ["zero_cells_passed_both_cal_and_holdout_under_08_rule"]


def _zero_init_summary(cal_block: dict[str, Any], holdout_block: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "diagnostic_only": True,
        "counts_as_pass": False,
        "formula": "zero_init_headroom_us = (4 * min(A_ns) - 5 * max(T_serial_ns - load_ns - ws_ns)) / 5000.0",
    }
    for name, blk in (("cal_block", cal_block), ("holdout_block", holdout_block)):
        vals = [c["margin"]["zero_init_headroom_us"] for c in blk["cells"]]
        pos_cells = sorted(c["cell_id"] for c in blk["cells"] if c["margin"]["zero_init_headroom_us"] > 0.0)
        out[name] = {
            "min_us": min(vals),
            "median_us": statistics.median(vals),
            "max_us": max(vals),
            "positive_count": len(pos_cells),
            "total_cells": len(vals),
            "positive_cells": pos_cells,
        }
    return out


def _finalize_summary(
    *,
    out_dir: Path,
    summary_path: Path,
    preflight: dict[str, Any],
    cal_block: dict[str, Any],
    holdout_block: dict[str, Any],
    freeze_manifest_path: Path,
    freeze_manifest_sha256: str,
    inter_block_sleep_s: float,
    reps: int,
) -> dict[str, Any]:
    frozen_folds = cal_block["causal_loco_95"]["frozen_folds"]
    cal_sha = cal_block["causal_loco_95"]["calibration_sha256"]
    cal_rows = cal_block["observation_rows"]
    hold_rows = holdout_block["observation_rows"]

    p02_loco_cal = p02.verify_loco_design(
        cal_rows,
        frozen_folds=frozen_folds,
        calibration_sha256=cal_sha,
        fit_source="calibration",
        expected_cell_count=12,
        claimed_evaluated_cells=cal_block["causal_loco_95"]["evaluated_cells"],
        claimed_abstained_cells=cal_block["causal_loco_95"]["abstained_cells"],
        require_pi95_recomputation=True,
    )
    p02_loco_holdout = p02.verify_loco_design(
        hold_rows,
        frozen_folds=frozen_folds,
        calibration_sha256=cal_sha,
        calibration_rows=cal_rows,
        fit_source="calibration_frozen",
        expected_cell_count=12,
        claimed_evaluated_cells=holdout_block["causal_loco_95"]["evaluated_cells"],
        claimed_abstained_cells=holdout_block["causal_loco_95"]["abstained_cells"],
        require_pi95_recomputation=True,
    )

    adm_serial_both = sorted(
        set(cal_block["admissible_serial_cells"]) & set(holdout_block["admissible_serial_cells"])
    )
    adm_overlap_forced_both = sorted(
        set(cal_block["admissible_overlap_forced_cost_only_cells"])
        & set(holdout_block["admissible_overlap_forced_cost_only_cells"])
    )
    adm_overlap_both = sorted(
        set(cal_block["admissible_overlap_cells"]) & set(holdout_block["admissible_overlap_cells"])
    )
    adm_any_both = sorted(set(adm_serial_both) | set(adm_overlap_both))

    status, status_reasons = determine_p08_status(
        cal_block=cal_block,
        holdout_block=holdout_block,
        p02_loco_cal=p02_loco_cal,
        p02_loco_holdout=p02_loco_holdout,
        admissible_any_both=adm_any_both,
        expected_reps=reps,
    )

    # Post-flight binary/ref drift check
    post = _verify_preflight(
        Path(preflight["binary_path"]),
        Path(preflight["cuda_lib_path"]),
        Path(preflight["config_path"]),
    )
    if post["binary_sha256"] != preflight["binary_sha256"] or post["cuda_lib_sha256"] != preflight["cuda_lib_sha256"]:
        raise RuntimeError("binary or cuda lib changed during P08 execution")

    result = {
        "plan_id": "MOSAIC-RECOVERY-20270101",
        "id": "P08",
        "title": "교정과 시간 보류에서 비용 판정",
        "status": status,
        "status_reasons": status_reasons,
        "decision_scope": "HOLD (no release/launch authority; NODE_CLOSEOUT.json deferred to parent independent review)",
        "cost_margin": COST_MARGIN,
        "serial_comp_definition": "I_hi + G_hi + max(teardown_ns + max(0, total_ns - (init_ns + gpu_suffix_ns + teardown_ns)))",
        "temporal_separation_label": "short_window_temporal_holdout",
        "temporal_separation_note": (
            f"Block 2 began {inter_block_sleep_s:.1f}s after Block 1 freeze manifest was hashed to disk; "
            "NOT a multi-hour or multi-day temporal holdout."
        ),
        "inter_block_sleep_s": inter_block_sleep_s,
        "uses_post_hoc_accepted_steps": False,
        "confirmation_cells_touched": False,
        "confirmation_processes_launched": 0,
        "blocks_p09_p10": status != "achieved",
        "release_eligible": False,
        "release_authority": False,
        "launch_authority": False,
        "source_commit": preflight["source_commit"],
        "source_tree": preflight["source_tree"],
        "branch": preflight["branch"],
        "parent_receipts": preflight["parent_receipts"],
        "binaries_sha256": {
            preflight["binary_path"]: preflight["binary_sha256"],
            preflight["cuda_lib_path"]: preflight["cuda_lib_sha256"],
        },
        "config_path": preflight["config_path"],
        "config_sha256": preflight["config_sha256"],
        "cal_ref_sha256": preflight["cal_ref_sha256"],
        "confirm_ref_sha256_disjoint_overlap": preflight["confirm_ref_sha256_disjoint_overlap"],
        "legacy_s06_cost_sha256": preflight["legacy_s06_cost_sha256"],
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy_version,
            "cpu_count": os.cpu_count(),
            "threads": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        },
        "freeze_manifest_path": str(freeze_manifest_path),
        "freeze_manifest_sha256": freeze_manifest_sha256,
        "calibration_folds_sha256": cal_sha,
        "raw_out_dir": str(out_dir),
        "counts": {
            "cal_timed_runs": cal_block["counts"]["timed_runs"],
            "cal_timed_bound_exact": cal_block["counts"]["timed_runs_bound_exact"],
            "cal_shadow_runs": cal_block["counts"]["shadow_runs"],
            "cal_audited_steps": cal_block["counts"]["total_audited_steps"],
            "cal_false_acceptances": cal_block["counts"]["total_false_acceptances"],
            "v_abstain_runs": cal_block["v_abstain_block"]["runs_total"],
            "holdout_timed_runs": holdout_block["counts"]["timed_runs"],
            "holdout_timed_bound_exact": holdout_block["counts"]["timed_runs_bound_exact"],
            "holdout_shadow_runs": holdout_block["counts"]["shadow_runs"],
            "holdout_audited_steps": holdout_block["counts"]["total_audited_steps"],
            "holdout_false_acceptances": holdout_block["counts"]["total_false_acceptances"],
            "natural_selection_holdout_runs": holdout_block["natural_selection_holdout"]["total_cells"],
            "total_timed_runs": cal_block["counts"]["timed_runs"] + holdout_block["counts"]["timed_runs"],
            "total_timed_bound_exact": (
                cal_block["counts"]["timed_runs_bound_exact"] + holdout_block["counts"]["timed_runs_bound_exact"]
            ),
            "total_shadow_runs": cal_block["counts"]["shadow_runs"] + holdout_block["counts"]["shadow_runs"],
            "total_audited_steps": (
                cal_block["counts"]["total_audited_steps"] + holdout_block["counts"]["total_audited_steps"]
            ),
            "total_false_acceptances": (
                cal_block["counts"]["total_false_acceptances"] + holdout_block["counts"]["total_false_acceptances"]
            ),
        },
        "admissible_serial_cal_block": cal_block["admissible_serial_cells"],
        "admissible_overlap_cal_block": cal_block["admissible_overlap_cells"],
        "admissible_any_cal_block": cal_block["admissible_any_cells"],
        "admissible_serial_holdout_block": holdout_block["admissible_serial_cells"],
        "admissible_overlap_holdout_block": holdout_block["admissible_overlap_cells"],
        "admissible_any_holdout_block": holdout_block["admissible_any_cells"],
        "admissible_serial_both": adm_serial_both,
        "admissible_overlap_both": adm_overlap_both,
        "admissible_any_both": adm_any_both,
        "forced_cost_only_pass_summary": {
            "note": "Forced-mode cost checks ignoring unforced natural-handoff requirement; NEVER counts as overlap pass without natural_handoffs > 0.",
            "cal_serial_direct_pass": sorted(c["cell_id"] for c in cal_block["cells"] if c["margin"]["serial_pass_08"]),
            "cal_overlap_forced_direct_pass": sorted(
                c["cell_id"] for c in cal_block["cells"] if c["margin"]["overlap_forced_cost_pass_08"]
            ),
            "cal_overlap_forced_loco_and_direct_pass": cal_block["admissible_overlap_forced_cost_only_cells"],
            "holdout_serial_direct_pass": sorted(
                c["cell_id"] for c in holdout_block["cells"] if c["margin"]["serial_pass_08"]
            ),
            "holdout_overlap_forced_direct_pass": sorted(
                c["cell_id"] for c in holdout_block["cells"] if c["margin"]["overlap_forced_cost_pass_08"]
            ),
            "holdout_overlap_forced_loco_and_direct_pass": holdout_block["admissible_overlap_forced_cost_only_cells"],
            "both_overlap_forced_loco_and_direct_pass": adm_overlap_forced_both,
        },
        "zero_init_headroom_diagnostics": _zero_init_summary(cal_block, holdout_block),
        "loco_coverage_and_abstention": {
            "cal_block": {
                "evaluated_cells": cal_block["causal_loco_95"]["evaluated_cells"],
                "abstained_cells": cal_block["causal_loco_95"]["abstained_cells"],
                "per_mode_coverage": cal_block["causal_loco_95"]["per_mode_coverage"],
                "observations_covered": cal_block["causal_loco_95"]["observations_covered"],
                "observations_total": cal_block["causal_loco_95"]["observations_total"],
                "abstentions": cal_block["causal_loco_95"]["abstentions"],
            },
            "holdout_block": {
                "evaluated_cells": holdout_block["causal_loco_95"]["evaluated_cells"],
                "abstained_cells": holdout_block["causal_loco_95"]["abstained_cells"],
                "per_mode_coverage": holdout_block["causal_loco_95"]["per_mode_coverage"],
                "observations_covered": holdout_block["causal_loco_95"]["observations_covered"],
                "observations_total": holdout_block["causal_loco_95"]["observations_total"],
                "abstentions": holdout_block["causal_loco_95"]["abstentions"],
            },
        },
        "p02_replay": {
            "loco_cal": p02_loco_cal,
            "loco_holdout": p02_loco_holdout,
            "cal_missing_dense_coefficient_cells": cal_block["p02_missing_dense_coefficient_cells"],
            "holdout_missing_dense_coefficient_cells": holdout_block["p02_missing_dense_coefficient_cells"],
            "dense_schema_note": (
                "ERK2D unclipped dense shadow ledgers (cal-2 DOPRI5_DENSE, cal-3 TSIT5_DENSE) omit inline "
                "dense stages in step_audit_jsonl.hpp, so P02 reports missing_dense_coefficients on interior "
                "points while still verifying step_fingerprint, step_id ordering, continuity, binary bytes, "
                "and false_acceptances=0 alongside full step_oracle replay."
            ),
        },
        "v_abstain_block": cal_block["v_abstain_block"],
        "natural_selection_holdout": holdout_block["natural_selection_holdout"],
        "cal_block": _compact_block(cal_block),
        "holdout_block": _compact_block(holdout_block),
    }
    if summary_path.exists():
        raise FileExistsError(f"refused overwriting existing summary: {summary_path}")
    _write_new_json(summary_path, result)
    return result


def run_p08(args: argparse.Namespace) -> dict[str, Any]:
    if not _uint(args.reps) or args.reps < 3:
        raise ValueError("--reps must be >= 3")
    if not math.isfinite(args.sleep_s) or args.sleep_s < 0.0:
        raise ValueError("--sleep-s must be finite >= 0")

    preflight = _verify_preflight(args.binary, args.cuda_lib, args.config)
    specs = _load_cell_specs(args.config)

    if args.phase in ("all", "calibrate"):
        _guard_raw_dir(args.out_dir, allow_existing=False)
        args.out_dir.mkdir(parents=True, exist_ok=False)
        cal_block = _run_block(
            "cal_block",
            specs,
            preflight,
            reps=args.reps,
            out_dir=args.out_dir,
            run_v_abstain=True,
        )
        mpath, msha = write_freeze_manifest(args.out_dir, preflight, cal_block)
        if args.phase == "calibrate":
            return {"phase": "calibrate", "freeze_manifest_path": str(mpath), "freeze_manifest_sha256": msha}
        if args.sleep_s > 0.0:
            time.sleep(args.sleep_s)
    else:
        _guard_raw_dir(args.out_dir, allow_existing=True)

    # ALWAYS verify freeze_manifest.json SHA-256 from disk BEFORE starting Block 2!
    manifest, msha = verify_freeze_manifest(args.out_dir, preflight)
    mpath = args.out_dir / "freeze_manifest.json"
    cal_block = _strict_load_json(args.out_dir / "cal_block/block_raw.json")
    cal_block["block_raw_path"] = str(args.out_dir / "cal_block/block_raw.json")
    cal_block["block_raw_sha256"] = manifest["cal_block_raw_sha256"]

    holdout_block = _run_block(
        "holdout_block",
        specs,
        preflight,
        reps=args.reps,
        out_dir=args.out_dir,
        frozen_folds=manifest["frozen_folds"],
        calibration_sha256=manifest["calibration_folds_sha256"],
        run_natural_holdout=True,
    )
    return _finalize_summary(
        out_dir=args.out_dir,
        summary_path=args.summary,
        preflight=preflight,
        cal_block=cal_block,
        holdout_block=holdout_block,
        freeze_manifest_path=mpath,
        freeze_manifest_sha256=msha,
        inter_block_sleep_s=args.sleep_s,
        reps=args.reps,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    p.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    p.add_argument("--cuda-lib", type=Path, default=DEFAULT_CUDA_LIB)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--sleep-s", type=float, default=DEFAULT_INTER_BLOCK_SLEEP_S)
    p.add_argument("--phase", choices=("all", "calibrate", "holdout"), default="all")
    args = p.parse_args()
    res = run_p08(args)
    if args.phase == "calibrate":
        print(json.dumps(res, indent=2))
    else:
        print(json.dumps({
            "id": res["id"],
            "status": res["status"],
            "admissible_any_cal_block": res["admissible_any_cal_block"],
            "admissible_any_holdout_block": res["admissible_any_holdout_block"],
            "admissible_any_both": res["admissible_any_both"],
            "natural_gpu_count": res["natural_selection_holdout"]["gpu_count"],
            "confirmation_processes_launched": res["confirmation_processes_launched"],
            "freeze_manifest_sha256": res["freeze_manifest_sha256"],
        }, indent=2))


if __name__ == "__main__":
    main()
