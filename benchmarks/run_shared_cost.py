"""MOSAIC-SHARED-20261230 S06 shared-host calibration & holdout cost runner.

Strictly disjoint from confirmation grids (`build-verify/references`) and frozen
`Q-N06` artifacts. Uses strictly causal pre-decision covariates (NEVER post-hoc
`accepted_steps`) for leave-one-cell-out (LOCO) 95% Student prediction intervals
under the frozen 0.8 cost margin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import recovery_loco
from benchmarks import replay_shared_cost as replay_mod
from benchmarks.recovery_loco import T_SPANS, causal_work_covariate
from benchmarks import step_oracle as oracle
from benchmarks.calibrate_v10q_cost import CAL_SPECS, COST_MARGIN, TARGETS
from benchmarks.qualification import errors, matching
from benchmarks.run_v10q_campaign import _oracle_callables

ROOT = Path(__file__).resolve().parents[1]
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
Q_DIR = ROOT / "research/mosaic_v10q_qualification"
DEFAULT_S04_CONFIG = Q_DIR / "N06/COST_DIAGNOSTIC_CONTENDED.json"
DEFAULT_BINARY = ROOT / "build-cuda-verify/mosaic_cohort_cowork_v10p"
DEFAULT_CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
MODES = ("cpu-abstain", "serial-gpu", "overlap-cowork")
Q_CONFIG_SHA256 = "04bfb251e8cf5884e01d06939fd747bf7aecb5f9a0954eab93ef80369679efae"
MAX_CELL_SECONDS = 120.0


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_q_checksums() -> dict[str, Any]:
    checked = 0
    for idx in range(1, 11):
        sf = Q_DIR / f"N{idx:02d}/SHA256SUMS"
        for line in sf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, rel = line.split("  ", 1)
            target = (sf.parent / rel) if not (ROOT / rel).is_file() else (ROOT / rel)
            if not target.is_file() or _sha256_file(target) != digest:
                raise RuntimeError(f"Q checksum drift detected: {sf}:{rel}")
            checked += 1
    if checked != 105:
        raise RuntimeError(f"unexpected frozen Q manifest size: {checked}")
    return {"checked": checked, "ok": True}


def _guard_output_paths(out_json: Path, raw_dir: Path) -> None:
    out_r = out_json.resolve()
    raw_r = raw_dir.resolve()
    for base in (ROOT / "research", ROOT / "docs", ROOT / ".git", ROOT / "build-verify/references"):
        if out_r.is_relative_to(base.resolve()):
            raise ValueError(f"--out refused in frozen archive: {out_r}")
        if raw_r.is_relative_to(base.resolve()):
            raise ValueError(f"--raw-dir refused inside repo archive: {raw_r}")
    for p in (out_json, raw_dir):
        if p.exists() or p.is_symlink():
            raise FileExistsError(f"choose a new output location: {p}")


def _write_new(path, data):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data)


def _inputs(args):
    if _sha256_file(args.config) != Q_CONFIG_SHA256:
        raise ValueError("S06 requires the frozen Q configuration")
    archived = json.loads(args.config.read_text(encoding="utf-8"))["disjointness"]
    refs = {name: _sha256_file(CAL_REF_DIR / name) for name in archived["cal_ref_sha256"]}
    if refs != archived["cal_ref_sha256"] or len(refs) != 8:
        raise ValueError("calibration reference drift")
    return {"binary": _sha256_file(args.binary), "library": _sha256_file(args.cuda_lib),
            "config": Q_CONFIG_SHA256, "cal_ref_sha256": refs,
            "disjointness_source": "frozen Q, confirmation arrays not reopened"}


def _agg_host_snapshot() -> dict[str, Any]:
    snap: dict[str, Any] = {"host": "shared", "load1": os.getloadavg()[0], "utc_ns": time.time_ns(), "gpu": None}
    if shutil.which("nvidia-smi"):
        try:
            p = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=True,
            )
            snap["gpu"] = [list(map(int, l.split(","))) for l in p.stdout.splitlines() if l.strip()]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return snap


def _uint(value):
    return type(value) is int and 0 <= value < 2**64


def _ns_from_meta(meta: dict[str, Any], key: str) -> int:
    if key == "total_ns":
        sec = meta["seconds"]
        if type(sec) not in (int, float) or not 0 < sec <= MAX_CELL_SECONDS or round(sec, 9) != sec:
            raise ValueError(f"invalid seconds: {sec}")
        return round(sec * 1e9)
    val = meta.get(key)
    if not _uint(val):
        raise ValueError(f"invalid integer ns field {key}: {val!r}")
    return val


def _path_valid(r, mode):
    try:
        return _check_path(r, mode)
    except (KeyError, ValueError, TypeError, OverflowError):
        return False


def _check_path(r, mode):
    """Validate the route, including absence of injections, before cost use."""
    zero = ("fallback_triggered", "fallback_reason", "cpu_fallback_steps",
            "cpu_fallback_rejected_steps", "gpu_error_fallbacks", "test_init_delay_us",
            "test_cpu_step_delay_us", "test_inject_gpu_suffix_fail")
    if any(not _uint(r.get(k)) or r[k] != 0 for k in zero):
        return False
    counted = ("launch_count", "h2d_count", "d2h_count", "cpu_prefix_steps",
               "gpu_suffix_steps", "handoff_output_idx", "grid_blocks", "cooperative_launch")
    if any(not _uint(r.get(k)) for k in counted):
        return False
    if any(k in r and (not _uint(r[k]) or r[k]) for k in ("discarded_gpu_steps", "fallbacks")):
        return False
    c = r["counters"]
    if not all(_uint(c[k]) for k in ("accepted_steps", "rejected_steps", "fallbacks",
                "hot_loop_heap_allocs", "fd_rhs_evals", "cuda_kernel_launches",
                "cuda_h2d_bytes", "cuda_d2h_bytes", "rhs_evals", "jacobian_evals", "linear_factorizations",
                "linear_solves")):
        return False
    n = c["accepted_steps"]
    if (not n or not c["rhs_evals"] or c["fallbacks"] or c["hot_loop_heap_allocs"]
            or c["fd_rhs_evals"] or (not _uint(r.get("accepted_steps", n)))
            or r.get("accepted_steps", n) != n):
        return False
    err = r["max_backward_error"]
    if not (r["success"] is True and _uint(r["status"]) and r["status"] == 0 and
            r["error"] == "" and r["is_cal_case"] is True and _uint(r["outputs"]) and r["outputs"] == 101 and
            type(err) in (int, float) and 0 <= err <= 1e-11):
        return False
    gpu = mode != "cpu-abstain"
    overlap = mode == "overlap-cowork"
    if (r["gpu"] is not gpu or r["companion_loaded"] is not gpu or
            r["handoff_occurred"] is not overlap or
            r["cold_mode"] != (mode if gpu else "gate") or
            r["enabled_flags"] != ("BA" if gpu else "B") or
            r["gate_decision"] != ("OverlapCowork" if overlap else
                                  "FastCudaDeviceResident" if gpu else "CpuOnly")):
        return False
    if (any(r[k] != int(gpu) for k in ("launch_count", "h2d_count", "d2h_count"))
            or c["cuda_kernel_launches"] != int(gpu)
            or any((c[k] > 0) != gpu for k in ("cuda_h2d_bytes", "cuda_d2h_bytes"))
            or (r["grid_blocks"] > 0) != gpu
            or r["cooperative_launch"] != int(r["grid_blocks"] > 1)):
        return False
    load, ws, body, td, prefix, thread = (
        _ns_from_meta(r, k) for k in ("companion_load_ns", "workspace_create_ns",
                                     "gpu_suffix_ns", "teardown_ns", "cpu_prefix_ns",
                                     "init_thread_total_ns"))
    if any((x > 0) != gpu for x in (load, ws, body, td)):
        return False
    if (r["cpu_prefix_steps"] > 0) != overlap or (r["gpu_suffix_steps"] > 0) != gpu:
        return False
    if gpu and r["cpu_prefix_steps"] + r["gpu_suffix_steps"] != n:
        return False
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 or
           (x > 0) != overlap for x in (r["handoff_t"], r["handoff_h_proposed"])):
        return False
    if overlap:
        if not (0 < r["handoff_output_idx"] < 101 and prefix > 0 and thread >= load + ws):
            return False
    elif prefix or thread or r["handoff_output_idx"]:
        return False
    return max(prefix, thread, load + ws) + body + td <= _ns_from_meta(r, "total_ns")


def _family(spec, mode):
    i = spec["cal_case"]
    if mode == "cpu-abstain":
        return "cpu"
    if i < 2:
        return "brusselator_1d_rodas5p_pcr" + ("_overlap" if mode == "overlap-cowork" else "")
    model = "gray_scott_2d" if i == 2 else "allen_cahn_2d"
    if mode == "overlap-cowork":
        return model + "_overlap"
    return model + "_" + spec["route"].split("_")[0].lower() + "_halo"


def _identity(r):
    # Times and the extra audit copy are not integration work.
    fields = ("traj_sha256", "route", "cold_mode", "gpu", "kernel_family", "handoff_occurred",
              "handoff_output_idx", "handoff_t", "handoff_h_proposed", "cpu_prefix_steps",
              "gpu_suffix_steps", "max_backward_error", "grid_blocks", "cooperative_launch")
    counts = ("accepted_steps", "rejected_steps", "linear_factorizations", "linear_solves",
              "rhs_evals", "jacobian_evals", "fd_rhs_evals")
    return {k: r[k] for k in fields} | {k: r["counters"][k] for k in counts}


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(
        char in "0123456789abcdef" for char in value)


def _bound(c, mode):
    rr = c["modes"][mode]
    audit = rr["audit"]
    if (audit["plain_audit_same_path"] is not True or
            not _digest(audit.get("ledger_sha256")) or
            not _digest(audit["identity"].get("traj_sha256")) or
            not _uint(audit["false_acceptances"]) or audit["false_acceptances"] != 0 or
            not _uint(audit["audited_steps"]) or not audit["audited_steps"]):
        return False
    runs = rr["runs"]
    return (len(runs) >= 3 and all(
        r["rep"] == j and _uint(r["rep"]) and _path_valid(r, mode)
        and r["route"] == c["route"] and r["kernel_family"] == _family(c, mode)
        and _identity(r) == audit["identity"] and r["counters"]["accepted_steps"] == audit["audited_steps"]
        for j, r in enumerate(runs)))


def _matched(c, mode):
    gap = c["disagreement_l2_wrms"]
    if len(gap) != 2:
        return False
    for a in c["modes"]["cpu-abstain"]["runs"]:
        for b in c["modes"][mode]["runs"]:
            xs, ys = a["errors_l2_wrms"], b["errors_l2_wrms"]
            if (len(xs) != 2 or len(ys) != 2 or
                    not all(matching(c["tau"], *triple) for triple in zip(xs, ys, gap, strict=True))):
                return False
    return True


def _cell_observation(c):
    modes = c["modes"]
    margin = evaluate_cell_margin(*(modes[k]["runs"] for k in MODES))
    cpu = margin["cpu_baseline_valid"] and _bound(c, "cpu-abstain")
    serial = cpu and _bound(c, "serial-gpu") and _matched(c, "serial-gpu")
    overlap = cpu and _bound(c, "overlap-cowork") and _matched(c, "overlap-cowork")
    return dict(c, x=causal_work_covariate(c["dim"], T_SPANS[c["cal_case"]], c["tau"]),
                targets={"cpu": margin["cpu_lo_ms"] if cpu else None,
                         "serial_wall": margin["serial_wall_hi_ms"] if serial else None,
                         "serial_comp": margin["serial_component_sum_hi_ms"] if serial else None,
                         "overlap": margin["overlap_wall_hi_ms"] if overlap else None})


def compute_causal_loco(cells, *, frozen=None, calibration_sha256=None):
    return recovery_loco.evaluate([_cell_observation(c) for c in cells],
                                  frozen=frozen, calibration_sha256=calibration_sha256)


def evaluate_cell_margin(
    cpu_runs: list[dict[str, Any]],
    serial_runs: list[dict[str, Any]],
    overlap_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exact integer-nanosecond evaluation of the frozen 0.8 cost margin."""
    if not cpu_runs or not serial_runs or not overlap_runs:
        raise ValueError("missing mode runs")
    cpu_totals = [_ns_from_meta(r, "total_ns") for r in cpu_runs]
    c_lo = min(cpu_totals)
    budget_ns = (4 * c_lo) // 5  # floor(0.8 * c_lo) for exact check via 5*T <= 4*c_lo

    s_totals = [_ns_from_meta(r, "total_ns") for r in serial_runs]
    s_init = [_ns_from_meta(r, "companion_load_ns") + _ns_from_meta(r, "workspace_create_ns") for r in serial_runs]
    s_load = [_ns_from_meta(r, "companion_load_ns") for r in serial_runs]
    s_ws = [_ns_from_meta(r, "workspace_create_ns") for r in serial_runs]
    s_body = [_ns_from_meta(r, "gpu_suffix_ns") for r in serial_runs]
    s_td = [_ns_from_meta(r, "teardown_ns") for r in serial_runs]
    s_unassigned = [t - (i + b + d) for t, i, b, d in zip(s_totals, s_init, s_body, s_td, strict=True)]

    i_hi, g_hi, d_hi, s_wall_hi = max(s_init), max(s_body), max(s_td), max(s_totals)
    s_comp_sum_hi = i_hi + g_hi + d_hi
    balanced = len(cpu_runs) == len(serial_runs) == len(overlap_runs) >= 3
    cpu_ok = balanced and all(_path_valid(r, "cpu-abstain") for r in cpu_runs)
    s_all_gpu = all(_path_valid(r, "serial-gpu") for r in serial_runs)
    serial_eff_hi = max(s_wall_hi, s_comp_sum_hi)
    serial_pass = bool(cpu_ok and s_all_gpu and (5 * serial_eff_hi <= 4 * c_lo))

    o_totals = [_ns_from_meta(r, "total_ns") for r in overlap_runs]
    o_wall_hi = max(o_totals)
    o_handoffs = sum(_path_valid(r, "overlap-cowork") for r in overlap_runs)
    o_all_natural = (o_handoffs == len(overlap_runs))
    overlap_pass = bool(cpu_ok and o_all_natural and (5 * o_wall_hi <= 4 * c_lo))

    zero_init_res_max = max(t - i for t, i in zip(s_totals, s_init, strict=True))
    zero_init_headroom_us = (4 * c_lo - 5 * zero_init_res_max) / 5000.0
    gpu_to_cpu = g_hi / c_lo if c_lo > 0 else math.inf
    ideal_thr_ms = None
    if 5 * g_hi < 4 * c_lo:
        ideal_thr_ms = (5 * i_hi * (c_lo - g_hi) / (4 * c_lo - 5 * g_hi)) * 1e-6

    return {
        "cpu_baseline_valid": cpu_ok,
        "cpu_lo_ms": c_lo * 1e-6,
        "cpu_hi_ms": max(cpu_totals) * 1e-6,
        "budget_ms": (4 * c_lo) / 5e6,
        "budget_floor_ns": budget_ns,
        "companion_load_hi_ms": max(s_load) * 1e-6,
        "workspace_create_hi_ms": max(s_ws) * 1e-6,
        "init_hi_ms": i_hi * 1e-6,
        "gpu_hi_ms": g_hi * 1e-6,
        "teardown_hi_ms": d_hi * 1e-6,
        "serial_unassigned_hi_ms": max(s_unassigned) * 1e-6,
        "serial_component_sum_hi_ms": s_comp_sum_hi * 1e-6,
        "serial_wall_hi_ms": s_wall_hi * 1e-6,
        "overlap_wall_hi_ms": o_wall_hi * 1e-6,
        "serial_deficit_ms": (serial_eff_hi - 0.8 * c_lo) * 1e-6,
        "overlap_deficit_ms": (o_wall_hi - 0.8 * c_lo) * 1e-6,
        "init_to_budget": (5 * i_hi) / (4 * c_lo),
        "gpu_to_cpu": gpu_to_cpu,
        "zero_init_headroom_us": zero_init_headroom_us,
        "ideal_overlap_cpu_threshold_ms": ideal_thr_ms,
        "serial_all_gpu": s_all_gpu,
        "serial_pass_08": serial_pass,
        "overlap_natural_handoffs": o_handoffs,
        "overlap_total_runs": len(overlap_runs),
        "overlap_all_natural_handoff": o_all_natural,
        "overlap_pass_08": overlap_pass,
        "component_only_false_positive": bool((5 * (g_hi + d_hi) <= 4 * c_lo) and (zero_init_headroom_us < 0.0)),
    }


def _load_cell_specs(config_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    by_id = {c["cell_id"]: c for c in raw["cells"]}
    specs = []
    for sp in CAL_SPECS:
        cid_int = sp["cal_case"]
        for tau in TARGETS:
            cell_id = f"cal-{cid_int}:{tau:.0e}"
            src = by_id[cell_id]
            specs.append({
                "cell_id": cell_id,
                "cal_case": cid_int,
                "model": sp["model"],
                "dim": sp["dim"],
                "kernel_family": sp["kernel_family"],
                "tau": tau,
                "route": src["route"],
                "rtol": src["rtol"],
                "atol": src["atol"],
            })
    return specs


def _run_native_arm(
    binary: Path,
    cuda_lib: Path,
    spec: dict[str, Any],
    mode: str,
    *,
    raw_dir: Path,
    use_ctxc: bool,
    audit_ledger: Path | None = None,
    capture_traj: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    arm = "A" if mode == "cpu-abstain" else "B"
    cmd = [
        str(binary), "--arm", arm, "--phase", "cold",
        "--cal-case", str(spec["cal_case"]),
        "--route", spec["route"],
        "--rtol", repr(spec["rtol"]),
        "--atol", repr(spec["atol"]),
    ]
    if arm == "B":
        cmd += ["--cold-mode", mode]
        if mode in ("serial-gpu", "overlap-cowork"):
            cmd += ["--lib", str(cuda_lib)]
    if audit_ledger is not None:
        cmd += ["--audit-ledger", str(audit_ledger)]
    if not capture_traj:
        cmd += ["--no-stdout-traj"]

    cache_dir = raw_dir / f"jit_cache_{time.monotonic_ns()}"
    cache_dir.mkdir(parents=True, exist_ok=False)
    try:
        env = dict(os.environ, CUDA_CACHE_PATH=str(cache_dir))
        for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            env[k] = "1"
        if use_ctxc:
            vram = 2048 if arm == "B" else 0
            exec_cmd = [
                str(Path.home() / ".local/bin/ctxc"),
                "resource", "run",
                "--cores", "1", "--ram-mib", "2048", "--vram-mib", str(vram), "--wait-s", "90",
                "mosaic-shared-s06", "--", "env", "-C", str(ROOT),
                f"CUDA_CACHE_PATH={cache_dir}",
                "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1", "OMP_NUM_THREADS=1",
                *cmd,
            ]
            cwd = str(Path.home() / "ctxc")
            proc = subprocess.run(exec_cmd, cwd=cwd, capture_output=True, timeout=MAX_CELL_SECONDS, check=False)
        else:
            proc = subprocess.run(cmd, env=env, capture_output=True, timeout=MAX_CELL_SECONDS, check=False)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        raise RuntimeError(f"native arm failed rc={proc.returncode} cell={spec['cell_id']} mode={mode} stderr={stderr_txt}")
    meta = json.loads(stderr_txt, object_pairs_hook=oracle._no_duplicate_keys,
                      parse_constant=oracle._reject_json_constant)
    traj = None
    if capture_traj:
        traj = np.frombuffer(proc.stdout, dtype=np.float64).reshape(101, spec["dim"])
    return meta, traj


def _load_refs(cal_case: int) -> tuple[np.ndarray, list[float]]:
    r = np.load(CAL_REF_DIR / f"cal-{cal_case}-Radau.npy", allow_pickle=False)
    b = np.load(CAL_REF_DIR / f"cal-{cal_case}-BDF.npy", allow_pickle=False)
    return r, errors(b, r)


def _validate_traj(spec, meta, traj):
    n = meta["counters"]["accepted_steps"]
    if (not _uint(n) or not n or traj is None or traj.shape != (101, spec["dim"])
            or not np.isfinite(traj).all() or meta["route"] != spec["route"]
            or oracle.compute_traj_sha256(spec["dim"], 101, n, traj) != meta["traj_sha256"]):
        raise ValueError(f"trajectory or route mismatch in {spec['cell_id']}")


def _audit_one(
    binary: Path,
    cuda_lib: Path,
    spec: dict[str, Any],
    mode: str,
    plain_meta: dict[str, Any],
    plain_traj: np.ndarray,
    ledger_path: Path,
    raw_dir: Path,
    use_ctxc: bool,
) -> dict[str, Any]:
    a_meta, a_traj = _run_native_arm(
        binary, cuda_lib, spec, mode, raw_dir=raw_dir, use_ctxc=use_ctxc,
        audit_ledger=ledger_path, capture_traj=True,
    )
    recs = oracle.load_step_ledger(ledger_path)
    f, jac = _oracle_callables(spec["cal_case"], True)
    cnt = a_meta["counters"]["accepted_steps"]
    res = oracle.replay_step_ledger(
        recs, rhs=f, rodas_W_banded=jac,
        expected_accept_count=cnt, wrms_slack=0.0,
        expected_rtol=spec["rtol"], expected_atol=spec["atol"],
        require_wrms_match=True,
    )
    _validate_traj(spec, a_meta, a_traj)
    if (not recs or len(recs) != cnt or recs[0]["t0"] != 0 or
            not math.isclose(recs[-1]["t1"], T_SPANS[spec["cal_case"]], rel_tol=1e-13)
            or not np.allclose(recs[0]["y0"], a_traj[0], atol=1e-13, rtol=1e-13)
            or not np.allclose(recs[-1]["y1"], a_traj[-1], atol=1e-12, rtol=1e-12)
            or any(r["dim"] != spec["dim"] or r["method"] != spec["route"].split("_")[0]
                   for r in recs)):
        raise RuntimeError("step ledger does not match the trajectory or method")
    j = a_meta["cpu_prefix_steps"]
    same_path = (
        _path_valid(a_meta, mode)
        and a_meta["kernel_family"] == _family(spec, mode)
        and (not a_meta["handoff_occurred"] or
             (0 < j < len(recs) and recs[j]["t0"] == a_meta["handoff_t"]))
        and _identity(a_meta) == _identity(plain_meta)
        and a_traj.tobytes() == plain_traj.tobytes()
    )
    ok = (
        res["passed"] is True
        and res["step_id_set_exact_match"] is True
        and res["step_id_order_exact_match"] is True
        and res["violations_count"] == 0
        and type(res["false_acceptances"]) is int
        and res["false_acceptances"] == 0
        and _uint(res["audited_accept_count"]) and res["audited_accept_count"] == cnt
    )
    if not ok:
        raise RuntimeError(f"step_oracle audit failed cell={spec['cell_id']} mode={mode}: {res}")
    return {
        "audited_steps": int(res["audited_accept_count"]),
        "false_acceptances": 0,
        "ledger_sha256": _sha256_file(ledger_path),
        "plain_audit_same_path": bool(same_path),
        "identity": _identity(a_meta),
        "audit_gpu": bool(a_meta.get("gpu")),
        "audit_handoff_occurred": bool(a_meta.get("handoff_occurred")),
    }


def _run_block(
    block_name: str,
    specs: list[dict[str, Any]],
    binary: Path,
    cuda_lib: Path,
    reps: int,
    raw_dir: Path,
    use_ctxc: bool,
    *,
    frozen=None,
    calibration_sha256=None,
) -> dict[str, Any]:
    if block_name not in ("cal", "holdout") or (block_name == "cal") != (frozen is None):
        raise ValueError("only calibration may fit the cost diagnostics")
    block_dir = raw_dir / block_name
    ledger_dir = block_dir / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=False)
    snap_start = _agg_host_snapshot()
    cell_results: list[dict[str, Any]] = []
    total_audited = 0
    total_fa = 0
    all_matched = True

    for sp in specs:
        ref, dis = _load_refs(sp["cal_case"])
        mode_map: dict[str, Any] = {}
        first_trajs: dict[str, np.ndarray] = {}
        first_metas: dict[str, dict[str, Any]] = {}
        for mode in MODES:
            runs = []
            for rep in range(reps):
                meta, traj = _run_native_arm(
                    binary, cuda_lib, sp, mode, raw_dir=block_dir,
                    use_ctxc=use_ctxc, capture_traj=True,
                )
                _validate_traj(sp, meta, traj)
                if not np.allclose(traj[0], ref[0], rtol=1e-13, atol=1e-13):
                    raise ValueError("initial state differs from calibration reference")
                errs = errors(traj, ref)
                meta["errors_l2_wrms"] = errs
                meta["rep"] = rep
                if rep == 0:
                    first_trajs[mode] = traj
                    first_metas[mode] = meta
                runs.append(dict(meta, accepted_steps=meta["counters"]["accepted_steps"]))
            # Separate shadow audit AFTER timing replicates finish.
            lp = ledger_dir / f"{sp['cell_id'].replace(':', '_')}_{mode}.jsonl"
            if lp.exists() or lp.is_symlink():
                raise FileExistsError(f"refused existing audit ledger: {lp}")
            audit_info = _audit_one(
                binary, cuda_lib, sp, mode, first_metas[mode], first_trajs[mode],
                lp, block_dir, use_ctxc,
            )
            audit_info["matched_repetitions"] = [
                r["rep"] for r in runs if audit_info["plain_audit_same_path"]
                and _path_valid(r, mode) and _identity(r) == audit_info["identity"]
            ]
            audit_info["plain_audit_same_path"] = len(audit_info["matched_repetitions"]) == reps
            total_audited += audit_info["audited_steps"]
            total_fa += audit_info["false_acceptances"]
            mode_map[mode] = {"runs": runs, "audit": audit_info}

        # Strict two-metric matching across ALL cpu x (serial, overlap) triples.
        n_ok = 0
        n_tot = 0
        for ca in mode_map["cpu-abstain"]["runs"]:
            for other in mode_map["serial-gpu"]["runs"] + mode_map["overlap-cowork"]["runs"]:
                n_tot += 1
                if all(matching(sp["tau"], *x) for x in zip(ca["errors_l2_wrms"], other["errors_l2_wrms"], dis, strict=True)):
                    n_ok += 1
        if n_ok != n_tot:
            all_matched = False

        margin = evaluate_cell_margin(
            mode_map["cpu-abstain"]["runs"],
            mode_map["serial-gpu"]["runs"],
            mode_map["overlap-cowork"]["runs"],
        )
        cell_results.append({
            **sp,
            "disagreement_l2_wrms": dis,
            "matched_cross_checks": n_ok,
            "total_cross_checks": n_tot,
            "modes": mode_map,
            "margin": margin,
        })

    loco = compute_causal_loco(cell_results, frozen=frozen, calibration_sha256=calibration_sha256)
    admissible_serial = [
        c["cell_id"] for c in cell_results
        if all_matched and c["margin"]["serial_pass_08"] and loco["cells"][c["cell_id"]]["serial_pi_pass_08"]
    ]
    admissible_overlap = [
        c["cell_id"] for c in cell_results
        if all_matched and c["margin"]["overlap_pass_08"] and loco["cells"][c["cell_id"]]["overlap_pi_pass_08"]
    ]
    snap_end = _agg_host_snapshot()
    return {
        "block_name": block_name,
        "reps_per_mode": reps,
        "host_start": snap_start,
        "host_end": snap_end,
        "all_accuracy_matched": all_matched,
        "total_audited_steps": total_audited,
        "total_false_acceptances": total_fa,
        "cells": cell_results,
        "causal_loco_95": loco,
        "admissible_serial_cells": admissible_serial,
        "admissible_overlap_cells": admissible_overlap,
        "admissible_any_cells": sorted(set(admissible_serial) | set(admissible_overlap)),
    }


def _explore_high_dim_pcr(binary: Path, cuda_lib: Path, use_ctxc: bool, raw_dir: Path | None = None) -> dict[str, Any]:
    """Out-of-grid exploratory probe ONLY; never counts as calibration or confirmation."""
    cmd = [str(binary), "--high-dim-pcr", "--steps", "10", "--repeats", "3", "--h", "1e-3", "--lib", str(cuda_lib)]
    if use_ctxc:
        exec_cmd = [
            str(Path.home() / ".local/bin/ctxc"),
            "resource", "run",
            "--cores", "1", "--ram-mib", "2048", "--vram-mib", "2560", "--wait-s", "90",
            "mosaic-shared-s06", "--", "env", "-C", str(ROOT), *cmd,
        ]
        p = subprocess.run(exec_cmd, cwd=str(Path.home() / "ctxc"), capture_output=True, text=True, timeout=180, check=False)
    else:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    stdout_path = None
    stdout_sha = None
    if raw_dir is not None:
        out_p = raw_dir / "explore_high_dim_pcr.json"
        _write_new(out_p, p.stdout)
        stdout_path = str(out_p)
        stdout_sha = _sha256_file(out_p)
    return {
        "exploratory_out_of_grid_only": True,
        "counts_toward_calibration_or_confirmation": False,
        "returncode": p.returncode,
        "stdout_path": stdout_path,
        "stdout_sha256": stdout_sha,
        "stdout_len": len(p.stdout),
        "stderr": p.stderr.strip()[:2000],
    }


def run_s06(args: argparse.Namespace) -> dict[str, Any]:
    _guard_output_paths(args.out, args.raw_dir)
    q_before = _verify_q_checksums()
    if not _uint(args.reps) or args.reps < 3:
        raise ValueError("at least three replicates required")
    inputs = _inputs(args)
    replay_baseline = replay_mod.review()
    specs = _load_cell_specs(args.config)
    args.raw_dir.mkdir(parents=True, exist_ok=False)

    cal_block = _run_block("cal", specs, args.binary, args.cuda_lib, args.reps, args.raw_dir, args.use_ctxc)
    folds = cal_block["causal_loco_95"]["frozen_folds"]
    fold_file = args.raw_dir / "calibration_folds.json"
    with fold_file.open("xb") as stream:
        stream.write(recovery_loco.freeze_bytes(folds))
    fold_sha = cal_block["causal_loco_95"]["calibration_sha256"]
    if fold_sha != _sha256_file(fold_file):
        raise ValueError("forecast drift before holdout")
    holdout_block = _run_block("holdout", specs, args.binary, args.cuda_lib, args.reps,
                               args.raw_dir, args.use_ctxc, frozen=folds, calibration_sha256=fold_sha)

    both_serial = sorted(set(cal_block["admissible_serial_cells"]) & set(holdout_block["admissible_serial_cells"]))
    both_overlap = sorted(set(cal_block["admissible_overlap_cells"]) & set(holdout_block["admissible_overlap_cells"]))
    both_any = sorted(set(both_serial) | set(both_overlap))

    # Write full raw blocks to HDD, keep compact summary in Git.
    raw_full = args.raw_dir / "s06_blocks_full.json"
    _write_new(raw_full, json.dumps({"cal": cal_block, "holdout": holdout_block}, indent=2, allow_nan=False) + "\n")

    exploration = _explore_high_dim_pcr(args.binary, args.cuda_lib, args.use_ctxc, raw_dir=args.raw_dir) if args.explore_long_horizon else None
    ablations = json.loads(args.ablations_json.read_text(encoding="utf-8")) if args.ablations_json else None
    q_after = _verify_q_checksums()
    if q_before != q_after or inputs != _inputs(args) or fold_sha != _sha256_file(fold_file):
        raise RuntimeError("evidence or binary drift between windows")

    def _compact_block(blk: dict[str, Any]) -> dict[str, Any]:
        return {
            "block_name": blk["block_name"],
            "reps_per_mode": blk["reps_per_mode"],
            "host_start": blk["host_start"],
            "host_end": blk["host_end"],
            "all_accuracy_matched": blk["all_accuracy_matched"],
            "total_audited_steps": blk["total_audited_steps"],
            "total_false_acceptances": blk["total_false_acceptances"],
            "admissible_serial_cells": blk["admissible_serial_cells"],
            "admissible_overlap_cells": blk["admissible_overlap_cells"],
            "admissible_any_cells": blk["admissible_any_cells"],
            "causal_loco_95": blk["causal_loco_95"],
            "cells": {
                c["cell_id"]: {
                    "route": c["route"],
                    "dim": c["dim"],
                    "tau": c["tau"],
                    "rtol": c["rtol"],
                    "atol": c["atol"],
                    "matched_cross_checks": c["matched_cross_checks"],
                    "total_cross_checks": c["total_cross_checks"],
                    "margin": c["margin"],
                    "matched_repetitions": {m: c["modes"][m]["audit"]["matched_repetitions"] for m in MODES},
                    "audit_sha256": {m: c["modes"][m]["audit"]["ledger_sha256"] for m in MODES},
                    "plain_audit_same_path": {m: c["modes"][m]["audit"]["plain_audit_same_path"] for m in MODES},
                }
                for c in blk["cells"]
            },
        }

    outcome = "diagnostic_candidate" if both_any else "no_diagnostic_candidate"
    result = {
        "plan_id": "MOSAIC-SHARED-20261230",
        "node_id": "S06",
        "cost_margin": COST_MARGIN,
        "uses_post_hoc_accepted_steps": False,
        "confirmation_cells_touched": False,
        "binary_path": str(args.binary),
        "binary_sha256": _sha256_file(args.binary),
        "cuda_lib_path": str(args.cuda_lib),
        "cuda_lib_sha256": _sha256_file(args.cuda_lib),
        "input_identity": inputs,
        "calibration_folds_sha256": fold_sha,
        "baseline": "cpu-abstain is the historical label for direct CPU A, not B abstention",
        "diagnostic_only": True, "policy_use": False, "release_eligible": False,
        "q_checksums_before_after": q_after,
        "frozen_q_n06_replay_summary": {
            h: {
                "source": v["source"],
                "sha256": v["sha256"],
                "runs": v["runs"],
                "cold_wall_candidates": v["cold_wall_candidates"],
                "zero_init_serial_candidates": v["zero_init_serial_candidates"],
                "minimum_init_to_budget": v["minimum_init_to_budget"],
                "loco_95": v["loco_95"],
            }
            for h, v in replay_baseline["hosts"].items()
        },
        "ablations": ablations,
        "cal_block": _compact_block(cal_block),
        "holdout_block": _compact_block(holdout_block),
        "admissible_serial_both": both_serial,
        "admissible_overlap_both": both_overlap,
        "admissible_any_both": both_any,
        "raw_full_path": str(raw_full),
        "raw_full_sha256": _sha256_file(raw_full),
        "out_of_grid_exploration": exploration,
        "outcome": outcome,
        "blocks_s07_s09": True,
        "cold_confirmation_processes_to_launch": 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_new(args.out, json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_S04_CONFIG)
    p.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    p.add_argument("--cuda-lib", type=Path, default=DEFAULT_CUDA_LIB)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--use-ctxc", action="store_true")
    p.add_argument("--explore-long-horizon", action="store_true")
    p.add_argument("--ablations-json", type=Path)
    args = p.parse_args()
    if args.reps < 3:
        raise SystemExit("--reps must be >= 3")
    res = run_s06(args)
    print(json.dumps({
        "outcome": res["outcome"],
        "admissible_any_both": res["admissible_any_both"],
        "blocks_s07_s09": res["blocks_s07_s09"],
        "cold_confirmation_processes_to_launch": res["cold_confirmation_processes_to_launch"],
    }))


if __name__ == "__main__":
    main()
