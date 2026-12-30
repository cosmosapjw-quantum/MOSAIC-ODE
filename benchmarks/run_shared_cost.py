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
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from benchmarks import replay_shared_cost as replay_mod
from benchmarks import step_oracle as oracle
from benchmarks.calibrate_v10q_cost import CAL_SPECS, COST_MARGIN, TARGETS, check_disjoint_refs
from benchmarks.qualification import errors, matching
from benchmarks.run_v10q_campaign import _oracle_callables

ROOT = Path(__file__).resolve().parents[1]
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
Q_DIR = ROOT / "research/mosaic_v10q_qualification"
DEFAULT_S04_CONFIG = Q_DIR / "N06/COST_DIAGNOSTIC_CONTENDED.json"
DEFAULT_BINARY = ROOT / "build-cuda-verify/mosaic_cohort_cowork_v10p"
DEFAULT_CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
MODES = ("cpu-abstain", "serial-gpu", "overlap-cowork")
T_SPANS = {0: 10.0, 1: 10.0, 2: 100.0, 3: 10.0}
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
    return {"checked": checked, "ok": True}


def _guard_output_paths(out_json: Path, raw_dir: Path) -> None:
    out_r = out_json.resolve()
    raw_r = raw_dir.resolve()
    if out_r.is_relative_to(Q_DIR.resolve()) or out_r.is_relative_to((ROOT / "docs").resolve()):
        raise ValueError(f"--out refused in frozen archive: {out_r}")
    for base in (ROOT / "research", ROOT / "docs", ROOT / ".git"):
        if raw_r.is_relative_to(base.resolve()):
            raise ValueError(f"--raw-dir refused inside repo archive: {raw_r}")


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


def causal_work_covariate(dim: int, t_span: float, tau: float) -> float:
    """Strictly pre-decision scalar covariate known at t=t0 before solving."""
    if dim <= 0 or not (t_span > 0.0 and math.isfinite(t_span)) or not (tau > 0.0 and math.isfinite(tau)):
        raise ValueError("invalid causal covariate inputs")
    return math.log10(float(dim) * float(t_span)) - math.log10(float(tau))


def _ns_from_meta(meta: dict[str, Any], key: str) -> int:
    val = meta.get(key, 0)
    if key == "total_ns":
        sec = meta["seconds"]
        if not (isinstance(sec, (int, float)) and math.isfinite(sec) and sec > 0.0):
            raise ValueError(f"invalid seconds: {sec}")
        return int(round(float(sec) * 1e9))
    if not (isinstance(val, int) and not isinstance(val, bool) and val >= 0):
        raise ValueError(f"invalid integer ns field {key}: {val!r}")
    return val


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
    s_all_gpu = all(
        r.get("gpu") is True
        and r.get("launch_count", 0) > 0
        and r.get("h2d_count", 0) > 0
        and r.get("d2h_count", 0) > 0
        and not r.get("fallback_triggered")
        and not r.get("gpu_error_fallbacks")
        for r in serial_runs
    )
    serial_eff_hi = max(s_wall_hi, s_comp_sum_hi)
    serial_pass = bool(s_all_gpu and (5 * serial_eff_hi <= 4 * c_lo))

    o_totals = [_ns_from_meta(r, "total_ns") for r in overlap_runs]
    o_wall_hi = max(o_totals)
    o_handoffs = sum(
        1
        for r in overlap_runs
        if r.get("handoff_occurred") is True
        and r.get("gpu") is True
        and r.get("cpu_prefix_steps", 0) > 0
        and r.get("gpu_suffix_steps", 0) > 0
        and r.get("h2d_count", 0) > 0
        and r.get("d2h_count", 0) > 0
        and r.get("launch_count", 0) > 0
        and not r.get("fallback_triggered")
        and not r.get("gpu_error_fallbacks")
        and r.get("test_init_delay_us", 0) == 0
        and r.get("test_cpu_step_delay_us", 0) == 0
    )
    o_all_natural = (o_handoffs == len(overlap_runs))
    overlap_pass = bool(o_all_natural and (5 * o_wall_hi <= 4 * c_lo))

    zero_init_res_max = max(t - i for t, i in zip(s_totals, s_init, strict=True))
    zero_init_headroom_us = (4 * c_lo - 5 * zero_init_res_max) / 5000.0
    gpu_to_cpu = g_hi / c_lo if c_lo > 0 else math.inf
    ideal_thr_ms = None
    if 5 * g_hi < 4 * c_lo:
        ideal_thr_ms = (5 * i_hi * (c_lo - g_hi) / (4 * c_lo - 5 * g_hi)) * 1e-6

    return {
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


def _ols_pi95(xs: list[float], ys: list[float], x_new: float) -> tuple[float, float] | None:
    n = len(xs)
    if n < 3 or len(ys) != n:
        return None
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    ss = sum((x - mx) ** 2 for x in xs)
    if not (ss > 0.0 and math.isfinite(ss)):
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / ss
    intercept = my - slope * mx
    resid_ss = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    sigma = math.sqrt(resid_ss / (n - 2))
    tcrit = float(scipy_stats.t.ppf(0.975, df=n - 2))
    pred = intercept + slope * x_new
    half = tcrit * sigma * math.sqrt(1.0 + 1.0 / n + ((x_new - mx) ** 2) / ss)
    return (pred - half, pred + half)


def compute_causal_loco(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Leave-one-cell-out 95% Student PIs using strictly causal t=0 covariates."""
    out_cells: dict[str, Any] = {}
    serial_pi_pass = 0
    overlap_pi_pass = 0
    total_obs = 0
    covered_obs = 0
    evaluated_cells = 0
    abstained_cells = 0
    per_mode_cov = {k: [0, 0] for k in ("cpu", "serial_wall", "serial_comp", "overlap")}
    abstentions: list[str] = []

    for family in sorted({c["kernel_family"] for c in cells}):
        group = [c for c in cells if c["kernel_family"] == family]
        for held in group:
            cid = held["cell_id"]
            train = [c for c in group if c["cell_id"] != cid]
            # Fail closed if any training cell contains fallback or ineligible serial runs.
            bad_serial_train = any(
                not (
                    r.get("gpu") is True
                    and r.get("launch_count", 0) > 0
                    and r.get("h2d_count", 0) > 0
                    and r.get("d2h_count", 0) > 0
                    and not r.get("fallback_triggered")
                    and not r.get("gpu_error_fallbacks")
                )
                for c in train for r in c["modes"]["serial-gpu"]["runs"]
            )
            bad_overlap_train = any(
                not (
                    r.get("handoff_occurred") is True
                    and r.get("gpu") is True
                    and r.get("cpu_prefix_steps", 0) > 0
                    and r.get("gpu_suffix_steps", 0) > 0
                    and r.get("launch_count", 0) > 0
                    and r.get("h2d_count", 0) > 0
                    and r.get("d2h_count", 0) > 0
                    and not r.get("fallback_triggered")
                    and not r.get("gpu_error_fallbacks")
                    and r.get("test_init_delay_us", 0) == 0
                    and r.get("test_cpu_step_delay_us", 0) == 0
                )
                for c in train for r in c["modes"]["overlap-cowork"]["runs"]
            )
            tx = [causal_work_covariate(c["dim"], T_SPANS[c["cal_case"]], c["tau"]) for c in train for _ in c["modes"]["cpu-abstain"]["runs"]]
            ty_cpu = [r["seconds"] * 1e3 for c in train for r in c["modes"]["cpu-abstain"]["runs"]]
            hx = causal_work_covariate(held["dim"], T_SPANS[held["cal_case"]], held["tau"])

            pi_cpu = _ols_pi95(tx, ty_cpu, hx)
            rec: dict[str, Any] = {
                "x_causal": hx,
                "covariate": "log10(dim * t_span) - log10(tau)",
                "uses_post_hoc_accepted_steps": False,
                "pi_cpu_ms": list(pi_cpu) if pi_cpu else None,
                "serial_pi_pass_08": False,
                "overlap_pi_pass_08": False,
                "serial_abstained_reason": None,
                "overlap_abstained_reason": None,
            }

            if pi_cpu is None or not (pi_cpu[0] > 0.0):
                reason = "non_positive_or_degenerate_cpu_pi_lo"
                rec["serial_abstained_reason"] = reason
                rec["overlap_abstained_reason"] = reason
                abstentions.append(f"{cid}: {reason}")
                abstained_cells += 1
            else:
                evaluated_cells += 1
                # Track CPU coverage
                for r in held["modes"]["cpu-abstain"]["runs"]:
                    total_obs += 1
                    per_mode_cov["cpu"][1] += 1
                    if pi_cpu[0] <= r["seconds"] * 1e3 <= pi_cpu[1]:
                        covered_obs += 1
                        per_mode_cov["cpu"][0] += 1

                if bad_serial_train:
                    rec["serial_abstained_reason"] = "fallback_or_non_gpu_in_serial_training"
                    abstentions.append(f"{cid}:serial fallback_in_train")
                else:
                    tsx = [causal_work_covariate(c["dim"], T_SPANS[c["cal_case"]], c["tau"]) for c in train for _ in c["modes"]["serial-gpu"]["runs"]]
                    ts_wall = [r["seconds"] * 1e3 for c in train for r in c["modes"]["serial-gpu"]["runs"]]
                    ts_comp = [
                        (r["companion_load_ns"] + r["workspace_create_ns"] + r["gpu_suffix_ns"] + r["teardown_ns"]) * 1e-6
                        for c in train for r in c["modes"]["serial-gpu"]["runs"]
                    ]
                    pi_sw = _ols_pi95(tsx, ts_wall, hx)
                    pi_sc = _ols_pi95(tsx, ts_comp, hx)
                    rec["pi_serial_wall_ms"] = list(pi_sw) if pi_sw else None
                    rec["pi_serial_comp_ms"] = list(pi_sc) if pi_sc else None
                    if pi_sw and pi_sc:
                        for r in held["modes"]["serial-gpu"]["runs"]:
                            total_obs += 1
                            per_mode_cov["serial_wall"][1] += 1
                            if pi_sw[0] <= r["seconds"] * 1e3 <= pi_sw[1]:
                                covered_obs += 1
                                per_mode_cov["serial_wall"][0] += 1
                            total_obs += 1
                            per_mode_cov["serial_comp"][1] += 1
                            comp_ms = (r["companion_load_ns"] + r["workspace_create_ns"] + r["gpu_suffix_ns"] + r["teardown_ns"]) * 1e-6
                            if pi_sc[0] <= comp_ms <= pi_sc[1]:
                                covered_obs += 1
                                per_mode_cov["serial_comp"][0] += 1
                        rec["serial_pi_pass_08"] = bool(
                            max(pi_sw[1], pi_sc[1]) <= COST_MARGIN * pi_cpu[0]
                        )
                        if rec["serial_pi_pass_08"]:
                            serial_pi_pass += 1

                if bad_overlap_train:
                    rec["overlap_abstained_reason"] = "non_handoff_or_fallback_in_overlap_training"
                    abstentions.append(f"{cid}:overlap non_handoff_or_fallback_in_train")
                else:
                    tox = [causal_work_covariate(c["dim"], T_SPANS[c["cal_case"]], c["tau"]) for c in train for _ in c["modes"]["overlap-cowork"]["runs"]]
                    to_wall = [r["seconds"] * 1e3 for c in train for r in c["modes"]["overlap-cowork"]["runs"]]
                    pi_ow = _ols_pi95(tox, to_wall, hx)
                    rec["pi_overlap_wall_ms"] = list(pi_ow) if pi_ow else None
                    if pi_ow:
                        for r in held["modes"]["overlap-cowork"]["runs"]:
                            total_obs += 1
                            per_mode_cov["overlap"][1] += 1
                            if pi_ow[0] <= r["seconds"] * 1e3 <= pi_ow[1]:
                                covered_obs += 1
                                per_mode_cov["overlap"][0] += 1
                        rec["overlap_pi_pass_08"] = bool(pi_ow[1] <= COST_MARGIN * pi_cpu[0])
                        if rec["overlap_pi_pass_08"]:
                            overlap_pi_pass += 1
            out_cells[cid] = rec

    return {
        "uses_post_hoc_accepted_steps": False,
        "covariate": "log10(dim * t_span) - log10(tau)",
        "cells": out_cells,
        "evaluated_cells": evaluated_cells,
        "abstained_cells": abstained_cells,
        "per_mode_coverage": {k: {"covered": v[0], "total": v[1]} for k, v in per_mode_cov.items()},
        "serial_pi_pass_count": serial_pi_pass,
        "overlap_pi_pass_count": overlap_pi_pass,
        "observations_covered": covered_obs,
        "observations_total": total_obs,
        "abstentions": abstentions,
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
    cache_dir.mkdir(parents=True, exist_ok=True)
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
    meta = json.loads(stderr_txt)
    traj = None
    if capture_traj:
        traj = np.frombuffer(proc.stdout, dtype=np.float64).reshape(101, spec["dim"])
    return meta, traj


def _load_refs(cal_case: int) -> tuple[np.ndarray, list[float]]:
    r = np.load(CAL_REF_DIR / f"cal-{cal_case}-Radau.npy", allow_pickle=False)
    b = np.load(CAL_REF_DIR / f"cal-{cal_case}-BDF.npy", allow_pickle=False)
    return r, errors(b, r)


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
    same_path = (
        a_meta.get("gpu") == plain_meta.get("gpu")
        and a_meta.get("handoff_occurred") == plain_meta.get("handoff_occurred")
        and a_meta.get("traj_sha256") == plain_meta.get("traj_sha256")
        and a_traj is not None
        and a_traj.tobytes() == plain_traj.tobytes()
    )
    ok = (
        res["passed"] is True
        and res["step_id_set_exact_match"] is True
        and res["step_id_order_exact_match"] is True
        and res["violations_count"] == 0
        and type(res["false_acceptances"]) is int
        and res["false_acceptances"] == 0
        and res["audited_accept_count"] == cnt
    )
    if not ok:
        raise RuntimeError(f"step_oracle audit failed cell={spec['cell_id']} mode={mode}: {res}")
    return {
        "audited_steps": int(res["audited_accept_count"]),
        "false_acceptances": 0,
        "ledger_sha256": _sha256_file(ledger_path),
        "plain_audit_same_path": bool(same_path),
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
) -> dict[str, Any]:
    block_dir = raw_dir / block_name
    ledger_dir = block_dir / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)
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
                assert traj is not None and np.isfinite(traj).all()
                assert oracle.compute_traj_sha256(sp["dim"], 101, meta["counters"]["accepted_steps"], traj) == meta["traj_sha256"]
                errs = errors(traj, ref)
                meta["errors_l2_wrms"] = errs
                meta["rep"] = rep
                if rep == 0:
                    first_trajs[mode] = traj
                    first_metas[mode] = meta
                runs.append({
                    k: meta.get(k)
                    for k in (
                        "rep", "seconds", "route", "cold_mode", "gpu", "handoff_occurred",
                        "companion_load_ns", "workspace_create_ns", "gpu_suffix_ns", "teardown_ns",
                        "cpu_prefix_ns", "cpu_prefix_steps", "gpu_suffix_steps",
                        "h2d_count", "d2h_count", "launch_count", "fallback_triggered",
                        "gpu_error_fallbacks", "test_init_delay_us", "test_cpu_step_delay_us",
                        "test_inject_gpu_suffix_fail", "traj_sha256", "errors_l2_wrms",
                        "kernel_family",
                    )
                } | {"accepted_steps": int(meta["counters"]["accepted_steps"])})
            # Separate shadow audit AFTER timing replicates finish.
            lp = ledger_dir / f"{sp['cell_id'].replace(':', '_')}_{mode}.jsonl"
            audit_info = _audit_one(
                binary, cuda_lib, sp, mode, first_metas[mode], first_trajs[mode],
                lp, block_dir, use_ctxc,
            )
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

    loco = compute_causal_loco(cell_results)
    admissible_serial = [
        c["cell_id"] for c in cell_results
        if c["margin"]["serial_pass_08"] and loco["cells"][c["cell_id"]]["serial_pi_pass_08"]
    ]
    admissible_overlap = [
        c["cell_id"] for c in cell_results
        if c["margin"]["overlap_pass_08"] and loco["cells"][c["cell_id"]]["overlap_pi_pass_08"]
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
        out_p.write_text(p.stdout, encoding="utf-8")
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
    disjoint = check_disjoint_refs()
    replay_baseline = replay_mod.review()
    specs = _load_cell_specs(args.config)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    cal_block = _run_block("cal", specs, args.binary, args.cuda_lib, args.reps, args.raw_dir, args.use_ctxc)
    holdout_block = _run_block("holdout", specs, args.binary, args.cuda_lib, args.reps, args.raw_dir, args.use_ctxc)

    both_serial = sorted(set(cal_block["admissible_serial_cells"]) & set(holdout_block["admissible_serial_cells"]))
    both_overlap = sorted(set(cal_block["admissible_overlap_cells"]) & set(holdout_block["admissible_overlap_cells"]))
    both_any = sorted(set(both_serial) | set(both_overlap))

    # Write full raw blocks to HDD, keep compact summary in Git.
    raw_full = args.raw_dir / "s06_blocks_full.json"
    raw_full.write_text(json.dumps({"cal": cal_block, "holdout": holdout_block}, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    exploration = _explore_high_dim_pcr(args.binary, args.cuda_lib, args.use_ctxc, raw_dir=args.raw_dir) if args.explore_long_horizon else None
    ablations = json.loads(args.ablations_json.read_text(encoding="utf-8")) if args.ablations_json else None
    q_after = _verify_q_checksums()
    assert q_before == q_after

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
                    "audit_sha256": {m: c["modes"][m]["audit"]["ledger_sha256"] for m in MODES},
                    "plain_audit_same_path": {m: c["modes"][m]["audit"]["plain_audit_same_path"] for m in MODES},
                }
                for c in blk["cells"]
            },
        }

    outcome = "achieved" if both_any else "refuted_within_scope"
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
        "disjoint_refs": disjoint,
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
        "blocks_s07_s09": len(both_any) == 0,
        "cold_confirmation_processes_to_launch": 0 if not both_any else 360,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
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
