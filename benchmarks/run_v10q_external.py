"""M10Q-N08 external solver equal-error comparison runner (calibration-grid diagnostic
and dedicated-host EXTERNAL.json path).

Strict invariants:
  - Denominator always includes all 6 comparators x 4 problems x 3 tau = 72 cells,
    classifying each cell as matched / unmatched / failed / unavailable.
  - Speed ratios are published (`speed_ratio != None`) ONLY when BOTH strict §3
    two-metric matching AND dedicated-host 15 AB/BA pairs exist; otherwise `None`.
  - Sets `broad_superiority_claim_prohibited = True` whenever any comparator is
    unavailable or unmatched.
  - Never exposes confirmation grids (`build-verify/references/*.npy`) to routing policy;
    under `shared_host` / unfrozen `N07/POLICY.json`, evaluates strictly on disjoint
    calibration grids (`cal-{0..3}`) and writes `EXTERNAL_DIAGNOSTIC_SHARED_HOST.json`.
"""

from __future__ import annotations

import os

for _thr_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr_var, "1")

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from benchmarks.calibrate_v10q_cost import CAL_SPECS, check_disjoint_refs, check_host
from benchmarks.calibrate_v10r_policy import _error_ok, canonical_policy_sha256
from benchmarks.qualification import errors, matching
from benchmarks.reaction_reference import CASES

ROOT = Path(__file__).resolve().parents[1]
N07_DIR = ROOT / "research/mosaic_v10q_qualification/N07"
N08_DIR = ROOT / "research/mosaic_v10q_qualification/N08"
COHORT_BIN = ROOT / "build-cuda-verify/mosaic_cohort_cowork_v10p"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
CONFIRM_REF_DIR = ROOT / "build-verify/references"
TARGETS = (1e-4, 1e-6, 1e-8)
BOOTSTRAP_SEED = 20261214
BOOTSTRAP_DRAWS = 10000
VALID_COLD_MODES = ("serial-gpu", "overlap-cowork", "cpu-abstain")

COMPARATORS = (
    "scipy_radau",
    "scipy_dop853",
    "sundials_cvode",
    "hairer_radau5",
    "diffsol",
    "vigilode",
)


def probe_comparators() -> dict[str, dict[str, Any]]:
    def _has_module(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False

    return {
        "scipy_radau": {
            "available": True,
            "version": scipy.__version__,
            "license": "BSD-3-Clause",
            "linear_algebra": "dense/sparse SuperLU (scipy.sparse.linalg)",
            "derivative_permission": "finite_diff_with_jac_sparsity",
            "missing_reason": None,
        },
        "scipy_dop853": {
            "available": True,
            "version": scipy.__version__,
            "license": "BSD-3-Clause",
            "linear_algebra": "explicit (none)",
            "derivative_permission": "function_only",
            "missing_reason": None,
        },
        "sundials_cvode": {
            "available": _has_module("sksundae") or _has_module("scikits.odes.sundials.cvode") or shutil.which("sundials-config") is not None,
            "version": None,
            "license": "BSD-3-Clause",
            "linear_algebra": "dense/band/SPGMR/SPBCGS/SPTFQMR",
            "derivative_permission": "provided_or_fd",
            "missing_reason": None if (_has_module("sksundae") or _has_module("scikits.odes.sundials.cvode") or shutil.which("sundials-config") is not None) else "not_installed_no_sundials_config_or_python_bindings",
        },
        "hairer_radau5": {
            "available": _has_module("radau5") or _has_module("assimulo"),
            "version": None,
            "license": "BSD-2-Clause / original academic",
            "linear_algebra": "dense/band LU (Fortran)",
            "derivative_permission": "provided_or_fd",
            "missing_reason": None if (_has_module("radau5") or _has_module("assimulo")) else "not_installed_no_radau5_or_assimulo_package",
        },
        "diffsol": {
            "available": _has_module("diffsol"),
            "version": None,
            "license": "MIT",
            "linear_algebra": "nalgebra/faer/Sundials/CUDA",
            "derivative_permission": "ad_or_provided",
            "missing_reason": None if _has_module("diffsol") else "not_installed_no_diffsol_package_or_crate_built",
        },
        "vigilode": {
            "available": False,
            "version": "local_repo_present_unlinked_not_packaged",
            "license": "internal_research",
            "linear_algebra": "polyalgorithmic Rust/CUDA",
            "derivative_permission": "provided_or_function_only",
            "missing_reason": "local_source_repo_at_/home/cosmosapjw/vigilode_not_built_or_exposed_as_python_wheel_for_v10q",
        },
    }


def _single_thread_env(*, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}"
    if extra:
        env.update(extra)
    return env


def _run_mosaic_cpu_cal(cid: int, route: str, rtol: float, atol: float) -> tuple[float, np.ndarray]:
    cmd = [
        str(COHORT_BIN),
        "--arm", "B",
        "--phase", "cold",
        "--cal-case", str(cid),
        "--route", route,
        "--rtol", f"{rtol:.16g}",
        "--atol", f"{atol:.16g}",
        "--cold-mode", "cpu-abstain",
    ]
    proc = subprocess.run(cmd, capture_output=True, env=_single_thread_env(), timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"mosaic cpu failed cid={cid} route={route}: {proc.stderr.decode('utf-8', 'replace')}")
    meta = json.loads(proc.stderr.decode("utf-8"))
    dim = next(s["dim"] for s in CAL_SPECS if s["cal_case"] == cid)
    traj = np.frombuffer(proc.stdout, dtype=np.float64).reshape(101, dim)
    return float(meta["seconds"]), traj


def _run_mosaic_cold_confirm(
    cid: int, route: str, rtol: float, atol: float, cold_mode: str
) -> tuple[float, np.ndarray, dict[str, Any]]:
    if cold_mode not in VALID_COLD_MODES:
        raise ValueError(f"invalid cold_mode: {cold_mode!r}")
    cache_dir = Path(tempfile.mkdtemp(prefix="v10q_ext_cuda_cache_"))
    try:
        cmd = [
            str(COHORT_BIN),
            "--arm", "B",
            "--phase", "cold",
            "--case", str(cid),
            "--ic-builtin",
            "--route", route,
            "--rtol", f"{rtol:.16g}",
            "--atol", f"{atol:.16g}",
            "--cold-mode", cold_mode,
        ]
        if cold_mode != "cpu-abstain":
            cmd += ["--lib", str(CUDA_LIB)]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            env=_single_thread_env(extra={"CUDA_CACHE_PATH": str(cache_dir)}),
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"mosaic confirm failed cid={cid} route={route} mode={cold_mode}: "
                f"{proc.stderr.decode('utf-8', 'replace')}"
            )
        meta = json.loads(proc.stderr.decode("utf-8"))
        dim = int(CASES[cid][1])
        traj = np.frombuffer(proc.stdout, dtype=np.float64).reshape(101, dim)
        return float(meta["seconds"]), traj, meta
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


_SCIPY_SUBPROC_CODE = """
import json, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from benchmarks.reaction_reference import problem

method, ref_model, dim_s, rtol_s, atol_s = sys.argv[1:6]
dim = int(dim_s)
rtol = float(rtol_s)
atol = float(atol_s)
y0, rhs, pattern, t_grid = problem(ref_model, dim)
kw = {"jac_sparsity": pattern} if method == "Radau" else {}
t0 = time.perf_counter()
sol = solve_ivp(rhs, (0.0, float(t_grid[-1])), y0, method=method, t_eval=t_grid[1:], rtol=rtol, atol=atol, **kw)
elapsed = time.perf_counter() - t0
if not sol.success or sol.y.shape != (dim, 100):
    raise RuntimeError(f"SciPy {method} failed: {sol.message}")
traj = np.vstack((y0, sol.y.T)).astype(np.float64, copy=False)
sys.stderr.write(json.dumps({"seconds": float(elapsed), "nfev": int(sol.nfev)}) + "\\n")
sys.stdout.buffer.write(traj.tobytes())
sys.stdout.buffer.flush()
"""


def _run_scipy_subproc(method: str, model: str, dim: int, rtol: float, atol: float) -> tuple[float, np.ndarray, int]:
    ref_model = model.replace("_1d", "").replace("_2d", "")
    cmd = [sys.executable, "-B", "-c", _SCIPY_SUBPROC_CODE, method, ref_model, str(dim), f"{rtol:.16g}", f"{atol:.16g}"]
    proc = subprocess.run(cmd, capture_output=True, env=_single_thread_env(), timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"SciPy subprocess {method} failed (model={ref_model} dim={dim}): "
            f"{proc.stderr.decode('utf-8', 'replace')}"
        )
    meta = json.loads(proc.stderr.decode("utf-8").strip().splitlines()[-1])
    traj = np.frombuffer(proc.stdout, dtype=np.float64).reshape(101, dim)
    return float(meta["seconds"]), traj, int(meta["nfev"])


def _run_scipy_cal(method: str, model: str, dim: int, rtol: float, atol: float) -> tuple[float, np.ndarray, int]:
    return _run_scipy_subproc(method, model, dim, rtol, atol)


def _validate_policy_dict(
    pol: Any, *, require_cell_routes: bool = False
) -> tuple[bool, str | None]:
    if not isinstance(pol, dict):
        return False, "invalid_policy_json_not_object"
    if canonical_policy_sha256(pol) != pol.get("policy_sha256"):
        return False, "corrupt_N07_POLICY_sha256"
    ac = pol.get("admissible_cells")
    if ac is None or ac == []:
        return False, "policy_has_zero_admissible_cells"
    if not isinstance(ac, list) or not all(isinstance(x, str) and bool(x) for x in ac):
        return False, "invalid_admissible_cells_type"
    if require_cell_routes:
        cr = pol.get("cell_routes")
        expected_keys = {f"{cid}:{tau:.0e}" for cid in range(4) for tau in TARGETS}
        if not isinstance(cr, dict) or not expected_keys <= set(cr.keys()):
            return False, "missing_or_incomplete_cell_routes"
        for k in expected_keys:
            spec = cr.get(k)
            if not isinstance(spec, dict):
                return False, "missing_or_incomplete_cell_routes"
            route = spec.get("route")
            rtol = spec.get("rtol")
            atol = spec.get("atol")
            mode = spec.get("preferred_cold_mode")
            if (
                not (isinstance(route, str) and bool(route))
                or not (type(rtol) in (int, float) and math.isfinite(rtol) and rtol > 0.0)
                or not (type(atol) in (int, float) and math.isfinite(atol) and atol > 0.0)
                or mode not in VALID_COLD_MODES
            ):
                return False, "missing_or_incomplete_cell_routes"
    return True, None


def verify_policy_for_external(
    policy_path: Path, *, require_cell_routes: bool = False
) -> tuple[bool, str | None]:
    if not policy_path.is_file():
        return False, "missing_frozen_N07_POLICY_json"
    try:
        pol = json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unreadable_policy_json:{exc}"
    return _validate_policy_dict(pol, require_cell_routes=require_cell_routes)


def _bootstrap_speed_ratio(log_ratios: list[float]) -> tuple[float, list[float]]:
    arr = np.asarray(log_ratios, dtype=np.float64)
    mean_log = float(np.mean(arr))
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    idx = rng.integers(0, len(arr), size=(BOOTSTRAP_DRAWS, len(arr)))
    draws = np.exp(arr[idx].mean(axis=1))
    lo, hi = np.percentile(draws, [2.5, 97.5], method="linear")
    return float(math.exp(mean_log)), [float(lo), float(hi)]


def run_dedicated_confirmation_external_matrix(
    policy: dict[str, Any],
    host_start: dict[str, Any],
    disjoint_info: dict[str, Any],
    *,
    pairs: int = 15,
    ref_dir: Path = CONFIRM_REF_DIR,
) -> dict[str, Any]:
    pol_ok, pol_reason = _validate_policy_dict(policy, require_cell_routes=True)
    if not pol_ok:
        raise ValueError(f"invalid policy for dedicated external confirmation: {pol_reason}")
    comparators = probe_comparators()
    policy_sha = canonical_policy_sha256(policy)
    rows: list[dict[str, Any]] = []
    for cid, (model, dim) in enumerate(CASES):
        ref = np.load(ref_dir / f"{cid}-Radau.npy", allow_pickle=False)
        bdf = np.load(ref_dir / f"{cid}-BDF.npy", allow_pickle=False)
        dis = errors(bdf, ref)
        for tau in TARGETS:
            spec = policy["cell_routes"][f"{cid}:{tau:.0e}"]
            route = str(spec["route"])
            m_rtol = float(spec["rtol"])
            m_atol = float(spec["atol"])
            cold_mode = str(spec["preferred_cold_mode"])
            for comp in COMPARATORS:
                cinfo = comparators[comp]
                base_row: dict[str, Any] = {
                    "comparator": comp,
                    "case_id": cid,
                    "model": model,
                    "dim": dim,
                    "tau": tau,
                    "mosaic_route": route,
                    "mosaic_rtol": m_rtol,
                    "mosaic_atol": m_atol,
                    "mosaic_cold_mode": cold_mode,
                    "disagreement_l2_wrms": [float(d) for d in dis],
                    "dedicated_15_ab_ba_pairs": False,
                    "speed_ratio": None,
                    "speed_ratio_ci95": None,
                    "speed_ratio_definition": "comparator_seconds / mosaic_seconds (>1 means MOSAIC faster)",
                }
                if not cinfo["available"]:
                    base_row["status"] = "unavailable"
                    base_row["reason"] = cinfo["missing_reason"]
                    rows.append(base_row)
                    continue
                if comp not in ("scipy_radau", "scipy_dop853"):
                    base_row["status"] = "unavailable"
                    base_row["reason"] = "adapter_not_enabled_for_v10q_confirmation"
                    rows.append(base_row)
                    continue
                method = "Radau" if comp == "scipy_radau" else "DOP853"
                try:
                    c_rtol = None
                    c_atol = None
                    for k in range(7):
                        cand_rtol = tau * (0.1 ** k)
                        cand_atol = cand_rtol / 100.0
                        _cs, c_traj, _nfev = _run_scipy_subproc(method, model, dim, cand_rtol, cand_atol)
                        if _error_ok(tau, errors(c_traj, ref), dis):
                            c_rtol = cand_rtol
                            c_atol = cand_atol
                            break
                    if c_rtol is None or c_atol is None:
                        base_row.update({
                            "status": "failed",
                            "reason": "comparator_tolerance_sweep_unmet",
                        })
                        rows.append(base_row)
                        continue
                    raw_pairs: list[dict[str, Any]] = []
                    log_ratios: list[float] = []
                    all_strict = True
                    all_target_ok = True
                    for b in range(pairs):
                        order = "AB" if b % 2 == 0 else "BA"
                        if b % 2 == 0:
                            m_s, m_traj, m_meta = _run_mosaic_cold_confirm(cid, route, m_rtol, m_atol, cold_mode)
                            c_s, c_traj, c_nfev = _run_scipy_subproc(method, model, dim, c_rtol, c_atol)
                        else:
                            c_s, c_traj, c_nfev = _run_scipy_subproc(method, model, dim, c_rtol, c_atol)
                            m_s, m_traj, m_meta = _run_mosaic_cold_confirm(cid, route, m_rtol, m_atol, cold_mode)
                        m_err = errors(m_traj, ref)
                        c_err = errors(c_traj, ref)
                        strict = bool(
                            matching(tau, m_err[0], c_err[0], dis[0])
                            and matching(tau, m_err[1], c_err[1], dis[1])
                        )
                        tok = bool(_error_ok(tau, m_err, dis) and _error_ok(tau, c_err, dis))
                        all_strict &= strict
                        all_target_ok &= tok
                        log_ratios.append(math.log(c_s) - math.log(m_s))
                        raw_pairs.append({
                            "block": b,
                            "order": order,
                            "mosaic_seconds": round(m_s, 6),
                            "mosaic_gpu": bool(m_meta.get("gpu", False)),
                            "comparator_seconds": round(c_s, 6),
                            "comparator_nfev": c_nfev,
                            "mosaic_errors_l2_wrms": [float(e) for e in m_err],
                            "comparator_errors_l2_wrms": [float(e) for e in c_err],
                            "strict_matched": strict,
                        })
                    base_row.update({
                        "status": "matched" if all_strict else "unmatched",
                        "target_both_ok": all_target_ok,
                        "strict_two_metric_matched": all_strict,
                        "comparator_rtol": c_rtol,
                        "comparator_atol": c_atol,
                        "pair_count": len(raw_pairs),
                        "raw_pairs": raw_pairs,
                        "_log_ratios": log_ratios,
                    })
                except Exception as exc:
                    base_row.update({
                        "status": "failed",
                        "reason": str(exc),
                    })
                rows.append(base_row)

    host_end = check_host()
    official_valid = bool(host_start["host_dedicated"] and host_end["host_dedicated"] and pairs == 15)
    for row in rows:
        lr = row.pop("_log_ratios", None)
        if (
            official_valid
            and row.get("status") == "matched"
            and row.get("strict_two_metric_matched") is True
            and isinstance(lr, list)
            and len(lr) == 15
        ):
            sr, ci = _bootstrap_speed_ratio(lr)
            row["dedicated_15_ab_ba_pairs"] = True
            row["speed_ratio"] = sr
            row["speed_ratio_ci95"] = ci

    counts = {k: sum(1 for r in rows if r["status"] == k) for k in ("matched", "unmatched", "failed", "unavailable")}
    any_missing_or_unmatched = (counts["unavailable"] > 0) or (counts["unmatched"] > 0) or (counts["failed"] > 0)
    both_dedicated = bool(host_start["host_dedicated"] and host_end["host_dedicated"])
    if official_valid:
        diag_mode = "dedicated_official"
    elif both_dedicated:
        diag_mode = "dedicated_partial_pairs_diagnostic"
    else:
        diag_mode = "confirmation_contaminated_abort"
    return {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N08",
        "host_class": "dedicated_host" if both_dedicated else "shared_host",
        "diagnostic_mode": diag_mode,
        "host_dedicated": bool(official_valid),
        "official_external_matrix_valid": bool(official_valid),
        "policy_sha256": policy_sha,
        "policy_verified": True,
        "policy_verification_reason": None,
        "confirmation_15_ab_ba_pairs_implemented": True,
        "broad_superiority_claim_prohibited": bool(any_missing_or_unmatched or not official_valid),
        "speed_ratios_published": sum(1 for r in rows if r["speed_ratio"] is not None),
        "denominator_total_cells": len(rows),
        "status_counts": counts,
        "comparators": comparators,
        "disjointness": disjoint_info,
        "host_check_start": dict(host_start),
        "host_check_end": dict(host_end),
        "rows": rows,
        "note": (
            "All 6 comparators x 4 confirmation problems x 3 tau = 72 cells are accounted in the denominator. "
            "Speed ratios (comparator_seconds / mosaic_seconds) and PCG64 CI95 are published ONLY when "
            "pre/post dedicated_host, strict two-metric matching on all 15 AB/BA pairs, and frozen policy hold."
        ),
    }


def run_external_matrix(*, force_diagnostic: bool = False) -> dict[str, Any]:
    disjoint_info = check_disjoint_refs()
    host_start = check_host()
    comparators = probe_comparators()
    policy_path = N07_DIR / "POLICY.json"
    policy_verified, policy_reason = verify_policy_for_external(policy_path, require_cell_routes=True)
    if (not force_diagnostic) and bool(host_start["host_dedicated"]) and policy_verified:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        return run_dedicated_confirmation_external_matrix(policy, host_start, disjoint_info)
    official_ready = False

    rows: list[dict[str, Any]] = []
    for sp in CAL_SPECS:
        cid = sp["cal_case"]
        ref = np.load(CAL_REF_DIR / f"cal-{cid}-Radau.npy", allow_pickle=False)
        bdf = np.load(CAL_REF_DIR / f"cal-{cid}-BDF.npy", allow_pickle=False)
        dis = errors(bdf, ref)
        route = "RODAS5P_BANDED" if cid < 2 else "DOPRI5_DENSE"
        for tau in TARGETS:
            # §4.2 independent tolerance selection strictly on calibration grid for MOSAIC.
            m_candidates = ("RODAS5P_BANDED",) if cid < 2 else ("DOPRI5_DENSE", "TSIT5_DENSE")
            best_m: tuple[float, str, float, list[float]] | None = None
            for cand_route in m_candidates:
                for k in range(7):
                    cand_rtol = tau * (0.1 ** k)
                    cand_atol = cand_rtol / 100.0
                    s_m, tr_m = _run_mosaic_cpu_cal(cid, cand_route, cand_rtol, cand_atol)
                    er_m = errors(tr_m, ref)
                    if _error_ok(tau, er_m, dis):
                        if best_m is None or s_m < best_m[0]:
                            best_m = (s_m, cand_route, cand_rtol, er_m)
                        break
            if best_m is None:
                m_s: float | None = None
                route = m_candidates[0]
                m_rtol: float | None = None
                m_err: list[float] | None = None
            else:
                m_s, route, m_rtol, m_err = best_m

            for comp in COMPARATORS:
                cinfo = comparators[comp]
                base_row: dict[str, Any] = {
                    "comparator": comp,
                    "cal_case": cid,
                    "model": sp["model"],
                    "dim": sp["dim"],
                    "tau": tau,
                    "mosaic_route": route,
                    "mosaic_rtol": m_rtol,
                    "mosaic_errors_l2_wrms": [float(e) for e in m_err] if m_err is not None else None,
                    "disagreement_l2_wrms": [float(d) for d in dis],
                    "dedicated_15_ab_ba_pairs": False,
                    "speed_ratio": None,
                }
                if not cinfo["available"]:
                    base_row["status"] = "unavailable"
                    base_row["reason"] = cinfo["missing_reason"]
                    rows.append(base_row)
                    continue
                if comp not in ("scipy_radau", "scipy_dop853"):
                    base_row["status"] = "unavailable"
                    base_row["reason"] = "adapter_not_enabled_for_v10q_diagnostic"
                    rows.append(base_row)
                    continue
                if best_m is None or m_s is None or m_err is None:
                    base_row["status"] = "failed"
                    base_row["reason"] = "mosaic_cal_tolerance_sweep_unmet"
                    rows.append(base_row)
                    continue
                method = "Radau" if comp == "scipy_radau" else "DOP853"
                try:
                    chosen_c: tuple[float, float, list[float], int] | None = None
                    last_c: tuple[float, float, list[float], int] | None = None
                    for k in range(7):
                        c_rtol = tau * (0.1 ** k)
                        c_atol = c_rtol / 100.0
                        c_s, c_traj, nfev = _run_scipy_cal(method, sp["model"], sp["dim"], c_rtol, c_atol)
                        c_err = errors(c_traj, ref)
                        last_c = (c_s, c_rtol, c_err, nfev)
                        if _error_ok(tau, c_err, dis):
                            chosen_c = last_c
                            break
                    assert last_c is not None
                    c_s, c_rtol, c_err, nfev = chosen_c if chosen_c is not None else last_c
                    strict_match = bool(
                        matching(tau, m_err[0], c_err[0], dis[0])
                        and matching(tau, m_err[1], c_err[1], dis[1])
                    )
                    target_ok = bool(_error_ok(tau, c_err, dis) and _error_ok(tau, m_err, dis))
                    base_row.update({
                        "status": "matched" if strict_match else "unmatched",
                        "target_both_ok": target_ok,
                        "strict_two_metric_matched": strict_match,
                        "comparator_rtol": c_rtol,
                        "comparator_seconds_single_diag": round(c_s, 6),
                        "mosaic_seconds_single_diag": round(m_s, 6),
                        "comparator_nfev": nfev,
                        "comparator_errors_l2_wrms": [float(e) for e in c_err],
                    })
                except Exception as exc:
                    base_row.update({
                        "status": "failed",
                        "reason": str(exc),
                    })
                rows.append(base_row)

    host_end = check_host()
    counts = {k: sum(1 for r in rows if r["status"] == k) for k in ("matched", "unmatched", "failed", "unavailable")}
    any_missing_or_unmatched = (counts["unavailable"] > 0) or (counts["unmatched"] > 0) or (counts["failed"] > 0)
    official_valid = bool(official_ready and host_end["host_dedicated"])
    payload = {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N08",
        "host_class": "dedicated_host" if official_valid else "shared_host",
        "diagnostic_mode": "dedicated_official" if official_valid else "shared_cpu_diagnostic",
        "host_dedicated": bool(official_valid),
        "official_external_matrix_valid": bool(official_valid),
        "policy_verified": policy_verified,
        "policy_verification_reason": policy_reason,
        "confirmation_15_ab_ba_pairs_implemented": True,
        "broad_superiority_claim_prohibited": bool(any_missing_or_unmatched or not official_valid),
        "speed_ratios_published": sum(1 for r in rows if r["speed_ratio"] is not None),
        "denominator_total_cells": len(rows),
        "status_counts": counts,
        "comparators": comparators,
        "disjointness": disjoint_info,
        "host_check_start": dict(host_start),
        "host_check_end": dict(host_end),
        "rows": rows,
        "note": (
            "All 6 comparators x 4 disjoint calibration problems x 3 tau = 72 cells are accounted in the denominator. "
            "Speed ratios remain null whenever strict two-metric matching AND dedicated-host 15 AB/BA pairs are absent."
        ),
    }
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--diagnostic", action="store_true")
    args = ap.parse_args()
    N08_DIR.mkdir(parents=True, exist_ok=True)
    if args.verify:
        data = json.loads((N08_DIR / "EXTERNAL_DIAGNOSTIC_SHARED_HOST.json").read_text(encoding="utf-8"))
        assert data["denominator_total_cells"] == 72
        assert sum(data["status_counts"].values()) == 72
        assert data["host_dedicated"] is False and data["official_external_matrix_valid"] is False
        assert data["diagnostic_mode"] == "shared_cpu_diagnostic"
        assert data["broad_superiority_claim_prohibited"] is True
        assert data["speed_ratios_published"] == 0
        assert all(r["speed_ratio"] is None for r in data["rows"])
        assert not (N08_DIR / "EXTERNAL.json").exists()
        print("VERIFY N08 diagnostic OK counts=", data["status_counts"])
        return

    payload = run_external_matrix(force_diagnostic=args.diagnostic)
    if payload["official_external_matrix_valid"]:
        out_name = "EXTERNAL.json"
    elif payload["diagnostic_mode"] == "confirmation_contaminated_abort":
        out_name = "EXTERNAL_CONTAMINATED_ABORT.json"
    else:
        out_name = "EXTERNAL_DIAGNOSTIC_SHARED_HOST.json"
    (N08_DIR / out_name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"N08 DONE file={out_name} total={payload['denominator_total_cells']} counts={payload['status_counts']}")


if __name__ == "__main__":
    main()