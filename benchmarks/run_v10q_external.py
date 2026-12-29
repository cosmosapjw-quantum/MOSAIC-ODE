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

import argparse
import json
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.integrate import solve_ivp

from benchmarks.calibrate_v10q_cost import CAL_SPECS, check_disjoint_refs, check_host
from benchmarks.calibrate_v10r_policy import _error_ok, canonical_policy_sha256
from benchmarks.qualification import errors, matching
from benchmarks.reaction_reference import problem

ROOT = Path(__file__).resolve().parents[1]
N07_DIR = ROOT / "research/mosaic_v10q_qualification/N07"
N08_DIR = ROOT / "research/mosaic_v10q_qualification/N08"
COHORT_BIN = ROOT / "build-cuda-verify/mosaic_cohort_cowork_v10p"
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
TARGETS = (1e-4, 1e-6, 1e-8)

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
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(cmd, capture_output=True, env=env, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"mosaic cpu failed cid={cid} route={route}: {proc.stderr.decode('utf-8', 'replace')}")
    meta = json.loads(proc.stderr.decode("utf-8"))
    dim = next(s["dim"] for s in CAL_SPECS if s["cal_case"] == cid)
    traj = np.frombuffer(proc.stdout, dtype=np.float64).reshape(101, dim)
    return float(meta["seconds"]), traj


def _run_scipy_cal(method: str, model: str, dim: int, rtol: float, atol: float) -> tuple[float, np.ndarray, int]:
    ref_model = model.replace("_1d", "").replace("_2d", "")
    y0, rhs, pattern, t_grid = problem(ref_model, dim)
    kw: dict[str, Any] = {}
    if method == "Radau":
        kw["jac_sparsity"] = pattern
    t0 = time.perf_counter()
    sol = solve_ivp(rhs, (0.0, float(t_grid[-1])), y0, method=method, t_eval=t_grid[1:], rtol=rtol, atol=atol, **kw)
    elapsed = time.perf_counter() - t0
    if not sol.success or sol.y.shape != (dim, 100):
        raise RuntimeError(f"SciPy {method} failed: {sol.message}")
    traj = np.vstack((y0, sol.y.T))
    return float(elapsed), traj, int(sol.nfev)


def verify_policy_for_external(policy_path: Path) -> tuple[bool, str | None]:
    if not policy_path.is_file():
        return False, "missing_frozen_N07_POLICY_json"
    try:
        pol = json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unreadable_policy_json:{exc}"
    if canonical_policy_sha256(pol) != pol.get("policy_sha256"):
        return False, "corrupt_N07_POLICY_sha256"
    if not pol.get("admissible_cells"):
        return False, "policy_has_zero_admissible_cells"
    return True, None


def run_external_matrix(*, force_diagnostic: bool = False) -> dict[str, Any]:
    disjoint_info = check_disjoint_refs()
    host_start = check_host()
    comparators = probe_comparators()
    policy_path = N07_DIR / "POLICY.json"
    policy_verified, policy_reason = verify_policy_for_external(policy_path)
    # This runner executes single unrepeated timings strictly on calibration grids (CAL_SPECS);
    # official EXTERNAL.json emission requires dedicated confirmation-grid 15 AB/BA pairs.
    _ = force_diagnostic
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
        "confirmation_15_ab_ba_pairs_implemented": False,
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
    out_name = "EXTERNAL.json" if payload["official_external_matrix_valid"] else "EXTERNAL_DIAGNOSTIC_SHARED_HOST.json"
    (N08_DIR / out_name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"N08 DONE file={out_name} total={payload['denominator_total_cells']} counts={payload['status_counts']}")


if __name__ == "__main__":
    main()