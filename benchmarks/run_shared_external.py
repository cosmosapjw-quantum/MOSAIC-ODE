"""S08 decoupled CPU external solver equal-error comparison (6 comparators x 4 PDEs x 3 tau = 72 cells).

Never writes to frozen `research/mosaic_v10q_qualification/N08/`.
Uses S04's frozen CPU candidate (`cohort_cowork_v10p --arm A`) and never feeds results back to S07.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from benchmarks.qualification import CELLS, errors, matching
from benchmarks.reaction_reference import CASES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "research/mosaic_shared_20261230/S08/EXTERNAL.json"
DEFAULT_RAW = Path("/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s08")
S04_NUMERICS = ROOT / "research/mosaic_shared_20261230/S04/NUMERICS.json"
COHORT_CPU = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
CVODE_BIN = DEFAULT_RAW / "cvode_shared_driver"
REF_DIR = ROOT / "build-verify/references"

COMPARATORS = (
    "scipy_radau",
    "scipy_dop853",
    "sundials_cvode",
    "hairer_radau5",
    "diffsol",
    "vigilode",
)
BOOTSTRAP_SEED = 20261214
BOOTSTRAP_DRAWS = 10000
PAIRS_REQUIRED = 15


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _single_thread_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}"
    return env


def probe_comparators(cvode_bin: Path) -> dict[str, dict[str, Any]]:
    def _has_mod(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False

    cvode_ok = cvode_bin.is_file() and os.access(cvode_bin, os.X_OK)
    cvode_ver = None
    if cvode_ok:
        try:
            vp = subprocess.run([str(cvode_bin), "--version"], capture_output=True, text=True, timeout=5, check=True)
            cvode_ver = vp.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            cvode_ver = "unknown"
    return {
        "scipy_radau": {
            "available": True, "version": scipy.__version__, "license": "BSD-3-Clause",
            "linear_algebra": "sparse SuperLU (jac_sparsity)", "derivative_permission": "finite_diff_with_sparsity",
            "missing_reason": None, "minimal_install": None,
        },
        "scipy_dop853": {
            "available": True, "version": scipy.__version__, "license": "BSD-3-Clause",
            "linear_algebra": "explicit (none)", "derivative_permission": "function_only",
            "missing_reason": None, "minimal_install": None,
        },
        "sundials_cvode": {
            "available": cvode_ok, "version": cvode_ver, "license": "BSD-3-Clause",
            "linear_algebra": "CV_BDF+band(ml=2,mu=2) for 1D Brusselator; CV_BDF+SPGMR (matrix-free) for 2D PDEs",
            "derivative_permission": "provided_band_jac (cases 0-1) / function_only_spgmr (cases 2-3)",
            "missing_reason": None if cvode_ok else f"compiled driver missing at {cvode_bin}",
            "minimal_install": "apt install libsundials-dev && gcc -O2 benchmarks/cvode_shared_driver.c -o cvode_shared_driver -lsundials_cvode -lsundials_nvecserial -lsundials_sunmatrixband -lsundials_sunlinsolband -lsundials_sunlinsolspgmr -lm",
        },
        "hairer_radau5": {
            "available": _has_mod("radau5") or _has_mod("assimulo"), "version": None,
            "license": "BSD-2-Clause / original academic", "linear_algebra": "dense/band LU (Fortran)",
            "derivative_permission": "provided_or_fd",
            "missing_reason": "not_installed_no_radau5_or_assimulo_package",
            "minimal_install": "Build Hairer RADAU5 Fortran sources or install assimulo with SUNDIALS/Fortran toolchain",
        },
        "diffsol": {
            "available": _has_mod("diffsol"), "version": None, "license": "MIT",
            "linear_algebra": "nalgebra/faer/SUNDIALS/CUDA", "derivative_permission": "ad_or_provided",
            "missing_reason": "not_installed_no_diffsol_package_or_crate_built",
            "minimal_install": "pip/cargo install diffsol (deferred to respect NVMe 200GB reserve)",
        },
        "vigilode": {
            "available": False, "version": "local_repo_unbuilt", "license": "internal_research",
            "linear_algebra": "polyalgorithmic Rust/CUDA", "derivative_permission": "provided_or_function_only",
            "missing_reason": "local_repo_at_/home/cosmosapjw/vigilode_has_no_release_binary_or_wheel; multi-GB Cargo build deferred under NVMe 200GB reserve",
            "minimal_install": "git research cargo build --release --locked inside ~/vigilode when NVMe >= 300GB or HDD target configured",
        },
    }


def _run_mosaic_cpu(cid: int, route: str, rtol: float, atol: float) -> tuple[float, np.ndarray]:
    cmd = [
        str(COHORT_CPU), "--arm", "A", "--phase", "cold",
        "--case", str(cid), "--ic-builtin", "--route", route,
        "--rtol", f"{rtol:.16g}", "--atol", f"{atol:.16g}",
    ]
    p = subprocess.run(cmd, env=_single_thread_env(), capture_output=True, timeout=120, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"mosaic cpu failed cid={cid}: {p.stderr.decode('utf-8', 'replace')[:300]}")
    m = json.loads(p.stderr.decode("utf-8"))
    dim = int(CASES[cid][1])
    y = np.frombuffer(p.stdout, dtype=np.float64).reshape(101, dim)
    return float(m["seconds"]), y


_SCIPY_CODE = """
import json, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from benchmarks.reaction_reference import problem
method, model, dim_s, rtol_s, atol_s = sys.argv[1:6]
dim, rtol, atol = int(dim_s), float(rtol_s), float(atol_s)
y0, rhs, pat, t = problem(model, dim)
kw = {"jac_sparsity": pat} if method == "Radau" else {}
t0 = time.perf_counter()
s = solve_ivp(rhs, (0.0, float(t[-1])), y0, method=method, t_eval=t[1:], rtol=rtol, atol=atol, **kw)
dt = time.perf_counter() - t0
if not s.success or s.y.shape != (dim, 100):
    raise RuntimeError(str(s.message))
traj = np.vstack((y0, s.y.T)).astype(np.float64, copy=False)
sys.stderr.write(json.dumps({"seconds": float(dt), "nfev": int(s.nfev)}) + "\\n")
sys.stdout.buffer.write(traj.tobytes()); sys.stdout.buffer.flush()
"""


def _run_comparator(comp: str, cvode_bin: Path, cid: int, rtol: float, atol: float) -> tuple[float, np.ndarray]:
    model, dim = CASES[cid]
    if comp in ("scipy_radau", "scipy_dop853"):
        method = "Radau" if comp == "scipy_radau" else "DOP853"
        cmd = [sys.executable, "-B", "-c", _SCIPY_CODE, method, model, str(dim), f"{rtol:.16g}", f"{atol:.16g}"]
        p = subprocess.run(cmd, env=_single_thread_env(), capture_output=True, timeout=120, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.decode("utf-8", "replace")[-300:])
        m = json.loads(p.stderr.decode("utf-8").strip().splitlines()[-1])
        return float(m["seconds"]), np.frombuffer(p.stdout, dtype=np.float64).reshape(101, dim)
    if comp == "sundials_cvode":
        cmd = [str(cvode_bin), "--case", str(cid), "--rtol", f"{rtol:.16g}", "--atol", f"{atol:.16g}"]
        p = subprocess.run(cmd, env=_single_thread_env(), capture_output=True, timeout=120, check=False)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.decode("utf-8", "replace")[-300:])
        m = json.loads(p.stderr.decode("utf-8").strip().splitlines()[-1])
        return float(m["seconds"]), np.frombuffer(p.stdout, dtype=np.float64).reshape(101, dim)
    raise ValueError(f"unsupported comparator {comp}")


def _format_failure_reason(exc: BaseException) -> str:
    if isinstance(exc, subprocess.TimeoutExpired):
        return f"timeout_after_{exc.timeout}s"
    lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
    return (lines[-1] if lines else exc.__class__.__name__)[:300]


def _derivative_meta(comp: str, cid: int, m_route: str) -> dict[str, str]:
    mosaic_perm = "provided_band_jac" if m_route == "RODAS5P_BANDED" else "function_only"
    if comp == "scipy_radau":
        comp_perm, comp_linsol = "finite_diff_with_sparsity", "sparse_SuperLU"
    elif comp == "scipy_dop853":
        comp_perm, comp_linsol = "function_only", "explicit_none"
    elif comp == "sundials_cvode":
        comp_perm = "provided_band_jac" if cid < 2 else "function_only_spgmr"
        comp_linsol = "CV_BDF+band(ml=2,mu=2)" if cid < 2 else "CV_BDF+SPGMR(unpreconditioned)"
    else:
        comp_perm, comp_linsol = "unknown", "unknown"
    return {
        "mosaic_derivative_permission": mosaic_perm,
        "comparator_derivative_permission": comp_perm,
        "comparator_linsol": comp_linsol,
    }


def _paired_ab_ba_ratio(
    comp: str,
    cvode_bin: Path,
    cid: int,
    tau: float,
    ref_radau: np.ndarray,
    dis: list[float],
    m_route: str,
    m_rt: float,
    m_at: float,
    c_rt: float,
    c_at: float,
) -> dict[str, Any]:
    """Run 15 AB/BA single-thread pairs: ratio = T_comp / T_mosaic (>1 means MOSAIC CPU faster)."""
    log_ratios: list[float] = []
    mosaic_secs: list[float] = []
    comp_secs: list[float] = []
    load_samples: list[float] = []
    pair_records: list[dict[str, Any]] = []
    ab_logs: list[float] = []
    ba_logs: list[float] = []
    for b in range(PAIRS_REQUIRED):
        order = "AB" if b % 2 == 0 else "BA"
        load1 = float(os.getloadavg()[0])
        load_samples.append(load1)
        if order == "AB":
            tm, ym = _run_mosaic_cpu(cid, m_route, m_rt, m_at)
            tc, yc = _run_comparator(comp, cvode_bin, cid, c_rt, c_at)
        else:
            tc, yc = _run_comparator(comp, cvode_bin, cid, c_rt, c_at)
            tm, ym = _run_mosaic_cpu(cid, m_route, m_rt, m_at)
        assert tm > 0.0 and tc > 0.0
        em = errors(ym, ref_radau)
        ec = errors(yc, ref_radau)
        pair_ok = bool(matching(tau, em[0], ec[0], dis[0]) and matching(tau, em[1], ec[1], dis[1]))
        if not pair_ok:
            raise RuntimeError(f"paired run failed strict error match comp={comp} cid={cid} pair={b}")
        lr = math.log(tc / tm)
        mosaic_secs.append(tm)
        comp_secs.append(tc)
        log_ratios.append(lr)
        (ab_logs if order == "AB" else ba_logs).append(lr)
        pair_records.append({
            "block": b, "order": order, "mosaic_s": float(tm), "comp_s": float(tc),
            "log_ratio": float(lr), "load1": load1, "strict_matched": pair_ok,
        })
    arr = np.array(log_ratios, dtype=np.float64)
    # Match benchmarks/qualification.py bootstrap convention (rng.integers + percentile(exp(...))).
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    idx = rng.integers(0, arr.size, size=(BOOTSTRAP_DRAWS, arr.size))
    draws = np.exp(arr[idx].mean(axis=1))
    lo, hi = np.percentile(draws, [2.5, 97.5]).tolist()
    return {
        "pairs": PAIRS_REQUIRED,
        "speed_ratio_comp_over_mosaic": float(math.exp(arr.mean())),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "ab_geom_ratio": float(math.exp(float(np.mean(ab_logs)))),
        "ba_geom_ratio": float(math.exp(float(np.mean(ba_logs)))),
        "mosaic_median_s": float(np.median(mosaic_secs)),
        "comp_median_s": float(np.median(comp_secs)),
        "load1_min": float(min(load_samples)),
        "load1_max": float(max(load_samples)),
        "log_ratios": [float(x) for x in log_ratios],
        "pair_records": pair_records,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--cvode-bin", type=Path, default=CVODE_BIN)
    args = ap.parse_args()

    out_resolved = args.out.resolve()
    q_dir = (ROOT / "research/mosaic_v10q_qualification").resolve()
    if out_resolved.is_relative_to(q_dir):
        raise ValueError("refusing to write inside frozen v1.0q directory")
    raw_dir = args.raw_dir.resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_resolved.parent.mkdir(parents=True, exist_ok=True)

    s04 = json.loads(S04_NUMERICS.read_text(encoding="utf-8"))
    s04_map = {
        (c["model"], c["dim"], c["tau"]): c["cpu_result"]
        for c in s04["pde_crosscheck_12cells"]["cells"]
    }
    comp_meta = probe_comparators(args.cvode_bin)
    refs = {(cid, m): np.load(REF_DIR / f"{cid}-{m}.npy", allow_pickle=False) for cid in range(4) for m in ("Radau", "BDF")}

    cells_out: list[dict[str, Any]] = []
    counts = {"matched": 0, "unmatched": 0, "unavailable": 0, "failed": 0}
    for comp in COMPARATORS:
        meta = comp_meta[comp]
        for model, dim, tau in CELLS:
            cid = CASES.index((model, dim))
            key = f"{comp}:{model}:{dim}:{tau:.0e}"
            if not meta["available"]:
                counts["unavailable"] += 1
                cells_out.append({
                    "key": key, "comparator": comp, "model": model, "dim": dim, "tau": tau,
                    "status": "unavailable", "reason": meta["missing_reason"],
                    "speed_ratio": None, "paired_timing": None,
                })
                continue
            m_spec = s04_map[(model, dim, tau)]
            m_route, m_rt, m_at = m_spec["route"], float(m_spec["rtol"]), float(m_spec["atol"])
            m_err = (float(m_spec["e_l2"]), float(m_spec["e_wrms"]))
            dis = errors(refs[cid, "BDF"], refs[cid, "Radau"])
            # Error-only tolerance search (initial + up to 6 decade reductions = 7 evaluations max)
            attempts: list[dict[str, Any]] = []
            matched_tol: tuple[float, float] | None = None
            failed_err: str | None = None
            rtol_c = tau
            atol_c = tau / 100.0
            for idx in range(7):
                try:
                    _, yc = _run_comparator(comp, args.cvode_bin, cid, rtol_c, atol_c)
                    c_err = errors(yc, refs[cid, "Radau"])
                    ok_l2 = matching(tau, m_err[0], c_err[0], dis[0])
                    ok_w = matching(tau, m_err[1], c_err[1], dis[1])
                    attempts.append({"rtol": rtol_c, "atol": atol_c, "e_l2": c_err[0], "e_wrms": c_err[1], "matched": bool(ok_l2 and ok_w)})
                    if ok_l2 and ok_w:
                        matched_tol = (rtol_c, atol_c)
                        break
                    # Only refine if comparator error is larger than mosaic/tau; if already much smaller than mosaic, stop!
                    if (c_err[0] + dis[0]) < (m_err[0] - dis[0]) / 1.25 and (c_err[1] + dis[1]) < (m_err[1] - dis[1]) / 1.25:
                        break
                except (RuntimeError, subprocess.TimeoutExpired) as exc:
                    failed_err = _format_failure_reason(exc)
                    attempts.append({"rtol": rtol_c, "atol": atol_c, "error": failed_err})
                    break
                rtol_c *= 0.1
                atol_c *= 0.1
            if failed_err is not None and matched_tol is None:
                counts["failed"] += 1
                cells_out.append({
                    "key": key, "comparator": comp, "model": model, "dim": dim, "tau": tau,
                    "status": "failed", "reason": failed_err, "attempts": attempts,
                    "speed_ratio": None, "paired_timing": None,
                })
            elif matched_tol is None:
                counts["unmatched"] += 1
                cells_out.append({
                    "key": key, "comparator": comp, "model": model, "dim": dim, "tau": tau,
                    "status": "unmatched", "mosaic_errors_l2_wrms": list(m_err), "attempts": attempts,
                    "speed_ratio": None, "paired_timing": None,
                })
            else:
                timing = _paired_ab_ba_ratio(
                    comp, args.cvode_bin, cid, tau, refs[cid, "Radau"], dis,
                    m_route, m_rt, m_at, matched_tol[0], matched_tol[1],
                )
                counts["matched"] += 1
                cells_out.append({
                    "key": key, "comparator": comp, "model": model, "dim": dim, "tau": tau,
                    "status": "matched",
                    "mosaic_route_rtol_atol": [m_route, m_rt, m_at],
                    **_derivative_meta(comp, cid, m_route),
                    "mosaic_errors_l2_wrms": list(m_err),
                    "comparator_frozen_rtol_atol": list(matched_tol),
                    "attempts": attempts,
                    "speed_ratio": timing["speed_ratio_comp_over_mosaic"],
                    "paired_timing": timing,
                })

    assert sum(counts.values()) == 72 and len({c["key"] for c in cells_out}) == 72
    raw_log = raw_dir / "external_raw_72.json"
    doc = {
        "plan_id": "MOSAIC-SHARED-20261230",
        "node_id": "S08",
        "scope": "cpu_only_external_comparison_decoupled_from_S06",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "s04_numerics_sha256": _sha256_file(S04_NUMERICS),
        "mosaic_cpu_binary_sha256": _sha256_file(COHORT_CPU),
        "cvode_driver_sha256": _sha256_file(args.cvode_bin) if args.cvode_bin.is_file() else None,
        "feeds_s07_routing": False,
        "gpu_superiority_claim_allowed": False,
        "broad_superiority_claim_prohibited": bool(counts["unavailable"] > 0 or counts["unmatched"] > 0 or counts["failed"] > 0),
        "total_cells": 72,
        "counts": counts,
        "comparators": comp_meta,
        "cells": cells_out,
    }
    raw_log.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    doc["raw_log_path"] = str(raw_log)
    doc["raw_log_sha256"] = _sha256_file(raw_log)
    out_resolved.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"counts": counts, "broad_superiority_claim_prohibited": doc["broad_superiority_claim_prohibited"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
