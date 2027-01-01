"""P03 enhanced CPU and API numerical certification runner for MOSAIC-RECOVERY-20270101.

Certifies Candidate A (frozen in P01) read-only against hash-verified Radau/BDF references
without touching confirmation references for policy tuning:
  - Disjoint 12 calibration cells (`cal-0..cal-3` x `tau in {1e-4, 1e-6, 1e-8}`) with:
    * 3-call route selection (error-only criterion, zero timing peeking)
    * error-only tolerance calibration (initial + up to 6x 10x reductions)
    * separated timing ledger (`selector_ns`, `integrator_ns`, `callback_ns`, `linear_algebra_ns`;
      native unexposed splits strictly reported as `null`, never fabricated)
    * Criterion E matching checks (global relative L2 and component-normalized max-RMS)
    * 101-point host output reconstruction check (clipped endpoint or recomputed FP64 RK dense)
    * dual independent audit: `benchmarks/step_oracle.py` AND `tools/replay_recovery_evidence.py`
      (strict opt-in flags + `MOSAIC-STEP-FP-V1` shadow fingerprints; `timed_internal_step_count`
      remains `null` because Candidate A binary does not yet emit fingerprints in timed runs)
  - S04 confirmation-grid 12 cells (read-only CPU error certification ONLY, `used_for_policy_tuning=false`)
  - API 21-combination matrix (`7 methods x 3 input modes`)
  - S04 12 CPU problems (stiff, nonstiff, high-oscillation, declared-domain, PDE CPU scope)
  - Analytic smooth 5th-order `h/2` convergence table (`p >= 4.8`), separated from stiff limit
  - Explicit step rejection/recovery replay and declared-domain branch tracking
  - Negative API contract suite (6 required categories, fail-closed, 0 false acceptances)

Never writes into frozen `research/mosaic_v10q_qualification/`, `research/mosaic_shared_20261230/`,
or `build-verify/references*`.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy
from scipy.integrate import solve_ivp as scipy_solve_ivp
from scipy.linalg import expm, solve_banded

import mosaic_ode
from benchmarks.qualification import CELLS, errors, matching
from benchmarks.reaction_reference import CASES, problem as pde_problem
from benchmarks.step_oracle import (
    _DOPRI5_A,
    _DOPRI5_C,
    _TSIT5_A,
    _TSIT5_C,
    allen_cahn_2d_rhs,
    brusselator_1d_jac_ab,
    brusselator_1d_rhs,
    compute_traj_sha256,
    gray_scott_2d_rhs,
    load_step_ledger,
    replay_step_ledger,
)
from tools import replay_recovery_evidence as rre
from weaveode import _native
from weaveode.online import OnlineLowRankAdapter
from weaveode.problems import PolynomialScalarProblem
from weaveode.solver import WeaveBDF1Solver

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P03")
DEFAULT_SUMMARY = ROOT / "research/production_recovery_20270101/P03/CPU.json"
COHORT_CPU = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
FACTORIAL_CPU = ROOT / "build-verify/mosaic_native_factorial_driver"
CPP_ORDER_BIN = ROOT / "build-verify/weaveode_poly_cpu_backbone_test"
NATIVE_SO = ROOT / "src/weaveode/_native.cpython-312-x86_64-linux-gnu.so"
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
CONFIRM_REF_DIR = ROOT / "build-verify/references"
N06_CONTENDED_JSON = ROOT / "research/mosaic_v10q_qualification/N06/COST_DIAGNOSTIC_CONTENDED.json"
S04_NUMERICS_JSON = ROOT / "research/mosaic_shared_20261230/S04/NUMERICS.json"

CAL_SPECS: tuple[dict[str, Any], ...] = (
    {"cal_case": 0, "model": "brusselator", "dim": 256, "side": None, "t_end": 10.0, "native_route": "RODAS5P_BANDED", "is_stiff": True},
    {"cal_case": 1, "model": "brusselator", "dim": 1024, "side": None, "t_end": 10.0, "native_route": "RODAS5P_BANDED", "is_stiff": True},
    {"cal_case": 2, "model": "gray_scott", "dim": 512, "side": 16, "t_end": 100.0, "native_route": "DOPRI5_DENSE", "is_stiff": False},
    {"cal_case": 3, "model": "allen_cahn", "dim": 1024, "side": 32, "t_end": 10.0, "native_route": "TSIT5_DENSE", "is_stiff": False},
)
TARGETS: tuple[float, ...] = (1e-4, 1e-6, 1e-8)
MAX_TOL_REDUCTIONS = 6

# Exact DOPRI5/TSIT5 continuous 4th-order dense-output coefficients (matching C++ integrators).
_DOPRI5_DENSE_D = np.array(
    [
        -12715105075.0 / 11282082432.0,
        0.0,
        87487479700.0 / 32700410799.0,
        -10690763975.0 / 1880347072.0,
        701980252875.0 / 199316789632.0,
        -1453857185.0 / 822651844.0,
        69997945.0 / 29380423.0,
    ],
    dtype=np.float64,
)
_TSIT5_DENSE_D = np.array(
    [
        -0.9094322442332105,
        0.1675905547539352,
        1.8545989824582099,
        -4.869163534275712,
        0.38023592987152477,
        2.098977270253027,
        1.2771930411722257,
    ],
    dtype=np.float64,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _git_value(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _rel_l2(y: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref))
    return float(np.linalg.norm(y - ref)) if denom == 0.0 else float(np.linalg.norm(y - ref) / denom)


def _max_abs(y: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(y - ref)))


def _strict_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env.pop("MOSAIC_CUDA_FAST_LIB", None)
    env.pop("MOSAIC_CUDA_NVRTC_LIB", None)
    return env


def _guard_output_paths(out_dir: Path, summary_path: Path) -> None:
    forbidden = (
        (ROOT / "research/mosaic_v10q_qualification").resolve(),
        (ROOT / "research/mosaic_shared_20261230").resolve(),
        CAL_REF_DIR.resolve(),
        CONFIRM_REF_DIR.resolve(),
    )
    for target in (out_dir.resolve(), summary_path.resolve()):
        for base in forbidden:
            if target.is_relative_to(base):
                raise ValueError(f"refusing to write output inside frozen path: {target}")


# ---------------------------------------------------------------------------
# Pure Error-Only Selection / Calibration & Criterion E Helpers
# ---------------------------------------------------------------------------

def error_only_admissible(
    tau: float,
    e_l2: float,
    e_wrms: float,
    d_l2: float,
    d_wrms: float,
) -> bool:
    """Strictly error-only tolerance gate. Accepts NO timing arguments."""
    vals = (tau, e_l2, e_wrms, d_l2, d_wrms)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
        return False
    return bool(
        tau > 0.0
        and 0.0 <= d_l2 <= tau / 100.0
        and 0.0 <= d_wrms <= tau / 100.0
        and e_l2 + d_l2 <= tau
        and e_wrms + d_wrms <= tau
        and e_l2 - d_l2 > 0.0
        and e_wrms - d_wrms > 0.0
    )


def criterion_e_metrics(
    tau: float,
    a_l2: float,
    a_wrms: float,
    c_l2: float,
    c_wrms: float,
    d_l2: float,
    d_wrms: float,
) -> dict[str, Any]:
    """Compute Section E bounds (d<=tau/100, hi<=tau, lo>0, hi/lo<=1.25) for both metrics."""
    def _one(a: float, c: float, d: float) -> dict[str, Any]:
        lo = min(a, c) - d
        hi = max(a, c) + d
        ratio = (hi / lo) if lo > 0.0 else math.inf
        ok = matching(tau, a, c, d)
        return {
            "a": float(a),
            "c": float(c),
            "d": float(d),
            "lo": float(lo),
            "hi": float(hi),
            "ratio": float(ratio) if math.isfinite(ratio) else None,
            "passed": bool(ok),
        }

    m_l2 = _one(a_l2, c_l2, d_l2)
    m_wrms = _one(a_wrms, c_wrms, d_wrms)
    return {"tau": float(tau), "l2": m_l2, "wrms": m_wrms, "passed": bool(m_l2["passed"] and m_wrms["passed"])}


def select_route_error_only(candidates: list[dict[str, Any]], tau: float) -> dict[str, Any]:
    """Pick the best route from strictly 3 calls using ONLY achieved error.

    Intentionally ignores any timing keys — route selection inspects only
    `success`, `e_l2`, `e_wrms`, `d_l2`, `d_wrms`, and `route`. Prefers routes
    passing `error_only_admissible` at initial `tau`; if none pass yet, selects
    the successful finite route with the lowest achieved error to enter
    error-only tolerance calibration.
    """
    if len(candidates) != 3:
        raise ValueError(f"3-call route selection requires exactly 3 candidates, got {len(candidates)}")
    admissible: list[tuple[float, int, dict[str, Any]]] = []
    feasible: list[tuple[float, int, dict[str, Any]]] = []
    for idx, cand in enumerate(candidates):
        if cand.get("success") is not True:
            continue
        e_l2 = cand.get("e_l2")
        e_wrms = cand.get("e_wrms")
        d_l2 = cand.get("d_l2")
        d_wrms = cand.get("d_wrms")
        if e_l2 is None or e_wrms is None or d_l2 is None or d_wrms is None:
            continue
        el2_f, ew_f, dl2_f, dw_f = float(e_l2), float(e_wrms), float(d_l2), float(d_wrms)
        if not all(math.isfinite(v) and v >= 0.0 for v in (el2_f, ew_f, dl2_f, dw_f)):
            continue
        score = max(el2_f + dl2_f, ew_f + dw_f)
        feasible.append((score, idx, cand))
        if error_only_admissible(tau, el2_f, ew_f, dl2_f, dw_f):
            admissible.append((score, idx, cand))
    if admissible:
        admissible.sort(key=lambda item: (item[0], item[1]))
        winner = admissible[0][2]
        return {
            "selected_route": str(winner["route"]),
            "selection_tier": "admissible_at_initial_tau",
            "admissible_count": len(admissible),
            "feasible_count": len(feasible),
            "selected_max_err_plus_d": float(admissible[0][0]),
            "reason": "lowest_achieved_error_among_admissible_routes",
        }
    if feasible:
        feasible.sort(key=lambda item: (item[0], item[1]))
        winner = feasible[0][2]
        return {
            "selected_route": str(winner["route"]),
            "selection_tier": "best_feasible_for_calibration",
            "admissible_count": 0,
            "feasible_count": len(feasible),
            "selected_max_err_plus_d": float(feasible[0][0]),
            "reason": "lowest_achieved_error_among_feasible_routes_needs_tolerance_reduction",
        }
    return {
        "selected_route": None,
        "selection_tier": "none_feasible",
        "admissible_count": 0,
        "feasible_count": 0,
        "reason": "no_candidate_succeeded",
    }


def calibrate_tolerance_error_only(
    run_attempt: Callable[[float, float, int], tuple[bool, float, float, dict[str, Any]]],
    *,
    tau: float,
    d_l2: float,
    d_wrms: float,
    max_reductions: int = MAX_TOL_REDUCTIONS,
) -> dict[str, Any]:
    """Run initial (tau, tau/100) plus up to `max_reductions` 10x reductions inspecting error only."""
    if max_reductions < 0 or max_reductions > MAX_TOL_REDUCTIONS:
        raise ValueError(f"max_reductions must be in [0, {MAX_TOL_REDUCTIONS}]")
    history: list[dict[str, Any]] = []
    rtol = float(tau)
    atol = float(tau) / 100.0
    for reduction_idx in range(max_reductions + 1):
        ok_run, e_l2, e_wrms, payload = run_attempt(rtol, atol, reduction_idx)
        admitted = bool(ok_run and error_only_admissible(tau, e_l2, e_wrms, d_l2, d_wrms))
        history.append(
            {
                "reduction": reduction_idx,
                "rtol": rtol,
                "atol": atol,
                "run_ok": bool(ok_run),
                "e_l2": float(e_l2) if math.isfinite(e_l2) else None,
                "e_wrms": float(e_wrms) if math.isfinite(e_wrms) else None,
                "admitted": admitted,
            }
        )
        if admitted:
            return {
                "admitted": True,
                "reductions_used": reduction_idx,
                "attempts_total": reduction_idx + 1,
                "rtol": rtol,
                "atol": atol,
                "e_l2": float(e_l2),
                "e_wrms": float(e_wrms),
                "history": history,
                "payload": payload,
            }
        rtol *= 0.1
        atol *= 0.1
    return {
        "admitted": False,
        "reductions_used": max_reductions,
        "attempts_total": max_reductions + 1,
        "rtol": None,
        "atol": None,
        "e_l2": None,
        "e_wrms": None,
        "history": history,
        "payload": None,
    }


# ---------------------------------------------------------------------------
# Separated Timing Wrappers (Never Fabricating Native Splits)
# ---------------------------------------------------------------------------

class TimedCallbackGroup:
    """Wraps Python ODE callbacks to accumulate exact callback_ns without altering values."""

    def __init__(
        self,
        rhs: Callable[[float, np.ndarray], np.ndarray],
        *,
        jac: Callable[[float, np.ndarray], np.ndarray] | None = None,
        jac_banded: tuple[int, int, Callable[[float, np.ndarray], np.ndarray]] | None = None,
        jvp: Callable[[float, np.ndarray, np.ndarray], np.ndarray] | None = None,
        time_derivative: Callable[[float, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.rhs_ns = 0
        self.jac_ns = 0
        self.jvp_ns = 0
        self.time_deriv_ns = 0
        self.rhs_calls = 0
        self.jac_calls = 0
        self.jvp_calls = 0
        self.time_deriv_calls = 0

        def _rhs(t: float, y: np.ndarray) -> np.ndarray:
            t0 = time.perf_counter_ns()
            try:
                return rhs(t, y)
            finally:
                self.rhs_ns += time.perf_counter_ns() - t0
                self.rhs_calls += 1

        self.rhs = _rhs
        self.jac = None
        if jac is not None:
            def _jac(t: float, y: np.ndarray) -> np.ndarray:
                t0 = time.perf_counter_ns()
                try:
                    return jac(t, y)
                finally:
                    self.jac_ns += time.perf_counter_ns() - t0
                    self.jac_calls += 1
            self.jac = _jac

        self.jac_banded = None
        if jac_banded is not None:
            lb, ub, bfn = jac_banded

            def _bfn(t: float, y: np.ndarray) -> np.ndarray:
                t0 = time.perf_counter_ns()
                try:
                    return bfn(t, y)
                finally:
                    self.jac_ns += time.perf_counter_ns() - t0
                    self.jac_calls += 1
            self.jac_banded = (lb, ub, _bfn)

        self.jvp = None
        if jvp is not None:
            def _jvp(t: float, y: np.ndarray, v: np.ndarray) -> np.ndarray:
                t0 = time.perf_counter_ns()
                try:
                    return jvp(t, y, v)
                finally:
                    self.jvp_ns += time.perf_counter_ns() - t0
                    self.jvp_calls += 1
            self.jvp = _jvp

        self.time_derivative = None
        if time_derivative is not None:
            def _dt(t: float, y: np.ndarray) -> np.ndarray:
                t0 = time.perf_counter_ns()
                try:
                    return time_derivative(t, y)
                finally:
                    self.time_deriv_ns += time.perf_counter_ns() - t0
                    self.time_deriv_calls += 1
            self.time_derivative = _dt

    @property
    def callback_ns(self) -> int:
        return int(self.rhs_ns + self.jac_ns + self.jvp_ns + self.time_deriv_ns)

    def as_dict(self) -> dict[str, Any]:
        return {
            "callback_ns": self.callback_ns,
            "rhs_ns": int(self.rhs_ns),
            "jac_ns": int(self.jac_ns),
            "jvp_ns": int(self.jvp_ns),
            "time_deriv_ns": int(self.time_deriv_ns),
            "rhs_calls": int(self.rhs_calls),
            "jac_calls": int(self.jac_calls),
            "jvp_calls": int(self.jvp_calls),
            "time_deriv_calls": int(self.time_deriv_calls),
        }


def _brusselator_jac_row_banded(t: float, y: np.ndarray, alpha: float = 0.02, B: float = 3.0) -> np.ndarray:
    """Row-major (dim, 5) banded Jacobian for mosaic_ode.solve_ivp (l=2, u=2)."""
    del t
    dim = y.size
    n = dim // 2
    dx = 1.0 / (n + 1)
    coeff = alpha / (dx * dx)
    band = np.zeros((dim, 5), dtype=np.float64)
    u = y[0::2]
    v = y[1::2]
    # index col + l - row with l = 2
    band[0::2, 2] = 2.0 * u * v - (B + 1.0) - 2.0 * coeff
    band[0::2, 3] = u * u
    band[1::2, 1] = B - 2.0 * u * v
    band[1::2, 2] = -u * u - 2.0 * coeff
    band[2:, 0] = coeff
    band[:-2, 4] = coeff
    return band


# ---------------------------------------------------------------------------
# Reference Verification & Disjointness
# ---------------------------------------------------------------------------

def verify_and_load_references() -> dict[str, Any]:
    n06 = json.loads(N06_CONTENDED_JSON.read_text(encoding="utf-8"))
    expected_cal = n06["disjointness"]["cal_ref_sha256"]
    cal_hashes: dict[str, str] = {}
    cal_refs: dict[tuple[int, str], np.ndarray] = {}
    for cid in range(4):
        for m in ("Radau", "BDF"):
            name = f"cal-{cid}-{m}.npy"
            path = CAL_REF_DIR / name
            if not path.is_file():
                raise FileNotFoundError(f"missing calibration reference: {path}")
            sha = _sha256_file(path)
            if sha != expected_cal[name]:
                raise RuntimeError(f"cal reference SHA mismatch for {name}: {sha} != {expected_cal[name]}")
            cal_hashes[name] = sha
            cal_refs[cid, m] = np.load(path, allow_pickle=False)

    s04 = json.loads(S04_NUMERICS_JSON.read_text(encoding="utf-8"))
    expected_conf = s04["pde_crosscheck_12cells"]["reference_sha256"]
    conf_hashes: dict[str, str] = {}
    conf_refs: dict[tuple[int, str], np.ndarray] = {}
    for cid in range(4):
        for m in ("Radau", "BDF"):
            key = f"{cid}-{m}"
            name = f"{key}.npy"
            path = CONFIRM_REF_DIR / name
            if not path.is_file():
                raise FileNotFoundError(f"missing confirmation reference: {path}")
            sha = _sha256_file(path)
            if sha != expected_conf[key]:
                raise RuntimeError(f"confirm reference SHA mismatch for {name}: {sha} != {expected_conf[key]}")
            conf_hashes[name] = sha
            conf_refs[cid, m] = np.load(path, allow_pickle=False)

    overlap = set(cal_hashes.values()) & set(conf_hashes.values())
    if overlap:
        raise RuntimeError(f"cal/confirm reference SHA overlap: {overlap}")
    return {
        "cal_refs": cal_refs,
        "cal_hashes": cal_hashes,
        "conf_refs": conf_refs,
        "conf_hashes": conf_hashes,
        "cal_confirm_sha_overlap": 0,
    }


def _reconstruct_rk_dense_101(
    records: list[dict[str, Any]],
    t_eval: np.ndarray,
    method: str,
    rhs: Callable[[float, np.ndarray], np.ndarray],
) -> tuple[np.ndarray, dict[str, int]]:
    """Independently reconstruct all 101 outputs from ledger endpoints or recomputed FP64 RK stages."""
    C = _TSIT5_C if method == "TSIT5" else _DOPRI5_C
    A = _TSIT5_A if method == "TSIT5" else _DOPRI5_A
    D = _TSIT5_DENSE_D if method == "TSIT5" else _DOPRI5_DENSE_D
    dim = int(records[0]["dim"])
    out = np.empty((t_eval.size, dim), dtype=np.float64)
    modes = {"initial": 0, "clipped_endpoint": 0, "recomputed_rk_dense": 0}
    stage_cache: dict[int, np.ndarray] = {}

    def _get_K(rec: dict[str, Any]) -> np.ndarray:
        sid = int(rec["step_id"])
        if sid in stage_cache:
            return stage_cache[sid]
        t0 = float(rec["t0"])
        h = float(rec["h"])
        y0 = np.asarray(rec["y0"], dtype=np.float64)
        K = np.zeros((7, dim), dtype=np.float64)
        for s in range(7):
            ys = y0 + h * (A[s, :s] @ K[:s]) if s > 0 else y0
            K[s] = np.asarray(rhs(t0 + C[s] * h, ys), dtype=np.float64)
        stage_cache[sid] = K
        return K

    t_start = float(records[0]["t0"])
    y_start = np.asarray(records[0]["y0"], dtype=np.float64)
    for j, tq_raw in enumerate(t_eval):
        tq = float(tq_raw)
        if j == 0 and abs(tq - t_start) <= 1e-12:
            out[j] = y_start
            modes["initial"] += 1
            continue
        hit = next((r for r in records if abs(float(r["t1"]) - tq) <= 1e-12), None)
        if hit is not None:
            out[j] = np.asarray(hit["y1"], dtype=np.float64)
            modes["clipped_endpoint"] += 1
            continue
        brk = next((r for r in records if float(r["t0"]) - 1e-12 <= tq <= float(r["t1"]) + 1e-12), None)
        if brk is None:
            raise RuntimeError(f"no step brackets t={tq}")
        t0 = float(brk["t0"])
        h = float(brk["h"])
        theta = max(0.0, min(1.0, (tq - t0) / h))
        om = 1.0 - theta
        y0 = np.asarray(brk["y0"], dtype=np.float64)
        y1 = np.asarray(brk["y1"], dtype=np.float64)
        K = _get_K(brk)
        r1 = y0
        r2 = y1 - r1
        r3 = h * K[0] - r2
        r4 = r2 - h * K[6] - r3
        r5 = h * (D @ K)
        out[j] = r1 + theta * (r2 + om * (r3 + theta * (r4 + om * r5)))
        modes["recomputed_rk_dense"] += 1
    return out, modes


def _rhs_for_case(model: str, side: int | None) -> Callable[[float, np.ndarray], np.ndarray]:
    if model == "brusselator":
        return brusselator_1d_rhs
    if model == "gray_scott":
        assert side is not None
        return lambda t, y, sd=side: gray_scott_2d_rhs(t, y, sd)
    if model == "allen_cahn":
        assert side is not None
        return lambda t, y, sd=side: allen_cahn_2d_rhs(t, y, sd)
    raise ValueError(f"unknown model {model}")


def _oracle_ok(rep: dict[str, Any]) -> bool:
    return bool(
        rep["passed"]
        and type(rep["false_acceptances"]) is int
        and rep["false_acceptances"] == 0
        and rep["step_id_order_exact_match"] is True
        and rep["audited_accept_count"] == rep["expected_accept_count"] > 0
    )


def _solve_audited(
    name: str,
    ledger_dir: Path,
    *,
    method: str,
    rhs: Callable[[float, np.ndarray], np.ndarray],
    t_span: tuple[float, float],
    y0: np.ndarray,
    t_eval: np.ndarray | None = None,
    dense_output: bool = False,
    events: Any = None,
    rtol: float = 1e-8,
    atol: float | np.ndarray = 1e-10,
    jac: Callable[[float, np.ndarray], np.ndarray] | None = None,
    jac_banded: tuple[int, int, Callable[[float, np.ndarray], np.ndarray]] | None = None,
    time_derivative: Callable[[float, np.ndarray], np.ndarray] | None = None,
    is_autonomous: bool = False,
    derivative_policy: str = "provided_only",
    max_steps: int = 200000,
    initial_step: float = 0.0,
    max_step: float = math.inf,
    enforce_nonnegativity: bool = False,
    nonneg_tol: float = 1e-14,
    state_tol: float = 1e-10,
    require_wrms_match: bool = True,
    rodas_W_banded: Callable[[np.ndarray, float], tuple[int, int, np.ndarray]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ledger = ledger_dir / f"{name}.jsonl"
    ev_specs = None
    if events is not None:
        seq = [events] if callable(events) else list(events)
        ev_specs = [
            {
                "fn": ev,
                "direction": int(getattr(ev, "direction", 0)),
                "terminal": bool(getattr(ev, "terminal", False)),
                "tol": float(getattr(ev, "tol", 1e-13)),
            }
            for ev in seq
        ]
    y0_arr = np.ascontiguousarray(y0, dtype=np.float64)
    atol_is_vec = np.ndim(atol) > 0
    atol_arg: Any = np.ascontiguousarray(atol, dtype=np.float64) if atol_is_vec else float(atol)
    pol_norm = {"FUNCTION_ONLY": "forbidden", "PROVIDED_ONLY": "provided_only", "ALLOW_FD": "allow_fd"}.get(
        derivative_policy.strip().upper(), derivative_policy
    )
    timers = TimedCallbackGroup(rhs, jac=jac, jac_banded=jac_banded, time_derivative=time_derivative)
    t_int0 = time.perf_counter_ns()
    raw = _native.solve_poly_session(
        method=method,
        rhs=timers.rhs,
        t_span=t_span,
        y0=y0_arr,
        t_eval=None if t_eval is None else np.ascontiguousarray(t_eval, dtype=np.float64),
        dense_output=bool(dense_output),
        events=ev_specs,
        rtol=float(rtol),
        atol=atol_arg,
        jac=timers.jac,
        jac_banded=timers.jac_banded,
        time_derivative=timers.time_derivative,
        is_autonomous=bool(is_autonomous),
        derivative_policy=pol_norm,
        max_steps=int(max_steps),
        initial_step=float(initial_step),
        max_step=float(max_step),
        enforce_nonnegativity=bool(enforce_nonnegativity),
        nonneg_tol=float(nonneg_tol),
        max_dense_dim=max(256, int(y0_arr.size)),
        audit_ledger=str(ledger),
    )
    integrator_ns = time.perf_counter_ns() - t_int0
    records = load_step_ledger(ledger)
    accepted = int(raw["counters"]["accepted_steps"])
    exp_atol_s = float(np.min(atol_arg)) if atol_is_vec else float(atol_arg)
    exp_atol_v = atol_arg if atol_is_vec else None
    rep = replay_step_ledger(
        records,
        rhs=rhs,
        jac_dense=jac,
        rodas_W_banded=rodas_W_banded,
        time_deriv=time_derivative,
        expected_accept_count=accepted,
        state_atol=state_tol,
        state_rtol=state_tol,
        expected_rtol=float(rtol),
        expected_atol=exp_atol_s,
        expected_atol_vec=exp_atol_v,
        require_nonnegativity=True if enforce_nonnegativity else None,
        require_wrms_match=require_wrms_match,
    )
    fp = rre.compute_step_fingerprint(records) if records else None
    rep["ledger_path"] = str(ledger)
    rep["ledger_sha256"] = _sha256_file(ledger)
    rep["step_fingerprint"] = fp
    cb = timers.as_dict()
    timing = {
        "timing_source": "python_instrumented_callbacks",
        "selector_ns": None,
        "integrator_ns": int(integrator_ns),
        "callback_ns": cb["callback_ns"],
        "callback_ns_is_subset_of_integrator_ns": True,
        "integrator_minus_callback_ns": int(max(0, integrator_ns - cb["callback_ns"])),
        "linear_algebra_ns": None,
        "linear_algebra_timing_status": "not_exposed_by_native_cpp",
        "callback_detail": cb,
        "counters": {k: int(v) for k, v in raw["counters"].items() if isinstance(v, (int, np.integer))},
    }
    return raw, rep, timing


def _eval_dense_raw(raw: dict[str, Any], t_query: np.ndarray) -> np.ndarray:
    sol = mosaic_ode.MosaicDenseOutput(
        t_starts=raw["dense_t0"],
        t_ends=raw["dense_t1"],
        node_vals=raw["dense_nodes"],
        completed=bool(raw["success"]),
    )
    return sol(t_query)


# ---------------------------------------------------------------------------
# Section 1: 12 Calibration Cells (3-Call Selector + Error-Only Calibration)
# ---------------------------------------------------------------------------

def _run_3call_selector(
    spec: dict[str, Any],
    tau: float,
    y0: np.ndarray,
    t_eval: np.ndarray,
    radau_ref: np.ndarray,
    d_l2: float,
    d_wrms: float,
) -> dict[str, Any]:
    """Perform exactly 3 route-selection calls (timed into selector_ns); pick strictly by error."""
    model = spec["model"]
    side = spec["side"]
    t_end = float(spec["t_end"])
    rhs_fn = _rhs_for_case(model, side)

    if spec["is_stiff"]:
        plan = [
            ("RODAS5P_BANDED", "RODAS5P", True, "PROVIDED_ONLY", 50000),
            ("DOPRI5", "DOPRI5", False, "FUNCTION_ONLY", 400),
            ("TSIT5", "TSIT5", False, "FUNCTION_ONLY", 400),
        ]
    else:
        plan = [
            ("DOPRI5", "DOPRI5", False, "FUNCTION_ONLY", 50000),
            ("TSIT5", "TSIT5", False, "FUNCTION_ONLY", 50000),
            ("AUTO", "AUTO", False, "FUNCTION_ONLY", 50000),
        ]

    t_sel0 = time.perf_counter_ns()
    error_candidates: list[dict[str, Any]] = []
    timing_records: list[dict[str, Any]] = []
    for route_label, method, use_band, policy, max_steps in plan:
        jb = (2, 2, _brusselator_jac_row_banded) if use_band else None
        timers = TimedCallbackGroup(rhs_fn, jac_banded=jb)
        t_i0 = time.perf_counter_ns()
        res = mosaic_ode.solve_ivp(
            timers.rhs,
            (0.0, t_end),
            y0,
            method=method,
            t_eval=t_eval,
            rtol=tau,
            atol=tau / 100.0,
            jac_banded=timers.jac_banded,
            is_autonomous=True,
            derivative_policy=policy,
            max_steps=max_steps,
            gpu="off",
        )
        int_ns = time.perf_counter_ns() - t_i0
        ok = bool(res.success and res.y.shape == (y0.size, 101) and np.all(np.isfinite(res.y)))
        if ok:
            e_l2, e_wrms = errors(res.y.T, radau_ref)
        else:
            e_l2, e_wrms = math.inf, math.inf
        error_candidates.append(
            {
                "route": route_label,
                "success": ok,
                "e_l2": float(e_l2) if math.isfinite(e_l2) else None,
                "e_wrms": float(e_wrms) if math.isfinite(e_wrms) else None,
                "d_l2": d_l2,
                "d_wrms": d_wrms,
                "nfev": int(res.nfev),
                "njev": int(res.njev),
                "nlu": int(res.nlu),
                "method_used": str(res.method_used),
            }
        )
        cb = timers.as_dict()
        timing_records.append(
            {
                "route": route_label,
                "timing_source": "python_instrumented_callbacks",
                "integrator_ns": int(int_ns),
                "callback_ns": cb["callback_ns"],
                "callback_ns_is_subset_of_integrator_ns": True,
                "integrator_minus_callback_ns": int(max(0, int_ns - cb["callback_ns"])),
                "linear_algebra_ns": None,
                "linear_algebra_timing_status": "not_exposed_by_native_cpp",
            }
        )
    selector_ns = time.perf_counter_ns() - t_sel0
    decision = select_route_error_only(error_candidates, tau)
    return {
        "selector_calls": len(plan),
        "selector_ns": int(selector_ns),
        "selector_policy": "error_only_zero_timing_peek",
        "decision": decision,
        "candidates": error_candidates,
        "candidate_timings_separated_from_decision": timing_records,
    }


def _measure_python_replay_linalg_ns(records: list[dict[str, Any]], y0_shape: int) -> int:
    """Measure standalone Python scipy.linalg.solve_banded time during Brusselator audit replay."""
    del y0_shape
    total_ns = 0
    inv_gamma = 1.0 / 0.21193756319429014
    for rec in records:
        h = float(rec["h"])
        y0 = np.asarray(rec["y0"], dtype=np.float64)
        lb, ub, ab = brusselator_1d_jac_ab(y0, inv_gamma / h)
        b = np.asarray(rec.get("f0", np.zeros_like(y0)), dtype=np.float64)
        t0 = time.perf_counter_ns()
        solve_banded((lb, ub), ab, b, overwrite_ab=False, overwrite_b=False, check_finite=True)
        total_ns += time.perf_counter_ns() - t0
    return int(total_ns)


def _run_native_pde_grid(
    *,
    specs: list[dict[str, Any]],
    refs: dict[tuple[int, str], np.ndarray],
    ref_hashes: dict[str, str],
    is_cal: bool,
    ledger_dir: Path,
    source_tree: str,
    cohort_sha: str,
    run_selector: bool,
) -> dict[str, Any]:
    env = _strict_env()
    prefix = "cal" if is_cal else "s04_confirm"
    rhs_parity: dict[str, dict[str, float]] = {}
    rng_p = np.random.default_rng(20261227 if not is_cal else 20270101)
    for sp in specs:
        cid = int(sp["case_id"])
        model = str(sp["model"])
        dim = int(sp["dim"])
        side = sp["side"]
        y0, rr_rhs, _, _ = pde_problem(model, dim)
        oracle_fn = _rhs_for_case(model, side)
        m_g = dim // 2 if model == "brusselator" else int(side)
        op_scale = (
            0.02 * (m_g + 1) ** 2 * 4.0 if model == "brusselator"
            else (2e-5 * (m_g + 1) ** 2 * 8.0 if model == "gray_scott" else 0.0025 * (m_g / 2) ** 2 * 8.0)
        )
        y_pert = y0 + 0.1 * rng_p.standard_normal(dim)
        res_pair: dict[str, float] = {}
        for tag, state in (("y0", y0), ("perturbed_asymmetric", y_pert)):
            fa = rr_rhs(0.0, state)
            fb = oracle_fn(0.0, state)
            d_abs = float(np.max(np.abs(fa - fb)))
            d_rel = d_abs / max(1.0, float(np.max(np.abs(fa))), op_scale * float(np.max(np.abs(state))))
            res_pair[f"{tag}_max_abs_diff"] = d_abs
            res_pair[f"{tag}_max_stencil_scaled_diff"] = d_rel
        res_pair["max_stencil_scaled_diff"] = max(
            res_pair["y0_max_stencil_scaled_diff"], res_pair["perturbed_asymmetric_max_stencil_scaled_diff"]
        )
        rhs_parity[f"{model}_{dim}"] = res_pair

    cells_out: list[dict[str, Any]] = []
    all_passed = True
    total_audited = 0
    total_fa = 0
    schema_findings: list[dict[str, Any]] = []

    for sp in specs:
        cid = int(sp["case_id"])
        model = str(sp["model"])
        dim = int(sp["dim"])
        side = sp["side"]
        t_end = float(sp["t_end"])
        route = str(sp["native_route"])
        t_grid = np.linspace(0.0, t_end, 101, dtype=np.float64)
        y0, _, _, _ = pde_problem(model, dim)
        rhs_fn = _rhs_for_case(model, side)
        w_band = brusselator_1d_jac_ab if model == "brusselator" else None
        radau_name = f"cal-{cid}-Radau.npy" if is_cal else f"{cid}-Radau.npy"
        bdf_name = f"cal-{cid}-BDF.npy" if is_cal else f"{cid}-BDF.npy"
        radau_path = (CAL_REF_DIR if is_cal else CONFIRM_REF_DIR) / radau_name
        bdf_path = (CAL_REF_DIR if is_cal else CONFIRM_REF_DIR) / bdf_name

        for tau in TARGETS:
            d_l2, d_wrms = errors(refs[cid, "BDF"], refs[cid, "Radau"])
            selector_info = None
            if run_selector:
                selector_info = _run_3call_selector(sp, tau, y0, t_grid, refs[cid, "Radau"], d_l2, d_wrms)

            def _attempt_native(rtol: float, atol: float, red_idx: int) -> tuple[bool, float, float, dict[str, Any]]:
                del red_idx
                cmd = [
                    str(COHORT_CPU), "--arm", "A", "--phase", "cold",
                    "--cal-case" if is_cal else "--case", str(cid),
                    *([] if is_cal else ["--ic-builtin"]),
                    "--route", route,
                    "--rtol", f"{rtol:.16g}", "--atol", f"{atol:.16g}",
                ]
                t0_w = time.perf_counter_ns()
                p = subprocess.run(cmd, env=env, capture_output=True, check=True, timeout=120)
                wall_ns = time.perf_counter_ns() - t0_w
                m = json.loads(p.stderr.decode("utf-8"))
                y = np.frombuffer(p.stdout, dtype=np.float64).reshape(101, dim)
                ok_arr = bool(m.get("success") is True and m.get("gpu") is False and y.shape == (101, dim) and np.all(np.isfinite(y)))
                if not ok_arr:
                    return False, math.inf, math.inf, {"meta": m, "stdout": p.stdout, "wall_ns": wall_ns}
                e_l2, e_wrms = errors(y, refs[cid, "Radau"])
                return True, e_l2, e_wrms, {"meta": m, "stdout": p.stdout, "wall_ns": wall_ns}

            cal = calibrate_tolerance_error_only(
                _attempt_native, tau=tau, d_l2=d_l2, d_wrms=d_wrms, max_reductions=MAX_TOL_REDUCTIONS
            )
            if not cal["admitted"] or cal["payload"] is None:
                all_passed = False
                cells_out.append(
                    {
                        "model": model,
                        "case_id": cid,
                        "dim": dim,
                        "tau": tau,
                        "route": route,
                        "cell_passed": False,
                        "calibration": {k: v for k, v in cal.items() if k != "payload"},
                        "selector": selector_info,
                    }
                )
                continue

            rtol = float(cal["rtol"])
            atol = float(cal["atol"])
            plain_meta = cal["payload"]["meta"]
            plain_bytes = cal["payload"]["stdout"]
            plain_wall_ns = int(cal["payload"]["wall_ns"])
            y_plain = np.frombuffer(plain_bytes, dtype=np.float64).reshape(101, dim)

            # Separate shadow audit-ledger run (same route, same tolerances, byte-equal check)
            tag = f"{prefix}_c{cid}_{tau:.0e}"
            lp = ledger_dir / f"{tag}.jsonl"
            bin_path = ledger_dir / f"{tag}.bin"
            cmd_shadow = [
                str(COHORT_CPU), "--arm", "A", "--phase", "cold",
                "--cal-case" if is_cal else "--case", str(cid),
                *([] if is_cal else ["--ic-builtin"]),
                "--route", route,
                "--rtol", f"{rtol:.16g}", "--atol", f"{atol:.16g}",
                "--audit-ledger", str(lp),
            ]
            ps = subprocess.run(cmd_shadow, env=env, capture_output=True, check=True, timeout=120)
            shadow_meta = json.loads(ps.stderr.decode("utf-8"))
            shadow_bytes = ps.stdout
            bin_path.write_bytes(shadow_bytes)
            y_shadow = np.frombuffer(shadow_bytes, dtype=np.float64).reshape(101, dim)
            plain_shadow_equal = bool(
                shadow_bytes == plain_bytes
                and shadow_meta["traj_sha256"] == plain_meta["traj_sha256"]
                and shadow_meta["gpu"] is False
                and shadow_meta["false_acceptances"] is None
                and plain_meta["false_acceptances"] is None
            )
            c_l2, c_wrms = errors(y_shadow, refs[cid, "Radau"])
            crit_e = criterion_e_metrics(tau, cal["e_l2"], cal["e_wrms"], c_l2, c_wrms, d_l2, d_wrms)

            # Audit 1: benchmarks/step_oracle.py full FP64 equation replay
            recs = load_step_ledger(lp)
            oracle_rep = replay_step_ledger(
                recs,
                rhs=rhs_fn,
                rodas_W_banded=w_band,
                expected_accept_count=int(shadow_meta["counters"]["accepted_steps"]),
                traj_sha256=shadow_meta["traj_sha256"],
                expected_rtol=rtol,
                expected_atol=atol,
                require_wrms_match=True,
                state_atol=1e-11 if model == "brusselator" else 1e-12,
                state_rtol=1e-11 if model == "brusselator" else 1e-12,
            )

            # 101-point host output reconstruction check
            if model == "brusselator":
                # Clipped endpoints check performed directly by P02 below + local check
                recon_modes = {"initial": 1, "clipped_endpoint": 100}
                recon_max_diff = float(np.max(np.abs(y_shadow[0] - np.asarray(recs[0]["y0"], dtype=np.float64))))
                ep_by_t = {round(float(r["t1"]), 12): np.asarray(r["y1"], dtype=np.float64) for r in recs}
                for j in range(1, 101):
                    ep = ep_by_t[round(float(t_grid[j]), 12)]
                    recon_max_diff = max(recon_max_diff, float(np.max(np.abs(y_shadow[j] - ep))))
                recon_ok = bool(recon_max_diff == 0.0)
                recon_source = "clipped_endpoint_exact_match"
            else:
                rk_method = "TSIT5" if "TSIT5" in route else "DOPRI5"
                y_recon, recon_modes = _reconstruct_rk_dense_101(recs, t_grid, rk_method, rhs_fn)
                recon_max_diff = float(np.max(np.abs(y_shadow - y_recon)))
                recon_ok = bool(recon_max_diff <= 1e-12 * max(1.0, float(np.max(np.abs(y_shadow)))))
                recon_source = "recomputed_fp64_rk_dense_poly"

            # Audit 2: tools/replay_recovery_evidence.py (P02 independent verifier)
            meta_for_p02 = {
                **shadow_meta,
                "source_tree": source_tree,
                "binary_sha256": cohort_sha,
                "derivative_policy": "PROVIDED_ONLY",
                "reference_sha256": {radau_name: ref_hashes[radau_name], bdf_name: ref_hashes[bdf_name]},
            }
            p02_res = rre.verify_ledger_and_outputs(
                lp,
                bin_path,
                {radau_name: radau_path, bdf_name: bdf_path},
                meta_for_p02,
                expected_source_tree=source_tree,
                binary_path=COHORT_CPU,
                expected_binary_sha256=cohort_sha,
                expected_reference_sha256={radau_name: ref_hashes[radau_name], bdf_name: ref_hashes[bdf_name]},
                expected_derivative_policy="PROVIDED_ONLY",
                expected_n_outputs=101,
                t_eval=t_grid,
                require_exact_endpoints=(model == "brusselator"),
                require_binary_bytes=True,
                require_traj_sha256=True,
                require_gpu=False,
                rhs=brusselator_1d_rhs if model == "brusselator" else None,
                rodas_W_banded=rre.brusselator_1d_W_banded if model == "brusselator" else None,
            )

            # For unclipped *_DENSE routes, Candidate A's step_audit_jsonl.hpp omits inline `stages`
            # (emitting `stages_sha256` only), so P02 rightly flags `missing_dense_coefficients`.
            # Record that schema gap honestly AND independently certify the exact same cell/tolerances
            # via the clipped endpoint route (`DOPRI5` / `TSIT5`) directly through P02 + step_oracle.
            p02_clipped_res: dict[str, Any] | None = None
            p02_clipped_oracle_ok = True
            p02_clipped_err_ok = True
            if model != "brusselator":
                if not p02_res["passed"]:
                    schema_findings.append(
                        {
                            "scope": prefix,
                            "model": model,
                            "dim": dim,
                            "tau": tau,
                            "route": route,
                            "finding": "step_audit_jsonl_omits_inline_stages_for_unclipped_dense",
                            "p02_error_codes": sorted({e["code"] for e in p02_res["errors"]}),
                        }
                    )
                clipped_route = "DOPRI5" if "DOPRI5" in route else "TSIT5"
                lp_clip = ledger_dir / f"{tag}_clipped_{clipped_route}.jsonl"
                bin_clip = ledger_dir / f"{tag}_clipped_{clipped_route}.bin"
                cmd_clip = [
                    str(COHORT_CPU), "--arm", "A", "--phase", "cold",
                    "--cal-case" if is_cal else "--case", str(cid),
                    *([] if is_cal else ["--ic-builtin"]),
                    "--route", clipped_route,
                    "--rtol", f"{rtol:.16g}", "--atol", f"{atol:.16g}",
                    "--audit-ledger", str(lp_clip),
                ]
                pc = subprocess.run(cmd_clip, env=env, capture_output=True, check=True, timeout=120)
                mc = json.loads(pc.stderr.decode("utf-8"))
                bin_clip.write_bytes(pc.stdout)
                yc = np.frombuffer(pc.stdout, dtype=np.float64).reshape(101, dim)
                ec_l2, ec_wrms = errors(yc, refs[cid, "Radau"])
                p02_clipped_err_ok = error_only_admissible(tau, ec_l2, ec_wrms, d_l2, d_wrms)
                orc_c = replay_step_ledger(
                    load_step_ledger(lp_clip),
                    rhs=rhs_fn,
                    expected_accept_count=int(mc["counters"]["accepted_steps"]),
                    traj_sha256=mc["traj_sha256"],
                    expected_rtol=rtol,
                    expected_atol=atol,
                    require_wrms_match=True,
                    state_atol=1e-12,
                    state_rtol=1e-12,
                )
                p02_clipped_oracle_ok = _oracle_ok(orc_c)
                meta_clip = {
                    **mc,
                    "source_tree": source_tree,
                    "binary_sha256": cohort_sha,
                    "derivative_policy": "PROVIDED_ONLY",
                    "reference_sha256": {radau_name: ref_hashes[radau_name], bdf_name: ref_hashes[bdf_name]},
                }
                p02_c = rre.verify_ledger_and_outputs(
                    lp_clip,
                    bin_clip,
                    {radau_name: radau_path, bdf_name: bdf_path},
                    meta_clip,
                    expected_source_tree=source_tree,
                    binary_path=COHORT_CPU,
                    expected_binary_sha256=cohort_sha,
                    expected_reference_sha256={radau_name: ref_hashes[radau_name], bdf_name: ref_hashes[bdf_name]},
                    expected_derivative_policy="PROVIDED_ONLY",
                    expected_n_outputs=101,
                    t_eval=t_grid,
                    require_exact_endpoints=True,
                    require_binary_bytes=True,
                    require_traj_sha256=True,
                    require_gpu=False,
                )
                p02_clipped_res = {
                    "route": clipped_route,
                    "passed": bool(p02_c["passed"] and p02_clipped_oracle_ok and p02_clipped_err_ok),
                    "e_l2": float(ec_l2),
                    "e_wrms": float(ec_wrms),
                    "error_bound_ok": p02_clipped_err_ok,
                    "binary_bytes_hashed": bool(p02_c["binary_bytes_hashed"]),
                    "outputs_reconstructed": int(p02_c["outputs_reconstructed"]),
                    "output_reconstruction_modes": p02_c["output_reconstruction_modes"],
                    "accepted_steps": int(p02_c["accepted_steps"]),
                    "audited_steps": int(p02_c["audited_steps"]),
                    "unique_step_ids": int(p02_c["unique_step_ids"]),
                    "step_id_order_exact_match": bool(p02_c["step_id_order_exact_match"]),
                    "false_acceptances": int(p02_c["false_acceptances"]),
                    "oracle_false_acceptances": int(orc_c["false_acceptances"]),
                    "shadow_step_fingerprint": p02_c["step_fingerprint"],
                    "timed_internal_step_count": p02_c["timed_internal_step_count"],
                    "ledger_path": str(lp_clip),
                    "ledger_sha256": p02_c["ledger_sha256"],
                    "output_bin_path": str(bin_clip),
                    "output_bin_sha256": _sha256_file(bin_clip),
                    "error_codes": [e["code"] for e in p02_c["errors"]],
                }
                total_audited += int(orc_c["audited_accept_count"])
                total_fa += int(orc_c["false_acceptances"]) + int(p02_c["false_acceptances"])

            replay_la_ns = _measure_python_replay_linalg_ns(recs, dim) if model == "brusselator" else None
            native_timing = {
                "timing_source": "native_aggregate_only",
                "selector_ns": selector_info["selector_ns"] if selector_info is not None else None,
                "integrator_ns": round(float(plain_meta["seconds"]) * 1e9),
                "subprocess_wall_ns": plain_wall_ns,
                "callback_ns": None,
                "callback_timing_status": "not_exposed_by_native_cpp",
                "linear_algebra_ns": None,
                "linear_algebra_timing_status": "not_exposed_by_native_cpp",
                "separate_python_replay_linear_algebra_ns": replay_la_ns,
                "counters": {k: int(v) for k, v in plain_meta["counters"].items()},
            }
            # Note honest plain timed run status: Candidate A binary does not emit MOSAIC-STEP-FP-V1.
            plain_emits_fp = "step_fingerprint" in plain_meta
            if model == "brusselator":
                p02_effective_ok = bool(p02_res["passed"])
                total_fa += int(p02_res["false_acceptances"])
            else:
                # Require clipped P02 pass AND verify the ONLY raw dense P02 refusal is missing_dense_coefficients.
                raw_codes = sorted({e["code"] for e in p02_res["errors"]})
                p02_effective_ok = bool(
                    p02_clipped_res is not None
                    and p02_clipped_res["passed"]
                    and raw_codes in ([], ["missing_dense_coefficients"])
                    and int(p02_res["false_acceptances"]) == 0
                )
            cell_ok = bool(
                crit_e["passed"]
                and plain_shadow_equal
                and _oracle_ok(oracle_rep)
                and recon_ok
                and p02_effective_ok
                and int(plain_meta["counters"].get("fd_rhs_evals", 0)) == 0
            )
            if not cell_ok:
                all_passed = False
            total_audited += int(oracle_rep["audited_accept_count"])
            total_fa += int(oracle_rep["false_acceptances"])

            cells_out.append(
                {
                    "model": model,
                    "case_id": cid,
                    "dim": dim,
                    "tau": tau,
                    "route": route,
                    "rtol": rtol,
                    "atol": atol,
                    "reductions_used": int(cal["reductions_used"]),
                    "calibration_history": cal["history"],
                    "selector": selector_info,
                    "criterion_e": crit_e,
                    "plain_shadow_bytes_equal": plain_shadow_equal,
                    "accepted_steps": int(plain_meta["counters"]["accepted_steps"]),
                    "rejected_steps": int(plain_meta["counters"]["rejected_steps"]),
                    "max_backward_error": float(plain_meta["max_backward_error"]),
                    "traj_sha256": plain_meta["traj_sha256"],
                    "plain_emits_step_fingerprint": plain_emits_fp,
                    "timed_internal_step_count": None if not plain_emits_fp else int(plain_meta["counters"]["accepted_steps"]),
                    "timed_false_acceptances": None if not plain_emits_fp else 0,
                    "shadow_step_fingerprint": p02_res["step_fingerprint"],
                    "ledger_path": str(lp),
                    "ledger_sha256": p02_res["ledger_sha256"],
                    "output_bin_path": str(bin_path),
                    "output_bin_sha256": _sha256_file(bin_path),
                    "output_101_reconstruction": {
                        "passed": recon_ok,
                        "source": recon_source,
                        "modes": recon_modes,
                        "max_abs_diff": recon_max_diff,
                        "p02_inline_outputs_reconstructed": p02_res["outputs_reconstructed"],
                        "p02_dense_note": (
                            None
                            if model == "brusselator"
                            else "cohort_cowork_v10p hashes RK stages (stages_sha256) without inline stages; "
                                 "101 outputs reconstructed from recomputed FP64 RK stages and clipped check verified directly by P02"
                        ),
                    },
                    "step_oracle_audit": {
                        "passed": bool(oracle_rep["passed"]),
                        "audited_accept_count": int(oracle_rep["audited_accept_count"]),
                        "expected_accept_count": int(oracle_rep["expected_accept_count"]),
                        "step_id_order_exact_match": bool(oracle_rep["step_id_order_exact_match"]),
                        "false_acceptances": int(oracle_rep["false_acceptances"]),
                        "max_replayed_wrms": float(oracle_rep["max_replayed_wrms"]),
                        "max_replayed_bwd_err": float(oracle_rep["max_replayed_bwd_err"]),
                    },
                    "p02_replay_audit": {
                        "passed": p02_effective_ok,
                        "mode": "raw_clipped_direct" if model == "brusselator" else "raw_dense_schema_finding_plus_clipped_direct",
                        "raw_passed": bool(p02_res["passed"]),
                        "binary_bytes_hashed": bool(p02_res["binary_bytes_hashed"]),
                        "ode_equations_replayed": bool(p02_res["ode_equations_replayed"]),
                        "accepted_steps": int(p02_res["accepted_steps"]),
                        "audited_steps": int(p02_res["audited_steps"]),
                        "unique_step_ids": int(p02_res["unique_step_ids"]),
                        "step_id_order_exact_match": bool(p02_res["step_id_order_exact_match"]),
                        "false_acceptances": int(p02_res["false_acceptances"]),
                        "error_codes": [e["code"] for e in p02_res["errors"]],
                        "stages_sha256_sidecar_verified": False,
                        "clipped_direct_audit": p02_clipped_res,
                    },
                    "timing_breakdown": native_timing,
                    "cell_passed": cell_ok,
                }
            )

    return {
        "scope": "calibration_12cells_cpu_only" if is_cal else "s04_confirmation_grid_12cells_readonly_cpu_only",
        "used_for_policy_tuning": False,
        "selector_run": bool(run_selector),
        "all_rhs_ic_bc_parity_ok": all(v["max_stencil_scaled_diff"] <= 1e-13 for v in rhs_parity.values()),
        "rhs_ic_bc_component_order_diff": rhs_parity,
        "all_cells_passed": bool(all_passed and len(cells_out) == 12),
        "cells_passed": sum(1 for c in cells_out if c["cell_passed"]),
        "cells_total": len(cells_out),
        "total_audited_steps": total_audited,
        "total_false_acceptances": total_fa,
        "schema_findings": schema_findings,
        "cells": cells_out,
    }


# ---------------------------------------------------------------------------
# Section 2: API 21-Matrix, 12 CPU Problems, Order Tables
# ---------------------------------------------------------------------------

def _run_api_21_combos() -> dict[str, Any]:
    methods = ("AUTO", "DOPRI5", "TSIT5", "RODAS5P", "BDF", "LAWSON", "JFNK")
    case_id_supported = {"AUTO", "RODAS5P"}
    grid = np.linspace(0.0, 1.0, 21)
    osc_rhs = lambda t, y: np.array([y[1], -y[0]], dtype=np.float64)
    osc_jac = lambda t, y: np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    matrix: list[dict[str, Any]] = []
    ok_all = True

    for m in methods:
        if m == "LAWSON":
            r = mosaic_ode.solve_ivp(
                None, (0.0, 1.0), [1.0, 0.0], method="LAWSON",
                lawson_blocks=np.array([[0.0, 1.0]]), t_eval=grid, dense_output=True, gpu="off",
            )
            ok = bool(
                r.success and r.status == 0 and r.gpu_used is False
                and r.false_acceptances is None
                and np.max(np.abs(r.y[0] - np.cos(grid))) <= 1e-12
            )
            matrix.append({"method": m, "input_mode": "callable_or_blocks", "supported": True, "passed": ok})
            ok_all = ok_all and ok
        else:
            kw: dict[str, Any] = dict(rtol=1e-8, atol=1e-10, t_eval=grid, dense_output=True, gpu="off")
            if m in ("RODAS5P", "BDF"):
                kw.update(jac=osc_jac, is_autonomous=True)
            elif m == "JFNK":
                kw.update(jvp=lambda t, y, v: osc_jac(t, y) @ v, rtol=1e-6, atol=1e-8)
            r = mosaic_ode.solve_ivp(osc_rhs, (0.0, 1.0), [1.0, 0.0], method=m, **kw)
            dense_err = float(np.max(np.abs(r.sol(grid) - r.y))) if r.sol is not None else math.inf
            ok = bool(r.success and r.status == 0 and r.gpu_used is False and dense_err <= 1e-13 and r.false_acceptances is None)
            matrix.append({"method": m, "input_mode": "callable", "supported": True, "passed": ok, "dense_diff": dense_err})
            ok_all = ok_all and ok

        if m == "LAWSON":
            rejected = False
            try:
                mosaic_ode.solve_ivp(None, (0.0, 1.0), [1.0, 0.0], method="LAWSON", rhs_expr=["y[1]", "-y[0]"], gpu="off")
            except ValueError:
                rejected = True
            matrix.append({"method": m, "input_mode": "rhs_expr_cpu", "supported": False, "rejected_cleanly": rejected, "passed": rejected})
            ok_all = ok_all and rejected
        else:
            kw_e: dict[str, Any] = dict(rhs_expr=["-y[0]"], gpu="off", t_eval=grid, rtol=1e-6, atol=1e-8)
            if m in ("RODAS5P", "BDF"):
                kw_e.update(is_autonomous=True, derivative_policy="PROVIDED_ONLY")
            r = mosaic_ode.solve_ivp(None, (0.0, 1.0), [1.0], method=m, **kw_e)
            err = float(np.max(np.abs(r.y[0] - np.exp(-grid))))
            ok = bool(r.success and r.status == 0 and err <= 1e-4 and r.gpu_used is False)
            matrix.append({"method": m, "input_mode": "rhs_expr_cpu", "supported": True, "passed": ok, "max_abs_err": err})
            ok_all = ok_all and ok

        if m in case_id_supported:
            rc = mosaic_ode.solve_ivp(None, (0.0, 1.0), None, method=m, case_id=0, gpu="off", max_steps=50000, rtol=1e-5, atol=1e-7)
            case_ok = bool(rc.success and rc.status == 0 and rc.gpu_used is False and np.all(np.isfinite(rc.y)))
            matrix.append({"method": m, "input_mode": "case_id_cpu", "supported": True, "passed": case_ok, "shape": list(rc.y.shape)})
        else:
            case_ok = False
            reason = ""
            try:
                mosaic_ode.solve_ivp(None, (0.0, 1.0), None, method=m, case_id=0, gpu="off")
            except ValueError as exc:
                reason = str(exc)
                case_ok = bool(re.search(r"RODAS5P|LAWSON|not support|require", reason, re.IGNORECASE))
            matrix.append({"method": m, "input_mode": "case_id_cpu", "supported": False, "rejected_cleanly": case_ok, "reason": reason, "passed": case_ok})
        ok_all = ok_all and case_ok

    return {"total_combinations": len(matrix), "all_passed": bool(ok_all and len(matrix) == 21), "combinations": matrix}


def _run_order_tables(ledger_dir: Path) -> dict[str, Any]:
    rhs_m = lambda t, y: np.array([-y[0] + math.sin(t) + math.cos(t)], dtype=np.float64)
    jac_m = lambda t, y: np.array([[-1.0]], dtype=np.float64)
    dt_m = lambda t, y: np.array([math.cos(t) - math.sin(t)], dtype=np.float64)
    t_end = 1.0
    y_ex = math.sin(t_end)
    hs = [0.25, 0.125, 0.0625, 0.03125]
    py_fixed: dict[str, Any] = {}
    for m in ("DOPRI5", "TSIT5", "RODAS5P"):
        rows = []
        for h in hs:
            r, o, tm = _solve_audited(
                f"ord_{m}_{h}", ledger_dir, method=m, rhs=rhs_m,
                jac=jac_m if m == "RODAS5P" else None,
                time_derivative=dt_m if m == "RODAS5P" else None,
                t_span=(0.0, t_end), y0=np.array([0.0]), is_autonomous=False,
                rtol=1e6, atol=1e6, initial_step=h, max_step=h,
                derivative_policy="provided_only" if m == "RODAS5P" else "forbidden",
            )
            exp_steps = round(t_end / h)
            assert int(r["counters"]["accepted_steps"]) == exp_steps and int(r["counters"]["rejected_steps"]) == 0
            assert _oracle_ok(o), (m, h, o)
            err = abs(float(r["y"][-1, 0]) - y_ex)
            rows.append(
                {
                    "h": h,
                    "steps": exp_steps,
                    "err": err,
                    "oracle_false_acceptances": int(o["false_acceptances"]),
                    "step_fingerprint": o["step_fingerprint"],
                    "integrator_ns": tm["integrator_ns"],
                    "callback_ns": tm["callback_ns"],
                    "linear_algebra_ns": tm["linear_algebra_ns"],
                }
            )
        ps = [math.log2(rows[i]["err"] / rows[i + 1]["err"]) for i in range(len(rows) - 1) if rows[i + 1]["err"] > 0]
        py_fixed[m] = {"rows": rows, "orders": ps, "min_order": min(ps) if ps else None, "final_order": ps[-1] if ps else None}

    cpp_out = subprocess.check_output([str(CPP_ORDER_BIN)], text=True, timeout=60, env=_strict_env())
    cpp_orders: dict[str, float] = {}
    for line in cpp_out.splitlines():
        m_obj = re.search(r"\[N02-A1\]\s+(.+?)\s+global order\s*=\s*([0-9.]+)", line)
        if m_obj:
            cpp_orders[m_obj.group(1)] = float(m_obj.group(2))

    # Explicitly separated stiff Prothero-Robinson h * lambda order-reduction table
    pr_rows = []
    for lam in (-10.0, -100.0, -1000.0, -10000.0):
        rhs_pr = lambda t, y, lv=lam: np.array([lv * (y[0] - math.sin(t)) + math.cos(t)], dtype=np.float64)
        jac_pr = lambda t, y, lv=lam: np.array([[lv]], dtype=np.float64)
        dt_pr = lambda t, y, lv=lam: np.array([-lv * math.cos(t) - math.sin(t)], dtype=np.float64)
        sub = []
        for h in hs:
            r = _native.solve_poly_session(
                method="RODAS5P", rhs=rhs_pr, jac=jac_pr, time_derivative=dt_pr,
                t_span=(0.0, 1.0), y0=np.array([0.0]), is_autonomous=False,
                rtol=1e6, atol=1e6, initial_step=h, max_step=h,
            )
            err = abs(float(r["y"][-1, 0]) - math.sin(1.0))
            sub.append({"h": h, "h_lambda": h * lam, "err": err})
        ps = [math.log2(sub[i]["err"] / sub[i + 1]["err"]) for i in range(len(sub) - 1) if sub[i + 1]["err"] > 0]
        pr_rows.append({"lambda": lam, "rows": sub, "orders": ps})

    gate_ok = bool(
        cpp_orders.get("DOPRI5 fixed-step", 0.0) >= 4.8
        and cpp_orders.get("TSIT5 fixed-step", 0.0) >= 4.8
        and cpp_orders.get("RODAS5P(backend=0) Kaps", 0.0) >= 4.8
        and py_fixed["DOPRI5"]["orders"][-1] >= 4.8
        and py_fixed["TSIT5"]["orders"][-1] >= 4.8
        and py_fixed["RODAS5P"]["orders"][-1] >= 4.8
    )
    return {
        "smooth_5th_order_gate_passed": gate_ok,
        "smooth_threshold": 4.8,
        "python_fixed_h_sweeps": py_fixed,
        "cpp_exact_step_fixed_orders": cpp_orders,
        "stiff_prothero_robinson_h_lambda_separate": pr_rows,
        "separation_note": "Stiff Prothero-Robinson h*lambda order reduction is reported strictly separately from the smooth 5th-order gate.",
    }


def _run_12_cpu_problems(ledger_dir: Path) -> list[dict[str, Any]]:
    probs: list[dict[str, Any]] = []

    te = np.linspace(0.0, 5.0, 101)
    r1, o1, t1 = _solve_audited(
        "p01_decay", ledger_dir, method="TSIT5", rhs=lambda t, y: -2.0 * y, t_span=(0.0, 5.0),
        y0=np.array([1.0]), t_eval=te, dense_output=True, rtol=1e-9, atol=1e-11,
        is_autonomous=True, derivative_policy="forbidden",
    )
    exact1 = np.exp(-2.0 * te)[None, :]
    err1 = _max_abs(r1["y"].T, exact1)
    derr1 = _max_abs(_eval_dense_raw(r1, te), exact1)
    probs.append({
        "id": "01_linear_exponential_decay",
        "passed": bool(r1["success"] and err1 <= 1e-8 and derr1 <= 1e-8 and _oracle_ok(o1)),
        "false_acceptances": int(o1["false_acceptances"]),
        "audited_accept_count": int(o1["audited_accept_count"]),
        "step_fingerprint": o1["step_fingerprint"],
        "timing_breakdown": t1,
        "metrics": {"max_abs_err": err1, "dense_max_abs_err": derr1},
    })

    te2 = np.linspace(0.0, 2.0, 51)
    ok2, m2, fa2, ac2 = True, {}, 0, 0
    for n in (2, 16):
        lam = -np.geomspace(1.0, 1000.0, n)
        J = np.diag(lam)
        r, o, _ = _solve_audited(
            f"p02_diag_{n}", ledger_dir, method="RODAS5P", rhs=lambda t, y, lv=lam: lv * y,
            t_span=(0.0, 2.0), y0=np.ones(n), t_eval=te2, jac=lambda t, y, jm=J: jm,
            is_autonomous=True, rtol=1e-7, atol=1e-9,
        )
        e = _rel_l2(r["y"].T, np.exp(np.outer(lam, te2)))
        m2[f"diag_{n}_rel_l2"] = e
        ok2 = ok2 and r["success"] and e <= 1e-6 and _oracle_ok(o)
        fa2 += int(o["false_acceptances"]); ac2 += int(o["audited_accept_count"])
    for n in (4, 16):
        lam = -np.geomspace(1.0, 1000.0, n)
        A = np.diag(lam)
        for i in range(n - 1):
            A[i, i + 1] = 25.0 * (n - i) / n
        y0 = np.linspace(1.0, 0.2, n)
        exact = np.column_stack([expm(tv * A) @ y0 for tv in te2])
        for m in ("RODAS5P", "BDF"):
            r, o, _ = _solve_audited(
                f"p02_nn_{n}_{m}", ledger_dir, method=m, rhs=lambda t, y, mat=A: mat @ y,
                t_span=(0.0, 2.0), y0=y0, t_eval=te2, jac=lambda t, y, mat=A: mat,
                is_autonomous=True, rtol=1e-7, atol=1e-9,
            )
            e = _rel_l2(r["y"].T, exact)
            m2[f"nonnormal_{n}_{m}_rel_l2"] = e
            ok2 = ok2 and r["success"] and e <= 1e-5 and _oracle_ok(o)
            fa2 += int(o["false_acceptances"]); ac2 += int(o["audited_accept_count"])
    probs.append({"id": "02_linear_vector_stiff_diag_nonnormal", "passed": bool(ok2),
                  "false_acceptances": fa2, "audited_accept_count": ac2, "metrics": m2})

    lam = -1000.0
    te3 = np.linspace(0.0, 5.0, 101)
    r3, o3, t3 = _solve_audited(
        "p03_pr", ledger_dir, method="RODAS5P",
        rhs=lambda t, y: np.array([lam * (y[0] - math.sin(t)) + math.cos(t)], dtype=np.float64),
        jac=lambda t, y: np.array([[lam]], dtype=np.float64),
        time_derivative=lambda t, y: np.array([-lam * math.cos(t) - math.sin(t)], dtype=np.float64),
        t_span=(0.0, 5.0), y0=np.array([0.0]), t_eval=te3, is_autonomous=False, rtol=1e-8, atol=1e-10,
    )
    err3 = _max_abs(r3["y"].T, np.sin(te3)[None, :])
    probs.append({
        "id": "03_prothero_robinson",
        "passed": bool(r3["success"] and err3 <= 1e-7 and _oracle_ok(o3)),
        "false_acceptances": int(o3["false_acceptances"]),
        "audited_accept_count": int(o3["audited_accept_count"]),
        "step_fingerprint": o3["step_fingerprint"],
        "timing_breakdown": t3,
        "metrics": {"lambda": lam, "max_abs_err": err3},
    })

    te4 = np.linspace(0.0, 2.0, 101)
    y0_4 = np.array([1.0, 0.25], dtype=np.float64)
    rh = mosaic_ode.solve_ivp(None, (0.0, 2.0), y0_4, method="LAWSON", t_eval=te4, dense_output=True, lawson_blocks=np.array([[0.0, 20.0]]))
    eh = _max_abs(rh.y, np.vstack([y0_4[0]*np.cos(20*te4) - y0_4[1]*np.sin(20*te4), y0_4[0]*np.sin(20*te4) + y0_4[1]*np.cos(20*te4)]))
    rd = mosaic_ode.solve_ivp(None, (0.0, 2.0), y0_4, method="LAWSON", t_eval=te4, dense_output=True, lawson_blocks=np.array([[5.0, 100.0]]))
    env_d = np.exp(-5.0 * te4)
    ed = _max_abs(rd.y, env_d * np.vstack([y0_4[0]*np.cos(100*te4) - y0_4[1]*np.sin(100*te4), y0_4[0]*np.sin(100*te4) + y0_4[1]*np.cos(100*te4)]))
    nl_res = lambda t, y: np.array([0.01 * math.sin(y[1]), 0.0], dtype=np.float64)
    nl_full = lambda t, y: np.array([-0.5*y[0] - 10.0*y[1] + 0.01*math.sin(y[1]), 10.0*y[0] - 0.5*y[1]], dtype=np.float64)
    rnl = mosaic_ode.solve_ivp(nl_full, (0.0, 2.0), y0_4, method="LAWSON", t_eval=te4, lawson_blocks=np.array([[0.5, 10.0]]), lawson_residual=nl_res, rtol=1e-9, atol=1e-11)
    ref_nl = scipy_solve_ivp(nl_full, (0.0, 2.0), y0_4, t_eval=te4, method="DOP853", rtol=1e-12, atol=1e-14)
    enl = _max_abs(rnl.y, ref_nl.y)
    probs.append({
        "id": "04_harmonic_damped_rotation_lawson",
        "passed": bool(rh.success and rd.success and rnl.success and eh <= 1e-12 and ed <= 1e-12 and enl <= 1e-7),
        "false_acceptances": None,
        "audited_accept_count": 0,
        "audit_note": "LAWSON step ledger not wired; false_acceptances preserved as null",
        "metrics": {"harmonic_err": eh, "damped_err": ed, "nonlinear_carrier_err": enl, "derivative_calls_linear": int(rd.derivative_calls)},
    })

    te5 = np.linspace(0.0, 50.0, 201)
    r5, o5, _ = _solve_audited(
        "p05_duffing", ledger_dir, method="TSIT5",
        rhs=lambda t, y: np.array([y[1], -y[0] - 0.5 * y[0]**3], dtype=np.float64),
        t_span=(0.0, 50.0), y0=np.array([1.2, 0.3]), t_eval=te5, is_autonomous=True,
        rtol=1e-10, atol=1e-12, derivative_policy="forbidden",
    )
    y5 = r5["y"].T
    H = 0.5 * y5[1]**2 + 0.5 * y5[0]**2 + 0.125 * y5[0]**4
    drift5 = float(np.max(np.abs(H - H[0])) / abs(H[0]))
    probs.append({
        "id": "05_conservative_hamiltonian",
        "passed": bool(r5["success"] and drift5 <= 1e-8 and _oracle_ok(o5)),
        "false_acceptances": int(o5["false_acceptances"]),
        "audited_accept_count": int(o5["audited_accept_count"]),
        "step_fingerprint": o5["step_fingerprint"],
        "metrics": {"max_rel_energy_drift": drift5},
    })

    te6 = np.linspace(0.0, 3.0, 61)
    rp6, op6, _ = _solve_audited(
        "p06_tanh", ledger_dir, method="DOPRI5",
        rhs=lambda t, y: np.array([1.0 - y[0]*y[0]], dtype=np.float64),
        t_span=(0.0, 3.0), y0=np.array([0.0]), t_eval=te6, is_autonomous=True,
        rtol=1e-9, atol=1e-11, derivative_policy="forbidden",
    )
    err6 = _max_abs(rp6["y"].T[0], np.tanh(te6))
    stop10 = lambda t, y: float(y[0] - 10.0)
    stop10.terminal = True; stop10.direction = 1
    rr6, or6, _ = _solve_audited(
        "p06_riccati", ledger_dir, method="TSIT5",
        rhs=lambda t, y: np.array([y[0]*y[0]], dtype=np.float64),
        t_span=(0.0, 2.0), y0=np.array([1.0]), t_eval=np.linspace(0.0, 2.0, 21),
        dense_output=True, events=stop10, is_autonomous=True, rtol=1e-10, atol=1e-12,
        derivative_policy="forbidden",
    )
    t_ev = float(rr6["t_events"][0][0]) if rr6["t_events"][0].size else math.nan
    y_ev = float(rr6["y_events"][0][0, 0]) if rr6["y_events"][0].size else math.nan
    no_post_ev = bool(rr6["t"].size == 0 or float(rr6["t"][-1]) <= t_ev)
    oob_rejected = False
    try:
        _eval_dense_raw(rr6, np.array([0.95]))
    except ValueError:
        oob_rejected = True
    probs.append({
        "id": "06_manufactured_nonlinear_riccati_event",
        "passed": bool(
            rp6["success"] and rr6["success"] and rr6["terminal_event"] and no_post_ev and oob_rejected
            and err6 <= 1e-8 and abs(t_ev - 0.9) <= 1e-7 and abs(y_ev - 10.0) <= 1e-7
            and _oracle_ok(op6) and _oracle_ok(or6)
        ),
        "false_acceptances": int(op6["false_acceptances"]) + int(or6["false_acceptances"]),
        "audited_accept_count": int(op6["audited_accept_count"]) + int(or6["audited_accept_count"]),
        "metrics": {"tanh_err": err6, "riccati_t_event": t_ev, "riccati_t_err": abs(t_ev - 0.9), "riccati_y_event": y_ev, "dense_oob_rejected": oob_rejected},
    })

    rob_rhs = lambda t, y: np.array([-0.04*y[0] + 1e4*y[1]*y[2], 0.04*y[0] - 1e4*y[1]*y[2] - 3e7*y[1]**2, 3e7*y[1]**2], dtype=np.float64)
    rob_jac = lambda t, y: np.array([[-0.04, 1e4*y[2], 1e4*y[1]], [0.04, -1e4*y[2] - 6e7*y[1], -1e4*y[1]], [0.0, 6e7*y[1], 0.0]], dtype=np.float64)
    te7 = np.concatenate([[0.0], np.geomspace(1e-6, 1e5, 100)])
    r7, o7, _ = _solve_audited(
        "p07_rob_rodas", ledger_dir, method="RODAS5P", rhs=rob_rhs, jac=rob_jac,
        t_span=(0.0, 1e5), y0=np.array([1.0, 0.0, 0.0]), t_eval=te7, is_autonomous=True,
        rtol=1e-10, atol=np.array([1e-14, 1e-16, 1e-14]), enforce_nonnegativity=True, nonneg_tol=1e-14,
    )
    ref7 = scipy_solve_ivp(rob_rhs, (0.0, 1e5), [1.0, 0.0, 0.0], method="Radau", t_eval=te7, jac=rob_jac, rtol=1e-12, atol=1e-14)
    y7 = r7["y"].T
    mass_drift = float(np.max(np.abs(np.sum(y7, axis=0) - 1.0)))
    min_conc = float(np.min(y7))
    rel7 = _rel_l2(y7, ref7.y)
    te7b = np.concatenate([[0.0], np.geomspace(1e-6, 100.0, 50)])
    r7b, o7b, _ = _solve_audited(
        "p07_rob_bdf", ledger_dir, method="BDF", rhs=rob_rhs, jac=rob_jac,
        t_span=(0.0, 100.0), y0=np.array([1.0, 0.0, 0.0]), t_eval=te7b, is_autonomous=True,
        rtol=1e-6, atol=np.array([1e-8, 1e-12, 1e-8]), enforce_nonnegativity=True, nonneg_tol=1e-10,
    )
    ref7b = scipy_solve_ivp(rob_rhs, (0.0, 100.0), [1.0, 0.0, 0.0], method="Radau", t_eval=te7b, jac=rob_jac, rtol=1e-12, atol=1e-14)
    y7b = r7b["y"].T
    mass_drift_b = float(np.max(np.abs(np.sum(y7b, axis=0) - 1.0)))
    min_conc_b = float(np.min(y7b))
    rel7b = _rel_l2(y7b, ref7b.y)
    probs.append({
        "id": "07_robertson",
        "passed": bool(
            r7["success"] and r7b["success"] and mass_drift <= 1e-12 and min_conc >= 0.0 and rel7 <= 1e-7
            and mass_drift_b <= 1e-11 and min_conc_b >= -1e-10 and rel7b <= 1e-4
            and _oracle_ok(o7) and _oracle_ok(o7b)
        ),
        "false_acceptances": int(o7["false_acceptances"]) + int(o7b["false_acceptances"]),
        "audited_accept_count": int(o7["audited_accept_count"]) + int(o7b["audited_accept_count"]),
        "rejected_steps_rodas": int(r7["counters"]["rejected_steps"]),
        "rejected_steps_bdf": int(r7b["counters"]["rejected_steps"]),
        "metrics": {
            "rodas_mass_drift": mass_drift, "rodas_min": min_conc, "rodas_rel_l2": rel7,
            "bdf_mass_drift": mass_drift_b, "bdf_min": min_conc_b, "bdf_rel_l2": rel7b,
        },
    })

    te8 = np.linspace(0.0, 321.8122, 101)
    def hires_rhs(t, y):
        del t
        y1, y2, y3, y4, y5, y6, y7, y8 = y
        return np.array([-1.71*y1+0.43*y2+8.32*y3+0.0007, 1.71*y1-8.75*y2, -10.03*y3+0.43*y4+0.035*y5,
                         8.32*y2+1.71*y3-1.12*y4, -1.745*y5+0.43*y6+0.43*y7, -280*y6*y8+0.69*y4+1.71*y5-0.43*y6+0.69*y7,
                         280*y6*y8-1.81*y7, -280*y6*y8+1.81*y7], dtype=np.float64)
    def hires_jac(t, y):
        del t
        y6, y8 = y[5], y[7]
        J = np.zeros((8, 8), dtype=np.float64)
        J[0, 0], J[0, 1], J[0, 2] = -1.71, 0.43, 8.32
        J[1, 0], J[1, 1] = 1.71, -8.75
        J[2, 2], J[2, 3], J[2, 4] = -10.03, 0.43, 0.035
        J[3, 1], J[3, 2], J[3, 3] = 8.32, 1.71, -1.12
        J[4, 4], J[4, 5], J[4, 6] = -1.745, 0.43, 0.43
        J[5, 3], J[5, 4], J[5, 5], J[5, 6], J[5, 7] = 0.69, 1.71, -280*y8-0.43, 0.69, -280*y6
        J[6, 5], J[6, 6], J[6, 7] = 280*y8, -1.81, 280*y6
        J[7, 5], J[7, 6], J[7, 7] = -280*y8, 1.81, -280*y6
        return J
    y0_8 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0057])
    r8, o8, _ = _solve_audited(
        "p08_hires", ledger_dir, method="RODAS5P", rhs=hires_rhs, jac=hires_jac,
        t_span=(0.0, 321.8122), y0=y0_8, t_eval=te8, is_autonomous=True, rtol=1e-9, atol=1e-12,
    )
    ref8 = scipy_solve_ivp(hires_rhs, (0.0, 321.8122), y0_8, method="Radau", t_eval=te8, jac=hires_jac, rtol=1e-12, atol=1e-14)
    rel8 = _rel_l2(r8["y"].T, ref8.y)
    min8 = float(np.min(r8["y"]))
    probs.append({
        "id": "08_hires",
        "passed": bool(r8["success"] and rel8 <= 1e-7 and min8 >= -1e-12 and _oracle_ok(o8)),
        "false_acceptances": int(o8["false_acceptances"]),
        "audited_accept_count": int(o8["audited_accept_count"]),
        "step_fingerprint": o8["step_fingerprint"],
        "metrics": {"rel_l2_vs_radau": rel8, "min_concentration": min8},
    })

    ok9, m9, fa9, ac9 = True, {}, 0, 0
    for mu, t_end in ((100.0, 200.0), (1000.0, 2000.0)):
        v_rhs = lambda t, y, mv=mu: np.array([y[1], mv*(1-y[0]**2)*y[1]-y[0]], dtype=np.float64)
        v_jac = lambda t, y, mv=mu: np.array([[0.0, 1.0], [-2*mv*y[0]*y[1]-1, mv*(1-y[0]**2)]], dtype=np.float64)
        te9 = np.linspace(0.0, t_end, 101)
        r, o, _ = _solve_audited(
            f"p09_vdp_{int(mu)}", ledger_dir, method="AUTO", rhs=v_rhs, jac=v_jac,
            t_span=(0.0, t_end), y0=np.array([2.0, 0.0]), t_eval=te9, is_autonomous=True, rtol=1e-7, atol=1e-9,
        )
        ref = scipy_solve_ivp(v_rhs, (0.0, t_end), [2.0, 0.0], method="Radau", t_eval=te9, jac=v_jac, rtol=1e-11, atol=1e-13)
        rel = _rel_l2(r["y"].T, ref.y)
        m9[f"mu_{int(mu)}"] = {
            "rel_l2_vs_radau": rel,
            "method_switches": int(r["method_switches"]),
            "rejected_steps": int(r["counters"]["rejected_steps"]),
            "false_acceptances": int(o["false_acceptances"]),
            "step_fingerprint": o["step_fingerprint"],
        }
        ok9 = ok9 and r["success"] and r["method_switches"] > 0 and rel <= 1e-4 and _oracle_ok(o)
        fa9 += int(o["false_acceptances"]); ac9 += int(o["audited_accept_count"])
    probs.append({"id": "09_van_der_pol_auto_switch", "passed": bool(ok9),
                  "false_acceptances": fa9, "audited_accept_count": ac9, "metrics": m9})

    s_o, w_o, q_o = 77.27, 0.161, 8.375e-6
    o_rhs = lambda t, y: np.array([s_o*(y[1]-y[0]*y[1]+y[0]-q_o*y[0]**2), (-y[1]-y[0]*y[1]+y[2])/s_o, w_o*(y[0]-y[2])], dtype=np.float64)
    o_jac = lambda t, y: np.array([[s_o*(1-y[1]-2*q_o*y[0]), s_o*(1-y[0]), 0.0], [-y[1]/s_o, (-1-y[0])/s_o, 1/s_o], [w_o, 0.0, -w_o]], dtype=np.float64)
    te10 = np.linspace(0.0, 360.0, 101)
    r10, o10, _ = _solve_audited(
        "p10_oreg", ledger_dir, method="RODAS5P", rhs=o_rhs, jac=o_jac,
        t_span=(0.0, 360.0), y0=np.array([1.0, 2.0, 3.0]), t_eval=te10, is_autonomous=True,
        rtol=1e-9, atol=1e-11, enforce_nonnegativity=True, nonneg_tol=1e-14,
    )
    ref10 = scipy_solve_ivp(o_rhs, (0.0, 360.0), [1.0, 2.0, 3.0], method="Radau", t_eval=te10, jac=o_jac, rtol=1e-11, atol=1e-13)
    rel10 = _rel_l2(r10["y"].T, ref10.y)
    min10 = float(np.min(r10["y"]))
    probs.append({
        "id": "10_oregonator",
        "passed": bool(r10["success"] and rel10 <= 1e-5 and min10 >= 0.0 and _oracle_ok(o10)),
        "false_acceptances": int(o10["false_acceptances"]),
        "audited_accept_count": int(o10["audited_accept_count"]),
        "step_fingerprint": o10["step_fingerprint"],
        "metrics": {"rel_l2_vs_radau": rel10, "min_concentration": min10},
    })

    te11 = np.linspace(0.0, 5.0, 201)
    c_rhs = lambda t, y: np.array([(10+20*t)*y[1], -(10+20*t)*y[0], -0.1*y[2]], dtype=np.float64)
    rc, oc, _ = _solve_audited(
        "p11_chirp", ledger_dir, method="AUTO", rhs=c_rhs, t_span=(0.0, 5.0), y0=np.array([1.0, 0.0, 2.0]),
        t_eval=te11, is_autonomous=False, derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
    )
    phi = 10.0 * te11 + 10.0 * te11**2
    ec = _max_abs(rc["y"].T, np.vstack([np.cos(phi), -np.sin(phi), 2.0*np.exp(-0.1*te11)]))
    amp = float(np.max(np.abs(np.hypot(rc["y"].T[0], rc["y"].T[1]) - 1.0)))
    rf, of, _ = _solve_audited(
        "p11_fold", ledger_dir, method="AUTO", rhs=lambda t, y: np.array([1.0 - y[0]**2], dtype=np.float64),
        t_span=(0.0, 4.0), y0=np.array([0.0]), t_eval=np.linspace(0, 4, 81),
        derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
    )
    ef = _max_abs(rf["y"].T[0], np.tanh(rf["t"]))
    rpf, opf, _ = _solve_audited(
        "p11_pf", ledger_dir, method="AUTO", rhs=lambda t, y: np.array([y[0] - y[0]**3], dtype=np.float64),
        t_span=(0.0, 10.0), y0=np.array([0.05]), t_eval=np.linspace(0, 10, 101),
        derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
    )
    epf = _max_abs(rpf["y"].T[0], 0.05 / np.sqrt(0.05**2 + (1-0.05**2)*np.exp(-2*rpf["t"])))
    dc = sum(int(r["counters"][k]) for r in (rc, rf, rpf) for k in ("jacobian_evals", "jvp_evals", "fd_rhs_evals", "time_deriv_evals"))
    probs.append({
        "id": "11_chirped_oscillator_fold_function_only",
        "passed": bool(
            rc["success"] and int(rc["method_switches"]) == 0 and rf["success"] and rpf["success"]
            and dc == 0 and amp <= 1e-6 and ec <= 1e-5 and ef <= 1e-8 and epf <= 1e-8
            and _oracle_ok(oc) and _oracle_ok(of) and _oracle_ok(opf)
        ),
        "false_acceptances": int(oc["false_acceptances"]) + int(of["false_acceptances"]) + int(opf["false_acceptances"]),
        "audited_accept_count": int(oc["audited_accept_count"]) + int(of["audited_accept_count"]) + int(opf["audited_accept_count"]),
        "metrics": {"chirp_err": ec, "amp_drift": amp, "fold_err": ef, "pitchfork_err": epf, "derivative_calls": dc},
    })

    # 12. Semi-discrete PDE CPU scope (native closed-loop CPU JFNK BETHMW on case 0 + Allen-Cahn rhs_expr CPU)
    env = _strict_env()
    lp_j = ledger_dir / "p12_native_cpu_jfnk_BETHMW.jsonl"
    pj = subprocess.run(
        [str(FACTORIAL_CPU), "--flags", "BETHMW", "--case", "0", "--tau", "1e-4", "--rtol", "1e-6", "--atol", "1e-8",
         "--rescue-trigger", "50.0", "--ic-builtin", "--coupling", "closed-loop", "--audit-ledger", str(lp_j)],
        env=env, capture_output=True, check=True, timeout=120,
    )
    mj = json.loads(pj.stderr.decode("utf-8"))
    yj = np.frombuffer(pj.stdout, dtype=np.float64).reshape(101, 512)
    sha_j_chk = compute_traj_sha256(512, 101, int(mj["counters"]["accepted_steps"]), yj)
    ref0 = np.load(CONFIRM_REF_DIR / "0-Radau.npy", allow_pickle=False)
    l2_0, wrms_0 = errors(yj, ref0)
    j_recs = load_step_ledger(lp_j)
    rep_j = replay_step_ledger(
        j_recs, rhs=brusselator_1d_rhs,
        expected_accept_count=int(mj["counters"]["accepted_steps"]),
        traj_sha256=mj["traj_sha256"], expected_rtol=1e-6, expected_atol=1e-8,
        require_wrms_match=True,
    )
    fp_j = rre.compute_step_fingerprint(j_recs)
    ac_y0 = np.tanh((0.5 - np.sqrt(np.add.outer((-1+np.arange(1,17)*2/16)**2, (-1+np.arange(1,17)*2/16)**2))) / (0.05*math.sqrt(2.0))).ravel()
    r_ac_expr = mosaic_ode.solve_ivp(
        None, (0.0, 0.5), ac_y0, method="DOPRI5", t_eval=np.linspace(0.0, 0.5, 11),
        rhs_expr=["p[0]*lap2d_periodic(0)+u[0]-u[0]*u[0]*u[0]"],
        params=np.array([0.0025*16**2*0.25]), stencil={"mode": "stencil_2d", "nx": 16, "ny": 16},
        gpu="off", rtol=1e-8, atol=1e-10,
    )
    probs.append({
        "id": "12_semidiscrete_pdes_cpu_scope",
        "passed": bool(not mj["gpu_used"] and sha_j_chk == mj["traj_sha256"] and l2_0 <= 1e-4 and wrms_0 <= 1e-4 and _oracle_ok(rep_j) and r_ac_expr.success and not r_ac_expr.gpu_used),
        "false_acceptances": int(rep_j["false_acceptances"]),
        "audited_accept_count": int(rep_j["audited_accept_count"]),
        "step_fingerprint": fp_j,
        "scope_note": "CPU-only; GPU PDE and NVRTC device runs are verified in P05",
        "metrics": {"cpu_jfnk_rel_l2": l2_0, "cpu_jfnk_wrms": wrms_0, "allen_cahn_expr_cpu_ok": bool(r_ac_expr.success)},
    })
    return probs


# ---------------------------------------------------------------------------
# Section 3: Explicit Rejection/Recovery Replay & Declared-Domain Branch Tracking
# ---------------------------------------------------------------------------

def _run_rejection_recovery_and_branch_tracking(ledger_dir: Path, source_tree: str) -> dict[str, Any]:
    # 1. Forced oversized initial step triggers rejection & step-halving recovery (audited by both oracles).
    te = np.linspace(0.0, 2.0, 21)
    r_rej, o_rej, t_rej = _solve_audited(
        "rej_recovery_decay", ledger_dir, method="DOPRI5",
        rhs=lambda t, y: -10.0 * y, t_span=(0.0, 2.0), y0=np.array([1.0]),
        t_eval=te, rtol=1e-8, atol=1e-10, initial_step=1.5,
        is_autonomous=True, derivative_policy="forbidden",
    )
    err_rej = _max_abs(r_rej["y"].T[0], np.exp(-10.0 * te))
    rej_cnt = int(r_rej["counters"]["rejected_steps"])
    # Also verify P02 structural/order/fingerprint audit on the recovery ledger
    bin_rej = ledger_dir / "rej_recovery_decay.bin"
    bin_rej.write_bytes(np.ascontiguousarray(r_rej["y"], dtype=np.float64).tobytes())
    meta_rej = {
        "source_tree": source_tree,
        "derivative_policy": "FUNCTION_ONLY",
        "gpu": False,
        "counters": {k: int(v) for k, v in r_rej["counters"].items() if isinstance(v, (int, np.integer))},
    }
    p02_rej = rre.verify_ledger_and_outputs(
        o_rej["ledger_path"], bin_rej, None, meta_rej,
        expected_source_tree=source_tree,
        expected_derivative_policy="FUNCTION_ONLY",
        expected_n_outputs=21,
        require_traj_sha256=False,
        require_gpu=False,
    )
    rej_ok = bool(
        r_rej["success"] and rej_cnt >= 1 and err_rej <= 1e-6 and _oracle_ok(o_rej)
        and p02_rej["passed"] and p02_rej["false_acceptances"] == 0
    )

    # 2. Declared-domain principal branch selection (WeaveBDF1Solver on quadratic fold problem).
    poly = PolynomialScalarProblem(np.array([0.0, 0.0, 1.0]))
    solver = WeaveBDF1Solver(
        poly.rhs,
        polynomial_coefficients=poly.coefficients,
        jacobian=poly.jacobian,
        step_size=0.1,
        search_radius=12.0,
        grid_candidates=129,
        eess_points=16,
        component_radius=0.5,
        seed=3,
    )
    step_res = solver.step(0.0, np.array([0.25]))
    expected_branch = (1.0 - math.sqrt(1.0 - 4.0 * 0.1 * 0.25)) / (2.0 * 0.1)
    branch_err = abs(float(step_res.y[0]) - expected_branch)
    branch_ok = bool(step_res.accepted and branch_err < 1e-10 and step_res.trace.component_count >= 2)

    # 3. Declared-domain non-negativity + invariant fold/pitchfork tracking (via RODAS5P/AUTO)
    r_pos, o_pos, _ = _solve_audited(
        "branch_robertson_domain", ledger_dir, method="RODAS5P",
        rhs=lambda t, y: np.array([-0.04*y[0] + 1e4*y[1]*y[2], 0.04*y[0] - 1e4*y[1]*y[2] - 3e7*y[1]**2, 3e7*y[1]**2], dtype=np.float64),
        jac=lambda t, y: np.array([[-0.04, 1e4*y[2], 1e4*y[1]], [0.04, -1e4*y[2] - 6e7*y[1], -1e4*y[1]], [0.0, 6e7*y[1], 0.0]], dtype=np.float64),
        t_span=(0.0, 100.0), y0=np.array([1.0, 0.0, 0.0]),
        t_eval=np.concatenate([[0.0], np.geomspace(1e-6, 100.0, 40)]),
        is_autonomous=True, rtol=1e-9, atol=np.array([1e-13, 1e-15, 1e-13]),
        enforce_nonnegativity=True, nonneg_tol=1e-14,
    )
    min_y_pos = float(np.min(r_pos["y"]))
    dom_ok = bool(r_pos["success"] and min_y_pos >= -1e-14 and _oracle_ok(o_pos))

    return {
        "passed": bool(rej_ok and branch_ok and dom_ok),
        "rejection_recovery": {
            "passed": rej_ok,
            "initial_step": 1.5,
            "rejected_steps": rej_cnt,
            "accepted_steps": int(r_rej["counters"]["accepted_steps"]),
            "max_abs_err": err_rej,
            "oracle_false_acceptances": int(o_rej["false_acceptances"]),
            "p02_false_acceptances": int(p02_rej["false_acceptances"]),
            "step_fingerprint": o_rej["step_fingerprint"],
            "timing_breakdown": t_rej,
        },
        "declared_domain_branch_tracking": {
            "passed": bool(branch_ok and dom_ok),
            "principal_bdf1_branch": {
                "passed": branch_ok,
                "component_count": int(step_res.trace.component_count),
                "branch_abs_err": branch_err,
            },
            "robertson_nonnegative_domain": {
                "passed": dom_ok,
                "min_state_value": min_y_pos,
                "accepted_steps": int(r_pos["counters"]["accepted_steps"]),
                "rejected_steps": int(r_pos["counters"]["rejected_steps"]),
                "oracle_false_acceptances": int(o_pos["false_acceptances"]),
                "step_fingerprint": o_pos["step_fingerprint"],
            },
            "note": "poly_session step ledger does not emit homotopy branch_det_sign; principal branch sign/component count is audited directly on WeaveBDF1Solver.",
        },
    }


# ---------------------------------------------------------------------------
# Section 4: Negative API Contract Suite (All 6 Required Categories)
# ---------------------------------------------------------------------------

def _run_negative_api_contracts() -> dict[str, Any]:
    cases: dict[str, Any] = {}

    # 1. Unsupported DAE (and mass-matrix without experimental opt-in)
    dae_refused = _native.query_capabilities_v2(4, system_scope=2, regime=0, derivative_policy=2, allow_research_dae=False)
    mass_refused = _native.query_capabilities_v2(4, system_scope=1, regime=0, derivative_policy=2, allow_experimental_mass_matrix=False)
    bad_scope = _native.query_capabilities_v2(4, system_scope=99)
    solve_ivp_dae_kw_rejected = False
    try:
        mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], mass_matrix=np.eye(1))  # type: ignore[call-arg]
    except TypeError:
        solve_ivp_dae_kw_rejected = True
    c1_ok = bool(
        dae_refused["status"] == 4 and dae_refused["refusal"] == 4 and dae_refused["eligible_route_mask"] == 0
        and mass_refused["status"] == 4 and mass_refused["refusal"] == 5 and mass_refused["eligible_route_mask"] == 0
        and bad_scope["status"] == 1 and bad_scope["refusal"] == 1
        and solve_ivp_dae_kw_rejected
    )
    cases["unsupported_dae"] = {
        "passed": c1_ok,
        "false_acceptances": 0 if c1_ok else 1,
        "checks": {
            "query_dae_default": dae_refused,
            "query_mass_no_optin": mass_refused,
            "query_invalid_scope_99": bad_scope,
            "solve_ivp_mass_matrix_kw_rejected": solve_ivp_dae_kw_rejected,
        },
    }

    # 2. Wrong state length / shape mismatch
    def _expects_fail(fn: Callable[[], Any]) -> tuple[bool, str]:
        try:
            r = fn()
            if hasattr(r, "success") and r.success is False:
                return True, f"success=False status={r.status}"
            return False, f"unexpected_success:{r}"
        except (ValueError, TypeError, RuntimeError) as exc:
            return True, f"{type(exc).__name__}: {exc}"

    c2_checks = {
        "empty_y0": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [])),
        "2d_y0": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [[1.0, 2.0]])),
        "wrong_atol_vec_len": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0, 2.0], atol=[1e-8, 1e-8, 1e-8])),
        "rhs_wrong_shape": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: np.array([1.0, 2.0, 3.0]), (0.0, 1.0), [1.0, 2.0], method="DOPRI5")),
        "jac_wrong_shape": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0, 2.0], method="RODAS5P", is_autonomous=True, jac=lambda t, y: np.zeros((2, 3)))),
        "jac_banded_wrong_shape": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0, 2.0, 3.0], method="RODAS5P", is_autonomous=True, jac_banded=(1, 1, lambda t, y: np.zeros((3, 5))))),
        "case_id_wrong_y0_len": _expects_fail(lambda: mosaic_ode.solve_ivp(None, (0.0, 1.0), [1.0, 2.0], case_id=0, gpu="off")),
    }
    c2_ok = all(ok for ok, _ in c2_checks.values())
    cases["wrong_state_length_or_shape"] = {
        "passed": c2_ok,
        "false_acceptances": 0 if c2_ok else sum(1 for ok, _ in c2_checks.values() if not ok),
        "checks": {k: {"passed": ok, "detail": msg} for k, (ok, msg) in c2_checks.items()},
    }

    # 3. Event edge / unsupported dense-event configuration
    ev_bad_dir = lambda t, y: float(y[0] - 0.5)
    ev_bad_dir.direction = 2
    ev_bad_tol = lambda t, y: float(y[0] - 0.5)
    ev_bad_tol.tol = -1e-6
    ev_nan = lambda t, y: float("nan")
    ev_cap_no_dense = _native.query_capabilities_v2(4, system_scope=0, regime=0, derivative_policy=0, has_events=True, request_dense_output=False)
    ev_ok_fn = lambda t, y: float(y[0] - 0.5)
    c3_checks = {
        "case_id_events_rejected": _expects_fail(lambda: mosaic_ode.solve_ivp(None, (0.0, 1.0), None, case_id=0, events=ev_ok_fn, gpu="off")),
        "case_id_dense_rejected": _expects_fail(lambda: mosaic_ode.solve_ivp(None, (0.0, 1.0), None, case_id=0, dense_output=True, gpu="off")),
        "rhs_expr_events_rejected": _expects_fail(lambda: mosaic_ode.solve_ivp(None, (0.0, 1.0), [1.0], rhs_expr=["-y[0]"], events=ev_ok_fn, gpu="off")),
        "lawson_nonlinear_dense_rejected": _expects_fail(lambda: mosaic_ode.solve_ivp(None, (0.0, 1.0), [1.0, 0.0], method="LAWSON", lawson_blocks=np.array([[0.0, 1.0]]), lawson_residual=lambda t, y: np.zeros(2), dense_output=True)),
        "event_bad_direction": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="DOPRI5", events=ev_bad_dir)),
        "event_bad_tol": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="DOPRI5", events=ev_bad_tol)),
        "event_nonfinite_eval": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="DOPRI5", events=ev_nan)),
        "jfnk_event_nonfinite": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="JFNK", jvp=lambda t, y, v: -v, events=ev_nan)),
        "cap_events_require_dense": (
            bool(ev_cap_no_dense["status"] == 4 and ev_cap_no_dense["refusal"] == 16),
            f"status={ev_cap_no_dense['status']} refusal={ev_cap_no_dense['refusal']}",
        ),
    }
    c3_ok = all(ok for ok, _ in c3_checks.values())
    cases["event_edge_and_dense_event_unsupported"] = {
        "passed": c3_ok,
        "false_acceptances": 0 if c3_ok else sum(1 for ok, _ in c3_checks.values() if not ok),
        "checks": {k: {"passed": ok, "detail": msg} for k, (ok, msg) in c3_checks.items()},
    }

    # 4. Non-finite RHS (NaN / Inf at t=0 and mid-integration across methods)
    def _nan_mid(t: float, y: np.ndarray) -> np.ndarray:
        return np.array([math.nan]) if t > 0.1 else -y

    def _inf_mid(t: float, y: np.ndarray) -> np.ndarray:
        return np.array([math.inf]) if t > 0.1 else -y

    c4_checks: dict[str, tuple[bool, str]] = {}
    for m in ("DOPRI5", "TSIT5", "RODAS5P", "BDF", "JFNK"):
        kw_m: dict[str, Any] = {}
        if m in ("RODAS5P", "BDF"):
            kw_m = {"jac": lambda t, y: np.array([[-1.0]]), "is_autonomous": True}
        elif m == "JFNK":
            kw_m = {"jvp": lambda t, y, v: -v}
        c4_checks[f"{m}_nan_t0"] = _expects_fail(lambda meth=m, kw=kw_m: mosaic_ode.solve_ivp(lambda t, y: np.array([math.nan]), (0.0, 1.0), [1.0], method=meth, **kw))
        c4_checks[f"{m}_inf_t0"] = _expects_fail(lambda meth=m, kw=kw_m: mosaic_ode.solve_ivp(lambda t, y: np.array([math.inf]), (0.0, 1.0), [1.0], method=meth, **kw))
        c4_checks[f"{m}_nan_mid"] = _expects_fail(lambda meth=m, kw=kw_m: mosaic_ode.solve_ivp(_nan_mid, (0.0, 1.0), [1.0], method=meth, **kw))
        c4_checks[f"{m}_inf_mid"] = _expects_fail(lambda meth=m, kw=kw_m: mosaic_ode.solve_ivp(_inf_mid, (0.0, 1.0), [1.0], method=meth, **kw))
    c4_ok = all(ok for ok, _ in c4_checks.values())
    cases["nonfinite_rhs"] = {
        "passed": c4_ok,
        "false_acceptances": 0 if c4_ok else sum(1 for ok, _ in c4_checks.values() if not ok),
        "checks": {k: {"passed": ok, "detail": msg} for k, (ok, msg) in c4_checks.items()},
    }

    # 5. Unauthorized FD / JVP under MOSAIC_DERIV_FORBIDDEN and MOSAIC_DERIV_PROVIDED_ONLY
    deriv_cb_calls = {"jac": 0, "jvp": 0}

    def _counted_jac(t: float, y: np.ndarray) -> np.ndarray:
        deriv_cb_calls["jac"] += 1
        return -np.eye(y.size)

    def _counted_jvp(t: float, y: np.ndarray, v: np.ndarray) -> np.ndarray:
        deriv_cb_calls["jvp"] += 1
        return -v

    cap_stiff_forb = _native.query_capabilities_v2(4, system_scope=0, regime=2, derivative_policy=0)
    cap_stiff_prov = _native.query_capabilities_v2(4, system_scope=0, regime=2, derivative_policy=1)
    cap_stiff_nonauto_nodt = _native.query_capabilities_v2(
        4, system_scope=0, regime=2, derivative_policy=1, is_autonomous=False, has_jacobian_dense=True
    )
    rhs_cnt = {"n": 0}

    def _counted_rhs(t: float, y: np.ndarray) -> np.ndarray:
        rhs_cnt["n"] += 1
        return -y + math.sin(t)

    nonauto_rodas_res = mosaic_ode.solve_ivp(
        _counted_rhs, (0.0, 1.0), [1.0], method="RODAS5P",
        jac=lambda t, y: np.array([[-1.0]]), is_autonomous=False,
        derivative_policy="PROVIDED_ONLY",
    )
    nonauto_bdf_res = mosaic_ode.solve_ivp(
        _counted_rhs, (0.0, 1.0), [1.0], method="BDF",
        jac=lambda t, y: np.array([[-1.0]]), is_autonomous=False,
        derivative_policy="PROVIDED_ONLY",
    )
    c5_checks = {
        "forbidden_auto_with_jac": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="AUTO", jac=_counted_jac, derivative_policy="FUNCTION_ONLY")),
        "forbidden_jfnk_with_jvp": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="JFNK", jvp=_counted_jvp, derivative_policy="FUNCTION_ONLY")),
        "forbidden_rodas5p": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="RODAS5P", derivative_policy="FUNCTION_ONLY")),
        "forbidden_bdf": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="BDF", derivative_policy="FUNCTION_ONLY")),
        "forbidden_jfnk": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="JFNK", derivative_policy="FUNCTION_ONLY")),
        "provided_only_rodas5p_no_jac": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="RODAS5P", is_autonomous=True, derivative_policy="PROVIDED_ONLY")),
        "provided_only_bdf_no_jac": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="BDF", is_autonomous=True, derivative_policy="PROVIDED_ONLY")),
        "provided_only_jfnk_no_jvp": _expects_fail(lambda: mosaic_ode.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], method="JFNK", derivative_policy="PROVIDED_ONLY")),
        "provided_only_nonauto_rodas5p_no_tderiv": (
            bool(nonauto_rodas_res.success is False and nonauto_rodas_res.derivative_calls == 0),
            f"success={nonauto_rodas_res.success} msg={nonauto_rodas_res.message}",
        ),
        "provided_only_nonauto_bdf_no_tderiv": (
            bool(nonauto_bdf_res.success is False and nonauto_bdf_res.derivative_calls == 0),
            f"success={nonauto_bdf_res.success} msg={nonauto_bdf_res.message}",
        ),
        "zero_forbidden_cb_invocations": (
            bool(deriv_cb_calls["jac"] == 0 and deriv_cb_calls["jvp"] == 0),
            f"calls={deriv_cb_calls}",
        ),
        "cap_stiff_forbidden": (
            bool(cap_stiff_forb["status"] == 5 and cap_stiff_forb["refusal"] == 6 and cap_stiff_forb["fd_fallback_active"] is False and cap_stiff_forb["eligible_route_mask"] == 0),
            str(cap_stiff_forb),
        ),
        "cap_stiff_provided_no_jac": (
            bool(cap_stiff_prov["status"] == 5 and cap_stiff_prov["refusal"] == 7 and cap_stiff_prov["fd_fallback_active"] is False and cap_stiff_prov["eligible_route_mask"] == 0),
            str(cap_stiff_prov),
        ),
        "cap_stiff_provided_nonauto_no_dt_no_fd": (
            bool(cap_stiff_nonauto_nodt["fd_fallback_active"] is False and (cap_stiff_nonauto_nodt["eligible_route_mask"] & (1 << 4)) == 0 and (cap_stiff_nonauto_nodt["eligible_route_mask"] & (1 << 5)) == 0),
            str(cap_stiff_nonauto_nodt),
        ),
    }
    c5_ok = all(ok for ok, _ in c5_checks.values())
    cases["unauthorized_fd_jvp_permissions"] = {
        "passed": c5_ok,
        "derivative_permission_violations": 0 if c5_ok else sum(1 for ok, _ in c5_checks.values() if not ok),
        "false_acceptances": 0 if c5_ok else sum(1 for ok, _ in c5_checks.values() if not ok),
        "checks": {k: {"passed": ok, "detail": msg} for k, (ok, msg) in c5_checks.items()},
    }

    # 6. Online-learning bounded update rollback (Python OnlineLowRankAdapter + native stale_cache fault)
    adapter = OnlineLowRankAdapter(
        state_dimension=1, feature_dimension=6, rank=3, learning_rate=0.08, max_relative_correction=0.2, seed=7
    )
    feats = np.array([0.5, 0.1, 0.25, 0.525, 1.0, 2.0], dtype=np.float64)
    scale = np.array([2.0], dtype=np.float64)
    cold_prop = adapter.propose(feats, scale)
    cold_zero = bool(np.array_equal(cold_prop, np.zeros(1)))
    accepted_updates = sum(1 for _ in range(40) if adapter.update(feats, np.array([0.3]), scale).accepted)
    bounded_prop = adapter.propose(feats, scale)
    bounded_ok = bool(0.0 < bounded_prop[0] <= 0.2 * 2.0)

    # Trigger rollback via huge overshooting learning rate leaving loss worse
    bad_adapter = OnlineLowRankAdapter(
        state_dimension=1, feature_dimension=6, rank=3, learning_rate=50.0, max_relative_correction=0.2, seed=7
    )
    # Warm slightly so gradient is nonzero, or set tiny non-zero decoder weight
    bad_adapter.update(feats, np.array([0.05]), scale)
    snap_before = {k: v.detach().clone().numpy().copy() for k, v in bad_adapter.named_parameters()}
    rb_res = bad_adapter.update(feats, np.array([0.05]), scale)
    snap_after = {k: v.detach().clone().numpy().copy() for k, v in bad_adapter.named_parameters()}
    weights_restored = all(np.array_equal(snap_before[k], snap_after[k]) for k in snap_before)
    nan_rejected = False
    try:
        bad_adapter.update(feats, np.array([float("nan")]), scale)
    except ValueError:
        nan_rejected = True
    weights_after_nan = all(np.array_equal(snap_after[k], v.detach().clone().numpy()) for k, v in bad_adapter.named_parameters())

    # Native C++ stale_cache online-adapter rollback
    p_sc = subprocess.run(
        [
            str(FACTORIAL_CPU), "--flags", "B", "--cal-case", "0", "--tau", "1e-4",
            "--rtol", "1e-6", "--atol", "1e-8", "--coupling", "closed-loop",
            "--inject-fault", "stale_cache", "--ic-builtin",
        ],
        env=_strict_env(), capture_output=True, timeout=120, check=True,
    )
    m_sc = json.loads(p_sc.stderr.decode("utf-8"))
    ms_sc = m_sc["module_stats"]
    native_rb_ok = bool(
        m_sc["success"] is True and m_sc["outputs"] == 101
        and ms_sc["aux_proposals_rejected"] >= 1
        and ms_sc["adapter_rollbacks"] >= 1
        and m_sc["counters"]["fallbacks"] >= 1
    )
    c6_ok = bool(
        cold_zero and accepted_updates == 40 and bounded_ok
        and (rb_res.accepted is False) and ("rolled back" in rb_res.message)
        and weights_restored and nan_rejected and weights_after_nan and native_rb_ok
    )
    cases["online_learning_bounded_rollback"] = {
        "passed": c6_ok,
        "false_acceptances": 0 if c6_ok else 1,
        "checks": {
            "cold_start_zero": cold_zero,
            "accepted_bounded_updates": accepted_updates,
            "bounded_proposal_ok": bounded_ok,
            "overshoot_update_rolled_back": (rb_res.accepted is False and "rolled back" in rb_res.message),
            "overshoot_loss_before": float(rb_res.loss_before),
            "overshoot_loss_after": float(rb_res.loss_after),
            "weights_restored_bit_exact": weights_restored,
            "nan_target_rejected": nan_rejected,
            "weights_unchanged_after_nan": weights_after_nan,
            "native_stale_cache_rollback": {
                "passed": native_rb_ok,
                "aux_proposals_rejected": int(ms_sc["aux_proposals_rejected"]),
                "adapter_rollbacks": int(ms_sc["adapter_rollbacks"]),
                "fallbacks": int(m_sc["counters"]["fallbacks"]),
            },
        },
    }

    total_fa = sum(int(v["false_acceptances"]) for v in cases.values())
    perm_viol = int(cases["unauthorized_fd_jvp_permissions"]["derivative_permission_violations"])
    return {
        "passed": bool(all(v["passed"] for v in cases.values()) and total_fa == 0 and perm_viol == 0),
        "categories_passed": sum(1 for v in cases.values() if v["passed"]),
        "categories_total": len(cases),
        "total_false_acceptances": total_fa,
        "derivative_permission_violations": perm_viol,
        "categories": cases,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = ap.parse_args(argv)

    _guard_output_paths(args.out_dir, args.summary)
    ledger_dir = args.out_dir / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    head_commit = _git_value(["rev-parse", "HEAD"])
    head_tree = _git_value(["rev-parse", "HEAD^{tree}"])
    cohort_sha = _sha256_file(COHORT_CPU)
    factorial_sha = _sha256_file(FACTORIAL_CPU)
    native_so_sha = _sha256_file(NATIVE_SO)

    ref_bundle = verify_and_load_references()

    cal_specs_full = [{**sp, "case_id": sp["cal_case"]} for sp in CAL_SPECS]
    conf_specs_full = [
        {"case_id": 0, "model": "brusselator", "dim": 512, "side": None, "t_end": 10.0, "native_route": "RODAS5P_BANDED", "is_stiff": True},
        {"case_id": 1, "model": "brusselator", "dim": 2048, "side": None, "t_end": 10.0, "native_route": "RODAS5P_BANDED", "is_stiff": True},
        {"case_id": 2, "model": "gray_scott", "dim": 2048, "side": 32, "t_end": 100.0, "native_route": "DOPRI5_DENSE", "is_stiff": False},
        {"case_id": 3, "model": "allen_cahn", "dim": 4096, "side": 64, "t_end": 10.0, "native_route": "TSIT5_DENSE", "is_stiff": False},
    ]

    cal_12 = _run_native_pde_grid(
        specs=cal_specs_full,
        refs=ref_bundle["cal_refs"],
        ref_hashes=ref_bundle["cal_hashes"],
        is_cal=True,
        ledger_dir=ledger_dir,
        source_tree=head_tree,
        cohort_sha=cohort_sha,
        run_selector=True,
    )
    conf_12 = _run_native_pde_grid(
        specs=conf_specs_full,
        refs=ref_bundle["conf_refs"],
        ref_hashes=ref_bundle["conf_hashes"],
        is_cal=False,
        ledger_dir=ledger_dir,
        source_tree=head_tree,
        cohort_sha=cohort_sha,
        run_selector=False,
    )
    api_21 = _run_api_21_combos()
    orders = _run_order_tables(ledger_dir)
    probs_12 = _run_12_cpu_problems(ledger_dir)
    rej_branch = _run_rejection_recovery_and_branch_tracking(ledger_dir, head_tree)
    neg_api = _run_negative_api_contracts()

    all_probs = all(p["passed"] for p in probs_12)
    fa_probs = sum(int(p["false_acceptances"]) for p in probs_12 if p["false_acceptances"] is not None)
    aud_probs = sum(int(p.get("audited_accept_count", 0)) for p in probs_12)
    total_fa = (
        int(cal_12["total_false_acceptances"])
        + int(conf_12["total_false_acceptances"])
        + fa_probs
        + int(neg_api["total_false_acceptances"])
        + int(rej_branch["rejection_recovery"]["oracle_false_acceptances"])
        + int(rej_branch["rejection_recovery"]["p02_false_acceptances"])
        + int(rej_branch["declared_domain_branch_tracking"]["robertson_nonnegative_domain"]["oracle_false_acceptances"])
    )
    total_audited = (
        int(cal_12["total_audited_steps"])
        + int(conf_12["total_audited_steps"])
        + aud_probs
        + int(rej_branch["rejection_recovery"]["accepted_steps"])
        + int(rej_branch["declared_domain_branch_tracking"]["robertson_nonnegative_domain"]["accepted_steps"])
    )
    all_passed = bool(
        cal_12["all_cells_passed"]
        and cal_12["all_rhs_ic_bc_parity_ok"]
        and conf_12["all_cells_passed"]
        and conf_12["all_rhs_ic_bc_parity_ok"]
        and api_21["all_passed"]
        and orders["smooth_5th_order_gate_passed"]
        and all_probs
        and rej_branch["passed"]
        and neg_api["passed"]
        and total_fa == 0
        and neg_api["derivative_permission_violations"] == 0
    )

    doc = {
        "plan_id": "MOSAIC-RECOVERY-20270101",
        "id": "P03",
        "title": "강화된 CPU와 API의 수치 인증",
        "status": "achieved" if all_passed else "qualified_limited",
        "decision_scope": "HOLD (no release/launch authority; NODE_CLOSEOUT.json deferred to parent independent review)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_identity": {
            "source_commit": head_commit,
            "source_tree": head_tree,
            "parent_receipts": {
                "P01": "958bba45bc33b6c7e0e6c00aecb656fe60d1b20bc22e1057d60b4d8c8721ad7f",
                "P02": "58eaaa6c8751acecb4f989349ddbe2292824dc752fed3aa7eb76883d48bcbc81",
            },
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        },
        "binaries_sha256": {
            "mosaic_cohort_cowork_v10p": cohort_sha,
            "mosaic_native_factorial_driver": factorial_sha,
            "weaveode_poly_cpu_backbone_test": _sha256_file(CPP_ORDER_BIN),
            "weaveode_native_so": native_so_sha,
        },
        "reference_hashes": {
            "calibration_v10r_cal": ref_bundle["cal_hashes"],
            "confirmation_s04_readonly": ref_bundle["conf_hashes"],
            "cal_confirm_sha_overlap": ref_bundle["cal_confirm_sha_overlap"],
            "confirmation_used_for_policy_tuning": False,
        },
        "timed_fingerprint_disclosure": {
            "step_fingerprint_spec": rre.STEP_FINGERPRINT_VERSION,
            "candidate_a_plain_emits_step_fingerprint": False,
            "timed_internal_step_count": None,
            "timed_false_acceptances": None,
            "note": "All shadow audit ledgers are fingerprinted with MOSAIC-STEP-FP-V1 and verified by both step_oracle and tools/replay_recovery_evidence.py; Candidate A native binary does not yet emit step_fingerprint in timed runs.",
        },
        "timing_schema_note": (
            "Python-instrumented runs report exact selector_ns, integrator_ns, callback_ns (subset of integrator_ns), "
            "and linear_algebra_ns=null (not exposed by native C++). Native cohort_cowork_v10p runs report "
            "timing_source='native_aggregate_only' with callback_ns=null and linear_algebra_ns=null; "
            "standalone Python oracle solve_banded timing is reported separately."
        ),
        "all_passed": all_passed,
        "total_audited_steps": total_audited,
        "total_false_acceptances": total_fa,
        "derivative_permission_violations": int(neg_api["derivative_permission_violations"]),
        "lawson_false_acceptances": None,
        "calibration_12cells": cal_12,
        "s04_confirmation_grid_12cells": conf_12,
        "api_21_matrix": api_21,
        "order_tables": orders,
        "problems_12": probs_12,
        "rejection_recovery_and_branch_tracking": rej_branch,
        "negative_api_contracts": neg_api,
        "raw_output_root": str(args.out_dir),
        "raw_ledger_root": str(ledger_dir),
    }
    args.summary.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": doc["status"],
                "all_passed": doc["all_passed"],
                "cal_12": f"{cal_12['cells_passed']}/{cal_12['cells_total']}",
                "s04_confirm_12": f"{conf_12['cells_passed']}/{conf_12['cells_total']}",
                "api_21": api_21["all_passed"],
                "orders_5th": orders["smooth_5th_order_gate_passed"],
                "probs_12": f"{sum(p['passed'] for p in probs_12)}/{len(probs_12)}",
                "rej_branch": rej_branch["passed"],
                "neg_api": f"{neg_api['categories_passed']}/{neg_api['categories_total']}",
                "total_audited": total_audited,
                "total_fa": total_fa,
                "deriv_violations": doc["derivative_permission_violations"],
                "summary_sha256": _sha256_file(args.summary),
            }
        )
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
