"""M10Q-N04 fresh 12-problem live numerical battery with independent FP64 step_oracle audit.

Writes exclusively to `research/mosaic_v10q_qualification/N04/`:
  - `BATTERY.json`
  - `ORDER_TABLES.json`
  - `PDE_REFERENCE_CROSSCHECK.json`

Never mutates frozen `research/mosaic_v10p_prodgrade/N05/` artifacts.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.integrate import solve_ivp as scipy_solve_ivp
from scipy.linalg import expm

import mosaic_ode
from benchmarks.qualification import CELLS, errors
from benchmarks.reaction_reference import CASES, problem as pde_problem, reference
from benchmarks.result_store import Store, read_table
from benchmarks.step_oracle import (
    allen_cahn_2d_rhs,
    brusselator_1d_jac_ab,
    brusselator_1d_rhs,
    compute_traj_sha256,
    gray_scott_2d_rhs,
    load_step_ledger,
    replay_step_ledger,
)
from weaveode import _native

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "research/mosaic_v10q_qualification/N04"
COHORT_BIN = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
FACTORIAL_BIN = ROOT / "build-cuda-verify/mosaic_native_factorial_driver"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
NVRTC_LIB = ROOT / "build-cuda-verify/libmosaic_nvrtc_fast.so"
CPP_ORDER_BIN = ROOT / "build-verify/weaveode_poly_cpu_backbone_test"


def _rel_l2(y: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref))
    return float(np.linalg.norm(y - ref)) if denom == 0.0 else float(np.linalg.norm(y - ref) / denom)


def _max_abs(y: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(y - ref)))


def _solve_audited(
    name: str,
    tp: Path,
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
    time_derivative: Callable[[float, np.ndarray], np.ndarray] | None = None,
    is_autonomous: bool = False,
    derivative_policy: str = "provided_only",
    max_steps: int = 200000,
    initial_step: float = 0.0,
    max_step: float = math.inf,
    enforce_nonnegativity: bool = False,
    nonneg_tol: float = 1e-14,
    audit_oracle: bool = True,
    state_tol: float = 1e-10,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    ledger = tp / f"{name}.jsonl"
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
    pol_norm = {"FUNCTION_ONLY": "forbidden", "PROVIDED_ONLY": "provided_only", "ALLOW_FD": "allow_fd"}.get(
        derivative_policy.strip().upper(), derivative_policy
    )
    raw = _native.solve_poly_session(
        method=method,
        rhs=rhs,
        t_span=t_span,
        y0=y0_arr,
        t_eval=None if t_eval is None else np.ascontiguousarray(t_eval, dtype=np.float64),
        dense_output=bool(dense_output),
        events=ev_specs,
        rtol=float(rtol),
        atol=np.ascontiguousarray(atol, dtype=np.float64) if np.ndim(atol) else float(atol),
        jac=jac,
        time_derivative=time_derivative,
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
    if not audit_oracle:
        return raw, None
    records = load_step_ledger(ledger)
    accepted = int(raw["counters"]["accepted_steps"])
    rep = replay_step_ledger(
        records,
        rhs=rhs,
        jac_dense=jac,
        time_deriv=time_derivative,
        expected_accept_count=accepted,
        state_atol=state_tol,
        state_rtol=state_tol,
    )
    return raw, rep


def _eval_dense_raw(raw: dict[str, Any], t_query: np.ndarray) -> np.ndarray:
    sol = mosaic_ode.MosaicDenseOutput(
        t_starts=raw["dense_t0"],
        t_ends=raw["dense_t1"],
        node_vals=raw["dense_nodes"],
        completed=bool(raw["success"]),
    )
    return sol(t_query)


def _oracle_ok(rep: dict[str, Any] | None) -> bool:
    return bool(rep is not None and rep["passed"] and rep["false_acceptances"] == 0 and rep["audited_accept_count"] == rep["expected_accept_count"] > 0)


def _run_12_problems(tp: Path, ref_dir: Path) -> list[dict[str, Any]]:
    probs: list[dict[str, Any]] = []

    # 1. Linear exponential decay
    t0 = time.perf_counter()
    te = np.linspace(0.0, 5.0, 101)
    r1, o1 = _solve_audited(
        "p01_decay", tp, method="TSIT5", rhs=lambda t, y: -2.0 * y, t_span=(0.0, 5.0),
        y0=np.array([1.0]), t_eval=te, dense_output=True, rtol=1e-9, atol=1e-11, is_autonomous=True,
    )
    exact1 = np.exp(-2.0 * te)[None, :]
    err1 = _max_abs(r1["y"].T, exact1)
    derr1 = _max_abs(_eval_dense_raw(r1, te), exact1)
    probs.append({
        "id": "01_linear_exponential_decay",
        "passed": bool(r1["success"] and err1 <= 1e-8 and derr1 <= 1e-8 and _oracle_ok(o1)),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": o1["false_acceptances"],
        "audited_accept_count": o1["audited_accept_count"],
        "metrics": {"max_abs_err": err1, "endpoint_err": _max_abs(r1["y"].T[:, -1:], exact1[:, -1:]), "interior_err": _max_abs(r1["y"].T[:, 1:-1], exact1[:, 1:-1]), "dense_max_abs_err": derr1},
    })

    # 2. Linear vector stiff (diagonal + non-normal)
    t0 = time.perf_counter()
    te2 = np.linspace(0.0, 2.0, 51)
    ok2 = True
    m2: dict[str, Any] = {}
    fa2 = 0
    ac2 = 0
    for n in (2, 16):
        lam = -np.geomspace(1.0, 1000.0, n)
        J = np.diag(lam)
        r, o = _solve_audited(
            f"p02_diag_{n}", tp, method="RODAS5P", rhs=lambda t, y, lv=lam: lv * y,
            t_span=(0.0, 2.0), y0=np.ones(n), t_eval=te2, jac=lambda t, y, jm=J: jm,
            is_autonomous=True, rtol=1e-7, atol=1e-9,
        )
        e = _rel_l2(r["y"].T, np.exp(np.outer(lam, te2)))
        m2[f"diag_{n}_rel_l2"] = e
        ok2 = ok2 and r["success"] and e <= 1e-6 and _oracle_ok(o)
        fa2 += o["false_acceptances"]; ac2 += o["audited_accept_count"]
    for n in (4, 16):
        lam = -np.geomspace(1.0, 1000.0, n)
        A = np.diag(lam)
        for i in range(n - 1):
            A[i, i + 1] = 25.0 * (n - i) / n
        y0 = np.linspace(1.0, 0.2, n)
        exact = np.column_stack([expm(tv * A) @ y0 for tv in te2])
        for m in ("RODAS5P", "BDF"):
            r, o = _solve_audited(
                f"p02_nn_{n}_{m}", tp, method=m, rhs=lambda t, y, mat=A: mat @ y,
                t_span=(0.0, 2.0), y0=y0, t_eval=te2, jac=lambda t, y, mat=A: mat,
                is_autonomous=True, rtol=1e-7, atol=1e-9,
            )
            e = _rel_l2(r["y"].T, exact)
            m2[f"nonnormal_{n}_{m}_rel_l2"] = e
            ok2 = ok2 and r["success"] and e <= 1e-5 and _oracle_ok(o)
            fa2 += o["false_acceptances"]; ac2 += o["audited_accept_count"]
    probs.append({
        "id": "02_linear_vector_stiff_diag_nonnormal",
        "passed": bool(ok2),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": fa2,
        "audited_accept_count": ac2,
        "metrics": m2,
    })

    # 3. Prothero-Robinson (non-autonomous stiff)
    t0 = time.perf_counter()
    lam = -1000.0
    te3 = np.linspace(0.0, 5.0, 101)
    r3, o3 = _solve_audited(
        "p03_pr", tp, method="RODAS5P",
        rhs=lambda t, y: np.array([lam * (y[0] - math.sin(t)) + math.cos(t)], dtype=np.float64),
        jac=lambda t, y: np.array([[lam]], dtype=np.float64),
        time_derivative=lambda t, y: np.array([-lam * math.cos(t) - math.sin(t)], dtype=np.float64),
        t_span=(0.0, 5.0), y0=np.array([0.0]), t_eval=te3, is_autonomous=False, rtol=1e-8, atol=1e-10,
    )
    err3 = _max_abs(r3["y"].T, np.sin(te3)[None, :])
    probs.append({
        "id": "03_prothero_robinson",
        "passed": bool(r3["success"] and err3 <= 1e-7 and _oracle_ok(o3)),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": o3["false_acceptances"],
        "audited_accept_count": o3["audited_accept_count"],
        "metrics": {"lambda": lam, "max_abs_err": err3, "endpoint_err": _max_abs(r3["y"].T[:, -1:], np.sin(te3)[None, -1:]), "interior_err": _max_abs(r3["y"].T[:, 1:-1], np.sin(te3)[None, 1:-1])},
    })

    # 4. Harmonic + damped rotation + nonlinear perturbation (LAWSON exact carrier)
    t0 = time.perf_counter()
    te4 = np.linspace(0.0, 2.0, 101)
    y0_4 = np.array([1.0, 0.25], dtype=np.float64)
    rh = mosaic_ode.solve_ivp(None, (0.0, 2.0), y0_4, method="LAWSON", t_eval=te4, dense_output=True, lawson_blocks=np.array([[0.0, 20.0]]))
    eh = _max_abs(rh.y, np.vstack([y0_4[0]*np.cos(20*te4) - y0_4[1]*np.sin(20*te4), y0_4[0]*np.sin(20*te4) + y0_4[1]*np.cos(20*te4)]))
    rd = mosaic_ode.solve_ivp(None, (0.0, 2.0), y0_4, method="LAWSON", t_eval=te4, dense_output=True, lawson_blocks=np.array([[5.0, 100.0]]))
    env = np.exp(-5.0 * te4)
    ed = _max_abs(rd.y, env * np.vstack([y0_4[0]*np.cos(100*te4) - y0_4[1]*np.sin(100*te4), y0_4[0]*np.sin(100*te4) + y0_4[1]*np.cos(100*te4)]))
    nl_res = lambda t, y: np.array([0.01 * math.sin(y[1]), 0.0], dtype=np.float64)
    nl_full = lambda t, y: np.array([-0.5*y[0] - 10.0*y[1] + 0.01*math.sin(y[1]), 10.0*y[0] - 0.5*y[1]], dtype=np.float64)
    rnl = mosaic_ode.solve_ivp(nl_full, (0.0, 2.0), y0_4, method="LAWSON", t_eval=te4, lawson_blocks=np.array([[0.5, 10.0]]), lawson_residual=nl_res, rtol=1e-9, atol=1e-11)
    ref_nl = scipy_solve_ivp(nl_full, (0.0, 2.0), y0_4, t_eval=te4, method="DOP853", rtol=1e-12, atol=1e-14)
    enl = _max_abs(rnl.y, ref_nl.y)
    probs.append({
        "id": "04_harmonic_damped_rotation_lawson",
        "passed": bool(rh.success and rd.success and rnl.success and eh <= 1e-12 and ed <= 1e-12 and enl <= 1e-7),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": None,
        "audit_note": "LAWSON analytical exponential / nonlinear-residual wrapper; step_oracle ledger not wired on LAWSON routes",
        "metrics": {"harmonic_err": eh, "damped_err": ed, "nonlinear_carrier_err": enl, "derivative_calls_linear": int(rd.derivative_calls)},
    })

    # 5. Conservative Hamiltonian (Duffing)
    t0 = time.perf_counter()
    te5 = np.linspace(0.0, 50.0, 201)
    r5, o5 = _solve_audited(
        "p05_duffing", tp, method="TSIT5",
        rhs=lambda t, y: np.array([y[1], -y[0] - 0.5 * y[0]**3], dtype=np.float64),
        t_span=(0.0, 50.0), y0=np.array([1.2, 0.3]), t_eval=te5, is_autonomous=True, rtol=1e-10, atol=1e-12,
    )
    y5 = r5["y"].T
    H = 0.5 * y5[1]**2 + 0.5 * y5[0]**2 + 0.125 * y5[0]**4
    drift5 = float(np.max(np.abs(H - H[0])) / abs(H[0]))
    probs.append({
        "id": "05_conservative_hamiltonian",
        "passed": bool(r5["success"] and drift5 <= 1e-8 and _oracle_ok(o5)),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": o5["false_acceptances"],
        "audited_accept_count": o5["audited_accept_count"],
        "metrics": {"max_rel_energy_drift": drift5, "endpoint_energy_rel_drift": float(abs(H[-1] - H[0]) / abs(H[0])), "interior_max_energy_rel_drift": float(np.max(np.abs(H[1:-1] - H[0])) / abs(H[0]))},
    })

    # 6. Manufactured Riccati + terminal event
    t0 = time.perf_counter()
    te6 = np.linspace(0.0, 3.0, 61)
    rp6, op6 = _solve_audited(
        "p06_tanh", tp, method="DOPRI5",
        rhs=lambda t, y: np.array([1.0 - y[0]*y[0]], dtype=np.float64),
        t_span=(0.0, 3.0), y0=np.array([0.0]), t_eval=te6, is_autonomous=True, rtol=1e-9, atol=1e-11,
    )
    err6 = _max_abs(rp6["y"].T[0], np.tanh(te6))
    stop10 = lambda t, y: float(y[0] - 10.0)
    stop10.terminal = True; stop10.direction = 1
    rr6, or6 = _solve_audited(
        "p06_riccati", tp, method="TSIT5",
        rhs=lambda t, y: np.array([y[0]*y[0]], dtype=np.float64),
        t_span=(0.0, 2.0), y0=np.array([1.0]), t_eval=np.linspace(0.0, 2.0, 21),
        dense_output=True, events=stop10, is_autonomous=True, rtol=1e-10, atol=1e-12,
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
        "passed": bool(rp6["success"] and rr6["success"] and rr6["terminal_event"] and no_post_ev and oob_rejected and err6 <= 1e-8 and abs(t_ev - 0.9) <= 1e-7 and abs(y_ev - 10.0) <= 1e-7 and _oracle_ok(op6) and _oracle_ok(or6)),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": op6["false_acceptances"] + or6["false_acceptances"],
        "audited_accept_count": op6["audited_accept_count"] + or6["audited_accept_count"],
        "metrics": {"tanh_err": err6, "tanh_endpoint_err": float(abs(rp6["y"][-1, 0] - math.tanh(3.0))), "tanh_interior_err": _max_abs(rp6["y"].T[0, 1:-1], np.tanh(te6[1:-1])),
                    "riccati_terminal_event": bool(rr6["terminal_event"]), "riccati_no_post_event_samples": no_post_ev, "riccati_dense_oob_rejected": oob_rejected,
                    "riccati_t_event": t_ev, "riccati_t_err": abs(t_ev - 0.9), "riccati_y_event": y_ev},
    })

    # 7. Robertson stiff mass conservation + positivity
    t0 = time.perf_counter()
    rob_rhs = lambda t, y: np.array([-0.04*y[0] + 1e4*y[1]*y[2], 0.04*y[0] - 1e4*y[1]*y[2] - 3e7*y[1]**2, 3e7*y[1]**2], dtype=np.float64)
    rob_jac = lambda t, y: np.array([[-0.04, 1e4*y[2], 1e4*y[1]], [0.04, -1e4*y[2] - 6e7*y[1], -1e4*y[1]], [0.0, 6e7*y[1], 0.0]], dtype=np.float64)
    te7 = np.concatenate([[0.0], np.geomspace(1e-6, 1e5, 100)])
    r7, o7 = _solve_audited(
        "p07_rob_rodas", tp, method="RODAS5P", rhs=rob_rhs, jac=rob_jac,
        t_span=(0.0, 1e5), y0=np.array([1.0, 0.0, 0.0]), t_eval=te7, is_autonomous=True,
        rtol=1e-10, atol=np.array([1e-14, 1e-16, 1e-14]), enforce_nonnegativity=True, nonneg_tol=1e-14,
    )
    ref7 = scipy_solve_ivp(rob_rhs, (0.0, 1e5), [1.0, 0.0, 0.0], method="Radau", t_eval=te7, jac=rob_jac, rtol=1e-12, atol=1e-14)
    y7 = r7["y"].T
    mass_drift = float(np.max(np.abs(np.sum(y7, axis=0) - 1.0)))
    min_conc = float(np.min(y7))
    rel7 = _rel_l2(y7, ref7.y)
    # Also audit BDF variable-order on Robertson [0, 100] with our fixed Newton stopping rule!
    te7b = np.concatenate([[0.0], np.geomspace(1e-6, 100.0, 50)])
    r7b, o7b = _solve_audited(
        "p07_rob_bdf", tp, method="BDF", rhs=rob_rhs, jac=rob_jac,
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
        "passed": bool(r7["success"] and r7b["success"] and mass_drift <= 1e-12 and min_conc >= 0.0 and rel7 <= 1e-7 and mass_drift_b <= 1e-11 and min_conc_b >= -1e-10 and rel7b <= 1e-4 and _oracle_ok(o7) and _oracle_ok(o7b)),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": o7["false_acceptances"] + o7b["false_acceptances"],
        "audited_accept_count": o7["audited_accept_count"] + o7b["audited_accept_count"],
        "metrics": {"max_mass_drift": mass_drift, "min_concentration": min_conc, "rel_l2_vs_radau": rel7,
                    "endpoint_err": _max_abs(y7[:, -1:], ref7.y[:, -1:]), "interior_max_err": _max_abs(y7[:, 1:-1], ref7.y[:, 1:-1]),
                    "bdf_0_100_steps": o7b["audited_accept_count"], "bdf_0_100_mass_drift": mass_drift_b,
                    "bdf_0_100_min_conc": min_conc_b, "bdf_0_100_rel_l2": rel7b,
                    "bdf_0_100_false_acceptances": o7b["false_acceptances"]},
    })

    # 8. HIRES
    t0 = time.perf_counter()
    te8 = np.linspace(0.0, 321.8122, 101)
    def hires_rhs(t, y):
        y1, y2, y3, y4, y5, y6, y7, y8 = y
        return np.array([-1.71*y1+0.43*y2+8.32*y3+0.0007, 1.71*y1-8.75*y2, -10.03*y3+0.43*y4+0.035*y5,
                         8.32*y2+1.71*y3-1.12*y4, -1.745*y5+0.43*y6+0.43*y7, -280*y6*y8+0.69*y4+1.71*y5-0.43*y6+0.69*y7,
                         280*y6*y8-1.81*y7, -280*y6*y8+1.81*y7], dtype=np.float64)
    def hires_jac(t, y):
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
    r8, o8 = _solve_audited(
        "p08_hires", tp, method="RODAS5P", rhs=hires_rhs, jac=hires_jac,
        t_span=(0.0, 321.8122), y0=y0_8, t_eval=te8, is_autonomous=True, rtol=1e-9, atol=1e-12,
    )
    ref8 = scipy_solve_ivp(hires_rhs, (0.0, 321.8122), y0_8, method="Radau", t_eval=te8, jac=hires_jac, rtol=1e-12, atol=1e-14)
    rel8 = _rel_l2(r8["y"].T, ref8.y)
    min8 = float(np.min(r8["y"]))
    probs.append({
        "id": "08_hires",
        "passed": bool(r8["success"] and rel8 <= 1e-7 and min8 >= -1e-12 and _oracle_ok(o8)),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": o8["false_acceptances"],
        "audited_accept_count": o8["audited_accept_count"],
        "metrics": {"rel_l2_vs_radau": rel8, "min_concentration": min8},
    })

    # 9. Van der Pol AUTO switch (mu=100, 1000)
    t0 = time.perf_counter()
    ok9 = True; m9: dict[str, Any] = {}; fa9 = 0; ac9 = 0
    for mu, t_end in ((100.0, 200.0), (1000.0, 2000.0)):
        v_rhs = lambda t, y, m=mu: np.array([y[1], m*(1-y[0]**2)*y[1]-y[0]], dtype=np.float64)
        v_jac = lambda t, y, m=mu: np.array([[0.0, 1.0], [-2*m*y[0]*y[1]-1, m*(1-y[0]**2)]], dtype=np.float64)
        te9 = np.linspace(0.0, t_end, 101)
        r, o = _solve_audited(
            f"p09_vdp_{int(mu)}", tp, method="AUTO", rhs=v_rhs, jac=v_jac,
            t_span=(0.0, t_end), y0=np.array([2.0, 0.0]), t_eval=te9, is_autonomous=True, rtol=1e-7, atol=1e-9,
        )
        ref = scipy_solve_ivp(v_rhs, (0.0, t_end), [2.0, 0.0], method="Radau", t_eval=te9, jac=v_jac, rtol=1e-11, atol=1e-13)
        rel = _rel_l2(r["y"].T, ref.y)
        m9[f"mu_{int(mu)}"] = {"rel_l2_vs_radau": rel, "method_switches": int(r["method_switches"]), "false_acceptances": o["false_acceptances"]}
        ok9 = ok9 and r["success"] and r["method_switches"] > 0 and rel <= 1e-4 and _oracle_ok(o)
        fa9 += o["false_acceptances"]; ac9 += o["audited_accept_count"]
    probs.append({
        "id": "09_van_der_pol_auto_switch",
        "passed": bool(ok9),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": fa9,
        "audited_accept_count": ac9,
        "metrics": m9,
    })

    # 10. Oregonator
    t0 = time.perf_counter()
    s, w, q = 77.27, 0.161, 8.375e-6
    o_rhs = lambda t, y: np.array([s*(y[1]-y[0]*y[1]+y[0]-q*y[0]**2), (-y[1]-y[0]*y[1]+y[2])/s, w*(y[0]-y[2])], dtype=np.float64)
    o_jac = lambda t, y: np.array([[s*(1-y[1]-2*q*y[0]), s*(1-y[0]), 0.0], [-y[1]/s, (-1-y[0])/s, 1/s], [w, 0.0, -w]], dtype=np.float64)
    te10 = np.linspace(0.0, 360.0, 101)
    r10, o10 = _solve_audited(
        "p10_oreg", tp, method="RODAS5P", rhs=o_rhs, jac=o_jac,
        t_span=(0.0, 360.0), y0=np.array([1.0, 2.0, 3.0]), t_eval=te10, is_autonomous=True,
        rtol=1e-9, atol=1e-11, enforce_nonnegativity=True, nonneg_tol=1e-14,
    )
    ref10 = scipy_solve_ivp(o_rhs, (0.0, 360.0), [1.0, 2.0, 3.0], method="Radau", t_eval=te10, jac=o_jac, rtol=1e-11, atol=1e-13)
    rel10 = _rel_l2(r10["y"].T, ref10.y)
    min10 = float(np.min(r10["y"]))
    probs.append({
        "id": "10_oregonator",
        "passed": bool(r10["success"] and rel10 <= 1e-5 and min10 >= 0.0 and _oracle_ok(o10)),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": o10["false_acceptances"],
        "audited_accept_count": o10["audited_accept_count"],
        "metrics": {"rel_l2_vs_radau": rel10, "min_concentration": min10},
    })

    # 11. Chirped oscillator + fold + pitchfork (FUNCTION_ONLY = 0 derivative calls)
    t0 = time.perf_counter()
    te11 = np.linspace(0.0, 5.0, 201)
    c_rhs = lambda t, y: np.array([(10+20*t)*y[1], -(10+20*t)*y[0], -0.1*y[2]], dtype=np.float64)
    rc, oc = _solve_audited(
        "p11_chirp", tp, method="AUTO", rhs=c_rhs, t_span=(0.0, 5.0), y0=np.array([1.0, 0.0, 2.0]),
        t_eval=te11, is_autonomous=False, derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
    )
    phi = 10.0 * te11 + 10.0 * te11**2
    ec = _max_abs(rc["y"].T, np.vstack([np.cos(phi), -np.sin(phi), 2.0*np.exp(-0.1*te11)]))
    amp = float(np.max(np.abs(np.hypot(rc["y"].T[0], rc["y"].T[1]) - 1.0)))
    rc_fd, oc_fd = _solve_audited(
        "p11_chirp_auto_fd", tp, method="AUTO", rhs=c_rhs, t_span=(0.0, 5.0), y0=np.array([1.0, 0.0, 2.0]),
        t_eval=te11, is_autonomous=False, derivative_policy="allow_fd", rtol=1e-9, atol=1e-11,
    )
    ec_fd = _max_abs(rc_fd["y"].T, np.vstack([np.cos(phi), -np.sin(phi), 2.0*np.exp(-0.1*te11)]))
    amp_fd = float(np.max(np.abs(np.hypot(rc_fd["y"].T[0], rc_fd["y"].T[1]) - 1.0)))
    rf, of = _solve_audited(
        "p11_fold", tp, method="AUTO", rhs=lambda t, y: np.array([1.0 - y[0]**2], dtype=np.float64),
        t_span=(0.0, 4.0), y0=np.array([0.0]), t_eval=np.linspace(0, 4, 81),
        derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
    )
    ef = _max_abs(rf["y"].T[0], np.tanh(rf["t"]))
    rpf, opf = _solve_audited(
        "p11_pf", tp, method="AUTO", rhs=lambda t, y: np.array([y[0] - y[0]**3], dtype=np.float64),
        t_span=(0.0, 10.0), y0=np.array([0.05]), t_eval=np.linspace(0, 10, 101),
        derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
    )
    epf = _max_abs(rpf["y"].T[0], 0.05 / np.sqrt(0.05**2 + (1-0.05**2)*np.exp(-2*rpf["t"])))
    rpf_n, opf_n = _solve_audited(
        "p11_pf_neg", tp, method="AUTO", rhs=lambda t, y: np.array([y[0] - y[0]**3], dtype=np.float64),
        t_span=(0.0, 10.0), y0=np.array([-0.05]), t_eval=np.linspace(0, 10, 101),
        derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
    )
    epf_n = _max_abs(rpf_n["y"].T[0], -0.05 / np.sqrt(0.05**2 + (1-0.05**2)*np.exp(-2*rpf_n["t"])))
    dc = sum(int(r["counters"][k]) for r in (rc, rf, rpf, rpf_n) for k in ("jacobian_evals", "jvp_evals", "fd_rhs_evals", "time_deriv_evals"))
    probs.append({
        "id": "11_chirped_oscillator_fold_function_only",
        "passed": bool(rc["success"] and int(rc["method_switches"]) == 0 and rc_fd["success"] and int(rc_fd["method_switches"]) == 0 and rf["success"] and rpf["success"] and rpf_n["success"] and dc == 0 and amp <= 1e-6 and ec <= 1e-5 and amp_fd <= 1e-6 and ec_fd <= 1e-5 and ef <= 1e-8 and epf <= 1e-8 and epf_n <= 1e-8 and _oracle_ok(oc) and _oracle_ok(oc_fd) and _oracle_ok(of) and _oracle_ok(opf) and _oracle_ok(opf_n)),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": oc["false_acceptances"] + oc_fd["false_acceptances"] + of["false_acceptances"] + opf["false_acceptances"] + opf_n["false_acceptances"],
        "audited_accept_count": oc["audited_accept_count"] + oc_fd["audited_accept_count"] + of["audited_accept_count"] + opf["audited_accept_count"] + opf_n["audited_accept_count"],
        "metrics": {"chirp_err": ec, "chirp_switches": int(rc["method_switches"]), "chirp_endpoint_err": _max_abs(rc["y"].T[:, -1:], np.vstack([np.cos(phi), -np.sin(phi), 2.0*np.exp(-0.1*te11)])[:, -1:]), "amp_drift": amp, "chirp_auto_fd_switches": int(rc_fd["method_switches"]), "chirp_auto_fd_err": ec_fd, "fold_err": ef, "pitchfork_pos_err": epf, "pitchfork_neg_err": epf_n, "derivative_calls": dc},
    })

    # 12. Semi-discrete PDEs: NVRTC 4/4 parity + native GPU/CPU audited via M10Q-N03 step_oracle!
    t0 = time.perf_counter()
    ok12 = NVRTC_LIB.is_file() and CUDA_LIB.is_file()
    m12: dict[str, Any] = {"nvrtc_available": NVRTC_LIB.is_file(), "cuda_available": CUDA_LIB.is_file()}
    fa12 = 0; ac12 = 0
    if ok12:
        cache_dir = tp / "ptx_cache"
        cache_dir.mkdir(exist_ok=True)
        for name, exprs, y0_e, params_e, stencil_e, t_end_e in (
            ("brusselator_1d_expr",
             ["p[1]+u[0]*u[0]*u[1]-(p[2]+1.0)*u[0]+p[0]*lap1d_periodic(0)", "p[2]*u[0]-u[0]*u[0]*u[1]+p[0]*lap1d_periodic(1)"],
             np.column_stack([1+np.sin(2*math.pi*np.arange(1, 51)/51), np.full(50, 3.0)]).ravel(),
             np.array([0.02*51**2, 1.0, 3.0]), {"mode": "stencil_1d", "nx": 50, "boundary": "periodic"}, 0.2),
            ("brusselator_2d_expr",
             ["p[1]+u[0]*u[0]*u[1]-(p[2]+1.0)*u[0]+p[0]*lap2d_periodic(0)", "p[2]*u[0]-u[0]*u[0]*u[1]+p[0]*lap2d_periodic(1)"],
             np.column_stack([(1+np.sin(2*math.pi*np.meshgrid(np.linspace(0,1,16,endpoint=False),np.linspace(0,1,16,endpoint=False))[0])*np.sin(2*math.pi*np.meshgrid(np.linspace(0,1,16,endpoint=False),np.linspace(0,1,16,endpoint=False))[1])).ravel(), np.full(256, 3.0)]).ravel(),
             np.array([0.02*17**2*0.25, 1.0, 3.0]), {"mode": "stencil_2d", "nx": 16, "ny": 16}, 0.2),
            ("gray_scott_2d_expr",
             ["p[0]*lap2d_neumann(0)-u[0]*u[1]*u[1]+p[2]*(1.0-u[0])", "p[1]*lap2d_neumann(1)+u[0]*u[1]*u[1]-(p[2]+p[3])*u[1]"],
             np.column_stack([1-0.5*(np.add.outer((np.arange(1,17)/17-0.5)**2,(np.arange(1,17)/17-0.5)**2).ravel()<0.15**2), 0.25*(np.add.outer((np.arange(1,17)/17-0.5)**2,(np.arange(1,17)/17-0.5)**2).ravel()<0.15**2)]).ravel(),
             np.array([2e-5*17**2, 1e-5*17**2, 0.030, 0.062]), {"mode": "stencil_2d", "nx": 16, "ny": 16}, 10.0),
            ("allen_cahn_2d_expr",
             ["p[0]*lap2d_periodic(0)+u[0]-u[0]*u[0]*u[0]"],
             np.tanh((0.5 - np.sqrt(np.add.outer((-1+np.arange(1,33)*2/32)**2, (-1+np.arange(1,33)*2/32)**2))) / (0.05*math.sqrt(2.0))).ravel(),
             np.array([0.0025*32**2*0.25]), {"mode": "stencil_2d", "nx": 32, "ny": 32}, 1.0),
        ):
            te_e = np.linspace(0.0, t_end_e, 21)
            rc = mosaic_ode.solve_ivp(None, (0.0, t_end_e), y0_e, method="DOPRI5", t_eval=te_e, rhs_expr=exprs, params=params_e, stencil=stencil_e, gpu="off", rtol=1e-8, atol=1e-10)
            rg = mosaic_ode.solve_ivp(None, (0.0, t_end_e), y0_e, method="DOPRI5", t_eval=te_e, rhs_expr=exprs, params=params_e, stencil=stencil_e, gpu="on", nvrtc_lib_path=str(NVRTC_LIB), cache_dir=str(cache_dir), rtol=1e-8, atol=1e-10)
            diff = _max_abs(rg.y, rc.y)
            m12[name] = {"gpu_used": bool(rg.gpu_used), "max_abs_diff_gpu_vs_cpu": diff, "nvrtc_compile_ns": int(rg.nvrtc_compile_ns),
                         "audit_scope": "parity_only_no_step_ledger", "false_acceptances": None}
            ok12 = ok12 and rc.success and rg.success and rg.gpu_used and diff <= 1e-9

        # Native Brusselator 1D 512 closed-loop BAGETHMW + GPU Gray-Scott 2048 + GPU Allen-Cahn 4096 (step_oracle audited!)
        env = {**os.environ, "MOSAIC_CUDA_FAST_LIB": str(CUDA_LIB)}
        lp_j = tp / "p12_bruss512_jfnk.jsonl"
        pj = subprocess.run(
            [str(FACTORIAL_BIN), "--flags", "BAGETHMW", "--case", "0", "--tau", "1e-4", "--rtol", "1e-6", "--atol", "1e-8",
             "--rescue-trigger", "50.0", "--ic-builtin", "--coupling", "closed-loop", "--audit-ledger", str(lp_j)],
            env=env, capture_output=True, check=True, timeout=120,
        )
        mj = json.loads(pj.stderr.decode("utf-8"))
        yj = np.frombuffer(pj.stdout, dtype=np.float64).reshape(101, 512)
        sha_j_chk = compute_traj_sha256(512, 101, int(mj["counters"]["accepted_steps"]), yj)
        recs_j = load_step_ledger(lp_j)
        end_j_match = bool(np.allclose(np.asarray(recs_j[-1]["y1"], dtype=np.float64), yj[-1], rtol=1e-12, atol=1e-12))
        ref0 = np.load(ref_dir / "0-Radau.npy", allow_pickle=False)
        l2_0, wrms_0 = errors(yj, ref0)
        rep_j = replay_step_ledger(recs_j, rhs=brusselator_1d_rhs, expected_accept_count=int(mj["counters"]["accepted_steps"]), traj_sha256=mj["traj_sha256"])
        m12["brusselator_1d_512_native_closed_loop"] = {
            "gpu_used": bool(mj["gpu_used"]), "coupling_mode": mj.get("coupling_mode"),
            "jfnk_gpu_solves": int(mj["module_stats"]["jfnk_gpu_solves"]),
            "traj_sha256_verified": (sha_j_chk == mj["traj_sha256"]),
            "final_ledger_y1_matches_traj_end": end_j_match,
            "rel_l2_vs_radau": l2_0, "max_wrms_vs_radau": wrms_0,
            "endpoint_err": float(np.max(np.abs(yj[-1] - ref0[-1]))),
            "interior_max_err": float(np.max(np.abs(yj[1:-1] - ref0[1:-1]))),
            "false_acceptances": rep_j["false_acceptances"], "audited_accept_count": rep_j["audited_accept_count"],
        }
        ok12 = (ok12 and mj["gpu_used"] and mj.get("coupling_mode") == "closed_loop_solver_coupled"
                and int(mj["module_stats"]["jfnk_gpu_solves"]) > 0
                and sha_j_chk == mj["traj_sha256"] and end_j_match
                and l2_0 <= 1e-4 and wrms_0 <= 1e-4 and _oracle_ok(rep_j))
        fa12 += rep_j["false_acceptances"]; ac12 += rep_j["audited_accept_count"]

        for cid, label, route, dim, rhs_fn, w_band, stol in (
            (0, "brusselator_1d_512_gpu_pcr", "RODAS5P_BANDED", 512, brusselator_1d_rhs, brusselator_1d_jac_ab, 1e-11),
            (1, "brusselator_1d_2048_gpu_pcr", "RODAS5P_BANDED", 2048, brusselator_1d_rhs, brusselator_1d_jac_ab, 1e-11),
            (2, "gray_scott_2d_2048_gpu_dopri5", "DOPRI5", 2048, lambda t, y: gray_scott_2d_rhs(t, y, 32), None, 1e-12),
            (3, "allen_cahn_2d_4096_gpu_tsit5", "TSIT5", 4096, lambda t, y: allen_cahn_2d_rhs(t, y, 64), None, 1e-12),
        ):
            y0_c = pde_problem(CASES[cid][0], dim)[0]
            lp_c = tp / f"p12_{label}.jsonl"
            rt_c = "1e-5" if cid == 3 else "1e-4"
            at_c = "1e-7" if cid == 3 else "1e-6"
            pc = subprocess.run(
                [str(COHORT_BIN), "--arm", "B", "--phase", "warm", "--warmups", "1", "--case", str(cid),
                 "--route", route, "--rtol", rt_c, "--atol", at_c, "--lib", str(CUDA_LIB), "--audit-ledger", str(lp_c)],
                input=y0_c.tobytes(), capture_output=True, check=True, timeout=120,
            )
            mc = json.loads(pc.stderr.decode("utf-8"))
            yc = np.frombuffer(pc.stdout, dtype=np.float64).reshape(101, dim)
            sha_c_chk = compute_traj_sha256(dim, 101, int(mc["counters"]["accepted_steps"]), yc)
            recs_c = load_step_ledger(lp_c)
            end_c_match = bool(np.allclose(np.asarray(recs_c[-1]["y1"], dtype=np.float64), yc[-1], rtol=1e-12, atol=1e-12))
            ref_c = np.load(ref_dir / f"{cid}-Radau.npy", allow_pickle=False)
            l2_c, wrms_c = errors(yc, ref_c)
            rep_c = replay_step_ledger(
                recs_c, rhs=rhs_fn, rodas_W_banded=w_band,
                expected_accept_count=int(mc["counters"]["accepted_steps"]),
                traj_sha256=mc["traj_sha256"], state_atol=stol, state_rtol=stol,
            )
            m12[label] = {
                "gpu_used": bool(mc["gpu"]), "fallback_triggered": int(mc.get("fallback_triggered", 0)),
                "traj_sha256_verified": (sha_c_chk == mc["traj_sha256"]),
                "final_ledger_y1_matches_traj_end": end_c_match,
                "rel_l2_vs_radau": l2_c, "max_wrms_vs_radau": wrms_c,
                "false_acceptances": rep_c["false_acceptances"], "audited_accept_count": rep_c["audited_accept_count"],
                "endpoint_err": float(np.max(np.abs(yc[-1] - ref_c[-1]))),
                "interior_max_err": float(np.max(np.abs(yc[1:-1] - ref_c[1:-1]))),
            }
            ok12 = (ok12 and mc["gpu"] and int(mc.get("fallback_triggered", 0)) == 0
                    and sha_c_chk == mc["traj_sha256"] and end_c_match
                    and l2_c <= 1e-4 and wrms_c <= 1e-4 and _oracle_ok(rep_c))
            fa12 += rep_c["false_acceptances"]; ac12 += rep_c["audited_accept_count"]

    probs.append({
        "id": "12_semidiscrete_pdes_nvrtc_parity",
        "passed": bool(ok12),
        "seconds": time.perf_counter() - t0,
        "false_acceptances": fa12,
        "audited_accept_count": ac12,
        "metrics": m12,
    })
    return probs


def _run_order_tables(tp: Path) -> dict[str, Any]:
    # 1. Fixed-step h, h/2, h/4, h/8 sweeps on smooth manufactured ODE y' = -y + sin(t) + cos(t), y(0)=0 => sin(t)
    #    Forces constant step h via rtol=1e6, atol=1e6, initial_step=h, max_step=h (step_oracle audited!).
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
            r, o = _solve_audited(
                f"ord_{m}_{h}", tp, method=m, rhs=rhs_m,
                jac=jac_m if m == "RODAS5P" else None,
                time_derivative=dt_m if m == "RODAS5P" else None,
                t_span=(0.0, t_end), y0=np.array([0.0]), is_autonomous=False,
                rtol=1e6, atol=1e6, initial_step=h, max_step=h,
                audit_oracle=True,
            )
            exp_steps = round(t_end / h)
            assert int(r["counters"]["accepted_steps"]) == exp_steps, (m, h, r["counters"])
            assert int(r["counters"]["rejected_steps"]) == 0, (m, h, r["counters"])
            assert _oracle_ok(o), (m, h, o)
            err = abs(float(r["y"][-1, 0]) - y_ex)
            rows.append({"h": h, "steps": exp_steps, "rejected": 0, "err": err,
                         "oracle_false_acceptances": o["false_acceptances"]})
        ps = [math.log2(rows[i]["err"] / rows[i + 1]["err"]) for i in range(len(rows) - 1) if rows[i + 1]["err"] > 0]
        py_fixed[m] = {"rows": rows, "orders": ps, "min_order": min(ps) if ps else None}

    # 2. C++ exact step_fixed / bootstrap_fixed_order orders from weaveode_poly_cpu_backbone_test
    cpp_out = subprocess.check_output([str(CPP_ORDER_BIN)], text=True, timeout=60)
    cpp_orders: dict[str, float] = {}
    for line in cpp_out.splitlines():
        m_obj = re.search(r"\[N02-A1\]\s+(.+?)\s+global order\s*=\s*([0-9.]+)", line)
        if m_obj:
            cpp_orders[m_obj.group(1)] = float(m_obj.group(2))

    # 3. Stiff Prothero-Robinson h * lambda order-reduction table (RODAS5P fixed h)
    pr_rows = []
    for lam in (-10.0, -100.0, -1000.0, -10000.0):
        rhs_pr = lambda t, y, lv=lam: np.array([lv * (y[0] - math.sin(t)) + math.cos(t)], dtype=np.float64)
        jac_pr = lambda t, y, lv=lam: np.array([[lv]], dtype=np.float64)
        dt_pr = lambda t, y, lv=lam: np.array([-lv * math.cos(t) - math.sin(t)], dtype=np.float64)
        sub = []
        for h in (0.25, 0.125, 0.0625, 0.03125):
            r = _native.solve_poly_session(
                method="RODAS5P", rhs=rhs_pr, jac=jac_pr, time_derivative=dt_pr,
                t_span=(0.0, 1.0), y0=np.array([0.0]), is_autonomous=False,
                rtol=1e6, atol=1e6, initial_step=h, max_step=h,
            )
            assert r["success"] and int(r["counters"]["accepted_steps"]) == round(1.0 / h) and int(r["counters"]["rejected_steps"]) == 0
            err = abs(float(r["y"][-1, 0]) - math.sin(1.0))
            sub.append({"h": h, "h_lambda": h * lam, "steps": int(r["counters"]["accepted_steps"]), "rejected": int(r["counters"]["rejected_steps"]), "err": err})
        ps = [math.log2(sub[i]["err"] / sub[i + 1]["err"]) for i in range(len(sub) - 1) if sub[i + 1]["err"] > 0]
        pr_rows.append({"lambda": lam, "rows": sub, "orders": ps})

    # 4. Non-normal 4x4 stiff order-reduction table
    lam4 = -np.geomspace(1.0, 1000.0, 4)
    A4 = np.diag(lam4)
    for i in range(3):
        A4[i, i + 1] = 25.0 * (4 - i) / 4
    y0_4 = np.linspace(1.0, 0.2, 4)
    ex4 = expm(0.5 * A4) @ y0_4
    nn_rows = []
    for h in (0.125, 0.0625, 0.03125, 0.015625):
        r = _native.solve_poly_session(
            method="RODAS5P", rhs=lambda t, y: A4 @ y, jac=lambda t, y: A4,
            t_span=(0.0, 0.5), y0=y0_4, is_autonomous=True, rtol=1e6, atol=1e6, initial_step=h, max_step=h,
        )
        assert r["success"] and int(r["counters"]["accepted_steps"]) == round(0.5 / h) and int(r["counters"]["rejected_steps"]) == 0
        nn_rows.append({"h": h, "h_lambda_max": h * -1000.0, "steps": int(r["counters"]["accepted_steps"]), "rejected": int(r["counters"]["rejected_steps"]), "err": float(np.linalg.norm(r["y"][-1] - ex4))})
    nn_ps = [math.log2(nn_rows[i]["err"] / nn_rows[i + 1]["err"]) for i in range(len(nn_rows) - 1) if nn_rows[i + 1]["err"] > 0]

    gate_ok = (
        cpp_orders.get("DOPRI5 fixed-step", 0.0) >= 4.8
        and cpp_orders.get("TSIT5 fixed-step", 0.0) >= 4.8
        and cpp_orders.get("RODAS5P(backend=0) Kaps", 0.0) >= 4.8
        and py_fixed["DOPRI5"]["orders"][-1] >= 4.8
        and py_fixed["TSIT5"]["orders"][-1] >= 4.8
        and py_fixed["RODAS5P"]["orders"][-1] >= 4.8
    )
    # 5. Adaptive tolerance work-precision table (explicitly separate from fixed-h order!)
    adaptive_wp: dict[str, list[dict[str, Any]]] = {}
    for m in ("DOPRI5", "TSIT5", "RODAS5P"):
        rows_a = []
        for rt in (1e-4, 1e-6, 1e-8, 1e-10):
            r = _native.solve_poly_session(
                method=m, rhs=rhs_m, jac=jac_m if m == "RODAS5P" else None,
                time_derivative=dt_m if m == "RODAS5P" else None,
                t_span=(0.0, t_end), y0=np.array([0.0]), is_autonomous=False,
                rtol=rt, atol=rt / 100.0,
            )
            rows_a.append({
                "rtol": rt, "atol": rt / 100.0, "nfev": int(r["counters"]["rhs_evals"]),
                "accepted": int(r["counters"]["accepted_steps"]),
                "endpoint_err": abs(float(r["y"][-1, 0]) - y_ex),
            })
        adaptive_wp[m] = rows_a

    return {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N04",
        "smooth_5th_order_gate_passed": bool(gate_ok),
        "python_fixed_h_sweeps": py_fixed,
        "cpp_exact_step_fixed_orders": cpp_orders,
        "adaptive_tolerance_work_precision": adaptive_wp,
        "stiff_prothero_robinson_h_lambda": pr_rows,
        "stiff_nonnormal_4x4_h_lambda": {"rows": nn_rows, "orders": nn_ps},
    }


def _run_pde_crosscheck(ref_dir: Path) -> dict[str, Any]:
    store = Store()
    refs: dict[tuple[int, str], np.ndarray] = {}
    hashes: dict[str, str] = {}
    for cid in range(len(CASES)):
        for m in ("Radau", "BDF"):
            rec = reference(cid, m, ref_dir / f"{cid}-{m}.npy", store=store)
            refs[cid, m] = read_table(rec)
            hashes[f"{cid}-{m}"] = rec["sha256"]

    # Independent IC/BC/component-order RHS parity on BOTH y0 AND fixed-seed asymmetric perturbed state!
    rng_p = np.random.default_rng(20261227)
    rhs_parity: dict[str, dict[str, float]] = {}
    for cid, oracle_fn in (
        (0, brusselator_1d_rhs),
        (1, brusselator_1d_rhs),
        (2, lambda t, y: gray_scott_2d_rhs(t, y, 32)),
        (3, lambda t, y: allen_cahn_2d_rhs(t, y, 64)),
    ):
        model, n = CASES[cid]
        y0, rr_rhs, _, _ = pde_problem(model, n)
        m_g = n // 2 if model == "brusselator" else int(round(math.sqrt(n // (2 if model == "gray_scott" else 1))))
        op_scale = (
            0.02 * (m_g + 1) ** 2 * 4.0 if model == "brusselator"
            else (2e-5 * (m_g + 1) ** 2 * 8.0 if model == "gray_scott" else 0.0025 * (m_g / 2) ** 2 * 8.0)
        )
        y_pert = y0 + 0.1 * rng_p.standard_normal(n)
        res_pair = {}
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
        rhs_parity[f"{model}_{n}"] = res_pair

    cell_rows = []
    all_admitted = True
    for model, n, tau in CELLS:
        cid = CASES.index((model, n))
        d_l2, d_wrms = errors(refs[cid, "BDF"], refs[cid, "Radau"])
        ok = (d_l2 <= tau / 100.0) and (d_wrms <= tau / 100.0)
        all_admitted = all_admitted and ok
        cell_rows.append({
            "model": model, "dim": n, "tau": tau, "limit": tau / 100.0,
            "d_ref_l2": d_l2, "d_ref_wrms": d_wrms, "admitted": bool(ok),
        })

    return {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N04",
        "all_cells_admitted": bool(all_admitted),
        "all_rhs_ic_bc_parity_ok": all(v["max_stencil_scaled_diff"] <= 1e-13 for v in rhs_parity.values()),
        "reference_sha256": hashes,
        "rhs_ic_bc_component_order_diff": rhs_parity,
        "cells": cell_rows,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mosaic-v10q-n04-") as td:
        tp = Path(td)
        ref_dir = tp / "refs"
        ref_dir.mkdir()
        crosscheck = _run_pde_crosscheck(ref_dir)
        orders = _run_order_tables(tp)
        problems = _run_12_problems(tp, ref_dir)

    all_probs = all(p["passed"] for p in problems)
    total_fa = sum(p["false_acceptances"] for p in problems if p["false_acceptances"] is not None)
    total_aud = sum(p.get("audited_accept_count", 0) for p in problems)
    battery = {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N04",
        "port": "numerical_battery",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "all_passed": bool(all_probs and orders["smooth_5th_order_gate_passed"] and crosscheck["all_cells_admitted"] and crosscheck["all_rhs_ic_bc_parity_ok"]),
        "problem_count": len(problems),
        "problems_passed": sum(1 for p in problems if p["passed"]),
        "total_audited_steps": total_aud,
        "total_false_acceptances": total_fa,
        "problems": problems,
    }
    (OUT_DIR / "BATTERY.json").write_text(json.dumps(battery, indent=2) + "\n")
    (OUT_DIR / "ORDER_TABLES.json").write_text(json.dumps(orders, indent=2) + "\n")
    (OUT_DIR / "PDE_REFERENCE_CROSSCHECK.json").write_text(json.dumps(crosscheck, indent=2) + "\n")
    print(f"N04 battery={battery['problems_passed']}/{battery['problem_count']} orders={orders['smooth_5th_order_gate_passed']} refs={crosscheck['all_cells_admitted']} fa={total_fa} audited={total_aud}")
    for p in problems:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']} fa={p['false_acceptances']}")
    return 0 if battery["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
