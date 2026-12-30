"""S04 CPU-only numerical accuracy, order, API coverage, and PDE reference cross-check runner.

Never writes to frozen `research/mosaic_v10q_qualification/N04/`.
Writes raw step ledgers to HDD (`--raw-dir`) and summary JSON to `--out`
(default: `research/mosaic_shared_20261230/S04/NUMERICS.json`).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys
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
DEFAULT_OUT = ROOT / "research/mosaic_shared_20261230/S04/NUMERICS.json"
DEFAULT_RAW = Path("/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s04")
COHORT_CPU = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
FACTORIAL_CPU = ROOT / "build-verify/mosaic_native_factorial_driver"
CPP_ORDER_BIN = ROOT / "build-verify/weaveode_poly_cpu_backbone_test"
CONFIRM_REF_DIR = ROOT / "build-verify/references"
TARGETS = (1e-4, 1e-6, 1e-8)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel_l2(y: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref))
    return float(np.linalg.norm(y - ref)) if denom == 0.0 else float(np.linalg.norm(y - ref) / denom)


def _max_abs(y: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(y - ref)))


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
) -> tuple[dict[str, Any], dict[str, Any]]:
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
    raw = _native.solve_poly_session(
        method=method,
        rhs=rhs,
        t_span=t_span,
        y0=y0_arr,
        t_eval=None if t_eval is None else np.ascontiguousarray(t_eval, dtype=np.float64),
        dense_output=bool(dense_output),
        events=ev_specs,
        rtol=float(rtol),
        atol=atol_arg,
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
    records = load_step_ledger(ledger)
    accepted = int(raw["counters"]["accepted_steps"])
    exp_atol_s = float(np.min(atol_arg)) if atol_is_vec else float(atol_arg)
    exp_atol_v = atol_arg if atol_is_vec else None
    rep = replay_step_ledger(
        records,
        rhs=rhs,
        jac_dense=jac,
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
    rep["ledger_path"] = str(ledger)
    rep["ledger_sha256"] = _sha256_file(ledger)
    return raw, rep


def _eval_dense_raw(raw: dict[str, Any], t_query: np.ndarray) -> np.ndarray:
    sol = mosaic_ode.MosaicDenseOutput(
        t_starts=raw["dense_t0"],
        t_ends=raw["dense_t1"],
        node_vals=raw["dense_nodes"],
        completed=bool(raw["success"]),
    )
    return sol(t_query)


def _oracle_ok(rep: dict[str, Any]) -> bool:
    return bool(
        rep["passed"]
        and type(rep["false_acceptances"]) is int
        and rep["false_acceptances"] == 0
        and rep["audited_accept_count"] == rep["expected_accept_count"] > 0
    )


def _run_api_21_combos() -> dict[str, Any]:
    """Verify the 7 methods x 3 input modes (callable, rhs_expr, case_id) = 21 matrix cells.

    Note: case_id mode is supported only on AUTO and RODAS5P; all other methods must
    raise a clean capability ValueError.
    """
    methods = ("AUTO", "DOPRI5", "TSIT5", "RODAS5P", "BDF", "LAWSON", "JFNK")
    case_id_supported = {"AUTO", "RODAS5P"}
    grid = np.linspace(0.0, 1.0, 21)
    osc_rhs = lambda t, y: np.array([y[1], -y[0]], dtype=np.float64)
    osc_jac = lambda t, y: np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    matrix: list[dict[str, Any]] = []
    ok_all = True

    for m in methods:
        # Mode 1: callable (CPU explicit gpu="off")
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

        # Mode 2: rhs_expr (CPU gpu="off")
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

        # Mode 3: case_id (supported ONLY on AUTO and RODAS5P; strict check for others)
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

    return {
        "total_combinations": len(matrix),
        "all_passed": bool(ok_all and len(matrix) == 21),
        "combinations": matrix,
    }


def _run_pde_crosscheck_and_cpu_12cells(ledger_dir: Path) -> dict[str, Any]:
    store = Store()
    refs: dict[tuple[int, str], np.ndarray] = {}
    hashes: dict[str, str] = {}
    for cid in range(len(CASES)):
        for m in ("Radau", "BDF"):
            path = CONFIRM_REF_DIR / f"{cid}-{m}.npy"
            if path.exists():
                arr = np.load(path, allow_pickle=False)
                refs[cid, m] = arr
                hashes[f"{cid}-{m}"] = _sha256_file(path.resolve())
            else:
                rec = reference(cid, m, ledger_dir / f"refs/{cid}-{m}.npy", store=store)
                refs[cid, m] = read_table(rec)
                hashes[f"{cid}-{m}"] = rec["sha256"]

    # RHS IC/BC/component-order parity on y0 and perturbed asymmetric state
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

    # 12 confirmation cells: CPU-only arm A calibration (error-only, up to 6 10x refinements) + step_oracle replay
    cell_rows = []
    all_admitted = True
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for model, n, tau in CELLS:
        cid = CASES.index((model, n))
        d_l2, d_wrms = errors(refs[cid, "BDF"], refs[cid, "Radau"])
        ref_ok = (d_l2 <= tau / 100.0) and (d_wrms <= tau / 100.0)
        route = "RODAS5P_BANDED" if cid < 2 else ("DOPRI5_DENSE" if cid == 2 else "TSIT5_DENSE")
        rhs_fn = brusselator_1d_rhs if cid < 2 else (
            (lambda t, y: gray_scott_2d_rhs(t, y, 32)) if cid == 2 else (lambda t, y: allen_cahn_2d_rhs(t, y, 64))
        )
        w_band = brusselator_1d_jac_ab if cid < 2 else None
        chosen = None
        rtol = tau
        atol = tau / 100.0
        for attempt in range(6):
            cmd = [
                str(COHORT_CPU), "--arm", "A", "--phase", "cold",
                "--case", str(cid), "--ic-builtin", "--route", route,
                "--rtol", f"{rtol:.16g}", "--atol", f"{atol:.16g}",
            ]
            p = subprocess.run(cmd, env=env, capture_output=True, check=True, timeout=120)
            m = json.loads(p.stderr.decode("utf-8"))
            y = np.frombuffer(p.stdout, dtype=np.float64).reshape(101, n)
            e_l2, e_wrms = errors(y, refs[cid, "Radau"])
            if (e_l2 + d_l2 <= tau) and (e_wrms + d_wrms <= tau) and (e_l2 - d_l2 > 0.0) and (e_wrms - d_wrms > 0.0):
                lp = ledger_dir / f"confirm_cpu_c{cid}_{tau:.0e}.jsonl"
                pa = subprocess.run([*cmd, "--audit-ledger", str(lp)], env=env, capture_output=True, check=True, timeout=120)
                ma = json.loads(pa.stderr.decode("utf-8"))
                ya = np.frombuffer(pa.stdout, dtype=np.float64).reshape(101, n)
                assert ya.tobytes() == y.tobytes() and ma["traj_sha256"] == m["traj_sha256"]
                assert ma["gpu"] is False and ma["false_acceptances"] is None
                recs = load_step_ledger(lp)
                rep = replay_step_ledger(
                    recs, rhs=rhs_fn, rodas_W_banded=w_band,
                    expected_accept_count=int(ma["counters"]["accepted_steps"]),
                    traj_sha256=ma["traj_sha256"],
                    expected_rtol=rtol, expected_atol=atol,
                    require_wrms_match=True,
                    state_atol=1e-11 if cid < 2 else 1e-12,
                    state_rtol=1e-11 if cid < 2 else 1e-12,
                )
                chosen = {
                    "route": route, "rtol": rtol, "atol": atol, "refinements": attempt,
                    "e_l2": e_l2, "e_wrms": e_wrms,
                    "cpu_seconds": float(m["seconds"]),
                    "accepted_steps": int(m["counters"]["accepted_steps"]),
                    "audited_accept_count": rep["audited_accept_count"],
                    "false_acceptances": rep["false_acceptances"],
                    "oracle_passed": bool(rep["passed"]),
                    "traj_sha256": m["traj_sha256"],
                    "ledger_path": str(lp),
                    "ledger_sha256": _sha256_file(lp),
                }
                break
            rtol *= 0.1
            atol *= 0.1
        ok = bool(ref_ok and chosen is not None and chosen["oracle_passed"] and chosen["false_acceptances"] == 0)
        all_admitted = all_admitted and ok
        cell_rows.append({
            "model": model, "dim": n, "tau": tau, "limit": tau / 100.0,
            "d_ref_l2": d_l2, "d_ref_wrms": d_wrms, "ref_admitted": bool(ref_ok),
            "cpu_result": chosen, "cell_passed": ok,
        })

    return {
        "scope": "cpu_only_confirmation_grid_accuracy_and_reference_crosscheck",
        "all_cells_admitted": bool(all_admitted),
        "all_rhs_ic_bc_parity_ok": all(v["max_stencil_scaled_diff"] <= 1e-13 for v in rhs_parity.values()),
        "reference_sha256": hashes,
        "rhs_ic_bc_component_order_diff": rhs_parity,
        "cells": cell_rows,
    }


def _run_12_cpu_problems(ledger_dir: Path) -> list[dict[str, Any]]:
    probs: list[dict[str, Any]] = []

    # 1. Linear exponential decay
    te = np.linspace(0.0, 5.0, 101)
    r1, o1 = _solve_audited(
        "p01_decay", ledger_dir, method="TSIT5", rhs=lambda t, y: -2.0 * y, t_span=(0.0, 5.0),
        y0=np.array([1.0]), t_eval=te, dense_output=True, rtol=1e-9, atol=1e-11, is_autonomous=True,
    )
    exact1 = np.exp(-2.0 * te)[None, :]
    err1 = _max_abs(r1["y"].T, exact1)
    derr1 = _max_abs(_eval_dense_raw(r1, te), exact1)
    probs.append({"id": "01_linear_exponential_decay", "passed": bool(r1["success"] and err1 <= 1e-8 and derr1 <= 1e-8 and _oracle_ok(o1)),
                  "false_acceptances": o1["false_acceptances"], "audited_accept_count": o1["audited_accept_count"],
                  "metrics": {"max_abs_err": err1, "dense_max_abs_err": derr1}})

    # 2. Linear vector stiff diagonal + non-normal
    te2 = np.linspace(0.0, 2.0, 51)
    ok2, m2, fa2, ac2 = True, {}, 0, 0
    for n in (2, 16):
        lam = -np.geomspace(1.0, 1000.0, n)
        J = np.diag(lam)
        r, o = _solve_audited(
            f"p02_diag_{n}", ledger_dir, method="RODAS5P", rhs=lambda t, y, lv=lam: lv * y,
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
                f"p02_nn_{n}_{m}", ledger_dir, method=m, rhs=lambda t, y, mat=A: mat @ y,
                t_span=(0.0, 2.0), y0=y0, t_eval=te2, jac=lambda t, y, mat=A: mat,
                is_autonomous=True, rtol=1e-7, atol=1e-9,
            )
            e = _rel_l2(r["y"].T, exact)
            m2[f"nonnormal_{n}_{m}_rel_l2"] = e
            ok2 = ok2 and r["success"] and e <= 1e-5 and _oracle_ok(o)
            fa2 += o["false_acceptances"]; ac2 += o["audited_accept_count"]
    probs.append({"id": "02_linear_vector_stiff_diag_nonnormal", "passed": bool(ok2),
                  "false_acceptances": fa2, "audited_accept_count": ac2, "metrics": m2})

    # 3. Prothero-Robinson non-autonomous stiff
    lam = -1000.0
    te3 = np.linspace(0.0, 5.0, 101)
    r3, o3 = _solve_audited(
        "p03_pr", ledger_dir, method="RODAS5P",
        rhs=lambda t, y: np.array([lam * (y[0] - math.sin(t)) + math.cos(t)], dtype=np.float64),
        jac=lambda t, y: np.array([[lam]], dtype=np.float64),
        time_derivative=lambda t, y: np.array([-lam * math.cos(t) - math.sin(t)], dtype=np.float64),
        t_span=(0.0, 5.0), y0=np.array([0.0]), t_eval=te3, is_autonomous=False, rtol=1e-8, atol=1e-10,
    )
    err3 = _max_abs(r3["y"].T, np.sin(te3)[None, :])
    probs.append({"id": "03_prothero_robinson", "passed": bool(r3["success"] and err3 <= 1e-7 and _oracle_ok(o3)),
                  "false_acceptances": o3["false_acceptances"], "audited_accept_count": o3["audited_accept_count"],
                  "metrics": {"lambda": lam, "max_abs_err": err3}})

    # 4. LAWSON exact carrier & nonlinear perturbation (no step ledger wired -> false_acceptances=None)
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
    probs.append({"id": "04_harmonic_damped_rotation_lawson",
                  "passed": bool(rh.success and rd.success and rnl.success and eh <= 1e-12 and ed <= 1e-12 and enl <= 1e-7),
                  "false_acceptances": None, "audited_accept_count": 0,
                  "audit_note": "LAWSON step ledger not wired; false_acceptances preserved as null",
                  "metrics": {"harmonic_err": eh, "damped_err": ed, "nonlinear_carrier_err": enl, "derivative_calls_linear": int(rd.derivative_calls)}})

    # 5. Conservative Hamiltonian (Duffing) + oscillation phase drift
    te5 = np.linspace(0.0, 50.0, 201)
    r5, o5 = _solve_audited(
        "p05_duffing", ledger_dir, method="TSIT5",
        rhs=lambda t, y: np.array([y[1], -y[0] - 0.5 * y[0]**3], dtype=np.float64),
        t_span=(0.0, 50.0), y0=np.array([1.2, 0.3]), t_eval=te5, is_autonomous=True, rtol=1e-10, atol=1e-12,
    )
    y5 = r5["y"].T
    H = 0.5 * y5[1]**2 + 0.5 * y5[0]**2 + 0.125 * y5[0]**4
    drift5 = float(np.max(np.abs(H - H[0])) / abs(H[0]))
    probs.append({"id": "05_conservative_hamiltonian", "passed": bool(r5["success"] and drift5 <= 1e-8 and _oracle_ok(o5)),
                  "false_acceptances": o5["false_acceptances"], "audited_accept_count": o5["audited_accept_count"],
                  "metrics": {"max_rel_energy_drift": drift5}})

    # 6. Manufactured Riccati + terminal event + dense OOB rejection
    te6 = np.linspace(0.0, 3.0, 61)
    rp6, op6 = _solve_audited(
        "p06_tanh", ledger_dir, method="DOPRI5",
        rhs=lambda t, y: np.array([1.0 - y[0]*y[0]], dtype=np.float64),
        t_span=(0.0, 3.0), y0=np.array([0.0]), t_eval=te6, is_autonomous=True, rtol=1e-9, atol=1e-11,
    )
    err6 = _max_abs(rp6["y"].T[0], np.tanh(te6))
    stop10 = lambda t, y: float(y[0] - 10.0)
    stop10.terminal = True; stop10.direction = 1
    rr6, or6 = _solve_audited(
        "p06_riccati", ledger_dir, method="TSIT5",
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
        "false_acceptances": op6["false_acceptances"] + or6["false_acceptances"],
        "audited_accept_count": op6["audited_accept_count"] + or6["audited_accept_count"],
        "metrics": {"tanh_err": err6, "riccati_t_event": t_ev, "riccati_t_err": abs(t_ev - 0.9), "riccati_y_event": y_ev, "dense_oob_rejected": oob_rejected},
    })

    # 7. Robertson stiff mass conservation + positivity (RODAS5P & BDF)
    rob_rhs = lambda t, y: np.array([-0.04*y[0] + 1e4*y[1]*y[2], 0.04*y[0] - 1e4*y[1]*y[2] - 3e7*y[1]**2, 3e7*y[1]**2], dtype=np.float64)
    rob_jac = lambda t, y: np.array([[-0.04, 1e4*y[2], 1e4*y[1]], [0.04, -1e4*y[2] - 6e7*y[1], -1e4*y[1]], [0.0, 6e7*y[1], 0.0]], dtype=np.float64)
    te7 = np.concatenate([[0.0], np.geomspace(1e-6, 1e5, 100)])
    r7, o7 = _solve_audited(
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
    r7b, o7b = _solve_audited(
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
        "passed": bool(r7["success"] and r7b["success"] and mass_drift <= 1e-12 and min_conc >= 0.0 and rel7 <= 1e-7 and mass_drift_b <= 1e-11 and min_conc_b >= -1e-10 and rel7b <= 1e-4 and _oracle_ok(o7) and _oracle_ok(o7b)),
        "false_acceptances": o7["false_acceptances"] + o7b["false_acceptances"],
        "audited_accept_count": o7["audited_accept_count"] + o7b["audited_accept_count"],
        "metrics": {"rodas_mass_drift": mass_drift, "rodas_min": min_conc, "rodas_rel_l2": rel7,
                    "bdf_mass_drift": mass_drift_b, "bdf_min": min_conc_b, "bdf_rel_l2": rel7b},
    })

    # 8. HIRES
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
        "p08_hires", ledger_dir, method="RODAS5P", rhs=hires_rhs, jac=hires_jac,
        t_span=(0.0, 321.8122), y0=y0_8, t_eval=te8, is_autonomous=True, rtol=1e-9, atol=1e-12,
    )
    ref8 = scipy_solve_ivp(hires_rhs, (0.0, 321.8122), y0_8, method="Radau", t_eval=te8, jac=hires_jac, rtol=1e-12, atol=1e-14)
    rel8 = _rel_l2(r8["y"].T, ref8.y)
    min8 = float(np.min(r8["y"]))
    probs.append({"id": "08_hires", "passed": bool(r8["success"] and rel8 <= 1e-7 and min8 >= -1e-12 and _oracle_ok(o8)),
                  "false_acceptances": o8["false_acceptances"], "audited_accept_count": o8["audited_accept_count"],
                  "metrics": {"rel_l2_vs_radau": rel8, "min_concentration": min8}})

    # 9. Van der Pol AUTO switch (mu=100, 1000)
    ok9, m9, fa9, ac9 = True, {}, 0, 0
    for mu, t_end in ((100.0, 200.0), (1000.0, 2000.0)):
        v_rhs = lambda t, y, mv=mu: np.array([y[1], mv*(1-y[0]**2)*y[1]-y[0]], dtype=np.float64)
        v_jac = lambda t, y, mv=mu: np.array([[0.0, 1.0], [-2*mv*y[0]*y[1]-1, mv*(1-y[0]**2)]], dtype=np.float64)
        te9 = np.linspace(0.0, t_end, 101)
        r, o = _solve_audited(
            f"p09_vdp_{int(mu)}", ledger_dir, method="AUTO", rhs=v_rhs, jac=v_jac,
            t_span=(0.0, t_end), y0=np.array([2.0, 0.0]), t_eval=te9, is_autonomous=True, rtol=1e-7, atol=1e-9,
        )
        ref = scipy_solve_ivp(v_rhs, (0.0, t_end), [2.0, 0.0], method="Radau", t_eval=te9, jac=v_jac, rtol=1e-11, atol=1e-13)
        rel = _rel_l2(r["y"].T, ref.y)
        m9[f"mu_{int(mu)}"] = {"rel_l2_vs_radau": rel, "method_switches": int(r["method_switches"]), "false_acceptances": o["false_acceptances"]}
        ok9 = ok9 and r["success"] and r["method_switches"] > 0 and rel <= 1e-4 and _oracle_ok(o)
        fa9 += o["false_acceptances"]; ac9 += o["audited_accept_count"]
    probs.append({"id": "09_van_der_pol_auto_switch", "passed": bool(ok9),
                  "false_acceptances": fa9, "audited_accept_count": ac9, "metrics": m9})

    # 10. Oregonator
    s, w, q = 77.27, 0.161, 8.375e-6
    o_rhs = lambda t, y: np.array([s*(y[1]-y[0]*y[1]+y[0]-q*y[0]**2), (-y[1]-y[0]*y[1]+y[2])/s, w*(y[0]-y[2])], dtype=np.float64)
    o_jac = lambda t, y: np.array([[s*(1-y[1]-2*q*y[0]), s*(1-y[0]), 0.0], [-y[1]/s, (-1-y[0])/s, 1/s], [w, 0.0, -w]], dtype=np.float64)
    te10 = np.linspace(0.0, 360.0, 101)
    r10, o10 = _solve_audited(
        "p10_oreg", ledger_dir, method="RODAS5P", rhs=o_rhs, jac=o_jac,
        t_span=(0.0, 360.0), y0=np.array([1.0, 2.0, 3.0]), t_eval=te10, is_autonomous=True,
        rtol=1e-9, atol=1e-11, enforce_nonnegativity=True, nonneg_tol=1e-14,
    )
    ref10 = scipy_solve_ivp(o_rhs, (0.0, 360.0), [1.0, 2.0, 3.0], method="Radau", t_eval=te10, jac=o_jac, rtol=1e-11, atol=1e-13)
    rel10 = _rel_l2(r10["y"].T, ref10.y)
    min10 = float(np.min(r10["y"]))
    probs.append({"id": "10_oregonator", "passed": bool(r10["success"] and rel10 <= 1e-5 and min10 >= 0.0 and _oracle_ok(o10)),
                  "false_acceptances": o10["false_acceptances"], "audited_accept_count": o10["audited_accept_count"],
                  "metrics": {"rel_l2_vs_radau": rel10, "min_concentration": min10}})

    # 11. Chirped oscillator + fold + pitchfork (FUNCTION_ONLY => 0 derivative calls)
    te11 = np.linspace(0.0, 5.0, 201)
    c_rhs = lambda t, y: np.array([(10+20*t)*y[1], -(10+20*t)*y[0], -0.1*y[2]], dtype=np.float64)
    rc, oc = _solve_audited(
        "p11_chirp", ledger_dir, method="AUTO", rhs=c_rhs, t_span=(0.0, 5.0), y0=np.array([1.0, 0.0, 2.0]),
        t_eval=te11, is_autonomous=False, derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
    )
    phi = 10.0 * te11 + 10.0 * te11**2
    ec = _max_abs(rc["y"].T, np.vstack([np.cos(phi), -np.sin(phi), 2.0*np.exp(-0.1*te11)]))
    amp = float(np.max(np.abs(np.hypot(rc["y"].T[0], rc["y"].T[1]) - 1.0)))
    rf, of = _solve_audited(
        "p11_fold", ledger_dir, method="AUTO", rhs=lambda t, y: np.array([1.0 - y[0]**2], dtype=np.float64),
        t_span=(0.0, 4.0), y0=np.array([0.0]), t_eval=np.linspace(0, 4, 81),
        derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
    )
    ef = _max_abs(rf["y"].T[0], np.tanh(rf["t"]))
    rpf, opf = _solve_audited(
        "p11_pf", ledger_dir, method="AUTO", rhs=lambda t, y: np.array([y[0] - y[0]**3], dtype=np.float64),
        t_span=(0.0, 10.0), y0=np.array([0.05]), t_eval=np.linspace(0, 10, 101),
        derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
    )
    epf = _max_abs(rpf["y"].T[0], 0.05 / np.sqrt(0.05**2 + (1-0.05**2)*np.exp(-2*rpf["t"])))
    dc = sum(int(r["counters"][k]) for r in (rc, rf, rpf) for k in ("jacobian_evals", "jvp_evals", "fd_rhs_evals", "time_deriv_evals"))
    probs.append({
        "id": "11_chirped_oscillator_fold_function_only",
        "passed": bool(rc["success"] and int(rc["method_switches"]) == 0 and rf["success"] and rpf["success"] and dc == 0 and amp <= 1e-6 and ec <= 1e-5 and ef <= 1e-8 and epf <= 1e-8 and _oracle_ok(oc) and _oracle_ok(of) and _oracle_ok(opf)),
        "false_acceptances": oc["false_acceptances"] + of["false_acceptances"] + opf["false_acceptances"],
        "audited_accept_count": oc["audited_accept_count"] + of["audited_accept_count"] + opf["audited_accept_count"],
        "metrics": {"chirp_err": ec, "amp_drift": amp, "fold_err": ef, "pitchfork_err": epf, "derivative_calls": dc},
    })

    # 12. CPU-only semi-discrete PDE (native closed-loop CPU JFNK BETHMW on case 0 + AST rhs_expr CPU parity)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("MOSAIC_CUDA_FAST_LIB", None)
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
    rep_j = replay_step_ledger(
        load_step_ledger(lp_j), rhs=brusselator_1d_rhs,
        expected_accept_count=int(mj["counters"]["accepted_steps"]),
        traj_sha256=mj["traj_sha256"], expected_rtol=1e-6, expected_atol=1e-8,
        require_wrms_match=True,
    )
    # CPU rhs_expr check on Allen-Cahn 16x16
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
        "false_acceptances": rep_j["false_acceptances"],
        "audited_accept_count": rep_j["audited_accept_count"],
        "scope_note": "CPU-only; GPU PDE and NVRTC device runs are verified in S05",
        "metrics": {"cpu_jfnk_rel_l2": l2_0, "cpu_jfnk_wrms": wrms_0, "allen_cahn_expr_cpu_ok": bool(r_ac_expr.success)},
    })
    return probs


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
            r, o = _solve_audited(
                f"ord_{m}_{h}", ledger_dir, method=m, rhs=rhs_m,
                jac=jac_m if m == "RODAS5P" else None,
                time_derivative=dt_m if m == "RODAS5P" else None,
                t_span=(0.0, t_end), y0=np.array([0.0]), is_autonomous=False,
                rtol=1e6, atol=1e6, initial_step=h, max_step=h,
            )
            exp_steps = round(t_end / h)
            assert int(r["counters"]["accepted_steps"]) == exp_steps and int(r["counters"]["rejected_steps"]) == 0
            assert _oracle_ok(o), (m, h, o)
            err = abs(float(r["y"][-1, 0]) - y_ex)
            rows.append({"h": h, "steps": exp_steps, "err": err, "oracle_false_acceptances": o["false_acceptances"]})
        ps = [math.log2(rows[i]["err"] / rows[i + 1]["err"]) for i in range(len(rows) - 1) if rows[i + 1]["err"] > 0]
        py_fixed[m] = {"rows": rows, "orders": ps, "min_order": min(ps) if ps else None}

    cpp_out = subprocess.check_output([str(CPP_ORDER_BIN)], text=True, timeout=60)
    cpp_orders: dict[str, float] = {}
    for line in cpp_out.splitlines():
        m_obj = re.search(r"\[N02-A1\]\s+(.+?)\s+global order\s*=\s*([0-9.]+)", line)
        if m_obj:
            cpp_orders[m_obj.group(1)] = float(m_obj.group(2))

    # Separate stiff Prothero-Robinson h * lambda order-reduction table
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
            err = abs(float(r["y"][-1, 0]) - math.sin(1.0))
            sub.append({"h": h, "h_lambda": h * lam, "err": err})
        ps = [math.log2(sub[i]["err"] / sub[i + 1]["err"]) for i in range(len(sub) - 1) if sub[i + 1]["err"] > 0]
        pr_rows.append({"lambda": lam, "rows": sub, "orders": ps})

    gate_ok = (
        cpp_orders.get("DOPRI5 fixed-step", 0.0) >= 4.8
        and cpp_orders.get("TSIT5 fixed-step", 0.0) >= 4.8
        and cpp_orders.get("RODAS5P(backend=0) Kaps", 0.0) >= 4.8
        and py_fixed["DOPRI5"]["orders"][-1] >= 4.8
        and py_fixed["TSIT5"]["orders"][-1] >= 4.8
        and py_fixed["RODAS5P"]["orders"][-1] >= 4.8
    )
    return {
        "smooth_5th_order_gate_passed": bool(gate_ok),
        "python_fixed_h_sweeps": py_fixed,
        "cpp_exact_step_fixed_orders": cpp_orders,
        "stiff_prothero_robinson_h_lambda_separate": pr_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    args = ap.parse_args()
    out_resolved = args.out.resolve()
    raw_resolved = args.raw_dir.resolve()
    q_dir = (ROOT / "research/mosaic_v10q_qualification").resolve()
    if out_resolved.is_relative_to(q_dir):
        raise ValueError("refusing to write --out inside frozen v1.0q directory")
    if raw_resolved.is_relative_to(q_dir):
        raise ValueError("refusing to write --raw-dir inside frozen v1.0q directory")
    ledger_dir = raw_resolved / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    out_resolved.parent.mkdir(parents=True, exist_ok=True)

    api_matrix = _run_api_21_combos()
    orders = _run_order_tables(ledger_dir)
    problems = _run_12_cpu_problems(ledger_dir)
    crosscheck = _run_pde_crosscheck_and_cpu_12cells(ledger_dir)

    all_probs = all(p["passed"] for p in problems)
    total_fa_probs = sum(p["false_acceptances"] for p in problems if p["false_acceptances"] is not None)
    total_fa_cells = sum(c["cpu_result"]["false_acceptances"] for c in crosscheck["cells"] if c["cpu_result"] is not None)
    total_aud_probs = sum(p.get("audited_accept_count", 0) for p in problems)
    total_aud_cells = sum(c["cpu_result"]["audited_accept_count"] for c in crosscheck["cells"] if c["cpu_result"] is not None)

    doc = {
        "plan_id": "MOSAIC-SHARED-20261230",
        "node_id": "S04",
        "scope": "cpu_only",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "binaries": {
            "cohort_cpu_sha256": _sha256_file(COHORT_CPU),
            "factorial_cpu_sha256": _sha256_file(FACTORIAL_CPU),
            "native_so_sha256": _sha256_file(ROOT / "src/weaveode/_native.cpython-312-x86_64-linux-gnu.so"),
        },
        "support_boundary": {
            "mainline": "ODE (AUTO, DOPRI5, TSIT5, RODAS5P, BDF, LAWSON, JFNK)",
            "experimental": "regular mass-matrix systems",
            "research_only": "DAEs",
            "gpu_scope": "excluded_here_verified_in_S05",
        },
        "all_passed": bool(
            api_matrix["all_passed"]
            and orders["smooth_5th_order_gate_passed"]
            and all_probs
            and crosscheck["all_cells_admitted"]
            and crosscheck["all_rhs_ic_bc_parity_ok"]
            and total_fa_probs == 0
            and total_fa_cells == 0
        ),
        "total_audited_steps": total_aud_probs + total_aud_cells,
        "total_false_acceptances_audited": total_fa_probs + total_fa_cells,
        "lawson_false_acceptances": None,
        "api_21_matrix": api_matrix,
        "order_tables": orders,
        "problems_12": problems,
        "pde_crosscheck_12cells": crosscheck,
        "raw_ledger_root": str(ledger_dir),
    }
    out_resolved.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_passed": doc["all_passed"],
        "api_21": api_matrix["all_passed"],
        "orders_5th": orders["smooth_5th_order_gate_passed"],
        "probs": f"{sum(p['passed'] for p in problems)}/{len(problems)}",
        "cells_12": crosscheck["all_cells_admitted"],
        "rhs_parity": crosscheck["all_rhs_ic_bc_parity_ok"],
        "total_audited": doc["total_audited_steps"],
        "total_fa": doc["total_false_acceptances_audited"],
    }))
    if not doc["all_passed"]:
        for p in problems:
            if not p["passed"]:
                print("FAIL prob:", p)
        for c in api_matrix["combinations"]:
            if not c["passed"]:
                print("FAIL api:", c)
        for cell in crosscheck["cells"]:
            if not cell["cell_passed"]:
                print("FAIL cell:", cell)
    return 0 if doc["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
