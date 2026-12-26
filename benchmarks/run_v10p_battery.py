"""M10P-N05 12-problem canonical verification battery (VALIDATION_PROTOCOL §2).

Outputs `research/mosaic_v10p_prodgrade/N05/CANONICAL_BATTERY.json`.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp as scipy_solve_ivp
from scipy.linalg import expm

import mosaic_ode
from benchmarks.qualification import errors

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "research/mosaic_v10p_prodgrade/N05/CANONICAL_BATTERY.json"
REF_DIR = ROOT / "build-verify/references"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
NVRTC_LIB = ROOT / "build-cuda-verify/libmosaic_nvrtc_fast.so"


def _rel_l2(y: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref))
    if denom == 0.0:
        return float(np.linalg.norm(y - ref))
    return float(np.linalg.norm(y - ref) / denom)


def _max_abs(y: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(y - ref)))


def _prob_01_linear_decay() -> dict[str, Any]:
    t0 = time.perf_counter()
    t_eval = np.linspace(0.0, 5.0, 101)
    k = 2.0
    res = mosaic_ode.solve_ivp(
        lambda t, y: -k * y,
        (0.0, 5.0),
        [1.0],
        method="TSIT5",
        t_eval=t_eval,
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
    )
    exact = np.exp(-k * t_eval)[None, :]
    err = _max_abs(res.y, exact)
    dense_err = _max_abs(res.sol(t_eval), exact) if res.sol is not None else math.inf
    passed = bool(res.success and err <= 1e-8 and dense_err <= 1e-8 and res.false_acceptances is None)
    return {
        "id": "01_linear_exponential_decay",
        "passed": passed,
        "seconds": time.perf_counter() - t0,
        "metrics": {
            "method_used": res.method_used,
            "max_abs_err": err,
            "dense_max_abs_err": dense_err,
            "nfev": res.nfev,
        },
    }


def _prob_02_linear_vector_stiff() -> dict[str, Any]:
    t0 = time.perf_counter()
    t_eval = np.linspace(0.0, 2.0, 51)
    details: dict[str, Any] = {}
    ok = True

    # Diagonal 2x2 and 16x16 stiff
    for n in (2, 16):
        lam = -np.geomspace(1.0, 1000.0, n)
        y0 = np.ones(n, dtype=np.float64)
        J = np.diag(lam)
        res = mosaic_ode.solve_ivp(
            lambda t, y, lv=lam: lv * y,
            (0.0, 2.0),
            y0,
            method="RODAS5P",
            t_eval=t_eval,
            jac=lambda t, y, jm=J: jm,
            is_autonomous=True,
            rtol=1e-7,
            atol=1e-9,
        )
        exact = np.exp(np.outer(lam, t_eval))
        err = _rel_l2(res.y, exact)
        details[f"diag_{n}x{n}_rel_l2"] = err
        ok = ok and res.success and err <= 1e-6

    # Non-normal upper-triangular stiff 4x4 and 16x16
    for n in (4, 16):
        lam = -np.geomspace(1.0, 1000.0, n)
        A = np.diag(lam)
        for i in range(n - 1):
            A[i, i + 1] = 25.0 * (n - i) / n
        y0 = np.linspace(1.0, 0.2, n, dtype=np.float64)
        exact = np.column_stack([expm(tv * A) @ y0 for tv in t_eval])
        res_r = mosaic_ode.solve_ivp(
            lambda t, y, mat=A: mat @ y,
            (0.0, 2.0),
            y0,
            method="RODAS5P",
            t_eval=t_eval,
            jac=lambda t, y, mat=A: mat,
            is_autonomous=True,
            rtol=1e-7,
            atol=1e-9,
        )
        res_b = mosaic_ode.solve_ivp(
            lambda t, y, mat=A: mat @ y,
            (0.0, 2.0),
            y0,
            method="BDF",
            t_eval=t_eval,
            jac=lambda t, y, mat=A: mat,
            is_autonomous=True,
            rtol=1e-7,
            atol=1e-9,
        )
        er = _rel_l2(res_r.y, exact)
        eb = _rel_l2(res_b.y, exact)
        details[f"nonnormal_{n}x{n}_rodas5p_rel_l2"] = er
        details[f"nonnormal_{n}x{n}_bdf_rel_l2"] = eb
        ok = ok and res_r.success and res_b.success and er <= 1e-5 and eb <= 1e-5

    return {
        "id": "02_linear_vector_stiff_diag_nonnormal",
        "passed": bool(ok),
        "seconds": time.perf_counter() - t0,
        "metrics": details,
    }


def _prob_03_prothero_robinson() -> dict[str, Any]:
    t0 = time.perf_counter()
    lam = -1000.0
    t_eval = np.linspace(0.0, 5.0, 101)
    res = mosaic_ode.solve_ivp(
        lambda t, y: np.array([lam * (y[0] - math.sin(t)) + math.cos(t)], dtype=np.float64),
        (0.0, 5.0),
        [0.0],
        method="RODAS5P",
        t_eval=t_eval,
        jac=lambda t, y: np.array([[lam]], dtype=np.float64),
        time_derivative=lambda t, y: np.array([-lam * math.cos(t) - math.sin(t)], dtype=np.float64),
        is_autonomous=False,
        rtol=1e-8,
        atol=1e-10,
    )
    exact = np.sin(t_eval)[None, :]
    err = _max_abs(res.y, exact)
    passed = bool(res.success and err <= 1e-7 and res.false_acceptances is None)
    return {
        "id": "03_prothero_robinson",
        "passed": passed,
        "seconds": time.perf_counter() - t0,
        "metrics": {"lambda": lam, "max_abs_err": err, "nfev": res.nfev, "njev": res.njev},
    }


def _prob_04_harmonic_damped_rotation_lawson() -> dict[str, Any]:
    t0 = time.perf_counter()
    t_eval = np.linspace(0.0, 2.0, 101)
    y0 = np.array([1.0, 0.25], dtype=np.float64)

    # Pure harmonic (d=0, omega=20)
    omega_h = 20.0
    res_h = mosaic_ode.solve_ivp(
        None,
        (0.0, 2.0),
        y0,
        method="LAWSON",
        t_eval=t_eval,
        dense_output=True,
        lawson_blocks=np.array([[0.0, omega_h]], dtype=np.float64),
    )
    exact_h = np.vstack(
        [
            y0[0] * np.cos(omega_h * t_eval) - y0[1] * np.sin(omega_h * t_eval),
            y0[0] * np.sin(omega_h * t_eval) + y0[1] * np.cos(omega_h * t_eval),
        ]
    )
    err_h = _max_abs(res_h.y, exact_h)

    # Damped fast rotation (d=5, omega=100)
    damp_d = 5.0
    omega_d = 100.0
    res_d = mosaic_ode.solve_ivp(
        None,
        (0.0, 2.0),
        y0,
        method="LAWSON",
        t_eval=t_eval,
        dense_output=True,
        lawson_blocks=np.array([[damp_d, omega_d]], dtype=np.float64),
    )
    env = np.exp(-damp_d * t_eval)
    exact_d = env * np.vstack(
        [
            y0[0] * np.cos(omega_d * t_eval) - y0[1] * np.sin(omega_d * t_eval),
            y0[0] * np.sin(omega_d * t_eval) + y0[1] * np.cos(omega_d * t_eval),
        ]
    )
    err_d = _max_abs(res_d.y, exact_d)

    # Nonlinear perturbation over carrier: y' = A*y + 0.01 * [sin(y1), 0]
    def nl_res(t: float, y: np.ndarray) -> np.ndarray:
        return np.array([0.01 * math.sin(y[1]), 0.0], dtype=np.float64)

    def nl_full(t: float, y: np.ndarray) -> np.ndarray:
        return np.array([-0.5 * y[0] - 10.0 * y[1] + 0.01 * math.sin(y[1]), 10.0 * y[0] - 0.5 * y[1]], dtype=np.float64)

    res_nl = mosaic_ode.solve_ivp(
        nl_full,
        (0.0, 2.0),
        y0,
        method="LAWSON",
        t_eval=t_eval,
        lawson_blocks=np.array([[0.5, 10.0]], dtype=np.float64),
        lawson_residual=nl_res,
        rtol=1e-9,
        atol=1e-11,
    )
    ref_nl = scipy_solve_ivp(nl_full, (0.0, 2.0), y0, t_eval=t_eval, method="DOP853", rtol=1e-12, atol=1e-14)
    err_nl = _max_abs(res_nl.y, ref_nl.y)

    passed = bool(
        res_h.success
        and res_d.success
        and res_nl.success
        and err_h <= 1e-12
        and err_d <= 1e-12
        and err_nl <= 1e-7
    )
    return {
        "id": "04_harmonic_damped_rotation_lawson",
        "passed": passed,
        "seconds": time.perf_counter() - t0,
        "metrics": {
            "harmonic_max_abs_err": err_h,
            "damped_rotation_max_abs_err": err_d,
            "nonlinear_carrier_max_abs_err": err_nl,
            "derivative_calls_linear": res_d.derivative_calls,
        },
    }


def _prob_05_hamiltonian() -> dict[str, Any]:
    t0 = time.perf_counter()
    # Nonlinear Duffing oscillator: H(q, p) = 0.5*p^2 + 0.5*q^2 + 0.125*q^4
    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        q, p = y[0], y[1]
        return np.array([p, -q - 0.5 * q * q * q], dtype=np.float64)

    t_eval = np.linspace(0.0, 50.0, 201)
    y0 = np.array([1.2, 0.3], dtype=np.float64)
    res = mosaic_ode.solve_ivp(
        rhs, (0.0, 50.0), y0, method="TSIT5", t_eval=t_eval, rtol=1e-10, atol=1e-12
    )
    H = 0.5 * res.y[1] ** 2 + 0.5 * res.y[0] ** 2 + 0.125 * res.y[0] ** 4
    H0 = float(H[0])
    rel_drift = float(np.max(np.abs(H - H0)) / abs(H0))
    passed = bool(res.success and rel_drift <= 1e-8 and res.false_acceptances is None)
    return {
        "id": "05_conservative_hamiltonian",
        "passed": passed,
        "seconds": time.perf_counter() - t0,
        "metrics": {"H0": H0, "max_rel_energy_drift": rel_drift, "nfev": res.nfev},
    }


def _prob_06_manufactured_riccati() -> dict[str, Any]:
    t0 = time.perf_counter()
    t_eval = np.linspace(0.0, 3.0, 61)
    res_poly = mosaic_ode.solve_ivp(
        lambda t, y: np.array([1.0 - y[0] * y[0]], dtype=np.float64),
        (0.0, 3.0),
        [0.0],
        method="DOPRI5",
        t_eval=t_eval,
        rtol=1e-9,
        atol=1e-11,
    )
    poly_err = _max_abs(res_poly.y[0], np.tanh(t_eval))

    def stop_at_10(t: float, y: np.ndarray) -> float:
        return float(y[0] - 10.0)

    stop_at_10.terminal = True
    stop_at_10.direction = 1
    res_ric = mosaic_ode.solve_ivp(
        lambda t, y: np.array([y[0] * y[0]], dtype=np.float64),
        (0.0, 2.0),
        [1.0],
        method="TSIT5",
        t_eval=np.linspace(0.0, 2.0, 21),
        dense_output=True,
        events=stop_at_10,
        rtol=1e-10,
        atol=1e-12,
    )
    t_ev = float(res_ric.t_events[0][0]) if res_ric.t_events and res_ric.t_events[0].size else math.nan
    y_ev = float(res_ric.y_events[0][0, 0]) if res_ric.y_events and res_ric.y_events[0].size else math.nan
    oob_rejected = False
    if res_ric.sol is not None:
        try:
            res_ric.sol(0.95)
        except ValueError:
            oob_rejected = True

    passed = bool(
        res_poly.success
        and poly_err <= 1e-8
        and res_ric.success
        and res_ric.status == 1
        and abs(t_ev - 0.9) <= 1e-7
        and abs(y_ev - 10.0) <= 1e-7
        and oob_rejected
    )
    return {
        "id": "06_manufactured_nonlinear_riccati_event",
        "passed": passed,
        "seconds": time.perf_counter() - t0,
        "metrics": {
            "tanh_max_abs_err": poly_err,
            "riccati_status": res_ric.status,
            "riccati_t_event": t_ev,
            "riccati_y_event": y_ev,
            "dense_oob_rejected": oob_rejected,
        },
    }


def _prob_07_robertson() -> dict[str, Any]:
    t0 = time.perf_counter()

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        y0, y1, y2 = y[0], y[1], y[2]
        return np.array(
            [
                -0.04 * y0 + 1.0e4 * y1 * y2,
                0.04 * y0 - 1.0e4 * y1 * y2 - 3.0e7 * y1 * y1,
                3.0e7 * y1 * y1,
            ],
            dtype=np.float64,
        )

    def jac(t: float, y: np.ndarray) -> np.ndarray:
        y1, y2 = y[1], y[2]
        return np.array(
            [
                [-0.04, 1.0e4 * y2, 1.0e4 * y1],
                [0.04, -1.0e4 * y2 - 6.0e7 * y1, -1.0e4 * y1],
                [0.0, 6.0e7 * y1, 0.0],
            ],
            dtype=np.float64,
        )

    t_eval = np.concatenate([[0.0], np.geomspace(1e-6, 1e5, 100)])
    y0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    atol_vec = np.array([1e-14, 1e-16, 1e-14], dtype=np.float64)
    res = mosaic_ode.solve_ivp(
        rhs,
        (0.0, 1.0e5),
        y0,
        method="RODAS5P",
        t_eval=t_eval,
        jac=jac,
        is_autonomous=True,
        rtol=1e-10,
        atol=atol_vec,
        enforce_nonnegativity=True,
        max_steps=200000,
    )
    ref = scipy_solve_ivp(rhs, (0.0, 1.0e5), y0, method="Radau", t_eval=t_eval, jac=jac, rtol=1e-12, atol=1e-14)
    mass_drift = float(np.max(np.abs(np.sum(res.y, axis=0) - 1.0)))
    min_conc = float(np.min(res.y))
    rel_err = _rel_l2(res.y, ref.y)
    passed = bool(res.success and mass_drift <= 1e-12 and min_conc >= 0.0 and rel_err <= 1e-7)
    return {
        "id": "07_robertson",
        "passed": passed,
        "seconds": time.perf_counter() - t0,
        "metrics": {
            "max_mass_drift": mass_drift,
            "min_concentration": min_conc,
            "rel_l2_vs_radau": rel_err,
            "y_end": res.y[:, -1].tolist(),
            "nfev": res.nfev,
            "njev": res.njev,
            "nlu": res.nlu,
        },
    }


def _prob_08_hires() -> dict[str, Any]:
    t0 = time.perf_counter()
    t_end = 321.8122

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        y1, y2, y3, y4, y5, y6, y7, y8 = y
        return np.array(
            [
                -1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007,
                1.71 * y1 - 8.75 * y2,
                -10.03 * y3 + 0.43 * y4 + 0.035 * y5,
                8.32 * y2 + 1.71 * y3 - 1.12 * y4,
                -1.745 * y5 + 0.43 * y6 + 0.43 * y7,
                -280.0 * y6 * y8 + 0.69 * y4 + 1.71 * y5 - 0.43 * y6 + 0.69 * y7,
                280.0 * y6 * y8 - 1.81 * y7,
                -280.0 * y6 * y8 + 1.81 * y7,
            ],
            dtype=np.float64,
        )

    def jac(t: float, y: np.ndarray) -> np.ndarray:
        y6, y8 = y[5], y[7]
        J = np.zeros((8, 8), dtype=np.float64)
        J[0, 0], J[0, 1], J[0, 2] = -1.71, 0.43, 8.32
        J[1, 0], J[1, 1] = 1.71, -8.75
        J[2, 2], J[2, 3], J[2, 4] = -10.03, 0.43, 0.035
        J[3, 1], J[3, 2], J[3, 3] = 8.32, 1.71, -1.12
        J[4, 4], J[4, 5], J[4, 6] = -1.745, 0.43, 0.43
        J[5, 3], J[5, 4], J[5, 5], J[5, 6], J[5, 7] = 0.69, 1.71, -280.0 * y8 - 0.43, 0.69, -280.0 * y6
        J[6, 5], J[6, 6], J[6, 7] = 280.0 * y8, -1.81, 280.0 * y6
        J[7, 5], J[7, 6], J[7, 7] = -280.0 * y8, 1.81, -280.0 * y6
        return J

    y0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0057], dtype=np.float64)
    t_eval = np.linspace(0.0, t_end, 101)
    res = mosaic_ode.solve_ivp(
        rhs,
        (0.0, t_end),
        y0,
        method="RODAS5P",
        t_eval=t_eval,
        jac=jac,
        is_autonomous=True,
        rtol=1e-9,
        atol=1e-12,
    )
    ref = scipy_solve_ivp(rhs, (0.0, t_end), y0, method="Radau", t_eval=t_eval, jac=jac, rtol=1e-12, atol=1e-14)
    rel_err = _rel_l2(res.y, ref.y)
    min_val = float(np.min(res.y))
    passed = bool(res.success and rel_err <= 1e-7 and min_val >= -1e-12)
    return {
        "id": "08_hires",
        "passed": passed,
        "seconds": time.perf_counter() - t0,
        "metrics": {
            "rel_l2_vs_radau": rel_err,
            "min_concentration": min_val,
            "nfev": res.nfev,
            "njev": res.njev,
        },
    }


def _prob_09_van_der_pol() -> dict[str, Any]:
    t0 = time.perf_counter()
    metrics: dict[str, Any] = {}
    ok = True
    for mu, t_end in ((100.0, 200.0), (1000.0, 2000.0)):
        def rhs(t: float, y: np.ndarray, m: float = mu) -> np.ndarray:
            return np.array([y[1], m * (1.0 - y[0] * y[0]) * y[1] - y[0]], dtype=np.float64)

        def jac(t: float, y: np.ndarray, m: float = mu) -> np.ndarray:
            return np.array(
                [[0.0, 1.0], [-2.0 * m * y[0] * y[1] - 1.0, m * (1.0 - y[0] * y[0])]],
                dtype=np.float64,
            )

        y0 = np.array([2.0, 0.0], dtype=np.float64)
        t_eval = np.linspace(0.0, t_end, 101)
        res = mosaic_ode.solve_ivp(
            rhs,
            (0.0, t_end),
            y0,
            method="AUTO",
            t_eval=t_eval,
            jac=jac,
            is_autonomous=True,
            rtol=1e-7,
            atol=1e-9,
            max_steps=200000,
        )
        ref = scipy_solve_ivp(
            rhs, (0.0, t_end), y0, method="Radau", t_eval=t_eval, jac=jac, rtol=1e-11, atol=1e-13
        )
        rel_err = _rel_l2(res.y, ref.y)
        metrics[f"mu_{int(mu)}"] = {
            "rel_l2_vs_radau": rel_err,
            "method_used": res.method_used,
            "method_switches": res.method_switches,
            "nfev": res.nfev,
            "njev": res.njev,
        }
        ok = ok and res.success and res.method_switches > 0 and rel_err <= 1e-4

    return {
        "id": "09_van_der_pol_auto_switch",
        "passed": bool(ok),
        "seconds": time.perf_counter() - t0,
        "metrics": metrics,
    }


def _prob_10_oregonator() -> dict[str, Any]:
    t0 = time.perf_counter()
    s, w, q = 77.27, 0.161, 8.375e-6
    t_end = 360.0

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        x, yy, z = y[0], y[1], y[2]
        return np.array(
            [
                s * (yy - x * yy + x - q * x * x),
                (-yy - x * yy + z) / s,
                w * (x - z),
            ],
            dtype=np.float64,
        )

    def jac(t: float, y: np.ndarray) -> np.ndarray:
        x, yy = y[0], y[1]
        return np.array(
            [
                [s * (1.0 - yy - 2.0 * q * x), s * (1.0 - x), 0.0],
                [-yy / s, (-1.0 - x) / s, 1.0 / s],
                [w, 0.0, -w],
            ],
            dtype=np.float64,
        )

    y0 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    t_eval = np.linspace(0.0, t_end, 101)
    res = mosaic_ode.solve_ivp(
        rhs,
        (0.0, t_end),
        y0,
        method="RODAS5P",
        t_eval=t_eval,
        jac=jac,
        is_autonomous=True,
        rtol=1e-9,
        atol=1e-11,
        enforce_nonnegativity=True,
        max_steps=200000,
    )
    ref = scipy_solve_ivp(rhs, (0.0, t_end), y0, method="Radau", t_eval=t_eval, jac=jac, rtol=1e-11, atol=1e-13)
    rel_err = _rel_l2(res.y, ref.y)
    min_val = float(np.min(res.y))
    passed = bool(res.success and rel_err <= 1e-5 and min_val >= 0.0)
    return {
        "id": "10_oregonator",
        "passed": passed,
        "seconds": time.perf_counter() - t0,
        "metrics": {
            "rel_l2_vs_radau": rel_err,
            "min_concentration": min_val,
            "nfev": res.nfev,
            "njev": res.njev,
        },
    }


def _prob_11_chirped_fold_function_only() -> dict[str, Any]:
    t0 = time.perf_counter()

    # Dual-mode chirped oscillator (high-frequency chirp + slow envelope decay)
    w0, alpha, gamma_slow = 10.0, 20.0, 0.1
    t_end = 5.0
    t_eval = np.linspace(0.0, t_end, 201)

    def chirp_rhs(t: float, y: np.ndarray) -> np.ndarray:
        wt = w0 + alpha * t
        return np.array([wt * y[1], -wt * y[0], -gamma_slow * y[2]], dtype=np.float64)

    res_c = mosaic_ode.solve_ivp(
        chirp_rhs,
        (0.0, t_end),
        [1.0, 0.0, 2.0],
        method="AUTO",
        t_eval=t_eval,
        is_autonomous=False,
        derivative_policy="FUNCTION_ONLY",
        rtol=1e-9,
        atol=1e-11,
        max_steps=200000,
    )
    phi = w0 * t_eval + 0.5 * alpha * t_eval * t_eval
    exact_c = np.vstack([np.cos(phi), -np.sin(phi), 2.0 * np.exp(-gamma_slow * t_eval)])
    chirp_err = _max_abs(res_c.y, exact_c)
    amp_drift = float(np.max(np.abs(np.hypot(res_c.y[0], res_c.y[1]) - 1.0)))

    # Simple fold normal form IVP: y' = mu - y^2 (mu = 1.0, y0 = 0.0 => exact tanh(t))
    # Solved strictly under FUNCTION_ONLY (0 derivative calls).
    res_fold = mosaic_ode.solve_ivp(
        lambda t, y: np.array([1.0 - y[0] * y[0]], dtype=np.float64),
        (0.0, 4.0),
        [0.0],
        method="AUTO",
        t_eval=np.linspace(0.0, 4.0, 81),
        derivative_policy="FUNCTION_ONLY",
        rtol=1e-9,
        atol=1e-11,
    )
    fold_err = _max_abs(res_fold.y[0], np.tanh(res_fold.t))

    # Pitchfork normal form IVP: y' = r*y - y^3 (r = 1.0, y0 = 0.05 -> +1.0 branch)
    def pitchfork_rhs(t: float, y: np.ndarray) -> np.ndarray:
        return np.array([y[0] - y[0] ** 3], dtype=np.float64)

    res_pf = mosaic_ode.solve_ivp(
        pitchfork_rhs,
        (0.0, 10.0),
        [0.05],
        method="AUTO",
        t_eval=np.linspace(0.0, 10.0, 101),
        derivative_policy="FUNCTION_ONLY",
        rtol=1e-9,
        atol=1e-11,
    )
    pf_exact = 0.05 / np.sqrt(0.05**2 + (1.0 - 0.05**2) * np.exp(-2.0 * res_pf.t))
    pf_err = _max_abs(res_pf.y[0], pf_exact)

    # Non-FUNCTION_ONLY AUTO check confirming stiffness detector does NOT mis-route high-freq chirp.
    res_c_auto = mosaic_ode.solve_ivp(
        chirp_rhs,
        (0.0, t_end),
        [1.0, 0.0, 2.0],
        method="AUTO",
        t_eval=t_eval,
        is_autonomous=False,
        derivative_policy="ALLOW_FD",
        rtol=1e-9,
        atol=1e-11,
        max_steps=200000,
    )
    chirp_auto_err = _max_abs(res_c_auto.y, exact_c)
    chirp_auto_amp_drift = float(np.max(np.abs(np.hypot(res_c_auto.y[0], res_c_auto.y[1]) - 1.0)))

    passed = bool(
        res_c.success
        and res_c.method_switches == 0
        and res_c.derivative_calls == 0
        and amp_drift <= 1e-6
        and chirp_err <= 1e-5
        and res_c_auto.success
        and res_c_auto.method_switches == 0
        and chirp_auto_amp_drift <= 1e-6
        and chirp_auto_err <= 1e-5
        and res_fold.success
        and res_fold.derivative_calls == 0
        and fold_err <= 1e-8
        and res_pf.success
        and res_pf.derivative_calls == 0
        and pf_err <= 1e-8
    )
    return {
        "id": "11_chirped_oscillator_fold_function_only",
        "passed": passed,
        "seconds": time.perf_counter() - t0,
        "metrics": {
            "chirped": {
                "method_used": res_c.method_used,
                "method_switches": res_c.method_switches,
                "derivative_calls": res_c.derivative_calls,
                "max_abs_err": chirp_err,
                "max_amplitude_drift": amp_drift,
            },
            "chirped_auto_allow_fd": {
                "method_used": res_c_auto.method_used,
                "method_switches": res_c_auto.method_switches,
                "derivative_calls": res_c_auto.derivative_calls,
                "max_abs_err": chirp_auto_err,
                "max_amplitude_drift": chirp_auto_amp_drift,
            },
            "fold_function_only": {
                "max_abs_err": fold_err,
                "derivative_calls": res_fold.derivative_calls,
                "njev": res_fold.njev,
            },
            "pitchfork_function_only": {
                "max_abs_err": pf_err,
                "derivative_calls": res_pf.derivative_calls,
                "njev": res_pf.njev,
            },
        },
    }


def _prob_12_semidiscrete_pdes() -> dict[str, Any]:
    t0 = time.perf_counter()
    nvrtc_path = str(NVRTC_LIB) if NVRTC_LIB.is_file() else None
    cuda_path = str(CUDA_LIB) if CUDA_LIB.is_file() else None
    metrics: dict[str, Any] = {"nvrtc_available": nvrtc_path is not None}
    ok = nvrtc_path is not None

    with tempfile.TemporaryDirectory(prefix="mosaic-v10p-n05-ptx-") as cache_dir:
        def _parity_case(
            name: str,
            exprs: list[str],
            y0: np.ndarray,
            params: np.ndarray,
            stencil: dict[str, Any],
            t_end: float,
            n_out: int = 21,
        ) -> dict[str, Any]:
            nonlocal ok
            t_eval = np.linspace(0.0, t_end, n_out)
            r_cpu = mosaic_ode.solve_ivp(
                None,
                (0.0, t_end),
                y0,
                method="DOPRI5",
                t_eval=t_eval,
                rhs_expr=exprs,
                params=params,
                stencil=stencil,
                gpu="off",
                rtol=1e-8,
                atol=1e-10,
            )
            r_gpu = mosaic_ode.solve_ivp(
                None,
                (0.0, t_end),
                y0,
                method="DOPRI5",
                t_eval=t_eval,
                rhs_expr=exprs,
                params=params,
                stencil=stencil,
                gpu="on" if nvrtc_path else "auto",
                nvrtc_lib_path=nvrtc_path,
                cache_dir=cache_dir,
                rtol=1e-8,
                atol=1e-10,
            )
            diff = _max_abs(r_gpu.y, r_cpu.y)
            ok = ok and r_cpu.success and r_gpu.success and r_gpu.gpu_used and diff <= 1e-9
            return {
                "dim": int(y0.size),
                "t_end": t_end,
                "gpu_used": r_gpu.gpu_used,
                "nvrtc_compile_ns": r_gpu.nvrtc_compile_ns,
                "max_abs_diff_gpu_vs_cpu": diff,
                "nfev_cpu": r_cpu.nfev,
                "nfev_gpu": r_gpu.nfev,
            }

        # 1D Brusselator (m=50 => n=100, periodic BC)
        m1 = 50
        dx1 = 1.0 / (m1 + 1)
        x1 = np.arange(1, m1 + 1, dtype=np.float64) * dx1
        y0_b1 = np.column_stack([1.0 + np.sin(2.0 * math.pi * x1), np.full(m1, 3.0)]).ravel()
        metrics["brusselator_1d_expr"] = _parity_case(
            "brusselator_1d_expr",
            [
                "p[1] + u[0]*u[0]*u[1] - (p[2] + 1.0)*u[0] + p[0]*lap1d_periodic(0)",
                "p[2]*u[0] - u[0]*u[0]*u[1] + p[0]*lap1d_periodic(1)",
            ],
            y0_b1,
            np.array([0.02 / (dx1 * dx1), 1.0, 3.0], dtype=np.float64),
            {"mode": "stencil_1d", "nx": m1, "boundary": "periodic"},
            t_end=0.2,
        )

        # 2D Brusselator (16x16 => n=512, periodic BC)
        s_b2 = 16
        d_b2 = 0.02 * ((s_b2 + 1) ** 2) * 0.25
        gx = np.linspace(0.0, 1.0, s_b2, endpoint=False)
        X, Y = np.meshgrid(gx, gx)
        u_b2 = 1.0 + np.sin(2.0 * math.pi * X) * np.sin(2.0 * math.pi * Y)
        v_b2 = np.full((s_b2, s_b2), 3.0)
        y0_b2 = np.column_stack([u_b2.ravel(), v_b2.ravel()]).ravel()
        metrics["brusselator_2d_expr"] = _parity_case(
            "brusselator_2d_expr",
            [
                "p[1] + u[0]*u[0]*u[1] - (p[2] + 1.0)*u[0] + p[0]*lap2d_periodic(0)",
                "p[2]*u[0] - u[0]*u[0]*u[1] + p[0]*lap2d_periodic(1)",
            ],
            y0_b2,
            np.array([d_b2, 1.0, 3.0], dtype=np.float64),
            {"mode": "stencil_2d", "nx": s_b2, "ny": s_b2},
            t_end=0.2,
        )

        # 2D Gray-Scott (16x16 => n=512, zero Neumann, VALIDATION_PROTOCOL §4.1 constants)
        s_gs = 16
        x_gs = np.arange(1, s_gs + 1, dtype=np.float64) / (s_gs + 1)
        inside = np.add.outer((x_gs - 0.5) ** 2, (x_gs - 0.5) ** 2).ravel() < 0.15**2
        y0_gs = np.column_stack([1.0 - 0.5 * inside, 0.25 * inside]).ravel()
        h2_gs = float((s_gs + 1) ** 2)
        metrics["gray_scott_2d_expr"] = _parity_case(
            "gray_scott_2d_expr",
            [
                "p[0]*lap2d_neumann(0) - u[0]*u[1]*u[1] + p[2]*(1.0 - u[0])",
                "p[1]*lap2d_neumann(1) + u[0]*u[1]*u[1] - (p[2] + p[3])*u[1]",
            ],
            y0_gs,
            np.array([2.0e-5 * h2_gs, 1.0e-5 * h2_gs, 0.030, 0.062], dtype=np.float64),
            {"mode": "stencil_2d", "nx": s_gs, "ny": s_gs},
            t_end=10.0,
        )

        # 2D Allen-Cahn (32x32 => n=1024, periodic, eps=0.05)
        s_ac = 32
        xx = -1.0 + np.arange(1, s_ac + 1, dtype=np.float64) * 2.0 / s_ac
        y0_ac = np.tanh((0.5 - np.sqrt(np.add.outer(xx * xx, xx * xx))) / (0.05 * math.sqrt(2.0))).ravel()
        d_ac = 0.0025 * float(s_ac * s_ac) * 0.25
        metrics["allen_cahn_2d_expr"] = _parity_case(
            "allen_cahn_2d_expr",
            ["p[0]*lap2d_periodic(0) + u[0] - u[0]*u[0]*u[0]"],
            y0_ac,
            np.array([d_ac], dtype=np.float64),
            {"mode": "stencil_2d", "nx": s_ac, "ny": s_ac},
            t_end=1.0,
        )

    # Full native PDE reference verification (n=512, 2048, 4096) against build-verify/references/*.npy
    for case_id, name, flags, cm in (
        (0, "brusselator_1d_512_native_closed_loop", "BAGETHMW" if cuda_path else "B", "closed_loop"),
        (2, "gray_scott_2d_2048_native", "B", "shadow"),
        (3, "allen_cahn_2d_4096_native", "B", "shadow"),
    ):
        t_end = 100.0 if case_id == 2 else 10.0
        res_n = mosaic_ode.solve_ivp(
            None,
            (0.0, t_end),
            None,
            case_id=case_id,
            module_flags=flags,
            coupling_mode=cm,
            rtol=1e-6 if case_id == 0 else 1e-4,
            atol=1e-8 if case_id == 0 else 1e-6,
            lib_path=cuda_path if flags != "B" else None,
        )
        ref = np.load(REF_DIR / f"{case_id}-Radau.npy", allow_pickle=False)
        l2, wrms = errors(res_n.y.T, ref)
        metrics[name] = {
            "rel_l2_vs_radau": l2,
            "max_wrms_vs_radau": wrms,
            "gpu_used": res_n.gpu_used,
            "coupling_mode": res_n.coupling_mode,
            "false_acceptances": res_n.false_acceptances,
        }
        ok = ok and res_n.success and l2 <= 1e-4 and wrms <= 1e-4 and res_n.false_acceptances == 0

    return {
        "id": "12_semidiscrete_pdes_nvrtc_parity",
        "passed": bool(ok),
        "seconds": time.perf_counter() - t0,
        "metrics": metrics,
    }


def _sha256_file(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def run_battery(*, write_output: bool = True) -> dict[str, Any]:
    problems = [
        _prob_01_linear_decay(),
        _prob_02_linear_vector_stiff(),
        _prob_03_prothero_robinson(),
        _prob_04_harmonic_damped_rotation_lawson(),
        _prob_05_hamiltonian(),
        _prob_06_manufactured_riccati(),
        _prob_07_robertson(),
        _prob_08_hires(),
        _prob_09_van_der_pol(),
        _prob_10_oregonator(),
        _prob_11_chirped_fold_function_only(),
        _prob_12_semidiscrete_pdes(),
    ]
    native_so = next((ROOT / "src/weaveode").glob("_native*.so"), None)
    report = {
        "schema_version": "mosaic-v10p-n05-battery-v1",
        "node_id": "M10P-N05",
        "git_commit": _git_head(),
        "seed": None,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "binary_sha256": {
            "weaveode_native": _sha256_file(native_so) if native_so is not None else None,
            "libmosaic_cuda_fast": _sha256_file(CUDA_LIB),
            "libmosaic_nvrtc_fast": _sha256_file(NVRTC_LIB),
        },
        "all_passed": all(p["passed"] for p in problems),
        "problem_count": len(problems),
        "problems": problems,
    }
    if write_output:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_battery(write_output=True)
    for p in rep["problems"]:
        status = "PASS" if p["passed"] else "FAIL"
        print(f"[{status}] {p['id']} ({p['seconds']:.3f}s)")
    raise SystemExit(0 if rep["all_passed"] else 1)
