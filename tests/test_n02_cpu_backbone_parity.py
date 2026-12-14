from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import mosaic_ode
from weaveode.integrators import solve_dopri5


def test_n02_work_model_cpu_exact_ir_parity():
    counters = {
        "rhs_evals": 120,
        "jacobian_evals": 5,
        "jvp_evals": 8,
        "time_deriv_evals": 2,
        "linear_factorizations": 5,
        "linear_solves": 40,
        "krylov_iterations": 12,
    }
    dim = 16
    rhs_cost = 50
    ir = mosaic_ode.estimate_cpu_work_ir(counters, dim, rhs_cost)
    # Callback units: 5*16 + 120 + 8 + 2 = 210 -> 210 * 50 = 10500
    # Direct factorizations: 5 * (43691 * 16^3) / 65536
    # Linear solves: 40 * (6553600 + 65536 * 16) / 65536
    # Direct solve calls (charged on linear_solves when direct): 40 * (131072 * 16^2) / 65536
    # Krylov iterations: 12 * (655360 + 131072 * 16) / 65536
    expected_num = (
        5 * (43691 * (dim ** 3))
        + 40 * (6553600 + 65536 * dim)
        + 40 * (131072 * (dim ** 2))
        + 12 * (655360 + 131072 * dim)
    )
    expected_ir = 210 * rhs_cost + (expected_num // 65536)
    assert ir == expected_ir


def test_n02_cpu_backbone_dopri5_and_tsit5_match_python_and_exact():
    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        return np.array(
            [
                -y[0] + math.sin(t) + math.cos(t) + 0.2 * (y[1] - math.cos(t)) ** 2,
                -2.0 * y[1] + 2.0 * math.cos(t) - math.sin(t) + 0.1 * (y[0] - math.sin(t)) ** 2,
            ],
            dtype=np.float64,
        )

    y0 = np.array([0.0, 1.0], dtype=np.float64)
    exact = np.array([math.sin(2.0), math.cos(2.0)], dtype=np.float64)
    py_ref = solve_dopri5(rhs, (0.0, 2.0), y0, rtol=1e-8, atol=1e-11)
    assert py_ref.success

    for route in ("dopri5", "tsit5"):
        res = mosaic_ode.solve_cpu_backbone(
            route,
            rhs,
            (0.0, 2.0),
            y0,
            rtol=1e-8,
            atol=1e-11,
        )
        assert res["success"] is True
        y_end = np.asarray(res["y_end"], dtype=np.float64)
        assert np.max(np.abs(y_end - exact)) < 5e-8
        assert np.max(np.abs(y_end - py_ref.y[-1])) < 5e-8
        assert res["counters"]["hot_loop_heap_allocs"] == 0


def test_n02_cpu_backbone_stiff_rodas5p_and_bdf_match_scipy_robertson():
    def robertson_rhs(_t: float, y: np.ndarray) -> np.ndarray:
        y1, y2, y3 = y[0], y[1], y[2]
        return np.array(
            [
                -0.04 * y1 + 1.0e4 * y2 * y3,
                0.04 * y1 - 1.0e4 * y2 * y3 - 3.0e7 * y2 * y2,
                3.0e7 * y2 * y2,
            ],
            dtype=np.float64,
        )

    def robertson_jac(_t: float, y: np.ndarray) -> np.ndarray:
        y2, y3 = y[1], y[2]
        return np.array(
            [
                [-0.04, 1.0e4 * y3, 1.0e4 * y2],
                [0.04, -1.0e4 * y3 - 6.0e7 * y2, -1.0e4 * y2],
                [0.0, 6.0e7 * y2, 0.0],
            ],
            dtype=np.float64,
        )

    y0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ref = solve_ivp(
        robertson_rhs,
        (0.0, 100.0),
        y0,
        method="Radau",
        jac=robertson_jac,
        rtol=1e-10,
        atol=1e-13,
    )
    assert ref.success

    for route in ("rodas5p_dense", "bdf"):
        res = mosaic_ode.solve_cpu_backbone(
            route,
            robertson_rhs,
            (0.0, 100.0),
            y0,
            jacobian=robertson_jac,
            autonomous=True,
            derivative_policy="provided_only",
            rtol=1e-6,
            atol=1e-10,
        )
        assert res["success"] is True
        y_end = np.asarray(res["y_end"], dtype=np.float64)
        assert np.all(y_end >= -1e-12)
        assert abs(float(np.sum(y_end)) - 1.0) < 1e-10
        assert np.max(np.abs(y_end - ref.y[:, -1])) < 1e-5
        assert res["counters"]["fd_rhs_evals"] == 0
        assert res["counters"]["jacobian_evals"] > 0


def test_n02_cpu_backbone_refuses_forbidden_stiff_with_zero_callbacks():
    called = {"rhs": 0, "jac": 0}

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        called["rhs"] += 1
        return -10.0 * y

    def jac(_t: float, y: np.ndarray) -> np.ndarray:
        called["jac"] += 1
        return np.array([[-10.0]], dtype=np.float64)

    res = mosaic_ode.solve_cpu_backbone(
        "rodas5p_dense",
        rhs,
        (0.0, 1.0),
        np.array([1.0], dtype=np.float64),
        jacobian=jac,
        autonomous=True,
        derivative_policy="forbidden",
    )
    assert res["success"] is False
    assert res["status"] == 5  # MOSAIC_PERMISSION_DENIED
    assert called["rhs"] == 0
    assert called["jac"] == 0
