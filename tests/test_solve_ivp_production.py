"""M10P-N05 production facade tests for `mosaic_ode.solve_ivp`, `OdeResult`, and `MosaicDenseOutput`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp as scipy_solve_ivp
from scipy.linalg import expm

import mosaic_ode

ROOT = Path(__file__).resolve().parents[1]
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
NVRTC_LIB = ROOT / "build-cuda-verify/libmosaic_nvrtc_fast.so"


def _decay_rhs(t: float, y: np.ndarray) -> np.ndarray:
    return -2.0 * y


def _stiff2_rhs(t: float, y: np.ndarray) -> np.ndarray:
    return np.array([-y[0], -1000.0 * y[1]], dtype=np.float64)


def _stiff2_jac(t: float, y: np.ndarray) -> np.ndarray:
    return np.array([[-1.0, 0.0], [0.0, -1000.0]], dtype=np.float64)


def _stiff2_jvp(t: float, y: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.array([-v[0], -1000.0 * v[1]], dtype=np.float64)


def _vdp_rhs(mu: float):
    def f(t: float, y: np.ndarray) -> np.ndarray:
        return np.array([y[1], mu * (1.0 - y[0] * y[0]) * y[1] - y[0]], dtype=np.float64)

    return f


def _vdp_jac(mu: float):
    def j(t: float, y: np.ndarray) -> np.ndarray:
        return np.array(
            [[0.0, 1.0], [-2.0 * mu * y[0] * y[1] - 1.0, mu * (1.0 - y[0] * y[0])]],
            dtype=np.float64,
        )

    return j


def test_import_does_not_mutate_os_environ():
    """Importing mosaic_ode must never set or alter MOSAIC_CUDA_FAST_LIB or any env var."""
    init_src = (ROOT / "src/mosaic_ode/__init__.py").read_text(encoding="utf-8")
    assert 'os.environ["MOSAIC_CUDA_FAST_LIB"]' not in init_src
    assert "MOSAIC_CUDA_FAST_LIB" not in init_src

    env = os.environ.copy()
    env.pop("MOSAIC_CUDA_FAST_LIB", None)
    env.pop("MOSAIC_CUDA_NVRTC_LIB", None)
    # Keep the active package origin so installed wheels (e.g. Python 3.11/3.13)
    # are not shadowed by a cp312 editable .so under ROOT/src.
    pkg_file = Path(mosaic_ode.__file__).resolve()
    if pkg_file.is_relative_to(ROOT / "src"):
        env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}"
    else:
        env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe_code = (
        "import json, os; "
        "before = dict(os.environ); "
        "import mosaic_ode; "
        "after = dict(os.environ); "
        "diff = {k: after.get(k) for k in set(before) ^ set(after)}; "
        "changed = {k: [before.get(k), after.get(k)] for k in set(before) & set(after) if before[k] != after[k]}; "
        "print(json.dumps({'diff': diff, 'changed': changed, 'has_solve_ivp': hasattr(mosaic_ode, 'solve_ivp')}))"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", probe_code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"import probe failed rc={proc.returncode}: {proc.stderr}\n{proc.stdout}"
    info = json.loads(proc.stdout)
    assert info["diff"] == {}
    assert info["changed"] == {}
    assert info["has_solve_ivp"] is True


def test_public_exports_and_backward_compatibility():
    assert hasattr(mosaic_ode, "solve_ivp")
    assert hasattr(mosaic_ode, "OdeResult")
    assert hasattr(mosaic_ode, "MosaicDenseOutput")
    assert hasattr(mosaic_ode, "solve_ivp_mosaic")
    assert hasattr(mosaic_ode, "companion_status")

    st = mosaic_ode.companion_status(lib_path="/nonexistent/libmosaic_missing.so")
    assert st["loaded"] is False
    assert st["tier"] == "CpuOnly"

    legacy = mosaic_ode.solve_ivp_mosaic(case_id=0, flags="B", rtol=1e-4, atol=1e-6, tau=1e-4)
    assert legacy["success"] is True
    assert legacy["y"].shape == (101, 512)
    assert legacy["gil_released"] is True


def test_all_seven_methods_and_oderesult_fields():
    expected_fields = {
        "t",
        "y",
        "sol",
        "t_events",
        "y_events",
        "nfev",
        "njev",
        "nlu",
        "status",
        "message",
        "success",
        "method_used",
        "method_switches",
        "gpu_used",
        "coupling_mode",
        "max_backward_error",
        "max_residual_wrms",
        "false_acceptances",
        "nvrtc_compile_ns",
        "derivative_calls",
        "dropped_events",
        "fallback_reason",
    }
    t_eval = np.linspace(0.0, 2.0, 21)
    exact_decay = np.exp(-2.0 * t_eval)

    for method in ("AUTO", "DOPRI5", "TSIT5"):
        res = mosaic_ode.solve_ivp(
            _decay_rhs, (0.0, 2.0), [1.0], method=method, t_eval=t_eval, rtol=1e-8, atol=1e-10
        )
        assert isinstance(res, mosaic_ode.OdeResult)
        assert expected_fields.issubset(res.keys())
        assert res.success is True
        assert res.status == 0
        assert res.y.shape == (1, 21)
        assert res.t.shape == (21,)
        assert res.false_acceptances is None
        assert res.max_backward_error is None
        assert res.max_residual_wrms is None
        assert res.gpu_used is False
        assert res.nfev > 0
        np.testing.assert_allclose(res.y[0], exact_decay, rtol=1e-6, atol=1e-8)

    exact_stiff = np.vstack([np.exp(-t_eval), np.exp(-1000.0 * t_eval)])
    for method in ("RODAS5P", "BDF"):
        res = mosaic_ode.solve_ivp(
            _stiff2_rhs,
            (0.0, 2.0),
            [1.0, 1.0],
            method=method,
            t_eval=t_eval,
            jac=_stiff2_jac,
            is_autonomous=True,
            rtol=1e-7,
            atol=1e-9,
        )
        assert res.success is True
        assert res.y.shape == (2, 21)
        assert res.njev > 0 and res.nlu > 0
        assert res.false_acceptances is None
        assert res.max_backward_error is None
        assert res.max_residual_wrms is None
        np.testing.assert_allclose(res.y, exact_stiff, rtol=1e-5, atol=1e-7)

    # LAWSON exact damped rotation (zero nonlinear residual, pure native carrier -> GIL released)
    omega = 100.0
    damp = 2.0
    blocks = np.array([[damp, omega]], dtype=np.float64)
    y0_rot = np.array([1.0, 0.0], dtype=np.float64)
    t_rot = np.linspace(0.0, 1.5, 31)
    res_law = mosaic_ode.solve_ivp(
        None,
        (0.0, 1.5),
        y0_rot,
        method="LAWSON",
        t_eval=t_rot,
        dense_output=True,
        lawson_blocks=blocks,
    )
    assert res_law.success is True
    assert res_law.method_used == "LAWSON"
    assert res_law.derivative_calls == 0
    assert res_law.false_acceptances is None
    assert res_law.max_backward_error is None
    assert res_law.max_residual_wrms is None
    expected_rot = np.vstack(
        [np.exp(-damp * t_rot) * np.cos(omega * t_rot), np.exp(-damp * t_rot) * np.sin(omega * t_rot)]
    )
    np.testing.assert_allclose(res_law.y, expected_rot, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_law.sol(0.73), np.array([np.exp(-damp * 0.73) * np.cos(omega * 0.73), np.exp(-damp * 0.73) * np.sin(omega * 0.73)]), rtol=1e-12, atol=1e-12)

    # JFNK matrix-free with exact JVP on stiff 2x2
    res_jfnk = mosaic_ode.solve_ivp(
        _stiff2_rhs,
        (0.0, 1.0),
        [1.0, 1.0],
        method="JFNK",
        t_eval=np.linspace(0.0, 1.0, 11),
        jvp=_stiff2_jvp,
        rtol=1e-6,
        atol=1e-8,
    )
    assert res_jfnk.success is True
    assert res_jfnk.method_used == "JFNK"
    assert res_jfnk.false_acceptances is None
    assert res_jfnk.derivative_calls > 0
    exact_j = np.vstack([np.exp(-res_jfnk.t), np.exp(-1000.0 * res_jfnk.t)])
    np.testing.assert_allclose(res_jfnk.y, exact_j, rtol=1e-4, atol=1e-6)


def test_dense_output_accuracy_and_oob_raises():
    # Uncompleted / default-constructed dense output must raise ValueError.
    uninit = mosaic_ode.MosaicDenseOutput()
    with pytest.raises(ValueError):
        uninit(0.5)

    res = mosaic_ode.solve_ivp(
        lambda t, y: np.array([y[1], -y[0]], dtype=np.float64),
        (0.0, 3.0),
        [1.0, 0.0],
        method="TSIT5",
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
    )
    assert res.success is True
    assert isinstance(res.sol, mosaic_ode.MosaicDenseOutput)
    ts = np.linspace(0.0, 3.0, 97)
    ys = res.sol(ts)
    assert ys.shape == (2, 97)
    np.testing.assert_allclose(ys[0], np.cos(ts), rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(ys[1], -np.sin(ts), rtol=1e-7, atol=1e-8)
    assert res.sol(1.23).shape == (2,)

    for bad_t in (-1e-12, 3.0 + 1e-12, -5.0, 10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            res.sol(bad_t)
    with pytest.raises(ValueError):
        res.sol(np.array([0.5, 3.001]))


def test_events_nonterminal_and_terminal_and_dense_truncation():
    def zero_cross_down(t: float, y: np.ndarray) -> float:
        return float(y[0])

    zero_cross_down.direction = -1
    zero_cross_down.terminal = False

    res_nt = mosaic_ode.solve_ivp(
        lambda t, y: np.array([y[1], -y[0]], dtype=np.float64),
        (0.0, 10.0),
        [1.0, 0.0],
        method="DOPRI5",
        events=[zero_cross_down],
        rtol=1e-9,
        atol=1e-11,
    )
    assert res_nt.success is True
    assert res_nt.status == 0
    assert res_nt.t_events is not None and len(res_nt.t_events) == 1
    np.testing.assert_allclose(res_nt.t_events[0], [0.5 * np.pi, 2.5 * np.pi], rtol=1e-7, atol=1e-8)
    assert res_nt.y_events[0].shape == (2, 2)

    # Riccati blow-up terminal event: y' = y^2, y(0) = 1 => y(t) = 1 / (1 - t), y=10 at t=0.9.
    def riccati_stop(t: float, y: np.ndarray) -> float:
        return float(y[0] - 10.0)

    riccati_stop.terminal = True
    riccati_stop.direction = 1
    res_t = mosaic_ode.solve_ivp(
        lambda t, y: np.array([y[0] * y[0]], dtype=np.float64),
        (0.0, 2.0),
        [1.0],
        method="TSIT5",
        t_eval=np.linspace(0.0, 2.0, 21),
        dense_output=True,
        events=riccati_stop,
        rtol=1e-9,
        atol=1e-11,
    )
    assert res_t.success is True
    assert res_t.status == 1
    assert abs(res_t.t_events[0][0] - 0.9) <= 1e-7
    assert abs(res_t.y_events[0][0, 0] - 10.0) <= 1e-7
    assert res_t.t[-1] <= res_t.t_events[0][0] + 1e-15
    assert res_t.sol is not None
    with pytest.raises(ValueError):
        res_t.sol(0.95)


def test_jac_banded_and_jvp_and_function_only_strict():
    # 1D tridiagonal linear heat equation via jac_banded (row-major [dim, l+u+1]).
    n = 16
    dx = 1.0 / (n + 1)
    c = 0.5 / (dx * dx)

    def heat_rhs(t: float, y: np.ndarray) -> np.ndarray:
        out = -2.0 * c * y
        out[:-1] += c * y[1:]
        out[1:] += c * y[:-1]
        return out

    def heat_band(t: float, y: np.ndarray) -> np.ndarray:
        band = np.zeros((n, 3), dtype=np.float64)
        band[:, 1] = -2.0 * c
        band[1:, 0] = c
        band[:-1, 2] = c
        return band

    xs = np.arange(1, n + 1, dtype=np.float64) * dx
    y0 = np.sin(np.pi * xs)
    A = np.diag(np.full(n, -2.0 * c)) + np.diag(np.full(n - 1, c), 1) + np.diag(np.full(n - 1, c), -1)
    y_exact = expm(0.2 * A) @ y0
    res_b = mosaic_ode.solve_ivp(
        heat_rhs,
        (0.0, 0.2),
        y0,
        method="RODAS5P",
        jac_banded=(1, 1, heat_band),
        is_autonomous=True,
        rtol=1e-7,
        atol=1e-9,
    )
    assert res_b.success is True
    assert res_b.njev > 0
    np.testing.assert_allclose(res_b.y[:, -1], y_exact, rtol=1e-5, atol=1e-7)

    # Strict FUNCTION_ONLY: 0 derivative calls on explicit/AUTO, fail-closed on implicit/JFNK.
    deriv_counter = {"jac": 0}

    def counting_jac(t: float, y: np.ndarray) -> np.ndarray:
        deriv_counter["jac"] += 1
        return -2.0 * np.eye(len(y))

    res_fo = mosaic_ode.solve_ivp(
        _decay_rhs,
        (0.0, 1.0),
        [1.0],
        method="AUTO",
        derivative_policy="FUNCTION_ONLY",
        rtol=1e-8,
        atol=1e-10,
    )
    assert res_fo.success is True
    assert res_fo.derivative_calls == 0
    assert res_fo.njev == 0

    with pytest.raises(ValueError):
        mosaic_ode.solve_ivp(
            _decay_rhs,
            (0.0, 1.0),
            [1.0],
            method="AUTO",
            jac=counting_jac,
            derivative_policy="FUNCTION_ONLY",
        )
    assert deriv_counter["jac"] == 0

    for stiff_m in ("RODAS5P", "BDF", "JFNK"):
        with pytest.raises(ValueError):
            mosaic_ode.solve_ivp(
                _decay_rhs,
                (0.0, 1.0),
                [1.0],
                method=stiff_m,
                derivative_policy="FUNCTION_ONLY",
            )


def test_callback_exception_propagates_cleanly_without_dangling_error():
    calls = {"n": 0}

    def boom_rhs(t: float, y: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        if calls["n"] >= 5:
            raise RuntimeError("boom_in_rhs")
        return -y

    with pytest.raises(RuntimeError, match="boom_in_rhs"):
        mosaic_ode.solve_ivp(boom_rhs, (0.0, 5.0), [1.0], method="DOPRI5")

    # Subsequent calls must succeed cleanly (no dangling Python error indicator).
    ok = mosaic_ode.solve_ivp(_decay_rhs, (0.0, 1.0), [1.0], method="TSIT5")
    assert ok.success is True

    def boom_event(t: float, y: np.ndarray) -> float:
        if t > 0.2:
            raise KeyError("boom_in_event")
        return float(y[0] - 0.5)

    with pytest.raises(KeyError, match="boom_in_event"):
        mosaic_ode.solve_ivp(_decay_rhs, (0.0, 2.0), [1.0], method="DOPRI5", events=boom_event)


def test_module_flags_and_closed_loop_builtin(radau_reference):
    with pytest.raises(ValueError):
        mosaic_ode.solve_ivp(None, (0.0, 10.0), None, case_id=0, module_flags="W")  # missing B

    res_cl = mosaic_ode.solve_ivp(
        None,
        (0.0, 10.0),
        None,
        case_id=0,
        method="JFNK",
        module_flags="BAGETHMW" if CUDA_LIB.is_file() else "B",
        coupling_mode="closed_loop",
        rtol=1e-6,
        atol=1e-8,
        lib_path=str(CUDA_LIB) if CUDA_LIB.is_file() else None,
    )
    assert res_cl.success is True
    assert res_cl.y.shape == (512, 101)
    assert res_cl.coupling_mode == "closed_loop_solver_coupled"
    assert res_cl.false_acceptances is None
    radau = radau_reference(0)
    rel_l2 = float(np.linalg.norm(res_cl.y.T - radau) / np.linalg.norm(radau))
    assert rel_l2 <= 1e-4


def test_rhs_expr_injection_fails_closed_and_gpu_auto_fallback(monkeypatch: pytest.MonkeyPatch):
    bad_payloads = [
        '1.0; system("id")',
        "#include <stdlib.h>",
        "y[0] { return 0; }",
        "std::sin(y[0])",
        "y[0] /* comment */",
        "y[0] // comment",
        "unknown_ident",
        "y[0] + \x00;evil",
        "y[5]",
        "0x10",
        "1.0f",
    ]
    for payload in bad_payloads:
        with pytest.raises(ValueError):
            mosaic_ode.solve_ivp(
                None,
                (0.0, 1.0),
                [1.0, 0.0],
                rhs_expr=[payload, "y[1]"],
                gpu="auto",
                nvrtc_lib_path=str(NVRTC_LIB) if NVRTC_LIB.is_file() else None,
            )

    # Absent NVRTC lib with gpu='auto' must fall back transparently to AST CPU.
    t_eval = np.linspace(0.0, 1.0, 21)
    res_fb = mosaic_ode.solve_ivp(
        None,
        (0.0, 1.0),
        [1.0, 0.0],
        rhs_expr=["y[1]", "-y[0]"],
        t_eval=t_eval,
        gpu="auto",
        nvrtc_lib_path="/nonexistent/libmosaic_nvrtc_fast.so",
        rtol=1e-9,
        atol=1e-11,
    )
    assert res_fb.success is True
    assert res_fb.gpu_used is False
    assert res_fb.fallback_reason != ""
    np.testing.assert_allclose(res_fb.y[0], np.cos(t_eval), rtol=1e-7, atol=1e-8)

    # gpu='on' with absent NVRTC lib must fail explicitly.
    with pytest.raises(RuntimeError):
        mosaic_ode.solve_ivp(
            None,
            (0.0, 1.0),
            [1.0, 0.0],
            rhs_expr=["y[1]", "-y[0]"],
            gpu="on",
            nvrtc_lib_path="/nonexistent/libmosaic_nvrtc_fast.so",
        )


def test_gil_released_pure_native_and_rhs_expr_cpu_and_gpu(tmp_path: Path):
    """Concurrent heartbeat thread must run freely during native, AST CPU, and NVRTC GPU solves."""

    def measure_heartbeats(fn) -> tuple[int, object]:
        ticks = 0
        done = threading.Event()
        box: dict[str, object] = {}

        def worker() -> None:
            try:
                box["res"] = fn()
            except Exception as exc:  # pragma: no cover
                box["err"] = exc
            finally:
                done.set()

        th = threading.Thread(target=worker)
        th.start()
        while not done.is_set():
            ticks += 1
            time.sleep(0.001)
        th.join(timeout=60.0)
        assert not th.is_alive()
        assert "err" not in box, f"worker failed: {box.get('err')}"
        return ticks, box["res"]

    # 1. Pure native built-in solve (case 1, dim=2048).
    ticks_native, res_native = measure_heartbeats(
        lambda: mosaic_ode.solve_ivp(
            None, (0.0, 10.0), None, case_id=1, module_flags="B", rtol=1e-4, atol=1e-6
        )
    )
    assert res_native.success is True
    assert ticks_native >= 3

    # 2. rhs_expr CPU AST solve (heavy 2D Allen-Cahn 32x32, n=1024).
    side = 32
    xx = -1.0 + (np.arange(1, side + 1) * 2.0 / side)
    y0_ac = np.tanh((0.5 - np.sqrt(np.add.outer(xx * xx, xx * xx))) / (0.05 * np.sqrt(2.0))).ravel()
    d_ac = np.array([0.0025 * side * side * 0.25], dtype=np.float64)
    expr_ac = ["p[0]*lap2d_periodic(0) + u[0] - u[0]*u[0]*u[0]"]
    stencil_ac = {"mode": "stencil_2d", "nx": side, "ny": side}
    ticks_cpu, res_cpu = measure_heartbeats(
        lambda: mosaic_ode.solve_ivp(
            None,
            (0.0, 2.0),
            y0_ac,
            method="DOPRI5",
            t_eval=np.linspace(0.0, 2.0, 21),
            rhs_expr=expr_ac,
            params=d_ac,
            stencil=stencil_ac,
            gpu="off",
            rtol=1e-8,
            atol=1e-10,
        )
    )
    assert res_cpu.success is True
    assert res_cpu.gpu_used is False
    assert ticks_cpu >= 3

    # 3. rhs_expr NVRTC GPU solve (cold compile + trajectory_host must release GIL!).
    if NVRTC_LIB.is_file():
        cache_dir = tmp_path / "ptx_cache"
        ticks_gpu, res_gpu = measure_heartbeats(
            lambda: mosaic_ode.solve_ivp(
                None,
                (0.0, 2.0),
                y0_ac,
                method="DOPRI5",
                t_eval=np.linspace(0.0, 2.0, 21),
                rhs_expr=expr_ac,
                params=d_ac,
                stencil=stencil_ac,
                gpu="on",
                nvrtc_lib_path=str(NVRTC_LIB),
                cache_dir=str(cache_dir),
                rtol=1e-8,
                atol=1e-10,
            )
        )
        assert res_gpu.success is True
        assert res_gpu.gpu_used is True
        assert res_gpu.nvrtc_compile_ns > 0
        assert ticks_gpu >= 5
        np.testing.assert_allclose(res_gpu.y, res_cpu.y, rtol=1e-9, atol=1e-9)


def test_c9_regression_fixes_round1():
    """Regression tests for all C9 Fix Round 1 findings (HIGH-1..3, MEDIUM-4..8, LOW)."""
    from weaveode import _native as _native_core

    t_eval = np.linspace(0.0, 0.5, 21)
    blocks = np.array([[0.5, 10.0]], dtype=np.float64)
    y0 = np.array([1.0, 0.0], dtype=np.float64)
    exact = np.vstack(
        [np.exp(-0.5 * t_eval) * np.cos(10.0 * t_eval), np.exp(-0.5 * t_eval) * np.sin(10.0 * t_eval)]
    )

    # HIGH-1: lawson_residual=0 with fun=None must NOT subtract A*y.
    res_h1 = mosaic_ode.solve_ivp(
        None,
        (0.0, 0.5),
        y0,
        method="LAWSON",
        t_eval=t_eval,
        lawson_blocks=blocks,
        lawson_residual=lambda t, y: np.zeros(2, dtype=np.float64),
        rtol=1e-9,
        atol=1e-11,
    )
    assert res_h1.success is True
    np.testing.assert_allclose(res_h1.y, exact, rtol=1e-12, atol=1e-12)

    # HIGH-2: truncated solve_rhs_expr with dense_output=True and max_steps=2 must not read OOB or pad zeros.
    raw_h2 = _native_core.solve_rhs_expr(
        expressions=["y[1]", "-y[0]"],
        t_span=(0.0, 50.0),
        y0=np.array([1.0, 0.0], dtype=np.float64),
        t_schedule=np.linspace(0.0, 50.0, 51),
        method="DOPRI5",
        gpu="off",
        dense_output=True,
        max_steps=2,
        rtol=1e-12,
        atol=1e-14,
    )
    assert raw_h2["success"] is False
    assert raw_h2["y"].ndim == 2 and raw_h2["y"].shape[1] == 2
    assert raw_h2["y"].shape[0] == raw_h2["t"].shape[0]
    assert raw_h2["y"].shape[0] < 51

    # HIGH-3: inconsistent full_rhs must be caught even when t_eval[0] == t0.
    res_h3 = mosaic_ode.solve_ivp(
        lambda t, y: np.array([999.0, 999.0], dtype=np.float64),
        (0.0, 0.5),
        y0,
        method="LAWSON",
        t_eval=t_eval,
        lawson_blocks=blocks,
        lawson_residual=lambda t, y: np.zeros(2, dtype=np.float64),
        rtol=1e-9,
        atol=1e-11,
    )
    assert res_h3.success is False

    # MEDIUM-5: generator events passed directly to _native.solve_poly_session must not UAF.
    def _ev_gen():
        def ev(t, y):
            return float(y[0] - 0.5)

        yield {"fn": ev, "direction": -1, "terminal": True, "tol": 1e-12}

    raw_m5 = _native_core.solve_poly_session(
        method="DOPRI5",
        rhs=lambda t, y: -y,
        t_span=(0.0, 2.0),
        y0=np.array([1.0], dtype=np.float64),
        events=_ev_gen(),
        rtol=1e-9,
        atol=1e-11,
    )
    assert raw_m5["success"] is True
    assert raw_m5["terminal_event"] is True
    assert abs(float(raw_m5["t_events"][0][0]) - np.log(2.0)) <= 1e-7

    # MEDIUM-6: py_solve_lawson must reject 0-d and 2-d t_eval with ValueError.
    for bad_te in (np.array(0.5), np.array([[0.0, 0.5]])):
        with pytest.raises(ValueError):
            _native_core.solve_lawson(
                blocks=blocks, t_span=(0.0, 0.5), y0=y0, t_eval=bad_te
            )

    # MEDIUM-7: fail-closed ValueError for non-uniform case_id t_eval, nonlinear LAWSON dense_output,
    # and module_flags on non-case_id routes.
    with pytest.raises(ValueError):
        mosaic_ode.solve_ivp(
            None, (0.0, 10.0), None, case_id=0, t_eval=np.array([0.0, 1.0, 10.0])
        )
    with pytest.raises(ValueError):
        mosaic_ode.solve_ivp(
            None,
            (0.0, 0.5),
            y0,
            method="LAWSON",
            dense_output=True,
            lawson_blocks=blocks,
            lawson_residual=lambda t, y: np.zeros(2, dtype=np.float64),
        )
    with pytest.raises(ValueError):
        mosaic_ode.solve_ivp(_decay_rhs, (0.0, 1.0), [1.0], module_flags="BAG")
    with pytest.raises(ValueError):
        mosaic_ode.solve_ivp(None, (0.0, 1.0), [1.0], rhs_expr=["-y[0]"], module_flags="BAG")

    # MEDIUM-8: _solve_jfnk_python exact root on interior sub-interval node (t=0.5 with h=1.0).
    def ev_half(t: float, y: np.ndarray) -> float:
        return float(t - 0.5)

    ev_half.direction = 1
    ev_half.terminal = False
    res_m8 = mosaic_ode.solve_ivp(
        lambda t, y: np.zeros_like(y),
        (0.0, 1.0),
        [1.0],
        method="JFNK",
        initial_step=1.0,
        jvp=lambda t, y, v: np.zeros_like(v),
        events=ev_half,
        rtol=1e-8,
        atol=1e-10,
    )
    assert res_m8.success is True
    assert res_m8.t_events is not None and res_m8.t_events[0].size == 1
    assert abs(float(res_m8.t_events[0][0]) - 0.5) <= 1e-12

    # LOW: non-monotonic / OOB t_schedule rejected in solve_rhs_expr.
    for bad_sched in (np.array([0.0, 0.5, 0.5, 1.0]), np.array([-0.1, 0.5, 1.0]), np.array([0.0, 0.5, 1.2])):
        with pytest.raises(ValueError):
            _native_core.solve_rhs_expr(
                expressions=["-y[0]"],
                t_span=(0.0, 1.0),
                y0=np.array([1.0], dtype=np.float64),
                t_schedule=bad_sched,
                gpu="off",
            )

