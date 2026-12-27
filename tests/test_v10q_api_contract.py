"""M10Q-N02 comprehensive public IVP API & event contract test matrix."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from mosaic_ode import solve_ivp
from mosaic_ode.api import SUPPORTED_METHODS

ROOT = Path(__file__).resolve().parents[1]
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"


def _decay(t: float, y: np.ndarray) -> np.ndarray:
    del t
    return -0.5 * y


def _osc(t: float, y: np.ndarray) -> np.ndarray:
    del t
    return np.array([y[1], -y[0]], dtype=np.float64)


def _osc_jac(t: float, y: np.ndarray) -> np.ndarray:
    del t, y
    return np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)


def test_supported_methods_exact_7() -> None:
    assert SUPPORTED_METHODS == ("AUTO", "DOPRI5", "TSIT5", "RODAS5P", "BDF", "LAWSON", "JFNK")


@pytest.mark.parametrize("method", ["AUTO", "DOPRI5", "TSIT5", "RODAS5P", "BDF", "JFNK"])
def test_callable_route_all_methods_t_eval_and_dense_parity(method: str) -> None:
    grid = np.linspace(0.0, 2.0, 41)
    kwargs: dict = dict(rtol=1e-9, atol=1e-11, t_eval=grid, dense_output=True)
    if method in ("RODAS5P", "BDF"):
        kwargs.update(jac=_osc_jac, is_autonomous=True)
    elif method == "JFNK":
        kwargs.update(jvp=lambda t, y, v: _osc_jac(t, y) @ v, rtol=1e-6, atol=1e-8)
    res = solve_ivp(_osc, (0.0, 2.0), [1.0, 0.0], method=method, **kwargs)
    assert res.success is True and res.status == 0
    np.testing.assert_array_equal(res.t, grid)
    assert res.y.shape == (2, grid.size)
    assert res.sol is not None
    diff = float(np.max(np.abs(res.sol(grid) - res.y)))
    assert diff <= 1e-13, f"{method} dense-vs-grid diff {diff}"
    assert res.false_acceptances is None


@pytest.mark.parametrize("method", ["AUTO", "DOPRI5", "TSIT5", "RODAS5P", "BDF", "JFNK"])
def test_rhs_expr_rejects_vector_atol_and_deriv_callbacks(method: str) -> None:
    with pytest.raises(ValueError, match="vector atol"):
        solve_ivp(
            None, (0.0, 1.0), [1.0, 0.0], method=method, rhs_expr=["-y[0]", "-y[1]"],
            gpu="off", atol=[1e-8, 1e-10],
        )
    with pytest.raises(ValueError, match="derivative callbacks"):
        solve_ivp(
            None, (0.0, 1.0), [1.0, 0.0], method=method, rhs_expr=["-y[0]", "-y[1]"],
            gpu="off", jac=lambda t, y: -np.eye(2),
        )


def test_lawson_rejects_vector_atol_deriv_events_gpu() -> None:
    blocks = np.array([[0.1, 2.0]])
    with pytest.raises(ValueError, match="vector atol"):
        solve_ivp(None, (0.0, 1.0), [1.0, 0.0], method="LAWSON", lawson_blocks=blocks, atol=[1e-8, 1e-10])
    with pytest.raises(ValueError, match="derivative callbacks"):
        solve_ivp(None, (0.0, 1.0), [1.0, 0.0], method="LAWSON", lawson_blocks=blocks, jac=lambda t, y: np.eye(2))
    with pytest.raises(ValueError, match="events"):
        solve_ivp(None, (0.0, 1.0), [1.0, 0.0], method="LAWSON", lawson_blocks=blocks, events=lambda t, y: t - 0.5)
    with pytest.raises(ValueError, match="gpu='on'"):
        solve_ivp(None, (0.0, 1.0), [1.0, 0.0], method="LAWSON", lawson_blocks=blocks, gpu="on")


def test_jfnk_rejects_time_derivative() -> None:
    with pytest.raises(ValueError, match="time_derivative"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], method="JFNK", time_derivative=lambda t, y: np.zeros_like(y))


def test_case_id_gpu_on_missing_lib_aborts_early(tmp_path: Path) -> None:
    missing = tmp_path / "no_such_cuda.so"
    with pytest.raises(RuntimeError, match="gpu='on'"):
        solve_ivp(
            None, (0.0, 10.0), None, case_id=0, module_flags="BG",
            gpu="on", lib_path=str(missing), max_steps=50000,
        )


@pytest.mark.parametrize("method", ["DOPRI5", "TSIT5", "RODAS5P", "BDF", "AUTO"])
def test_poly_events_t0_exact_boundary_nextafter_and_pre_first_sample(method: str) -> None:
    kw: dict = dict(rtol=1e-8, atol=1e-10, is_autonomous=True)
    if method in ("RODAS5P", "BDF"):
        kw["jac"] = lambda t, y: np.array([[0.0]])

    # 1. t0 terminal root owned once; with t_eval=[0.0, 0.5] yields only [0.0]; with [0.2, 0.5] yields empty!
    def ev_t0(t: float, y: np.ndarray) -> float:
        del y
        return t

    ev_t0.terminal = True
    r_inc = solve_ivp(lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0], method=method, t_eval=[0.0, 0.5], events=ev_t0, **kw)
    assert r_inc.success and r_inc.status == 1
    np.testing.assert_array_equal(r_inc.t, [0.0])
    np.testing.assert_array_equal(r_inc.t_events[0], [0.0])

    r_empty = solve_ivp(lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0], method=method, t_eval=[0.2, 0.5], events=ev_t0, **kw)
    assert r_empty.success and r_empty.status == 1
    assert r_empty.t.shape == (0,) and r_empty.y.shape == (1, 0)
    np.testing.assert_array_equal(r_empty.t_events[0], [0.0])

    # 2. Exact step boundary and both nextafter neighbors (strict (t_prev, t_curr] ownership)
    edge = 0.25
    grid = np.array([0.0, np.nextafter(edge, -np.inf), edge, np.nextafter(edge, np.inf), 0.5, 1.0])
    r_nb = solve_ivp(
        lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0], method=method,
        initial_step=0.25, max_step=0.25, t_eval=grid, dense_output=True, **kw,
    )
    assert r_nb.success and r_nb.status == 0
    np.testing.assert_array_equal(r_nb.t, grid)
    np.testing.assert_allclose(r_nb.y[0], grid, rtol=0.0, atol=1e-12)

    # 3. Terminal event at exact 0.25 before first t_eval = nextafter(0.25, +inf)
    def ev_edge(t: float, y: np.ndarray) -> float:
        del y
        return t - edge

    ev_edge.terminal = True
    r_pre = solve_ivp(
        lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0], method=method,
        initial_step=0.25, max_step=0.25, t_eval=[np.nextafter(edge, np.inf), 1.0],
        events=ev_edge, **kw,
    )
    assert r_pre.success and r_pre.status == 1
    assert r_pre.t.shape == (0,) and r_pre.y.shape == (1, 0)
    np.testing.assert_allclose(r_pre.t_events[0], [edge], atol=1e-13)

    # 4. Simultaneous terminal events: deterministic order picks earliest / lower index
    def ev_a(t: float, y: np.ndarray) -> float:
        del y
        return t - 0.5

    def ev_b(t: float, y: np.ndarray) -> float:
        del y
        return 0.5 - t

    ev_a.terminal = True
    ev_b.terminal = True
    r_sim = solve_ivp(lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0], method=method, events=[ev_a, ev_b], **kw)
    assert r_sim.success and r_sim.status == 1
    np.testing.assert_allclose(r_sim.t_events[0], [0.5], atol=1e-12)
    assert r_sim.t_events[1].size == 0

    # 5. Direction filtering (-1 misses rising root, +1 captures rising root)
    ev_up = lambda t, y: t - 0.4
    ev_up.direction = 1
    ev_dn = lambda t, y: t - 0.4
    ev_dn.direction = -1
    r_dir = solve_ivp(lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0], method=method, events=[ev_up, ev_dn], **kw)
    assert r_dir.success and r_dir.t_events[0].size == 1 and r_dir.t_events[1].size == 0

    # 6. Large-t (~1e15) unrepresentable event time resolution fails diagnostically
    ev_hi = lambda t, y: y[0] - 0.54
    ev_hi.terminal = True
    r_hi = solve_ivp(
        lambda t, y: np.ones_like(y), (1e15, 1e15 + 1.0), [0.0], method=method,
        initial_step=1.0, events=ev_hi, **kw,
    )
    assert r_hi.success is False and r_hi.status == -1

    # 7. Event callback returning non-scalar or NaN raises error
    with pytest.raises((ValueError, TypeError)):
        solve_ivp(lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0], method=method, events=lambda t, y: np.array([1.0, 2.0]), **kw)
    with pytest.raises(ValueError):
        solve_ivp(lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0], method=method, events=lambda t, y: float("nan"), **kw)


@pytest.mark.parametrize("method", ["AUTO", "DOPRI5", "TSIT5"])
def test_function_only_zero_derivative_calls(method: str) -> None:
    res = solve_ivp(
        _osc, (0.0, 1.0), [1.0, 0.0], method=method,
        derivative_policy="FUNCTION_ONLY", rtol=1e-7, atol=1e-9,
    )
    assert res.success and res.derivative_calls == 0 and res.njev == 0


@pytest.mark.parametrize("method", ["DOPRI5", "TSIT5", "RODAS5P", "BDF", "JFNK"])
def test_max_steps_exhaustion_returns_valid_prefix(method: str) -> None:
    kw: dict = dict(rtol=1e-9, atol=1e-11, max_steps=3)
    if method in ("RODAS5P", "BDF"):
        kw.update(jac=_osc_jac, is_autonomous=True)
    elif method == "JFNK":
        kw.update(jvp=lambda t, y, v: _osc_jac(t, y) @ v)
    res = solve_ivp(_osc, (0.0, 100.0), [1.0, 0.0], method=method, **kw)
    assert res.success is False and res.status == -1
    assert res.t.size >= 1 and float(res.t[-1]) < 100.0
    assert np.all(np.isfinite(res.y))
    assert np.all(np.diff(res.t) > 0.0) if res.t.size > 1 else True


def test_tangential_root_honest_sign_change_contract() -> None:
    # Documented contract: sign-change root finder does NOT guarantee even-multiplicity tangential capture.
    def ev_tang(t: float, y: np.ndarray) -> float:
        del y
        return (t - 0.5) ** 2

    res = solve_ivp(
        lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0],
        method="DOPRI5", events=ev_tang, rtol=1e-8, atol=1e-10,
    )
    assert res.success is True
    assert res.t_events[0].size == 0


def test_jfnk_event_bad_shape_and_nan_rejected() -> None:
    with pytest.raises(ValueError, match="scalar"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], method="JFNK", events=lambda t, y: np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="nonfinite"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], method="JFNK", events=lambda t, y: math.nan)


def test_cross_route_kwargs_rejected_zero_silent_ignore() -> None:
    with pytest.raises(ValueError, match="params and stencil"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], method="DOPRI5", params=[1.0])
    with pytest.raises(ValueError, match="params and stencil"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], method="DOPRI5", stencil={"mode": "ode"})
    with pytest.raises(ValueError, match="lawson_blocks"):
        solve_ivp(_decay, (0.0, 1.0), [1.0, 0.0], method="DOPRI5", lawson_blocks=[[0.1, 1.0]])
    with pytest.raises(ValueError, match="coupling_mode"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], method="DOPRI5", coupling_mode="closed_loop")
    with pytest.raises(ValueError, match="prefer_bdf_for_stiff"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], method="JFNK", prefer_bdf_for_stiff=True)
    with pytest.raises(ValueError, match="prefer_bdf_for_stiff"):
        solve_ivp(None, (0.0, 1.0), [1.0], method="DOPRI5", rhs_expr=["-y[0]"], gpu="off", prefer_bdf_for_stiff=True)
    with pytest.raises(ValueError, match="prefer_bdf_for_stiff"):
        solve_ivp(None, (0.0, 1.0), None, case_id=0, prefer_bdf_for_stiff=True)
    with pytest.raises(ValueError, match="prefer_bdf_for_stiff"):
        solve_ivp(None, (0.0, 1.0), [1.0, 0.0], method="LAWSON", lawson_blocks=[[0.0, 1.0]], prefer_bdf_for_stiff=True)


@pytest.mark.parametrize("method", ["DOPRI5", "TSIT5", "RODAS5P", "BDF", "AUTO"])
def test_poly_t0_terminal_dense_output(method: str) -> None:
    kw: dict = dict(rtol=1e-8, atol=1e-10, is_autonomous=True, dense_output=True)
    if method in ("RODAS5P", "BDF"):
        kw["jac"] = lambda t, y: np.array([[0.0]])

    def ev_t0(t: float, y: np.ndarray) -> float:
        del y
        return t

    ev_t0.terminal = True
    res = solve_ivp(lambda t, y: np.ones_like(y), (0.0, 1.0), [3.0], method=method, events=ev_t0, **kw)
    assert res.success and res.status == 1 and res.sol is not None
    assert res.sol.t_min == 0.0 and res.sol.t_max == 0.0
    np.testing.assert_array_equal(res.sol(0.0), [3.0])
    with pytest.raises(ValueError):
        res.sol(0.1)


@pytest.mark.parametrize("method", ["DOPRI5", "JFNK"])
def test_wrong_shape_rhs_rejected(method: str) -> None:
    calls = {"n": 0}

    def bad_rhs(t: float, y: np.ndarray) -> np.ndarray:
        del t
        calls["n"] += 1
        if calls["n"] >= 2:
            return np.array([y[0], y[0]])
        return -y

    with pytest.raises(ValueError):
        solve_ivp(bad_rhs, (0.0, 1.0), [1.0], method=method)


def test_multiple_crossings_within_single_step_honest_contract() -> None:
    # Two well-separated crossings in [0, 1] are captured by 8 subintervals;
    # a narrow pair inside one subinterval (width < 1/8) is honestly documented as unguaranteed.
    def ev_sep(t: float, y: np.ndarray) -> float:
        del y
        return (t - 0.2) * (t - 0.8)

    def ev_subgrid(t: float, y: np.ndarray) -> float:
        del y
        return (t - 0.51) * (t - 0.53)

    r_sep = solve_ivp(
        lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0],
        method="DOPRI5", initial_step=1.0, max_step=1.0, events=ev_sep,
        rtol=1e-8, atol=1e-10,
    )
    assert r_sep.success and r_sep.t_events[0].size == 2
    np.testing.assert_allclose(r_sep.t_events[0], [0.2, 0.8], atol=1e-12)

    r_sub = solve_ivp(
        lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0],
        method="DOPRI5", initial_step=1.0, max_step=1.0, events=ev_subgrid,
        rtol=1e-8, atol=1e-10,
    )
    assert r_sub.success and r_sub.t_events[0].size == 0


def test_c9_fixes_large_t_event_t0_nodup_and_cross_route_rejections() -> None:
    # 1. Default event.tol=1e-13 works at t=150 (> 112.59) without false ULP abort.
    r150 = solve_ivp(
        lambda t, y: np.ones_like(y), (0.0, 200.0), [0.0],
        method="DOPRI5", events=lambda t, y: t - 150.0, rtol=1e-8, atol=1e-10,
    )
    assert r150.success and r150.t_events[0].size == 1
    assert abs(float(r150.t_events[0][0]) - 150.0) <= 1e-11

    # 2. t0 terminal event with t_eval=None emits [0.0] once (no duplicate [0.0, 0.0]).
    ev0 = lambda t, y: t
    ev0.terminal = True
    r0 = solve_ivp(lambda t, y: np.ones_like(y), (0.0, 1.0), [3.0], method="DOPRI5", events=ev0, dense_output=True)
    assert r0.success and r0.status == 1
    np.testing.assert_array_equal(r0.t, [0.0])
    assert r0.y.shape == (1, 1) and float(r0.y[0, 0]) == 3.0

    # 3. t0 outgoing probe skips zero at th_probe=1/8 and catches negative outgoing branch.
    ev_z = lambda t, y: t * (t - 0.125)
    ev_z.direction = -1
    rz = solve_ivp(
        lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0],
        method="DOPRI5", initial_step=1.0, max_step=1.0, events=ev_z,
    )
    assert rz.success and rz.t_events[0].size == 1 and float(rz.t_events[0][0]) == 0.0

    # 4. Cross-route rejections (zero silent ignore).
    with pytest.raises(ValueError, match="case_id cannot be combined"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], case_id=0)
    with pytest.raises(ValueError, match="case_id cannot be combined"):
        solve_ivp(None, (0.0, 1.0), [1.0], rhs_expr=["-y[0]"], gpu="off", case_id=0)
    with pytest.raises(ValueError, match="lib_path"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], lib_path="/tmp/fake.so")
    with pytest.raises(ValueError, match="nvrtc_lib_path"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], nvrtc_lib_path="/tmp/fake.so")
    with pytest.raises(ValueError, match="jvp is only supported"):
        solve_ivp(_decay, (0.0, 1.0), [1.0], method="DOPRI5", jvp=lambda t, y, v: -0.5 * v)

    # 5. is_autonomous=True forwarded to rhs_expr stiff RODAS5P under PROVIDED_ONLY.
    ra = solve_ivp(
        None, (0.0, 1.0), [1.0], method="RODAS5P", rhs_expr=["-y[0]"],
        gpu="off", is_autonomous=True, derivative_policy="PROVIDED_ONLY",
        rtol=1e-7, atol=1e-9,
    )
    assert ra.success and abs(float(ra.y[0, -1]) - math.exp(-1.0)) <= 1e-6

    # 6. AST JFNK strict nextafter boundary ownership (no 1e-15 slop).
    edge = 0.25
    grid = np.array([0.0, np.nextafter(edge, -np.inf), edge, np.nextafter(edge, np.inf), 0.5, 1.0])
    rj = solve_ivp(
        None, (0.0, 1.0), [0.0], method="JFNK", rhs_expr=["1.0"],
        gpu="off", initial_step=0.25, max_step=0.25, t_eval=grid, dense_output=True,
    )
    assert rj.success
    np.testing.assert_array_equal(rj.t, grid)
    np.testing.assert_allclose(rj.y[0], grid, rtol=0.0, atol=1e-12)

    # 7. JFNK rejects dyadic 1e15 event root too (consistent with PolySession).
    ev_dy = lambda t, y: y[0] - 0.5
    ev_dy.terminal = True
    with pytest.raises(ValueError, match="time resolution"):
        solve_ivp(lambda t, y: np.ones_like(y), (1e15, 1e15 + 1.0), [0.0], method="JFNK", initial_step=1.0, events=ev_dy)

    # 8. max_steps exhaustion with dense_output=True returns sol=None (never uncallable stub).
    rms = solve_ivp(_osc, (0.0, 100.0), [1.0, 0.0], method="DOPRI5", max_steps=3, dense_output=True, rtol=1e-9, atol=1e-11)
    assert rms.success is False and rms.sol is None
