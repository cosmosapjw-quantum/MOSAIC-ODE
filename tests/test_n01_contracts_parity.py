from __future__ import annotations

import math
import numpy as np
import pytest

from weaveode import _native
from weaveode.contracts import tolerance_scale, wrms_norm


def _default_query_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "dimension": 8,
        "system_scope": 0,  # ODE_IDENTITY_MASS
        "regime": 0,  # UNKNOWN
        "derivative_policy": 0,  # FORBIDDEN
        "is_autonomous": True,
        "has_rhs": True,
        "has_jacobian_dense": False,
        "has_jacobian_banded": False,
        "has_jvp": False,
        "has_time_derivative": False,
        "has_banded_structure": False,
        "has_sparse_pattern": False,
        "has_separable_fft": False,
        "has_damped_rotation_carrier": False,
        "has_events": False,
        "max_dense_dimension": 64,
        "allow_matrix_free": False,
        "replay_safe_callbacks": False,
        "allow_gpu_cowork": False,
        "request_dense_output": False,
        "has_vector_atol": False,
        "allow_window_escalation": False,
        "allow_homotopy_escalation": False,
        "allow_experimental_mass_matrix": False,
        "allow_research_dae": False,
    }
    base.update(overrides)
    return base


def test_n01_capabilities_v2_policy_and_scope_refusals():
    # Default RHS-only unknown regime routes to DOPRI5_RHS (0) with no shadow probe.
    res = _native.query_capabilities_v2(**_default_query_kwargs())
    assert res["status"] == 0
    assert res["refusal"] == 0
    assert res["primary_route"] == 0
    assert res["shadow_probe_eligible"] is False

    # DAE is refused unless research opt-in is enabled.
    dae_refused = _native.query_capabilities_v2(**_default_query_kwargs(system_scope=2))
    assert dae_refused["status"] == 4  # MOSAIC_UNSUPPORTED_CAPABILITY
    assert dae_refused["refusal"] == 4  # MOSAIC_REFUSAL_DAE_RESEARCH_ONLY

    # Regular mass matrix requires experimental opt-in.
    mass_refused = _native.query_capabilities_v2(**_default_query_kwargs(system_scope=1))
    assert mass_refused["status"] == 4
    assert mass_refused["refusal"] == 5  # MOSAIC_REFUSAL_MASS_EXPERIMENTAL_NOT_ENABLED

    # Stiff under FORBIDDEN derivative policy is refused before callbacks.
    stiff_forbidden = _native.query_capabilities_v2(
        **_default_query_kwargs(regime=2, derivative_policy=0, has_jacobian_dense=True)
    )
    assert stiff_forbidden["status"] == 5  # MOSAIC_PERMISSION_DENIED
    assert stiff_forbidden["refusal"] == 6  # MOSAIC_REFUSAL_STIFF_REQUIRES_DERIVATIVE_PERMISSION

    # Stiff under PROVIDED_ONLY with missing Jacobian/JVP is refused.
    stiff_missing = _native.query_capabilities_v2(
        **_default_query_kwargs(regime=2, derivative_policy=1)
    )
    assert stiff_missing["status"] == 5
    assert stiff_missing["refusal"] == 7  # MOSAIC_REFUSAL_MISSING_PROVIDED_DERIVATIVE

    # Dense dimension limit enforced above max_dense_dimension.
    dense_over_cap = _native.query_capabilities_v2(
        **_default_query_kwargs(
            dimension=128,
            regime=2,
            derivative_policy=1,
            has_jacobian_dense=True,
            max_dense_dimension=64,
        )
    )
    assert dense_over_cap["status"] == 4
    assert dense_over_cap["refusal"] == 9  # MOSAIC_REFUSAL_DENSE_DIMENSION_LIMIT

    # Oscillatory with declared damped-rotation carrier selects LAWSON_DOPRI5 (2).
    lawson = _native.query_capabilities_v2(
        **_default_query_kwargs(regime=3, has_damped_rotation_carrier=True)
    )
    assert lawson["status"] == 0
    assert lawson["primary_route"] == 2

    # Events without dense output refused.
    events_refused = _native.query_capabilities_v2(
        **_default_query_kwargs(has_events=True, request_dense_output=False)
    )
    assert events_refused["status"] == 4
    assert events_refused["refusal"] == 16  # MOSAIC_REFUSAL_EVENTS_REQUIRE_DENSE_OUTPUT

    # Unknown regime with PROVIDED_ONLY dense J + replay_safe enables shadow probing.
    shadow_ok = _native.query_capabilities_v2(
        **_default_query_kwargs(
            regime=0,
            derivative_policy=1,
            has_jacobian_dense=True,
            replay_safe_callbacks=True,
            allow_gpu_cowork=True,
            dimension=32,
        )
    )
    assert shadow_ok["status"] == 0
    assert shadow_ok["shadow_probe_eligible"] is True
    assert shadow_ok["gpu_cowork_eligible"] is True


def test_n01_moving_wrms_guard_fp64_parity_with_python_contracts():
    y0 = np.array([1.0, -2.5, 0.25, 4.0], dtype=np.float64)
    y1 = np.array([1.2, -2.0, -0.5, 3.8], dtype=np.float64)
    zeros = np.zeros_like(y0)
    e_hat = np.array([2e-7, -3e-7, 1e-8, 5e-7], dtype=np.float64)
    atol = np.array([1e-9, 2e-9, 1e-10, 5e-9], dtype=np.float64)
    rtol = 1e-6

    py_scale = tolerance_scale(y0, y1, atol, rtol)
    py_wrms = wrms_norm(e_hat, py_scale)

    guard = _native.moving_wrms_guard(y0, y1, zeros, e_hat, zeros, atol, rtol)
    assert guard["status"] == 0
    assert guard["verdict"] == 0  # MOSAIC_GUARD_CERTIFIED_ACCEPT
    assert abs(guard["eps_hat"] - py_wrms) < 1e-15
    assert guard["rho"] == 0.0
    assert guard["kappa_s"] == 0.0
    assert guard["b_guard"] == 0.0
    assert abs(guard["eps_upper"] - py_wrms) < 1e-15
    assert abs(guard["eps_lower"] - py_wrms) < 1e-15


def test_n01_moving_wrms_guard_three_states_and_zero_scale_counterexamples():
    # Exact rational fixture: n=1, atol=0, rtol=1, y0=0, y1_hat=2 -> s_hat=2.
    # dy_bound=0.5 -> kappa_s = 0.5/2 = 0.25.
    # e_hat=1.2 -> eps_hat = 0.6; de_bound=0.2 -> rho = 0.1.
    # B_guard = (0.1 + 0.25*0.6)/(1 - 0.25) = 0.25/0.75 = 1/3.
    # eps_upper = 0.6 + 1/3 = 14/15 < 1.0 -> CERTIFIED_ACCEPT (0).
    acc = _native.moving_wrms_guard(
        np.array([0.0]),
        np.array([2.0]),
        np.array([0.5]),
        np.array([1.2]),
        np.array([0.2]),
        np.array([0.0]),
        1.0,
    )
    assert acc["status"] == 0
    assert acc["verdict"] == 0
    assert math.isclose(acc["kappa_s"], 0.25, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(acc["b_guard"], 1.0 / 3.0, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(acc["eps_upper"], 14.0 / 15.0, rel_tol=0.0, abs_tol=1e-15)

    # Overlap fixture: e_hat=1.8 -> eps_hat=0.9, de_bound=0.2 -> rho=0.1, kappa_s=0.25
    # eps_lower = (0.9 - 0.1)/1.25 = 0.64 <= 1.0 < eps_upper = 1.0/0.75 = 4/3 -> OVERLAP (2).
    ovl = _native.moving_wrms_guard(
        np.array([0.0]),
        np.array([2.0]),
        np.array([0.5]),
        np.array([1.8]),
        np.array([0.2]),
        np.array([0.0]),
        1.0,
    )
    assert ovl["status"] == 8  # MOSAIC_GUARD_OVERLAP
    assert ovl["verdict"] == 2  # MOSAIC_GUARD_OVERLAP_NEEDS_REFINE

    # Certified reject fixture: e_hat=3.2 -> eps_hat=1.6, rho=0.1, kappa_s=0.25
    # eps_lower = (1.6 - 0.1)/1.25 = 1.2 > 1.0 -> CERTIFIED_REJECT (1).
    rej = _native.moving_wrms_guard(
        np.array([0.0]),
        np.array([2.0]),
        np.array([0.5]),
        np.array([3.2]),
        np.array([0.2]),
        np.array([0.0]),
        1.0,
    )
    assert rej["status"] == 0
    assert rej["verdict"] == 1  # MOSAIC_GUARD_CERTIFIED_REJECT

    # Degenerate kappa_s >= 1.0 cannot certify acceptance.
    deg = _native.moving_wrms_guard(
        np.array([0.0]),
        np.array([2.0]),
        np.array([2.0]),
        np.array([0.1]),
        np.array([0.0]),
        np.array([0.0]),
        1.0,
    )
    assert deg["status"] == 8
    assert deg["verdict"] == 2

    # CE-01: zero scale with nonzero error -> REJECT_ZERO_SCALE (3).
    zrej = _native.moving_wrms_guard(
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([1e-12]),
        np.array([0.0]),
        np.array([0.0]),
        1e-6,
    )
    assert zrej["verdict"] == 3
    assert math.isinf(zrej["b_guard"])

    # Exact zero scale with exact zero error & zero bounds -> CERTIFIED_ACCEPT (0).
    zok = _native.moving_wrms_guard(
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        1e-6,
    )
    assert zok["status"] == 0
    assert zok["verdict"] == 0
    assert zok["eps_upper"] == 0.0

    # Non-finite input must fail closed.
    with pytest.raises((ValueError, RuntimeError)):
        _native.moving_wrms_guard(
            np.array([0.0]),
            np.array([math.nan]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([1e-6]),
            1e-6,
        )


@pytest.mark.parametrize("key,upper", [("system_scope", 2), ("regime", 4), ("derivative_policy", 2)])
def test_query_rejects_invalid_enums_before_route_selection(key, upper):
    for value in (-1, upper + 1, 2**31 - 1):
        result = _native.query_capabilities_v2(**_default_query_kwargs(**{key: value}))
        assert (result["status"], result["refusal"], result["eligible_route_mask"]) == (1, 1, 0)
        assert not result["gpu_cowork_eligible"] and not result["shadow_probe_eligible"]


@pytest.mark.parametrize("key", ["dimension", "max_dense_dimension"])
def test_query_does_not_wrap_python_sizes(key):
    for value in (-1, 2 ** (8 * np.dtype(np.uintp).itemsize) + 8):
        with pytest.raises(OverflowError):
            _native.query_capabilities_v2(**_default_query_kwargs(**{key: value}))
    assert _native.query_capabilities_v2(**_default_query_kwargs(**{key: np.int64(8)}))["status"] == 0
    assert _native.query_capabilities_v2(dimension=0)["refusal"] == 2
