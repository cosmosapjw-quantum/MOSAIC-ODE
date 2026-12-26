"""Public JFNK sample ownership, terminal interpolation and constraint handling."""

import numpy as np
import pytest

from mosaic_ode import solve_ivp


@pytest.mark.parametrize("start", [0.0, 65536.0])
def test_jfnk_retains_both_neighbours_of_an_accepted_endpoint(start):
    edge = start + 0.25
    grid = np.array([
        start, np.nextafter(edge, -np.inf), edge, np.nextafter(edge, np.inf),
        start + 0.5, start + 1.0,
    ])
    res = solve_ivp(
        lambda t, y: np.ones_like(y), (start, start + 1.0), [0.0],
        method="JFNK", initial_step=0.25, t_eval=grid, dense_output=True,
    )
    assert res.success and res.status == 0
    np.testing.assert_array_equal(res.t, grid)
    np.testing.assert_allclose(res.y[0], grid - start, rtol=0, atol=8 * np.finfo(float).eps)
    np.testing.assert_allclose(res.sol(grid), res.y, rtol=0, atol=8 * np.finfo(float).eps)


def test_jfnk_terminal_cut_preserves_the_accepted_hermite_polynomial():
    # With one loose BDF1 step on y'=t, y(0)=0, the numerical end state is
    # 1. The accepted Hermite polynomial is 2t^2-t^3. This checks consistency
    # of output interpolants, not accuracy against the exact solution t^2/2.
    stop = 0.625

    def event(t, y):
        return t - stop

    event.terminal = True
    grid = np.array([0.0, 0.25, 0.5, stop, np.nextafter(stop, np.inf), 1.0])
    res = solve_ivp(
        lambda t, y: np.array([t]), (0.0, 1.0), [0.0], method="JFNK",
        initial_step=1.0, t_eval=grid, dense_output=True, events=event,
        jvp=lambda t, y, v: np.zeros_like(v), atol=1.0,
    )
    assert res.success and res.status == 1
    np.testing.assert_array_equal(res.t, grid[:4])
    np.testing.assert_array_equal(res.t_events[0], [stop])
    np.testing.assert_array_equal(res.y_events[0][0], res.y[:, -1])
    np.testing.assert_allclose(res.y[0], 2 * res.t**2 - res.t**3, rtol=0, atol=1e-14)
    np.testing.assert_allclose(res.sol(res.t), res.y, rtol=0, atol=1e-14)
    assert res.sol.t_max == stop
    with pytest.raises(ValueError):
        res.sol(grid[4])


def test_jfnk_step_boundary_terminal_before_first_requested_sample():
    def event(t, y):
        return t - 0.25

    event.terminal = True
    res = solve_ivp(
        lambda t, y: np.ones_like(y), (0.0, 1.0), [0.0], method="JFNK",
        initial_step=0.25, t_eval=[np.nextafter(0.25, np.inf), 1.0], events=event,
    )
    assert res.success and res.status == 1
    assert res.t.size == 0 and res.y.shape == (1, 0)
    np.testing.assert_array_equal(res.t_events[0], [0.25])
    np.testing.assert_array_equal(res.y_events[0], [[0.25]])


@pytest.mark.parametrize("expression", [False, True])
def test_jfnk_rejects_unimplemented_nonnegative_constraint_before_solving(expression):
    calls = []

    def rhs(t, y):
        calls.append(t)
        return -np.ones_like(y)

    with pytest.raises(ValueError, match="enforce_nonnegativity"):
        solve_ivp(
            None if expression else rhs, (0.0, 1.0), [0.25], method="JFNK",
            rhs_expr=["-1.0"] if expression else None, gpu="off",
            enforce_nonnegativity=True, initial_step=1.0,
        )
    assert not calls


def test_builtin_closed_loop_rejects_unimplemented_nonnegative_constraint():
    with pytest.raises(ValueError, match="enforce_nonnegativity"):
        solve_ivp(
            None, (0.0, 10.0), None, case_id=0, coupling_mode="closed_loop",
            enforce_nonnegativity=True, max_steps=1,
        )


@pytest.mark.parametrize("options", [
    dict(method="LAWSON", lawson_blocks=[[0., 1.]]),
    dict(method="DOPRI5", rhs_expr=["-1.0", "0.0"], gpu="off"),
    dict(case_id=0, coupling_mode="shadow"),
])
def test_no_silent_constraint_downgrade(options):
    with pytest.raises(ValueError, match="enforce_nonnegativity"):
        solve_ivp(None, (0, 2), None if "case_id" in options else [0., 1.],
                  enforce_nonnegativity=True, **options)


def test_jfnk_initial_root_owned_once():
    def event(t, y):
        return t
    event.terminal = True
    res = solve_ivp(lambda t, y: np.ones_like(y), (0., 1.), [0.], method="JFNK",
                    initial_step=1., events=event, dense_output=True)
    assert res.status == 1 and res.sol.t_max == 0.
    np.testing.assert_array_equal(res.t, [0.])
    np.testing.assert_array_equal(res.t_events[0], [0.])
    np.testing.assert_array_equal(res.sol(0.), [0.])


def test_jfnk_rejects_unrepresentable_event_time():
    def event(t, y):
        return y[0] - 0.54
    event.terminal = True
    with pytest.raises(ValueError, match="time resolution"):
        solve_ivp(lambda t, y: np.ones_like(y), (1e15, 1e15 + 1), [0.],
                  method="JFNK", initial_step=1., events=event, dense_output=True)


def test_jfnk_never_reports_unaudited_zero():
    res = solve_ivp(lambda t, y: np.ones_like(y), (0., 1.), [0.], method="JFNK")
    assert res.success and res.false_acceptances is None


@pytest.mark.parametrize("option", [
    {"max_step": 0.01}, {"initial_step": 0.01}, {"gpu": "off", "module_flags": "BG"},
    {"gpu": "on"}, {"jac": lambda t, y: np.eye(len(y))},
])
def test_builtin_unsupported_requests_are_explicit(option):
    with pytest.raises(ValueError):
        solve_ivp(None, (0., 10.), None, case_id=0, **option)


def test_builtin_method_must_match_actual_route():
    with pytest.raises(ValueError, match="require method"):
        solve_ivp(None, (0, 10), None, method="DOPRI5", case_id=0)
