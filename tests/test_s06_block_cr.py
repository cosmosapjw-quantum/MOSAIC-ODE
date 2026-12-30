"""Independent checks for the S06 factor-reuse CPU model."""
import numpy as np
import pytest
from scipy.linalg import solve_banded

from benchmarks import s06_block_cr as cr
from benchmarks import step_oracle as so


def _system(m):
    rng = np.random.default_rng(m)
    l, d, u = rng.uniform(-.25, .25, (3, m, 2, 2))
    d += 3 * np.eye(2)
    l[0] = u[-1] = 0
    return l, d, u


@pytest.mark.parametrize("m", [1, 2, 3, 31, 32, 33, 34, 65, 70, 129])
def test_schur_order_odd_even_and_factor_reuse(m):
    l, d, u = _system(m)
    if m > 1:
        assert not np.allclose(l[1] @ d[0], d[0] @ l[1])
    dense = np.zeros((m, 2, m, 2))
    for i in range(m):
        dense[i, :, i] = d[i]
        if i:
            dense[i, :, i-1] = l[i]
            dense[i-1, :, i] = u[i-1]
    factor = cr.BlockCR(l, d, u)
    l[:] = d[:] = u[:] = np.nan  # input aliases must not change the factors
    b = np.random.default_rng(42).normal(size=(2*m, 8))
    ref = np.linalg.solve(dense.reshape(2*m, 2*m), b)
    for rhs, expected in zip(b.T, ref.T, strict=True):
        x, bwd = factor.solve(rhs)
        assert bwd < 1e-14
        np.testing.assert_allclose(x, expected, rtol=1e-13, atol=1e-14)
    assert factor.solve(np.zeros(2*m))[1] == 0


@pytest.mark.parametrize("m", [128, 512])
@pytest.mark.parametrize("h", [.001, .1])
def test_brusselator_calibration_first_stage(m, h):
    y = np.empty(2*m)
    y[::2] = 1 + np.sin(2 * np.pi * np.arange(1, m+1) / (m+1))
    y[1::2] = 3.
    b = so.brusselator_1d_rhs(0., y)
    lb, ub, ab = so.brusselator_1d_jac_ab(y, 1/(h*so._RODAS_GAMMA))
    ref = solve_banded((lb, ub), ab, b)
    x, err = cr.brusselator(y, h).solve(b)
    assert err < 1e-14
    np.testing.assert_allclose(x, ref, rtol=1e-11, atol=1e-13)
    state, lte, bwd, diff = cr.step(y, h)
    assert np.isfinite(state).all() and np.isfinite(lte).all()
    assert bwd < 1e-14 and diff < 1e-11


def test_reject_unsafe_blocks_even_for_invertible_matrix():
    # Whole system exchanges the two 2-vectors; invertible only with pivoting.
    l, d, u = _system(2)
    d[:] = 0
    l[1] = u[0] = np.eye(2)
    with pytest.raises(np.linalg.LinAlgError):
        cr.BlockCR(l, d, u)
    l, d, u = _system(33)
    d[1] = np.diag([1., 1e-20])
    with pytest.raises(np.linalg.LinAlgError):
        cr.BlockCR(l, d, u)


def test_invalid_boundary_nonfinite_and_residual_guard():
    l, d, u = _system(5)
    with pytest.raises(ValueError):
        cr.BlockCR(u, d, l)
    factor = cr.BlockCR(l, d, u)
    for rhs in [np.ones(9), np.full(10, np.nan), np.full(10, 1j)]:
        with pytest.raises(ValueError):
            factor.solve(rhs)
    d[2, 0, 1] = np.inf
    with pytest.raises(ValueError):
        cr.BlockCR(l, d, u)
    factor._final[:] = 0
    with pytest.raises(np.linalg.LinAlgError, match="residual"):
        factor.solve(np.ones(10))


def test_logical_work_including_back_substitution():
    for m, fp, hp, hr, fv, hv in [(128, 896, 256, 352, 1666, 766),
                                  (512, 4608, 640, 1120, 8706, 2682)]:
        result = cr.work(m)
        assert result["full_pcr_factor_rows"] == fp
        assert result["hybrid_factor_rows"] == hp
        assert result["hybrid_rhs_rows"] == hr
        assert result["full_pcr_matvecs"] == fv
        assert result["hybrid_matvecs"] == hv
    with pytest.raises(ValueError):
        cr.work(0)


def test_intermediate_output_binding():
    y = np.zeros((101, 4))
    y[0, ::2] = 1 + np.sin(2*np.pi*np.arange(1, 3)/3)
    y[0, 1::2] = 3
    rows = [dict(t0=.1*(j-1), t1=.1*j, y1=y[j].tolist()) for j in range(1, 101)]
    cr._check_outputs(rows, y)
    y[50, 2] = 1
    with pytest.raises(ValueError, match="clipped output"):
        cr._check_outputs(rows, y)


def test_two_dependent_rows_cancellation_is_not_a_condition_one_pivot():
    # The Schur complement vanishes exactly but rounds to a small scalar times I.
    a = np.eye(2)
    z = 0*a
    with pytest.raises(np.linalg.LinAlgError):
        cr.BlockCR([z, 2401*a], [49*a, 49*a], [a, z]).solve([1, 0, 0, 0])
