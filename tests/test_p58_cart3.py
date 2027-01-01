"""Separate spatial and compartment diagnostics. No GPU required."""
import numpy as np
import pytest

from benchmarks.p58_cart3 import MODELS, SHELL, grid, network, peak, study, weights


def test_grid_and_flux():
    with pytest.raises(ValueError):
        grid(2)
    n = 16
    q, u = grid(n)
    assert q.nnz == 7*n**3 and (q-q.T).nnz == 0
    assert peak(q.sum(0)) < 1e-12
    assert u.min() == .75 and u.max() == 1.25
    assert q[4*n, 4*n+(n-1)*n*n] == pytest.approx(32*(1+.25*np.cos(np.pi/n)))
    assert q[0, n-1] == 8.


def test_bad_compartment():
    k, d = network("HE")
    with pytest.raises(ValueError):
        weights(5., k, -d)
    with pytest.raises(ValueError):
        weights(5., k.T, d)


@pytest.fixture(scope="module")
def observed():
    return study(6)


def test_leakage(observed):
    assert observed["closure_defect"] > 1e-2
    assert observed["3D"]["error"] < 1e-11


@pytest.mark.parametrize("key", MODELS)
def test_compartments(observed, key):
    x = observed[key]
    assert x["commutator"] > 0 and x["equal_mobility_error"] > 1e-3
    assert max(x["mass_defect"], x["error"], x["mean_error"]) < 1e-11
    assert min(x["min_value"], x["coefficient_min"]) >= -1e-14
    assert x["truncation_bound"] < 2e-13
    a, b = np.exp(-2.), np.exp(-3.)
    if key == "REI":
        z = np.exp(-5.)
        truth = [z, .8*(1-z), .2*(1-z)]
    elif key == "HE":
        z = 2*(b-np.exp(-4.))
        truth = [b, z, 1-b-z]
    elif key == "CR":
        truth = [a, 2*(a-b), 1-3*a+2*b]
    else:
        truth = np.r_[a, (1-a)*SHELL/SHELL.sum()]
    np.testing.assert_allclose(x["final"], truth, rtol=0, atol=1e-11)


def test_no_broadcast_or_small_rate_leak():
    with pytest.raises(ValueError):
        weights(1., np.zeros((1, 1)), np.ones(2))
    with pytest.raises(ValueError):
        weights(1e-15, np.array([[-1e-15]]), np.ones(1))
    with pytest.raises(ValueError):
        weights(1., np.eye(2), np.ones((2, 1)))


@pytest.mark.parametrize("key", MODELS)
def test_random_field_dense_exponential(key):
    from scipy.linalg import expm
    from benchmarks.p58_cart3 import orbit
    q, _ = grid(4)
    v = np.random.default_rng(3).uniform(size=q.shape[0])
    k, d = network(key)
    r, rows = orbit(q, v, 120)
    w, _ = weights(r, k, d)
    joint = np.kron(np.diag(d), q.toarray()) + np.kron(k, np.eye(len(v)))
    full = expm(joint) @ np.r_[v,np.zeros((len(d)-1)*len(v))]
    assert peak((w[-1] @ rows[:w.shape[-1]]).ravel()-full)<1e-12
