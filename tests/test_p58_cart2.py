import numpy as np
import pytest
from scipy.linalg import expm
from benchmarks.p58_cart2 import (system, orbit, compress, history, obstruction,
                                  bianchi, peak, faces, direct)


def test_periodic_flux_and_dissipation():
    u, x, y = system(12)
    v = np.random.default_rng(8).standard_normal(len(u))
    for g in (x, y):
        assert (g-g.T).nnz == 0 and peak(g @ np.ones_like(u)) < 1e-12
        assert v @ (g @ v) < 0
    np.testing.assert_allclose((x+y) @ v, direct(v, *faces(12)), atol=1e-12)


def test_lift():
    u, x, y = system(8)
    p, r = orbit(8)
    z, (b,) = compress(u, [x+y], p, r)
    assert p.shape == (64, 18)
    assert peak(history(b, z, 1, 4) @ p.T - np.stack(
        [expm(t*(x+y).toarray()) @ u for t in np.linspace(0, 1, 5)])) < 1e-12


def test_reject_perturbed_orbit():
    u, x, y = system(12)
    p, r = orbit(12)
    u[0] += 1e-6
    with pytest.raises(ValueError):
        compress(u, [x], p, r)
    with pytest.raises(ValueError):
        compress(u*0+1, [x.multiply(np.arange(len(u))[:, None])], p, r)
    with pytest.raises(ValueError):
        orbit(7)


def test_observation_and_locality():
    a = obstruction(12)
    assert a['same_input'] == 0 and a['output_gap'] > 1e-6
    assert a['two_hop'] > 0 and a['naive_mean_drift'] > 1e-7


def test_direction_history():
    a = bianchi(12)
    assert a['lift_error'] < 1e-11 and a['proper_inventory_drift'] < 1e-11
    assert a['reverse_order_gap'] > 1e-6 and a['average_error'] > 1e-6
    assert a['proper_dop853'] < 1e-10


@pytest.mark.parametrize("n", [8,12])
def test_ordered_dense_lift(n):
    u, x, y = system(n)
    p, r = orbit(n)
    z, (cx, cy) = compress(u, (x, y), p, r)
    for a, b, t in ((1.,2.,.12), (2.,1.,.04), (.5,.1,.13)):
        u = expm(((a*x+b*y)*t).toarray()) @ u
        z = expm(((a*cx+b*cy)*t).toarray()) @ z
    assert peak(p @ z-u)<1e-12
