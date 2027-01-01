import math
import struct

import numpy as np
import pytest
from scipy import sparse
from benchmarks import p58_geo as geo


def test_omission_index():
    for r in (1., 100., 2000.):
        m, err = geo.omission(r, 10.)
        j = m-1
        assert err <= 1e-12 < 40*math.exp(math.hypot(r, j)-r-j*math.asinh(j/r))
    with pytest.raises(ValueError):
        geo.omission(1e8, 1.)


def test_packing():
    u = np.arange(6.)
    a = sparse.diags([np.ones(5), -np.r_[1,2,2,2,2,1], np.ones(5)], [-1,0,1])
    packet, info = geo.encode(a, u, 2, 0.)
    n, d, m, k = struct.unpack_from("<iiid", packet)
    assert (n,d,m,k) == (6,2,info['m'],0.)
    assert np.array_equal(np.frombuffer(packet, '<f8', n, 20), u)
    idx = np.frombuffer(packet, '<i4', n*d, 20+8*n).reshape(d,n)
    rates = np.frombuffer(packet, '<f8', offset=20+8*n+4*d*n).reshape(d,n)
    assert np.array_equal(((u[idx]-u)*rates).sum(0), a @ u)
    for bad in (-a, a+sparse.eye(n), a.multiply(u)):
        with pytest.raises(ValueError):
            geo.encode(bad, u, 2, 0.)
    with pytest.raises(ValueError):
        geo.encode(a, u, 1, 0.)


def test_s2():
    q, u, d, k = geo.problem("s2")
    assert q.shape == (2048, 2048) and d == 4 and k == .25
    assert geo.peak(q @ u-geo.sphere.D*geo.sphere.rhs(u.reshape(32, 64)).ravel()) < 1e-11


def test_bad_physics_or_clocks():
    ref = np.ones((101,3))
    info = dict(m=12, r=7.)
    msg = dict(core_ns=10, m=12, r=7., gpu=1)
    assert geo.inspect(msg, ref, ref, info, 12, "B")["mass_drift"] == 0.
    for key, value in (("m",11), ("core_ns",12), ("gpu",0), ("r",float("nan"))):
        with pytest.raises(ValueError):
            geo.inspect(dict(msg, **{key:value}), ref, ref, info, 12, "B")
    for bad in (ref[:-1], -ref, ref+1e-6):
        with pytest.raises(ValueError):
            geo.inspect(msg, bad, ref, info, 12, "B")
