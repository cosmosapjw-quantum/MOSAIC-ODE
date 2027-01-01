"""P58 scalar direction-space experiments. No CUDA required."""
import numpy as np
import pytest

from benchmarks import p58_sphere as s


@pytest.fixture(scope="module")
def report():
    return s.run()


def test_poles_and_seam():
    a=np.zeros((8,15))
    a[0,0]=1
    b=s.rhs(a)
    assert b[-1,0]==0 and b[0,1]==b[0,-1]>0 and b[1,0]>0
    assert abs(b.sum())<1e-12
    assert np.all(s.rhs(a+1)==b)
    with pytest.raises(ValueError):
        s.angular_exp(a,k=-1)


def test_angular_exponential(report):
    for key in ("sparse","sparse2048"):
        d=report[key]
        assert max(d["max_difference"],d["mass_error"])<1e-10
        assert d["min_after_t0"]>0 and d["twice_critical_min"]<-.99
    y=np.random.default_rng(52).normal(size=(9,14))
    assert np.max(abs(s.angular_exp(y,[0,.9],0,0)-y))<1e-12


def test_mode_counterexamples(report):
    a=report["grid"]
    for i in a:
        assert abs(i["quadrature_bias"]+.5/i["n"]**2)<1e-14
        assert i["axis_defect"]<1e-10 and i["min"]>0
        assert i["fitted_pole"]<1e-9 and i["fitted_q_defect"]>i["q_defect"]
    assert a[-1]["pole_dipole"]>a[0]["pole_dipole"]
    assert np.all(np.diff(np.log2([i["total_error"] for i in a])) < -1.95)
    assert a[2]["total_error"]>1e-8


def test_hidden_flux(report):
    d=report["moments"]
    for key in ("mass_drift","closed_error","pressure_error","current_error","energy_flux"):
        assert d[key]<1e-10
    assert d["p4_residual"]>.5 and d["raw_pressure_error"]>1e-5
    assert d["min_weight"]>0 and d["axial_excess"]>.028 and d["axial_current"]>.026


def test_streaming(report):
    d=report["transport"]
    assert d["ladder_refinement"]<1e-10
    assert all(i["largest_norm_increment"]<=1e-13 for i in d["time"])
    assert d["time"][0]["time_error"]>60*d["time"][-1]["time_error"]
    assert d["angles"][-1]["rotation_defect"]<2e-4
    a,b,c,_=d["free"][-4:]
    assert a["full_error"]>.02 and b["low"]<1e-9<b["retained70"]
    assert c["retained70"]<1e-9
    assert np.allclose(s.rays(8,0,1)[0][:,0],1)
    with pytest.raises(ValueError):
        s.rays(8,1,1,axis=(0,0,0))


def test_axis_scale_and_ladder_length():
    k = np.array([1., -2., 3.])
    z, _ = s.rays(8, 1, 1, axis=k)
    for a in (1e200, 1e-200):
        alt, _ = s.rays(8, 1, 1, axis=k*a)
        assert s.peak(alt-z)<1e-13
    with pytest.raises(ValueError):
        s.ladder(1., 0., 3.1)
