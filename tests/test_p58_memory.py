"""Regression and independent block exponential for the P58 ODE experiments."""
import numpy as np
import pytest
from scipy.linalg import expm

from benchmarks import p58_memory as m


@pytest.fixture(scope="module")
def report():
    return m.run()


@pytest.mark.parametrize("nu,beta", [(0.,2.),(5.,0.),(5.,5.),(5.,5.+1e-9),(16.,1.),(2.,40.)])
def test_independent_detector(nu,beta):
    v=np.linspace(0,1,7)
    eye=np.eye(len(v))
    h=(np.roll(eye,1,0)+np.roll(eye,-1,0))/2-eye
    joint=np.block([[nu*h,0*eye],[beta*eye,-beta*eye]])
    ref=expm(joint)@np.r_[v,np.zeros_like(v)]
    z,_,tail=m.history(v,nu,[beta])
    assert m.peak(z.ravel()-ref)<tail+2e-13
    assert np.min(z)>=0


def test_rate_rejection():
    for bad in (-1.,10001.,np.inf,np.nan):
        with pytest.raises(ValueError):
            m.history([0.,0.,1.],1.,[bad])
    with pytest.raises(ValueError):
        m.history([0.,0.,-1e-14],1.,[1.])


def test_memory_family(report):
    for row in report["memory"]:
        assert row["max_error"]<2e-12 and row["mass_error"]<2e-12
        assert row["actions"]<400<10000<row["joint_actions"]
    assert report["memory"][-1]["matched_shortcut_error"]>1e-4


def test_order_not_amplitude(report):
    d=report["interference"]
    a=d["cases"]
    assert d["composition"]<1e-14 and max(i["error"] for i in a)<1e-12
    assert a[1]["ordered"]>1e-10
    assert a[2]["ordered"]==-a[3]["ordered"] and a[2]["amplitude"]==a[3]["amplitude"]
    assert a[-1]["polygon"]<0<a[-1]["ordered"]
    assert d["window_mean_gap"]==0 and d["window_phase_gap"]>1.99


def test_noncommuting_history(report):
    a=report["cascade"]
    assert all(r["min"]>=0 for r in a)
    for lo,mid,hi in (a[:3],a[3:]):
        assert lo["mismatch"]>mid["mismatch"]>1e-8>hi["mismatch"]
        assert hi["mass"]<1e-12 and hi["frozen_error"]>.04
        assert hi["energy"]>hi["photons"]
    assert a[-1]["final"][-1]-a[2]["final"][-1]>.3


def test_ray_history(report):
    a=report["ray"]
    assert a[3]["deflection"]<1e-12
    assert a[-1]["temperature_error_from_endpoints"]>.18
    assert min(i["min_step"] for i in a)>0
    assert max(i["position_error"] for i in a[3::4])<1e-10
    assert max(i["boundary"] for i in a)<1e-12


def test_history_tail_after_rounded_quantile():
    # Near unity the inverse CDF can place the index one unit too low.
    from scipy.stats import poisson
    v = np.array([1., 0., 0.])
    nu = 177.43259744329072
    _, degree, tail = m.history(v, nu, [nu], tol=1e-14)
    assert tail <= 1e-14 < poisson.sf(degree-1, nu)
