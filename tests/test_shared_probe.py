"""The new diagnostic can never certify a release, including under low load."""
from pathlib import Path
import math
import pytest

from benchmarks import shared_probe as sp


def test_coexisting_workloads_do_not_prevent_sampling(monkeypatch):
    monkeypatch.setattr(sp.os, "getloadavg", lambda: (40., 32., 20.))
    monkeypatch.setattr(sp.shutil, "which", lambda s: None)
    d = sp.snapshot()
    assert d["load1"] == 40 and d["gpu"] is None
    assert d["host"] == "shared" and "pid" not in str(d)


def test_control_schedule_and_drift():
    plan = sp.orders(8, 20261230)
    assert plan == sp.orders(8, 20261230) and set(plan) == {"AB", "BA"}
    assert all(set(plan[j:j+2]) == {"AB", "BA"} for j in range(0, 16, 2))
    # Common log-load and a twofold first-slot penalty cancel within a block.
    raw = [{"block": j//2, "order": o, "a": 2 if o=="AB" else 1,
            "b": 1 if o=="AB" else 2} for j, o in enumerate(plan)]
    d = sp.summarize(raw, plan)
    assert d["ratio"] == pytest.approx(1.)
    assert d["order_ratio"] == {"AB": 2., "BA": .5}
    assert d["interval"] == [1.,1.] and not d["release_eligible"]
    for bad in (raw[:-1], [raw[0]]+raw[:-1], [dict(raw[0], a=True)]+raw[1:],
                [dict(raw[0], b=math.nan)]+raw[1:]):
        with pytest.raises(ValueError):
            sp.summarize(bad, plan)


def test_warm_calibration_dimension_is_forwarded():
    src = (Path(__file__).resolve().parents[1] / "benchmarks/cohort_cowork_v10p.cpp").read_text()
    warm = src[src.rindex("for (int w = 0; w < warmups; ++w)"):]
    assert "dummy, nullptr, is_cal_case)" in warm
    assert "tel, audit_ptr, is_cal_case)" in warm


def test_missing_device_never_produces_gpu_credit():
    a = {"gpu": False, "launch_count":0, "handoff_occurred":False}
    assert not sp.device_observed(a, "overlap-cowork")
    assert not sp.device_observed(dict(a, gpu=True, launch_count=10), "overlap-cowork")
    partial = dict(a, gpu=True, launch_count=10, handoff_occurred=True, h2d_count=1, d2h_count=1)
    assert not sp.device_observed(partial, "overlap-cowork")
    assert sp.device_observed(dict(partial,cpu_prefix_steps=4,gpu_suffix_steps=5), "overlap-cowork")
    assert not sp.device_observed(dict(a, gpu="false", launch_count=2), "serial-gpu")
