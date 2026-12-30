"""Acceptance-oracle counterexamples and controls independent of CUDA availability."""

from pathlib import Path

import numpy as np
import pytest

from benchmarks.step_oracle import _wrms, load_step_ledger, replay_step_ledger


def _zero(t, y):
    return np.zeros_like(y)


def _replay(*rows, rhs=_zero, require_stages=False):
    return replay_step_ledger(list(rows), rhs=rhs, expected_accept_count=len(rows),
                              require_stages=require_stages)


def _bdf(q=1, end=1.0):
    z = [end] + [0.0] * q
    return dict(step_id=0, method="BDF", dim=1, t0=0, t1=1, h=1, order=q,
                rtol=1e-8, atol=1e-10, y0=[1.0], y1=[end], wrms_reported=0.0,
                y_pred=[end], err_or_delta=[0.0], z1_post=[0.0],
                stages=z.copy(), aux=z.copy())


def test_mixed_zero_weight_keeps_original_dimension():
    z = np.zeros(2)
    atol = np.array([0.0, 2.0])
    assert _wrms(np.array([0.0, 4.0]), z, z, 0., atol) == pytest.approx(np.sqrt(2.))
    assert np.isinf(_wrms(np.array([1e-20, 0.0]), z, z, 0., atol))
    assert _wrms(z, z, z, 0., z) == 0.0


def test_jfnk_zero_weight_must_not_hide_another_components_defect():
    row = dict(step_id=0, method="JFNK", dim=2, t0=0, t1=1, h=1, rtol=1e-8,
               atol=0, atol_vec=[0., 1e-10], y0=[0., 1.], y1=[0., 100.],
               newton_tol=.05, wrms_reported=0.)
    rep = _replay(row)
    assert not rep["passed"] and rep["false_acceptances"] == 1
    assert rep["violations"][0]["res_wrms"] == pytest.approx(99 / (1e-10 + 1e-6) / np.sqrt(2))
    row["y1"] = row["y0"]
    assert _replay(row)["passed"]


@pytest.mark.parametrize("q", range(1, 6))
def test_bdf_endpoint_polynomial_recovers_left_state(q):
    good = _bdf(q)
    assert _replay(good, require_stages=True)["passed"]
    bad = _bdf(q, 100.)
    rep = _replay(bad, require_stages=True)
    assert not rep["passed"] and rep["false_acceptances"] == 1
    assert any(v["reason"] == "bdf_left_endpoint_mismatch" for v in rep["violations"])


def test_bdf_start_slope_is_checked_independently_of_left_endpoint():
    row = _bdf()
    # A self-consistent backwards Euler step with a fabricated predictor.
    row.update(y_pred=[1.000001], aux=[1.000001, 1e-6], err_or_delta=[-1e-6], atol=1e-3)
    rep = _replay(row)
    assert not rep["passed"]
    assert any(v["reason"] == "bdf_initial_predictor_mismatch" for v in rep["violations"])


def test_only_order_one_can_recover_left_endpoint_without_stages():
    for q, good in ((1, True), (2, False)):
        row = _bdf(q)
        del row["aux"], row["stages"]
        assert _replay(row)["passed"] is good
        assert not _replay(row, require_stages=True)["passed"]
    row = _bdf(end=100.)
    del row["aux"], row["stages"]
    assert not _replay(row)["passed"]


@pytest.mark.parametrize("field,value", [
    ("order", True), ("order", 1.25), ("order", "1"), ("order", None),
    ("aux", [1.]), ("stages", [1., float("nan")]), ("aux", [1., float("inf")]),
    ("stages", [[1.], [0.]]), ("aux", ["bad", 0.]), ("stages", None),
    ("z1_post", ["bad"]), ("err_or_delta", [[0.]]), ("y_pred", [float("nan")]),
    ("wrms_reported", -1.), ("atol", -1e-12), ("rtol", -1e-12),
])
def test_malformed_bdf_record_is_rejected(field, value):
    row = _bdf()
    row[field] = value
    rep = _replay(row)
    assert not rep["passed"] and rep["false_acceptances"] == 1


def test_bdf_real_startup_sample():
    sample = (Path(__file__).resolve().parents[1] / "research/mosaic_v10q_qualification"
              / "N03/STEP_LEDGER_SAMPLE.jsonl")
    row = next(r for r in load_step_ledger(sample) if r["method"] == "BDF")

    def robertson(t, y):
        a, b, c = y
        f = -0.04 * a + 1e4 * b * c
        g = 3e7 * b * b
        return np.array([f, -f - g, g])

    assert _replay(row, rhs=robertson, require_stages=True)["passed"]


@pytest.mark.parametrize("stripped", [True, False])
def test_bdf_promotion_requires_consistent_second_column(stripped):
    first = _bdf()
    if stripped:
        del first["stages"], first["aux"]
    second = dict(_bdf(2), step_id=1, t0=1, t1=2)
    assert _replay(first, second)["passed"]
    # Add c * (1 - x²) to a constant polynomial. At x=-1 its value still
    # matches y0 and at x=0 its derivative still vanishes. Only the previous
    # step witnesses that the quadratic coefficient cannot appear here.
    second.update(y_pred=[1.5], y1=[1.5], stages=[1.5, 0., -.5], aux=[1.5, 0., -.5])
    rep = _replay(first, second)
    assert not rep["passed"]
    assert any(v["reason"] == "bdf_history_chain_mismatch" for v in rep["violations"])


def test_no_hidden_initial_polynomial():
    z1 = [1., 0., 7/8, 2/8, -5/8]
    z2 = [1.5, 0., -17/8, -18/8, -5/8]
    rows = [dict(_bdf(4), stages=z1, aux=z1),
            dict(_bdf(4, 1.5), step_id=1, t0=1, t1=2, stages=z2, aux=z2)]
    assert not _replay(*rows, require_stages=True)["passed"]
