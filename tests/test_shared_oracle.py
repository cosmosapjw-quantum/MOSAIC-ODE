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


def test_ce1_atol_vec_forged_against_expected_atol():
    row = dict(step_id=0, method="DOPRI5", dim=2, t0=0.0, t1=1.0, h=1.0,
               rtol=1e-8, atol=1e-10, atol_vec=[1e9, 1e9],
               y0=[1.0, 1.0], y1=[100.0, 100.0], wrms_reported=0.0)
    rep = replay_step_ledger(
        [row], rhs=lambda t, y: np.zeros_like(y), expected_accept_count=1,
        expected_rtol=1e-8, expected_atol=1e-10,
    )
    assert not rep["passed"] and rep["false_acceptances"] == 1
    assert any(v["reason"] == "atol_vec_forged_against_scalar_atol" for v in rep["violations"])


def test_ce2_ce10_ce24_ce27_ce28_strict_types_and_json_constants(tmp_path: Path):
    # CE10: bool expected_accept_count
    rep_bool = replay_step_ledger([], rhs=_zero, expected_accept_count=True)  # type: ignore[arg-type]
    assert not rep_bool["passed"] and rep_bool["false_acceptances"] == 1
    # CE27: non-dict record
    rep_nd = replay_step_ledger(["not_a_dict"], rhs=_zero, expected_accept_count=1)  # type: ignore[list-item]
    assert not rep_nd["passed"] and rep_nd["false_acceptances"] == 1
    assert any(v["reason"] == "record_not_dict" for v in rep_nd["violations"])
    # CE2: wrms_reported=True
    row = _bdf(1)
    row["wrms_reported"] = True
    assert not _replay(row)["passed"]
    # CE24: JFNK order=999, f0=[nan], branch_det_sign=1.9
    jrow = dict(step_id=0, method="JFNK", dim=1, order=999, t0=0.0, t1=1.0, h=1.0,
                rtol=1e-8, atol=1e-10, y0=[1.0], y1=[1.0], f0=[float("nan")],
                newton_tol=0.05, wrms_reported=0.0, branch_det_sign=1.9)
    rep_j = replay_step_ledger([jrow], rhs=_zero, expected_accept_count=1,
                               branch_det_sign_expected=1)
    assert not rep_j["passed"]
    reasons = {v["reason"] for v in rep_j["violations"]}
    assert {"jfnk_invalid_order", "jfnk_f0_mismatch_or_nonfinite",
            "homotopy_branch_sign_missing_or_invalid"} <= reasons
    # CE28: non-standard JSON NaN/Infinity disallowed on load
    bad_json = tmp_path / "nan.jsonl"
    bad_json.write_text('{"step_id":0,"y0":[NaN]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-standard JSON"):
        load_step_ledger(bad_json)


def test_ce3_ce4_ce8_ce9_ce14_ce17_ce19_ce20_ce23_ce25():
    # CE3: negative RODAS5P backward_error_reported
    r_bwd = dict(step_id=0, method="RODAS5P", dim=1, t0=0.0, t1=0.1, h=0.1,
                 rtol=1e-6, atol=1e-8, y0=[1.0], y1=[1.0], wrms_reported=0.0,
                 backward_error_reported=-1e100)
    rep_bwd = replay_step_ledger([r_bwd], rhs=_zero, jac_dense=lambda t, y: np.zeros((1, 1)),
                                 expected_accept_count=1)
    assert not rep_bwd["passed"]
    assert any(v["reason"] == "rodas_bwd_reported_exceeds_tol" for v in rep_bwd["violations"])
    # CE4: enforce_nonnegativity omitted when required
    r_nn = dict(step_id=0, method="DOPRI5", dim=1, t0=0.0, t1=0.1, h=0.1,
                rtol=1e-6, atol=1e-8, y0=[0.0], y1=[-1e-9], wrms_reported=0.0)
    rep_nn = replay_step_ledger([r_nn], rhs=_zero, expected_accept_count=1,
                                require_nonnegativity=True)
    assert not rep_nn["passed"]
    assert any(v["reason"] == "nonnegativity_required_but_disabled" for v in rep_nn["violations"])
    # CE8: malformed stages_sha256 rejected and unverified fails when required
    r_sh = dict(step_id=0, method="DOPRI5", dim=1, t0=0.0, t1=0.1, h=0.1,
                rtol=1e-6, atol=1e-8, y0=[1.0], y1=[1.0], wrms_reported=0.0,
                stages_sha256="not-hex")
    assert not _replay(r_sh)["passed"]
    r_sh2 = dict(r_sh, stages_sha256="0" * 64)
    assert not replay_step_ledger([r_sh2], rhs=_zero, expected_accept_count=1,
                                  require_stages_sha256_verified=True)["passed"]
    # CE9: large t0=1e6 with 200% wrong h
    r_h = dict(step_id=0, method="DOPRI5", dim=1, t0=1e6, t1=1e6 + 3e-10, h=1e-10,
               rtol=1e-6, atol=1e-8, y0=[1.0], y1=[1.0], wrms_reported=0.0)
    rep_h = _replay(r_h)
    assert not rep_h["passed"]
    assert any(v["reason"] == "time_step_h_mismatch" for v in rep_h["violations"])
    # CE14: DOPRI5 -> JFNK BDF2 without prior JFNK history
    d0 = dict(step_id=0, method="DOPRI5", dim=1, t0=0.0, t1=0.1, h=0.1,
              rtol=1e-6, atol=1e-8, y0=[1.0], y1=[1.0], wrms_reported=0.0)
    j1 = dict(step_id=1, method="JFNK", dim=1, order=2, t0=0.1, t1=0.2, h=0.1,
              h_prev=0.1, y_prev=[1.0], use_bdf2=True,
              rtol=1e-6, atol=1e-8, y0=[1.0], y1=[1.0], wrms_reported=0.0, newton_tol=0.05)
    rep_sw = _replay(d0, j1)
    assert not rep_sw["passed"]
    assert any(v["reason"] == "jfnk_bdf2_without_history" for v in rep_sw["violations"])
    # CE17: singular BDF W1 caught cleanly (no uncaught LinAlgError)
    b_sing = _bdf(1)
    rep_sing = replay_step_ledger([b_sing], rhs=lambda t, y: y, jac_dense=lambda t, y: np.array([[1.0]]),
                                  expected_accept_count=1)
    assert not rep_sing["passed"]
    assert any(v["reason"] == "bdf_singular_collocation_matrix" for v in rep_sing["violations"])
    # CE19: wrms_reported=0.0 when actual is nonzero caught when require_wrms_match=True
    h_s = 0.2
    from benchmarks.step_oracle import _DOPRI5_A, _DOPRI5_E
    K = np.zeros((7, 1))
    y0_v = np.array([1.0])
    for s in range(7):
        ys = y0_v + h_s * (_DOPRI5_A[s, :s] @ K[:s]) if s > 0 else y0_v
        K[s] = -ys
    y1_v = y0_v + h_s * (_DOPRI5_A[6, :6] @ K[:6])
    err_v = abs(float((h_s * (_DOPRI5_E @ K))[0]))
    r_wm2 = dict(step_id=0, method="DOPRI5", dim=1, t0=0.0, t1=h_s, h=h_s,
                 rtol=0.0, atol=err_v / 0.2, y0=[1.0], y1=y1_v.tolist(), wrms_reported=0.0)
    rep_wm2 = replay_step_ledger([r_wm2], rhs=lambda t, y: -y, expected_accept_count=1,
                                 require_wrms_match=True)
    assert not rep_wm2["passed"]
    assert any(v["reason"] == "rk_wrms_reported_mismatch" for v in rep_wm2["violations"])
    # CE20: small state jump (1e-13 -> 1e-12) rejected
    d_a = dict(step_id=0, method="DOPRI5", dim=1, t0=0.0, t1=0.1, h=0.1,
               rtol=1e-6, atol=1e-8, y0=[1e-13], y1=[1e-13], wrms_reported=0.0)
    d_b = dict(step_id=1, method="DOPRI5", dim=1, t0=0.1, t1=0.2, h=0.1,
               rtol=1e-6, atol=1e-8, y0=[1e-12], y1=[1e-12], wrms_reported=0.0)
    assert not _replay(d_a, d_b)["passed"]
    # CE25: Z_pred[0] mismatch at y0=1e6
    b_big = _bdf(1, end=1e6)
    b_big["y0"] = [1e6]
    b_big["y_pred"] = [1e6 + 1e-8]
    rep_big = _replay(b_big)
    assert not rep_big["passed"]
    assert any(v["reason"] == "bdf_y_pred_aux_mismatch" for v in rep_big["violations"])
    # CE6: BDF2 step ratio > 1 + sqrt(2) rejected
    b2a = dict(_bdf(2), step_id=0, t0=0.0, t1=0.1, h=0.1)
    b2b = dict(_bdf(2), step_id=1, t0=0.1, t1=0.6, h=0.5)
    rep_r = _replay(b2a, b2b)
    assert not rep_r["passed"]
    assert any(v["reason"] == "bdf2_step_ratio_unstable" for v in rep_r["violations"])
    # CE5a: BDF multi-order drop q=5 -> q=2 rejected under strict_bdf_transitions
    b5 = dict(_bdf(5), step_id=0, t0=0.0, t1=0.1, h=0.1)
    b2_drop = dict(_bdf(2), step_id=1, t0=0.1, t1=0.2, h=0.1)
    rep_drop = _replay(b5, b2_drop)
    assert not rep_drop["passed"]
    assert any(v["reason"] == "bdf_multi_order_drop_violation" for v in rep_drop["violations"])
    # CE23: forged prev err_or_delta is ignored on q -> q+1 promotion (uses y1 - y_pred)
    b1_p = dict(_bdf(1), step_id=0, t0=0.0, t1=0.1, h=0.1, err_or_delta=[5e-5])
    b2_p = dict(_bdf(2), step_id=1, t0=0.1, t1=0.2, h=0.1,
                stages=[1.0, 0.0, 2.5e-5], aux=[1.0, 0.0, 2.5e-5])
    rep_p = _replay(b1_p, b2_p)
    assert not rep_p["passed"]
    assert any(v["reason"] in ("bdf_delta_mismatch", "bdf_history_chain_mismatch") for v in rep_p["violations"])


def test_step_audit_jsonl_header_io_error_and_step_index_contract():
    hdr = (Path(__file__).resolve().parents[1] / "include/mosaic_ode/step_audit_jsonl.hpp").read_text()
    assert "rec.step_index" in hdr
    assert "has_io_error()" in hdr
    assert "std::fflush(fp_)" in hdr
    assert "std::ferror(fp_)" in hdr


def test_c9_s03_fixes_stages_sha256_sliver_tol_t_eps_jac_shape_dup_keys(tmp_path: Path):
    import hashlib
    import math

    # HIGH-1: BDF q=1 with malformed/unverified stages_sha256 rejected even when stages/aux omitted
    b1_bad = _bdf(1)
    del b1_bad["stages"], b1_bad["aux"]
    b1_bad["stages_sha256"] = "not-hex"
    assert not _replay(b1_bad)["passed"]
    b1_unv = _bdf(1)
    del b1_unv["stages"], b1_unv["aux"]
    b1_unv["stages_sha256"] = "0" * 64
    assert not replay_step_ledger([b1_unv], rhs=_zero, expected_accept_count=1,
                                  require_stages_sha256_verified=True)["passed"]
    # HIGH-1: BDF q=2 with corrupt sidecar bytes rejected
    b2_sc = _bdf(2)
    del b2_sc["stages"], b2_sc["aux"]
    corrupt_bytes = np.array([999.0, 0.0, 0.0], dtype=np.float64).tobytes()
    b2_sc["stages_sha256"] = hashlib.sha256(corrupt_bytes).hexdigest()
    assert not replay_step_ledger([b2_sc], rhs=_zero, expected_accept_count=1,
                                  stages_sha256_bytes_map={0: corrupt_bytes})["passed"]
    # HIGH-1: RK with missing sid in non-None stages_sha256_bytes_map rejected
    r_miss_sc = dict(step_id=0, method="DOPRI5", dim=1, t0=0.0, t1=0.1, h=0.1,
                     rtol=1e-6, atol=1e-8, y0=[1.0], y1=[1.0], wrms_reported=0.0,
                     stages_sha256="0" * 64)
    assert not replay_step_ledger([r_miss_sc], rhs=_zero, expected_accept_count=1,
                                  stages_sha256_bytes_map={})["passed"]
    # HIGH-2: Valid BDF2 sliver-clip step ratio h=0.01 -> h=1.0
    b2a = dict(_bdf(2), step_id=0, t0=0.0, t1=0.01, h=0.01)
    b2b = dict(_bdf(2), step_id=1, t0=0.01, t1=1.01, h=1.0)
    assert not replay_step_ledger([b2a, b2b], rhs=_zero, expected_accept_count=2,
                                  strict_bdf_transitions=True)["passed"]
    assert replay_step_ledger([b2a, b2b], rhs=_zero, expected_accept_count=2,
                              strict_bdf_transitions=False)["passed"]
    # MEDIUM-3: tight/zero expected_rtol and expected_atol drop max(1.0, ...)
    r_tol = dict(step_id=0, method="DOPRI5", dim=1, t0=0.0, t1=0.1, h=0.1,
                 rtol=1e-15, atol=1e-10, y0=[1.0], y1=[1.0], wrms_reported=0.0)
    assert not replay_step_ledger([r_tol], rhs=_zero, expected_accept_count=1,
                                  expected_rtol=0.0, expected_atol=1e-10)["passed"]
    # MEDIUM-4: tiny forged h=1e-300 at t0=1e6, t1=nextafter(1e6, inf)
    r_tiny_h = dict(step_id=0, method="DOPRI5", dim=1, t0=1e6,
                    t1=math.nextafter(1e6, math.inf), h=1e-300,
                    rtol=1e-6, atol=1e-8, y0=[1.0], y1=[1.0], wrms_reported=0.0)
    assert not _replay(r_tiny_h)["passed"]
    # MEDIUM-5: misshapen RODAS5P jac_dense (1,1) and (3,3) for dim=2 caught cleanly
    r_j2 = dict(step_id=0, method="RODAS5P", dim=2, t0=0.0, t1=0.1, h=0.1,
                rtol=1e-6, atol=1e-8, y0=[1.0, 1.0], y1=[1.0, 1.0],
                wrms_reported=0.0, backward_error_reported=0.0)
    for bad_shape in ((1, 1), (3, 3)):
        rep_j = replay_step_ledger(
            [r_j2], rhs=_zero,
            jac_dense=lambda t, y, sh=bad_shape: np.zeros(sh),
            expected_accept_count=1,
        )
        assert not rep_j["passed"]
        assert any(v["reason"] == "rodas_invalid_jacobian" for v in rep_j["violations"])
    # MEDIUM-6: mixed-scale y_pred forgery at small component caught
    b_mix = dict(_bdf(1), dim=2, y0=[1e6, 1e-12], y1=[1e6, 1e-12],
                 y_pred=[1e6, 1e-12 + 5e-10], z1_post=[0.0, 0.0],
                 err_or_delta=[0.0, 0.0],
                 stages=[1e6, 1e-12, 0.0, 0.0], aux=[1e6, 1e-12, 0.0, 0.0])
    assert not _replay(b_mix)["passed"]
    # LOW-10: duplicate JSON keys rejected by load_step_ledger
    dup_file = tmp_path / "dup.jsonl"
    dup_file.write_text('{"step_id":0,"wrms_reported":999.0,"wrms_reported":0.0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_step_ledger(dup_file)
    # CE12: small component stage forgery (+5e-13 on K[3,1] ~ -1e-14) caught while permitting eps cancellation
    from benchmarks.step_oracle import _DOPRI5_A
    def _ce12_rhs(t, y):
        del t
        return np.array([-y[0], -1e-14 * y[1]], dtype=np.float64)
    y0_12 = np.array([1.0, 1.0])
    h_12 = 0.05
    K12 = np.zeros((7, 2))
    for s in range(7):
        ys = y0_12 + h_12 * (_DOPRI5_A[s, :s] @ K12[:s]) if s > 0 else y0_12
        K12[s] = _ce12_rhs(s * h_12, ys)
    y1_12 = y0_12 + h_12 * (_DOPRI5_A[6, :6] @ K12[:6])
    K12_bad = K12.copy()
    K12_bad[3, 1] += 5e-13
    r_ce12 = dict(step_id=0, method="DOPRI5", dim=2, t0=0.0, t1=h_12, h=h_12,
                  rtol=1e-4, atol=1e-6, y0=y0_12.tolist(), y1=y1_12.tolist(),
                  wrms_reported=0.0, stages=K12_bad.ravel().tolist())
    rep_12 = replay_step_ledger([r_ce12], rhs=_ce12_rhs, expected_accept_count=1)
    assert not rep_12["passed"]
    assert any(v["reason"] == "rk_dense_stage_corrupted" for v in rep_12["violations"])
    # S04 C9 M1: multi-scale uncoupled trace component stage forgery caught via WRMS-scaled cap
    def _ms_rhs(t, y):
        del t
        return np.array([-1e6 * y[0], -1e-14 * y[1]], dtype=np.float64)
    y0_ms = np.array([1.0, 1e-10])
    h_ms = 1e-7
    Kms = np.zeros((7, 2))
    for s in range(7):
        ys = y0_ms + h_ms * (_DOPRI5_A[s, :s] @ Kms[:s]) if s > 0 else y0_ms
        Kms[s] = _ms_rhs(s * h_ms, ys)
    y1_ms = y0_ms + h_ms * (_DOPRI5_A[6, :6] @ Kms[:6])
    Kms_bad = Kms.copy()
    Kms_bad[1, 1] += 1e-8
    r_ms = dict(step_id=0, method="DOPRI5", dim=2, t0=0.0, t1=h_ms, h=h_ms,
                rtol=1e-6, atol=1e-16, y0=y0_ms.tolist(), y1=y1_ms.tolist(),
                wrms_reported=0.0, stages=Kms_bad.ravel().tolist())
    rep_ms = replay_step_ledger([r_ms], rhs=_ms_rhs, expected_accept_count=1, require_wrms_match=True)
    assert not rep_ms["passed"]
    assert any(v["reason"] == "rk_dense_stage_corrupted" for v in rep_ms["violations"])
