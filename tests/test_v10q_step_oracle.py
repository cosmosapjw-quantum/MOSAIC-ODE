"""M10Q-N03 independent FP64 step-oracle tests (normal + 10 adversarial negative controls)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.reaction_reference import problem as pde_problem
from benchmarks.step_oracle import (
    allen_cahn_2d_rhs,
    brusselator_1d_jac_ab,
    brusselator_1d_rhs,
    compute_traj_sha256,
    gray_scott_2d_rhs,
    load_step_ledger,
    replay_step_ledger,
)
from mosaic_ode.api import _solve_jfnk_python
from weaveode import _native

ROOT = Path(__file__).resolve().parents[1]
COHORT_BIN = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
FACTORIAL_BIN = ROOT / "build-cuda-verify/mosaic_native_factorial_driver"


def _osc_rhs(t: float, y: np.ndarray) -> np.ndarray:
    del t
    return np.array([y[1], -y[0]], dtype=np.float64)


def _osc_jac(t: float, y: np.ndarray) -> np.ndarray:
    del t, y
    return np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)


def _decay_rhs(t: float, y: np.ndarray) -> np.ndarray:
    del t
    return -5.0 * y


def _robertson_rhs(t: float, y: np.ndarray) -> np.ndarray:
    del t
    y0, y1, y2 = float(y[0]), float(y[1]), float(y[2])
    return np.array(
        [
            -0.04 * y0 + 1.0e4 * y1 * y2,
            0.04 * y0 - 1.0e4 * y1 * y2 - 3.0e7 * y1 * y1,
            3.0e7 * y1 * y1,
        ],
        dtype=np.float64,
    )


def _robertson_jac(t: float, y: np.ndarray) -> np.ndarray:
    del t
    y1, y2 = float(y[1]), float(y[2])
    return np.array(
        [
            [-0.04, 1.0e4 * y2, 1.0e4 * y1],
            [0.04, -1.0e4 * y2 - 6.0e7 * y1, -1.0e4 * y1],
            [0.0, 6.0e7 * y1, 0.0],
        ],
        dtype=np.float64,
    )


@pytest.mark.parametrize("method", ["DOPRI5", "TSIT5"])
def test_oracle_explicit_rk_normal(tmp_path: Path, method: str) -> None:
    ledger = tmp_path / f"{method}.jsonl"
    raw = _native.solve_poly_session(
        method=method,
        rhs=_osc_rhs,
        t_span=(0.0, 2.0),
        y0=np.array([1.0, 0.0]),
        rtol=1e-8,
        atol=1e-10,
        audit_ledger=str(ledger),
    )
    assert raw["success"] is True
    records = load_step_ledger(ledger)
    accepted = int(raw["counters"]["accepted_steps"])
    rep = replay_step_ledger(records, rhs=_osc_rhs, expected_accept_count=accepted)
    assert rep["passed"] is True, rep
    assert rep["audit_kind"] == "independent_fp64_replay"
    assert rep["audited_accept_count"] == accepted > 0
    assert rep["step_id_set_exact_match"] is True
    assert rep["false_acceptances"] == 0


def test_oracle_rodas5p_dense_normal(tmp_path: Path) -> None:
    ledger = tmp_path / "rodas_dense.jsonl"
    raw = _native.solve_poly_session(
        method="RODAS5P",
        rhs=_osc_rhs,
        t_span=(0.0, 2.0),
        y0=np.array([1.0, 0.0]),
        rtol=1e-7,
        atol=1e-9,
        jac=_osc_jac,
        is_autonomous=True,
        audit_ledger=str(ledger),
    )
    assert raw["success"] is True
    records = load_step_ledger(ledger)
    accepted = int(raw["counters"]["accepted_steps"])
    rep = replay_step_ledger(
        records, rhs=_osc_rhs, jac_dense=_osc_jac, expected_accept_count=accepted
    )
    assert rep["passed"] is True, rep
    assert rep["false_acceptances"] == 0
    assert rep["max_replayed_bwd_err"] <= 1e-11


def test_oracle_bdf_variable_order_normal(tmp_path: Path) -> None:
    ledger = tmp_path / "bdf_rob.jsonl"
    raw = _native.solve_poly_session(
        method="BDF",
        rhs=_robertson_rhs,
        t_span=(0.0, 100.0),
        y0=np.array([1.0, 0.0, 0.0]),
        rtol=1e-6,
        atol=np.array([1e-8, 1e-12, 1e-8]),
        jac=_robertson_jac,
        is_autonomous=True,
        enforce_nonnegativity=True,
        nonneg_tol=1e-10,
        audit_ledger=str(ledger),
    )
    assert raw["success"] is True
    records = load_step_ledger(ledger)
    accepted = int(raw["counters"]["accepted_steps"])
    rep = replay_step_ledger(
        records,
        rhs=_robertson_rhs,
        jac_dense=_robertson_jac,
        expected_accept_count=accepted,
    )
    assert rep["passed"] is True, rep
    assert rep["false_acceptances"] == 0
    assert rep["audited_accept_count"] == accepted > 0


def test_oracle_python_jfnk_normal(tmp_path: Path) -> None:
    ledger = tmp_path / "jfnk_py.jsonl"
    res = _solve_jfnk_python(
        _decay_rhs,
        0.0,
        1.0,
        np.array([1.0]),
        t_eval=np.linspace(0.0, 1.0, 21),
        dense_output=False,
        event_specs=[],
        rtol=1e-5,
        atol_scalar=1e-7,
        atol_vec=None,
        jac=None,
        jac_banded=None,
        jvp=lambda t, y, v: -5.0 * v,
        policy="provided_only",
        max_steps=100000,
        initial_step=0.0,
        max_step=1.0,
        audit_ledger=str(ledger),
    )
    assert res.success is True
    records = load_step_ledger(ledger)
    rep = replay_step_ledger(records, rhs=_decay_rhs, expected_accept_count=len(records))
    assert rep["passed"] is True, rep
    assert rep["false_acceptances"] == 0
    assert any(r.get("use_bdf2") for r in records)


def test_oracle_cohort_cpu_and_traj_sha256_join(tmp_path: Path) -> None:
    assert COHORT_BIN.is_file()
    base_cmd = [
        str(COHORT_BIN),
        "--arm",
        "A",
        "--phase",
        "cold",
        "--case",
        "0",
        "--route",
        "RODAS5P_BANDED",
        "--rtol",
        "1e-6",
        "--atol",
        "1e-8",
        "--ic-builtin",
    ]
    plain = subprocess.run(base_cmd, capture_output=True, check=True, timeout=60)
    plain_meta = json.loads(plain.stderr.decode("utf-8"))
    assert plain_meta["false_acceptances"] is None
    assert plain_meta["audit_kind"] == "not_run"
    assert plain_meta["audited_accept_count"] == 0
    y_plain = np.frombuffer(plain.stdout, dtype=np.float64).reshape(101, 512)
    py_sha = compute_traj_sha256(512, 101, plain_meta["counters"]["accepted_steps"], y_plain)
    assert plain_meta["traj_sha256"] == py_sha

    ledger = tmp_path / "cohort_cpu_r0.jsonl"
    audited = subprocess.run(
        [*base_cmd, "--audit-ledger", str(ledger)], capture_output=True, check=True, timeout=60
    )
    aud_meta = json.loads(audited.stderr.decode("utf-8"))
    assert aud_meta["traj_sha256"] == plain_meta["traj_sha256"]
    assert aud_meta["false_acceptances"] is None  # Binary never self-certifies!

    records = load_step_ledger(ledger)
    accepted = int(aud_meta["counters"]["accepted_steps"])
    rep = replay_step_ledger(
        records,
        rhs=brusselator_1d_rhs,
        rodas_W_banded=brusselator_1d_jac_ab,
        expected_accept_count=accepted,
        traj_sha256=aud_meta["traj_sha256"],
    )
    assert rep["passed"] is True, rep
    assert rep["audited_accept_count"] == accepted > 0
    assert rep["false_acceptances"] == 0
    assert rep["max_replayed_bwd_err"] <= 1e-11


@pytest.mark.cuda
def test_oracle_cohort_gpu_all_3_pde_families_and_native_jfnk(tmp_path: Path) -> None:
    req_cuda = os.getenv("MOSAIC_REQUIRE_CUDA", "0")
    assert req_cuda in ("0", "1"), f"invalid MOSAIC_REQUIRE_CUDA={req_cuda!r} (expected '0' or '1')"
    if req_cuda == "0" and not CUDA_LIB.is_file():
        pytest.skip("CUDA companion not built")
    assert CUDA_LIB.is_file() and COHORT_BIN.is_file() and FACTORIAL_BIN.is_file()

    # 1. GPU Brusselator 1D (RODAS5P PCR), Gray-Scott 2D (DOPRI5), Allen-Cahn 2D (TSIT5)
    for case_id, route, dim, rhs_fn, w_band in (
        (0, "RODAS5P_BANDED", 512, brusselator_1d_rhs, brusselator_1d_jac_ab),
        (2, "DOPRI5", 2048, lambda t, y: gray_scott_2d_rhs(t, y, 32), None),
        (3, "TSIT5", 4096, lambda t, y: allen_cahn_2d_rhs(t, y, 64), None),
    ):
        y0 = pde_problem(["brusselator", "brusselator", "gray_scott", "allen_cahn"][case_id], dim)[0]
        plain_cmd = [
            str(COHORT_BIN), "--arm", "B", "--phase", "warm", "--warmups", "1",
            "--case", str(case_id), "--route", route, "--rtol", "1e-4", "--atol", "1e-6",
            "--lib", str(CUDA_LIB), "--no-stdout-traj",
        ]
        p_plain = subprocess.run(plain_cmd, input=y0.tobytes(), capture_output=True, check=True, timeout=60)
        m_plain = json.loads(p_plain.stderr.decode("utf-8"))
        assert m_plain["gpu"] is True
        ledger = tmp_path / f"gpu_case{case_id}.jsonl"
        p_aud = subprocess.run(
            [*plain_cmd, "--audit-ledger", str(ledger)],
            input=y0.tobytes(), capture_output=True, check=True, timeout=60,
        )
        m_aud = json.loads(p_aud.stderr.decode("utf-8"))
        assert m_aud["gpu"] is True
        assert m_aud["traj_sha256"] == m_plain["traj_sha256"]
        records = load_step_ledger(ledger)
        accepted = int(m_aud["counters"]["accepted_steps"])
        rep = replay_step_ledger(
            records,
            rhs=rhs_fn,
            rodas_W_banded=w_band,
            expected_accept_count=accepted,
            traj_sha256=m_aud["traj_sha256"],
            state_atol=1e-11 if case_id == 0 else 1e-12,
            state_rtol=1e-11 if case_id == 0 else 1e-12,
        )
        assert rep["passed"] is True, f"GPU case {case_id} ({route}) oracle failed: {rep}"
        assert rep["false_acceptances"] == 0

    # 2. Native C++/CUDA closed-loop JFNK (BAGETHMW): plain vs audited traj_sha256 + null self-cert!
    jfnk_ledger = tmp_path / "native_jfnk_bagethmw.jsonl"
    env = {**os.environ, "MOSAIC_CUDA_FAST_LIB": str(CUDA_LIB)}
    jcmd = [
        str(FACTORIAL_BIN), "--flags", "BAGETHMW", "--case", "0",
        "--tau", "1e-4", "--rtol", "1e-6", "--atol", "1e-8",
        "--rescue-trigger", "50.0", "--ic-builtin", "--no-stdout-traj",
        "--coupling", "closed-loop",
    ]
    pj_plain = subprocess.run(jcmd, env=env, capture_output=True, check=True, timeout=120)
    mjp = json.loads(pj_plain.stderr.decode("utf-8"))
    assert mjp["false_acceptances"] is None and mjp["audit_kind"] == "not_run"
    assert len(mjp["traj_sha256"]) == 64

    pj = subprocess.run(
        [*jcmd, "--audit-ledger", str(jfnk_ledger)],
        env=env, capture_output=True, check=True, timeout=120,
    )
    mj = json.loads(pj.stderr.decode("utf-8"))
    assert mj["gpu_used"] is True and mj["audit_kind"] == "not_run"
    assert mj["false_acceptances"] is None
    assert mj["traj_sha256"] == mjp["traj_sha256"]
    j_records = load_step_ledger(jfnk_ledger)
    rep_j = replay_step_ledger(
        j_records,
        rhs=brusselator_1d_rhs,
        expected_accept_count=int(mj["counters"]["accepted_steps"]),
        traj_sha256=mj["traj_sha256"],
    )
    assert rep_j["passed"] is True, rep_j
    assert rep_j["false_acceptances"] == 0


def test_oracle_all_10_adversarial_negative_controls(tmp_path: Path) -> None:
    """100% detection across 10 injected corruptions plus exact 1.0 - eps / 1.0 + eps boundary."""
    ledger = tmp_path / "base_rk.jsonl"
    raw = _native.solve_poly_session(
        method="DOPRI5", rhs=_osc_rhs, t_span=(0.0, 1.0), y0=np.array([1.0, 0.0]),
        rtol=1e-6, atol=1e-8, audit_ledger=str(ledger),
    )
    base = load_step_ledger(ledger)
    n = int(raw["counters"]["accepted_steps"])
    assert replay_step_ledger(base, rhs=_osc_rhs, expected_accept_count=n)["passed"] is True

    # 1. Missing step ID
    r1 = copy.deepcopy(base[:-1])
    assert replay_step_ledger(r1, rhs=_osc_rhs, expected_accept_count=n)["step_id_set_exact_match"] is False

    # 2. Duplicate step ID
    r2 = copy.deepcopy(base)
    r2.append(copy.deepcopy(base[-1]))
    assert replay_step_ledger(r2, rhs=_osc_rhs, expected_accept_count=n)["false_acceptances"] >= 1

    # 3. Non-monotonic time
    r3 = copy.deepcopy(base)
    r3[1]["t0"] = r3[0]["t0"] - 1e-3
    assert replay_step_ledger(r3, rhs=_osc_rhs, expected_accept_count=n)["false_acceptances"] >= 1

    # 4. Sign flip in y1
    r4 = copy.deepcopy(base)
    r4[0]["y1"][0] = -r4[0]["y1"][0]
    assert replay_step_ledger(r4, rhs=_osc_rhs, expected_accept_count=n)["false_acceptances"] >= 1

    # 5. NaN in state
    r5 = copy.deepcopy(base)
    r5[0]["y1"][0] = float("nan")
    assert replay_step_ledger(r5, rhs=_osc_rhs, expected_accept_count=n)["false_acceptances"] >= 1

    # 6. WRMS boundary: 1.0 - 1e-6 passes, 1.0 + 1e-6 flagged as false acceptance
    r6_ok = copy.deepcopy(base[:1])
    r6_ok[0]["wrms_reported"] = 1.0 - 1e-6
    assert replay_step_ledger(r6_ok, rhs=_osc_rhs, expected_accept_count=1)["false_acceptances"] == 0
    r6_bad = copy.deepcopy(base[:1])
    r6_bad[0]["wrms_reported"] = 1.0 + 1e-6
    assert replay_step_ledger(r6_bad, rhs=_osc_rhs, expected_accept_count=1)["false_acceptances"] == 1

    # 7. Post-JFNK unconverged original BDF residual disguised by small reported residual
    j_bad = [
        {
            "step_id": 0, "method": "JFNK", "dim": 1, "order": 1,
            "t0": 0.0, "t1": 0.1, "h": 0.1, "h_prev": 0.0, "use_bdf2": False,
            "rtol": 1e-4, "atol": 1e-6, "wrms_reported": 0.01, "newton_tol": 0.05,
            "y0": [1.0], "y1": [0.99], "err_or_delta": [1e-5],
            "enforce_nonnegativity": False, "nonneg_tol": 0.0,
        }
    ]
    assert replay_step_ledger(j_bad, rhs=_decay_rhs, expected_accept_count=1)["false_acceptances"] == 1

    # 8. Negative species violation under enforce_nonnegativity=True
    r8 = copy.deepcopy(base[:1])
    r8[0]["enforce_nonnegativity"] = True
    r8[0]["nonneg_tol"] = 1e-12
    r8[0]["y1"][1] = -0.1
    assert replay_step_ledger(r8, rhs=_osc_rhs, expected_accept_count=1)["false_acceptances"] == 1

    # 9. Corrupted dense RK stage snapshot
    r9 = copy.deepcopy(base[:1])
    r9[0]["stages"][3] += 1e-2
    rep9 = replay_step_ledger(r9, rhs=_osc_rhs, expected_accept_count=1)
    assert rep9["false_acceptances"] == 1
    assert any(v["reason"] == "rk_dense_stage_corrupted" for v in rep9["violations"])

    # 10. Homotopy branch determinant sign discontinuity + omitted sign fail-closed
    r10 = copy.deepcopy(base[:1])
    r10[0]["branch_det_sign"] = -1
    rep10 = replay_step_ledger(
        r10, rhs=_osc_rhs, expected_accept_count=1, branch_det_sign_expected=1
    )
    assert rep10["false_acceptances"] == 1
    assert any(v["reason"] == "homotopy_branch_discontinuity" for v in rep10["violations"])
    rep10_miss = replay_step_ledger(
        copy.deepcopy(base[:1]), rhs=_osc_rhs, expected_accept_count=1, branch_det_sign_expected=1
    )
    assert rep10_miss["false_acceptances"] == 1

    # 11. Swapped step_id order between valid records
    r11 = copy.deepcopy(base[:2])
    r11[0]["step_id"], r11[1]["step_id"] = 1, 0
    rep11 = replay_step_ledger(r11, rhs=_osc_rhs, expected_accept_count=2)
    assert rep11["step_id_order_exact_match"] is False and rep11["false_acceptances"] >= 1

    # 12. Time gap, state jump, and t1 != t0 + h
    r12a = copy.deepcopy(base[:2])
    r12a[1]["t0"] += 0.05
    r12a[1]["t1"] += 0.05
    assert replay_step_ledger(r12a, rhs=_osc_rhs, expected_accept_count=2)["false_acceptances"] >= 1
    r12b = copy.deepcopy(base[:2])
    r12b[1]["y0"][0] += 1e-4
    assert replay_step_ledger(r12b, rhs=_osc_rhs, expected_accept_count=2)["false_acceptances"] >= 1
    r12c = copy.deepcopy(base[:1])
    r12c[0]["t1"] += 1e-3
    assert replay_step_ledger(r12c, rhs=_osc_rhs, expected_accept_count=1)["false_acceptances"] >= 1

    # 13. Recomputed wrms_ref straddling 1.0 +/- eps while wrms_reported < 1.0
    st0 = copy.deepcopy(base[0])
    rk_err_norm = replay_step_ledger([st0], rhs=_osc_rhs, expected_accept_count=1)["max_replayed_wrms"]
    assert rk_err_norm > 0.0
    r13_ok = copy.deepcopy([st0])
    r13_ok[0]["wrms_reported"] = 0.5
    r13_ok[0]["rtol"] = 0.0
    r13_ok[0]["atol"] = st0["atol"] * (rk_err_norm / (1.0 - 1e-4))
    # Tune atol directly so recomputed wrms_ref == 1 - 1e-4 vs 1 + 1e-4
    r13_bad = copy.deepcopy(r13_ok)
    r13_bad[0]["atol"] = st0["atol"] * (rk_err_norm / (1.0 + 1e-4))
    # Compute exact scalar scale for both via actual step values
    y0_v, y1_v, h_v = np.array(st0["y0"]), np.array(st0["y1"]), st0["h"]
    from benchmarks.step_oracle import _DOPRI5_A, _DOPRI5_C, _DOPRI5_E
    K_v = np.zeros((7, 2))
    for s_i in range(7):
        ys_v = y0_v + h_v * (_DOPRI5_A[s_i, :s_i] @ K_v[:s_i]) if s_i > 0 else y0_v
        K_v[s_i] = _osc_rhs(st0["t0"] + _DOPRI5_C[s_i] * h_v, ys_v)
    err_rms = float(np.sqrt(np.mean((h_v * (_DOPRI5_E @ K_v)) ** 2)))
    r13_ok[0]["atol"] = err_rms / (1.0 - 1e-4)
    r13_bad[0]["atol"] = err_rms / (1.0 + 1e-4)
    assert replay_step_ledger(r13_ok, rhs=_osc_rhs, expected_accept_count=1)["false_acceptances"] == 0
    assert replay_step_ledger(r13_bad, rhs=_osc_rhs, expected_accept_count=1)["false_acceptances"] == 1

    # 14. Forged newton_tol, missing wrms_reported, inflated nonneg_tol, JFNK bad BDF2 history
    j_forged = [
        {
            "step_id": 0, "method": "JFNK", "dim": 1, "order": 1,
            "t0": 0.0, "t1": 0.1, "h": 0.1, "h_prev": 0.0, "use_bdf2": False,
            "rtol": 1e-4, "atol": 1e-6, "wrms_reported": 0.01, "newton_tol": 1e30,
            "y0": [1.0], "y1": [0.99], "err_or_delta": [1e-5],
            "enforce_nonnegativity": False, "nonneg_tol": 0.0,
        }
    ]
    assert replay_step_ledger(j_forged, rhs=_decay_rhs, expected_accept_count=1)["false_acceptances"] == 1
    j_nohist = copy.deepcopy(j_forged)
    j_nohist[0]["newton_tol"] = 0.05
    j_nohist[0]["use_bdf2"] = True
    assert replay_step_ledger(j_nohist, rhs=_decay_rhs, expected_accept_count=1)["false_acceptances"] == 1
    r14_nw = copy.deepcopy(base[:1])
    del r14_nw[0]["wrms_reported"]
    assert replay_step_ledger(r14_nw, rhs=_osc_rhs, expected_accept_count=1)["false_acceptances"] == 1
    r14_nn = copy.deepcopy(base[:1])
    r14_nn[0]["enforce_nonnegativity"] = True
    r14_nn[0]["nonneg_tol"] = 1e9
    assert replay_step_ledger(r14_nn, rhs=_osc_rhs, expected_accept_count=1)["false_acceptances"] == 1


def test_oracle_bdf_large_t0_small_h_exact_h_audit(tmp_path: Path) -> None:
    """Regression for C9 M10Q-N04 Finding #1: BDF audit rec.h must be h_cur_, not t1 - t0."""
    lp = tmp_path / "bdf_larget.jsonl"
    raw = _native.solve_poly_session(
        method="BDF",
        rhs=lambda t, y: -1e3 * (y - 1.0),
        jac=lambda t, y: np.array([[-1e3]]),
        t_span=(1e4, 1e4 + 1e-2),
        y0=np.array([2.0]),
        rtol=1e-10,
        atol=1e-12,
        is_autonomous=True,
        audit_ledger=str(lp),
    )
    assert raw["success"] is True
    rep = replay_step_ledger(
        load_step_ledger(lp),
        rhs=lambda t, y: -1e3 * (y - 1.0),
        jac_dense=lambda t, y: np.array([[-1e3]]),
        expected_accept_count=int(raw["counters"]["accepted_steps"]),
    )
    assert rep["passed"] is True and rep["false_acceptances"] == 0
