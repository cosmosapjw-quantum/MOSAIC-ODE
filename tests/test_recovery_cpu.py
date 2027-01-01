"""Regression & certification tests for P03 (`benchmarks/run_recovery_cpu.py`)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks import run_recovery_cpu as rcpu

ROOT = Path(__file__).resolve().parents[1]
CPU_JSON = ROOT / "research/production_recovery_20270101/P03/CPU.json"


def test_refuses_frozen_output_paths(tmp_path: Path) -> None:
    for frozen in (
        ROOT / "research/mosaic_v10q_qualification/N04/FORBIDDEN.json",
        ROOT / "research/mosaic_shared_20261230/S04/FORBIDDEN.json",
        ROOT / "build-verify/references/FORBIDDEN.json",
    ):
        p = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.run_recovery_cpu",
                "--out-dir",
                str(tmp_path / "raw"),
                "--summary",
                str(frozen),
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=False,
        )
        assert p.returncode != 0
        assert not frozen.exists()


def test_error_only_selector_and_tolerance_calibration_ignore_timing() -> None:
    # Candidate with huge fake wall time still wins if it has the lowest admissible error.
    cands = [
        {"route": "FAST_INACCURATE", "success": True, "e_l2": 5e-5, "e_wrms": 9e-5, "d_l2": 1e-9, "d_wrms": 1e-9, "seconds": 0.0001},
        {"route": "BEST_ERROR_SLOW", "success": True, "e_l2": 2e-6, "e_wrms": 4e-6, "d_l2": 1e-9, "d_wrms": 1e-9, "seconds": 999.0},
        {"route": "FAILED_STEP_CAP", "success": False, "e_l2": None, "e_wrms": None, "d_l2": 1e-9, "d_wrms": 1e-9, "seconds": 0.0002},
    ]
    sel = rcpu.select_route_error_only(cands, tau=1e-4)
    assert sel["selected_route"] == "BEST_ERROR_SLOW"
    assert sel["selection_tier"] == "admissible_at_initial_tau"
    assert sel["admissible_count"] == 2

    # When no candidate meets tau initially, pick best feasible route for tolerance reduction (never by timing).
    uncal_cands = [
        {"route": "RODAS5P_BANDED", "success": True, "e_l2": 7e-5, "e_wrms": 1.6e-4, "d_l2": 1e-10, "d_wrms": 1e-10, "seconds": 99.0},
        {"route": "DOPRI5", "success": False, "e_l2": None, "e_wrms": None, "d_l2": 1e-10, "d_wrms": 1e-10, "seconds": 0.001},
        {"route": "TSIT5", "success": False, "e_l2": None, "e_wrms": None, "d_l2": 1e-10, "d_wrms": 1e-10, "seconds": 0.001},
    ]
    sel_uncal = rcpu.select_route_error_only(uncal_cands, tau=1e-4)
    assert sel_uncal["selected_route"] == "RODAS5P_BANDED"
    assert sel_uncal["selection_tier"] == "best_feasible_for_calibration"
    assert sel_uncal["admissible_count"] == 0 and sel_uncal["feasible_count"] == 1

    with pytest.raises(ValueError):
        rcpu.select_route_error_only(cands[:2], tau=1e-4)

    # Error-only calibration reduces tol by 10x up to 6 times and stops at first passing reduction.
    seen: list[tuple[float, float, int]] = []

    def runner(rtol: float, atol: float, idx: int):
        seen.append((rtol, atol, idx))
        if idx < 3:
            return True, 5e-6, 5e-6, {"idx": idx}  # exceeds tau=1e-6
        return True, 2e-7, 3e-7, {"idx": idx}

    cal = rcpu.calibrate_tolerance_error_only(runner, tau=1e-6, d_l2=1e-10, d_wrms=1e-10, max_reductions=6)
    assert cal["admitted"] is True
    assert cal["reductions_used"] == 3
    assert cal["attempts_total"] == 4
    assert math.isclose(cal["rtol"], 1e-9, rel_tol=1e-15)
    assert math.isclose(cal["atol"], 1e-11, rel_tol=1e-15)
    assert len(seen) == 4

    # Criterion E rejects ratio > 1.25 even when both errors are below tau.
    ce_bad = rcpu.criterion_e_metrics(1e-4, 1e-5, 1e-5, 2e-5, 2e-5, 1e-9, 1e-9)
    assert ce_bad["passed"] is False
    ce_ok = rcpu.criterion_e_metrics(1e-4, 1e-5, 1e-5, 1.1e-5, 1.1e-5, 1e-9, 1e-9)
    assert ce_ok["passed"] is True


def test_separated_timing_ledger_never_fabricates_native_linalg() -> None:
    timers = rcpu.TimedCallbackGroup(
        lambda t, y: -2.0 * y,
        jac=lambda t, y: np.array([[-2.0]]),
    )
    out = timers.rhs(0.0, np.array([1.0]))
    jac = timers.jac(0.0, np.array([1.0]))
    assert np.allclose(out, [-2.0])
    assert np.allclose(jac, [[-2.0]])
    d = timers.as_dict()
    assert d["rhs_calls"] == 1 and d["jac_calls"] == 1
    assert d["callback_ns"] == d["rhs_ns"] + d["jac_ns"] >= 0


def test_smooth_5th_order_and_stiff_limit_separate(tmp_path: Path) -> None:
    orders = rcpu._run_order_tables(tmp_path)
    assert orders["smooth_5th_order_gate_passed"] is True
    for m in ("DOPRI5", "TSIT5", "RODAS5P"):
        assert orders["python_fixed_h_sweeps"][m]["orders"][-1] >= 4.8
        for row in orders["python_fixed_h_sweeps"][m]["rows"]:
            assert row["oracle_false_acceptances"] == 0
            assert len(row["step_fingerprint"]) == 64
            assert row["linear_algebra_ns"] is None
    stiff = orders["stiff_prothero_robinson_h_lambda_separate"]
    assert len(stiff) == 4
    assert any(min(r["orders"]) < 4.0 for r in stiff)


def test_rejection_recovery_and_declared_domain_branch(tmp_path: Path) -> None:
    res = rcpu._run_rejection_recovery_and_branch_tracking(tmp_path, "0" * 40)
    assert res["passed"] is True
    rej = res["rejection_recovery"]
    assert rej["rejected_steps"] >= 1
    assert rej["oracle_false_acceptances"] == 0
    assert rej["p02_false_acceptances"] == 0
    assert len(rej["step_fingerprint"]) == 64
    assert res["declared_domain_branch_tracking"]["principal_bdf1_branch"]["component_count"] >= 2
    assert res["declared_domain_branch_tracking"]["robertson_nonnegative_domain"]["min_state_value"] >= -1e-14


def test_all_six_negative_api_contracts() -> None:
    neg = rcpu._run_negative_api_contracts()
    assert neg["categories_total"] == 6
    assert neg["categories_passed"] == 6, neg
    assert neg["passed"] is True
    assert neg["total_false_acceptances"] == 0
    assert neg["derivative_permission_violations"] == 0
    expected_keys = {
        "unsupported_dae",
        "wrong_state_length_or_shape",
        "event_edge_and_dense_event_unsupported",
        "nonfinite_rhs",
        "unauthorized_fd_jvp_permissions",
        "online_learning_bounded_rollback",
    }
    assert set(neg["categories"].keys()) == expected_keys


def test_cpu_json_invariants_when_present() -> None:
    if not CPU_JSON.is_file():
        pytest.skip("P03 CPU.json not yet generated")
    d = json.loads(CPU_JSON.read_text(encoding="utf-8"))
    assert d["plan_id"] == "MOSAIC-RECOVERY-20270101"
    assert d["id"] == "P03"
    assert d["status"] == "achieved"
    assert d["all_passed"] is True
    assert d["total_false_acceptances"] == 0
    assert d["derivative_permission_violations"] == 0
    assert d["lawson_false_acceptances"] is None
    assert d["timed_fingerprint_disclosure"]["timed_internal_step_count"] is None
    assert d["reference_hashes"]["cal_confirm_sha_overlap"] == 0
    assert d["reference_hashes"]["confirmation_used_for_policy_tuning"] is False
    assert d["calibration_12cells"]["cells_passed"] == 12
    assert d["calibration_12cells"]["cells_total"] == 12
    assert d["s04_confirmation_grid_12cells"]["cells_passed"] == 12
    assert d["s04_confirmation_grid_12cells"]["used_for_policy_tuning"] is False
    assert d["order_tables"]["smooth_5th_order_gate_passed"] is True
    assert d["negative_api_contracts"]["categories_passed"] == 6
    for cell in d["calibration_12cells"]["cells"]:
        assert cell["cell_passed"] is True
        assert cell["selector"]["selector_calls"] == 3
        assert cell["selector"]["selector_ns"] > 0
        assert cell["selector"]["decision"]["selected_route"] is not None
        assert cell["criterion_e"]["passed"] is True
        assert cell["output_101_reconstruction"]["passed"] is True
        assert cell["p02_replay_audit"]["passed"] is True
        assert cell["p02_replay_audit"]["binary_bytes_hashed"] is True
        if cell["model"] == "brusselator":
            assert cell["p02_replay_audit"]["raw_passed"] is True
            assert cell["p02_replay_audit"]["ode_equations_replayed"] is True
        else:
            assert cell["p02_replay_audit"]["clipped_direct_audit"]["passed"] is True
            assert cell["p02_replay_audit"]["clipped_direct_audit"]["outputs_reconstructed"] == 101
            assert "missing_dense_coefficients" in cell["p02_replay_audit"]["error_codes"]
        assert cell["timed_internal_step_count"] is None
        assert cell["timing_breakdown"]["linear_algebra_ns"] is None
        assert len(cell["shadow_step_fingerprint"]) == 64
