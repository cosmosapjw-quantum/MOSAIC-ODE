"""M10Q-N06 disjoint calibration, overlap-cowork handoff continuity, M1/L1-L6, and cold-init profile tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
N06_DIR = ROOT / "research/mosaic_v10q_qualification/N06"
COHORT_BIN = ROOT / "build-verify/mosaic_cohort_cowork_v10p"


def test_n06_overlap_continuity_and_zero_false_acceptances() -> None:
    ov = json.loads((N06_DIR / "OVERLAP_CONTINUITY.json").read_text(encoding="utf-8"))
    assert ov["mid_trajectory_handoffs_verified"] == 4
    assert ov["all_stitched_false_acceptances"] == 0
    assert len(ov["cases"]) == 4
    for row in ov["cases"]:
        assert row["handoff_occurred"] is True
        assert row["cpu_prefix_steps"] >= 1
        assert row["gpu_suffix_steps"] >= 1
        assert 0 < row["handoff_output_idx"] < 101
        assert row["splice_t_gap"] == 0.0
        assert row["splice_y_max_abs_gap"] == 0.0
        assert row["stitched_false_acceptances"] == 0
        assert len(row["ledger_sha256"]) == 64
        assert row["passed"] is True
    edge = ov["fast_cpu_completion_edge_case"]
    assert edge["handoff_occurred"] is False
    assert edge["kernel_family"] == "cpu_finished_before_gpu_ready"
    assert edge["passed"] is True


def test_n06_m1_symmetry_and_l4_cpu_resume_fallbacks() -> None:
    ov = json.loads((N06_DIR / "OVERLAP_CONTINUITY.json").read_text(encoding="utf-8"))
    sym = ov["m1_rodas5p_schedule_symmetry"]
    assert sym["route"] == "RODAS5P_BANDED"
    assert sym["max_abs_traj_diff"] == 0.0
    assert sym["accepted_steps"] > 0
    assert len(sym["traj_sha256"]) == 64
    assert sym["passed"] is True

    fb_rows = ov["gpu_suffix_failure_cpu_resume_fallbacks"]
    assert len(fb_rows) == 2
    assert {r["route"] for r in fb_rows} == {"RODAS5P_BANDED", "DOPRI5_DENSE"}
    for row in fb_rows:
        assert row["cpu_prefix_steps"] >= 1
        assert row["cpu_fallback_steps"] >= 1
        assert row["stitched_oracle_steps"] == row["cpu_prefix_steps"] + row["cpu_fallback_steps"]
        assert row["total_work_accepted_steps"] == (
            row["cpu_prefix_steps"] + row["discarded_gpu_call_steps"] + row["cpu_fallback_steps"]
        )
        assert row["stitched_false_acceptances"] == 0
        assert row["passed"] is True


def test_n06_l5_mutually_exclusive_cli_rejection() -> None:
    if not COHORT_BIN.exists():
        pytest.skip(f"{COHORT_BIN} not built")
    invalid_invocations = [
        ["--arm", "B", "--phase", "cold", "--case", "0", "--cal-case", "0", "--route", "RODAS5P_BANDED", "--rtol", "1e-6", "--atol", "1e-8"],
        ["--phase", "warm-pairs", "--cal-case", "0", "--route", "RODAS5P_BANDED", "--rtol", "1e-6", "--atol", "1e-8"],
        ["--arm", "A", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED", "--rtol", "1e-6", "--atol", "1e-8", "--cold-mode", "serial-gpu"],
        ["--high-dim-pcr", "--case", "0"],
    ]
    for args in invalid_invocations:
        proc = subprocess.run([str(COHORT_BIN), *args], capture_output=True, text=True, check=False)
        assert proc.returncode == 2, f"expected exit 2 for {args}, got {proc.returncode}: {proc.stderr}"


def test_n06_disjoint_refs_and_honest_host_gate() -> None:
    hc = json.loads((N06_DIR / "HOST_CHECK.json").read_text(encoding="utf-8"))
    assert hc["dedicated_predicate"] == "loadavg_1m < 1.0 and loadavg_5m < 1.0 and competing_gpu_apps == 0"
    if not hc["host_dedicated"]:
        assert hc["host_class"] == "shared_host"
        dg = json.loads((N06_DIR / "COST_DIAGNOSTIC_CONTENDED.json").read_text(encoding="utf-8"))
        assert dg["host_dedicated"] is False
        assert dg["official_cost_calibration_valid"] is False
        assert dg["routing_policy_frozen"] is False
        assert "host_check_end" in dg and "host_check_end" not in dg["host_check_start"]
        assert dg["disjointness"]["sha_overlap_count"] == 0
        assert dg["disjointness"]["v10p_warm_timings_read"] is False
        assert dg["disjointness"]["bdf2_jfnk_cost_substituted"] is False
        assert len(dg["cells"]) == 12
        assert not (N06_DIR / "COST.json").exists()
        assert not (N06_DIR / "POLICY.json").exists()
    else:
        cost = json.loads((N06_DIR / "COST.json").read_text(encoding="utf-8"))
        assert cost["disjointness"]["sha_overlap_count"] == 0


def test_n06_cold_init_profile_schema_and_primary_context_dominance() -> None:
    prof_path = N06_DIR / "COLD_INIT_PROFILE.json"
    prof = json.loads(prof_path.read_text(encoding="utf-8"))
    assert prof["plan_id"] == "MOSAIC-V10Q-QUALIFICATION-20261226"
    assert prof["node_id"] == "M10Q-N06"
    assert prof["diagnostic_only"] is True
    assert prof["official_cost_calibration_valid"] is False
    assert prof["routing_policy_frozen"] is False
    assert prof["host_check_start"]["competing_gpu_app_count"] == 0
    assert prof["host_check_end"]["competing_gpu_app_count"] == 0
    for key in ("rodas5p_1024", "erk2d_1024"):
        entry = prof["fast_cuda_companion_cold_vs_warm"][key]
        assert entry["summary_ms"]["second_workspace_create_ms"]["median"] < 5.0
        assert entry["primary_context_share_of_first_create"] > 0.90
    for mode in ("EAGER", "LAZY"):
        entry = prof["module_loading_mode_comparison"][mode]
        assert entry["primary_context_share_of_first_create"] > 0.90
