"""M10Q-N06 disjoint calibration, overlap-cowork handoff continuity, and host-gate tests."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N06_DIR = ROOT / "research/mosaic_v10q_qualification/N06"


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


def test_n06_disjoint_refs_and_honest_host_gate() -> None:
    hc = json.loads((N06_DIR / "HOST_CHECK.json").read_text(encoding="utf-8"))
    assert hc["dedicated_predicate"] == "loadavg_1m < 1.0 and loadavg_5m < 1.0 and competing_gpu_apps == 0"
    if not hc["host_dedicated"]:
        assert hc["host_class"] == "shared_host"
        dg = json.loads((N06_DIR / "COST_DIAGNOSTIC_CONTENDED.json").read_text(encoding="utf-8"))
        assert dg["host_dedicated"] is False
        assert dg["official_cost_calibration_valid"] is False
        assert dg["routing_policy_frozen"] is False
        assert dg["disjointness"]["sha_overlap_count"] == 0
        assert dg["disjointness"]["v10p_warm_timings_read"] is False
        assert dg["disjointness"]["bdf2_jfnk_cost_substituted"] is False
        assert len(dg["cells"]) == 12
        assert not (N06_DIR / "COST.json").exists()
        assert not (N06_DIR / "POLICY.json").exists()
    else:
        cost = json.loads((N06_DIR / "COST.json").read_text(encoding="utf-8"))
        assert cost["disjointness"]["sha_overlap_count"] == 0
