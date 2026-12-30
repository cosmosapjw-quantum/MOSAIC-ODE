"""Unit tests for MOSAIC-SHARED-20261230 S10 candidate scientific release validator."""

from __future__ import annotations

import copy

import pytest

from tools import validate_mosaic_shared as vms


def _mk_fixture():
    nodes = vms.graph_check(vms.read("docs/ssot/mosaic-shared-20261230/DAG.json"))
    shas = {f"S{i:02d}": f"{i:064x}" for i in range(1, 10)}
    state = {
        "plan_id": vms.PLAN,
        "dag_status": "CLOSED",
        "decision": "HOLD",
        "ready_nodes": [],
        "nodes": {
            **{f"S{i:02d}": {"execution_state": "completed", "outcome": "achieved"} for i in range(1, 6)},
            "S06": {"execution_state": "completed", "outcome": "refuted_within_scope"},
            "S07": {"execution_state": "blocked", "outcome": None, "reason": "S06 0/12 admissible"},
            "S08": {"execution_state": "completed", "outcome": "achieved"},
            "S09": {"execution_state": "blocked", "outcome": None, "reason": "S06 0/12 admissible"},
            "S10": {"execution_state": "completed", "outcome": "refuted_within_scope"},
        },
    }
    upstream = {}
    for i in range(1, 10):
        k = f"S{i:02d}"
        r = state["nodes"][k]
        upstream[k] = {
            "execution_state": r["execution_state"],
            "outcome": r["outcome"],
            "output_sha256": shas[k] if r["execution_state"] == "completed" else None,
            "reason": r.get("reason"),
        }
    pkg = {
        "wheel_ok": True,
        "sdist_ok": True,
        "origin_relocation_ok": True,
        "missing_fallback_ok": True,
        "rollback_ok": True,
    }
    output = {
        "plan_id": vms.PLAN,
        "node_id": "S10",
        "decision": "HOLD",
        "false_acceptances": 0,
        "upstream_nodes": upstream,
        "first_failing_node_or_input": "S06: cal-0..3 cold CUDA primary context init >> 0.8*C_lo",
        "responsible_path": "cuda/device_trajectory_kernels.cu, benchmarks/cohort_cowork_v10p.cpp",
        "resume_conditions": ["Reduce cold init or target larger single-IVP domain where I+G+D <= 0.8*C_lo"],
        "rejected_claims": ["Cold single-IVP speedup on 12-cell grid"],
        "supported_scope_table": {"cpu_core": "verified_S01_S04_S08", "gpu_device_only": "verified_S05"},
        "package_verification": pkg,
        "residual_risks": ["36/72 external cells unavailable", "Natural overlap handoff unachieved on cal grids"],
    }
    loader = lambda k: {"output_sha256": shas[k]}
    return nodes, state, output, state["nodes"]["S10"], loader


def test_hold_closeout_accepted() -> None:
    nodes, state, output, row, loader = _mk_fixture()
    vms.validate_s10_release_decision(nodes, state, output, row, closeout_loader=loader)


def test_production_release_blocked_with_upstream_refuted_or_blocked() -> None:
    nodes, state, output, row, loader = _mk_fixture()
    st = copy.deepcopy(state)
    out = copy.deepcopy(output)
    st["decision"] = "PRODUCTION_RELEASE"
    out["decision"] = "PRODUCTION_RELEASE"
    out["cold_confirmation_verified"] = True
    with pytest.raises(ValueError, match="PRODUCTION_RELEASE requires"):
        vms.validate_s10_release_decision(nodes, st, out, st["nodes"]["S10"], closeout_loader=loader)


def test_scoped_rc_blocked_without_contract_or_rollback() -> None:
    nodes, state, output, row, loader = _mk_fixture()
    out = copy.deepcopy(output)
    out["decision"] = "SCOPED_RC"
    with pytest.raises(ValueError, match="SCOPED_RC requires"):
        vms.validate_s10_release_decision(nodes, state, out, row, closeout_loader=loader)
    out["scoped_contract"] = {"scope": "cpu_only"}
    out["package_verification"]["rollback_ok"] = False
    with pytest.raises(ValueError, match="SCOPED_RC requires"):
        vms.validate_s10_release_decision(nodes, state, out, row, closeout_loader=loader)


def test_mismatched_upstream_sha_and_missing_hold_fields_rejected() -> None:
    nodes, state, output, row, loader = _mk_fixture()
    out_sha = copy.deepcopy(output)
    out_sha["upstream_nodes"]["S04"]["output_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="upstream sha mismatch"):
        vms.validate_s10_release_decision(nodes, state, out_sha, row, closeout_loader=loader)
    out_miss = copy.deepcopy(output)
    out_miss["residual_risks"] = []
    with pytest.raises(ValueError, match="missing residual_risks"):
        vms.validate_s10_release_decision(nodes, state, out_miss, row, closeout_loader=loader)
