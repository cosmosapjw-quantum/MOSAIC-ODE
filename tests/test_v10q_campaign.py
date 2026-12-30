"""M10Q-N09 campaign runner readiness and adversarial evidence-join tests."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.qualification import CELLS
from benchmarks import run_v10q_campaign as campaign
from benchmarks.run_v10q_campaign import (
    COHORT_BIN,
    CUDA_LIB,
    _execute_timed_arm_and_audit,
    check_campaign_readiness,
    join_and_assess_v10q_campaign,
)

ROOT = Path(__file__).resolve().parents[1]
N09_DIR = ROOT / "research/mosaic_v10q_qualification/N09"


def _make_synthetic_campaign() -> tuple[list[dict], list[dict], dict]:
    policy = {
        "schema_version": 1,
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N07",
        "host_class": "dedicated_host",
        "factorial_arms_verified": 16, "factorial_runs_completed": 80,
        "total_false_acceptances": 0, "unauthorized_derivative_calls": 0,
        "bootstrap_seed": 20261214, "bootstrap_draws": 10000,
        "cost_envelope_margin": 0.8,
        "cost_json_sha256": "a" * 64,
        "admissible_cells": [f"cal-{i // 3}:{t:.0e}" for i, (_, _, t) in enumerate(CELLS)],
        "abstaining_cells": [],
        "cell_routes": {
            f"{i // 3}:{t:.0e}": {
                "cal_cell_id": f"cal-{i // 3}:{t:.0e}", "case_id": i // 3,
                "route": "RODAS5P_BANDED" if i // 3 < 2 else "TSIT5_DENSE",
                "rtol": t, "atol": t / 100, "admissible": True,
                "preferred_cold_mode": "serial-gpu",
            } for i, (_, _, t) in enumerate(CELLS)
        },
    }
    policy["policy_sha256"] = canonical_policy_sha256(policy)
    psha = policy["policy_sha256"]
    sha = "a" * 64
    cold_rows = []
    warm_rows = []
    for c_idx, cell in enumerate(CELLS):
        tau = cell[2]
        for b in range(15):
            order = "AB" if b % 2 == 0 else "BA"
            def _arm(phase: str, name: str, sec: float, gpu: bool) -> dict:
                return {
                    "seconds": sec,
                    "case_id": c_idx // 3,
                    "is_cal_case": False,
                    "route": "RODAS5P_BANDED" if c_idx // 3 < 2 else "TSIT5_DENSE",
                    "rtol": tau, "atol": tau / 100,
                    "cold_mode": "serial-gpu" if phase == "cold" and name == "B" else "gate",
                    "replay_passed": True, "step_id_set_exact_match": True,
                    "step_id_order_exact_match": True,
                    "record_count": 50,
                    "replay_id": f"{phase}-{c_idx}-{b}-{name}-replay",
                    "outputs": 101,
                    "complete": True,
                    "empty_cache": True,
                    "initialization_included": True,
                    "synchronized": True,
                    "process": f"{phase}-{c_idx}-{b}-{name}",
                    "gpu": gpu,
                    "l2": tau * 0.4,
                    "wrms": tau * 0.4,
                    "audit_kind": "independent_fp64_replay",
                    "counters": {"accepted_steps": 50},
                    "audited_accept_count": 50,
                    "false_acceptances": 0,
                    "plain_traj_sha256": sha,
                    "audit_traj_sha256": sha,
                }
            cold_rows.append({
                "cell": list(cell),
                "block": b,
                "order": order,
                "phase": "cold_single_ivp",
                "host": "dedicated_host",
                "policy_sha256": psha,
                "disagreement": {"l2": 0.0, "wrms": 0.0},
                "A": _arm("cold", "A", 2.0, False),
                "B": _arm("cold", "B", 1.0, True),
            })
            warm_rows.append({
                "cell": list(cell),
                "block": b,
                "order": order,
                "host": "dedicated_host",
                "warmups": 3,
                "policy_sha256": psha,
                "disagreement": {"l2": 0.0, "wrms": 0.0},
                "A": _arm("warm", "A", 2.0, False),
                "B": _arm("warm", "B", 1.0, True),
            })
    return cold_rows, warm_rows, policy


def test_n09_join_accepts_valid_campaign_and_rejects_r7_counterexamples() -> None:
    cold, warm, policy = _make_synthetic_campaign()
    h_ok = {"host_dedicated": True}
    res = join_and_assess_v10q_campaign(cold, warm, policy, host_start=h_ok, host_end=h_ok)
    assert res["passed"] is True
    assert res["failures"] == []

    for field, value in (
        ("cold_mode", "cpu-abstain"), ("route", "TSIT5_DENSE"), ("case_id", 1),
        ("is_cal_case", True), ("rtol", 0.1), ("replay_passed", False),
        ("step_id_set_exact_match", False), ("step_id_order_exact_match", False),
        ("record_count", 51), ("replay_id", warm[0]["B"]["replay_id"]),
    ):
        bad = copy.deepcopy(cold)
        bad[0]["B"][field] = value
        assert not join_and_assess_v10q_campaign(bad, warm, policy, host_start=h_ok, host_end=h_ok)["passed"], field
    bad = copy.deepcopy(warm)
    bad[0]["B"]["plain_traj_sha256"] = bad[0]["B"]["audit_traj_sha256"] = "z" * 64
    assert not join_and_assess_v10q_campaign(cold, bad, policy, host_start=h_ok, host_end=h_ok)["passed"]
    invalid = copy.deepcopy(policy)
    invalid["admissible_cells"] = ["absent-route"]
    invalid["policy_sha256"] = canonical_policy_sha256(invalid)
    c2, w2 = copy.deepcopy((cold, warm))
    for row in c2 + w2:
        row["policy_sha256"] = invalid["policy_sha256"]
    assert not join_and_assess_v10q_campaign(c2, w2, invalid, host_start=h_ok, host_end=h_ok)["passed"]

    # 1. Single false acceptance (passes raw timing assess(), MUST fail Q join!)
    c_fa = copy.deepcopy(cold)
    c_fa[0]["B"]["false_acceptances"] = 1
    assert join_and_assess_v10q_campaign(c_fa, warm, policy, host_start=h_ok, host_end=h_ok)["passed"] is False

    # 2. Unmeasured false_acceptances=None
    c_none = copy.deepcopy(cold)
    c_none[0]["A"]["false_acceptances"] = None
    assert join_and_assess_v10q_campaign(c_none, warm, policy, host_start=h_ok, host_end=h_ok)["passed"] is False

    # 3. plain-vs-audit traj_sha256 mismatch
    c_sha = copy.deepcopy(cold)
    c_sha[0]["B"]["audit_traj_sha256"] = "b" * 64
    assert join_and_assess_v10q_campaign(c_sha, warm, policy, host_start=h_ok, host_end=h_ok)["passed"] is False

    # 4. shared_host post-campaign
    assert join_and_assess_v10q_campaign(cold, warm, policy, host_start=h_ok, host_end={"host_dedicated": False})["passed"] is False

    # 5. cold B gpu_pairs == 0
    c_nogpu = copy.deepcopy(cold)
    for row in c_nogpu:
        row["B"]["gpu"] = False
    assert join_and_assess_v10q_campaign(c_nogpu, warm, policy, host_start=h_ok, host_end=h_ok)["passed"] is False

    # 6. warm B gpu < 180
    w_nogpu = copy.deepcopy(warm)
    w_nogpu[0]["B"]["gpu"] = False
    assert join_and_assess_v10q_campaign(cold, w_nogpu, policy, host_start=h_ok, host_end=h_ok)["passed"] is False

    # 7. corrupted policy_sha256
    p_bad = copy.deepcopy(policy)
    p_bad["admissible_cells"] = ["cal-0:1e-04"]
    assert join_and_assess_v10q_campaign(cold, warm, p_bad, host_start=h_ok, host_end=h_ok)["passed"] is False

    # 8. bool/out-of-range block, wrong order, non-dedicated warm host, unmatched warm error
    w_bool = copy.deepcopy(warm)
    w_bool[0]["block"] = True
    assert join_and_assess_v10q_campaign(cold, w_bool, policy, host_start=h_ok, host_end=h_ok)["passed"] is False

    w_ord = copy.deepcopy(warm)
    w_ord[0]["order"] = "BA"
    assert join_and_assess_v10q_campaign(cold, w_ord, policy, host_start=h_ok, host_end=h_ok)["passed"] is False

    w_host = copy.deepcopy(warm)
    w_host[0]["host"] = "shared_host"
    assert join_and_assess_v10q_campaign(cold, w_host, policy, host_start=h_ok, host_end=h_ok)["passed"] is False

    w_unmatch = copy.deepcopy(warm)
    w_unmatch[0]["B"]["l2"] = w_unmatch[0]["A"]["l2"] * 2.0
    assert join_and_assess_v10q_campaign(cold, w_unmatch, policy, host_start=h_ok, host_end=h_ok)["passed"] is False

    # 9. Pass 4 LOW-2 & LOW-3 strict type/null guards
    p_bool = {"schema_version": 1, "admissible_cells": True}
    p_bool["policy_sha256"] = canonical_policy_sha256(p_bool)
    assert join_and_assess_v10q_campaign(cold, warm, p_bool, host_start=h_ok, host_end=h_ok)["passed"] is False

    for mut_fn in (
        lambda w: w[0].__setitem__("warmups", 3.0),
        lambda w: w[0]["A"].__setitem__("outputs", 101.0),
        lambda w: w[0]["A"].__setitem__("gpu", True),
        lambda w: w[0].__setitem__("A", None),
        lambda w: w[0].__setitem__("cell", 123),
        lambda w: w.__setitem__(0, "not-a-dict"),
    ):
        w_bad = copy.deepcopy(warm)
        mut_fn(w_bad)
        assert join_and_assess_v10q_campaign(cold, w_bad, policy, host_start=h_ok, host_end=h_ok)["passed"] is False


def test_n09_readiness_handles_non_dict_and_bool_admissible_cells(tmp_path: Path) -> None:
    p_list = tmp_path / "list.json"
    p_list.write_text(json.dumps(["bad"]), encoding="utf-8")
    r_list = check_campaign_readiness(p_list)
    assert "invalid_N07_POLICY_not_dict" in r_list["blockers"]
    assert r_list["eligible_to_launch_360_cold"] is False

    p_bool_obj = {"schema_version": 1, "admissible_cells": True}
    p_bool_obj["policy_sha256"] = canonical_policy_sha256(p_bool_obj)
    p_bool = tmp_path / "bool.json"
    p_bool.write_text(json.dumps(p_bool_obj), encoding="utf-8")
    r_bool = check_campaign_readiness(p_bool)
    assert "invalid_admissible_cells_type" in r_bool["blockers"]
    assert r_bool["policy_admissible_cell_count"] == 0
    assert r_bool["eligible_to_launch_360_cold"] is False


def test_n09_cal_only_execute_timed_arm_and_audit_smoke() -> None:
    if not COHORT_BIN.is_file() or not CUDA_LIB.is_file():
        pytest.skip("cohort binary or CUDA companion lib unavailable")
    ref = np.load(ROOT / "build-verify/references-v10r-cal/cal-0-Radau.npy", allow_pickle=False)
    cache: dict = {}
    arm_a = _execute_timed_arm_and_audit(
        binary=COHORT_BIN,
        cuda_lib=CUDA_LIB,
        phase="cold",
        arm="A",
        case_id=0,
        is_cal_case=True,
        route="RODAS5P_BANDED",
        rtol=1e-4,
        atol=1e-6,
        ref=ref,
        replay_cache=cache,
    )
    arm_b = _execute_timed_arm_and_audit(
        binary=COHORT_BIN,
        cuda_lib=CUDA_LIB,
        phase="cold",
        arm="B",
        case_id=0,
        is_cal_case=True,
        route="RODAS5P_BANDED",
        rtol=1e-4,
        atol=1e-6,
        cold_mode="serial-gpu",
        ref=ref,
        replay_cache=cache,
    )
    for rec in (arm_a, arm_b):
        assert rec["complete"] is True and rec["outputs"] == 101
        assert rec["empty_cache"] is True
        assert rec["audit_kind"] == "independent_fp64_replay"
        assert rec["audited_accept_count"] == rec["counters"]["accepted_steps"] > 0
        assert type(rec["false_acceptances"]) is int and rec["false_acceptances"] == 0
        assert len(rec["plain_traj_sha256"]) == 64
        assert rec["plain_traj_sha256"] == rec["audit_traj_sha256"]
    assert arm_a["gpu"] is False
    assert arm_b["gpu"] is True


def test_n09_readiness_artifact_keeps_zero_cold_runs() -> None:
    path = N09_DIR / "CAMPAIGN_READINESS.json"
    if not path.is_file():
        pytest.skip("N09 readiness not written yet")
    rep = json.loads(path.read_text(encoding="utf-8"))
    assert rep["runner_ready_for_dedicated_host"] is True
    assert rep["join_gate_ready_for_dedicated_host"] is True
    assert rep["live_launcher_implemented"] is True
    assert rep["eligible_to_launch_360_cold"] is False
    assert rep["cold_360_processes_executed"] == 0
    assert rep["warm_180_pairs_executed"] == 0
    assert not (N09_DIR / "CAMPAIGN.json").exists()


def test_n09_no_gpu_management_tool_is_explicit_blocker(tmp_path, monkeypatch):
    def unavailable():
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(campaign, "check_host", unavailable)
    status = check_campaign_readiness(tmp_path / "missing.json")
    assert not status["eligible_to_launch_360_cold"]
    assert status["host_check"]["host_dedicated"] is False
    assert "host_telemetry_unavailable" in status["blockers"]


def test_n09_plain_and_replay_digests_bind_output_bytes():
    traj = np.arange(202, dtype=float).reshape(101, 2)
    meta = dict(outputs=101, success=True, counters=dict(accepted_steps=13),
                traj_sha256=campaign.so.compute_traj_sha256(2, 101, 13, traj))
    assert campaign._checked_trajectory(meta, traj.tobytes(), 2)[1] == 13
    traj[-1, 1] += 1
    with pytest.raises(ValueError, match="trajectory"):
        campaign._checked_trajectory(meta, traj.tobytes(), 2)



def test_n09_rehashed_policy_cannot_override_n06_refutation(tmp_path, monkeypatch):
    _, _, policy = _make_synthetic_campaign()
    cost = ROOT / "research/mosaic_v10q_qualification/N06/COST.json"
    assert json.loads(cost.read_bytes())["admissible_cell_count"] == 0
    policy["cost_json_sha256"] = hashlib.sha256(cost.read_bytes()).hexdigest()
    policy["policy_sha256"] = canonical_policy_sha256(policy)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    monkeypatch.setattr(campaign, "check_host", lambda: {"host_dedicated": True})
    status = check_campaign_readiness(path)
    assert not status["eligible_to_launch_360_cold"]
    assert "missing_or_mismatched_cost_record" in status["blockers"]
    assert status["verified_policy_sha256"] is None

@pytest.mark.parametrize("key,bad", [("total_false_acceptances",1),
        ("unauthorized_derivative_calls",False), ("bootstrap_seed",1),
        ("factorial_arms_verified",0), ("factorial_runs_completed",0), ("bootstrap_draws",9999)])
def test_n09_resigned_negative_policy(key, bad):
    cold, warm, policy = _make_synthetic_campaign()
    policy[key] = bad
    policy["policy_sha256"] = canonical_policy_sha256(policy)
    for r in cold + warm:
        r["policy_sha256"] = policy["policy_sha256"]
    ok = {"host_dedicated": True}
    assert not join_and_assess_v10q_campaign(cold,warm,policy,host_start=ok,host_end=ok)["passed"]
