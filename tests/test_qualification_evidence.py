"""Negative controls for the release boundary. All timings here are synthetic."""
import json

import pytest

from benchmarks import run_v10p_qualification as campaign
from benchmarks.qualification import CELLS, assess


def fixtures():
    policy = campaign.verify_frozen_policy(campaign.DEFAULT_POLICY, campaign.DEFAULT_N01_POLICY)
    def phase_rows(phase):
        rows = []
        for i, cell in enumerate(CELLS):
            spec = policy["arm_a_routes"][f"{i//3}:{cell[2]:.0e}"]
            for block in range(15):
                r = dict(phase=phase + "_single_ivp", host="dedicated_host", cell=list(cell),
                         block=block, order="BA" if block % 2 else "AB", warmups=3,
                         workspace_pointer_stable=True, policy_sha256=policy["policy_sha256"],
                         route=spec["route"], rtol=spec["rtol"], atol=spec["atol"],
                         disagreement=dict(l2=0., wrms=0.))
                for key in "AB":
                    gpu = key == "B"
                    r[key] = dict(
                        seconds=1. if gpu else 2., process=f"{phase}-{key}-{i}-{block}",
                        complete=True, success=True, status=0, outputs=101, empty_cache=True,
                        initialization_included=True, synchronized=True, gpu=gpu,
                        l2=cell[2]/2, wrms=cell[2]/2, route=spec["route"],
                        counters=dict(accepted_steps=10, cuda_kernel_launches=int(gpu)),
                        launch_count=int(gpu), companion_loaded=gpu, false_acceptances=0,
                        audited_accept_count=10, audit_kind="independent_fp64_replay",
                    )
                rows.append(r)
        return rows
    return phase_rows("cold"), phase_rows("warm"), policy


def test_invalid_gpu_marker_is_not_a_measurement():
    _, warm, _ = fixtures()
    warm[0]["B"]["gpu"] = "false"
    s = campaign.paired_bootstrap_summary(warm, expected_cells=CELLS,
        required_phase="warm_single_ivp", allow_shared=True)
    assert s["failures"] and not s["passed_error_matched_criteria"]


def test_clean_timing_is_not_an_acceptance_audit():
    cold, warm, policy = fixtures()
    # Positive control for the evidence check, independent of GPU cost feasibility.
    assert not campaign.evidence_failures(cold, warm, policy)
    cold[0]["B"]["false_acceptances"] = 1
    assert assess(cold)["passed"]  # assess intentionally measures timing only
    assert campaign.evidence_failures(cold, warm, policy)
    assert campaign.audited_total(cold) == 1


@pytest.mark.parametrize("phase,arm,key,value", [
    (0, "A", "false_acceptances", None), (1, "B", "false_acceptances", False),
    (0, "B", "false_acceptances", -1), (1, "A", "false_acceptances", 1),
    (0, "A", "audited_accept_count", 9), (1, "B", "audited_accept_count", 10.),
    (1, "B", "audit_kind", "self_report"), (0, "B", "launch_count", 0),
    (1, "B", "gpu", "true"), (0, "A", "gpu", True), (0, "B", "route", "another"),
    (0, "A", "success", False), (1, "A", "status", False),
    (1, "A", "status", 3), (1, "B", "complete", 1), (1, "B", "wrms", float("nan")),
])
def test_broken_arm_is_ineligible(phase, arm, key, value):
    cold, warm, policy = fixtures()
    (cold, warm)[phase][-1][arm][key] = value
    assert campaign.evidence_failures(cold, warm, policy)


def test_missing_duplicate_mixed_and_unaudited():
    cold, warm, policy = fixtures()
    for bad in [warm[:-1], warm + warm[:1], warm[1:] + warm[1:2]]:
        assert campaign.evidence_failures(cold, bad, policy)
    for key, value in [("policy_sha256", "99"*32), ("warmups", 2), ("rtol", 1.0)]:
        assert campaign.evidence_failures(cold, [dict(warm[0], **{key:value})]+warm[1:], policy)
    del cold[7]["B"]["false_acceptances"]
    assert campaign.audited_total(cold) is None
    assert campaign.evidence_failures(cold, warm, policy)


def test_frozen_gate_and_tie():
    cold, warm, policy = fixtures()
    costs = campaign.admission_table(policy)
    assert len(costs) == 12
    assert all(row["budget_ns"] < 0 and not row["admissible"] for row in costs)
    assert all(row["cpu_ns"] * .8 < row["init_ns"] for row in costs)
    assert campaign.cost_margin_ns(100, 70, 10) == 0.
    assert campaign.cost_margin_ns(100, 70, 11) < 0.
    for bad in [-1., float("nan"), float("inf"), True]:
        with pytest.raises(ValueError):
            campaign.cost_margin_ns(100, 70, bad)
    # Even an otherwise perfect synthetic timing table contradicts this policy.
    assert campaign.qualify(cold, warm, policy)["decision"] == "HOLD"


def test_recorded_data_are_diagnostic_only():
    policy = campaign.verify_frozen_policy(campaign.DEFAULT_POLICY, campaign.DEFAULT_N01_POLICY)
    def read(phase):
        return [json.loads(s) for s in (campaign.DEFAULT_OUT_DIR / (phase + "_pairs.jsonl")).read_text().splitlines()]
    cold, warm = read("cold"), read("warm")
    report = campaign.qualify(cold, warm, policy)
    assert report["decision"] == "HOLD"
    assert report["cold_official_valid"] == 0
    assert report["unaudited_arms"] == 720
    assert report["cost_admissible_cells"] == 0
    assert campaign.audited_total(cold) is None
    assert campaign.audited_total(warm) is None
