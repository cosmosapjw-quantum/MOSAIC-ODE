"""M10Q-N09 campaign runner readiness and adversarial evidence-join tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.qualification import CELLS
from benchmarks.run_v10q_campaign import join_and_assess_v10q_campaign

ROOT = Path(__file__).resolve().parents[1]
N09_DIR = ROOT / "research/mosaic_v10q_qualification/N09"


def _make_synthetic_campaign() -> tuple[list[dict], list[dict], dict]:
    policy = {
        "schema_version": 1,
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "admissible_cells": ["cal-3:1e-04"],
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


def test_n09_readiness_artifact_keeps_zero_cold_runs() -> None:
    path = N09_DIR / "CAMPAIGN_READINESS.json"
    if not path.is_file():
        pytest.skip("N09 readiness not written yet")
    rep = json.loads(path.read_text(encoding="utf-8"))
    assert rep["runner_ready_for_dedicated_host"] is False
    assert rep["join_gate_ready_for_dedicated_host"] is True
    assert rep["live_launcher_implemented"] is False
    assert rep["eligible_to_launch_360_cold"] is False
    assert rep["cold_360_processes_executed"] == 0
    assert rep["warm_180_pairs_executed"] == 0
    assert not (N09_DIR / "CAMPAIGN.json").exists()