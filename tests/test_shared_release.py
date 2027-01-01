"""S10 declaration consistency. Synthetic inputs never authorize a release."""

from __future__ import annotations

import unittest
from unittest.mock import patch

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
        "cold_confirmation_processes_launched": 0,
        "cold_confirmation_verified": False,
        "historical_missing_raw_ledger_rows": 29900,
        "historical_missing_false_acceptances": None,
        "upstream_nodes": upstream,
        "first_failing_node_or_input": "S06: cal-0..3 cold CUDA primary context init >> 0.8*C_lo",
        "responsible_path": "cuda/device_trajectory_kernels.cu, benchmarks/cohort_cowork_v10p.cpp",
        "resume_conditions": ["Reduce cold init or target larger single-IVP domain where I+G+D <= 0.8*C_lo"],
        "rejected_claims": ["Cold single-IVP speedup on 12-cell grid"],
        "supported_scope_table": {"cpu_core": "verified_S01_S04_S08", "gpu_device_only": "verified_S05"},
        "package_verification": pkg,
        "residual_risks": ["36/72 external cells unavailable", "Natural overlap handoff unachieved on cal grids"],
    }

    def loader(k):
        return {"id": k, "output_sha256": shas[k], "outcome": state["nodes"][k]["outcome"]}

    return nodes, state, output, state["nodes"]["S10"], loader


def _candidate(decision="PRODUCTION_RELEASE", scope="cpu_only"):
    nodes, state, output, row, loader = _mk_fixture()
    state["decision"] = output["decision"] = decision
    upstream = output["upstream_nodes"]
    for field in ("first_failing_node_or_input", "responsible_path", "resume_conditions",
                  "rejected_claims", "supported_scope_table", "residual_risks"):
        output.pop(field)
    if decision == "SCOPED_RC":
        row["outcome"] = "qualified_limited"
        output["scoped_contract"] = {"scope": scope, "limits": "ODE only, no performance claim",
                                     "cold_speedup_claim": False}
        output["cold_confirmation_verified"] = False
        required = ["S01", "S03", "S04"]
        if scope == "gpu_device_only":
            required.append("S05")
    else:
        row["outcome"] = "achieved"
        for k in ("S06", "S07", "S09"):
            state["nodes"][k] = {"execution_state": "completed", "outcome": "achieved"}
            upstream[k] = dict(state["nodes"][k], output_sha256=loader(k)["output_sha256"])
        required = list(upstream)
        output["cold_confirmation_verified"] = True
        output["cold_confirmation_processes_launched"] = 360
        output["confirmation"] = {
            "campaign_sha256": upstream["S09"]["output_sha256"],
            "clock_sha256": upstream["S02"]["output_sha256"],
            "cold_pairs": 180, "warm_pairs": 180, "cold_gpu_pairs": 1, "warm_gpu_pairs": 180,
            "clock_log_bound": 0.01, "cold_log_lcb": 0.02, "time_band_log_q025": 0.013,
            "ab_log_gain": 0.052, "ba_log_gain": 0.037,
            "model_log_gains": {"brusselator": 0, "gray_scott": 0.09, "allen_cahn": 0.09},
        }
    identity = dict(candidate_sha256="a" * 64, wheel_sha256="b" * 64, sdist_sha256="c" * 64)
    output["package_verification"].update(identity, receipt_sha256="d" * 64,
                                          s01_rollback_wheel_sha256="e" * 64)
    output["independent_replay"] = dict(
        identity, receipt_sha256="f" * 64, package_receipt_sha256="d" * 64,
        outputs={k: upstream[k]["output_sha256"] for k in required},
        accepted_steps=1000, audited_steps=1000, false_acceptances=0,
    )
    return nodes, state, output, row, loader


class TestSharedRelease(unittest.TestCase):
    def test_hold_and_synthetic_candidates(self):
        vms.validate_s10_release_decision(*_mk_fixture())
        for args in (("SCOPED_RC", "cpu_only"), ("SCOPED_RC", "gpu_device_only"),
                     ("PRODUCTION_RELEASE",)):
            with self.subTest(args=args):
                nodes, state, output, row, loader = _candidate(*args)
                vms.validate_s10_release_decision(nodes, state, output, row, loader)
                with self.assertRaisesRegex(ValueError, "no promotion"):
                    vms.state_check(nodes, state)

    def test_original_rc_mislabel_and_state_drift(self):
        fixture = _mk_fixture()
        fixture[2].update(decision="SCOPED_RC", scoped_contract={"x": 1})
        with self.assertRaisesRegex(ValueError, "matching state"):
            vms.validate_s10_release_decision(*fixture)
        for decision in ("SCOPED_RC", "PRODUCTION_RELEASE"):
            nodes, state, output, row, loader = _candidate(decision)
            with self.assertRaisesRegex(ValueError, "state/row drift"):
                vms.validate_s10_release_decision(nodes, state, output, dict(row, outcome=None), loader)
            row.update(outcome="refuted_within_scope")
            with self.assertRaisesRegex(ValueError, "matching state"):
                vms.validate_s10_release_decision(nodes, state, output, row, loader)

    def test_scope_prerequisites(self):
        for decision, k in (("PRODUCTION_RELEASE", "S06"), ("SCOPED_RC", "S04")):
            fixture = _candidate(decision)
            fixture[1]["nodes"][k]["outcome"] = "refuted_within_scope"
            fixture[2]["upstream_nodes"][k]["outcome"] = "refuted_within_scope"
            with self.assertRaisesRegex(ValueError, "scope prerequisites"):
                vms.validate_s10_release_decision(*fixture)

    def test_rc_limits_and_rollback(self):
        for field, value in (("scope", "anything"), ("scope", []), ("limits", " "),
                             ("cold_speedup_claim", True), ("cold_speedup_claim", 0)):
            with self.subTest(field=field, value=value):
                fixture = _candidate("SCOPED_RC")
                fixture[2]["scoped_contract"][field] = value
                with self.assertRaisesRegex(ValueError, "limited scope"):
                    vms.validate_s10_release_decision(*fixture)
        for value in (None, {"x": 1}):
            fixture = _candidate("SCOPED_RC")
            fixture[2]["scoped_contract"] = value
            with self.assertRaisesRegex(ValueError, "limited scope"):
                vms.validate_s10_release_decision(*fixture)
        fixture = _candidate("SCOPED_RC")
        fixture[2]["package_verification"]["rollback_ok"] = False
        with self.assertRaisesRegex(ValueError, "package identities"):
            vms.validate_s10_release_decision(*fixture)

    def test_failed_s06_cannot_launch_or_confirm(self):
        for decision in ("HOLD", "SCOPED_RC"):
            for field, value in (
                ("cold_confirmation_processes_launched", 360),
                ("cold_confirmation_processes_launched", False),
                ("cold_confirmation_processes_launched", None),
                ("cold_confirmation_verified", True), ("confirmation", {}),
            ):
                with self.subTest(decision=decision, field=field, value=value):
                    fixture = _mk_fixture() if decision == "HOLD" else _candidate(decision)
                    fixture[2][field] = value
                    with self.assertRaisesRegex(ValueError, "S09 stop rule"):
                        vms.validate_s10_release_decision(*fixture)

    def test_package_receipt_cannot_attest_its_own_replay(self):
        for decision in ("SCOPED_RC", "PRODUCTION_RELEASE"):
            fixture = _candidate(decision)
            out = fixture[2]
            out["independent_replay"]["receipt_sha256"] = out["package_verification"]["receipt_sha256"]
            with self.assertRaisesRegex(ValueError, "independent replay"):
                vms.validate_s10_release_decision(*fixture)

    def test_flags_only_and_replay_drift(self):
        for decision in ("PRODUCTION_RELEASE", "SCOPED_RC"):
            fixture = _candidate(decision)
            fixture[2]["package_verification"] = _mk_fixture()[2]["package_verification"]
            fixture[2].pop("independent_replay")
            with self.assertRaisesRegex(ValueError, "package identities"):
                vms.validate_s10_release_decision(*fixture)
        for section, field, value in (
            (None, "false_acceptances", False), ("package_verification", "wheel_ok", 1),
            ("package_verification", "wheel_sha256", "g" * 64),
            ("independent_replay", "candidate_sha256", "e" * 64),
            ("independent_replay", "package_receipt_sha256", "e" * 64),
            ("independent_replay", "outputs", {}), ("independent_replay", "audited_steps", 999),
            ("independent_replay", "false_acceptances", 0.0),
        ):
            with self.subTest(section=section, field=field):
                fixture = _candidate()
                out = fixture[2]
                (out if section is None else out[section])[field] = value
                with self.assertRaises(ValueError):
                    vms.validate_s10_release_decision(*fixture)

    def test_confirmation_boundaries(self):
        for field, value in (
            ("cold_pairs", 180.0), ("warm_pairs", 179), ("warm_gpu_pairs", 179),
            ("cold_gpu_pairs", True), ("cold_gpu_pairs", 0), ("cold_gpu_pairs", 181),
            ("campaign_sha256", "0" * 64), ("clock_sha256", None),
            ("cold_log_lcb", 0.01), ("clock_log_bound", -0.01),
            ("time_band_log_q025", 0), ("ab_log_gain", float("nan")),
            ("ba_log_gain", float("inf")), ("cold_log_lcb", True),
            ("model_log_gains", {"brusselator": -0.001, "gray_scott": 1, "allen_cahn": 1}),
        ):
            with self.subTest(field=field, value=value):
                fixture = _candidate()
                fixture[2]["confirmation"][field] = value
                with self.assertRaises(ValueError):
                    vms.validate_s10_release_decision(*fixture)
        fixture = _candidate()
        fixture[2].pop("confirmation")
        with self.assertRaisesRegex(ValueError, "confirmation binding"):
            vms.validate_s10_release_decision(*fixture)

    def test_same_pairs_imply_same_log_mean(self):
        for model_gain in (0, 0.0445):
            fixture = _candidate()
            summary = fixture[2]["confirmation"]
            # Equal order weighting gives .0445 but the exact 8:7 mean is .045.
            summary["model_log_gains"] = dict.fromkeys(summary["model_log_gains"], model_gain)
            with self.assertRaisesRegex(ValueError, "model and order means"):
                vms.validate_s10_release_decision(*fixture)

    def test_stale_receipt_and_missing_hold_fields(self):
        for node, field, value in (("S04", "output_sha256", "0" * 64),
                                   ("S09", "reason", "different"),
                                   ("S09", "output_sha256", "f" * 64)):
            fixture = _mk_fixture()
            fixture[2]["upstream_nodes"][node][field] = value
            with self.assertRaises(ValueError):
                vms.validate_s10_release_decision(*fixture)
        for value in ([], True, [" "]):
            fixture = _mk_fixture()
            fixture[2]["residual_risks"] = value
            with self.assertRaisesRegex(ValueError, "missing residual_risks"):
                vms.validate_s10_release_decision(*fixture)

    def test_unknown_does_not_mean_zero(self):
        for field, value in (("historical_missing_false_acceptances", 0),
                             ("historical_missing_raw_ledger_rows", True),
                             ("false_acceptances", False)):
            fixture = _mk_fixture()
            fixture[2][field] = value
            with self.assertRaises(ValueError):
                vms.validate_s10_release_decision(*fixture)

    def test_negative_self_test_changes_even_production(self):
        graph = vms.read(vms.read(vms.POINTER)["graph"])
        state = _candidate()[1]
        with patch.object(vms, "state_check", side_effect=ValueError) as check:
            vms.negative_tests(graph, state)
        self.assertIn("INVALID", [call.args[1]["decision"] for call in check.call_args_list])
