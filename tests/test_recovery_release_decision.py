"""Tests for P12 independent scientific release evaluator."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tools import evaluate_recovery_release as err

ROOT = Path(__file__).resolve().parents[1]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _canon_sha(obj: dict) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _copy_state_fixture(tmp: Path) -> tuple[Path, Path, Path]:
    plan_dst = tmp / "docs/ssot/production-recovery-20270101/DAG.json"
    plan_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "docs/ssot/production-recovery-20270101/DAG.json", plan_dst)
    graph = json.loads(plan_dst.read_text(encoding="utf-8"))

    rec_dir = tmp / "research/production_recovery_20270101"
    rec_dir.mkdir(parents=True, exist_ok=True)
    bin_sha = "a" * 64
    rows = {}
    for n in graph["nodes"]:
        nid = n["id"]
        if nid == "P12":
            rows[nid] = {"status": "running", "reason": None, "receipt_sha256": None}
            continue
        if nid in ("P09", "P10"):
            rows[nid] = {"status": "blocked", "reason": "Blocked by P08 refuted_within_scope", "receipt_sha256": None}
            continue
        status = "refuted_within_scope" if nid == "P08" else "achieved"
        out_path = tmp / n["output"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_obj: dict = {"id": nid, "status": status}
        if nid == "P03":
            out_obj.update({"total_false_acceptances": 0, "derivative_permission_violations": 0})
        elif nid == "P05":
            out_obj.update({"unverified_or_disclosed": ["racecheck timeout 300s"]})
        elif nid == "P06":
            out_obj.update({"binaries_sha256": {"build-verify/mosaic_cohort_cowork_v10p": bin_sha}})
        elif nid == "P08":
            out_obj.update({"confirmation_processes_launched": 0})
        elif nid == "P11":
            out_obj.update({"cpu_profile_verified": True, "automatic_rc": False})
        out_path.write_text(json.dumps(out_obj), encoding="utf-8")
        inputs = {"fixture": "1" * 64}
        for p in n["needs"]:
            inputs[p] = rows[p]["receipt_sha256"]
        if nid in ("P07", "P08"):
            inputs["build-verify/mosaic_cohort_cowork_v10p"] = bin_sha
        co = {
            "id": nid,
            "status": status,
            "source_commit": "2" * 40,
            "source_tree": "3" * 40,
            "output_sha256": _sha(out_path),
            "inputs": inputs,
            "commands": ["pytest"],
            "environment": {"python": "3.12"},
            "failures": [],
            "independent_review": "review.md",
        }
        co_path = out_path.with_name("NODE_CLOSEOUT.json")
        co_path.write_text(json.dumps(co), encoding="utf-8")
        rows[nid] = {"status": status, "reason": None, "receipt_sha256": _sha(co_path)}

    state = {"plan_id": graph["plan_id"], "decision": "HOLD", "nodes": rows}
    (rec_dir / "EXECUTION_STATE.json").write_text(json.dumps(state), encoding="utf-8")

    pkg_path = tmp / "package_manifest.json"
    pkg_obj = {
        "issuer": "mosaic-p11-packager",
        "candidate_sha256": "c" * 64,
        "wheel_sha256": "d" * 64,
        "sdist_sha256": "e" * 64,
        "s01_rollback_wheel_sha256": "9" * 64,
        "wheel_ok": True,
        "sdist_ok": True,
        "origin_relocation_ok": True,
        "missing_fallback_ok": True,
        "rollback_ok": True,
        "outputs": {"wheel": "d" * 64},
        "receipt_sha256": "5" * 64,
    }
    pkg_path.write_text(json.dumps(pkg_obj), encoding="utf-8")
    rep_path = tmp / "replay_receipt.json"
    rep_obj = {
        "issuer": "mosaic-p12-independent-auditor",
        "package_file_sha256": _sha(pkg_path),
        "package_receipt_sha256": "5" * 64,
        "candidate_sha256": "c" * 64,
        "wheel_sha256": "d" * 64,
        "sdist_sha256": "e" * 64,
        "s01_rollback_wheel_sha256": "9" * 64,
        "accepted_steps": 136,
        "audited_steps": 136,
        "false_acceptances": 0,
        "outputs": {"wheel": "d" * 64},
        "receipt_sha256": "6" * 64,
    }
    rep_path.write_text(json.dumps(rep_obj), encoding="utf-8")
    return tmp, pkg_path, rep_path


class TestEvaluateRecoveryRelease(unittest.TestCase):
    def test_valid_hold_with_scoped_cpu_rc_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, pkg, rep = _copy_state_fixture(Path(td))
            res = err.evaluate_release(tmp, package_manifest_path=pkg, replay_receipt_path=rep)
            self.assertTrue(res["passed"], res["errors"])
            self.assertEqual(res["decision"], "HOLD")
            self.assertFalse(res["release_authority"])
            self.assertFalse(res["launch_authority"])
            self.assertFalse(res["automatic_promotion"])
            self.assertEqual(res["profiles"]["full_production_single_ivp_cold_gpu"]["status"], "HOLD_NOT_QUALIFIED")
            self.assertFalse(res["profiles"]["full_production_single_ivp_cold_gpu"]["eligible"])
            self.assertEqual(
                res["profiles"]["cpu_scoped_rc_candidate"]["status"],
                "ELIGIBLE_FOR_HUMAN_SCOPED_RC_REVIEW_UNDER_HOLD",
            )
            self.assertEqual(
                res["profiles"]["gpu_companion_device_numerics_only"]["status"],
                "NOT_PROMOTED_TO_GPU_RC",
            )

    def test_rejects_production_release_after_refuted_p08(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, pkg, rep = _copy_state_fixture(Path(td))
            res = err.evaluate_release(
                tmp,
                package_manifest_path=pkg,
                replay_receipt_path=rep,
                requested_decision="PRODUCTION_RELEASE",
            )
            self.assertFalse(res["passed"])
            self.assertIn("production_release_rejected_missing_prerequisites", res["errors"])

    def test_rejects_self_attested_package_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, pkg, rep = _copy_state_fixture(Path(td))
            obj = json.loads(rep.read_text(encoding="utf-8"))
            obj["issuer"] = "mosaic-p11-packager"
            rep.write_text(json.dumps(obj), encoding="utf-8")
            res = err.evaluate_release(tmp, package_manifest_path=pkg, replay_receipt_path=rep)
            self.assertFalse(res["passed"])
            self.assertTrue(any("self_attestation" in e for e in res["errors"]), res["errors"])
            self.assertFalse(res["profiles"]["cpu_scoped_rc_candidate"]["eligible_for_human_review"])

    def test_rejects_confirmation_launched_after_failed_p08(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, pkg, rep = _copy_state_fixture(Path(td))
            p08_out = tmp / "research/production_recovery_20270101/P08/COST.json"
            o = json.loads(p08_out.read_text(encoding="utf-8"))
            o["confirmation_processes_launched"] = 1
            p08_out.write_text(json.dumps(o), encoding="utf-8")
            co_path = p08_out.with_name("NODE_CLOSEOUT.json")
            co = json.loads(co_path.read_text(encoding="utf-8"))
            co["output_sha256"] = _sha(p08_out)
            co_path.write_text(json.dumps(co), encoding="utf-8")
            st_path = tmp / "research/production_recovery_20270101/EXECUTION_STATE.json"
            st = json.loads(st_path.read_text(encoding="utf-8"))
            st["nodes"]["P08"]["receipt_sha256"] = _sha(co_path)
            st_path.write_text(json.dumps(st), encoding="utf-8")
            res = err.evaluate_release(tmp, package_manifest_path=pkg, replay_receipt_path=rep)
            self.assertFalse(res["passed"])
            self.assertIn("confirmation_launched_despite_failed_p08", res["errors"])

    def test_rejects_stale_binary_between_p06_and_p08(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, pkg, rep = _copy_state_fixture(Path(td))
            co_path = tmp / "research/production_recovery_20270101/P08/NODE_CLOSEOUT.json"
            co = json.loads(co_path.read_text(encoding="utf-8"))
            co["inputs"]["build-verify/mosaic_cohort_cowork_v10p"] = "f" * 64
            co_path.write_text(json.dumps(co), encoding="utf-8")
            st_path = tmp / "research/production_recovery_20270101/EXECUTION_STATE.json"
            st = json.loads(st_path.read_text(encoding="utf-8"))
            st["nodes"]["P08"]["receipt_sha256"] = _sha(co_path)
            st_path.write_text(json.dumps(st), encoding="utf-8")
            res = err.evaluate_release(tmp, package_manifest_path=pkg, replay_receipt_path=rep)
            self.assertFalse(res["passed"])
            self.assertIn("stale_binary_between_p06_and_p08", res["errors"])

    def test_rejects_missing_parent_digest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, pkg, rep = _copy_state_fixture(Path(td))
            co_path = tmp / "research/production_recovery_20270101/P03/NODE_CLOSEOUT.json"
            co = json.loads(co_path.read_text(encoding="utf-8"))
            del co["inputs"]["P02"]
            co_path.write_text(json.dumps(co), encoding="utf-8")
            st_path = tmp / "research/production_recovery_20270101/EXECUTION_STATE.json"
            st = json.loads(st_path.read_text(encoding="utf-8"))
            st["nodes"]["P03"]["receipt_sha256"] = _sha(co_path)
            st_path.write_text(json.dumps(st), encoding="utf-8")
            res = err.evaluate_release(tmp, package_manifest_path=pkg, replay_receipt_path=rep)
            self.assertFalse(res["passed"])
            self.assertTrue(any("P03: stale or missing parent binding for P02" in e for e in res["errors"]), res["errors"])


if __name__ == "__main__":
    unittest.main()
