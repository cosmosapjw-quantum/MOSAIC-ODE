"""Independent scientific release evaluator for MOSAIC-RECOVERY-20270101 (P12).

Read-only with respect to evidence directories. Never grants automatic release,
merge, tag, or external publication authority. Always preserves decision="HOLD"
for the frozen DAG validator unless a separate human governance process acts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from tools import replay_recovery_evidence as replay

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "docs/ssot/production-recovery-20270101/DAG.json"
STATE_PATH = ROOT / "research/production_recovery_20270101/EXECUTION_STATE.json"
PLAN_SHA256 = "14dc8f8bfacca6c094bb556c08f2ab24f40b752226ed4654fae51d0d2a3096bc"
DONE_STATUSES = {"achieved", "qualified_limited", "refuted_within_scope"}
TERMINAL_STATUSES = DONE_STATUSES | {"blocked"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _input_digest(row: dict[str, Any]) -> str:
    if row["status"] == "blocked":
        data = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()
    return str(row["receipt_sha256"])


def _require_strict_json(path: Path) -> dict[str, Any]:
    obj = replay.strict_json_load(path)
    if not isinstance(obj, dict):
        raise ValueError(f"expected JSON object in {path}")
    return obj


def _check_parent_bindings(
    node: dict[str, Any],
    row: dict[str, Any],
    all_rows: dict[str, dict[str, Any]],
    root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    out_path = root / node["output"]
    closeout_path = out_path.with_name("NODE_CLOSEOUT.json")
    if not closeout_path.is_file():
        raise ValueError(f"{node['id']}: missing NODE_CLOSEOUT.json")
    if _sha256_file(closeout_path) != row["receipt_sha256"]:
        raise ValueError(f"{node['id']}: receipt_sha256 mismatch")
    closeout = _require_strict_json(closeout_path)
    out = _require_strict_json(out_path)
    if closeout.get("id") != node["id"] or closeout.get("status") != row["status"]:
        raise ValueError(f"{node['id']}: closeout identity mismatch")
    if out.get("id") != node["id"] or out.get("status") != row["status"]:
        raise ValueError(f"{node['id']}: output identity mismatch")
    if closeout.get("output_sha256") != _sha256_file(out_path):
        raise ValueError(f"{node['id']}: output_sha256 mismatch")
    if not HEX40.fullmatch(str(closeout.get("source_commit", ""))):
        raise ValueError(f"{node['id']}: invalid source_commit")
    if not HEX40.fullmatch(str(closeout.get("source_tree", ""))):
        raise ValueError(f"{node['id']}: invalid source_tree")
    inputs = closeout.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError(f"{node['id']}: missing inputs")
    for parent in node["needs"]:
        if inputs.get(parent) != _input_digest(all_rows[parent]):
            raise ValueError(f"{node['id']}: stale or missing parent binding for {parent}")
    return out, closeout


def evaluate_release(
    root: Path = ROOT,
    *,
    plan_path: Path | None = None,
    state_path: Path | None = None,
    package_manifest_path: Path | None = None,
    replay_receipt_path: Path | None = None,
    requested_decision: str = "HOLD",
    expected_runtime_binary_sha256: str | None = None,
) -> dict[str, Any]:
    """Evaluate scientific release eligibility strictly from verified evidence."""
    plan_p = plan_path or (root / "docs/ssot/production-recovery-20270101/DAG.json")
    state_p = state_path or (root / "research/production_recovery_20270101/EXECUTION_STATE.json")
    errors: list[str] = []

    if _sha256_file(plan_p) != PLAN_SHA256:
        errors.append("frozen_dag_sha256_mismatch")
    graph = _require_strict_json(plan_p)
    state = _require_strict_json(state_p)
    if state.get("plan_id") != graph.get("plan_id"):
        errors.append("plan_id_mismatch")
    if state.get("decision") != "HOLD":
        errors.append("execution_state_must_remain_hold")

    nodes_list = graph.get("nodes", [])
    nodes = {n["id"]: n for n in nodes_list}
    rows = state.get("nodes", {})
    if set(rows.keys()) != set(nodes.keys()):
        errors.append("node_set_mismatch")
        return {
            "passed": False,
            "errors": errors,
            "decision": "HOLD",
            "launch_authority": False,
            "release_authority": False,
        }

    # All P01..P11 must be terminal before P12 can conclude.
    non_terminal_prereqs = [
        k for k in sorted(nodes) if k != "P12" and rows[k]["status"] not in TERMINAL_STATUSES
    ]
    if non_terminal_prereqs:
        errors.append(f"non_terminal_prerequisites:{','.join(non_terminal_prereqs)}")

    node_outputs: dict[str, dict[str, Any]] = {}
    node_closeouts: dict[str, dict[str, Any]] = {}
    for k in sorted(nodes):
        if k == "P12":
            continue
        r = rows[k]
        if r["status"] in DONE_STATUSES:
            try:
                out, co = _check_parent_bindings(nodes[k], r, rows, root)
                node_outputs[k] = out
                node_closeouts[k] = co
                if out.get("synthetic") is True or out.get("synthetic_only") is True:
                    errors.append(f"{k}:synthetic_fixture_not_allowed")
                if out.get("release_authority") is True or out.get("launch_authority") is True:
                    errors.append(f"{k}:unauthorized_authority_claim")
            except Exception as exc:
                msg = str(exc)
                errors.append(msg if msg.startswith(f"{k}:") else f"{k}:{msg}")
        elif r["status"] == "blocked":
            if r.get("receipt_sha256") is not None:
                errors.append(f"{k}:blocked_node_must_not_have_receipt")
            if not isinstance(r.get("reason"), str) or not r["reason"].strip():
                errors.append(f"{k}:blocked_node_missing_reason")

    # Cross-check runtime binary identity invariant across P06 -> P07 -> P08 (no stale drift).
    p06_bin = None
    if "P06" in node_outputs:
        p06_bin = node_outputs["P06"].get("binaries_sha256", {}).get("build-verify/mosaic_cohort_cowork_v10p")
    if "P07" in node_closeouts:
        p07_bin = node_closeouts["P07"]["inputs"].get("build-verify/mosaic_cohort_cowork_v10p")
        if p06_bin and p07_bin and p06_bin != p07_bin:
            errors.append("stale_binary_between_p06_and_p07")
    if "P08" in node_closeouts:
        p08_bin = node_closeouts["P08"]["inputs"].get("build-verify/mosaic_cohort_cowork_v10p")
        if p06_bin and p08_bin and p06_bin != p08_bin:
            errors.append("stale_binary_between_p06_and_p08")
        if expected_runtime_binary_sha256 and p08_bin and p08_bin != expected_runtime_binary_sha256:
            errors.append("expected_runtime_binary_mismatch")

    # P08 -> P09 / P10 gate safety: zero confirmation launches if P08 is not achieved.
    p08_status = rows["P08"]["status"]
    p09_status = rows["P09"]["status"]
    p10_status = rows["P10"]["status"]
    if p08_status != "achieved":
        if p09_status in DONE_STATUSES or p10_status in DONE_STATUSES:
            errors.append("p09_or_p10_completed_after_unachieved_p08")
        if "P08" in node_outputs and node_outputs["P08"].get("confirmation_processes_launched", 0) != 0:
            errors.append("confirmation_launched_despite_failed_p08")
    if p09_status != "achieved" and p10_status in DONE_STATUSES:
        errors.append("p10_completed_without_achieved_p09")

    # Independent package replay receipt separation check (P11 vs P12 auditor).
    package_replay_ok = False
    package_replay_errors: list[str] = []
    if package_manifest_path is not None and replay_receipt_path is not None:
        try:
            ver = replay.verify_package_receipt(
                package_manifest_path,
                replay_receipt_path,
                require_package_file_sha256=True,
            )
            package_replay_ok = bool(ver.get("passed"))
            if not package_replay_ok:
                package_replay_errors = list(ver.get("error_codes", ver.get("errors", ["package_replay_failed"])))
                errors.extend([f"package_replay:{e}" for e in package_replay_errors])
        except Exception as exc:
            package_replay_errors = [str(exc)]
            errors.append(f"package_replay:{exc}")
    elif package_manifest_path is not None or replay_receipt_path is not None:
        errors.append("incomplete_package_replay_arguments")

    # Refuse declaration-only promotion requests.
    if requested_decision != "HOLD":
        all_achieved = all(rows[f"P{i:02d}"]["status"] == "achieved" for i in range(1, 12))
        if requested_decision == "PRODUCTION_RELEASE":
            if not (all_achieved and package_replay_ok and not errors):
                errors.append("production_release_rejected_missing_prerequisites")
        else:
            errors.append("unsupported_requested_decision_use_hold_with_scoped_assessment")

    # Profile-by-profile eligibility (strictly analytical; NEVER auto-promotes).
    all_11_achieved = all(rows[f"P{i:02d}"]["status"] == "achieved" for i in range(1, 12))
    cpu_prereqs_ok = all(rows[k]["status"] == "achieved" for k in ("P01", "P02", "P03", "P11"))
    p03_zero_fa = (
        "P03" in node_outputs
        and node_outputs["P03"].get("total_false_acceptances") == 0
        and node_outputs["P03"].get("derivative_permission_violations") == 0
    )
    p11_cpu_ok = (
        "P11" in node_outputs
        and node_outputs["P11"].get("cpu_profile_verified") is True
        and node_outputs["P11"].get("automatic_rc") is False
    )
    cpu_scoped_eligible = bool(
        not errors and cpu_prereqs_ok and p03_zero_fa and p11_cpu_ok and package_replay_ok
    )

    p05_ok = rows["P05"]["status"] == "achieved"
    p06_ok = rows["P06"]["status"] == "achieved"
    p05_racecheck_deferred = False
    if "P05" in node_outputs:
        disclosed = json.dumps(node_outputs["P05"].get("unverified_or_disclosed", []))
        p05_racecheck_deferred = "racecheck" in disclosed.lower()

    full_prod_status = (
        "CANDIDATE_FOR_HUMAN_REVIEW"
        if (not errors and all_11_achieved and package_replay_ok)
        else "HOLD_NOT_QUALIFIED"
    )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "plan_id": graph["plan_id"],
        "decision": "HOLD",
        "release_authority": False,
        "launch_authority": False,
        "automatic_promotion": False,
        "node_statuses": {k: rows[k]["status"] for k in sorted(nodes)},
        "parent_input_digests": {
            f"P{i:02d}": _input_digest(rows[f"P{i:02d}"]) for i in range(1, 12)
        },
        "package_replay_verified": package_replay_ok,
        "package_replay_errors": package_replay_errors,
        "profiles": {
            "full_production_single_ivp_cold_gpu": {
                "status": full_prod_status,
                "eligible": bool(not errors and all_11_achieved and package_replay_ok),
                "first_failing_node": None if all_11_achieved else next(
                    (f"P{i:02d}:{rows[f'P{i:02d}']['status']}" for i in range(1, 12)
                     if rows[f"P{i:02d}"]["status"] != "achieved"),
                    None,
                ),
                "cold_confirmation_processes_launched": (
                    node_outputs["P08"].get("confirmation_processes_launched", 0)
                    if "P08" in node_outputs else 0
                ),
            },
            "cpu_scoped_rc_candidate": {
                "status": (
                    "ELIGIBLE_FOR_HUMAN_SCOPED_RC_REVIEW_UNDER_HOLD"
                    if cpu_scoped_eligible
                    else "NOT_ELIGIBLE"
                ),
                "eligible_for_human_review": cpu_scoped_eligible,
                "automatic_rc": False,
                "required_nodes": {k: rows[k]["status"] for k in ("P01", "P02", "P03", "P11")},
                "exclusions": [
                    "No cold single-IVP GPU acceleration claim (refuted in P08: 0/12 cal & holdout)",
                    "No DAE mainline claim (research-only)",
                    "No broad external solver superiority claim (P04: 3/72 matched, 33 unmatched, 36 unavailable)",
                    "Python 3.11/3.13 offline C-ABI scope only (torch/scipy absent); full stack verified on Python 3.12.3",
                ],
            },
            "gpu_companion_device_numerics_only": {
                "status": "NOT_PROMOTED_TO_GPU_RC",
                "p05_status": rows["P05"]["status"],
                "p06_status": rows["P06"]["status"],
                "reasons_not_promoted": [
                    "Cold single-IVP acceleration refuted in P08 (0/12 cal & holdout, 0/12 positive zero-init headroom)",
                    "compute-sanitizer racecheck on weaveode_device_trajectory_kernels timed out (P05: 300s, P06: 120s)"
                    if (p05_ok and p06_ok and p05_racecheck_deferred)
                    else "Device sanitizer/profile incomplete",
                    "ERK2D minimal step audit omits dense stage coefficients (missing_dense_coefficients in P02)",
                ],
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate MOSAIC-RECOVERY-20270101 scientific release eligibility.")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--package-manifest", type=Path, default=None)
    ap.add_argument("--replay-receipt", type=Path, default=None)
    ap.add_argument("--requested-decision", default="HOLD")
    ap.add_argument("--expected-runtime-binary-sha256", default=None)
    args = ap.parse_args(argv)
    res = evaluate_release(
        root=args.root,
        package_manifest_path=args.package_manifest,
        replay_receipt_path=args.replay_receipt,
        requested_decision=args.requested_decision,
        expected_runtime_binary_sha256=args.expected_runtime_binary_sha256,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
