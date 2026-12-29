"""M10Q-N09 dedicated-host single-IVP confirmation campaign runner & independent
evidence join (`benchmarks.qualification.assess` + `step_oracle` replay + frozen policy).

Strict invariants:
  - Executes 0 of 360 cold confirmation processes whenever `N07/POLICY.json` is absent
    or has 0 admissible cells, or whenever host fails the canonical dedicated-host predicate
    (`loadavg_1m < 1.0 and loadavg_5m < 1.0 and competing_gpu_apps == 0`).
  - `join_and_assess_v10q_campaign(...)` independently joins:
      1. verbatim `benchmarks.qualification.assess(cold_rows)` (180 pairs, 360 unique cold PIDs,
         empty caches, AB/BA order, strict §3 matching, PCG64 20261214 10k bootstrap,
         CI95 low > 1, all 3 family point estimates >= 1, cold B gpu_pairs > 0),
      2. frozen `N07/POLICY.json` canonical SHA-256 verification,
      3. warm 180 pairs (`warmups == 3`, `B.gpu is True` on 180/180),
      4. independent FP64 `step_oracle` coverage (`audited_accept_count == accepted_steps > 0`,
         `false_acceptances == 0` integer, never `None`, and plain-to-audit `traj_sha256` match)
         on EVERY arm of both phases.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from benchmarks.calibrate_v10q_cost import check_host
from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.qualification import CELLS, assess, matching

ROOT = Path(__file__).resolve().parents[1]
N07_DIR = ROOT / "research/mosaic_v10q_qualification/N07"
N09_DIR = ROOT / "research/mosaic_v10q_qualification/N09"
REQUIRED_WARM_PAIRS = 180


def _arm_audit_ok(arm: dict[str, Any]) -> tuple[bool, str | None]:
    if not isinstance(arm, dict):
        return False, "missing_arm"
    if arm.get("audit_kind") != "independent_fp64_replay":
        return False, "audit_kind_not_independent_fp64_replay"
    counters = arm.get("counters")
    if not isinstance(counters, dict):
        return False, "missing_counters"
    accepted = counters.get("accepted_steps")
    audited = arm.get("audited_accept_count")
    fa = arm.get("false_acceptances")
    if type(accepted) is not int or type(audited) is not int or accepted <= 0 or audited != accepted:
        return False, "accepted_vs_audited_mismatch"
    if type(fa) is not int or fa != 0:
        return False, f"false_acceptances_invalid:{fa!r}"
    plain_sha = arm.get("plain_traj_sha256")
    audit_sha = arm.get("audit_traj_sha256")
    if not (isinstance(plain_sha, str) and len(plain_sha) == 64 and plain_sha == audit_sha):
        return False, "plain_audit_traj_sha256_mismatch"
    return True, None


def join_and_assess_v10q_campaign(
    cold_rows: list[dict[str, Any]],
    warm_rows: list[dict[str, Any]],
    policy: dict[str, Any],
    *,
    host_start: dict[str, Any],
    host_end: dict[str, Any],
) -> dict[str, Any]:
    """Verify full v1.0q M10Q-N09 qualification gate across cold, warm, policy, and audit."""
    failures: list[str] = []
    expected_sha = canonical_policy_sha256(policy)
    if policy.get("policy_sha256") != expected_sha:
        failures.append("policy_sha256_mismatch")
    if not policy.get("admissible_cells"):
        failures.append("policy_has_no_admissible_cells")
    if host_start.get("host_dedicated") is not True or host_end.get("host_dedicated") is not True:
        failures.append("host_not_dedicated_pre_or_post")

    cold_assess = assess(cold_rows)
    if not cold_assess.get("passed"):
        failures.append("cold_assess_failed")

    if len(warm_rows) != REQUIRED_WARM_PAIRS:
        failures.append(f"warm_pair_count_{len(warm_rows)}_ne_{REQUIRED_WARM_PAIRS}")
    warm_gpu_count = 0
    seen_warm: set[tuple[tuple[Any, ...], int]] = set()
    for idx, row in enumerate(warm_rows):
        if row.get("policy_sha256") != expected_sha:
            failures.append(f"warm[{idx}]:policy_sha256_mismatch")
        if row.get("warmups") != 3:
            failures.append(f"warm[{idx}]:warmups_ne_3")
        block = row.get("block")
        cell = tuple(row.get("cell", ()))
        if type(block) is not int or not (0 <= block < 15):
            failures.append(f"warm[{idx}]:invalid_block")
        elif row.get("order") != ("AB" if block % 2 == 0 else "BA"):
            failures.append(f"warm[{idx}]:invalid_order")
        if row.get("host") != "dedicated_host":
            failures.append(f"warm[{idx}]:host_not_dedicated")
        key = (cell, block)
        if cell not in CELLS or type(block) is not int or not (0 <= block < 15) or key in seen_warm:
            failures.append(f"warm[{idx}]:invalid_or_duplicate_cell_block")
        else:
            seen_warm.add(key)
        a_arm = row.get("A", {})
        b_arm = row.get("B", {})
        for arm_name, arm in (("A", a_arm), ("B", b_arm)):
            sec = arm.get("seconds")
            if (
                type(sec) not in (int, float)
                or not math.isfinite(sec)
                or not (0.0 < sec <= 120.0)
                or arm.get("outputs") != 101
                or arm.get("complete") is not True
                or arm.get("synchronized") is not True
            ):
                failures.append(f"warm[{idx}].{arm_name}:ineligible_warm_execution")
        dis = row.get("disagreement")
        if cell in CELLS and isinstance(dis, dict):
            if not all(
                matching(cell[2], a_arm.get(k), b_arm.get(k), dis.get(k))
                for k in ("l2", "wrms")
            ):
                failures.append(f"warm[{idx}]:unmatched")
        else:
            failures.append(f"warm[{idx}]:missing_disagreement")
        if b_arm.get("gpu") is True:
            warm_gpu_count += 1
        for arm_name in ("A", "B"):
            ok, reason = _arm_audit_ok(row.get(arm_name, {}))
            if not ok:
                failures.append(f"warm[{idx}].{arm_name}:{reason}")
    if warm_gpu_count != REQUIRED_WARM_PAIRS:
        failures.append(f"warm_b_gpu_count_{warm_gpu_count}_ne_{REQUIRED_WARM_PAIRS}")

    for idx, row in enumerate(cold_rows):
        if row.get("policy_sha256") != expected_sha:
            failures.append(f"cold[{idx}]:policy_sha256_mismatch")
        for arm_name in ("A", "B"):
            ok, reason = _arm_audit_ok(row.get(arm_name, {}))
            if not ok:
                failures.append(f"cold[{idx}].{arm_name}:{reason}")

    passed = len(failures) == 0
    return {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N09",
        "passed": passed,
        "policy_sha256": expected_sha,
        "cold_assess": cold_assess,
        "warm_pairs_count": len(warm_rows),
        "warm_b_gpu_count": warm_gpu_count,
        "failures": failures,
    }


def check_campaign_readiness(policy_path: Path = N07_DIR / "POLICY.json") -> dict[str, Any]:
    host = check_host()
    blockers: list[str] = []
    if not policy_path.is_file():
        blockers.append("missing_frozen_N07_POLICY_json")
        admissible_count = 0
    else:
        pol = json.loads(policy_path.read_text(encoding="utf-8"))
        if canonical_policy_sha256(pol) != pol.get("policy_sha256"):
            blockers.append("corrupt_N07_POLICY_sha256")
            admissible_count = 0
        else:
            admissible_count = len(pol.get("admissible_cells", []))
            if admissible_count == 0:
                blockers.append("policy_has_zero_admissible_cells")
    if not host["host_dedicated"]:
        blockers.append(
            f"host_not_dedicated(loadavg={host['loadavg_1m']:.2f}/{host['loadavg_5m']:.2f},gpu_apps={host['competing_gpu_app_count']})"
        )
    return {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N09",
        "runner_ready_for_dedicated_host": False,
        "join_gate_ready_for_dedicated_host": True,
        "live_launcher_implemented": False,
        "eligible_to_launch_360_cold": len(blockers) == 0,
        "cold_360_processes_executed": 0,
        "warm_180_pairs_executed": 0,
        "policy_path": str(policy_path.relative_to(ROOT)) if policy_path.is_relative_to(ROOT) else str(policy_path),
        "policy_admissible_cell_count": admissible_count,
        "host_check": host,
        "blockers": blockers,
        "campaign_join_requirements": [
            "benchmarks.qualification.assess(cold_rows).passed is True (180/180 pairs, 360 unique cold PIDs, empty CUDA_CACHE_PATH, cold B gpu_pairs > 0)",
            "warm 180/180 pairs with warmups == 3 and B.gpu is True on 180/180",
            "frozen N07/POLICY.json canonical SHA-256 matched on every row",
            "dedicated_host predicate satisfied pre- and post-campaign",
            "independent FP64 step_oracle replay on every arm (audited_accept_count == accepted_steps > 0, false_acceptances === 0, plain_traj_sha256 == audit_traj_sha256)",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-readiness", action="store_true")
    ap.add_argument("--write-readiness", action="store_true")
    args = ap.parse_args()
    N09_DIR.mkdir(parents=True, exist_ok=True)
    if args.write_readiness:
        rep = check_campaign_readiness()
        assert rep["cold_360_processes_executed"] == 0
        (N09_DIR / "CAMPAIGN_READINESS.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print("N09 READINESS_WRITTEN eligible=", rep["eligible_to_launch_360_cold"], "blockers=", rep["blockers"])
        return
    if args.verify_readiness:
        rep = json.loads((N09_DIR / "CAMPAIGN_READINESS.json").read_text(encoding="utf-8"))
        assert rep["runner_ready_for_dedicated_host"] is False
        assert rep["join_gate_ready_for_dedicated_host"] is True
        assert rep["live_launcher_implemented"] is False
        assert rep["cold_360_processes_executed"] == 0
        assert rep["warm_180_pairs_executed"] == 0
        assert not (N09_DIR / "CAMPAIGN.json").exists()
        print("VERIFY N09 readiness OK eligible=", rep["eligible_to_launch_360_cold"])
        return
    rep = check_campaign_readiness()
    if not rep["eligible_to_launch_360_cold"]:
        raise SystemExit(
            f"REFUSED: M10Q-N09 360-cold campaign blocked by pre-flight gates: {rep['blockers']}"
        )
    raise NotImplementedError(
        "Live 360-cold execution runs only once a dedicated-host N07/POLICY.json with >=1 admissible cell is frozen."
    )


if __name__ == "__main__":
    main()