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
import functools
import json
import math
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import step_oracle as so
from benchmarks.calibrate_v10q_cost import CAL_SPECS, check_host
from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.qualification import CELLS, assess, errors, matching
from benchmarks.reaction_reference import CASES

ROOT = Path(__file__).resolve().parents[1]
N07_DIR = ROOT / "research/mosaic_v10q_qualification/N07"
N09_DIR = ROOT / "research/mosaic_v10q_qualification/N09"
COHORT_BIN = ROOT / "build-cuda-verify/mosaic_cohort_cowork_v10p"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
CONFIRM_REF_DIR = ROOT / "build-verify/references"
TARGETS = (1e-4, 1e-6, 1e-8)
REQUIRED_WARM_PAIRS = 180
VALID_COLD_MODES = ("serial-gpu", "overlap-cowork", "cpu-abstain")


def _valid_admissible_cells(ac: Any) -> bool:
    return isinstance(ac, list) and len(ac) > 0 and all(isinstance(x, str) and bool(x) for x in ac)


def _valid_cell_routes(cr: Any) -> bool:
    if not isinstance(cr, dict):
        return False
    expected_keys = {f"{cid}:{tau:.0e}" for cid in range(4) for tau in TARGETS}
    if not expected_keys <= set(cr.keys()):
        return False
    for k in expected_keys:
        spec = cr.get(k)
        if not isinstance(spec, dict):
            return False
        route = spec.get("route")
        rtol = spec.get("rtol")
        atol = spec.get("atol")
        mode = spec.get("preferred_cold_mode")
        if not (isinstance(route, str) and bool(route)):
            return False
        if not (type(rtol) in (int, float) and math.isfinite(rtol) and rtol > 0.0):
            return False
        if not (type(atol) in (int, float) and math.isfinite(atol) and atol > 0.0):
            return False
        if mode not in VALID_COLD_MODES:
            return False
    return True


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
    expected_sha: str | None = None
    if not isinstance(policy, dict):
        failures.append("policy_not_dict")
    else:
        expected_sha = canonical_policy_sha256(policy)
        if policy.get("policy_sha256") != expected_sha:
            failures.append("policy_sha256_mismatch")
        if not _valid_admissible_cells(policy.get("admissible_cells")):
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
        if not isinstance(row, dict):
            failures.append(f"warm[{idx}]:row_not_dict")
            continue
        if expected_sha is None or row.get("policy_sha256") != expected_sha:
            failures.append(f"warm[{idx}]:policy_sha256_mismatch")
        warmups = row.get("warmups")
        if type(warmups) is not int or warmups != 3:
            failures.append(f"warm[{idx}]:warmups_ne_3")
        raw_cell = row.get("cell")
        if not isinstance(raw_cell, (list, tuple)):
            failures.append(f"warm[{idx}]:invalid_cell_type")
            cell: tuple[Any, ...] = ()
        else:
            cell = tuple(raw_cell)
        block = row.get("block")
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
        a_arm = row.get("A")
        b_arm = row.get("B")
        if not isinstance(a_arm, dict) or not isinstance(b_arm, dict):
            failures.append(f"warm[{idx}]:arm_not_dict")
            continue
        for arm_name, arm in (("A", a_arm), ("B", b_arm)):
            sec = arm.get("seconds")
            outs = arm.get("outputs")
            if (
                type(sec) not in (int, float)
                or not math.isfinite(sec)
                or not (0.0 < sec <= 120.0)
                or type(outs) is not int
                or outs != 101
                or arm.get("complete") is not True
                or arm.get("synchronized") is not True
            ):
                failures.append(f"warm[{idx}].{arm_name}:ineligible_warm_execution")
        if a_arm.get("gpu") is not False:
            failures.append(f"warm[{idx}].A:gpu_must_be_false")
        if b_arm.get("gpu") is True:
            warm_gpu_count += 1
        else:
            failures.append(f"warm[{idx}].B:gpu_must_be_true")
        dis = row.get("disagreement")
        if cell in CELLS and isinstance(dis, dict):
            if not all(
                matching(cell[2], a_arm.get(k), b_arm.get(k), dis.get(k))
                for k in ("l2", "wrms")
            ):
                failures.append(f"warm[{idx}]:unmatched")
        else:
            failures.append(f"warm[{idx}]:missing_disagreement")
        for arm_name, arm in (("A", a_arm), ("B", b_arm)):
            ok, reason = _arm_audit_ok(arm)
            if not ok:
                failures.append(f"warm[{idx}].{arm_name}:{reason}")
    if warm_gpu_count != REQUIRED_WARM_PAIRS:
        failures.append(f"warm_b_gpu_count_{warm_gpu_count}_ne_{REQUIRED_WARM_PAIRS}")

    for idx, row in enumerate(cold_rows):
        if not isinstance(row, dict):
            failures.append(f"cold[{idx}]:row_not_dict")
            continue
        if expected_sha is None or row.get("policy_sha256") != expected_sha:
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


def _oracle_callables(case_id: int, is_cal_case: bool):
    if case_id < 2:
        return so.brusselator_1d_rhs, so.brusselator_1d_jac_ab
    if case_id == 2:
        side = 16 if is_cal_case else 32
        return functools.partial(so.gray_scott_2d_rhs, side=side), None
    side = 32 if is_cal_case else 64
    return functools.partial(so.allen_cahn_2d_rhs, side=side), None


def _execute_timed_arm_and_audit(
    *,
    binary: Path,
    cuda_lib: Path,
    phase: str,
    arm: str,
    case_id: int,
    is_cal_case: bool,
    route: str,
    rtol: float,
    atol: float,
    cold_mode: str = "gate",
    warmups: int = 3,
    ref: np.ndarray,
    replay_cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    if phase not in ("cold", "warm"):
        raise ValueError(f"invalid phase: {phase!r}")
    if arm not in ("A", "B"):
        raise ValueError(f"invalid arm: {arm!r}")
    if phase == "cold" and arm == "B" and cold_mode not in VALID_COLD_MODES + ("gate",):
        raise ValueError(f"invalid cold_mode: {cold_mode!r}")

    dim = (
        next(s["dim"] for s in CAL_SPECS if s["cal_case"] == case_id)
        if is_cal_case
        else int(CASES[case_id][1])
    )
    cmd = [
        str(binary),
        "--arm", arm,
        "--phase", phase,
        "--cal-case" if is_cal_case else "--case", str(case_id),
        "--ic-builtin",
        "--route", route,
        "--rtol", f"{rtol:.16g}",
        "--atol", f"{atol:.16g}",
    ]
    if phase == "cold" and arm == "B":
        cmd += ["--cold-mode", cold_mode]
    if phase == "warm":
        cmd += ["--warmups", str(warmups)]
    need_lib = (arm == "B") and (phase == "warm" or cold_mode != "cpu-abstain")
    if need_lib:
        cmd += ["--lib", str(cuda_lib)]

    env = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    cache_dir: Path | None = None
    try:
        if phase == "cold":
            cache_dir = Path(tempfile.mkdtemp(prefix="v10q_n09_cuda_cache_"))
            env["CUDA_CACHE_PATH"] = str(cache_dir)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        try:
            stdout_b, stderr_b = proc.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
        if proc.returncode != 0:
            raise RuntimeError(
                f"arm failed phase={phase} arm={arm} case={case_id} cal={is_cal_case}: "
                f"{stderr_b.decode('utf-8', 'replace')}"
            )
        meta = json.loads(stderr_b.decode("utf-8"))
        traj = np.frombuffer(stdout_b, dtype=np.float64).reshape(101, dim)
        l2, wrms = errors(traj, ref)
        plain_sha = str(meta["traj_sha256"])
        accepted = int(meta["counters"]["accepted_steps"])
        pid = int(proc.pid)
    finally:
        env.pop("CUDA_CACHE_PATH", None)
        if cache_dir is not None:
            shutil.rmtree(cache_dir, ignore_errors=True)

    cache_key = (phase, is_cal_case, case_id, arm, route, rtol, atol, cold_mode, plain_sha, accepted)
    if cache_key in replay_cache:
        audit_info = replay_cache[cache_key]
    else:
        rhs_fn, jac_fn = _oracle_callables(case_id, is_cal_case)
        with tempfile.TemporaryDirectory(prefix="v10q_n09_audit_") as td:
            ledger_path = Path(td) / "audit.jsonl"
            audit_cmd = [*cmd, "--audit-ledger", str(ledger_path)]
            aproc = subprocess.run(audit_cmd, capture_output=True, env=env, timeout=120, check=False)
            if aproc.returncode != 0:
                raise RuntimeError(
                    f"audit replay failed phase={phase} arm={arm} case={case_id}: "
                    f"{aproc.stderr.decode('utf-8', 'replace')}"
                )
            ameta = json.loads(aproc.stderr.decode("utf-8"))
            audit_sha = str(ameta["traj_sha256"])
            recs = so.load_step_ledger(ledger_path)
            rep = so.replay_step_ledger(
                recs,
                rhs=rhs_fn,
                rodas_W_banded=jac_fn,
                expected_accept_count=accepted,
                bwd_tol=1e-11,
                wrms_slack=0.0,
            )
            audit_info = {
                "audit_traj_sha256": audit_sha,
                "audited_accept_count": int(rep["audited_accept_count"]),
                "false_acceptances": int(rep["false_acceptances"]),
                "replay_passed": bool(rep["passed"]),
            }
            if audit_sha == plain_sha and audit_info["replay_passed"]:
                replay_cache[cache_key] = audit_info

    return {
        "seconds": float(meta["seconds"]),
        "outputs": int(meta["outputs"]),
        "complete": bool(meta.get("success") is True and int(meta["outputs"]) == 101),
        "empty_cache": bool(phase == "cold"),
        "initialization_included": True,
        "synchronized": True,
        "process": f"{phase}-{'cal' if is_cal_case else 'case'}{case_id}-{arm}-pid{pid}-{uuid.uuid4().hex[:8]}",
        "gpu": bool(meta["gpu"]),
        "l2": float(l2),
        "wrms": float(wrms),
        "audit_kind": "independent_fp64_replay",
        "counters": dict(meta["counters"]),
        "audited_accept_count": int(audit_info["audited_accept_count"]),
        "false_acceptances": int(audit_info["false_acceptances"]),
        "plain_traj_sha256": plain_sha,
        "audit_traj_sha256": str(audit_info["audit_traj_sha256"]),
    }


def check_campaign_readiness(policy_path: Path = N07_DIR / "POLICY.json") -> dict[str, Any]:
    host = check_host()
    blockers: list[str] = []
    if not policy_path.is_file():
        blockers.append("missing_frozen_N07_POLICY_json")
        admissible_count = 0
    else:
        try:
            pol = json.loads(policy_path.read_text(encoding="utf-8"))
        except Exception as exc:
            blockers.append(f"unreadable_N07_POLICY_json:{exc}")
            admissible_count = 0
        else:
            if not isinstance(pol, dict):
                blockers.append("invalid_N07_POLICY_not_dict")
                admissible_count = 0
            elif canonical_policy_sha256(pol) != pol.get("policy_sha256"):
                blockers.append("corrupt_N07_POLICY_sha256")
                admissible_count = 0
            else:
                ac = pol.get("admissible_cells")
                if not _valid_admissible_cells(ac):
                    admissible_count = 0
                    if ac is None or ac == []:
                        blockers.append("policy_has_zero_admissible_cells")
                    else:
                        blockers.append("invalid_admissible_cells_type")
                else:
                    admissible_count = len(ac)
                if not _valid_cell_routes(pol.get("cell_routes")):
                    blockers.append("missing_or_incomplete_cell_routes")
    if not COHORT_BIN.is_file():
        blockers.append("missing_cohort_binary")
    if not CUDA_LIB.is_file():
        blockers.append("missing_cuda_companion_lib")
    if not host["host_dedicated"]:
        blockers.append(
            f"host_not_dedicated(loadavg={host['loadavg_1m']:.2f}/{host['loadavg_5m']:.2f},gpu_apps={host['competing_gpu_app_count']})"
        )
    return {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N09",
        "runner_ready_for_dedicated_host": True,
        "join_gate_ready_for_dedicated_host": True,
        "live_launcher_implemented": True,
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


def run_live_v10q_campaign(
    policy_path: Path = N07_DIR / "POLICY.json",
    *,
    blocks: int = 15,
) -> dict[str, Any]:
    readiness = check_campaign_readiness(policy_path)
    if not readiness["eligible_to_launch_360_cold"]:
        raise SystemExit(
            f"REFUSED: M10Q-N09 360-cold campaign blocked by pre-flight gates: {readiness['blockers']}"
        )
    host_start = readiness["host_check"]
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    psha = str(policy["policy_sha256"])
    replay_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    cold_rows: list[dict[str, Any]] = []
    warm_rows: list[dict[str, Any]] = []

    for cid, (model, n) in enumerate(CASES):
        ref = np.load(CONFIRM_REF_DIR / f"{cid}-Radau.npy", allow_pickle=False)
        bdf = np.load(CONFIRM_REF_DIR / f"{cid}-BDF.npy", allow_pickle=False)
        dis_l2, dis_wrms = errors(bdf, ref)
        dis = {"l2": float(dis_l2), "wrms": float(dis_wrms)}
        for tau in TARGETS:
            spec = policy["cell_routes"][f"{cid}:{tau:.0e}"]
            route = str(spec["route"])
            rtol = float(spec["rtol"])
            atol = float(spec["atol"])
            cold_mode = str(spec["preferred_cold_mode"])
            for b in range(blocks):
                order = "AB" if b % 2 == 0 else "BA"
                if b % 2 == 0:
                    arm_a = _execute_timed_arm_and_audit(
                        binary=COHORT_BIN, cuda_lib=CUDA_LIB, phase="cold", arm="A",
                        case_id=cid, is_cal_case=False, route=route, rtol=rtol, atol=atol,
                        ref=ref, replay_cache=replay_cache,
                    )
                    arm_b = _execute_timed_arm_and_audit(
                        binary=COHORT_BIN, cuda_lib=CUDA_LIB, phase="cold", arm="B",
                        case_id=cid, is_cal_case=False, route=route, rtol=rtol, atol=atol,
                        cold_mode=cold_mode, ref=ref, replay_cache=replay_cache,
                    )
                else:
                    arm_b = _execute_timed_arm_and_audit(
                        binary=COHORT_BIN, cuda_lib=CUDA_LIB, phase="cold", arm="B",
                        case_id=cid, is_cal_case=False, route=route, rtol=rtol, atol=atol,
                        cold_mode=cold_mode, ref=ref, replay_cache=replay_cache,
                    )
                    arm_a = _execute_timed_arm_and_audit(
                        binary=COHORT_BIN, cuda_lib=CUDA_LIB, phase="cold", arm="A",
                        case_id=cid, is_cal_case=False, route=route, rtol=rtol, atol=atol,
                        ref=ref, replay_cache=replay_cache,
                    )
                cold_rows.append({
                    "cell": [model, n, tau],
                    "block": b,
                    "order": order,
                    "phase": "cold_single_ivp",
                    "host": "dedicated_host",
                    "policy_sha256": psha,
                    "disagreement": dis,
                    "A": arm_a,
                    "B": arm_b,
                })

    for cid, (model, n) in enumerate(CASES):
        ref = np.load(CONFIRM_REF_DIR / f"{cid}-Radau.npy", allow_pickle=False)
        bdf = np.load(CONFIRM_REF_DIR / f"{cid}-BDF.npy", allow_pickle=False)
        dis_l2, dis_wrms = errors(bdf, ref)
        dis = {"l2": float(dis_l2), "wrms": float(dis_wrms)}
        for tau in TARGETS:
            spec = policy["cell_routes"][f"{cid}:{tau:.0e}"]
            route = str(spec["route"])
            rtol = float(spec["rtol"])
            atol = float(spec["atol"])
            for b in range(blocks):
                order = "AB" if b % 2 == 0 else "BA"
                if b % 2 == 0:
                    arm_a = _execute_timed_arm_and_audit(
                        binary=COHORT_BIN, cuda_lib=CUDA_LIB, phase="warm", arm="A",
                        case_id=cid, is_cal_case=False, route=route, rtol=rtol, atol=atol,
                        warmups=3, ref=ref, replay_cache=replay_cache,
                    )
                    arm_b = _execute_timed_arm_and_audit(
                        binary=COHORT_BIN, cuda_lib=CUDA_LIB, phase="warm", arm="B",
                        case_id=cid, is_cal_case=False, route=route, rtol=rtol, atol=atol,
                        warmups=3, ref=ref, replay_cache=replay_cache,
                    )
                else:
                    arm_b = _execute_timed_arm_and_audit(
                        binary=COHORT_BIN, cuda_lib=CUDA_LIB, phase="warm", arm="B",
                        case_id=cid, is_cal_case=False, route=route, rtol=rtol, atol=atol,
                        warmups=3, ref=ref, replay_cache=replay_cache,
                    )
                    arm_a = _execute_timed_arm_and_audit(
                        binary=COHORT_BIN, cuda_lib=CUDA_LIB, phase="warm", arm="A",
                        case_id=cid, is_cal_case=False, route=route, rtol=rtol, atol=atol,
                        warmups=3, ref=ref, replay_cache=replay_cache,
                    )
                warm_rows.append({
                    "cell": [model, n, tau],
                    "block": b,
                    "order": order,
                    "host": "dedicated_host",
                    "warmups": 3,
                    "policy_sha256": psha,
                    "disagreement": dis,
                    "A": arm_a,
                    "B": arm_b,
                })

    host_end = check_host()
    join = join_and_assess_v10q_campaign(
        cold_rows, warm_rows, policy, host_start=host_start, host_end=host_end
    )
    both_dedicated = bool(host_start["host_dedicated"] and host_end["host_dedicated"])
    official_clean = bool(both_dedicated and blocks == 15)
    result = {
        **join,
        "host_check_start": host_start,
        "host_check_end": host_end,
        "cold_360_processes_executed": len(cold_rows) * 2,
        "warm_180_pairs_executed": len(warm_rows),
        "official_campaign_valid": official_clean,
        "cold_rows": cold_rows,
        "warm_rows": warm_rows,
    }
    N09_DIR.mkdir(parents=True, exist_ok=True)
    if official_clean:
        out_name = "CAMPAIGN.json"
    elif both_dedicated:
        out_name = "CAMPAIGN_PARTIAL_DIAGNOSTIC.json"
    else:
        out_name = "CAMPAIGN_CONTAMINATED_ABORT.json"
    (N09_DIR / out_name).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"N09 DONE file={out_name} passed={result['passed']} failures={len(result['failures'])}")
    return result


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
        assert rep["runner_ready_for_dedicated_host"] is True
        assert rep["join_gate_ready_for_dedicated_host"] is True
        assert rep["live_launcher_implemented"] is True
        assert rep["cold_360_processes_executed"] == 0
        assert rep["warm_180_pairs_executed"] == 0
        assert not (N09_DIR / "CAMPAIGN.json").exists()
        print("VERIFY N09 readiness OK eligible=", rep["eligible_to_launch_360_cold"])
        return
    run_live_v10q_campaign()


if __name__ == "__main__":
    main()