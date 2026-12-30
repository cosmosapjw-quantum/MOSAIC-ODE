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
import hashlib
import json
import math
import os
import re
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
    if expected_keys != set(cr):
        return False
    for k in expected_keys:
        spec = cr.get(k)
        if not isinstance(spec, dict):
            return False
        route = spec.get("route")
        rtol = spec.get("rtol")
        atol = spec.get("atol")
        mode = spec.get("preferred_cold_mode")
        cid = int(k.split(":")[0])
        if (type(spec.get("case_id")) is not int or spec["case_id"] != cid
                or spec.get("cal_cell_id") != "cal-" + k
                or spec.get("admissible") is not (mode != "cpu-abstain")
                or route not in CAL_SPECS[cid]["candidate_routes"]):
            return False
        if not (type(rtol) in (int, float) and math.isfinite(rtol) and rtol > 0.0):
            return False
        if not (type(atol) in (int, float) and math.isfinite(atol) and atol > 0.0):
            return False
        if mode not in VALID_COLD_MODES:
            return False
    return True


def _digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _policy_routes_ok(policy: dict[str, Any]) -> bool:
    required = dict(schema_version=1, factorial_arms_verified=16, factorial_runs_completed=80,
                    total_false_acceptances=0, unauthorized_derivative_calls=0,
                    bootstrap_seed=20261214, bootstrap_draws=10000)
    if any(type(policy.get(k)) is not int or policy[k] != v for k, v in required.items()):
        return False
    routes = policy.get("cell_routes")
    if (policy.get("plan_id") != "MOSAIC-V10Q-QUALIFICATION-20261226"
            or policy.get("node_id") != "M10Q-N07"
            or policy.get("host_class") != "dedicated_host"
            or policy.get("cost_envelope_margin") != 0.8
            or not _digest(policy.get("cost_json_sha256"))
            or not _valid_cell_routes(routes)):
        return False
    for flag, key in ((True, "admissible_cells"), (False, "abstaining_cells")):
        ids = policy.get(key)
        expected = sorted(r["cal_cell_id"] for r in routes.values() if r["admissible"] is flag)
        if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids) or sorted(ids) != expected:
            return False
    return bool(policy["admissible_cells"])


def _cost_routes_ok(policy, cost):
    """A self-consistent policy must also agree with the original N06 decision."""
    if (not isinstance(cost, dict) or cost.get("plan_id") != policy["plan_id"]
            or cost.get("node_id") != "M10Q-N06"
            or cost.get("official_cost_calibration_valid") is not True
            or cost.get("host_dedicated") is not True
            or cost.get("cost_envelope_margin") != policy["cost_envelope_margin"]
            or type(cost.get("admissible_cell_count")) is not int
            or cost["admissible_cell_count"] != len(policy["admissible_cells"])
            or not isinstance(cost.get("cells"), list) or len(cost["cells"]) != len(CELLS)):
        return False
    seen = set()
    for cell in cost["cells"]:
        if not isinstance(cell, dict) or type(cell.get("cal_case")) is not int:
            return False
        if cell.get("tau") not in TARGETS:
            return False
        key = f"{cell['cal_case']}:{cell['tau']:.0e}"
        spec = policy["cell_routes"].get(key)
        adm = cell.get("admission")
        if (spec is None or key in seen or not isinstance(adm, dict)
                or cell.get("cell_id") != spec["cal_cell_id"]
                or any(cell.get(k) != spec[k] for k in ("route", "rtol", "atol"))
                or adm.get("cell_admissible") is not spec["admissible"]):
            return False
        seen.add(key)
        serial = (adm.get("empirical_serial_admissible") is True
                  and adm.get("holdout_pi95_serial_admissible") is True)
        overlap = (adm.get("empirical_overlap_admissible") is True
                   and adm.get("holdout_pi95_overlap_admissible") is True)
        expected = "serial-gpu" if serial else "overlap-cowork" if overlap else "cpu-abstain"
        if spec["preferred_cold_mode"] != expected:
            return False
    return True


def _route_matches(arm, spec, *, phase, name):
    mode = spec["preferred_cold_mode"] if (phase, name) == ("cold", "B") else "gate"
    return (arm.get("is_cal_case") is False and arm.get("cold_mode") == mode
            and type(arm.get("case_id")) is int and arm["case_id"] == spec["case_id"]
            and all(type(arm.get(k)) in (int, float) and arm[k] == spec[k] for k in ("rtol", "atol"))
            and arm.get("route") == spec["route"]
            and (mode != "cpu-abstain" or arm.get("gpu") is False)
            and (mode != "serial-gpu" or arm.get("gpu") is True))


def _checked_trajectory(meta: dict, data: bytes, dim: int):
    """Bind each plain/replay declaration to the actual native FP64 payload."""
    count = meta["counters"]["accepted_steps"]
    if (meta.get("success") is not True or type(meta.get("outputs")) is not int
            or meta["outputs"] != 101 or type(count) is not int or count <= 0):
        raise ValueError("invalid trajectory metadata")
    traj = np.frombuffer(data, dtype=np.float64).reshape(101, dim)
    digest = so.compute_traj_sha256(dim, 101, count, traj)
    if digest != meta.get("traj_sha256") or not np.isfinite(traj).all():
        raise ValueError("trajectory bytes disagree with metadata or are nonfinite")
    return traj, count, digest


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
    if (not all(arm.get(k) is True for k in ("replay_passed", "step_id_set_exact_match",
                                            "step_id_order_exact_match"))
            or type(arm.get("record_count")) is not int or arm["record_count"] != accepted):
        return False, "step_replay_incomplete"
    plain_sha = arm.get("plain_traj_sha256")
    audit_sha = arm.get("audit_traj_sha256")
    if not (_digest(plain_sha) and plain_sha == audit_sha):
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
    policy_ok = isinstance(policy, dict) and _policy_routes_ok(policy)
    if not policy_ok:
        failures.append("invalid_policy_route_binding")
    seen_replays: set[str] = set()

    def validate_arm(phase, idx, row, name):
        arm = row.get(name)
        ok, reason = _arm_audit_ok(arm)
        if not ok:
            failures.append(f"{phase}[{idx}].{name}:{reason}")
            return
        rid = arm.get("replay_id")
        if not isinstance(rid, str) or not rid or rid in seen_replays:
            failures.append(f"{phase}[{idx}].{name}:missing_or_reused_replay")
        else:
            seen_replays.add(rid)
        raw = row.get("cell")
        cell = tuple(raw) if isinstance(raw, (list, tuple)) else ()
        if policy_ok and cell in CELLS:
            index = CELLS.index(cell)
            key = f"{index // len(TARGETS)}:{CELLS[index][2]:.0e}"
            if not _route_matches(arm, policy["cell_routes"][key], phase=phase, name=name):
                failures.append(f"{phase}[{idx}].{name}:policy_route_mismatch")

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
        if any(type(x) not in (int, float, str) for x in cell) or cell not in CELLS or type(block) is not int or not (0 <= block < 15) or key in seen_warm:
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
        for arm_name in ("A", "B"):
            validate_arm("warm", idx, row, arm_name)
    if warm_gpu_count != REQUIRED_WARM_PAIRS:
        failures.append(f"warm_b_gpu_count_{warm_gpu_count}_ne_{REQUIRED_WARM_PAIRS}")

    for idx, row in enumerate(cold_rows):
        if not isinstance(row, dict):
            failures.append(f"cold[{idx}]:row_not_dict")
            continue
        if expected_sha is None or row.get("policy_sha256") != expected_sha:
            failures.append(f"cold[{idx}]:policy_sha256_mismatch")
        for arm_name in ("A", "B"):
            validate_arm("cold", idx, row, arm_name)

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
        "--rtol", f"{rtol:.17g}",
        "--atol", f"{atol:.17g}",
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
        traj, accepted, plain_sha = _checked_trajectory(meta, stdout_b, dim)
        l2, wrms = errors(traj, ref)
        pid = int(proc.pid)
    finally:
        env.pop("CUDA_CACHE_PATH", None)
        if cache_dir is not None:
            shutil.rmtree(cache_dir, ignore_errors=True)

    # Never infer identical internal steps from identical 101-point output.
    # Retain the keyword for callers of the original Q API, but do not use it.
    del replay_cache
    rhs_fn, jac_fn = _oracle_callables(case_id, is_cal_case)
    with tempfile.TemporaryDirectory(prefix="v10q_n09_audit_") as td:
        ledger_path = Path(td) / "audit.jsonl"
        if phase == "cold":
            env["CUDA_CACHE_PATH"] = str(Path(td) / "cache")
            Path(env["CUDA_CACHE_PATH"]).mkdir()
        audit_cmd = [*cmd, "--audit-ledger", str(ledger_path)]
        aproc = subprocess.run(audit_cmd, capture_output=True, env=env, timeout=120, check=False)
        if aproc.returncode != 0:
            raise RuntimeError(f"audit failed phase={phase} arm={arm} case={case_id}: {aproc.stderr!r}")
        ameta = json.loads(aproc.stderr.decode("utf-8"))
        _, audit_count, audit_sha = _checked_trajectory(ameta, aproc.stdout, dim)
        if audit_count != accepted or audit_sha != plain_sha:
            raise ValueError("replay did not reproduce the measured trajectory")
        for observed in (meta, ameta):
            if (observed.get("route") != route or observed.get("cold_mode") != cold_mode
                    or observed.get("is_cal_case") is not is_cal_case
                    or type(observed.get("gpu")) is not bool or observed["gpu"] != meta["gpu"]):
                raise ValueError("plain/replay execution mode mismatch")
        recs = so.load_step_ledger(ledger_path)
        if (not recs or recs[0]["t0"] != 0 or recs[-1]["t1"] != (100 if case_id == 2 else 10)
                or not np.allclose(recs[0]["y0"], traj[0], rtol=0, atol=1e-13)
                or not np.allclose(recs[-1]["y1"], traj[-1], rtol=1e-12, atol=1e-13)
                or any(r["dim"] != dim or r["rtol"] != rtol or r["atol"] != atol
                       or r["method"].split("_")[0] != route.split("_")[0] for r in recs)):
            raise ValueError("ledger not bound to trajectory, route and error budget")
        rep = so.replay_step_ledger(
            recs, rhs=rhs_fn, rodas_W_banded=jac_fn, expected_accept_count=accepted,
            bwd_tol=1e-11, wrms_slack=0.0,
            expected_rtol=rtol, expected_atol=atol, require_wrms_match=True,
        )

    return {
        "case_id": case_id, "is_cal_case": is_cal_case, "route": route,
        "rtol": rtol, "atol": atol, "cold_mode": cold_mode,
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
        "replay_id": uuid.uuid4().hex,
        "audited_accept_count": rep["audited_accept_count"],
        "false_acceptances": rep["false_acceptances"],
        "record_count": rep["record_count"],
        "step_id_set_exact_match": rep["step_id_set_exact_match"],
        "step_id_order_exact_match": rep["step_id_order_exact_match"],
        "replay_passed": rep["passed"],
        "plain_traj_sha256": plain_sha,
        "audit_traj_sha256": audit_sha,
    }


def check_campaign_readiness(policy_path: Path = N07_DIR / "POLICY.json") -> dict[str, Any]:
    blockers: list[str] = []
    verified_sha = None
    try:
        host = check_host()
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        host = {"host_dedicated": False, "host_class": "unknown", "error": str(exc)}
        blockers.append("host_telemetry_unavailable")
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
                elif not _policy_routes_ok(pol):
                    blockers.append("invalid_policy_route_binding")
                else:
                    cost = N07_DIR.parent / "N06" / "COST.json"
                    try:
                        raw = cost.read_bytes()
                        if (hashlib.sha256(raw).hexdigest() != pol["cost_json_sha256"]
                                or not _cost_routes_ok(pol, json.loads(raw))):
                            blockers.append("missing_or_mismatched_cost_record")
                        else:
                            verified_sha = pol["policy_sha256"]
                    except (OSError, ValueError):
                        blockers.append("missing_or_mismatched_cost_record")
    if not COHORT_BIN.is_file():
        blockers.append("missing_cohort_binary")
    if not CUDA_LIB.is_file():
        blockers.append("missing_cuda_companion_lib")
    if not host["host_dedicated"] and "host_telemetry_unavailable" not in blockers:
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
        "verified_policy_sha256": verified_sha,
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
    if canonical_policy_sha256(policy) != psha or psha != readiness["verified_policy_sha256"]:
        raise SystemExit("REFUSED: N07 policy changed after preflight")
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
        "official_campaign_valid": official_clean and join["passed"],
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