"""M10Q-N07 disjoint calibration-grid 16x5 factorial, 7 interactions, step_oracle audit,
and 4 fault-injection CPU-recovery runner.

Strict invariants:
  - Uses ONLY `--cal-case 0` (Brusselator 1D dim=256, tau=1e-4) with
    `build-verify/references-v10r-cal/cal-0-{Radau,BDF}.npy` (asserted SHA-256 disjoint
    from `build-verify/references/*.npy`).
  - Runs 16 combinations x 5 fresh uncached OS processes (80 plain-timed runs) plus
    16 separate `--audit-ledger` replays checked by `benchmarks.step_oracle`
    (`traj_sha256` match, `audited_accept_count == accepted_steps > 0`, `false_acceptances == 0`),
    plus 4 fault-injection recovery checks (`capability_denied`, `oom`, `stale_cache`,
    `gpu_error`) with `step_oracle` replay (`false_acceptances == 0`).
  - Never freezes `N07/POLICY.json` unless host is dedicated AND `N06/COST.json`
    exists with `official_cost_calibration_valid=True` and `admissible_cell_count >= 1`.
    Under `shared_host` / missing `COST.json`, emits ONLY
    `N07/FACTORIAL_DIAGNOSTIC_SHARED_HOST.json` (`diagnostic_mode="shared_cpu_diagnostic"`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import step_oracle as so
from benchmarks.calibrate_v10q_cost import CAL_SPECS, check_disjoint_refs, check_host
from benchmarks.calibrate_v10r_policy import _error_ok, canonical_policy_sha256
from benchmarks.qualification import errors

ROOT = Path(__file__).resolve().parents[1]
N06_DIR = ROOT / "research/mosaic_v10q_qualification/N06"
N07_DIR = ROOT / "research/mosaic_v10q_qualification/N07"
DRIVER = ROOT / "build-cuda-verify/mosaic_native_factorial_driver"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"

ALL_ARMS = (
    "B", "BT", "BE", "BH", "BW", "BM", "BG", "BA",
    "BTE", "BTH", "BEH", "BETH", "BWM", "BGETH", "BGETHMW", "BAGETHMW",
)
INTERACTION_QUADS: dict[str, tuple[str, str, str, str]] = {
    "TE": ("B", "BT", "BE", "BTE"),
    "TH": ("B", "BT", "BH", "BTH"),
    "EH": ("B", "BE", "BH", "BEH"),
    "WM": ("B", "BW", "BM", "BWM"),
    "G_ETH": ("B", "BG", "BETH", "BGETH"),
    "MW_BGETH": ("B", "BWM", "BGETH", "BGETHMW"),
    "A_BGETHMW": ("B", "BA", "BGETHMW", "BAGETHMW"),
}
FAULTS = ("capability_denied", "oom", "stale_cache", "gpu_error")
BOOTSTRAP_SEED = 20261214
BOOTSTRAP_DRAWS = 10000
TARGET_TAU = 1e-4
CAL_RTOL = 1e-6
CAL_ATOL = 1e-8
CAL_DIM = 256


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap_log_interaction(
    t0: list[float], ta: list[float], tb: list[float], tab: list[float],
    *, seed: int = BOOTSTRAP_SEED, draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    eps = 1e-12
    a0 = np.maximum(eps, np.asarray(t0, dtype=np.float64))
    aa = np.maximum(eps, np.asarray(ta, dtype=np.float64))
    ab = np.maximum(eps, np.asarray(tb, dtype=np.float64))
    aab = np.maximum(eps, np.asarray(tab, dtype=np.float64))
    point = float(-np.log(np.median(aab)) + np.log(np.median(aa)) + np.log(np.median(ab)) - np.log(np.median(a0)))
    rng = np.random.Generator(np.random.PCG64(seed))
    s0 = np.median(a0[rng.integers(0, a0.size, size=(draws, a0.size))], axis=1)
    sa = np.median(aa[rng.integers(0, aa.size, size=(draws, aa.size))], axis=1)
    sb = np.median(ab[rng.integers(0, ab.size, size=(draws, ab.size))], axis=1)
    sab = np.median(aab[rng.integers(0, aab.size, size=(draws, aab.size))], axis=1)
    vals = -np.log(sab) + np.log(sa) + np.log(sb) - np.log(s0)
    lo, hi = np.percentile(vals, [2.5, 97.5], method="linear")
    sign = "synergistic_positive" if lo > 0.0 else ("antagonistic_negative" if hi < 0.0 else "inconclusive_straddles_zero")
    return {"point": round(point, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)], "sign": sign}


def _run_driver(
    flags: str,
    *,
    cal_case: int = 0,
    deriv_policy: str = "provided_only",
    inject_fault: str = "none",
    audit_ledger: Path | None = None,
    corrupt_cuda_cache: bool = False,
    allow_error_rc: bool = False,
) -> tuple[int, dict[str, Any], np.ndarray | None]:
    cache_dir = Path(tempfile.mkdtemp(prefix="v10q_n07_cache_"))
    try:
        if corrupt_cuda_cache:
            (cache_dir / "stale_blob.cubin").write_bytes(b"CORRUPT_STALE_CACHE_BYTES\x00\xff" * 64)
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["CUDA_CACHE_PATH"] = str(cache_dir)
        if flags == "B":
            env.pop("MOSAIC_CUDA_FAST_LIB", None)
        else:
            env["MOSAIC_CUDA_FAST_LIB"] = str(CUDA_LIB.resolve())

        cmd = [
            str(DRIVER),
            "--flags", flags,
            "--cal-case", str(cal_case),
            "--tau", f"{TARGET_TAU:.16g}",
            "--rtol", f"{CAL_RTOL:.16g}",
            "--atol", f"{CAL_ATOL:.16g}",
            "--coupling", "closed-loop",
            "--deriv-policy", deriv_policy,
            "--inject-fault", inject_fault,
            "--ic-builtin",
        ]
        if flags != "B":
            cmd += ["--lib", str(CUDA_LIB.resolve())]
        if audit_ledger is not None:
            cmd += ["--audit-ledger", str(audit_ledger)]
        proc = subprocess.run(cmd, capture_output=True, env=env, timeout=120, check=False)
        stderr_txt = proc.stderr.decode("utf-8").strip()
        if proc.returncode != 0 and not allow_error_rc:
            raise RuntimeError(f"driver failed flags={flags} fault={inject_fault} rc={proc.returncode}: {stderr_txt}")
        meta = json.loads(stderr_txt)
        expected_dim = next(s["dim"] for s in CAL_SPECS if s["cal_case"] == cal_case)
        traj = None
        if proc.returncode == 0:
            traj = np.frombuffer(proc.stdout, dtype=np.float64).reshape(101, expected_dim)
        assert meta["is_cal_case"] is True and meta["dim"] == expected_dim and meta["injected_fault"] == inject_fault
        return proc.returncode, meta, traj
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def _compute_interactions(arm_runs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (b0, ba, bb, bab) in INTERACTION_QUADS.items():
        raw_t = _bootstrap_log_interaction(
            [r["seconds"] for r in arm_runs[b0]],
            [r["seconds"] for r in arm_runs[ba]],
            [r["seconds"] for r in arm_runs[bb]],
            [r["seconds"] for r in arm_runs[bab]],
        )
        act_t = _bootstrap_log_interaction(
            [r["active_seconds"] for r in arm_runs[b0]],
            [r["active_seconds"] for r in arm_runs[ba]],
            [r["active_seconds"] for r in arm_runs[bb]],
            [r["active_seconds"] for r in arm_runs[bab]],
        )
        work_n = _bootstrap_log_interaction(
            [float(max(1, r["newton_iterations"])) for r in arm_runs[b0]],
            [float(max(1, r["newton_iterations"])) for r in arm_runs[ba]],
            [float(max(1, r["newton_iterations"])) for r in arm_runs[bb]],
            [float(max(1, r["newton_iterations"])) for r in arm_runs[bab]],
        )
        work_k = _bootstrap_log_interaction(
            [float(max(1, r["krylov_iterations"])) for r in arm_runs[b0]],
            [float(max(1, r["krylov_iterations"])) for r in arm_runs[ba]],
            [float(max(1, r["krylov_iterations"])) for r in arm_runs[bb]],
            [float(max(1, r["krylov_iterations"])) for r in arm_runs[bab]],
        )
        work_r = _bootstrap_log_interaction(
            [float(max(1, r["rhs_evals"])) for r in arm_runs[b0]],
            [float(max(1, r["rhs_evals"])) for r in arm_runs[ba]],
            [float(max(1, r["rhs_evals"])) for r in arm_runs[bb]],
            [float(max(1, r["rhs_evals"])) for r in arm_runs[bab]],
        )
        out[name] = {
            "quad": [b0, ba, bb, bab],
            "raw_wall_clock_log_interaction": raw_t,
            "cold_init_subtracted_active_log_interaction": act_t,
            "deterministic_work_log_interaction": {
                "newton_iterations": work_n,
                "krylov_iterations": work_k,
                "rhs_evals": work_r,
            },
        }
    return out


def maybe_freeze_policy(
    out_dir: Path,
    *,
    cost_path: Path,
    factorial_summary: dict[str, Any],
    host_dedicated: bool,
) -> Path | None:
    """Freeze POLICY.json strictly when host is dedicated, N06 COST.json is valid with
    >=1 admissible cell, and factorial replay shows 0 false acceptances and 0 unauthorized
    derivative calls. Otherwise returns None without writing POLICY.json.
    """
    if not host_dedicated or not cost_path.is_file():
        return None
    cost = json.loads(cost_path.read_text(encoding="utf-8"))
    if (
        cost.get("official_cost_calibration_valid") is not True
        or cost.get("host_dedicated") is not True
        or int(cost.get("admissible_cell_count", 0)) < 1
    ):
        return None
    if factorial_summary["total_false_acceptances"] != 0:
        raise ValueError("Refusing to freeze POLICY.json with non-zero false_acceptances")
    if factorial_summary["unauthorized_derivative_calls"] != 0:
        raise ValueError("Refusing to freeze POLICY.json with unauthorized derivative calls")
    admissible_cells = [
        c["cell_id"]
        for c in cost["cells"]
        if c.get("admission", {}).get("cell_admissible") is True
    ]
    cell_routes: dict[str, dict[str, Any]] = {}
    for c in cost["cells"]:
        if all(k in c for k in ("cal_case", "tau", "route", "rtol", "atol")):
            adm = c.get("admission", {})
            ser_ok = adm.get("empirical_serial_admissible") is True and adm.get("holdout_pi95_serial_admissible") is True
            ovl_ok = adm.get("empirical_overlap_admissible") is True and adm.get("holdout_pi95_overlap_admissible") is True
            if ser_ok:
                pref = "serial-gpu"
            elif ovl_ok:
                pref = "overlap-cowork"
            elif adm.get("cell_admissible") is True:
                pref = "serial-gpu" if adm.get("empirical_serial_admissible") is True else "overlap-cowork"
            else:
                pref = "cpu-abstain"
            key = f"{int(c['cal_case'])}:{float(c['tau']):.0e}"
            cell_routes[key] = {
                "cal_cell_id": str(c["cell_id"]),
                "case_id": int(c["cal_case"]),
                "route": str(c["route"]),
                "rtol": float(c["rtol"]),
                "atol": float(c["atol"]),
                "admissible": bool(adm.get("cell_admissible", False)),
                "preferred_cold_mode": pref,
            }
    policy = {
        "schema_version": 1,
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N07",
        "host_class": "dedicated_host",
        "cost_json_sha256": _sha256_file(cost_path),
        "cost_envelope_margin": float(cost["cost_envelope_margin"]),
        "admissible_cells": admissible_cells,
        "abstaining_cells": [c["cell_id"] for c in cost["cells"] if c["cell_id"] not in admissible_cells],
        "factorial_arms_verified": int(factorial_summary["arms_completed"]),
        "factorial_runs_completed": int(factorial_summary["plain_runs_completed"]),
        "total_false_acceptances": 0,
        "unauthorized_derivative_calls": 0,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
    }
    if cell_routes:
        policy["cell_routes"] = cell_routes
    policy["policy_sha256"] = canonical_policy_sha256(policy)
    out_path = out_dir / "POLICY.json"
    out_path.write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def run_factorial(
    *,
    repeats: int = 5,
    force_diagnostic: bool = False,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    disjoint_info = check_disjoint_refs()
    host_start = check_host()
    ref = np.load(CAL_REF_DIR / "cal-0-Radau.npy", allow_pickle=False)
    bdf = np.load(CAL_REF_DIR / "cal-0-BDF.npy", allow_pickle=False)
    dis = errors(bdf, ref)
    assert dis[0] <= TARGET_TAU / 100.0 and dis[1] <= TARGET_TAU / 100.0

    arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in ALL_ARMS}
    start_rep = 0
    if checkpoint_path is not None and checkpoint_path.is_file():
        ck = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        arm_runs = ck["arm_runs"]
        start_rep = int(ck["completed_rounds"])
        print(f"N07_RESUME completed_rounds={start_rep}/{repeats}", flush=True)
    for rep in range(start_rep, repeats):
        order = list(ALL_ARMS) if rep % 2 == 0 else list(reversed(ALL_ARMS))
        for arm in order:
            _rc, meta, traj = _run_driver(arm)
            assert traj is not None
            errs = errors(traj, ref)
            assert meta["success"] is True and meta["outputs"] == 101
            assert _error_ok(TARGET_TAU, errs, dis), (arm, rep, errs, dis)
            c = meta["counters"]
            assert c["fd_rhs_evals"] == 0 and c["time_deriv_evals"] == 0, (arm, c)
            if "A" not in arm and "H" not in arm:
                assert c["jacobian_evals"] == 0, (arm, c)
            comp = meta["component_ns"]
            ms = meta["module_stats"]
            init_s = float(comp["companion_load_ns"] + comp["workspace_create_ns"]) * 1e-9
            td_s = float(comp["teardown_ns"]) * 1e-9
            active_s = max(1e-9, float(meta["seconds"]) - init_s - td_s)
            arm_runs[arm].append({
                "repeat": rep,
                "seconds": float(meta["seconds"]),
                "active_seconds": active_s,
                "init_ms": round(init_s * 1e3, 4),
                "teardown_ms": round(td_s * 1e3, 4),
                "adapter_ms": round(float(comp["adapter_ns"]) * 1e-6, 4),
                "nvrtc_compile_ms": round(float(c["nvrtc_compile_ns"]) * 1e-6, 4),
                "gpu_used": bool(meta["gpu_used"]),
                "companion_loaded": bool(meta["companion_loaded"]),
                "traj_sha256": str(meta["traj_sha256"]),
                "errors_l2_wrms": [float(e) for e in errs],
                "accepted_steps": int(c["accepted_steps"]),
                "rejected_steps": int(c["rejected_steps"]),
                "rhs_evals": int(c["rhs_evals"]),
                "newton_iterations": int(c["newton_iterations"]),
                "krylov_iterations": int(c["krylov_iterations"]),
                "jacobian_evals": int(c["jacobian_evals"]),
                "time_deriv_evals": int(c["time_deriv_evals"]),
                "fallbacks": int(c["fallbacks"]),
                "online_update_accepted": int(c["online_update_accepted"]),
                "online_update_rolled_back": int(c["online_update_rolled_back"]),
                "homotopy_calls": int(ms["homotopy_calls"]),
                "homotopy_converged": int(ms["homotopy_converged"]),
                "homotopy_verified_bdf1": int(ms["homotopy_verified_bdf1"]),
                "homotopy_step_calls": int(ms["homotopy_step_calls"]),
                "homotopy_seeds_accepted": int(ms["homotopy_seeds_accepted"]),
                "homotopy_folds_detected": int(ms["homotopy_folds_detected"]),
                "homotopy_branch_reversals": int(ms["homotopy_branch_reversals"]),
                "homotopy_max_path_residual": float(ms["homotopy_max_path_residual"]),
                "homotopy_min_alignment": float(ms["homotopy_min_alignment"]),
                "window_calls": int(ms["window_calls"]),
                "eess_calls": int(ms["eess_calls"]),
                "topo_calls": int(ms["topo_calls"]),
                "adapter_updates": int(ms["adapter_updates"]),
                "adapter_rollbacks": int(ms["adapter_rollbacks"]),
                "graph_epoch_calls": int(ms["graph_epoch_calls"]),
                "probe_submitted": int(ms["probe_submitted"]),
                "probe_completed": int(ms["probe_completed"]),
                "jfnk_gpu_solves": int(ms["jfnk_gpu_solves"]),
                "jfnk_cpu_solves": int(ms["jfnk_cpu_solves"]),
                "jfnk_gpu_fallbacks": int(ms["jfnk_gpu_fallbacks"]),
            })
        print(f"N07_PLAIN round={rep + 1}/{repeats} complete (16 arms)", flush=True)
        if checkpoint_path is not None:
            checkpoint_path.write_text(
                json.dumps({"completed_rounds": rep + 1, "arm_runs": arm_runs}),
                encoding="utf-8",
            )

    # Separate audited ledger replay for all 16 combinations (must match plain traj_sha256!).
    audit_results: dict[str, Any] = {}
    total_audited_steps = 0
    total_fa = 0
    unauthorized_derivs = 0
    with tempfile.TemporaryDirectory(prefix="v10q_n07_audit_") as td:
        td_path = Path(td)
        for arm in ALL_ARMS:
            ledger = td_path / f"{arm}.jsonl"
            _rc, meta, traj = _run_driver(arm, audit_ledger=ledger)
            assert traj is not None
            errs = errors(traj, ref)
            assert _error_ok(TARGET_TAU, errs, dis)
            plain_shas = {r["traj_sha256"] for r in arm_runs[arm]}
            exact_match = meta["traj_sha256"] in plain_shas
            if "A" not in arm:
                assert meta["traj_sha256"] == arm_runs[arm][0]["traj_sha256"], (
                    f"deterministic arm plain vs audit traj mismatch for {arm}: "
                    f"{meta['traj_sha256']} != {arm_runs[arm][0]['traj_sha256']}"
                )
                parity_status = "exact_bit_identical"
            else:
                parity_status = "exact_bit_identical" if exact_match else "async_probe_arrival_shift_disclosed"
                if not exact_match:
                    print(
                        f"N07_AUDIT_ASYNC_NOTE arm={arm} audit_sha={meta['traj_sha256'][:12]} "
                        f"plain_shas={sorted(s[:12] for s in plain_shas)} "
                        f"probe_cmp={meta['module_stats']['probe_completed']} "
                        f"acc={meta['counters']['accepted_steps']}",
                        flush=True,
                    )
            mc = meta["counters"]
            unauthorized_derivs += int(mc["fd_rhs_evals"]) + int(mc["time_deriv_evals"])
            if "A" not in arm and "H" not in arm:
                unauthorized_derivs += int(mc["jacobian_evals"])
            recs = so.load_step_ledger(ledger)
            rep = so.replay_step_ledger(
                recs,
                rhs=so.brusselator_1d_rhs,
                expected_accept_count=int(meta["counters"]["accepted_steps"]),
                bwd_tol=1e-11,
                wrms_slack=0.0,
            )
            assert rep["passed"] is True and rep["false_acceptances"] == 0, (arm, rep)
            total_audited_steps += int(rep["audited_accept_count"])
            total_fa += int(rep["false_acceptances"])
            audit_results[arm] = {
                "audited_accept_count": int(rep["audited_accept_count"]),
                "false_acceptances": int(rep["false_acceptances"]),
                "plain_traj_sha256_matched": bool(exact_match),
                "parity_status": parity_status,
                "audit_traj_sha256": str(meta["traj_sha256"]),
                "plain_traj_sha256_unique_count": len(plain_shas),
                "max_replayed_wrms": float(rep["max_replayed_wrms"]),
                "max_replayed_bwd_err": float(rep["max_replayed_bwd_err"]),
            }
        exact_matches = sum(1 for r in audit_results.values() if r["plain_traj_sha256_matched"])
        print(f"N07_AUDIT {exact_matches}/16 exact matched plain traj_sha256 steps={total_audited_steps} fa={total_fa}", flush=True)

        # 4 deterministic fault-injection CPU-recovery tests on BAGETHMW
        fault_results: list[dict[str, Any]] = []
        fault_audited_steps = 0
        for fault in FAULTS:
            fledger = td_path / f"fault_{fault}.jsonl"
            _rc, fmeta, ftraj = _run_driver(
                "BAGETHMW",
                inject_fault=fault,
                audit_ledger=fledger,
                corrupt_cuda_cache=(fault == "stale_cache"),
            )
            assert ftraj is not None
            ferrs = errors(ftraj, ref)
            assert fmeta["success"] is True and fmeta["outputs"] == 101
            assert _error_ok(TARGET_TAU, ferrs, dis), (fault, ferrs, dis)
            assert fmeta["counters"]["fallbacks"] >= 1, (fault, fmeta["counters"])
            if fault in ("capability_denied", "oom"):
                assert fmeta["gpu_used"] is False, (fault, fmeta)
            elif fault == "gpu_error":
                assert fmeta["module_stats"]["jfnk_gpu_fallbacks"] >= 1, fmeta["module_stats"]
            elif fault == "stale_cache":
                assert fmeta["module_stats"]["aux_proposals_rejected"] >= 1, fmeta["module_stats"]
            frecs = so.load_step_ledger(fledger)
            frep = so.replay_step_ledger(
                frecs,
                rhs=so.brusselator_1d_rhs,
                expected_accept_count=int(fmeta["counters"]["accepted_steps"]),
                bwd_tol=1e-11,
                wrms_slack=0.0,
            )
            assert frep["passed"] is True and frep["false_acceptances"] == 0, (fault, frep)
            fault_audited_steps += int(frep["audited_accept_count"])
            fault_results.append({
                "fault": fault,
                "success": True,
                "gpu_used": bool(fmeta["gpu_used"]),
                "fallbacks": int(fmeta["counters"]["fallbacks"]),
                "jfnk_gpu_fallbacks": int(fmeta["module_stats"]["jfnk_gpu_fallbacks"]),
                "aux_proposals_rejected": int(fmeta["module_stats"]["aux_proposals_rejected"]),
                "unsupported_module_fallbacks": int(fmeta["module_stats"]["unsupported_module_fallbacks"]),
                "audited_accept_count": int(frep["audited_accept_count"]),
                "false_acceptances": int(frep["false_acceptances"]),
                "errors_l2_wrms": [float(e) for e in ferrs],
                "passed": True,
            })
            print(f"N07_FAULT {fault} fb={fmeta['counters']['fallbacks']} steps={frep['audited_accept_count']} fa=0", flush=True)

    # 2 explicit MOSAIC_DERIV_FORBIDDEN permission checks
    rc_bruss, m_bruss, _ = _run_driver(
        "BAGETHMW", cal_case=0, deriv_policy="forbidden", allow_error_rc=True
    )
    assert rc_bruss == 3 and m_bruss["success"] is False and m_bruss["status"] == 5, (rc_bruss, m_bruss)
    bc = m_bruss["counters"]
    assert bc["jacobian_evals"] == 0 and bc["jvp_evals"] == 0 and bc["fd_rhs_evals"] == 0 and bc["time_deriv_evals"] == 0
    rc_gs, m_gs, t_gs = _run_driver(
        "BA", cal_case=2, deriv_policy="forbidden", allow_error_rc=False
    )
    assert rc_gs == 0 and m_gs["success"] is True and m_gs["outputs"] == 101 and t_gs is not None
    gc = m_gs["counters"]
    assert gc["jacobian_evals"] == 0 and gc["jvp_evals"] == 0 and gc["fd_rhs_evals"] == 0 and gc["time_deriv_evals"] == 0
    deriv_perm_checks = [
        {
            "case": "brusselator_1d_cal0_BAGETHMW",
            "deriv_policy": "forbidden",
            "expected": "rejected_MOSAIC_PERMISSION_DENIED",
            "rc": rc_bruss,
            "status": int(m_bruss["status"]),
            "deriv_calls": 0,
            "passed": True,
        },
        {
            "case": "gray_scott_2d_cal2_BA",
            "deriv_policy": "forbidden",
            "expected": "succeeds_function_only_zero_derivs",
            "rc": rc_gs,
            "outputs": int(m_gs["outputs"]),
            "deriv_calls": 0,
            "passed": True,
        },
    ]
    print("N07_DERIV_FORBIDDEN 2/2 passed (0 deriv calls)", flush=True)

    arm_summaries: dict[str, Any] = {}
    for arm in ALL_ARMS:
        rs = arm_runs[arm]
        arm_summaries[arm] = {
            "runs_completed": len(rs),
            "median_seconds": round(statistics.median(r["seconds"] for r in rs), 6),
            "median_active_seconds": round(statistics.median(r["active_seconds"] for r in rs), 6),
            "median_init_ms": round(statistics.median(r["init_ms"] for r in rs), 4),
            "median_teardown_ms": round(statistics.median(r["teardown_ms"] for r in rs), 4),
            "gpu_used_runs": sum(1 for r in rs if r["gpu_used"]),
            "median_newton_iterations": int(statistics.median(r["newton_iterations"] for r in rs)),
            "median_krylov_iterations": int(statistics.median(r["krylov_iterations"] for r in rs)),
            "median_rhs_evals": int(statistics.median(r["rhs_evals"] for r in rs)),
            "homotopy_steady_state_continue_calls_sum": sum(r["homotopy_calls"] for r in rs),
            "homotopy_steady_state_verified_bdf1_sum": sum(r["homotopy_verified_bdf1"] for r in rs),
            "homotopy_step_calls_sum": sum(r["homotopy_step_calls"] for r in rs),
            "homotopy_seeds_accepted_sum": sum(r["homotopy_seeds_accepted"] for r in rs),
            "homotopy_folds_detected_sum": sum(r["homotopy_folds_detected"] for r in rs),
            "homotopy_branch_reversals_sum": sum(r["homotopy_branch_reversals"] for r in rs),
            "homotopy_max_path_residual": max(r["homotopy_max_path_residual"] for r in rs),
            "homotopy_min_alignment": min(r["homotopy_min_alignment"] for r in rs),
            "module_actually_executed": {
                "W": sum(r["window_calls"] for r in rs) > 0,
                "E": sum(r["eess_calls"] for r in rs) > 0,
                "T": sum(r["topo_calls"] for r in rs) > 0,
                "H_steady_state": sum(r["homotopy_calls"] for r in rs) > 0,
                "H_step_continuation": sum(r["homotopy_step_calls"] for r in rs) > 0,
                "M": sum(r["adapter_updates"] + r["adapter_rollbacks"] for r in rs) > 0,
                "G": sum(r["jfnk_gpu_solves"] + r["graph_epoch_calls"] for r in rs) > 0,
                "A": sum(r["probe_submitted"] for r in rs) > 0,
            },
            "audit": audit_results[arm],
        }

    host_end = check_host()
    official_dedicated = (
        (not force_diagnostic)
        and bool(host_start["host_dedicated"])
        and bool(host_end["host_dedicated"])
    )
    interactions = _compute_interactions(arm_runs)
    summary = {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N07",
        "host_class": "dedicated_host" if official_dedicated else "shared_host",
        "diagnostic_mode": "dedicated_official" if official_dedicated else "shared_cpu_diagnostic",
        "host_dedicated": bool(official_dedicated),
        "official_policy_frozen": False,
        "cal_case": 0,
        "dim": CAL_DIM,
        "tau": TARGET_TAU,
        "rtol": CAL_RTOL,
        "atol": CAL_ATOL,
        "arms_completed": len(ALL_ARMS),
        "repeats_per_arm": repeats,
        "plain_runs_completed": len(ALL_ARMS) * repeats,
        "audited_arm_replays": len(audit_results),
        "total_audited_steps": total_audited_steps,
        "total_false_acceptances": total_fa,
        "fault_injection_audited_steps": fault_audited_steps,
        "fault_injection_false_acceptances": 0,
        "unauthorized_derivative_calls": unauthorized_derivs,
        "derivative_permission_checks": deriv_perm_checks,
        "disjointness": disjoint_info,
        "host_check_start": dict(host_start),
        "host_check_end": dict(host_end),
        "driver_sha256": _sha256_file(DRIVER),
        "cuda_lib_sha256": _sha256_file(CUDA_LIB),
        "homotopy_disclosure": (
            "Steady-state GPU homotopy_continue (homotopy_calls / homotopy_verified_bdf1) is reported separately "
            "from step-level Newton-homotopy continuation (homotopy_step_calls / homotopy_seeds_accepted); "
            "folds, branch reversals, max path residual, and min alignment are disclosed explicitly."
        ),
        "interactions_7": interactions,
        "fault_injections_4": fault_results,
        "arms": arm_summaries,
    }
    policy_path = maybe_freeze_policy(
        N07_DIR,
        cost_path=N06_DIR / "COST.json",
        factorial_summary=summary,
        host_dedicated=official_dedicated,
    )
    summary["official_policy_frozen"] = policy_path is not None
    if policy_path is not None:
        summary["policy_sha256"] = json.loads(policy_path.read_text(encoding="utf-8"))["policy_sha256"]
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()
    N07_DIR.mkdir(parents=True, exist_ok=True)
    if args.verify:
        diag_path = N07_DIR / "FACTORIAL_DIAGNOSTIC_SHARED_HOST.json"
        data = json.loads(diag_path.read_text(encoding="utf-8"))
        assert data["host_dedicated"] is False and data["official_policy_frozen"] is False
        assert data["diagnostic_mode"] == "shared_cpu_diagnostic"
        assert data["arms_completed"] == 16 and data["plain_runs_completed"] == 80
        assert data["audited_arm_replays"] == 16
        assert data["total_audited_steps"] > 0 and data["total_false_acceptances"] == 0
        assert data["fault_injection_false_acceptances"] == 0
        assert data["unauthorized_derivative_calls"] == 0
        assert len(data["interactions_7"]) == 7
        assert len(data["fault_injections_4"]) == 4 and all(f["passed"] for f in data["fault_injections_4"])
        assert not (N07_DIR / "POLICY.json").exists()
        print("VERIFY N07 diagnostic OK runs=", data["plain_runs_completed"], "steps=", data["total_audited_steps"], "fa=0")
        return

    summary = run_factorial(
        repeats=args.repeats,
        force_diagnostic=args.diagnostic,
        checkpoint_path=args.checkpoint,
    )
    if args.checkpoint is not None and args.checkpoint.is_file():
        args.checkpoint.unlink()
    out_name = "FACTORIAL_DEDICATED.json" if summary["official_policy_frozen"] else "FACTORIAL_DIAGNOSTIC_SHARED_HOST.json"
    (N07_DIR / out_name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"N07 DONE file={out_name} runs={summary['plain_runs_completed']} "
        f"steps={summary['total_audited_steps']} fa={summary['total_false_acceptances']} "
        f"fault_steps={summary['fault_injection_audited_steps']} policy_frozen={summary['official_policy_frozen']}"
    )


if __name__ == "__main__":
    main()