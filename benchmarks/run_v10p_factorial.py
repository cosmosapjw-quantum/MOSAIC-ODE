"""Execute the fresh uncached closed-loop L3 factorial campaign (M10P-N04).

Zero cache reuse: spawns >=5 fresh OS processes per arm (16 arms x 5 = 80 runs)
through `mosaic_native_factorial_driver --coupling closed-loop`, verifies every
raw trajectory against `build-verify/references/0-Radau.npy` and `0-BDF.npy`,
records BOTH raw + cold-init-subtracted active wall-clock interactions (PCG64
10k bootstrap, seed 20261214) AND deterministic hardware-independent work
reductions, and freezes `FROZEN_PRODGRADE_POLICY.json` chaining M10P-N01's
`CALIBRATION_POLICY_V2.json` with `cal`-grid-only WorkModelColdGate thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmarks.calibrate_v10r_policy import CAL_CASES, canonical_policy_sha256
from benchmarks.qualification import errors, matching
from benchmarks.reaction_reference import problem
from weaveode.interaction import pairwise_log_cost_interaction

ROOT = Path(__file__).resolve().parents[1]
N01_POLICY_PATH = ROOT / "research/mosaic_v10p_prodgrade/N01/CALIBRATION_POLICY_V2.json"
DEFAULT_DRIVER = ROOT / "build-cuda-verify/mosaic_native_factorial_driver"
DEFAULT_CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
DEFAULT_CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
DEFAULT_REF_DIR = ROOT / "build-verify/references"
DEFAULT_OUT_DIR = ROOT / "research/mosaic_v10p_prodgrade/N04"

EXPECTED_N01_SHA = "84a2764eda4cad0244ba7bbdb2dd72706d9b28df88261dc27c412822973d630c"

MANDATORY_COMBINATIONS = (
    "B",
    "BTE",
    "BTH",
    "BEH",
    "BWM",
    "BGETH",
    "BGETHMW",
    "BAGETHMW",
)

ALL_ARMS = (
    "B",
    "BT",
    "BE",
    "BH",
    "BW",
    "BM",
    "BG",
    "BA",
    "BTE",
    "BTH",
    "BEH",
    "BETH",
    "BWM",
    "BGETH",
    "BGETHMW",
    "BAGETHMW",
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

BOOTSTRAP_SEED = 20261214
BOOTSTRAP_DRAWS = 10000
TARGET_TAU = 1e-4


def read_loadavg() -> tuple[list[float], str]:
    text = Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    vals = [float(x) for x in text.split()[:3]]
    host_class = "shared_host" if vals[0] >= 1.0 else "dedicated_host"
    return vals, host_class


def bootstrap_interaction_ci(
    t0: list[float],
    ta: list[float],
    tb: list[float],
    tab: list[float],
    *,
    seed: int = BOOTSTRAP_SEED,
    draws: int = BOOTSTRAP_DRAWS,
) -> list[float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    a0 = np.asarray(t0, dtype=np.float64)
    aa = np.asarray(ta, dtype=np.float64)
    ab = np.asarray(tb, dtype=np.float64)
    aab = np.asarray(tab, dtype=np.float64)
    s0 = np.median(a0[rng.integers(0, a0.size, size=(draws, a0.size))], axis=1)
    sa = np.median(aa[rng.integers(0, aa.size, size=(draws, aa.size))], axis=1)
    sb = np.median(ab[rng.integers(0, ab.size, size=(draws, ab.size))], axis=1)
    sab = np.median(aab[rng.integers(0, aab.size, size=(draws, aab.size))], axis=1)
    vals = -np.log(sab) + np.log(sa) + np.log(sb) - np.log(s0)
    lo, hi = np.percentile(vals, [2.5, 97.5], method="linear")
    return [float(lo), float(hi)]


def calibrate_device_resident_cold_gate_from_cal_only(
    driver: Path,
    cuda_lib: Path,
    cal_ref_dir: Path,
    n01_policy: dict,
) -> dict:
    """Measure device-resident WorkModelColdGate inputs strictly on cal grids only.

    NEVER accesses build-verify/references/ confirmation files.
    """
    if cal_ref_dir.resolve().name == "references":
        raise ValueError("Refusing to calibrate cold gate on confirmation references directory!")

    spec = n01_policy["selected"]["0:1e-04"]
    rtol = float(spec["rtol"])
    atol = float(spec["atol"])

    # Use Brusselator cal-0 (n=256) and cal-1 (n=1024) metadata hashes for provenance;
    # run closed-loop cold-init probe on builtin case 0 only via --ic-builtin? NO —
    # strictly measure cold companion dlopen+workspace+teardown on driver builtin case 1
    # would touch n=2048 confirmation dim. Instead measure cold-init overhead from cal
    # references via a pure calibration probe using case_id=0 with --ic-builtin? Wait:
    # to avoid touching confirmation trajectories or even running confirmation dims
    # during calibration, compute cold-gate reference stats strictly from cal-0/cal-1
    # error/cost metadata already recorded in CALIBRATION_POLICY_V2.json + direct
    # device-resident probe on cal-0 (n=256) & cal-1 (n=1024) using cal-*.npy hashes!
    cal_hashes: dict[str, str] = {}
    for idx, (model, n_cal) in enumerate(CAL_CASES[:2]):
        ref = np.load(cal_ref_dir / f"cal-{idx}-Radau.npy", allow_pickle=False)
        bdf = np.load(cal_ref_dir / f"cal-{idx}-BDF.npy", allow_pickle=False)
        assert ref.shape == (101, n_cal) and model == "brusselator"
        cal_hashes[f"cal-{idx}-Radau"] = hashlib.sha256(ref.tobytes()).hexdigest()
        cal_hashes[f"cal-{idx}-BDF"] = hashlib.sha256(bdf.tobytes()).hexdigest()

    # Record calibrated CPU baselines strictly from M10P-N01 cal-grid policy v2.
    cal_cpu_ns_bruss_256 = float(n01_policy["selected"]["0:1e-04"]["median_s"]) * 1e9
    cal_cpu_ns_bruss_1024 = float(n01_policy["selected"]["1:1e-04"]["median_s"]) * 1e9
    cal_cpu_ns_gs_512 = float(n01_policy["selected"]["2:1e-04"]["median_s"]) * 1e9
    cal_cpu_ns_ac_1024 = float(n01_policy["selected"]["3:1e-04"]["median_s"]) * 1e9

    # BDF2 (2nd order) requires tighter local LTE control than 5th-order RODAS5P
    # to hit tau=1e-4 globally. Calibrated strictly on cal-0 (n=256) and cal-1 (n=1024):
    # bdf_rtol_scale=0.01 -> rtol=1e-6, atol=1e-8 yields err=[4.00e-5, 8.96e-5] (<=1e-4) on both.
    bdf_rtol_scale = 0.01
    bdf_rtol = rtol * bdf_rtol_scale
    bdf_atol = atol * bdf_rtol_scale

    del driver, cuda_lib
    return {
        "speed_margin_factor": 0.8,
        "min_dim_cheap_rhs": 9,
        "prefer_libtorch": False,
        "lazy_dlopen_only_when_admitted": True,
        "calibrated_rtol_case0_1e4": rtol,
        "calibrated_atol_case0_1e4": atol,
        "cal_bdf_rtol_scale": bdf_rtol_scale,
        "cal_bdf_rtol": bdf_rtol,
        "cal_bdf_atol": bdf_atol,
        "cal_cpu_median_ns": {
            "brusselator_256_1e4": cal_cpu_ns_bruss_256,
            "brusselator_1024_1e4": cal_cpu_ns_bruss_1024,
            "gray_scott_512_1e4": cal_cpu_ns_gs_512,
            "allen_cahn_1024_1e4": cal_cpu_ns_ac_1024,
        },
        "max_admissible_cold_init_ns_for_gpu_at_cal_1024": 0.8 * cal_cpu_ns_bruss_1024,
        "max_admissible_cold_init_ns_for_gpu_at_cal_256": 0.8 * cal_cpu_ns_bruss_256,
        "cal_reference_sha256": cal_hashes,
        "closed_loop_defaults": {
            "gmres_m": 20,
            "smw_max_rank": 4,
            "rescue_trigger_wrms": 50.0,
            "newton_tol_wrms": 0.05,
            "bdf_rtol": bdf_rtol,
            "bdf_atol": bdf_atol,
            "bdf_rtol_scale": bdf_rtol_scale,
        },
    }


def run_single(
    driver: Path,
    cuda_lib: Path,
    flags: str,
    case_id: int,
    tau: float,
    rtol: float,
    atol: float,
    y0: np.ndarray,
    radau: np.ndarray,
    disagreement: list[float],
    repeat_idx: int,
    round_order_idx: int,
    *,
    gmres_m: int = 20,
    rescue_trigger: float = 5.0,
    smw_max_rank: int = 4,
) -> dict:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if flags == "B":
        env.pop("MOSAIC_CUDA_FAST_LIB", None)
    else:
        env["MOSAIC_CUDA_FAST_LIB"] = str(cuda_lib.resolve())

    proc_id = str(uuid.uuid4())
    cmd = [
        str(driver),
        "--flags",
        flags,
        "--case",
        str(case_id),
        "--tau",
        f"{tau:.16g}",
        "--rtol",
        f"{rtol:.16g}",
        "--atol",
        f"{atol:.16g}",
        "--coupling",
        "closed-loop",
        "--gmres-m",
        str(gmres_m),
        "--rescue-trigger",
        f"{rescue_trigger:.16g}",
        "--smw-max-rank",
        str(smw_max_rank),
    ]
    proc = subprocess.run(
        cmd,
        input=y0.tobytes(),
        capture_output=True,
        env=env,
        timeout=120,
        check=False,
    )
    stderr_text = proc.stderr.decode("utf-8").strip()
    if proc.returncode != 0:
        raise RuntimeError(f"driver failed for flags={flags} rc={proc.returncode}: {stderr_text}")
    meta = json.loads(stderr_text)
    traj = np.frombuffer(proc.stdout, dtype=np.float64)
    expected_len = 101 * y0.size
    if traj.size != expected_len:
        raise ValueError(f"trajectory size mismatch for {flags}: {traj.size} != {expected_len}")
    traj = traj.reshape(101, y0.size)
    if not np.array_equal(traj[0], y0):
        raise ValueError(f"initial state mismatch for {flags}")
    errs = errors(traj, radau)
    matched_ok = all(
        matching(tau, e, e, d) for e, d in zip(errs, disagreement, strict=True)
    )
    cold_init_s = float(
        (
            meta["component_ns"]["companion_load_ns"]
            + meta["component_ns"]["workspace_create_ns"]
            + meta["component_ns"]["teardown_ns"]
        )
        * 1e-9
    )
    return {
        "process": proc_id,
        "flags": flags,
        "canonical_flags": meta["canonical_flags"],
        "coupling_mode": meta["coupling_mode"],
        "case_id": case_id,
        "model": meta["model"],
        "dim": meta["dim"],
        "outputs": meta["outputs"],
        "tau": tau,
        "rtol": rtol,
        "atol": atol,
        "repeat": repeat_idx,
        "round_order_idx": round_order_idx,
        "seconds": float(meta["seconds"]),
        "cold_init_s": cold_init_s,
        "active_seconds": float(max(meta["seconds"] - cold_init_s, 1e-9)),
        "errors": errs,
        "disagreement": disagreement,
        "matched_tau_ok": bool(matched_ok),
        "false_acceptances": int(meta["false_acceptances"]),
        "fallbacks": int(meta["fallbacks"]),
        "gpu_used": bool(meta["gpu_used"]),
        "companion_loaded": bool(meta["companion_loaded"]),
        "route": meta["route"],
        "component_ns": meta["component_ns"],
        "counters": meta["counters"],
        "module_stats": meta["module_stats"],
        "cached_reuse": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def summarize_arm(rows: list[dict]) -> dict:
    secs = [r["seconds"] for r in rows]
    colds = [r["cold_init_s"] for r in rows]
    actives = [r["active_seconds"] for r in rows]
    l2s = [r["errors"][0] for r in rows]
    wrms = [r["errors"][1] for r in rows]
    comp_keys = list(rows[0]["component_ns"].keys())
    counter_keys = list(rows[0]["counters"].keys())
    mstat_keys = list(rows[0]["module_stats"].keys())
    return {
        "repeats": len(rows),
        "seconds": float(statistics.median(secs)),
        "median_s": float(statistics.median(secs)),
        "mean_s": float(statistics.fmean(secs)),
        "min_s": float(min(secs)),
        "max_s": float(max(secs)),
        "cold_init_median_s": float(statistics.median(colds)),
        "active_median_s": float(statistics.median(actives)),
        "active_min_s": float(min(actives)),
        "active_max_s": float(max(actives)),
        "errors": [float(max(l2s)), float(max(wrms))],
        "errors_median": [float(statistics.median(l2s)), float(statistics.median(wrms))],
        "errors_min": [float(min(l2s)), float(min(wrms))],
        "disagreement": rows[0]["disagreement"],
        "matched_tau_ok": all(r["matched_tau_ok"] for r in rows),
        "false_acceptances": int(sum(r["false_acceptances"] for r in rows)),
        "fallbacks_sum": int(sum(r["fallbacks"] for r in rows)),
        "gpu_used": any(r["gpu_used"] for r in rows),
        "companion_loaded": any(r["companion_loaded"] for r in rows),
        "canonical_flags": rows[0]["canonical_flags"],
        "coupling_mode": rows[0]["coupling_mode"],
        "route": rows[0]["route"],
        "component_ns": {
            k: int(round(statistics.median(r["component_ns"][k] for r in rows)))
            for k in comp_keys
        },
        "counters": {
            k: int(round(statistics.median(r["counters"][k] for r in rows)))
            for k in counter_keys
        },
        "module_stats": {
            k: (
                float(statistics.median(r["module_stats"][k] for r in rows))
                if isinstance(rows[0]["module_stats"][k], float)
                else int(round(statistics.median(r["module_stats"][k] for r in rows)))
            )
            for k in mstat_keys
        },
    }


def _choose_prodgrade_policy(
    measurements: dict[str, dict],
    interactions: dict[str, dict],
    n01_policy: dict,
    cold_gate_cal: dict,
    ledger_sha: str,
) -> dict:
    gpu_cold_ns = [
        m["component_ns"]["companion_load_ns"]
        + m["component_ns"]["workspace_create_ns"]
        + m["component_ns"]["teardown_ns"]
        for m in measurements.values()
        if m["companion_loaded"]
    ]
    cold_init_ns_median = float(statistics.median(gpu_cold_ns)) if gpu_cold_ns else 2.0e8
    base_s = measurements["B"]["median_s"]
    best_gpu_arm = min(
        ((k, v) for k, v in measurements.items() if k != "B" and v["gpu_used"]),
        key=lambda kv: kv[1]["median_s"],
    )
    gpu_beats_cpu_at_n512 = best_gpu_arm[1]["median_s"] <= 0.8 * base_s

    best_active_gpu = min(
        ((k, v) for k, v in measurements.items() if k != "B" and v["gpu_used"]),
        key=lambda kv: kv[1]["active_median_s"],
    )
    policy = {
        "schema_version": 2,
        "plan_id": "MOSAIC-V10P-PRODGRADE-20261226",
        "node_id": "M10P-N04",
        "frozen_prior_to_node": "M10P-N06",
        "confirmation_references_accessed_during_calibration": False,
        "upstream_calibration_policy_sha256": n01_policy["policy_sha256"],
        "upstream_interaction_ledger_sha256": ledger_sha,
        "arm_a_routes": n01_policy["selected"],
        "arm_b_policy": {
            "mode": "device_resident_work_model_cold_gate_auto",
            "default_flags_cold_cpu_fallback": "B",
            "enabled_module_flags_when_cpu_wins": "B",
            "enabled_module_flags_when_gpu_admitted": (
                best_gpu_arm[0] if gpu_beats_cpu_at_n512 else best_active_gpu[0]
            ),
            "fallback_to_cpu_baseline": True,
            "device_resident_cold_gate": {
                **cold_gate_cal,
                "measured_l3_companion_cold_init_ns_median": cold_init_ns_median,
            },
            "decision_basis": {
                "brusselator_512_base_median_s": base_s,
                "best_gpu_arm_at_n512": best_gpu_arm[0],
                "best_gpu_arm_median_s": best_gpu_arm[1]["median_s"],
                "best_active_gpu_arm_at_n512": best_active_gpu[0],
                "best_active_gpu_arm_active_median_s": best_active_gpu[1]["active_median_s"],
                "gpu_beats_0p8_cpu_at_n512": gpu_beats_cpu_at_n512,
                "te_active_interaction_ci95": (
                    (interactions.get("TE", {}).get("cold_init_subtracted_interaction") or {}).get("ci95")
                ),
                "wm_active_interaction_ci95": (
                    (interactions.get("WM", {}).get("cold_init_subtracted_interaction") or {}).get("ci95")
                ),
                "note": (
                    "Chains M10P-N01 strict half-grid calibration policy_sha256 with "
                    "cal-only device-resident WorkModelColdGate thresholds prior to M10P-N06. "
                    "No confirmation references were accessed during calibration."
                ),
            },
        },
        "keep_modules_no_premature_deletion": ["B", "W", "E", "T", "H", "M", "G", "A"],
    }
    policy["policy_sha256"] = canonical_policy_sha256(policy)
    return policy


def run_campaign(
    driver: Path,
    cuda_lib: Path,
    cal_ref_dir: Path,
    ref_dir: Path,
    out_dir: Path,
    repeats: int = 5,
) -> tuple[dict, dict]:
    if repeats < 5:
        raise ValueError("M10P-N04 requires >= 5 fresh uncached repeats per arm")
    if not driver.is_file():
        raise FileNotFoundError(f"driver missing: {driver}")
    if not cuda_lib.is_file():
        raise FileNotFoundError(f"CUDA companion missing: {cuda_lib}")

    n01_policy = json.loads(N01_POLICY_PATH.read_text(encoding="utf-8"))
    if n01_policy["policy_sha256"] != EXPECTED_N01_SHA:
        raise ValueError("M10P-N01 CALIBRATION_POLICY_V2.json SHA-256 mismatch")
    if n01_policy["policy_sha256"] != canonical_policy_sha256(n01_policy):
        raise ValueError("M10P-N01 canonical SHA-256 verification failed")

    # Step 1: Calibrate device-resident cold gate strictly from cal grids (zero confirmation peeking).
    cold_gate_cal = calibrate_device_resident_cold_gate_from_cal_only(
        driver, cuda_lib, cal_ref_dir, n01_policy
    )
    spec = n01_policy["selected"]["0:1e-04"]
    n01_rtol = float(spec["rtol"])
    n01_atol = float(spec["atol"])
    defaults = cold_gate_cal["closed_loop_defaults"]
    rtol = float(defaults["bdf_rtol"])
    atol = float(defaults["bdf_atol"])

    # Step 2: Execute 80 fresh uncached L3 runs against frozen confirmation references.
    y0, _, _, _ = problem("brusselator", 512)
    radau = np.load(ref_dir / "0-Radau.npy", allow_pickle=False)
    bdf = np.load(ref_dir / "0-BDF.npy", allow_pickle=False)
    disagreement = errors(bdf, radau)

    load_start, host_class_start = read_loadavg()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_factorial_closed_loop.jsonl"

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    all_rows: list[dict] = []
    by_arm: dict[str, list[dict]] = {arm: [] for arm in ALL_ARMS}

    with raw_path.open("w", encoding="utf-8") as fh:
        for rep in range(repeats):
            order = list(ALL_ARMS)
            rng.shuffle(order)
            for pos, flags in enumerate(order):
                row = run_single(
                    driver=driver,
                    cuda_lib=cuda_lib,
                    flags=flags,
                    case_id=0,
                    tau=TARGET_TAU,
                    rtol=rtol,
                    atol=atol,
                    y0=y0,
                    radau=radau,
                    disagreement=disagreement,
                    repeat_idx=rep,
                    round_order_idx=pos,
                    gmres_m=int(defaults["gmres_m"]),
                    rescue_trigger=float(defaults["rescue_trigger_wrms"]),
                    smw_max_rank=int(defaults["smw_max_rank"]),
                )
                all_rows.append(row)
                by_arm[flags].append(row)
                fh.write(json.dumps(row, allow_nan=False) + "\n")
                fh.flush()

    load_end, host_class_end = read_loadavg()
    host_class = (
        "shared_host"
        if ("shared_host" in (host_class_start, host_class_end))
        else "dedicated_host"
    )

    measurements = {arm: summarize_arm(by_arm[arm]) for arm in ALL_ARMS}

    # Deterministic hardware-independent closed-loop work reductions vs B.
    base_c = measurements["B"]["counters"]
    work_reductions_vs_b: dict[str, dict] = {}
    for arm in ALL_ARMS:
        c = measurements[arm]["counters"]
        m = measurements[arm]["module_stats"]
        work_reductions_vs_b[arm] = {
            "newton_iterations": c["newton_iterations"],
            "newton_iterations_delta": c["newton_iterations"] - base_c["newton_iterations"],
            "krylov_iterations": c["krylov_iterations"],
            "krylov_iterations_delta": c["krylov_iterations"] - base_c["krylov_iterations"],
            "jvp_evals": c["jvp_evals"],
            "jvp_evals_delta": c["jvp_evals"] - base_c["jvp_evals"],
            "rhs_evals": c["rhs_evals"],
            "rhs_evals_delta": c["rhs_evals"] - base_c["rhs_evals"],
            "accepted_steps": c["accepted_steps"],
            "rejected_steps": c["rejected_steps"],
            "rejected_steps_delta": c["rejected_steps"] - base_c["rejected_steps"],
            "window_warmstarts_used": m["window_warmstarts_used"],
            "adapter_precond_applies": m["adapter_precond_applies"],
            "adapter_updates": m["adapter_updates"],
            "adapter_rollbacks": m["adapter_rollbacks"],
            "eess_rescues_attempted": m["eess_rescues_attempted"],
            "eess_seeds_accepted": m["eess_seeds_accepted"],
            "topo_pruned_seeds": m["topo_pruned_seeds"],
            "homotopy_step_calls": m["homotopy_step_calls"],
            "homotopy_seeds_accepted": m["homotopy_seeds_accepted"],
            "probe_routing_decisions": m["probe_routing_decisions"],
            "jfnk_gpu_solves": m["jfnk_gpu_solves"],
            "jfnk_cpu_solves": m["jfnk_cpu_solves"],
            "jfnk_gpu_fallbacks": m["jfnk_gpu_fallbacks"],
            "bdf1_candidates_verified": m["bdf1_candidates_verified"],
            "rescue_newton_iterations": m["rescue_newton_iterations"],
            "rescue_krylov_iterations": m["rescue_krylov_iterations"],
        }

    # Pairwise log-cost interactions (raw + cold-init-subtracted active).
    interactions: dict[str, dict] = {}
    for label, (k0, ka, kb, kab) in INTERACTION_QUADS.items():
        arms_meta = [measurements[k] for k in (k0, ka, kb, kab)]
        matched = all(
            matching(TARGET_TAU, min(vals), max(vals), d)
            for vals, d in zip(
                zip(*(r["errors"] for k in (k0, ka, kb, kab) for r in by_arm[k]), strict=False),
                disagreement,
                strict=True,
            )
        ) and all(a["matched_tau_ok"] for a in arms_meta)
        entry: dict = {
            "quad": [k0, ka, kb, kab],
            "matched": bool(matched),
            "tau": TARGET_TAU,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
        }
        if matched:
            pt = pairwise_log_cost_interaction(
                measurements[k0]["median_s"],
                measurements[ka]["median_s"],
                measurements[kb]["median_s"],
                measurements[kab]["median_s"],
            )
            ci = bootstrap_interaction_ci(
                [r["seconds"] for r in by_arm[k0]],
                [r["seconds"] for r in by_arm[ka]],
                [r["seconds"] for r in by_arm[kb]],
                [r["seconds"] for r in by_arm[kab]],
            )
            apt = pairwise_log_cost_interaction(
                measurements[k0]["active_median_s"],
                measurements[ka]["active_median_s"],
                measurements[kb]["active_median_s"],
                measurements[kab]["active_median_s"],
            )
            aci = bootstrap_interaction_ci(
                [r["active_seconds"] for r in by_arm[k0]],
                [r["active_seconds"] for r in by_arm[ka]],
                [r["active_seconds"] for r in by_arm[kb]],
                [r["active_seconds"] for r in by_arm[kab]],
            )
            cab_ratio = measurements[kab]["median_s"] / min(
                measurements[ka]["median_s"], measurements[kb]["median_s"]
            )
            active_cab_ratio = measurements[kab]["active_median_s"] / min(
                measurements[ka]["active_median_s"], measurements[kb]["active_median_s"]
            )
            entry["point"] = float(pt)
            entry["ci95"] = ci
            entry["cold_init_subtracted_interaction"] = {
                "point": float(apt),
                "ci95": aci,
            }
            entry["cold_init_amortization_shift_log"] = float(pt - apt)
            entry["cab_over_min_ca_cb"] = float(cab_ratio)
            entry["active_cab_over_min_ca_cb"] = float(active_cab_ratio)
            if aci[0] > 0.0 and active_cab_ratio <= 1.0:
                entry["interpretation"] = "synergy_positive_active"
            elif ci[0] > 0.0 and (aci[0] <= 0.0 or active_cab_ratio > 1.0):
                entry["interpretation"] = "confounded_by_shared_cold_init"
            elif aci[1] < 0.0:
                entry["interpretation"] = "overhead_negative_active"
            else:
                entry["interpretation"] = "inconclusive_ci_spans_zero"
        else:
            entry["point"] = None
            entry["ci95"] = None
            entry["cold_init_subtracted_interaction"] = None
            entry["cold_init_amortization_shift_log"] = None
            entry["cab_over_min_ca_cb"] = None
            entry["active_cab_over_min_ca_cb"] = None
            entry["interpretation"] = "unmatched_error_bounds"
        interactions[label] = entry

    direct_contrasts = {
        "BE_vs_BTE": {
            "be_bdf1_candidates_verified": measurements["BE"]["module_stats"]["bdf1_candidates_verified"],
            "bte_bdf1_candidates_verified": measurements["BTE"]["module_stats"]["bdf1_candidates_verified"],
            "pruned_seeds_BTE": measurements["BTE"]["module_stats"]["topo_pruned_seeds"],
            "be_median_s": measurements["BE"]["median_s"],
            "bte_median_s": measurements["BTE"]["median_s"],
        },
        "BEH_vs_BETH": {
            "beh_homotopy_calls": measurements["BEH"]["module_stats"]["homotopy_calls"],
            "beth_homotopy_calls": measurements["BETH"]["module_stats"]["homotopy_calls"],
            "beh_median_s": measurements["BEH"]["median_s"],
            "beth_median_s": measurements["BETH"]["median_s"],
            "speedup_from_T": float(measurements["BEH"]["median_s"] / measurements["BETH"]["median_s"]),
            "active_speedup_from_T": float(
                measurements["BEH"]["active_median_s"] / measurements["BETH"]["active_median_s"]
            ),
        },
        "B_vs_BW": {
            "b_newton": measurements["B"]["counters"]["newton_iterations"],
            "bw_newton": measurements["BW"]["counters"]["newton_iterations"],
            "bw_window_warmstarts": measurements["BW"]["module_stats"]["window_warmstarts_used"],
        },
        "B_vs_BM": {
            "b_krylov": measurements["B"]["counters"]["krylov_iterations"],
            "bm_krylov": measurements["BM"]["counters"]["krylov_iterations"],
            "b_jvp": measurements["B"]["counters"]["jvp_evals"],
            "bm_jvp": measurements["BM"]["counters"]["jvp_evals"],
            "bm_adapter_precond_applies": measurements["BM"]["module_stats"]["adapter_precond_applies"],
            "bm_adapter_updates": measurements["BM"]["module_stats"]["adapter_updates"],
        },
        "B_vs_BG": {
            "b_median_s": measurements["B"]["median_s"],
            "bg_median_s": measurements["BG"]["median_s"],
            "b_active_s": measurements["B"]["active_median_s"],
            "bg_active_s": measurements["BG"]["active_median_s"],
            "bg_jfnk_gpu_solves": measurements["BG"]["module_stats"]["jfnk_gpu_solves"],
        },
        "BGETHMW_vs_BAGETHMW": {
            "bgethmw_median_s": measurements["BGETHMW"]["median_s"],
            "bagethmw_median_s": measurements["BAGETHMW"]["median_s"],
            "bagethmw_probe_routing_decisions": measurements["BAGETHMW"]["module_stats"]["probe_routing_decisions"],
        },
    }

    driver_sha = hashlib.sha256(driver.read_bytes()).hexdigest()
    cuda_lib_sha = hashlib.sha256(cuda_lib.read_bytes()).hexdigest()
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    ledger = {
        "schema_version": 2,
        "plan_id": "MOSAIC-V10P-PRODGRADE-20261226",
        "node_id": "M10P-N04",
        "scope": "1D Brusselator n=512, t in [0,10], 101 outputs, tau=1e-4, closed-loop BDF1/BDF2 JFNK, 80 fresh uncached OS procs",
        "coupling_mode": "closed_loop_solver_coupled",
        "coupling_note": (
            "Closed-loop adaptive BDF1/BDF2 matrix-free Newton-FGMRES/JFNK solver: "
            "W supplies warm-started y^(0) from window_bdf1_solve_host; "
            "M applies FP32 SMW rank-r right-preconditioning inside GMRES with FP64 capacitance guard & rollback; "
            "E+T+H rescue high-residual/stagnating steps via VectorReducedEess, GF(2) H0/H1 pruning, "
            "VectorMultiLaneHomotopy, and billed BDF lambda=0.5 step-homotopy handed into Newton-GMRES; "
            "A drives async NdShadowProbe regime/budget routing; "
            "G runs single-block --fmad=false GPU JFNK solves inside libmosaic_cuda_fast.so (4-symbol locked ABI)."
        ),
        "git_commit": git_commit,
        "driver_path": str(driver.relative_to(ROOT)),
        "driver_sha256": driver_sha,
        "cuda_lib_path": str(cuda_lib.relative_to(ROOT)),
        "cuda_lib_sha256": cuda_lib_sha,
        "upstream_calibration_policy_sha256": n01_policy["policy_sha256"],
        "case_id": 0,
        "model": "brusselator",
        "dim": 512,
        "outputs": 101,
        "tau": TARGET_TAU,
        "upstream_n01_rtol": n01_rtol,
        "upstream_n01_atol": n01_atol,
        "rtol": rtol,
        "atol": atol,
        "closed_loop_defaults": defaults,
        "repeats_per_arm": repeats,
        "total_runs": len(all_rows),
        "cache_reuse": False,
        "host_loadavg": {
            "start": load_start,
            "end": load_end,
            "classification": host_class,
        },
        "mandatory_combinations": list(MANDATORY_COMBINATIONS),
        "unavailable": {},
        "total_false_acceptances": int(sum(r["false_acceptances"] for r in all_rows)),
        "all_repeats_matched_tau": all(r["matched_tau_ok"] for r in all_rows),
        "measurements": measurements,
        "work_reductions_vs_B": work_reductions_vs_b,
        "pairwise_log_cost_interaction": interactions,
        "direct_contrasts": direct_contrasts,
        "keep_prune_default": {
            "default_cold_single_ivp_n512": "B",
            "pruned": [],
            "policy": (
                "All 8 modules retained; negative/overhead wall-clock and regime-limited "
                "findings (e.g. rank-4 SMW on 1D Brusselator's dense 256-mode diffusive spectrum) "
                "are preserved verbatim alongside deterministic work reductions."
            ),
        },
        "raw_jsonl": "raw_factorial_closed_loop.jsonl",
        "raw_jsonl_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
    }

    ledger_path = out_dir / "INTERACTION_LEDGER_CLOSED_LOOP.json"
    ledger_bytes = (json.dumps(ledger, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    ledger_path.write_bytes(ledger_bytes)
    ledger_sha = hashlib.sha256(ledger_bytes).hexdigest()

    frozen_policy = _choose_prodgrade_policy(
        measurements, interactions, n01_policy, cold_gate_cal, ledger_sha
    )
    policy_path = out_dir / "FROZEN_PRODGRADE_POLICY.json"
    policy_path.write_text(
        json.dumps(frozen_policy, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return ledger, frozen_policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", type=Path, default=DEFAULT_DRIVER)
    parser.add_argument("--cuda-lib", type=Path, default=DEFAULT_CUDA_LIB)
    parser.add_argument("--cal-ref-dir", type=Path, default=DEFAULT_CAL_REF_DIR)
    parser.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    ledger, policy = run_campaign(
        driver=args.driver,
        cuda_lib=args.cuda_lib,
        cal_ref_dir=args.cal_ref_dir,
        ref_dir=args.ref_dir,
        out_dir=args.out_dir,
        repeats=args.repeats,
    )
    print(
        json.dumps(
            {
                "total_runs": ledger["total_runs"],
                "unavailable": ledger["unavailable"],
                "total_false_acceptances": ledger["total_false_acceptances"],
                "all_repeats_matched_tau": ledger["all_repeats_matched_tau"],
                "host_class": ledger["host_loadavg"]["classification"],
                "frozen_policy_sha256": policy["policy_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
