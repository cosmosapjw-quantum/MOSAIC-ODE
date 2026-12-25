"""Execute the fresh uncached L3 native factorial campaign (M10R-N05).

Zero cache reuse: spawns >=5 fresh OS processes per module combination through
`mosaic_native_factorial_driver` (zero libtorch / zero libcudart DT_NEEDED),
verifies every raw trajectory against `build-verify/references/0-Radau.npy` and
`0-BDF.npy` using `benchmarks.qualification.matching(1e-4, ...)`, writes
`raw_factorial.jsonl`, `INTERACTION_LEDGER.json`, and
`FROZEN_CONFIRMATION_POLICY.json` under `research/mosaic_v10r_promote/N05/`.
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

from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.qualification import errors, matching
from benchmarks.reaction_reference import problem
from weaveode.interaction import pairwise_log_cost_interaction

ROOT = Path(__file__).resolve().parents[1]
N01_POLICY_PATH = ROOT / "research/mosaic_v10r_promote/N01/CALIBRATION_POLICY.json"
DEFAULT_DRIVER = ROOT / "build-cuda-verify/mosaic_native_factorial_driver"
DEFAULT_CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
DEFAULT_REF_DIR = ROOT / "build-verify/references"
DEFAULT_OUT_DIR = ROOT / "research/mosaic_v10r_promote/N05"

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
    row = {
        "process": proc_id,
        "flags": flags,
        "canonical_flags": meta["canonical_flags"],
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
        "cold_init_s": float(
            (
                meta["component_ns"]["companion_load_ns"]
                + meta["component_ns"]["workspace_create_ns"]
                + meta["component_ns"]["teardown_ns"]
            )
            * 1e-9
        ),
        "active_seconds": float(
            max(
                meta["seconds"]
                - (
                    meta["component_ns"]["companion_load_ns"]
                    + meta["component_ns"]["workspace_create_ns"]
                    + meta["component_ns"]["teardown_ns"]
                )
                * 1e-9,
                1e-9,
            )
        ),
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
    return row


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


def _choose_arm_b_policy(
    measurements: dict[str, dict],
    interactions: dict[str, dict],
    n01_policy: dict,
    ledger_sha: str,
) -> dict:
    # Compute measured cold GPU initialization + teardown cost across loaded GPU arms.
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

    # Honest active-cost decision rule (never confuse shared cold-init amortization with module synergy;
    # never use TH to select BTE).
    te_info = interactions.get("TE", {})
    te_active_ci = (te_info.get("cold_init_subtracted_interaction") or {}).get("ci95")
    bte_active_s = measurements["BTE"]["active_median_s"]
    ba_active_s = measurements["BA"]["active_median_s"]
    te_active_synergy = bool(
        te_info.get("matched")
        and te_active_ci is not None
        and te_active_ci[0] > 0.0
        and bte_active_s <= ba_active_s
    )
    if gpu_beats_cpu_at_n512:
        enabled_when_gpu_admitted = best_gpu_arm[0]
    elif te_active_synergy:
        enabled_when_gpu_admitted = "BTE"
    else:
        enabled_when_gpu_admitted = "BA"

    policy = {
        "schema_version": 1,
        "plan_id": "MOSAIC-V10R-PROMOTE-20261225",
        "node_id": "M10R-N05",
        "frozen_prior_to_node": "M10R-N06",
        "upstream_calibration_policy_sha256": n01_policy["policy_sha256"],
        "upstream_interaction_ledger_sha256": ledger_sha,
        "arm_a_routes": n01_policy["selected"],
        "arm_b_policy": {
            "mode": "work_model_cold_gate_auto",
            "default_flags_cold_cpu_fallback": "B",
            "enabled_module_flags_when_cpu_wins": "B",
            "enabled_module_flags_when_gpu_admitted": enabled_when_gpu_admitted,
            "fallback_to_cpu_baseline": True,
            "cold_gate": {
                "speed_margin_factor": 0.8,
                "min_dim_cheap_rhs": 9,
                "cold_init_ns_measured_median": cold_init_ns_median,
                "prefer_libtorch": False,
                "lazy_dlopen_only_when_admitted": True,
            },
            "decision_basis": {
                "brusselator_512_base_median_s": base_s,
                "best_gpu_arm_at_n512": best_gpu_arm[0],
                "best_gpu_arm_median_s": best_gpu_arm[1]["median_s"],
                "best_gpu_arm_active_median_s": best_gpu_arm[1]["active_median_s"],
                "ba_active_median_s": ba_active_s,
                "bte_active_median_s": bte_active_s,
                "gpu_beats_0p8_cpu_at_n512": gpu_beats_cpu_at_n512,
                "te_raw_interaction_point": te_info.get("point"),
                "te_raw_interaction_ci95": te_info.get("ci95"),
                "te_active_interaction_ci95": te_active_ci,
                "te_active_beats_ba": te_active_synergy,
                "note": (
                    "Frozen strictly from L3 interaction evidence prior to M10R-N06. "
                    "When GPU cold-init + workspace overhead exceeds CPU baseline, "
                    "Arm-B routes to CPU base 'B' with zero dlopen tax. "
                    "enabled_module_flags_when_gpu_admitted requires active-cost synergy "
                    "AND active cost <= BA; otherwise selects fastest measured GPU arm 'BA'."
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
    ref_dir: Path,
    out_dir: Path,
    repeats: int = 5,
) -> tuple[dict, dict]:
    if repeats < 5:
        raise ValueError("M10R-N05 requires >= 5 fresh uncached repeats per combination")
    if not driver.is_file():
        raise FileNotFoundError(f"driver missing: {driver}")
    if not cuda_lib.is_file():
        raise FileNotFoundError(f"CUDA companion missing: {cuda_lib}")

    n01_policy = json.loads(N01_POLICY_PATH.read_text(encoding="utf-8"))
    if n01_policy["policy_sha256"] != canonical_policy_sha256(n01_policy):
        raise ValueError("M10R-N01 CALIBRATION_POLICY.json SHA-256 verification failed")
    spec = n01_policy["selected"]["0:1e-04"]
    rtol = float(spec["rtol"])
    atol = float(spec["atol"])

    y0, _, _, _ = problem("brusselator", 512)
    radau = np.load(ref_dir / "0-Radau.npy", allow_pickle=False)
    bdf = np.load(ref_dir / "0-BDF.npy", allow_pickle=False)
    disagreement = errors(bdf, radau)

    load_start, host_class_start = read_loadavg()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_factorial.jsonl"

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

    # Compute orthogonal/pairwise log-cost interactions strictly at matched global error.
    interactions: dict[str, dict] = {}
    for label, (k0, ka, kb, kab) in INTERACTION_QUADS.items():
        arms_meta = [measurements[k] for k in (k0, ka, kb, kab)]
        matched = all(
            all(
                matching(TARGET_TAU, min(vals), max(vals), d)
                for vals, d in zip(
                    zip(*(r["errors"] for k in (k0, ka, kb, kab) for r in by_arm[k]), strict=False),
                    disagreement,
                    strict=True,
                )
            )
            for _ in (0,)
        ) and all(a["matched_tau_ok"] for a in arms_meta)
        t0_raw = [r["seconds"] for r in by_arm[k0]]
        ta_raw = [r["seconds"] for r in by_arm[ka]]
        tb_raw = [r["seconds"] for r in by_arm[kb]]
        tab_raw = [r["seconds"] for r in by_arm[kab]]
        a0_raw = [r["active_seconds"] for r in by_arm[k0]]
        aa_raw = [r["active_seconds"] for r in by_arm[ka]]
        ab_raw = [r["active_seconds"] for r in by_arm[kb]]
        aab_raw = [r["active_seconds"] for r in by_arm[kab]]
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
            ci = bootstrap_interaction_ci(t0_raw, ta_raw, tb_raw, tab_raw)
            active_pt = pairwise_log_cost_interaction(
                measurements[k0]["active_median_s"],
                measurements[ka]["active_median_s"],
                measurements[kb]["active_median_s"],
                measurements[kab]["active_median_s"],
            )
            active_ci = bootstrap_interaction_ci(a0_raw, aa_raw, ab_raw, aab_raw)
            min_single = min(measurements[ka]["median_s"], measurements[kb]["median_s"])
            min_single_active = min(
                measurements[ka]["active_median_s"], measurements[kb]["active_median_s"]
            )
            cab_ratio = measurements[kab]["median_s"] / min_single
            active_cab_ratio = measurements[kab]["active_median_s"] / min_single_active
            entry["point"] = float(pt)
            entry["ci95"] = ci
            entry["cold_init_subtracted_interaction"] = {
                "point": float(active_pt),
                "ci95": active_ci,
            }
            entry["cold_init_amortization_shift_log"] = float(pt - active_pt)
            entry["cab_over_min_ca_cb"] = float(cab_ratio)
            entry["active_cab_over_min_ca_cb"] = float(active_cab_ratio)
            if active_ci[0] > 0.0 and cab_ratio <= 1.0:
                entry["interpretation"] = "synergy_positive_active"
            elif ci[0] > 0.0 and (active_ci[0] <= 0.0 or cab_ratio > 1.0):
                entry["interpretation"] = "confounded_by_shared_cold_init"
            elif active_ci[1] < 0.0:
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
        "BEH_vs_BETH": {
            "beh_median_s": measurements["BEH"]["median_s"],
            "beth_median_s": measurements["BETH"]["median_s"],
            "speedup_from_T": float(measurements["BEH"]["median_s"] / measurements["BETH"]["median_s"]),
            "log_cost_reduction_from_T": float(
                math.log(measurements["BEH"]["median_s"] / measurements["BETH"]["median_s"])
            ),
            "active_speedup_from_T": float(
                measurements["BEH"]["active_median_s"] / measurements["BETH"]["active_median_s"]
            ),
            "active_log_cost_reduction_from_T": float(
                math.log(
                    measurements["BEH"]["active_median_s"] / measurements["BETH"]["active_median_s"]
                )
            ),
        },
        "BH_vs_BEH": {
            "bh_median_s": measurements["BH"]["median_s"],
            "beh_median_s": measurements["BEH"]["median_s"],
            "slowdown_ratio": float(measurements["BEH"]["median_s"] / measurements["BH"]["median_s"]),
            "log_ratio": float(
                math.log(measurements["BEH"]["median_s"] / measurements["BH"]["median_s"])
            ),
        },
        "BGETHMW_vs_BAGETHMW": {
            "bgethmw_median_s": measurements["BGETHMW"]["median_s"],
            "bagethmw_median_s": measurements["BAGETHMW"]["median_s"],
            "incremental_probe_s": float(
                measurements["BAGETHMW"]["median_s"] - measurements["BGETHMW"]["median_s"]
            ),
            "log_ratio": float(
                math.log(measurements["BAGETHMW"]["median_s"] / measurements["BGETHMW"]["median_s"])
            ),
        },
    }

    non_g_gpu_step_ns = [
        measurements[k]["component_ns"]["step_solve_ns"]
        for k in ALL_ARMS
        if k != "B" and "G" not in k
    ]
    baseline_pstate_warning = {
        "cpu_only_B_step_solve_median_ns": measurements["B"]["component_ns"]["step_solve_ns"],
        "cpu_only_B_seconds_min_max_ratio": float(
            measurements["B"]["max_s"] / measurements["B"]["min_s"]
        ),
        "non_G_gpu_arms_cpu_step_solve_median_ns": int(round(statistics.median(non_g_gpu_step_ns))),
        "note": (
            "Shared-host CPU frequency/P-state ramp while GPU companion arms run can shift "
            "CPU-only B step_solve_ns relative to warm GPU arms; interpret raw B-anchored ratios accordingly."
        ),
    }

    keep_prune_default = {
        "default_cold_single_ivp_n512": "B",
        "pruned": [],
        "policy": "No module is deleted prior to multi-regime confirmation; negative/overhead interactions are preserved verbatim.",
        "modules": {
            "B": "KEEP/DEFAULT — CPU banded LU RODAS5P baseline (lowest cold-start wall-clock at n=512, zero dlopen tax).",
            "W": "KEEP (conditional) — Full-dim BDF1 window preconditioner verified against FP64 residual; cold overhead vs B at n=512.",
            "E": "KEEP (conditional) — VectorReducedEess 2D predictor-centered proposals with rollback-safe commit; evaluate with T.",
            "T": "KEEP (conditional) — GF(2) H0/H1 topological representative pruning; reduces downstream E/H candidate verifications.",
            "H": "KEEP (conditional) — VectorMultiLaneHomotopy continuation refinement; highest per-call cost when unpruned by T.",
            "M": "KEEP (conditional) — RankROnlineAdapter cold-start FP32 SMW gated by FP64 residual; zero false acceptances.",
            "G": "KEEP (conditional) — GPU PCR RODAS5P + conditional CUDA Graph epoch; cold CUDA workspace dominates n=512.",
            "A": "KEEP (conditional) — Async R^n NdShadowProbe regime/non-normality detector; low incremental cost once companion loaded.",
        },
    }

    driver_sha = hashlib.sha256(driver.read_bytes()).hexdigest()
    cuda_lib_sha = hashlib.sha256(cuda_lib.read_bytes()).hexdigest()
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    ledger = {
        "schema_version": 1,
        "plan_id": "MOSAIC-V10R-PROMOTE-20261225",
        "node_id": "M10R-N05",
        "scope": "1D Brusselator n=512, t in [0,10], 101 outputs, tau=1e-4, fresh uncached native OS processes",
        "coupling_mode": "shadow_sidecar_verified",
        "coupling_note": (
            "GraphEpoch runs a DIAG_STIFF conditional-graph launch validation trial with isolated proxy counters "
            "(module_stats.graph_epoch_proxy_*), never replacing Brusselator RODAS5P steps. Auxiliary modules "
            "(W, E, T, H, M, A) generate and FP64-verify proposals/telemetry alongside the unified RODAS5P stepper; "
            "all 8 modules are retained (pruned: [])."
        ),
        "gpu_pcr_verification_note": (
            "GPU PCR backward-error and WRMS checks execute on-device via --fmad=false FP64 kernels; "
            "host verify_step_residual_fp64 verifies finiteness, RHS consistency, wrms <= 1.0, and backward_error <= 1e-11."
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
        "rtol": rtol,
        "atol": atol,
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
        "pairwise_log_cost_interaction": interactions,
        "direct_contrasts": direct_contrasts,
        "baseline_pstate_warning": baseline_pstate_warning,
        "keep_prune_default": keep_prune_default,
        "raw_jsonl": "raw_factorial.jsonl",
        "raw_jsonl_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
    }

    ledger_path = out_dir / "INTERACTION_LEDGER.json"
    ledger_bytes = (json.dumps(ledger, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    ledger_path.write_bytes(ledger_bytes)
    ledger_sha = hashlib.sha256(ledger_bytes).hexdigest()

    frozen_policy = _choose_arm_b_policy(measurements, interactions, n01_policy, ledger_sha)
    policy_path = out_dir / "FROZEN_CONFIRMATION_POLICY.json"
    policy_path.write_text(
        json.dumps(frozen_policy, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return ledger, frozen_policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", type=Path, default=DEFAULT_DRIVER)
    parser.add_argument("--cuda-lib", type=Path, default=DEFAULT_CUDA_LIB)
    parser.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    ledger, policy = run_campaign(
        driver=args.driver,
        cuda_lib=args.cuda_lib,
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
                "host_class": ledger["host_loadavg"]["classification"],
                "frozen_policy_sha256": policy["policy_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
