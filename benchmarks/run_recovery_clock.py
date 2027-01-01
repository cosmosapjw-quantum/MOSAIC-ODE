"""P07 shared-host clock & abstain control runner for MOSAIC-RECOVERY-20270101.

Runs single-arm, non-overlapping cold subprocesses of the exact post-P06 binary
`build-verify/mosaic_cohort_cowork_v10p` on calibration case `cal-0`
(`dim=256`, `RODAS5P_BANDED`, `rtol=1e-6`, `atol=1e-8`, `--emit-step-fp 1`).

Across 3 short-window shared-host strata (explicitly labeled
`short_window_shared_host_strata`, NOT multi-hour/multi-day strata), executes:
  - 4 blocks of `A/A` (direct A vs direct A) per stratum = 12 blocks = 24 pairs = 48 arms
  - 4 blocks of `A/B_abstain` (direct A vs causal-gate abstain with nonexistent `.so`)
    per stratum = 12 blocks = 24 pairs = 48 arms
Total: 96 fresh cold processes with an empty `CUDA_CACHE_PATH` JIT dir per arm.

Never drops congested/noisy blocks. Never certifies a release.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
from scipy import __version__ as scipy_version
from scipy import stats

from benchmarks import step_oracle as oracle

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
EXPECTED_BINARY_SHA256 = "2548abf526beaa00a97b79bb93e8028a8040209216be32c480e56f149bc57310"
DEFAULT_SEED = 20270107
DEFAULT_STRATA = 3
DEFAULT_BLOCKS_PER_STRATUM = 4
DEFAULT_INTER_STRATUM_SLEEP_S = 15.0
DEFAULT_OUT_DIR = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P07")
DEFAULT_SUMMARY_PATH = ROOT / "research/production_recovery_20270101/P07/CLOCK.json"
NONEXISTENT_LIB = "/nonexistent/mosaic-no-companion.so"
STRATA_LABEL = "short_window_shared_host_strata"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CAL0_CASE = {
    "cell_id": "cal-0:1e-06",
    "cal_case": 0,
    "model": "brusselator",
    "dim": 256,
    "route": "RODAS5P_BANDED",
    "rtol": 1e-6,
    "atol": 1e-8,
    "outputs": 101,
    "emit_step_fp": 1,
}

PARENT_RECEIPTS = {
    "P03": "6c6b68e1be0a2918f62d30abaef0a3e692139d45680264e9fd005d2084437c74",
    "P06": "7e03d62db04d53f1c05b05f458c48cc93745854ece025e2e264fd1844dbe6755",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_binary_sha256(binary: Path, expected_sha256: str) -> str:
    require(binary.is_file(), f"binary missing: {binary}")
    actual = sha256_file(binary)
    require(
        actual == expected_sha256,
        f"binary SHA-256 mismatch: expected {expected_sha256}, got {actual}",
    )
    return actual


def read_meminfo_kb() -> dict[str, int | None]:
    mem: dict[str, int | None] = {"MemAvailable_kB": None, "MemTotal_kB": None}
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return mem
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            for key in ("MemAvailable", "MemTotal"):
                if line.startswith(f"{key}:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem[f"{key}_kB"] = int(parts[1])
    except (OSError, ValueError):
        pass
    return mem


def snapshot_host() -> dict[str, Any]:
    """Capture aggregate load, RAM, and GPU snapshot without demanding an idle host."""
    load1, load5, load15 = os.getloadavg()
    snap: dict[str, Any] = {
        "host": "shared",
        "utc": datetime.now(timezone.utc).isoformat(),
        "utc_ns": time.time_ns(),
        "loadavg": [float(load1), float(load5), float(load15)],
        "memory_kb": read_meminfo_kb(),
        "gpu": None,
    }
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total,clocks.gr,clocks.mem",
                    "--format=csv,noheader,nounits",
                ],
                timeout=5,
                check=True,
                text=True,
                capture_output=True,
            )
            gpus = []
            for line in proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 7:
                    gpus.append(
                        {
                            "name": parts[0],
                            "utilization_gpu_pct": int(parts[1]),
                            "memory_used_mib": int(parts[2]),
                            "memory_free_mib": int(parts[3]),
                            "memory_total_mib": int(parts[4]),
                            "clock_gr_mhz": int(parts[5]),
                            "clock_mem_mhz": int(parts[6]),
                        }
                    )
            snap["gpu"] = gpus
        except (OSError, ValueError, subprocess.SubprocessError):
            snap["gpu"] = None
    return snap


def make_schedule(
    seed: int = DEFAULT_SEED,
    n_strata: int = DEFAULT_STRATA,
    blocks_per_stratum: int = DEFAULT_BLOCKS_PER_STRATUM,
) -> list[dict[str, Any]]:
    """Deterministically plan strata, block types, and PCG64 AB/BA first orders.

    Within each stratum, schedules `blocks_per_stratum` blocks of `AA` and
    `blocks_per_stratum` blocks of `AB_abstain`, permuted with the same PCG64
    generator so both contrasts sample the same short time window.
    Each block consists of 2 adjacent pairs: `("AB", "BA")` or `("BA", "AB")`.
    """
    require(type(seed) is int and seed >= 0, "seed must be a non-negative int")
    require(type(n_strata) is int and n_strata >= 2, "n_strata must be >= 2")
    require(
        type(blocks_per_stratum) is int and blocks_per_stratum >= 2,
        "blocks_per_stratum must be >= 2",
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    schedule: list[dict[str, Any]] = []
    global_block_idx = {"AA": 0, "AB_abstain": 0}
    exec_seq = 0
    for stratum in range(n_strata):
        block_types = ["AA"] * blocks_per_stratum + ["AB_abstain"] * blocks_per_stratum
        perm = rng.permutation(len(block_types))
        ordered_types = [block_types[int(i)] for i in perm]
        local_idx = {"AA": 0, "AB_abstain": 0}
        for pos, contrast in enumerate(ordered_types):
            first_order = "AB" if int(rng.integers(2)) == 0 else "BA"
            pair_orders = ["AB", "BA"] if first_order == "AB" else ["BA", "AB"]
            schedule.append(
                {
                    "exec_seq": exec_seq,
                    "stratum": stratum,
                    "stratum_pos": pos,
                    "contrast": contrast,
                    "contrast_block_idx": global_block_idx[contrast],
                    "stratum_contrast_block_idx": local_idx[contrast],
                    "first_order": first_order,
                    "pair_orders": pair_orders,
                }
            )
            global_block_idx[contrast] += 1
            local_idx[contrast] += 1
            exec_seq += 1
    return schedule


def build_arm_command(
    binary: Path,
    contrast: str,
    slot: str,
    case: dict[str, Any] = CAL0_CASE,
    nonexistent_lib: str = NONEXISTENT_LIB,
) -> list[str]:
    """Build CLI command for a single arm (`A` or `B_abstain`)."""
    require(contrast in ("AA", "AB_abstain"), f"unknown contrast: {contrast}")
    require(slot in ("A", "B"), f"unknown slot: {slot}")
    arm = "A" if (contrast == "AA" or slot == "A") else "B"
    cmd = [
        str(binary),
        "--phase",
        "cold",
        "--arm",
        arm,
        "--cal-case",
        str(case["cal_case"]),
        "--route",
        str(case["route"]),
        "--rtol",
        repr(case["rtol"]),
        "--atol",
        repr(case["atol"]),
        "--emit-step-fp",
        str(case["emit_step_fp"]),
    ]
    if arm == "B":
        cmd += ["--cold-mode", "causal-gate", "--lib", nonexistent_lib]
    return cmd


def _is_real_pos(x: Any) -> bool:
    return type(x) in (int, float) and math.isfinite(float(x)) and float(x) > 0.0


def _student_t_ci(values: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    require(n >= 2, "need at least 2 observations for Student-t CI")
    require(np.isfinite(arr).all(), "non-finite value in CI input")
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    se = float(sd / math.sqrt(n))
    df = n - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    lo = float(mean - t_crit * se)
    hi = float(mean + t_crit * se)
    return {
        "n": n,
        "df": df,
        "t_crit_95": t_crit,
        "mean_log": mean,
        "sd_log": sd,
        "se_log": se,
        "ci95_log": [lo, hi],
        "ratio": float(math.exp(mean)),
        "ci95_ratio": [float(math.exp(lo)), float(math.exp(hi))],
        "includes_zero_log": bool(lo <= 0.0 <= hi),
        "includes_one_ratio": bool(math.exp(lo) <= 1.0 <= math.exp(hi)),
        "b": float(max(abs(lo), abs(hi))),
    }


def _bootstrap_ci_log(
    values: np.ndarray, seed: int = DEFAULT_SEED, reps: int = 10000
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.choice(arr, size=(reps, arr.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5], method="linear")
    return {
        "seed": seed,
        "reps": reps,
        "ci95_log": [float(lo), float(hi)],
        "ci95_ratio": [float(math.exp(lo)), float(math.exp(hi))],
    }


def lag1_autocorrelation(values: list[float] | np.ndarray) -> float | None:
    """Sample Pearson lag-1 autocorrelation across a contiguous series.

    Returns None when fewer than 3 points exist or variance is zero.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 3:
        return None
    require(np.isfinite(arr).all(), "non-finite value in autocorrelation input")
    x = arr[:-1]
    y = arr[1:]
    sx = float(x.std(ddof=0))
    sy = float(y.std(ddof=0))
    if sx == 0.0 or sy == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def lag1_autocorrelation_within_strata(
    blocks: list[dict[str, Any]], key: str
) -> float | None:
    """Within-stratum demeaned lag-1 autocorrelation pooled across adjacent same-contrast blocks."""
    xs: list[float] = []
    ys: list[float] = []
    by_stratum: dict[int, list[dict[str, Any]]] = {}
    for b in blocks:
        by_stratum.setdefault(int(b["stratum"]), []).append(b)
    for stratum in sorted(by_stratum):
        ordered = sorted(by_stratum[stratum], key=lambda r: int(r["stratum_pos"]))
        vals = np.asarray([float(r[key]) for r in ordered], dtype=np.float64)
        require(np.isfinite(vals).all(), "non-finite value in within-stratum autocorrelation")
        s_mean = float(vals.mean())
        centered = vals - s_mean
        for i in range(len(centered) - 1):
            xs.append(float(centered[i]))
            ys.append(float(centered[i + 1]))
    if len(xs) < 2:
        return None
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    if float(xa.std(ddof=0)) == 0.0 or float(ya.std(ddof=0)) == 0.0:
        return None
    return float(np.corrcoef(xa, ya)[0, 1])


def verify_aa_identity(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify 100% exact trajectory SHA-256, accepted steps, and step fingerprint for A/A."""
    require(len(blocks) > 0, "no A/A blocks to verify")
    traj_hashes: set[str] = set()
    raw_traj_hashes: set[str] = set()
    accepted_counts: set[int] = set()
    fingerprints: set[str] = set()
    arm_count = 0
    mismatches: list[str] = []

    for blk in blocks:
        for pair in blk["pairs"]:
            for slot in ("A", "B"):
                arm = pair["arms"][slot]
                arm_count += 1
                tsha = arm["traj_sha256"]
                rsha = arm["raw_traj_sha256"]
                acc = arm["accepted_steps"]
                fp = arm["step_fingerprint"]
                fps = arm["fp_steps"]
                if not (isinstance(tsha, str) and HEX64_RE.fullmatch(tsha)):
                    mismatches.append(f"blk{blk['contrast_block_idx']}-{pair['order']}-{slot}: invalid traj_sha256")
                if rsha != tsha:
                    mismatches.append(f"blk{blk['contrast_block_idx']}-{pair['order']}-{slot}: raw vs meta traj_sha256 mismatch")
                if not (type(acc) is int and acc > 0):
                    mismatches.append(f"blk{blk['contrast_block_idx']}-{pair['order']}-{slot}: invalid accepted_steps")
                if not (isinstance(fp, str) and HEX64_RE.fullmatch(fp)):
                    mismatches.append(f"blk{blk['contrast_block_idx']}-{pair['order']}-{slot}: invalid step_fingerprint")
                if fps != acc:
                    mismatches.append(f"blk{blk['contrast_block_idx']}-{pair['order']}-{slot}: fp_steps ({fps}) != accepted_steps ({acc})")
                traj_hashes.add(str(tsha))
                raw_traj_hashes.add(str(rsha))
                accepted_counts.add(int(acc) if type(acc) is int else -1)
                fingerprints.add(str(fp))

    if len(traj_hashes) != 1:
        mismatches.append(f"A/A traj_sha256 not unique: {sorted(traj_hashes)}")
    if len(raw_traj_hashes) != 1:
        mismatches.append(f"A/A raw_traj_sha256 not unique: {sorted(raw_traj_hashes)}")
    if len(accepted_counts) != 1:
        mismatches.append(f"A/A accepted_steps not unique: {sorted(accepted_counts)}")
    if len(fingerprints) != 1:
        mismatches.append(f"A/A step_fingerprint not unique: {sorted(fingerprints)}")

    return {
        "passed": len(mismatches) == 0,
        "arms_checked": arm_count,
        "unique_traj_sha256": sorted(traj_hashes),
        "unique_raw_traj_sha256": sorted(raw_traj_hashes),
        "unique_accepted_steps": sorted(accepted_counts),
        "unique_step_fingerprints": sorted(fingerprints),
        "mismatches": mismatches,
    }


def verify_abstain_zero_gpu(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify zero GPU activity on every B_abstain arm and exact parity with paired A."""
    require(len(blocks) > 0, "no A/B_abstain blocks to verify")
    b_checked = 0
    a_checked = 0
    parity_matches = 0
    violations: list[str] = []
    gate_decisions: set[str] = set()
    traj_hashes: set[str] = set()
    fingerprints: set[str] = set()
    accepted_counts: set[int] = set()

    zero_int_fields = ("launch_count", "h2d_count", "d2h_count")
    zero_counter_fields = (
        "cuda_kernel_launches",
        "cuda_h2d_bytes",
        "cuda_d2h_bytes",
        "libtorch_op_launches",
    )

    for blk in blocks:
        for pair in blk["pairs"]:
            arm_a = pair["arms"]["A"]
            arm_b = pair["arms"]["B"]
            a_checked += 1
            b_checked += 1
            tag = f"blk{blk['contrast_block_idx']}-{pair['order']}"

            # Verify B_abstain made zero GPU calls and never loaded companion.
            if arm_b.get("companion_loaded") is not False:
                violations.append(f"{tag}-B: companion_loaded != False")
            if arm_b.get("gpu") is not False:
                violations.append(f"{tag}-B: gpu != False")
            for field in zero_int_fields:
                if type(arm_b.get(field)) is not int or arm_b[field] != 0:
                    violations.append(f"{tag}-B: {field} != 0 ({arm_b.get(field)!r})")
            counters_b = arm_b.get("counters", {})
            for field in zero_counter_fields:
                if type(counters_b.get(field)) is not int or counters_b[field] != 0:
                    violations.append(f"{tag}-B: counters.{field} != 0 ({counters_b.get(field)!r})")
            if arm_b.get("cold_mode") != "causal-gate":
                violations.append(f"{tag}-B: cold_mode != 'causal-gate' ({arm_b.get('cold_mode')!r})")
            gd = arm_b.get("gate_decision")
            gate_decisions.add(str(gd))
            if gd not in ("CausalGateCpuAbstain", "CausalGateCpuComplete"):
                violations.append(f"{tag}-B: unexpected gate_decision ({gd!r})")
            if arm_b.get("kernel_family") != "cpu_causal_gate_abstain":
                violations.append(f"{tag}-B: unexpected kernel_family ({arm_b.get('kernel_family')!r})")

            # Also verify paired A used zero GPU calls.
            if arm_a.get("companion_loaded") is not False or arm_a.get("gpu") is not False:
                violations.append(f"{tag}-A: unexpected GPU/companion on direct A")
            for field in zero_int_fields:
                if type(arm_a.get(field)) is not int or arm_a[field] != 0:
                    violations.append(f"{tag}-A: {field} != 0 ({arm_a.get(field)!r})")

            # Exact parity vs paired A.
            same_traj = (
                isinstance(arm_b.get("traj_sha256"), str)
                and HEX64_RE.fullmatch(arm_b["traj_sha256"]) is not None
                and arm_b["traj_sha256"] == arm_a.get("traj_sha256")
                and arm_b.get("raw_traj_sha256") == arm_b["traj_sha256"]
                and arm_a.get("raw_traj_sha256") == arm_a.get("traj_sha256")
            )
            same_acc = (
                type(arm_b.get("accepted_steps")) is int
                and arm_b["accepted_steps"] > 0
                and arm_b["accepted_steps"] == arm_a.get("accepted_steps")
            )
            same_fp = (
                isinstance(arm_b.get("step_fingerprint"), str)
                and HEX64_RE.fullmatch(arm_b["step_fingerprint"]) is not None
                and arm_b["step_fingerprint"] == arm_a.get("step_fingerprint")
                and arm_b.get("fp_steps") == arm_b.get("accepted_steps")
                and arm_a.get("fp_steps") == arm_a.get("accepted_steps")
            )
            if same_traj and same_acc and same_fp:
                parity_matches += 1
            else:
                violations.append(
                    f"{tag}: A vs B_abstain parity mismatch "
                    f"(traj={same_traj}, acc={same_acc}, fp={same_fp})"
                )

            traj_hashes.add(str(arm_b.get("traj_sha256")))
            fingerprints.add(str(arm_b.get("step_fingerprint")))
            accepted_counts.add(int(arm_b["accepted_steps"]) if type(arm_b.get("accepted_steps")) is int else -1)

    return {
        "passed": len(violations) == 0,
        "b_abstain_arms_checked": b_checked,
        "paired_a_arms_checked": a_checked,
        "paired_parity_matches": parity_matches,
        "gate_decisions": sorted(gate_decisions),
        "unique_traj_sha256": sorted(traj_hashes),
        "unique_accepted_steps": sorted(accepted_counts),
        "unique_step_fingerprints": sorted(fingerprints),
        "violations": violations,
    }


def analyze_contrast(
    blocks: list[dict[str, Any]],
    clock: str,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute block-mean log(A/B) Student-t CI, b, lag-1 autocorr, AB/BA order, and LOSO."""
    require(clock in ("solver", "process"), f"unknown clock: {clock}")
    require(len(blocks) >= 2, "need at least 2 blocks")
    time_key = "solver_s" if clock == "solver" else "process_s"

    ordered_blocks = sorted(blocks, key=lambda b: int(b["exec_seq"]))
    enriched_blocks: list[dict[str, Any]] = []
    ab_logs: list[float] = []
    ba_logs: list[float] = []
    strata_ids: list[int] = sorted({int(b["stratum"]) for b in ordered_blocks})
    per_stratum_logs: dict[int, list[float]] = {s: [] for s in strata_ids}

    for blk in ordered_blocks:
        pairs = blk["pairs"]
        require(len(pairs) == 2, f"block {blk['exec_seq']} does not have 2 pairs")
        require(
            {p["order"] for p in pairs} == {"AB", "BA"},
            f"block {blk['exec_seq']} is not AB/BA balanced",
        )
        pair_logs: list[float] = []
        for p in pairs:
            ta = p["arms"]["A"][time_key]
            tb = p["arms"]["B"][time_key]
            require(_is_real_pos(ta) and _is_real_pos(tb), f"invalid {clock} elapsed time")
            z = float(math.log(float(ta)) - math.log(float(tb)))
            pair_logs.append(z)
            if p["order"] == "AB":
                ab_logs.append(z)
            else:
                ba_logs.append(z)
        blk_mean = float(np.mean(pair_logs))
        per_stratum_logs[int(blk["stratum"])].append(blk_mean)
        enriched_blocks.append(
            {
                "exec_seq": int(blk["exec_seq"]),
                "stratum": int(blk["stratum"]),
                "stratum_pos": int(blk["stratum_pos"]),
                "contrast_block_idx": int(blk["contrast_block_idx"]),
                "first_order": blk["first_order"],
                "pair_logs": pair_logs,
                "block_log": blk_mean,
            }
        )

    block_log_arr = np.asarray([b["block_log"] for b in enriched_blocks], dtype=np.float64)
    overall = _student_t_ci(block_log_arr)
    overall_boot = _bootstrap_ci_log(block_log_arr, seed=seed)

    ab_ci = _student_t_ci(np.asarray(ab_logs, dtype=np.float64))
    ba_ci = _student_t_ci(np.asarray(ba_logs, dtype=np.float64))

    ab_excl = not ab_ci["includes_zero_log"]
    ba_excl = not ba_ci["includes_zero_log"]
    order_opposite = (ab_ci["mean_log"] * ba_ci["mean_log"]) < 0.0
    single_order_only_effect = bool(ab_excl != ba_excl)
    symmetric_order_bias_cancelled = bool(
        overall["includes_zero_log"] and ab_excl and ba_excl and order_opposite
    )
    apparent_effect_order_inconsistent = bool(
        (not overall["includes_zero_log"]) and (single_order_only_effect or order_opposite)
    )
    single_order_dependent = bool(
        single_order_only_effect or (order_opposite and (ab_excl or ba_excl))
    )

    per_stratum: dict[str, Any] = {}
    for s in strata_ids:
        per_stratum[str(s)] = _student_t_ci(np.asarray(per_stratum_logs[s], dtype=np.float64))

    loso: list[dict[str, Any]] = []
    loso_flips_inclusion = False
    loso_flips_sign_of_sig = False
    for drop_s in strata_ids:
        kept = np.asarray(
            [b["block_log"] for b in enriched_blocks if b["stratum"] != drop_s],
            dtype=np.float64,
        )
        ci = _student_t_ci(kept)
        if ci["includes_zero_log"] != overall["includes_zero_log"]:
            loso_flips_inclusion = True
        if (
            not overall["includes_zero_log"]
            and not ci["includes_zero_log"]
            and (ci["mean_log"] * overall["mean_log"] < 0.0)
        ):
            loso_flips_sign_of_sig = True
        loso.append({"dropped_stratum": drop_s, **ci})

    single_stratum_dependent = bool(loso_flips_inclusion or loso_flips_sign_of_sig)

    return {
        "clock": clock,
        "overall": overall,
        "overall_bootstrap_secondary": overall_boot,
        "b": overall["b"],
        "lag1_autocorr_all_blocks": lag1_autocorrelation(block_log_arr),
        "lag1_autocorr_within_strata": lag1_autocorrelation_within_strata(
            enriched_blocks, "block_log"
        ),
        "order_specific": {
            "AB": ab_ci,
            "BA": ba_ci,
            "order_means_opposite_sign": bool(order_opposite),
            "single_order_only_effect": single_order_only_effect,
            "symmetric_order_bias_cancelled": symmetric_order_bias_cancelled,
            "apparent_effect_order_inconsistent": apparent_effect_order_inconsistent,
            "single_order_dependent": single_order_dependent,
        },
        "per_stratum": per_stratum,
        "loso": loso,
        "loso_flips_inclusion": bool(loso_flips_inclusion),
        "loso_flips_sign_of_sig": bool(loso_flips_sign_of_sig),
        "single_stratum_dependent": single_stratum_dependent,
        "block_logs": [
            {
                "contrast_block_idx": b["contrast_block_idx"],
                "stratum": b["stratum"],
                "first_order": b["first_order"],
                "pair_logs": b["pair_logs"],
                "block_log": b["block_log"],
            }
            for b in enriched_blocks
        ],
    }


def compute_overhead_breakdown(ab_blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize exact solver/process/prefix/fp overhead deltas for A vs B_abstain."""
    a_solver_ms, b_solver_ms = [], []
    a_proc_ms, b_proc_ms = [], []
    b_prefix_ms = []
    a_fp_ms, b_fp_ms = [], []
    a_proc_minus_solver_ms, b_proc_minus_solver_ms = [], []
    for blk in ab_blocks:
        for p in blk["pairs"]:
            aa = p["arms"]["A"]
            bb = p["arms"]["B"]
            a_solver_ms.append(aa["solver_s"] * 1e3)
            b_solver_ms.append(bb["solver_s"] * 1e3)
            a_proc_ms.append(aa["process_s"] * 1e3)
            b_proc_ms.append(bb["process_s"] * 1e3)
            b_prefix_ms.append(bb["cpu_prefix_ns"] * 1e-6)
            a_fp_ms.append(aa["fp_overhead_ns"] * 1e-6)
            b_fp_ms.append(bb["fp_overhead_ns"] * 1e-6)
            a_proc_minus_solver_ms.append((aa["process_s"] - aa["solver_s"]) * 1e3)
            b_proc_minus_solver_ms.append((bb["process_s"] - bb["solver_s"]) * 1e3)

    def _stats_ms(xs: list[float]) -> dict[str, float]:
        arr = np.asarray(xs, dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "sd": float(arr.std(ddof=1)) if arr.size >= 2 else 0.0,
        }

    return {
        "a_solver_ms": _stats_ms(a_solver_ms),
        "b_abstain_solver_ms": _stats_ms(b_solver_ms),
        "b_minus_a_solver_ms": _stats_ms(
            [b - a for a, b in zip(a_solver_ms, b_solver_ms, strict=True)]
        ),
        "a_process_ms": _stats_ms(a_proc_ms),
        "b_abstain_process_ms": _stats_ms(b_proc_ms),
        "b_minus_a_process_ms": _stats_ms(
            [b - a for a, b in zip(a_proc_ms, b_proc_ms, strict=True)]
        ),
        "b_abstain_cpu_prefix_ms": _stats_ms(b_prefix_ms),
        "a_fp_overhead_ms": _stats_ms(a_fp_ms),
        "b_abstain_fp_overhead_ms": _stats_ms(b_fp_ms),
        "a_process_minus_solver_ms": _stats_ms(a_proc_minus_solver_ms),
        "b_abstain_process_minus_solver_ms": _stats_ms(b_proc_minus_solver_ms),
    }


def determine_status(
    aa_identity: dict[str, Any],
    abstain_zero_gpu: dict[str, Any],
    expected_blocks_per_contrast: int,
    aa_block_count: int,
    ab_block_count: int,
    statistics: dict[str, dict[str, Any]],
) -> tuple[str, list[str]]:
    """Determine honest P07 status without hiding real overhead or dependence."""
    reasons: list[str] = []
    if aa_block_count != expected_blocks_per_contrast:
        reasons.append(
            f"missing A/A blocks: got {aa_block_count}/{expected_blocks_per_contrast}"
        )
    if ab_block_count != expected_blocks_per_contrast:
        reasons.append(
            f"missing A/B_abstain blocks: got {ab_block_count}/{expected_blocks_per_contrast}"
        )
    if not aa_identity["passed"]:
        reasons.append(f"A/A identity failed: {aa_identity['mismatches']}")
    if not abstain_zero_gpu["passed"]:
        reasons.append(f"B_abstain zero-GPU/parity failed: {abstain_zero_gpu['violations']}")
    if reasons:
        return "refuted_within_scope", reasons

    qualifiers: list[str] = []
    for contrast in ("AA", "AB_abstain"):
        for clock in ("solver", "process"):
            s = statistics[contrast][clock]
            if not s["overall"]["includes_one_ratio"]:
                lo, hi = s["overall"]["ci95_ratio"]
                qualifiers.append(
                    f"{contrast}/{clock} ratio CI [{lo:.6f}, {hi:.6f}] excludes 1.0"
                )
            if s["order_specific"]["single_order_dependent"]:
                qualifiers.append(
                    f"{contrast}/{clock} shows single-order dependence (AB vs BA)"
                )
            if s["single_stratum_dependent"]:
                qualifiers.append(
                    f"{contrast}/{clock} shows single-stratum LOSO sensitivity"
                )
    if qualifiers:
        return "qualified_limited", qualifiers
    return "achieved", []


def run_single_arm(
    binary: Path,
    contrast: str,
    slot: str,
    case: dict[str, Any],
    traj_store: Path,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run one fresh cold subprocess with its own empty CUDA_CACHE_PATH."""
    cmd = build_arm_command(binary, contrast, slot, case)
    with tempfile.TemporaryDirectory(prefix="mosaic-p07-jit-") as cache_dir:
        env = dict(os.environ)
        env["CUDA_CACHE_PATH"] = cache_dir
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        t_wall_start_utc = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, timeout=timeout_s)
        process_s = time.perf_counter() - t0
        t_wall_end_utc = datetime.now(timezone.utc).isoformat()

    require(proc.returncode == 0, f"arm failed rc={proc.returncode}: {proc.stderr.decode(errors='replace')}")
    meta = json.loads(proc.stderr.decode("utf-8"))
    n = int(case["dim"])
    outputs = int(case["outputs"])
    expected_bytes = outputs * n * 8
    require(
        len(proc.stdout) == expected_bytes,
        f"stdout size mismatch: expected {expected_bytes}, got {len(proc.stdout)}",
    )
    y = np.frombuffer(proc.stdout, dtype=np.float64).reshape(outputs, n)
    require(bool(np.isfinite(y).all()), "non-finite trajectory output")

    acc = meta["counters"]["accepted_steps"]
    require(type(acc) is int and acc > 0, "invalid accepted_steps")
    raw_traj_sha = oracle.compute_traj_sha256(n, outputs, acc, y)
    require(meta.get("success") is True and meta.get("status") == 0, "native solve unsuccessful")
    require(meta.get("outputs") == outputs, "unexpected outputs count")
    require(meta.get("route") == case["route"], "unexpected route")
    require(meta.get("is_cal_case") is True, "expected is_cal_case=True")
    require(
        meta.get("test_init_delay_us") == 0
        and meta.get("test_cpu_step_delay_us") == 0
        and meta.get("test_inject_gpu_suffix_fail") == 0,
        "test instrumentation must be disabled",
    )

    # Deduplicated raw binary persistence on HDD keyed by raw SHA-256.
    traj_path = traj_store / f"{raw_traj_sha}.f64"
    if not traj_path.exists():
        traj_path.write_bytes(proc.stdout)

    return {
        "cmd": cmd,
        "utc_start": t_wall_start_utc,
        "utc_end": t_wall_end_utc,
        "solver_s": float(meta["seconds"]),
        "process_s": float(process_s),
        "accepted_steps": acc,
        "rejected_steps": int(meta["counters"]["rejected_steps"]),
        "traj_sha256": meta["traj_sha256"],
        "raw_traj_sha256": raw_traj_sha,
        "step_fingerprint": meta.get("step_fingerprint"),
        "fp_steps": meta.get("fp_steps"),
        "fp_overhead_ns": int(meta.get("fp_overhead_ns", 0)),
        "cpu_prefix_ns": int(meta.get("cpu_prefix_ns", 0)),
        "cpu_prefix_steps": int(meta.get("cpu_prefix_steps", 0)),
        "companion_loaded": meta.get("companion_loaded"),
        "gpu": meta.get("gpu"),
        "launch_count": meta.get("launch_count"),
        "h2d_count": meta.get("h2d_count"),
        "d2h_count": meta.get("d2h_count"),
        "gate_decision": meta.get("gate_decision"),
        "cold_mode": meta.get("cold_mode"),
        "kernel_family": meta.get("kernel_family"),
        "natural_selection_eligible": meta.get("natural_selection_eligible"),
        "max_backward_error": float(meta.get("max_backward_error", 0.0)),
        "counters": meta["counters"],
    }


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def run_campaign(
    binary: Path,
    out_dir: Path,
    summary_path: Path,
    expected_binary_sha256: str = EXPECTED_BINARY_SHA256,
    seed: int = DEFAULT_SEED,
    n_strata: int = DEFAULT_STRATA,
    blocks_per_stratum: int = DEFAULT_BLOCKS_PER_STRATUM,
    inter_stratum_sleep_s: float = DEFAULT_INTER_STRATUM_SLEEP_S,
) -> dict[str, Any]:
    binary = binary.resolve()
    bin_sha = verify_binary_sha256(binary, expected_binary_sha256)

    out_dir = out_dir.resolve()
    for protected in (ROOT / "research", ROOT / "docs", ROOT / ".git"):
        require(
            not out_dir.is_relative_to(protected),
            f"raw out-dir must be outside protected archive dirs: {out_dir}",
        )
    require(not out_dir.exists() or not any(out_dir.iterdir()), f"out-dir not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_store = out_dir / "trajectories"
    traj_store.mkdir(parents=True, exist_ok=True)
    blocks_dir = out_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)

    schedule = make_schedule(seed=seed, n_strata=n_strata, blocks_per_stratum=blocks_per_stratum)
    plan_doc = {
        "schema": "mosaic-p07-clock-v1",
        "strata_label": STRATA_LABEL,
        "seed": seed,
        "n_strata": n_strata,
        "blocks_per_stratum_per_contrast": blocks_per_stratum,
        "inter_stratum_sleep_s": inter_stratum_sleep_s,
        "case": CAL0_CASE,
        "binary_path": str(binary),
        "binary_sha256": bin_sha,
        "nonexistent_lib": NONEXISTENT_LIB,
        "parent_receipts": PARENT_RECEIPTS,
        "schedule": schedule,
    }
    write_json(out_dir / "schedule.json", plan_doc)

    strata_meta: list[dict[str, Any]] = []
    all_blocks: list[dict[str, Any]] = []
    by_stratum: dict[int, list[dict[str, Any]]] = {}
    for entry in schedule:
        by_stratum.setdefault(entry["stratum"], []).append(entry)

    for stratum in range(n_strata):
        if stratum > 0 and inter_stratum_sleep_s > 0.0:
            time.sleep(inter_stratum_sleep_s)
        s_start = snapshot_host()
        for entry in by_stratum[stratum]:
            pairs_out: list[dict[str, Any]] = []
            for p_idx, order in enumerate(entry["pair_orders"]):
                p_before = snapshot_host()
                arms: dict[str, Any] = {}
                # Single-arm non-overlapping sequential execution.
                for slot in order:
                    arms[slot] = run_single_arm(
                        binary, entry["contrast"], slot, CAL0_CASE, traj_store
                    )
                p_after = snapshot_host()
                pairs_out.append(
                    {
                        "pair_idx": p_idx,
                        "order": order,
                        "before": p_before,
                        "after": p_after,
                        "arms": arms,
                    }
                )
            blk_record = {
                **entry,
                "pairs": pairs_out,
            }
            all_blocks.append(blk_record)
            write_json(
                blocks_dir / f"s{stratum}_seq{entry['exec_seq']:02d}_{entry['contrast']}.json",
                blk_record,
            )
        s_end = snapshot_host()
        strata_meta.append(
            {
                "stratum": stratum,
                "label": STRATA_LABEL,
                "utc_start": s_start["utc"],
                "utc_end": s_end["utc"],
                "start_snapshot": s_start,
                "end_snapshot": s_end,
                "blocks_executed": len(by_stratum[stratum]),
            }
        )

    # Confirm binary was unchanged throughout the campaign.
    bin_sha_after = verify_binary_sha256(binary, expected_binary_sha256)
    require(bin_sha_after == bin_sha, "binary mutated during P07 run")

    aa_blocks = [b for b in all_blocks if b["contrast"] == "AA"]
    ab_blocks = [b for b in all_blocks if b["contrast"] == "AB_abstain"]

    aa_identity = verify_aa_identity(aa_blocks)
    abstain_zero_gpu = verify_abstain_zero_gpu(ab_blocks)

    statistics: dict[str, dict[str, Any]] = {
        "AA": {
            "solver": analyze_contrast(aa_blocks, "solver", seed=seed),
            "process": analyze_contrast(aa_blocks, "process", seed=seed),
        },
        "AB_abstain": {
            "solver": analyze_contrast(ab_blocks, "solver", seed=seed),
            "process": analyze_contrast(ab_blocks, "process", seed=seed),
        },
    }

    expected_bpc = n_strata * blocks_per_stratum
    status, status_reasons = determine_status(
        aa_identity=aa_identity,
        abstain_zero_gpu=abstain_zero_gpu,
        expected_blocks_per_contrast=expected_bpc,
        aa_block_count=len(aa_blocks),
        ab_block_count=len(ab_blocks),
        statistics=statistics,
    )

    b_summary = {
        "b_aa_solver": statistics["AA"]["solver"]["b"],
        "b_aa_process": statistics["AA"]["process"]["b"],
        "b_ab_abstain_solver": statistics["AB_abstain"]["solver"]["b"],
        "b_ab_abstain_process": statistics["AB_abstain"]["process"]["b"],
        "b_aa_max": max(
            statistics["AA"]["solver"]["b"],
            statistics["AA"]["process"]["b"],
        ),
        "b_ab_abstain_max": max(
            statistics["AB_abstain"]["solver"]["b"],
            statistics["AB_abstain"]["process"]["b"],
        ),
        "b_conservative_max": max(
            statistics["AA"]["solver"]["b"],
            statistics["AA"]["process"]["b"],
            statistics["AB_abstain"]["solver"]["b"],
            statistics["AB_abstain"]["process"]["b"],
        ),
    }

    overhead_breakdown = compute_overhead_breakdown(ab_blocks)

    raw_result = {
        "schema": "mosaic-p07-clock-raw-v1",
        "plan": plan_doc,
        "strata": strata_meta,
        "blocks": all_blocks,
        "aa_identity": aa_identity,
        "abstain_zero_gpu": abstain_zero_gpu,
        "statistics": statistics,
        "b_summary": b_summary,
        "overhead_breakdown": overhead_breakdown,
        "status": status,
        "status_reasons": status_reasons,
    }
    raw_result_path = out_dir / "result.json"
    write_json(raw_result_path, raw_result)
    raw_result_sha = sha256_file(raw_result_path)

    clock_summary = {
        "id": "P07",
        "status": status,
        "release_eligible": False,
        "status_reasons": status_reasons,
        "binary_path": "build-verify/mosaic_cohort_cowork_v10p",
        "binary_sha256": bin_sha,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "parent_receipts": PARENT_RECEIPTS,
        "strata_label": STRATA_LABEL,
        "strata_note": (
            "Three distinct short wall-clock windows on a shared host separated by "
            f"{inter_stratum_sleep_s:.1f}s; NOT multi-hour or multi-day temporal strata."
        ),
        "seed": seed,
        "n_strata": n_strata,
        "blocks_per_stratum_per_contrast": blocks_per_stratum,
        "inter_stratum_sleep_s": inter_stratum_sleep_s,
        "case": CAL0_CASE,
        "nonexistent_lib": NONEXISTENT_LIB,
        "counts": {
            "aa_blocks": len(aa_blocks),
            "ab_abstain_blocks": len(ab_blocks),
            "aa_pairs": sum(len(b["pairs"]) for b in aa_blocks),
            "ab_abstain_pairs": sum(len(b["pairs"]) for b in ab_blocks),
            "total_blocks": len(all_blocks),
            "total_pairs": sum(len(b["pairs"]) for b in all_blocks),
            "total_cold_arms": sum(2 * len(b["pairs"]) for b in all_blocks),
            "missing_blocks": (2 * expected_bpc) - len(all_blocks),
            "dropped_blocks": 0,
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy_version,
            "cpu_count": os.cpu_count(),
        },
        "strata": [
            {
                "stratum": s["stratum"],
                "label": s["label"],
                "utc_start": s["utc_start"],
                "utc_end": s["utc_end"],
                "blocks_executed": s["blocks_executed"],
                "start_loadavg": s["start_snapshot"]["loadavg"],
                "end_loadavg": s["end_snapshot"]["loadavg"],
                "start_mem_available_kb": s["start_snapshot"]["memory_kb"]["MemAvailable_kB"],
                "end_mem_available_kb": s["end_snapshot"]["memory_kb"]["MemAvailable_kB"],
                "start_gpu": s["start_snapshot"]["gpu"],
                "end_gpu": s["end_snapshot"]["gpu"],
            }
            for s in strata_meta
        ],
        "aa_identity": aa_identity,
        "abstain_zero_gpu": abstain_zero_gpu,
        "statistics": statistics,
        "b_summary": b_summary,
        "overhead_breakdown": overhead_breakdown,
        "raw_out_dir": str(out_dir),
        "raw_result_sha256": raw_result_sha,
    }
    write_json(summary_path, clock_summary)
    return clock_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--expected-sha256", type=str, default=EXPECTED_BINARY_SHA256)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--strata", type=int, default=DEFAULT_STRATA)
    parser.add_argument("--blocks-per-stratum", type=int, default=DEFAULT_BLOCKS_PER_STRATUM)
    parser.add_argument(
        "--inter-stratum-sleep-s", type=float, default=DEFAULT_INTER_STRATUM_SLEEP_S
    )
    args = parser.parse_args()
    summary = run_campaign(
        binary=args.binary,
        out_dir=args.out_dir,
        summary_path=args.summary,
        expected_binary_sha256=args.expected_sha256,
        seed=args.seed,
        n_strata=args.strata,
        blocks_per_stratum=args.blocks_per_stratum,
        inter_stratum_sleep_s=args.inter_stratum_sleep_s,
    )
    print(
        json.dumps(
            {
                "id": summary["id"],
                "status": summary["status"],
                "status_reasons": summary["status_reasons"],
                "b_summary": summary["b_summary"],
                "raw_result_sha256": summary["raw_result_sha256"],
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
