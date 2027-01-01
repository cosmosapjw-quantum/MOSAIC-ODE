"""Unit tests for P07 shared-host clock & abstain control runner."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest
from scipy import stats

from benchmarks import run_recovery_clock as rc

HASH_A = "a" * 64
HASH_B = "b" * 64
FP_A = "1" * 64
FP_B = "2" * 64


def _make_arm(
    *,
    solver_s: float = 0.007,
    process_s: float = 0.012,
    traj_sha: str = HASH_A,
    raw_traj_sha: str | None = None,
    accepted_steps: int = 136,
    fp: str = FP_A,
    fp_steps: int | None = None,
    companion_loaded: bool = False,
    gpu: bool = False,
    launch_count: int = 0,
    h2d_count: int = 0,
    d2h_count: int = 0,
    cold_mode: str = "gate",
    gate_decision: str = "CpuOnly",
    kernel_family: str = "cpu",
    counters_extra: dict | None = None,
) -> dict:
    counters = {
        "accepted_steps": accepted_steps,
        "rejected_steps": 3,
        "cuda_kernel_launches": 0,
        "cuda_h2d_bytes": 0,
        "cuda_d2h_bytes": 0,
        "libtorch_op_launches": 0,
    }
    if counters_extra:
        counters.update(counters_extra)
    return {
        "solver_s": solver_s,
        "process_s": process_s,
        "accepted_steps": accepted_steps,
        "rejected_steps": 3,
        "traj_sha256": traj_sha,
        "raw_traj_sha256": traj_sha if raw_traj_sha is None else raw_traj_sha,
        "step_fingerprint": fp,
        "fp_steps": accepted_steps if fp_steps is None else fp_steps,
        "fp_overhead_ns": 800000,
        "cpu_prefix_ns": 200000,
        "cpu_prefix_steps": 4,
        "companion_loaded": companion_loaded,
        "gpu": gpu,
        "launch_count": launch_count,
        "h2d_count": h2d_count,
        "d2h_count": d2h_count,
        "cold_mode": cold_mode,
        "gate_decision": gate_decision,
        "kernel_family": kernel_family,
        "counters": counters,
    }


def _make_blocks_from_pair_logs(
    pair_specs: list[tuple[int, int, str, float, float]],
    *,
    contrast: str = "AA",
    base_s: float = 0.01,
) -> list[dict]:
    """pair_specs: list of (stratum, stratum_pos, first_order, z_ab, z_ba)."""
    blocks = []
    for idx, (s, pos, first_order, z_ab, z_ba) in enumerate(pair_specs):
        orders = ("AB", "BA") if first_order == "AB" else ("BA", "AB")
        zs = {"AB": z_ab, "BA": z_ba}
        pairs = []
        for p_idx, o in enumerate(orders):
            z = zs[o]
            arm_a = _make_arm(
                solver_s=base_s * math.exp(z),
                process_s=base_s * math.exp(z),
            )
            arm_b = _make_arm(
                solver_s=base_s,
                process_s=base_s,
                cold_mode="causal-gate" if contrast == "AB_abstain" else "gate",
                gate_decision="CausalGateCpuAbstain" if contrast == "AB_abstain" else "CpuOnly",
                kernel_family="cpu_causal_gate_abstain" if contrast == "AB_abstain" else "cpu",
            )
            pairs.append({"pair_idx": p_idx, "order": o, "arms": {"A": arm_a, "B": arm_b}})
        blocks.append(
            {
                "exec_seq": idx,
                "stratum": s,
                "stratum_pos": pos,
                "contrast": contrast,
                "contrast_block_idx": idx,
                "first_order": first_order,
                "pair_orders": list(orders),
                "pairs": pairs,
            }
        )
    return blocks


def test_pcg64_schedule_deterministic_and_balanced():
    s1 = rc.make_schedule(seed=20270107, n_strata=3, blocks_per_stratum=4)
    s2 = rc.make_schedule(seed=20270107, n_strata=3, blocks_per_stratum=4)
    s3 = rc.make_schedule(seed=20270108, n_strata=3, blocks_per_stratum=4)
    assert s1 == s2
    assert s1 != s3
    assert len(s1) == 24
    for stratum in range(3):
        sub = [b for b in s1 if b["stratum"] == stratum]
        assert sum(b["contrast"] == "AA" for b in sub) == 4
        assert sum(b["contrast"] == "AB_abstain" for b in sub) == 4
    for blk in s1:
        assert set(blk["pair_orders"]) == {"AB", "BA"}
        assert blk["pair_orders"][0] == blk["first_order"]


def test_block_log_ratio_ci_and_b_math():
    # Exact slot-order effect (+0.2 on AB, -0.2 on BA) cancels within every block.
    specs = []
    block_vals = [-0.02, 0.01, 0.03, -0.01, 0.00, 0.02]
    for i, bv in enumerate(block_vals):
        specs.append((i // 2, i % 2, "AB" if i % 2 == 0 else "BA", bv + 0.2, bv - 0.2))
    blocks = _make_blocks_from_pair_logs(specs)
    res = rc.analyze_contrast(blocks, "solver", seed=20270107)

    arr = np.asarray(block_vals, dtype=np.float64)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1))
    lo, hi = mean - t_crit * se, mean + t_crit * se

    assert res["overall"]["mean_log"] == pytest.approx(mean)
    assert res["overall"]["ci95_log"] == pytest.approx([lo, hi])
    assert res["overall"]["ci95_ratio"] == pytest.approx([math.exp(lo), math.exp(hi)])
    assert res["b"] == pytest.approx(max(abs(lo), abs(hi)))
    assert res["overall"]["includes_one_ratio"] is True
    assert res["order_specific"]["AB"]["mean_log"] == pytest.approx(mean + 0.2)
    assert res["order_specific"]["BA"]["mean_log"] == pytest.approx(mean - 0.2)
    assert res["order_specific"]["single_order_dependent"] is True

    # Negative-shifted CI checks b = max(|l|, |u|) uses |l|.
    neg_specs = [(i // 2, i % 2, "AB", -0.05 + 0.001 * i, -0.05 + 0.001 * i) for i in range(6)]
    neg_res = rc.analyze_contrast(_make_blocks_from_pair_logs(neg_specs), "solver")
    nl, nu = neg_res["overall"]["ci95_log"]
    assert nl < nu < 0.0
    assert neg_res["b"] == pytest.approx(abs(nl))
    assert neg_res["overall"]["includes_one_ratio"] is False


def test_loso_table_and_single_stratum_dependence():
    # Strata 0 and 1 are centered at 0; stratum 2 has a consistent negative shift
    # strong enough that the full 12-block CI excludes 0, while dropping stratum 2 includes 0.
    specs = [
        (0, 0, "AB", 0.002, 0.002),
        (0, 1, "BA", -0.002, -0.002),
        (0, 2, "AB", 0.001, 0.001),
        (0, 3, "BA", -0.001, -0.001),
        (1, 0, "AB", 0.002, 0.002),
        (1, 1, "BA", -0.002, -0.002),
        (1, 2, "AB", 0.001, 0.001),
        (1, 3, "BA", -0.001, -0.001),
        (2, 0, "AB", -0.20, -0.20),
        (2, 1, "BA", -0.205, -0.205),
        (2, 2, "AB", -0.195, -0.195),
        (2, 3, "BA", -0.20, -0.20),
    ]
    blocks = _make_blocks_from_pair_logs(specs)
    res = rc.analyze_contrast(blocks, "solver")
    assert len(res["loso"]) == 3
    assert res["overall"]["includes_zero_log"] is False
    drop2 = next(x for x in res["loso"] if x["dropped_stratum"] == 2)
    assert drop2["n"] == 8
    assert drop2["mean_log"] == pytest.approx(0.0)
    assert drop2["includes_zero_log"] is True
    assert res["single_stratum_dependent"] is True


def test_lag1_autocorrelation_and_within_strata():
    assert rc.lag1_autocorrelation([1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx(1.0)
    assert rc.lag1_autocorrelation([1.0, -1.0, 1.0, -1.0, 1.0]) == pytest.approx(-1.0)
    assert rc.lag1_autocorrelation([0.5, 0.5, 0.5, 0.5]) is None
    assert rc.lag1_autocorrelation([0.1, 0.2]) is None

    # Across strata there is a jump, but inside each stratum blocks are perfectly anti-correlated.
    blks = [
        {"stratum": 0, "stratum_pos": 0, "block_log": 1.0},
        {"stratum": 0, "stratum_pos": 1, "block_log": 2.0},
        {"stratum": 0, "stratum_pos": 2, "block_log": 1.0},
        {"stratum": 1, "stratum_pos": 0, "block_log": 10.0},
        {"stratum": 1, "stratum_pos": 1, "block_log": 11.0},
        {"stratum": 1, "stratum_pos": 2, "block_log": 10.0},
    ]
    assert rc.lag1_autocorrelation_within_strata(blks, "block_log") == pytest.approx(-1.0)


def test_aa_identity_rejects_mismatches():
    good = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0)])
    assert rc.verify_aa_identity(good)["passed"] is True

    bad_traj = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0)])
    bad_traj[0]["pairs"][0]["arms"]["B"]["traj_sha256"] = HASH_B
    bad_traj[0]["pairs"][0]["arms"]["B"]["raw_traj_sha256"] = HASH_B
    res = rc.verify_aa_identity(bad_traj)
    assert res["passed"] is False and any("traj_sha256" in m for m in res["mismatches"])

    bad_raw = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0)])
    bad_raw[0]["pairs"][0]["arms"]["A"]["raw_traj_sha256"] = HASH_B
    assert rc.verify_aa_identity(bad_raw)["passed"] is False

    bad_fp = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0)])
    bad_fp[0]["pairs"][0]["arms"]["B"]["step_fingerprint"] = FP_B
    assert rc.verify_aa_identity(bad_fp)["passed"] is False

    bad_acc = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0)])
    bad_acc[0]["pairs"][0]["arms"]["B"]["accepted_steps"] = 135
    bad_acc[0]["pairs"][0]["arms"]["B"]["fp_steps"] = 135
    assert rc.verify_aa_identity(bad_acc)["passed"] is False


def test_abstain_zero_gpu_rejects_any_gpu_activity_or_parity_drift():
    good = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0)], contrast="AB_abstain")
    assert rc.verify_abstain_zero_gpu(good)["passed"] is True

    for field, val in (
        ("companion_loaded", True),
        ("gpu", True),
        ("launch_count", 1),
        ("h2d_count", 1),
        ("d2h_count", 1),
        ("cold_mode", "gate"),
        ("gate_decision", "R9SerialFastCuda"),
    ):
        bad = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0)], contrast="AB_abstain")
        bad[0]["pairs"][0]["arms"]["B"][field] = val
        assert rc.verify_abstain_zero_gpu(bad)["passed"] is False, f"{field}={val} not rejected"

    for cfield in ("cuda_kernel_launches", "cuda_h2d_bytes", "cuda_d2h_bytes", "libtorch_op_launches"):
        bad = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0)], contrast="AB_abstain")
        bad[0]["pairs"][0]["arms"]["B"]["counters"][cfield] = 1
        assert rc.verify_abstain_zero_gpu(bad)["passed"] is False, f"counters.{cfield} not rejected"

    bad_fp = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0)], contrast="AB_abstain")
    bad_fp[0]["pairs"][0]["arms"]["B"]["step_fingerprint"] = FP_B
    assert rc.verify_abstain_zero_gpu(bad_fp)["passed"] is False


def test_binary_sha256_mismatch_rejected(tmp_path: Path):
    fake_bin = tmp_path / "cohort"
    fake_bin.write_bytes(b"not-the-real-binary")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        rc.verify_binary_sha256(fake_bin, "0" * 64)


def test_analyze_contrast_rejects_invalid_times_and_unbalanced_orders():
    bad_nan = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0), (0, 1, "BA", 0.0, 0.0)])
    bad_nan[0]["pairs"][0]["arms"]["A"]["solver_s"] = math.nan
    with pytest.raises(ValueError, match="invalid solver elapsed time"):
        rc.analyze_contrast(bad_nan, "solver")

    bad_order = _make_blocks_from_pair_logs([(0, 0, "AB", 0.0, 0.0), (0, 1, "BA", 0.0, 0.0)])
    bad_order[0]["pairs"][1]["order"] = "AB"
    with pytest.raises(ValueError, match="not AB/BA balanced"):
        rc.analyze_contrast(bad_order, "solver")


def test_determine_status_honest_outcomes():
    ok_id = {"passed": True, "mismatches": []}
    ok_gpu = {"passed": True, "violations": []}

    def _entry(incl_one: bool, ord_dep: bool = False, str_dep: bool = False) -> dict:
        return {
            "overall": {"includes_one_ratio": incl_one, "ci95_ratio": [0.98, 1.02] if incl_one else [0.95, 0.99]},
            "order_specific": {"single_order_dependent": ord_dep},
            "single_stratum_dependent": str_dep,
        }

    clean = {
        "AA": {"solver": _entry(True), "process": _entry(True)},
        "AB_abstain": {"solver": _entry(True), "process": _entry(True)},
    }
    st, reasons = rc.determine_status(ok_id, ok_gpu, 12, 12, 12, clean)
    assert st == "achieved" and reasons == []

    shifted = {
        "AA": {"solver": _entry(True), "process": _entry(True)},
        "AB_abstain": {"solver": _entry(False), "process": _entry(True)},
    }
    st2, reasons2 = rc.determine_status(ok_id, ok_gpu, 12, 12, 12, shifted)
    assert st2 == "qualified_limited" and any("AB_abstain/solver" in r for r in reasons2)
