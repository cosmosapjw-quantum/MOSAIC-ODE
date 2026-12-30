"""M10P-N04 audit & closed-loop coupling tests for B,W,E,T,H,M,G,A."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.qualification import matching
from weaveode.interaction import pairwise_log_cost_interaction

ROOT = Path(__file__).resolve().parents[1]
N01_POLICY = ROOT / "research/mosaic_v10p_prodgrade/N01/CALIBRATION_POLICY_V2.json"
N04_DIR = ROOT / "research/mosaic_v10p_prodgrade/N04"
DRIVER = ROOT / "build-cuda-verify/mosaic_native_factorial_driver"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"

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

INTERACTION_QUADS = {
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
EXPECTED_N01_SHA = "84a2764eda4cad0244ba7bbdb2dd72706d9b28df88261dc27c412822973d630c"


def _run_driver(flags: str, *, coupling: str = "closed-loop") -> dict:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if flags == "B":
        env.pop("MOSAIC_CUDA_FAST_LIB", None)
    else:
        env["MOSAIC_CUDA_FAST_LIB"] = str(CUDA_LIB.resolve())
    cmd = [
        str(DRIVER),
        "--flags",
        flags,
        "--case",
        "0",
        "--tau",
        "1e-4",
        "--rtol",
        "1e-6",
        "--atol",
        "1e-8",
        "--rescue-trigger",
        "50.0",
        "--ic-builtin",
        "--no-stdout-traj",
    ]
    if coupling is not None:
        cmd.extend(["--coupling", coupling])
    proc = subprocess.run(cmd, capture_output=True, env=env, timeout=120, check=False)
    assert proc.returncode == 0, (
        f"driver failed for flags={flags} coupling={coupling}: "
        f"{proc.stderr.decode('utf-8', errors='replace')}"
    )
    return json.loads(proc.stderr.decode("utf-8"))


def _bootstrap_ci(
    t0: list[float],
    ta: list[float],
    tb: list[float],
    tab: list[float],
) -> list[float]:
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    a0 = np.asarray(t0, dtype=np.float64)
    aa = np.asarray(ta, dtype=np.float64)
    ab = np.asarray(tb, dtype=np.float64)
    aab = np.asarray(tab, dtype=np.float64)
    s0 = np.median(a0[rng.integers(0, a0.size, size=(BOOTSTRAP_DRAWS, a0.size))], axis=1)
    sa = np.median(aa[rng.integers(0, aa.size, size=(BOOTSTRAP_DRAWS, aa.size))], axis=1)
    sb = np.median(ab[rng.integers(0, ab.size, size=(BOOTSTRAP_DRAWS, ab.size))], axis=1)
    sab = np.median(aab[rng.integers(0, aab.size, size=(BOOTSTRAP_DRAWS, aab.size))], axis=1)
    vals = -np.log(sab) + np.log(sa) + np.log(sb) - np.log(s0)
    lo, hi = np.percentile(vals, [2.5, 97.5], method="linear")
    return [float(lo), float(hi)]


@pytest.mark.cuda
def test_closed_loop_live_coupling_telemetry():
    # Keep auto-discovery on built GPU trees. In the GPU lane both artifacts
    # must be present, even when starting from an empty build directory.
    req_cuda = os.getenv("MOSAIC_REQUIRE_CUDA", "0")
    assert req_cuda in ("0", "1"), f"invalid MOSAIC_REQUIRE_CUDA={req_cuda!r} (expected '0' or '1')"
    if req_cuda == "0" and not CUDA_LIB.exists() and not DRIVER.exists():
        pytest.skip("no CUDA build; set MOSAIC_REQUIRE_CUDA=1 for mandatory live coupling")
    assert DRIVER.is_file(), f"missing driver {DRIVER}"
    assert CUDA_LIB.is_file(), f"missing cuda lib {CUDA_LIB}"

    shadow_b = _run_driver("B", coupling="shadow")
    assert shadow_b["coupling_mode"] == "shadow_sidecar_verified"
    assert shadow_b["false_acceptances"] is None
    assert shadow_b["audit_kind"] == "not_run"

    b = _run_driver("B")
    bg = _run_driver("BG")
    bw = _run_driver("BW")
    bm = _run_driver("BM")
    be = _run_driver("BE")
    bte = _run_driver("BTE")
    bgeth = _run_driver("BGETH")
    ba = _run_driver("BA")
    full = _run_driver("BAGETHMW")

    for name, r in (
        ("B", b),
        ("BG", bg),
        ("BW", bw),
        ("BM", bm),
        ("BE", be),
        ("BTE", bte),
        ("BGETH", bgeth),
        ("BA", ba),
        ("BAGETHMW", full),
    ):
        assert r["success"] is True, f"{name} failed"
        assert r["coupling_mode"] == "closed_loop_solver_coupled", f"{name} wrong coupling_mode"
        assert r["false_acceptances"] is None, f"{name} must not self-certify false_acceptances"
        assert r["audit_kind"] == "not_run", f"{name} wrong audit_kind"
        assert r["counters"]["accepted_steps"] > 0

    assert b["companion_loaded"] is False
    assert b["gpu_used"] is False
    assert b["module_stats"]["jfnk_cpu_solves"] > 0
    assert b["module_stats"]["jfnk_gpu_solves"] == 0
    assert b["module_stats"]["bdf2_steps"] > 0

    assert bg["companion_loaded"] is True
    assert bg["gpu_used"] is True
    assert bg["module_stats"]["jfnk_gpu_solves"] > 0

    assert bw["module_stats"]["window_warmstarts_used"] > 0
    assert bw["counters"]["newton_iterations"] < b["counters"]["newton_iterations"]

    assert bm["module_stats"]["adapter_precond_applies"] > 0
    assert bm["module_stats"]["adapter_updates"] > 0
    # Note: on full 1D Brusselator (dense 256-mode Laplacian spectrum), rank-4 SMW around diagonal D0
    # may not beat DIAG; valid-curvature rank-1 speedup (>50% cut) is verified in test_closed_loop_jfnk.cpp.
    assert bm["counters"]["krylov_iterations"] > 0
    assert bm["counters"]["jvp_evals"] > 0

    assert be["module_stats"]["eess_rescues_attempted"] > 0
    assert bte["module_stats"]["topo_pruned_seeds"] > 0
    assert bte["module_stats"]["bdf1_candidates_verified"] < be["module_stats"]["bdf1_candidates_verified"]

    assert bgeth["module_stats"]["jfnk_gpu_solves"] > 0
    assert bgeth["module_stats"]["eess_rescues_attempted"] > 0
    assert bgeth["module_stats"]["topo_pruned_seeds"] > 0
    assert bgeth["module_stats"]["homotopy_seeds_accepted"] > 0

    assert ba["module_stats"]["probe_routing_decisions"] > 0

    assert full["module_stats"]["jfnk_gpu_solves"] > 0
    assert full["module_stats"]["window_warmstarts_used"] > 0
    assert full["module_stats"]["adapter_precond_applies"] > 0
    assert full["module_stats"]["eess_rescues_attempted"] > 0
    assert full["module_stats"]["topo_pruned_seeds"] > 0
    assert full["module_stats"]["homotopy_seeds_accepted"] > 0
    assert full["module_stats"]["probe_routing_decisions"] > 0


def test_closed_loop_l3_ledger_and_recomputation():
    ledger_path = N04_DIR / "INTERACTION_LEDGER_CLOSED_LOOP.json"
    raw_path = N04_DIR / "raw_factorial_closed_loop.jsonl"
    assert ledger_path.is_file(), "INTERACTION_LEDGER_CLOSED_LOOP.json missing"
    assert raw_path.is_file(), "raw_factorial_closed_loop.jsonl missing"

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["plan_id"] == "MOSAIC-V10P-PRODGRADE-20261226"
    assert ledger["node_id"] == "M10P-N04"
    assert ledger["coupling_mode"] == "closed_loop_solver_coupled"
    assert ledger["unavailable"] == {}
    assert ledger["cache_reuse"] is False
    assert ledger["total_false_acceptances"] == 0
    assert ledger["all_repeats_matched_tau"] is True
    assert ledger["total_runs"] == 80
    assert ledger["raw_jsonl_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert ledger["upstream_calibration_policy_sha256"] == EXPECTED_N01_SHA

    raw_rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(raw_rows) == 80
    processes = set()
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for row in raw_rows:
        assert row["process"] not in processes
        processes.add(row["process"])
        assert row["cached_reuse"] is False
        assert row["coupling_mode"] == "closed_loop_solver_coupled"
        assert row["false_acceptances"] == 0
        assert row["outputs"] == 101
        assert row["dim"] == 512
        assert row["matched_tau_ok"] is True
        assert row["seconds"] > 0.0 and math.isfinite(row["seconds"])
        for err, d in zip(row["errors"], row["disagreement"], strict=True):
            assert matching(TARGET_TAU, err, err, d), f"unmatched raw row {row['flags']} err={err}"
        by_arm[row["flags"]].append(row)

    measured = ledger["measurements"]
    for combo in MANDATORY_COMBINATIONS:
        assert combo in measured
    for arm in ALL_ARMS:
        assert arm in measured
        assert len(by_arm[arm]) >= 5
        assert measured[arm]["repeats"] >= 5
        assert measured[arm]["false_acceptances"] == 0
        assert measured[arm]["matched_tau_ok"] is True
        assert math.isclose(
            float(np.median([r["seconds"] for r in by_arm[arm]])),
            measured[arm]["median_s"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        assert math.isclose(
            float(np.median([r["active_seconds"] for r in by_arm[arm]])),
            measured[arm]["active_median_s"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

    assert "work_reductions_vs_B" in ledger
    wr = ledger["work_reductions_vs_B"]
    base_n = measured["B"]["counters"]["newton_iterations"]
    base_k = measured["B"]["counters"]["krylov_iterations"]
    base_j = measured["B"]["counters"]["jvp_evals"]
    assert wr["BW"]["newton_iterations_delta"] < 0
    assert wr["BW"]["krylov_iterations_delta"] < 0
    assert wr["BW"]["jvp_evals_delta"] < 0
    assert wr["BM"]["adapter_precond_applies"] > 0
    assert wr["BM"]["adapter_updates"] > 0
    assert wr["BM"]["krylov_iterations_delta"] == (
        measured["BM"]["counters"]["krylov_iterations"] - base_k
    )
    assert wr["BM"]["jvp_evals_delta"] == (
        measured["BM"]["counters"]["jvp_evals"] - base_j
    )
    assert wr["BGETHMW"]["newton_iterations_delta"] == (
        measured["BGETHMW"]["counters"]["newton_iterations"] - base_n
    )
    assert wr["BGETHMW"]["krylov_iterations_delta"] == (
        measured["BGETHMW"]["counters"]["krylov_iterations"] - base_k
    )
    assert wr["BGETHMW"]["jvp_evals_delta"] == (
        measured["BGETHMW"]["counters"]["jvp_evals"] - base_j
    )
    assert measured["BAGETHMW"]["module_stats"]["window_warmstarts_used"] > 0
    assert measured["BAGETHMW"]["module_stats"]["adapter_precond_applies"] > 0
    assert measured["BAGETHMW"]["module_stats"]["homotopy_seeds_accepted"] > 0
    assert measured["BAGETHMW"]["module_stats"]["topo_pruned_seeds"] > 0
    assert measured["BAGETHMW"]["module_stats"]["probe_routing_decisions"] > 0

    recorded = ledger["pairwise_log_cost_interaction"]
    assert set(recorded.keys()) == set(INTERACTION_QUADS.keys())
    for label, (k0, ka, kb, kab) in INTERACTION_QUADS.items():
        info = recorded[label]
        assert info["quad"] == [k0, ka, kb, kab]
        assert info["matched"] is True
        pt = pairwise_log_cost_interaction(
            float(np.median([r["seconds"] for r in by_arm[k0]])),
            float(np.median([r["seconds"] for r in by_arm[ka]])),
            float(np.median([r["seconds"] for r in by_arm[kb]])),
            float(np.median([r["seconds"] for r in by_arm[kab]])),
        )
        ci = _bootstrap_ci(
            [r["seconds"] for r in by_arm[k0]],
            [r["seconds"] for r in by_arm[ka]],
            [r["seconds"] for r in by_arm[kb]],
            [r["seconds"] for r in by_arm[kab]],
        )
        apt = pairwise_log_cost_interaction(
            float(np.median([r["active_seconds"] for r in by_arm[k0]])),
            float(np.median([r["active_seconds"] for r in by_arm[ka]])),
            float(np.median([r["active_seconds"] for r in by_arm[kb]])),
            float(np.median([r["active_seconds"] for r in by_arm[kab]])),
        )
        aci = _bootstrap_ci(
            [r["active_seconds"] for r in by_arm[k0]],
            [r["active_seconds"] for r in by_arm[ka]],
            [r["active_seconds"] for r in by_arm[kb]],
            [r["active_seconds"] for r in by_arm[kab]],
        )
        assert math.isclose(info["point"], pt, rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(info["ci95"][0], ci[0], rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(info["ci95"][1], ci[1], rel_tol=0.0, abs_tol=1e-12)
        sub = info["cold_init_subtracted_interaction"]
        assert math.isclose(sub["point"], apt, rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(sub["ci95"][0], aci[0], rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(sub["ci95"][1], aci[1], rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(info["cold_init_amortization_shift_log"], pt - apt, rel_tol=0.0, abs_tol=1e-12)
        if info["interpretation"] == "synergy_positive_active":
            assert aci[0] > 0.0 and info["active_cab_over_min_ca_cb"] <= 1.0

    assert ledger["keep_prune_default"]["pruned"] == []
    assert ledger["host_loadavg"]["classification"] in ("shared_host", "dedicated_host")


def test_frozen_prodgrade_policy_sha_and_chain():
    policy_path = N04_DIR / "FROZEN_PRODGRADE_POLICY.json"
    ledger_path = N04_DIR / "INTERACTION_LEDGER_CLOSED_LOOP.json"
    assert policy_path.is_file(), "FROZEN_PRODGRADE_POLICY.json missing"

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    n01 = json.loads(N01_POLICY.read_text(encoding="utf-8"))
    assert n01["policy_sha256"] == EXPECTED_N01_SHA
    assert policy["policy_sha256"] == canonical_policy_sha256(policy)
    assert policy["upstream_calibration_policy_sha256"] == EXPECTED_N01_SHA
    assert policy["upstream_interaction_ledger_sha256"] == hashlib.sha256(
        ledger_path.read_bytes()
    ).hexdigest()
    assert policy["frozen_prior_to_node"] == "M10P-N06"
    assert policy["confirmation_references_accessed_during_calibration"] is False
    assert policy["arm_a_routes"] == n01["selected"]
    assert policy["arm_b_policy"]["fallback_to_cpu_baseline"] is True
    assert policy["arm_b_policy"]["device_resident_cold_gate"]["speed_margin_factor"] == 0.8
    assert set(policy["keep_modules_no_premature_deletion"]) == set("BWETHMGA")
