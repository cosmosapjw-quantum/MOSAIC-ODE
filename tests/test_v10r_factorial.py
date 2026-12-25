"""M10R-N05 audit tests for unified native L3 factorial ledger and frozen Arm-B policy."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.qualification import matching
from benchmarks.run_v10r_factorial import (
    ALL_ARMS,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    INTERACTION_QUADS,
    MANDATORY_COMBINATIONS,
    TARGET_TAU,
    bootstrap_interaction_ci,
)
from weaveode.interaction import pairwise_log_cost_interaction

ROOT = Path(__file__).resolve().parents[1]
N01_POLICY = ROOT / "research/mosaic_v10r_promote/N01/CALIBRATION_POLICY.json"
N05_DIR = ROOT / "research/mosaic_v10r_promote/N05"


def test_l3_factorial_ledger_and_recomputation():
    ledger_path = N05_DIR / "INTERACTION_LEDGER.json"
    raw_path = N05_DIR / "raw_factorial.jsonl"
    assert ledger_path.is_file(), "INTERACTION_LEDGER.json missing"
    assert raw_path.is_file(), "raw_factorial.jsonl missing"

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["unavailable"] == {}
    assert ledger["cache_reuse"] is False
    assert ledger["coupling_mode"] == "shadow_sidecar_verified"
    assert "gpu_pcr_verification_note" in ledger
    assert "baseline_pstate_warning" in ledger
    assert "direct_contrasts" in ledger
    assert ledger["total_false_acceptances"] == 0
    assert ledger["all_repeats_matched_tau"] is True
    assert ledger["raw_jsonl_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()

    measured = ledger["measurements"]
    for combo in MANDATORY_COMBINATIONS:
        assert combo in measured, f"missing mandatory combination {combo}"
    for arm in ALL_ARMS:
        assert arm in measured, f"missing constituent arm {arm}"
        assert measured[arm]["repeats"] >= 5
        assert measured[arm]["false_acceptances"] == 0
        assert measured[arm]["matched_tau_ok"] is True

    raw_rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(raw_rows) == ledger["total_runs"]
    processes = set()
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for row in raw_rows:
        assert row["process"] not in processes, "duplicate OS process id (cache/process reuse!)"
        processes.add(row["process"])
        assert row["cached_reuse"] is False
        assert row["false_acceptances"] == 0
        assert row["outputs"] == 101
        assert row["dim"] == 512
        assert row["matched_tau_ok"] is True
        assert row["seconds"] > 0.0 and math.isfinite(row["seconds"])
        for err, d in zip(row["errors"], row["disagreement"], strict=True):
            assert matching(TARGET_TAU, err, err, d), f"unmatched raw row {row['flags']} err={err}"
        by_arm[row["flags"]].append(row)

    # Recompute arm medians, GraphEpoch proxy isolation (F1), and both raw + active interactions to 1e-12.
    base_acc = measured["B"]["counters"]["accepted_steps"]
    base_rej = measured["B"]["counters"]["rejected_steps"]
    for arm in ALL_ARMS:
        assert len(by_arm[arm]) >= 5
        assert measured[arm]["counters"]["accepted_steps"] == base_acc, f"{arm} accepted_steps mismatch"
        assert measured[arm]["counters"]["rejected_steps"] == base_rej, f"{arm} rejected_steps mismatch"
        med = float(np.median([r["seconds"] for r in by_arm[arm]]))
        amed = float(np.median([r["active_seconds"] for r in by_arm[arm]]))
        assert math.isclose(med, measured[arm]["median_s"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(med, measured[arm]["seconds"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(amed, measured[arm]["active_median_s"], rel_tol=1e-12, abs_tol=1e-12)
    assert measured["BG"]["module_stats"]["graph_epoch_proxy_accepted"] > 0
    assert measured["BT"]["module_stats"]["eess_stencil_calls"] > 0

    recorded = ledger["pairwise_log_cost_interaction"]
    assert set(recorded.keys()) == set(INTERACTION_QUADS.keys())
    dis = raw_rows[0]["disagreement"]
    for label, (k0, ka, kb, kab) in INTERACTION_QUADS.items():
        info = recorded[label]
        assert info["quad"] == [k0, ka, kb, kab]
        matched = all(
            matching(TARGET_TAU, min(vals), max(vals), d)
            for vals, d in zip(
                zip(*(r["errors"] for k in (k0, ka, kb, kab) for r in by_arm[k]), strict=False),
                dis,
                strict=True,
            )
        )
        assert info["matched"] is matched
        if matched:
            pt = pairwise_log_cost_interaction(
                float(np.median([r["seconds"] for r in by_arm[k0]])),
                float(np.median([r["seconds"] for r in by_arm[ka]])),
                float(np.median([r["seconds"] for r in by_arm[kb]])),
                float(np.median([r["seconds"] for r in by_arm[kab]])),
            )
            assert math.isclose(info["point"], pt, rel_tol=0.0, abs_tol=1e-12)
            ci = bootstrap_interaction_ci(
                [r["seconds"] for r in by_arm[k0]],
                [r["seconds"] for r in by_arm[ka]],
                [r["seconds"] for r in by_arm[kb]],
                [r["seconds"] for r in by_arm[kab]],
                seed=BOOTSTRAP_SEED,
                draws=BOOTSTRAP_DRAWS,
            )
            assert math.isclose(info["ci95"][0], ci[0], rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(info["ci95"][1], ci[1], rel_tol=0.0, abs_tol=1e-12)

            apt = pairwise_log_cost_interaction(
                float(np.median([r["active_seconds"] for r in by_arm[k0]])),
                float(np.median([r["active_seconds"] for r in by_arm[ka]])),
                float(np.median([r["active_seconds"] for r in by_arm[kb]])),
                float(np.median([r["active_seconds"] for r in by_arm[kab]])),
            )
            aci = bootstrap_interaction_ci(
                [r["active_seconds"] for r in by_arm[k0]],
                [r["active_seconds"] for r in by_arm[ka]],
                [r["active_seconds"] for r in by_arm[kb]],
                [r["active_seconds"] for r in by_arm[kab]],
                seed=BOOTSTRAP_SEED,
                draws=BOOTSTRAP_DRAWS,
            )
            sub = info["cold_init_subtracted_interaction"]
            assert math.isclose(sub["point"], apt, rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(sub["ci95"][0], aci[0], rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(sub["ci95"][1], aci[1], rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(
                info["cold_init_amortization_shift_log"], pt - apt, rel_tol=0.0, abs_tol=1e-12
            )
            # Never emit unadjusted synergy_positive when active cost isn't genuinely synergistic.
            assert info["interpretation"] != "synergy_positive"
        else:
            assert info["point"] is None and info["ci95"] is None
            assert info["cold_init_subtracted_interaction"] is None

    # No premature deletion of modules before confirmation evidence.
    assert ledger["keep_prune_default"]["pruned"] == []
    assert ledger["host_loadavg"]["classification"] in ("shared_host", "dedicated_host")


def test_frozen_confirmation_policy_sha_and_chain():
    policy_path = N05_DIR / "FROZEN_CONFIRMATION_POLICY.json"
    ledger_path = N05_DIR / "INTERACTION_LEDGER.json"
    assert policy_path.is_file(), "FROZEN_CONFIRMATION_POLICY.json missing"

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    n01 = json.loads(N01_POLICY.read_text(encoding="utf-8"))
    assert policy["policy_sha256"] == canonical_policy_sha256(policy)
    assert policy["upstream_calibration_policy_sha256"] == n01["policy_sha256"]
    assert policy["upstream_interaction_ledger_sha256"] == hashlib.sha256(
        ledger_path.read_bytes()
    ).hexdigest()
    assert policy["frozen_prior_to_node"] == "M10R-N06"
    assert policy["arm_a_routes"] == n01["selected"]
    assert policy["arm_b_policy"]["fallback_to_cpu_baseline"] is True
    assert policy["arm_b_policy"]["cold_gate"]["speed_margin_factor"] == 0.8
    assert "te_active_interaction_ci95" in policy["arm_b_policy"]["decision_basis"]
    assert "th_interaction_ci95" not in policy["arm_b_policy"]["decision_basis"]
    assert set(policy["keep_modules_no_premature_deletion"]) == set("BWETHMGA")
