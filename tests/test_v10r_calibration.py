"""M10R-N01 RED/GREEN tests for disjoint half-grid calibration and 12/12 CPU confirmation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from benchmarks.qualification import CELLS

ROOT = Path(__file__).resolve().parents[1]
N01_DIR = ROOT / "research/mosaic_v10r_promote/N01"


def test_select_policy_halfgrid_rule():
    from benchmarks.calibrate_v10r_policy import select_tolerance

    candidates = [
        {"rtol": 1e-4, "atol": 1e-6, "errors": [2e-4, 3e-4], "disagreement": [1e-10, 1e-10], "median_s": 0.01, "repeats_ok": 3},
        {"rtol": 1e-5, "atol": 1e-7, "errors": [4e-5, 8e-5], "disagreement": [1e-10, 1e-10], "median_s": 0.02, "repeats_ok": 3},
        {"rtol": 1e-6, "atol": 1e-8, "errors": [5e-6, 9e-6], "disagreement": [1e-10, 1e-10], "median_s": 0.04, "repeats_ok": 3},
    ]
    chosen = select_tolerance(tau=1e-4, candidates=candidates)
    assert chosen is not None
    assert chosen["rtol"] == 1e-5
    assert chosen["atol"] == 1e-7

    # Reject candidates where fewer than 3 repeats pass, disagreement exceeds tau/100, or E - d <= 0
    bad = [
        {"rtol": 1e-5, "atol": 1e-7, "errors": [4e-5, 8e-5], "disagreement": [1e-10, 1e-10], "median_s": 0.01, "repeats_ok": 2},
        {"rtol": 1e-6, "atol": 1e-8, "errors": [4e-6, 8e-6], "disagreement": [2e-6, 1e-10], "median_s": 0.01, "repeats_ok": 3},
        {"rtol": 1e-7, "atol": 1e-9, "errors": [1e-10, 8e-8], "disagreement": [1e-10, 1e-10], "median_s": 0.01, "repeats_ok": 3},
    ]
    assert select_tolerance(tau=1e-4, candidates=bad) is None


def test_frozen_policy_and_12_of_12_confirmation():
    policy_path = N01_DIR / "CALIBRATION_POLICY.json"
    confirm_path = N01_DIR / "cpu_confirmation_12cells.jsonl"
    assert policy_path.is_file(), "M10R-N01 calibration policy missing"
    assert confirm_path.is_file(), "M10R-N01 confirmation log missing"

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    body = {k: v for k, v in policy.items() if k != "policy_sha256"}
    expected_sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert policy["policy_sha256"] == expected_sha
    assert policy["host"] == "diagnostic_only"
    assert policy["disjoint_from_confirmation"] is True
    assert policy["confirmation_references_accessed"] is False
    assert len(policy["calibration_input_sha256"]) == 4
    assert len(policy["binary_sha256"]) == 64

    from benchmarks.reaction_reference import CASES

    cal_refs = set(policy["calibration_reference_sha256"].values())
    rows = [json.loads(line) for line in confirm_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [tuple(r["cell"]) for r in rows] == list(CELLS)
    for row in rows:
        model, n, tau = row["cell"]
        idx = CASES.index((model, n))
        spec = policy["selected"][f"{idx}:{tau:.0e}"]
        assert row["policy_sha256"] == expected_sha
        assert row["host"] == "diagnostic_only"
        assert row["passed"] is True
        assert row["route"] == spec["route"]
        assert row["rtol"] == spec["rtol"]
        assert row["atol"] == spec["atol"]
        assert row["outputs"] == 101
        assert len(row["errors"]) == 2 and len(row["disagreement"]) == 2
        for err, d in zip(row["errors"], row["disagreement"], strict=True):
            assert err - d > 0.0
            assert d <= tau / 100.0
            assert err + d <= tau
        for ref_sha in row["reference_sha256"].values():
            assert ref_sha not in cal_refs
