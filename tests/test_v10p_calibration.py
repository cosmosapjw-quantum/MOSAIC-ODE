"""M10P-N01 tests verifying disjoint half-grid calibration v2 and strict matching() confirmation."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.qualification import CELLS, matching
from benchmarks.reaction_reference import CASES

ROOT = Path(__file__).resolve().parents[1]
N01_DIR = ROOT / "research/mosaic_v10p_prodgrade/N01"


def test_frozen_policy_v2_disjoint_and_confirmation():
    policy_path = N01_DIR / "CALIBRATION_POLICY_V2.json"
    confirm_path = N01_DIR / "cpu_confirmation_12cells.jsonl"
    assert policy_path.is_file(), "M10P-N01 CALIBRATION_POLICY_V2.json missing"
    assert confirm_path.is_file(), "M10P-N01 cpu_confirmation_12cells.jsonl missing"

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    expected_sha = canonical_policy_sha256(policy)
    assert policy["policy_sha256"] == expected_sha
    assert policy["schema_version"] == 2
    assert policy["plan_id"] == "MOSAIC-V10P-PRODGRADE-20261226"
    assert policy["node_id"] == "M10P-N01"
    assert policy["host"] == "diagnostic_only"
    assert policy["disjoint_from_confirmation"] is True
    assert policy["confirmation_references_accessed"] is False
    assert len(policy["calibration_input_sha256"]) == 4
    assert len(policy["calibration_reference_sha256"]) == 8
    assert len(policy["binary_sha256"]) == 64

    cal_refs = set(policy["calibration_reference_sha256"].values())
    rows = [json.loads(line) for line in confirm_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [tuple(r["cell"]) for r in rows] == list(CELLS)
    for row in rows:
        model, n, tau = row["cell"]
        idx = CASES.index((model, n))
        spec = policy["selected"][f"{idx}:{tau:.0e}"]
        assert row["policy_sha256"] == expected_sha
        assert row["host"] == "diagnostic_only"
        assert row["route"] == spec["route"]
        assert row["rtol"] == spec["rtol"]
        assert row["atol"] == spec["atol"]
        assert row["outputs"] == 101
        assert len(row["errors"]) == 2 and len(row["disagreement"]) == 2
        for ref_sha in row["reference_sha256"].values():
            assert ref_sha not in cal_refs
        # Recompute strict matching() independently rather than trusting logged boolean.
        re_l2 = matching(tau, row["errors"][0], row["errors"][0], row["disagreement"][0])
        re_wrms = matching(tau, row["errors"][1], row["errors"][1], row["disagreement"][1])
        assert row["matching_l2"] is re_l2
        assert row["matching_wrms"] is re_wrms
        assert row["passed"] is (re_l2 and re_wrms)
        assert row["passed"] is True, (
            f"Strict matching()<=1.25 failed for {model} {n} tau={tau}: "
            f"errs={row['errors']} dis={row['disagreement']} ratios={row['matching_ratios']}"
        )
        if model == "brusselator":
            assert 0.0 < row["last_backward_error"] <= 1.0e-11
