"""M10Q-N08 external solver equal-error matrix schema and publication-gate tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.run_v10q_external import COMPARATORS, verify_policy_for_external

ROOT = Path(__file__).resolve().parents[1]
N08_DIR = ROOT / "research/mosaic_v10q_qualification/N08"


def test_n08_verify_policy_rejects_missing_corrupt_and_empty_cells(tmp_path: Path) -> None:
    missing = tmp_path / "POLICY.json"
    ok, reason = verify_policy_for_external(missing)
    assert ok is False and reason == "missing_frozen_N07_POLICY_json"

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text(json.dumps({"admissible_cells": ["cal-0:1e-04"], "policy_sha256": "0" * 64}), encoding="utf-8")
    ok, reason = verify_policy_for_external(corrupt)
    assert ok is False and reason == "corrupt_N07_POLICY_sha256"

    empty = {"schema_version": 1, "admissible_cells": []}
    empty["policy_sha256"] = canonical_policy_sha256(empty)
    empty_p = tmp_path / "empty.json"
    empty_p.write_text(json.dumps(empty), encoding="utf-8")
    ok, reason = verify_policy_for_external(empty_p)
    assert ok is False and reason == "policy_has_zero_admissible_cells"

    good = {"schema_version": 1, "admissible_cells": ["cal-3:1e-08"]}
    good["policy_sha256"] = canonical_policy_sha256(good)
    good_p = tmp_path / "good.json"
    good_p.write_text(json.dumps(good), encoding="utf-8")
    ok, reason = verify_policy_for_external(good_p)
    assert ok is True and reason is None


def test_n08_external_diagnostic_denominator_and_no_broad_claim() -> None:
    path = N08_DIR / "EXTERNAL_DIAGNOSTIC_SHARED_HOST.json"
    if not path.is_file():
        pytest.skip("N08 diagnostic not generated yet")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["plan_id"] == "MOSAIC-V10Q-QUALIFICATION-20261226"
    assert data["node_id"] == "M10Q-N08"
    assert data["host_dedicated"] is False
    assert data["official_external_matrix_valid"] is False
    assert data["diagnostic_mode"] == "shared_cpu_diagnostic"
    assert data["disjointness"]["sha_overlap_count"] == 0
    assert set(data["comparators"]) == set(COMPARATORS)
    assert data["denominator_total_cells"] == 72
    assert len(data["rows"]) == 72
    assert sum(data["status_counts"].values()) == 72
    assert set(data["status_counts"]) == {"matched", "unmatched", "failed", "unavailable"}
    assert data["broad_superiority_claim_prohibited"] is True
    assert data["speed_ratios_published"] == 0
    assert all(r["speed_ratio"] is None for r in data["rows"])
    assert not (N08_DIR / "EXTERNAL.json").exists()