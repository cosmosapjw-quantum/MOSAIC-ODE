"""M10Q-N08 external solver equal-error matrix schema and publication-gate tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.run_v10q_external import COMPARATORS

ROOT = Path(__file__).resolve().parents[1]
N08_DIR = ROOT / "research/mosaic_v10q_qualification/N08"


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