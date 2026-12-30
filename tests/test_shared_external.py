"""Regression guards for MOSAIC-SHARED-20261230 S08 external comparison."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks import run_shared_external as rse
from benchmarks.qualification import CELLS

ROOT = Path(__file__).resolve().parents[1]
EXT_PATH = ROOT / "research/mosaic_shared_20261230/S08/EXTERNAL.json"


def test_format_failure_reason_handles_timeout_cleanly() -> None:
    exc = subprocess.TimeoutExpired(cmd=["python", "-c", "x" * 900], timeout=120)
    assert rse._format_failure_reason(exc) == "timeout_after_120s"
    assert rse._format_failure_reason(RuntimeError("line1\nfinal_error")) == "final_error"


def test_shared_external_refuses_frozen_q_output(tmp_path: Path) -> None:
    frozen = ROOT / "research/mosaic_v10q_qualification/N08/FORBIDDEN.json"
    p = subprocess.run(
        [sys.executable, "-B", "-m", "benchmarks.run_shared_external", "--out", str(frozen), "--raw-dir", str(tmp_path)],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert p.returncode != 0
    assert not frozen.exists()


def test_shared_external_json_invariants_when_present() -> None:
    if not EXT_PATH.is_file():
        pytest.skip("S08 EXTERNAL.json not yet generated")
    d = json.loads(EXT_PATH.read_text(encoding="utf-8"))
    assert d["plan_id"] == "MOSAIC-SHARED-20261230"
    assert d["node_id"] == "S08"
    assert d["feeds_s07_routing"] is False
    assert d["gpu_superiority_claim_allowed"] is False
    assert d["total_cells"] == 72 and len(d["cells"]) == 72
    expected_keys = {f"{comp}:{m}:{dim}:{tau:.0e}" for comp in rse.COMPARATORS for m, dim, tau in CELLS}
    assert {c["key"] for c in d["cells"]} == expected_keys
    actual_counts = {k: sum(1 for c in d["cells"] if c["status"] == k) for k in ("matched", "unmatched", "unavailable", "failed")}
    assert d["counts"] == actual_counts and sum(actual_counts.values()) == 72
    if d["counts"]["unavailable"] > 0 or d["counts"]["unmatched"] > 0 or d["counts"]["failed"] > 0:
        assert d["broad_superiority_claim_prohibited"] is True
    raw_path = Path(d["raw_log_path"])
    if raw_path.is_file():
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == d["raw_log_sha256"]
    for c in d["cells"]:
        if c["status"] == "matched":
            pt = c["paired_timing"]
            assert c["speed_ratio"] is not None and pt["pairs"] == 15
            assert len(pt["log_ratios"]) == 15 and len(pt["pair_records"]) == 15
            assert all(pr["strict_matched"] is True for pr in pt["pair_records"])
            assert pt["ci95_low"] <= c["speed_ratio"] <= pt["ci95_high"]
            assert "mosaic_derivative_permission" in c and "comparator_derivative_permission" in c
        else:
            assert c["speed_ratio"] is None and c["paired_timing"] is None
            if c["status"] == "failed":
                assert "timeout_after_" in c["reason"] or "float(rto" not in c["reason"]
