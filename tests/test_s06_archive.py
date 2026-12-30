"""Check arithmetic on the CPU observations without timing anything in CI."""
import json
from pathlib import Path

import pytest

from benchmarks.s06_pairs import aggregate

ROOT = Path(__file__).resolve().parents[1] / "research/s06_cold_ivp_20261230"


def test_all_archived_pairs():
    computed = aggregate(ROOT / "pairs")
    saved = json.loads((ROOT / "SUMMARY.json").read_text())
    assert computed["sha256"] == saved["sha256"]
    assert computed["accepted_step_replays"] == 13376
    assert computed["pairs"] == 192 and computed["distinct_paths"] == 12
    assert computed["release_eligible"] is False
    for key in ("primary-cpu-orbit", "primary-orbit-control", "reverse-cpu-orbit", "reverse-orbit-control"):
        assert computed[key]["equal_cell_geomean"] == pytest.approx(saved[key]["equal_cell_geomean"])
    science = json.loads((ROOT / "CPU_SCIENCE.json").read_text())
    assert science["binary"] == computed["sources"]["common"]["binary"]
    assert len(science["cells"]) == science["matched"] == 12
    assert sum(x[k]["audited"] for x in science["cells"].values() for k in "AB") == 2914
    for cell in science["cells"].values():
        assert cell["matched"] and all(cell[k]["audited"] == cell[k]["accepted"] for k in "AB")


def test_corrupt_timing(tmp_path):
    first = "primary-cpu-orbit.jsonl"
    row = (ROOT / "pairs" / first).read_text().splitlines()
    cell = json.loads(row[0])
    cell["rows"][0]["a"] *= 2
    row[0] = json.dumps(cell)
    (tmp_path / first).write_text("\n".join(row)+"\n")
    with pytest.raises(ValueError, match="telemetry"):
        aggregate(tmp_path)
