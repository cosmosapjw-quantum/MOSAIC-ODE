"""Verify MOSAIC-V10P-PRODGRADE-20261226 closeout, hash chains, and qualification invariants.

Coexists with frozen tests/test_v10_closeout.py (MOSAIC-V10-PROD-20261214 HOLD)
and closed tests/test_v10r_closeout.py (MOSAIC-V10R-PROMOTE-20261225 SCOPED_RC).
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.qualification import CELLS, assess

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_N01_POLICY_SHA = "84a2764eda4cad0244ba7bbdb2dd72706d9b28df88261dc27c412822973d630c"
EXPECTED_N04_POLICY_SHA = "842dbd11d2db2dc4e7a09adc546a195be741940eb405cab7b465989da147f4cf"


def _read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path: str | Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def test_frozen_v10_and_closed_v10r_intact():
    v10 = _read_json(ROOT / "SSOT.json")
    assert v10["plan_id"] == "MOSAIC-V10-PROD-20261214"
    assert v10["status"] == "DAG_CLOSED"
    assert v10["release_decision"] == "HOLD"
    assert v10["next_node"] is None

    v10r = _read_json(ROOT / "SSOT_REMEDIATION.json")
    assert v10r["plan_id"] == "MOSAIC-V10R-PROMOTE-20261225"
    assert v10r["status"] == "DAG_CLOSED"
    assert v10r["release_decision"] == "SCOPED_RC"
    assert v10r["next_node"] is None


def test_v10p_closeout_and_hash_chain():
    ssot = _read_json(ROOT / "SSOT_PRODGRADE.json")
    graph = _read_json(ROOT / ssot["graph"])
    state = _read_json(ROOT / ssot["execution_state"])
    nodes = [n["id"] for n in graph["nodes"]]

    assert ssot["plan_id"] == graph["plan_id"] == state["plan_id"] == "MOSAIC-V10P-PRODGRADE-20261226"
    assert graph["topology_locked"] is True
    assert graph["new_nodes_permitted"] is False
    assert ssot["automatic_next_versions"] == 0
    assert nodes == [f"M10P-N0{i}" for i in range(1, 7)]
    assert state["dag_status"] == ssot["status"] == "DAG_CLOSED"
    assert ssot["next_node"] is state["next_node"] is None
    assert state["ready_nodes"] == []
    assert state["completed_nodes"] == nodes
    assert set(state["available_ports"]) == {
        p["port"] for n in graph["nodes"] for p in n["outputs"]
    }

    for node in graph["nodes"]:
        entry = state["nodes"][node["id"]]
        receipt = _read_json(ROOT / entry["closeout"])
        assert entry["execution_state"] == receipt["execution_state"] == "completed"
        assert entry["outcome"] == receipt["outcome"]
        assert receipt["node_id"] == node["id"]
        assert receipt["llm_execution_policy"] == "gemini_only_no_local_llm_no_bonsai_27b"
        for name, digest in receipt.get("artifacts_sha256", {}).items():
            assert _sha256(ROOT / node["record_directory"] / name) == digest

    # Policy hash chain: N01 -> N04 -> N06
    n01_policy = _read_json(ROOT / "research/mosaic_v10p_prodgrade/N01/CALIBRATION_POLICY_V2.json")
    assert n01_policy["policy_sha256"] == canonical_policy_sha256(n01_policy) == EXPECTED_N01_POLICY_SHA

    n04_policy = _read_json(ROOT / "research/mosaic_v10p_prodgrade/N04/FROZEN_PRODGRADE_POLICY.json")
    assert n04_policy["policy_sha256"] == canonical_policy_sha256(n04_policy) == EXPECTED_N04_POLICY_SHA
    assert n04_policy["upstream_calibration_policy_sha256"] == EXPECTED_N01_POLICY_SHA

    n06 = ROOT / "research/mosaic_v10p_prodgrade/N06"
    cold_rows = [
        json.loads(line)
        for line in (n06 / "cold_pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    warm_rows = [
        json.loads(line)
        for line in (n06 / "warm_pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cold_rows) == 180
    assert len(warm_rows) == 180
    assert {tuple(r["cell"]) for r in cold_rows} == set(CELLS)
    assert {tuple(r["cell"]) for r in warm_rows} == set(CELLS)
    assert all(r["policy_sha256"] == EXPECTED_N04_POLICY_SHA for r in cold_rows)
    assert all(r["policy_sha256"] == EXPECTED_N04_POLICY_SHA for r in warm_rows)
    assert {r["cell"][0] for r in warm_rows if r["B"].get("gpu") is True} == {
        "brusselator",
        "gray_scott",
        "allen_cahn",
    }

    qual = _read_json(n06 / "QUALIFICATION.json")
    assert qual["policy_sha256"] == EXPECTED_N04_POLICY_SHA
    assert qual["upstream_calibration_policy_sha256"] == EXPECTED_N01_POLICY_SHA
    assert qual["cold_official"] == assess(cold_rows)
    assert qual["cold_pairs_jsonl_sha256"] == _sha256(n06 / "cold_pairs.jsonl")
    assert qual["warm_pairs_jsonl_sha256"] == _sha256(n06 / "warm_pairs.jsonl")
    assert qual["high_dim_crossover_json_sha256"] == _sha256(n06 / "high_dim_crossover.json")
    assert qual["external_scipy_json_sha256"] == _sha256(n06 / "external_scipy.json")
    assert qual["cold_error_matched_diagnostic"]["false_acceptances_total"] == 0
    assert qual["warm_summary"]["all_12_cells_180_pairs"]["false_acceptances_total"] == 0

    matrix = _read_json(n06 / "SUPPORT_MATRIX.json")
    assert [r["node"] for r in matrix["rows"]] == nodes[:-1]
    assert matrix["scope"]["regular_mass"] == "experimental"
    assert matrix["scope"]["dae"] == "research_only"
    assert matrix["scope"]["identity_mass_ode"]["status"] in ("production", "scoped_rc", "supported")
    assert set(matrix["scope"]["wheel_gpu_libraries"]) == {
        "libmosaic_gpu.so",
        "libmosaic_cuda_fast.so",
        "libmosaic_nvrtc_fast.so",
    }
    for row in matrix["rows"]:
        assert row["outcome"] == state["nodes"][row["node"]]["outcome"]
        for rel_path, digest in row["evidence"].items():
            assert _sha256(ROOT / rel_path) == digest

    terminal = _read_json(n06 / "DAG_CLOSEOUT.json")
    assert terminal["plan_id"] == "MOSAIC-V10P-PRODGRADE-20261226"
    assert terminal["release_decision"] == state["release_decision"]
    assert terminal["release_decision"] in ("PRODUCTION_RELEASE", "SCOPED_RC", "HOLD")
    if terminal["release_decision"] == "PRODUCTION_RELEASE":
        assert qual["cold_official"]["passed"] is True
    assert terminal["automatic_next_nodes"] == 0

    source_commit = (n06 / "SOURCE_COMMIT").read_text(encoding="utf-8").strip()
    assert len(bytes.fromhex(source_commit)) == 20
    assert (n06 / "wheel_smoke.log").is_file()
    assert (n06 / "asan_ubsan.log").is_file()
    assert (n06 / "device_suite.log").is_file()

    # Verify N06/SHA256SUMS covers every listed artifact.
    sums_lines = [
        line.strip()
        for line in (n06 / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(sums_lines) >= 12
    for line in sums_lines:
        expected_hex, rel_name = line.split(None, 1)
        rel_name = rel_name.lstrip("*")
        assert _sha256(n06 / rel_name) == expected_hex
