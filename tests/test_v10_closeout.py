"""Check the recorded HOLD against the frozen plan and native evidence."""

from hashlib import sha256
import json
from pathlib import Path

from benchmarks.audit_v10 import audit


def read(path):
    return json.loads(Path(path).read_text())


def test_finite_closeout_and_qualification():
    ssot = read("SSOT.json")
    graph = read(ssot["graph"])
    state = read(ssot["execution_state"])
    nodes = [n["id"] for n in graph["nodes"]]
    assert state["dag_status"] == ssot["status"] == "DAG_CLOSED"
    assert ssot["next_node"] is state["next_node"] is None
    assert state["ready_nodes"] == []
    assert state["completed_nodes"] == nodes
    assert set(state["available_ports"]) == {
        p["port"] for n in graph["nodes"] for p in n["outputs"]
    }
    for node in graph["nodes"]:
        entry = state["nodes"][node["id"]]
        receipt = read(entry["closeout"])
        assert entry["execution_state"] == receipt["execution_state"] == "completed"
        assert entry["outcome"] == receipt["outcome"]
        assert receipt["node_id"] == node["id"]
        for name, digest in receipt.get("artifacts_sha256", {}).items():
            assert (
                sha256((Path(node["record_directory"]) / name).read_bytes()).hexdigest()
                == digest
            )
    root = Path("research/mosaic_v10")
    qualification = audit(root / "N11")
    assert qualification == read(root / "N11/QUALIFICATION.json")
    assert not qualification["cold"]["passed"]
    matrix = read(root / "N12/SUPPORT_MATRIX.json")
    assert [r["node"] for r in matrix["rows"]] == nodes[:-1]
    for row in matrix["rows"]:
        assert row["outcome"] == state["nodes"][row["node"]]["outcome"]
        for path, digest in row["evidence"].items():
            assert sha256(Path(path).read_bytes()).hexdigest() == digest
    terminal = read(root / "N12/DAG_CLOSEOUT.json")
    assert terminal["release_decision"] == state["release_decision"] == "HOLD"
    assert terminal["automatic_next_nodes"] == 0
