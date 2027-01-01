"""Check the combined read-only decision and distinguish package provenance."""
from pathlib import Path

import pytest

from tools import evaluate_p58_integration as gate


def test_release_remains_separate():
    result = gate.evaluate()
    assert result["decision"] == "HOLD"
    assert not any(result[k] for k in ("launch_authority", "release_authority", "automatic_promotion"))
    recovery = result["recovery"]
    assert recovery["status"]["P12"] == "achieved"
    assert recovery["status"]["P08"] == "refuted_within_scope"
    assert recovery["status"]["P09"] == recovery["status"]["P10"] == "blocked"
    assert not recovery["package_replay_verified_now"]
    study = result["diagnostic_only"]
    assert not study["release_eligible"] and not study["raw_ledgers_replayed_now"]
    assert study["cold_processes"] == 208
    assert study["guarded"][12288]["V"]["strict_08"]
    assert not any(r["W"]["strict_08"] for r in study["guarded"].values())
    assert sum(c["wins"] for run in study["geometry"] for c in run.values()) == 0


def test_missing_and_unbound_receipts(tmp_path):
    with pytest.raises(ValueError, match="supply both"):
        gate.production(Path("dummy"), None)
    bad = tmp_path/"receipt.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="unbound package"):
        gate.production(bad,bad)


def test_reject_promotion():
    with pytest.raises(ValueError, match="authority"):
        gate.hold({"passed": True, "errors": [], "decision":"HOLD", "release_authority": True})


def test_geometric_arm_swap():
    doc = gate.read(gate.STUDY/"GEO_FINAL.json")
    doc["cases"]["s2"]["pairs"][0]["B"]["meta"]["gpu"] = 0
    with pytest.raises(ValueError, match="geometry receipt"):
        gate.geometry(doc)


def test_reject_mixed_attempts():
    docs={name:gate.read(gate.STUDY/name) for name in ("CHAIN.json","FUSION.json","TRANSFER.json")}
    docs["CHAIN.json"]["ledgers"]["4096-audit-B.ledger"]["packet"]=0
    with pytest.raises(ValueError,match="step identity"):
        gate.crossover(docs)
