"""Recompute the committed shared GPU run on CPU. Never creates a CUDA context."""
import json
import hashlib

import pytest

from benchmarks import s06_context, s06_results as results, s06_independent as audit
from benchmarks.s06_pcr8_control import control, DEFAULT_SOURCE


HERE = results.HERE
DATA = HERE/"data"


def equal(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for k, v in actual.items():
            equal(v, saved[k])
    elif isinstance(actual, list):
        for a, b in zip(actual, saved, strict=True):
            equal(a, b)
    elif isinstance(actual, float):
        assert actual == pytest.approx(saved, rel=1e-12, abs=1e-25)
    else:
        assert type(actual) is type(saved) and actual == saved


def test_recompute_results():
    x = results.summarize()
    equal(x, json.loads((HERE/"RESULTS.json").read_text()))
    for key, n in (("main", 144), ("additional", 120)):
        r = x[key]
        assert r["pairs"] == n and r["strict"] == r["solver_wins"] == r["process_wins"] == 0
        assert r["least_init_to_max_cpu"] > 1
        assert r["after_removing_init"] == r["body_plus_teardown_wins"] == 0
    assert len(x["additional"]["body_only_exceptions"]) == 3
    assert x["profiles"]["n"] == 36 and not x["release_eligible"]
    assert all(group[1]["geometric_ratio"] > 1 for group in x["order"].values())
    equal(results.control.analyze(DATA/"controls.jsonl", DATA/"audit.jsonl"),
          json.loads((HERE/"CONTROLS.json").read_text()))


def test_recompute_independent_without_claiming_raw():
    saved = json.loads((HERE/"INDEPENDENT.json").read_text())
    assert saved.pop("negative_controls") == audit.self_test(DATA) == 15
    assert saved.pop("raw_digest_pairs") == 48
    checked = audit.check(DATA)
    assert checked.pop("raw_digest_pairs") == 0
    equal(checked, saved)


def test_generated_pcr8():
    original = DEFAULT_SOURCE.read_text()
    generated = control(original)
    assert hashlib.sha256(generated.encode()).hexdigest() == (
        "0a94976dd59a6376b7d077d0e9fbdd95f1b296cb7195e6a465265c8d17040246")
    with pytest.raises(ValueError):
        control(original.replace("stage == 0 || hybrid", "stage == 1 || hybrid", 1))


def test_driver_cannot_be_warm(tmp_path):
    rows, _ = audit._rows(DATA, "driver")
    rows[0]["active_before"] = 1
    path = tmp_path/"warm.jsonl"
    path.write_text("".join(json.dumps(x)+"\n" for x in rows))
    with pytest.raises(ValueError, match="driver evidence"):
        s06_context.analyze(path)


@pytest.mark.parametrize("field, value", [("global_r", 1), ("get_device", 10**12)])
def test_profile_must_match_workspace(field, value):
    profiles, _ = audit._rows(DATA, "profile")
    refs = {(r["cell"], r["arm"]): r for r in audit._rows(DATA, "audit")[0]}
    row = next(r for r in profiles if r["arm"] == "LH")
    row["phases"][0][field] = value
    with pytest.raises(ValueError):
        results.profiles(profiles, refs)


@pytest.mark.parametrize("label, field, value", [("J", "preload", "default"),
                                                 ("L8", "hybrid_tag", 0),
                                                 ("V", "accepted", 0)])
def test_control_mismatch(label, field, value):
    rows, _ = audit._rows(DATA, "controls")
    snaps, _ = audit._rows(DATA, "controls-load")
    refs = {(r["cell"], r["arm"]): r for r in audit._rows(DATA, "audit")[0]}
    design = json.loads((DATA/"controls-design.json").read_text())
    r = next(r for r in rows if r["label"] == label)
    (r if field == "preload" else r["meta"])[field] = value
    with pytest.raises(ValueError):
        results.controls(rows, design, snaps, refs)


def test_no_implicit_credit_for_overlap():
    from benchmarks.s06_overlap import analyze
    x = analyze(HERE/"overlap", DATA/"audit.jsonl")
    equal(x, json.loads((HERE/"OVERLAP.json").read_text()))
    assert x["pairs"] == x["cpu_finished"] == 48
    assert x["actual_handoffs"] == x["solver_wins"] == x["process_wins"] == 0
    assert x["proofs"] == 12 and x["audited"] == 1457
