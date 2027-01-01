"""Offline cross-check of the shared-host campaign and a native PI replay."""
import json
from pathlib import Path
from statistics import median
import subprocess

import numpy as np
import pytest

from benchmarks.p56_campaign import KEYS, paired, sha, train_profile
from benchmarks.p56_replay import replay
from benchmarks.p56_review import read, verify_join


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research/p56_schur_pi_20270101/RESULTS.json"


def test_p56_all_denominators_and_frozen_policy():
    run = read(REPORT)
    assert run["release_eligible"] is False
    assert set(run["cells"]) == {f"{n}-{k}" for n, k in KEYS}
    rows, checks, selected = 0, [], {}
    for key, cell in run["cells"].items():
        training, validation = cell["pair_records"][:3], cell["pair_records"][3:]
        assert len(validation) == 4
        line = train_profile(training)
        budget = (*map(int, line.split()[-2:]), int(line.split()[-3]), sha(line.encode()))
        shadow = cell["shadow"]
        assert set(cell["replay"]) == set(shadow) == {"cpu", "train", "auto"}
        for row in shadow.values():
            verify_join(row, budget)
        checks.extend(cell["replay"].values())
        for j, (a, b) in enumerate(training + validation):
            assert paired(a, b) and a["key"] == key
            assert a["mode"] == "cpu" and b["mode"] == ("train" if j < 3 else "auto")
            assert a["label"] == b["label"] == (f"c{j}" if j < 3 else f"v{j-3}")
            for row in (a, b):
                verify_join(row, budget)
                for field in ("hash", "packet", "echo", "gpu", "output_sha", "errors", "gap"):
                    assert row[field] == shadow[row["mode"]][field]
                rows += 1
        v = cell["validation"]
        for prefix, clock in (("", "ns"), ("outer_", "outer_ns")):
            assert v[prefix+"speedup"] == median(a[clock] for a,b in validation) / median(
                b[clock] for a,b in validation)
        assert v["measured_08"] == (5*max(b["ns"] for a,b in validation)
                                    <= 4*min(a["ns"] for a,b in validation))
        selected[key] = sum(b["gpu"] for a,b in validation)
        assert v["gpu_count"] == selected[key]
    assert rows == run["timed_arms"] == 112 and len(checks) == run["shadows"] == 24
    assert sum(selected.values()) == selected["16384-9"] == 4
    assert [x["row"]["code"] for x in run["controls"]] == [-92, -90, 0]
    checks.extend(x["replay"] for x in run["controls"])
    assert all(r["passed"] and r["outputs"] == 101 for r in checks)
    assert sum(r["audited_accept_count"] for r in checks) == run["accepted"] == 8226
    assert sum(r["audited_reject_count"] for r in checks) == run["rejected"] == 17
    assert sum(r["false_acceptances"] for r in checks) == run["false_acceptances"] == 0


def test_p56_reject_spurious_speedup():
    cell = read(REPORT)["cells"]["16384-9"]
    row = cell["pair_records"][-1][1]
    budget = tuple(row[k] for k in ("cpu_lo", "gpu_hi", "prefix_hash", "profile_sha"))
    for patch in (dict(echo=999, packet=888), dict(gpu=0), dict(paid_ns=row["ns"]),
                  dict(profile_sha="wrong"), dict(cpu_lo=True), dict(kernel_ns=0)):
        with pytest.raises(ValueError):
            verify_join({**row, **patch}, budget)


def test_p56_auto_missing_profile_and_corrupt_ledger(tmp_path):
    exe = ROOT / "build-verify/mosaic_p56_cohort"
    if not exe.is_file():
        pytest.skip("build mosaic_p56_cohort in build-verify for the native check")
    x = np.arange(1, 17)/17.
    y = np.column_stack([1+np.sin(2*np.pi*x), 3*np.ones_like(x)]).ravel()
    ledger = tmp_path/"steps"
    result = subprocess.run([exe, "auto", "16", "1e-6", "1e-8", tmp_path/"lib.so",
                             tmp_path/"missing", ledger], input=y.tobytes(), capture_output=True,
                            check=True)
    out = np.frombuffer(result.stdout, dtype="<f8").reshape(101, 32)
    m = json.loads(result.stderr)
    assert not m["gpu"] and not m["selected"] and not m["launches"]

    def verify(z=out, **patch):
        return replay(y, z, ledger, {**m, **patch}, 1e-6, 1e-8)["passed"]

    assert verify()
    assert not verify(packet=888, echo=999)
    assert not verify(prefix_prev_rejected=1)
    assert not verify(prefix_prev=-1.)
    assert not verify(cpu_lo=100, gpu_hi=200, paid_ns=500000, selected=1, gpu=1,
                      launches=1, blocks=1, capacity=1, gpu_accepted=m["accepted"]-4)
    wrong = out.copy()
    wrong[1, 0] += .01
    assert not verify(wrong)
    ledger.write_bytes(ledger.read_bytes()[:-1])
    assert not verify()
