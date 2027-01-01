"""P57 replay contract tests. Synthetic metadata here is not device evidence."""
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pytest

from benchmarks.p56_replay import TRACE, _fold, replay57


@pytest.fixture
def ledger(tmp_path):
    exe = Path(__file__).resolve().parents[1] / "build-verify/mosaic_p56_cohort"
    if not exe.is_file():
        pytest.skip("build mosaic_p56_cohort for the native PI fixture")
    x = np.arange(1, 17)/17.
    y = np.column_stack([1+np.sin(2*np.pi*x), 3*np.ones_like(x)]).ravel()
    path = tmp_path/"ledger"
    start = time.perf_counter_ns()
    proc = subprocess.run([exe, "auto", "16", "1e-6", "1e-8", tmp_path/"lib.so",
                           tmp_path/"missing", path], input=y.tobytes(), capture_output=True,
                          check=True, timeout=20)
    end = time.perf_counter_ns()
    out = np.frombuffer(proc.stdout, dtype="<f8").reshape(101, 32)
    row = json.loads(proc.stderr)
    row.update(start_ns=start, end_ns=end, outer_ns=end-start, gate_num=4, gate_den=5,
               gate_hash=row["prefix_hash"], join_after=row["prefix_accepted"])
    return y, out, path, row


def test_p57_clock_and_gate(ledger):
    y, out, path, row = ledger

    def verify(**patch):
        return replay57(y, out, path, {**row, **patch}, 1e-6, 1e-8)["passed"]

    assert verify()
    for patch in (dict(gate_hash=1), dict(join_after=5), dict(gate_num=4.), dict(gate_den=6),
                  dict(outer_ns=10**27), dict(outer_ns=row["ns"]), dict(start_ns=row["start_ns"]+1),
                  dict(end_ns=row["start_ns"]), dict(cpu_lo=123, gpu_hi=456)):
        assert not verify(**patch)
    # One ns over the 0.8 boundary, still under the break-even boundary.
    paid = row["prefix_ns"]
    bounds = dict(paid_ns=paid, cpu_lo=5*paid, gpu_hi=3*paid+1)
    assert verify(**bounds)
    assert not verify(**bounds, gate_num=5)
    assert not verify(paid_ns=paid, cpu_lo=5*paid, gpu_hi=3*paid)


def test_p57_delayed_join(ledger):
    y, out, path, row = ledger
    # Re-encode a later accepted boundary of a real CPU ledger as a synthetic
    # handoff. Both the fourth and sixth acceptances precede any clipped step.
    steps = np.fromfile(path, dtype=TRACE, count=7)
    assert all(steps["accept"]) and steps[-1]["t"]+steps[-1]["h"] < .1
    fingerprint = row["gate_hash"]
    for a in steps[4:6]:
        fingerprint = _fold(fingerprint, (a["t"], a["h"], a["prev"], a["err"], a["eta"]), (0,))
    t, h, prev = map(float, (steps[6]["t"], steps[6]["h"], steps[6]["prev"]))
    packet = _fold(fingerprint, (t, h, prev, 1e-6, 1e-8, max(steps[:6]["eta"])), (0, 6, 2))
    paid = row["prefix_ns"]
    row.update(prefix_hash=fingerprint, prefix_t=t, prefix_h=h, prefix_prev=prev,
               prefix_accepted=6, join_after=6, gpu_accepted=row["accepted"]-6,
               gpu=1, selected=1, launches=1, blocks=1, capacity=1, echo=packet, packet=packet,
               paid_ns=paid, cpu_lo=5*paid, gpu_hi=4*paid, gate_num=5)

    def verify(**patch):
        return replay57(y, out, path, {**row, **patch}, 1e-6, 1e-8)

    good = verify()
    assert good["passed"] and good["gate_verified"] and good["echo_verified"]
    for patch in (dict(gate_hash=fingerprint), dict(prefix_hash=row["gate_hash"]),
                  dict(gate_num=4), dict(gpu_hi=4*paid+1), dict(echo=0),
                  dict(join_after=4), dict(prefix_accepted=161, join_after=161)):
        assert not verify(**patch)["passed"]
    # Inject a state defect below the old relative allowance.
    data = bytearray(path.read_bytes())
    offset = TRACE.itemsize*(row["accepted"]+row["rejected"])
    np.frombuffer(data, dtype="<f8", offset=offset)[0] += 2e-11
    path.write_bytes(data)
    assert verify()["examples"] == ["accepted state mismatch"]
