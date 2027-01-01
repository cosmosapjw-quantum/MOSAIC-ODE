"""Adversarial checks and immutable P57 regression for the P58 diagnostic."""
from dataclasses import replace
from fractions import Fraction

import pytest

from benchmarks import p58_risk as risk


def fixture():
    c = risk.pinned()[0]["cells"]["8192"]["c"][0]
    a, b = c["A"], c["B"]
    return a, b, risk.update(None, a, b)


def test_history():
    result = risk.summary()
    for method, expected in zip(risk.METHODS, (
            ((13, 32, 13, 0), (10, 16, 10, 1)),
            ((4, 32, 4, 0), (2, 12, 2, 1)),
            ((0, 28, 0, 0), (1, 12, 1, 1)),
            ((0, 26, 0, 0), (0, 8, 0, 0)))):
        for num, (known_miss, kept, misses, over) in zip((5, 4), expected):
            assert result[method][num] == dict(
                total=36 if num == 5 else 32, known=32 if num == 5 else 16,
                known_misses=known_miss, retained=kept, misses=misses,
                ceiling_misses=over, paired_losses=0)


def test_decomposition_and_overlap():
    _, b, _ = fixture()
    assert sum(risk.partition(b)) == b["outer_ns"] - b["prefix_ns"]
    for fields in (dict(kernel_ns=b["ns"]), dict(joined_ns=b["prefix_ns"]),
                   dict(shadow=True), dict(end_ns=b["end_ns"]+1)):
        with pytest.raises(ValueError):
            risk.partition({**b, **fields})


def test_contaminated_history():
    a, b, state = fixture()
    for fields in (dict(role="V"), dict(paid_ns=1), dict(cells=123), dict(gpu=0)):
        with pytest.raises(ValueError):
            risk.update(None, a, {**b, **fields})
    with pytest.raises(ValueError, match="out of order"):
        risk.update(state, a, b)
    with pytest.raises(ValueError, match="mixed"):
        risk.update(state, a, dict(b, gate_hash=1+b["gate_hash"]))


def test_forecast_inputs():
    _, b, state = fixture()
    t, g = state.end_ns+1, b["gate_hash"]
    for args in ((1, 4, t-1, g), (1, 4, t, g+1), (True, 4, t, g),
                 (0, 5, t, g), (1, 6, t, g)):
        with pytest.raises(ValueError):
            state.predict(*args)
    s = replace(state, slope=Fraction(1, 3), cpu_lo=13, maxima=(1, 2), worst=3)
    assert s.predict(6, 4, t, g).admitted
    assert not s.predict(7, 4, t, g).admitted
    s = replace(s, slope=Fraction(10000000001, 10000000000))
    assert s.predict(10000000001, 5, t, g).remainder == 10000000005


def test_identical_prefix_arbitrary_post_gate_delay():
    _, b, state = fixture()
    f = state.predict(b["prefix_ns"], 5, state.end_ns+1, b["gate_hash"])
    assert f.admitted
    # Unseen scheduling delay after admission defeats any empirical forecast.
    observed = f.remainder + max(1, f.ceiling - f.remainder + 1)
    assert observed > f.ceiling >= f.remainder


def test_prequential(monkeypatch):
    def scores():
        return [r for r in risk.replay() if r["n"] == 8192 and r["method"] == "expanding"]
    before = scores()
    assert [r["samples"] for r in before] == [3, 4, 5, 6] + [7]*8
    docs = risk.pinned()
    b = docs[0]["cells"]["8192"]["v"][0]["B"]
    # Future forced-arm outcome changes the next forecast only.
    b["prefix_ns"] //= 2
    monkeypatch.setattr(risk, "pinned", lambda: docs)
    after = scores()
    assert before[0] == after[0]
    assert before[1]["forecast_ns"] < after[1]["forecast_ns"]


def test_pins(monkeypatch):
    monkeypatch.setitem(risk.PINS, "RESULTS", "0"*64)
    with pytest.raises(ValueError, match="bytes"):
        risk.pinned()
