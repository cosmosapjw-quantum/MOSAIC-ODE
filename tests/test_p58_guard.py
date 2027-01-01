"""Audit the separate P58 jump reserve cohort and its bitwise history links."""
import pytest

from benchmarks import p58_guard_review as review
from benchmarks.p58_guard import guarded
from benchmarks.p58_risk import update


def load(n, folder):
    return review.read(review.ROOT/folder/f"{n}.json")


def test_guard_artifacts():
    stats = review.review()
    assert tuple(stats) == review.GRIDS
    for result in stats.values():
        assert result["forced"]["guarded_misses"] <= result["forced"]["plain_misses"]
        assert result["B"]["gpu"]==4
        for key in "VW":
            a = result[key]
            assert a["gpu"]+a["lost_votes"] == a["plain_votes"] <= 4
            assert a["forecast_misses"] <= a["same_admitted_plain_misses"] <= a["gpu"]
            assert a["ceiling_misses"] <= a["forecast_misses"]
            if a["gpu"]<4:
                assert not a["observed"] and not a["strict_08"]


def test_old_overrun_reclassified_offline():
    rows = load(16384,"cold")["rows"]
    m = rows[4]["V"]
    profile, plain, reserve = review.budget(16384,rows[:4],m["paid_ns"],5)
    assert m["gpu_hi"]==plain==817663232
    assert reserve==57800044
    assert m["outer_ns"]-m["paid_ns"]-plain==9271607
    assert m["outer_ns"]<=profile[1]+m["paid_ns"]<=profile[0]
    state = None
    for z in rows[:4]:
        state = update(state,z["A"],z["B"])
    assert guarded(state,rows[:4],5).encode() == profile[-1]
    with pytest.raises(ValueError):
        review.budget(16384,rows[:3],m["paid_ns"],5)


@pytest.mark.parametrize("key,field", [
    ("O","output_sha"),("B","packet"),("A","hash"),("V","profile_sha"),
    ("W","gate_num"),("W","prefix_prev"),("A","outer_ns"),("O","label"),
])
def test_tampering(key,field):
    cell = load(4096,"guard")
    m = cell["rows"][4][key]
    m[field] = "changed" if isinstance(m[field],str) else m[field]+1
    with pytest.raises(ValueError):
        review.verify(4096,cell,load(4096,"cold"))


def test_lookahead_shadow_and_denominator():
    cell, prior = load(4096,"guard"), load(4096,"cold")
    with pytest.raises(ValueError,match="identity"):
        review.verify(4096,cell,prior,cell["rows"][0]["A"]["end_ns"])
    prior["replay"]["A"]["passed"] = False
    with pytest.raises(ValueError,match="shadow"):
        review.verify(4096,cell,prior)
    del cell["rows"][4]["O"]
    with pytest.raises(ValueError,match="denominator"):
        review.verify(4096,cell,load(4096,"cold"))
