import numpy as np
import pytest
from benchmarks.qualification import CELLS, assess, errors, matching


def test_external_error_and_strict_matching():
    ref = np.ones((101, 512))
    assert np.allclose(errors(1.01 * ref, ref), [0.01, 0.01])
    with pytest.raises(ValueError):
        errors(ref[:-1], ref)
    assert matching(1e-4, 8e-5, 8e-5, 1e-6)
    assert not matching(1e-4, 8e-5, 8e-5, 2e-6)
    assert not matching(1e-4, 0, 0, 0)
    assert not matching(1e-4, 5e-5, 7e-5, 0)


def test_speed_gate():
    assert not assess([])["passed"]


def fixture_pairs():
    for cell in CELLS:
        for i in range(15):

            def arm(key):
                return dict(
                    seconds=2.0 if key == "A" else 1.0,
                    outputs=101,
                    complete=True,
                    empty_cache=True,
                    initialization_included=True,
                    synchronized=True,
                    gpu=key == "B",
                    process=f"{cell}-{i}-{key}",
                    l2=cell[2] / 2,
                    wrms=cell[2] / 2,
                )

            yield dict(
                cell=cell,
                block=i,
                order="AB" if i % 2 == 0 else "BA",
                phase="cold_single_ivp",
                host="dedicated_host",
                policy_sha256="ab" * 32,
                A=arm("A"),
                B=arm("B"),
                disagreement={"l2": 0.0, "wrms": 0.0},
            )


def test_paired_bootstrap_and_rejection_boundaries():
    rows = list(fixture_pairs())
    stats = assess(rows)
    assert stats["passed"] and stats["ci95"] == pytest.approx([2, 2])
    assert not assess(rows + [rows[0]])["passed"]
    assert not assess(rows[1:])["passed"]
    for field, value in [("phase", "warm"), ("host", "shared"), ("order", "BA")]:
        assert not assess([{**rows[0], field: value}] + rows[1:])["passed"]
    for field, value in [
        ("seconds", np.nan),
        ("outputs", 100),
        ("empty_cache", False),
        ("process", rows[1]["A"]["process"]),
        ("wrms", 0.1),
    ]:
        assert not assess(
            [{**rows[0], "A": {**rows[0]["A"], field: value}}] + rows[1:]
        )["passed"]
    for row in rows:
        row["B"]["seconds"] = 2.0
    assert not assess(rows)["passed"]
    for row in rows:
        row["B"]["seconds"] = 2.01 if row["cell"][0] == "gray_scott" else 0.5
    stats = assess(rows)
    assert stats["ci95"][0] > 1 and not stats["passed"]
