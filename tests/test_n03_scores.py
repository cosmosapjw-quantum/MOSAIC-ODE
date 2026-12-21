import json
from pathlib import Path

import numpy as np
import pytest

from weaveode import _native

SPEC = json.loads((Path(__file__).parents[1] / "research/mosaic_v10/N03/START_SPEC.json").read_text())


@pytest.mark.parametrize("row", SPEC["score_fixtures"], ids=lambda r: r["id"])
def test_score_extremes(row):
    x = SPEC["score_fixture_defaults"] | row

    def evaluate():
        return _native.vector_bdf1_scores_from_rhs(
            np.array([[x["candidate"]]], dtype=float), np.array([[x["rhs"]]], dtype=float),
            np.array([x["previous"]], dtype=float), x["h"], np.array([x["atol"]], dtype=float),
            x["rtol"],
        )[0]

    if row["expected"] == "reject":
        with pytest.raises(RuntimeError):
            evaluate()
    else:
        assert evaluate() == row.get("score", row.get("score_if_finite"))


def test_wrms_dynamic_range():
    a = np.array([[1e308, 0], [1e-200, -1e-200], [0, 0]])
    got = _native.wrms_scores(a, np.ones(2))
    np.testing.assert_array_max_ulp(got, np.array([1e308 / np.sqrt(2), 1e-200, 0]), maxulp=1)
    with pytest.raises(RuntimeError):
        _native.wrms_scores(a, np.full(2, 1e-300))
