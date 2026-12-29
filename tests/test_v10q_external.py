"""M10Q-N08 external solver equal-error matrix schema and publication-gate tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import run_v10q_external as ext_mod
from benchmarks.calibrate_v10r_policy import canonical_policy_sha256
from benchmarks.run_v10q_external import (
    COMPARATORS,
    TARGETS,
    _run_scipy_subproc,
    run_dedicated_confirmation_external_matrix,
    verify_policy_for_external,
)

ROOT = Path(__file__).resolve().parents[1]
N08_DIR = ROOT / "research/mosaic_v10q_qualification/N08"


def _make_cell_routes() -> dict[str, dict]:
    return {
        f"{cid}:{tau:.0e}": {
            "cal_cell_id": f"cal-{cid}:{tau:.0e}",
            "case_id": cid,
            "route": "RODAS5P_BANDED" if cid < 2 else "DOPRI5_DENSE",
            "rtol": tau,
            "atol": tau / 100.0,
            "admissible": cid == 3,
            "preferred_cold_mode": "serial-gpu" if cid == 3 else "cpu-abstain",
        }
        for cid in range(4)
        for tau in TARGETS
    }


def test_n08_verify_policy_rejects_missing_corrupt_and_empty_cells(tmp_path: Path) -> None:
    missing = tmp_path / "POLICY.json"
    ok, reason = verify_policy_for_external(missing)
    assert ok is False and reason == "missing_frozen_N07_POLICY_json"

    not_obj = tmp_path / "list.json"
    not_obj.write_text(json.dumps(["bad"]), encoding="utf-8")
    ok, reason = verify_policy_for_external(not_obj)
    assert ok is False and reason == "invalid_policy_json_not_object"

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text(json.dumps({"admissible_cells": ["cal-0:1e-04"], "policy_sha256": "0" * 64}), encoding="utf-8")
    ok, reason = verify_policy_for_external(corrupt)
    assert ok is False and reason == "corrupt_N07_POLICY_sha256"

    empty = {"schema_version": 1, "admissible_cells": []}
    empty["policy_sha256"] = canonical_policy_sha256(empty)
    empty_p = tmp_path / "empty.json"
    empty_p.write_text(json.dumps(empty), encoding="utf-8")
    ok, reason = verify_policy_for_external(empty_p)
    assert ok is False and reason == "policy_has_zero_admissible_cells"

    bad_bool = {"schema_version": 1, "admissible_cells": True}
    bad_bool["policy_sha256"] = canonical_policy_sha256(bad_bool)
    bad_bool_p = tmp_path / "bad_bool.json"
    bad_bool_p.write_text(json.dumps(bad_bool), encoding="utf-8")
    ok, reason = verify_policy_for_external(bad_bool_p)
    assert ok is False and reason == "invalid_admissible_cells_type"

    bad_elem = {"schema_version": 1, "admissible_cells": [123]}
    bad_elem["policy_sha256"] = canonical_policy_sha256(bad_elem)
    bad_elem_p = tmp_path / "bad_elem.json"
    bad_elem_p.write_text(json.dumps(bad_elem), encoding="utf-8")
    ok, reason = verify_policy_for_external(bad_elem_p)
    assert ok is False and reason == "invalid_admissible_cells_type"

    good = {"schema_version": 1, "admissible_cells": ["cal-3:1e-08"]}
    good["policy_sha256"] = canonical_policy_sha256(good)
    good_p = tmp_path / "good.json"
    good_p.write_text(json.dumps(good), encoding="utf-8")
    ok, reason = verify_policy_for_external(good_p)
    assert ok is True and reason is None
    ok, reason = verify_policy_for_external(good_p, require_cell_routes=True)
    assert ok is False and reason == "missing_or_incomplete_cell_routes"

    full = {"schema_version": 1, "admissible_cells": ["cal-3:1e-08"], "cell_routes": _make_cell_routes()}
    full["policy_sha256"] = canonical_policy_sha256(full)
    full_p = tmp_path / "full.json"
    full_p.write_text(json.dumps(full), encoding="utf-8")
    ok, reason = verify_policy_for_external(full_p, require_cell_routes=True)
    assert ok is True and reason is None


def test_n08_scipy_subproc_runs_single_threaded() -> None:
    import subprocess, sys
    env = ext_mod._single_thread_env()
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert env[k] == "1"
    probe = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-c",
            "import json, os; print(json.dumps({k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}))",
        ],
        env=env,
        text=True,
    )
    assert json.loads(probe) == {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    sec, traj, nfev = _run_scipy_subproc("Radau", "brusselator", 256, 1e-4, 1e-6)
    assert sec > 0.0 and nfev > 0 and traj.shape == (101, 256) and np.isfinite(traj).all()


def test_n08_dedicated_confirmation_publication_gating(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Build tiny synthetic confirmation refs (exact shapes matching CASES).
    dims = (512, 2048, 2048, 4096)
    for cid, dim in enumerate(dims):
        base = np.ones((101, dim), dtype=np.float64)
        np.save(tmp_path / f"{cid}-Radau.npy", base)
        np.save(tmp_path / f"{cid}-BDF.npy", base)

    def _fake_mosaic(cid: int, route: str, rtol: float, atol: float, cold_mode: str):
        arr = np.ones((101, dims[cid]), dtype=np.float64) + 0.5 * rtol
        return 0.5, arr, {"gpu": cold_mode != "cpu-abstain"}

    def _fake_scipy(method: str, model: str, dim: int, rtol: float, atol: float):
        arr = np.ones((101, dim), dtype=np.float64) + 0.5 * rtol
        return 1.0, arr, 42

    monkeypatch.setattr(ext_mod, "_run_mosaic_cold_confirm", _fake_mosaic)
    monkeypatch.setattr(ext_mod, "_run_scipy_subproc", _fake_scipy)
    monkeypatch.setattr(ext_mod, "probe_comparators", lambda: {
        c: {"available": c in ("scipy_radau", "scipy_dop853"), "missing_reason": None if c in ("scipy_radau", "scipy_dop853") else "unavailable"}
        for c in COMPARATORS
    })
    pol = {"schema_version": 1, "admissible_cells": ["cal-3:1e-04"], "cell_routes": _make_cell_routes()}
    pol["policy_sha256"] = canonical_policy_sha256(pol)

    # 1. Fewer than 15 pairs -> NEVER publish speed ratios or official_external_matrix_valid.
    monkeypatch.setattr(ext_mod, "check_host", lambda: {"host_dedicated": True})
    with pytest.raises(ValueError):
        run_dedicated_confirmation_external_matrix(
            {"admissible_cells": ["cal-3:1e-04"], "policy_sha256": "0" * 64},
            {"host_dedicated": True},
            {"sha_overlap_count": 0},
            pairs=15,
            ref_dir=tmp_path,
        )
    res_2 = run_dedicated_confirmation_external_matrix(
        pol, {"host_dedicated": True}, {"sha_overlap_count": 0}, pairs=2, ref_dir=tmp_path
    )
    assert res_2["official_external_matrix_valid"] is False
    assert res_2["diagnostic_mode"] == "dedicated_partial_pairs_diagnostic"
    assert res_2["speed_ratios_published"] == 0
    assert all(r["speed_ratio"] is None for r in res_2["rows"])

    # 2. Contaminated host_end -> NEVER publish speed ratios.
    monkeypatch.setattr(ext_mod, "check_host", lambda: {"host_dedicated": False})
    res_bad = run_dedicated_confirmation_external_matrix(
        pol, {"host_dedicated": True}, {"sha_overlap_count": 0}, pairs=15, ref_dir=tmp_path
    )
    assert res_bad["official_external_matrix_valid"] is False
    assert res_bad["diagnostic_mode"] == "confirmation_contaminated_abort"
    assert res_bad["speed_ratios_published"] == 0

    # 3. Dedicated pre+post and 15 strictly matched AB/BA pairs -> publish 24 ratios, still prohibit broad superiority.
    monkeypatch.setattr(ext_mod, "check_host", lambda: {"host_dedicated": True})
    res_ok = run_dedicated_confirmation_external_matrix(
        pol, {"host_dedicated": True}, {"sha_overlap_count": 0}, pairs=15, ref_dir=tmp_path
    )
    assert res_ok["official_external_matrix_valid"] is True
    assert res_ok["denominator_total_cells"] == 72
    assert res_ok["status_counts"]["matched"] == 24
    assert res_ok["speed_ratios_published"] == 24
    assert res_ok["broad_superiority_claim_prohibited"] is True
    for r in res_ok["rows"]:
        if r["status"] == "matched":
            assert r["dedicated_15_ab_ba_pairs"] is True
            assert abs(r["speed_ratio"] - 2.0) < 1e-12
            assert len(r["speed_ratio_ci95"]) == 2


def test_n08_external_diagnostic_denominator_and_no_broad_claim() -> None:
    path = N08_DIR / "EXTERNAL_DIAGNOSTIC_SHARED_HOST.json"
    if not path.is_file():
        pytest.skip("N08 diagnostic not generated yet")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["plan_id"] == "MOSAIC-V10Q-QUALIFICATION-20261226"
    assert data["node_id"] == "M10Q-N08"
    assert data["host_dedicated"] is False
    assert data["official_external_matrix_valid"] is False
    assert data["diagnostic_mode"] == "shared_cpu_diagnostic"
    assert data["disjointness"]["sha_overlap_count"] == 0
    assert set(data["comparators"]) == set(COMPARATORS)
    assert data["denominator_total_cells"] == 72
    assert len(data["rows"]) == 72
    assert sum(data["status_counts"].values()) == 72
    assert set(data["status_counts"]) == {"matched", "unmatched", "failed", "unavailable"}
    assert data["broad_superiority_claim_prohibited"] is True
    assert data["speed_ratios_published"] == 0
    assert all(r["speed_ratio"] is None for r in data["rows"])
    assert not (N08_DIR / "EXTERNAL.json").exists()