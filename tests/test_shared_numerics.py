"""Regression guards for MOSAIC-SHARED-20261230 S04 CPU numerics runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NUMERICS_PATH = ROOT / "research/mosaic_shared_20261230/S04/NUMERICS.json"


def test_shared_numerics_refuses_frozen_q_output(tmp_path: Path) -> None:
    import subprocess
    import sys

    frozen = ROOT / "research/mosaic_v10q_qualification/N04/FORBIDDEN.json"
    p = subprocess.run(
        [sys.executable, "-B", "-m", "benchmarks.run_shared_numerics", "--out", str(frozen), "--raw-dir", str(tmp_path)],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert p.returncode != 0
    assert not frozen.exists()
    frozen_raw = ROOT / "research/mosaic_v10q_qualification/N04/forbidden_raw"
    p2 = subprocess.run(
        [sys.executable, "-B", "-m", "benchmarks.run_shared_numerics", "--out", str(tmp_path / "ok.json"), "--raw-dir", str(frozen_raw)],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert p2.returncode != 0
    assert not frozen_raw.exists()


def test_shared_numerics_json_invariants_when_present() -> None:
    if not NUMERICS_PATH.is_file():
        pytest.skip("S04 NUMERICS.json not yet generated")
    d = json.loads(NUMERICS_PATH.read_text(encoding="utf-8"))
    assert d["plan_id"] == "MOSAIC-SHARED-20261230"
    assert d["node_id"] == "S04"
    assert d["scope"] == "cpu_only"
    assert d["all_passed"] is True
    assert d["api_21_matrix"]["total_combinations"] == 21
    assert d["api_21_matrix"]["all_passed"] is True
    assert d["order_tables"]["smooth_5th_order_gate_passed"] is True
    assert len(d["problems_12"]) == 12
    assert d["lawson_false_acceptances"] is None
    assert d["total_false_acceptances_audited"] == 0
    assert d["total_audited_steps"] > 0
    assert d["pde_crosscheck_12cells"]["all_cells_admitted"] is True
    assert d["pde_crosscheck_12cells"]["all_rhs_ic_bc_parity_ok"] is True
    assert len(d["pde_crosscheck_12cells"]["cells"]) == 12
    py_fixed = d["order_tables"]["python_fixed_h_sweeps"]
    for m in ("DOPRI5", "TSIT5", "RODAS5P"):
        assert py_fixed[m]["orders"][-1] >= 4.8
    for cell in d["pde_crosscheck_12cells"]["cells"]:
        assert cell["ref_admitted"] is True and cell["cell_passed"] is True
        assert cell["d_ref_l2"] <= cell["limit"] and cell["d_ref_wrms"] <= cell["limit"]
        cr = cell["cpu_result"]
        assert cr["false_acceptances"] == 0
        assert cr["audited_accept_count"] == cr["accepted_steps"] > 0
        assert cr["e_l2"] + cell["d_ref_l2"] <= cell["tau"]
        assert cr["e_wrms"] + cell["d_ref_wrms"] <= cell["tau"]
        assert cr["e_l2"] - cell["d_ref_l2"] > 0.0
        assert cr["e_wrms"] - cell["d_ref_wrms"] > 0.0


def test_poly_auto_switch_emits_contiguous_step_ids(tmp_path: Path) -> None:
    import numpy as np
    from benchmarks.step_oracle import load_step_ledger, replay_step_ledger
    from weaveode import _native

    mu = 100.0
    v_rhs = lambda t, y: np.array([y[1], mu * (1.0 - y[0] ** 2) * y[1] - y[0]], dtype=np.float64)
    v_jac = lambda t, y: np.array([[0.0, 1.0], [-2.0 * mu * y[0] * y[1] - 1.0, mu * (1.0 - y[0] ** 2)]], dtype=np.float64)
    lp = tmp_path / "vdp_auto.jsonl"
    raw = _native.solve_poly_session(
        method="AUTO", rhs=v_rhs, jac=v_jac, t_span=(0.0, 200.0),
        y0=np.array([2.0, 0.0]), is_autonomous=True, rtol=1e-7, atol=1e-9,
        audit_ledger=str(lp),
    )
    assert raw["success"] is True and int(raw["method_switches"]) > 0
    recs = load_step_ledger(lp)
    acc = int(raw["counters"]["accepted_steps"])
    assert [r["step_id"] for r in recs] == list(range(acc))
    rep = replay_step_ledger(
        recs, rhs=v_rhs, jac_dense=v_jac, expected_accept_count=acc,
        expected_rtol=1e-7, expected_atol=1e-9, require_wrms_match=True,
    )
    assert rep["passed"] is True and rep["false_acceptances"] == 0
