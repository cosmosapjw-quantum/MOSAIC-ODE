"""M10Q-N04 verification tests over generated N04 battery, order tables, and PDE cross-check."""

from __future__ import annotations

import json
from pathlib import Path

N04 = Path(__file__).resolve().parents[1] / "research/mosaic_v10q_qualification/N04"


def test_n04_battery_12_of_12_and_zero_false_acceptances() -> None:
    bat = json.loads((N04 / "BATTERY.json").read_text())
    assert bat["node_id"] == "M10Q-N04"
    assert bat["problem_count"] == 12
    assert bat["problems_passed"] == 12
    assert bat["all_passed"] is True
    assert bat["total_false_acceptances"] == 0
    assert bat["total_audited_steps"] > 0
    for p in bat["problems"]:
        assert p["passed"] is True, p
        if p["id"] != "04_harmonic_damped_rotation_lawson":
            assert p["false_acceptances"] == 0, p
            assert p["audited_accept_count"] > 0, p
    p7 = next(p for p in bat["problems"] if p["id"] == "07_robertson")
    assert p7["metrics"]["max_mass_drift"] <= 1e-12
    assert p7["metrics"]["min_concentration"] >= 0.0
    p6 = next(p for p in bat["problems"] if p["id"] == "06_manufactured_nonlinear_riccati_event")
    assert p6["metrics"]["riccati_t_err"] <= 1e-7


def test_n04_order_tables_smooth_ge_4_8_and_stiff_published() -> None:
    ord_t = json.loads((N04 / "ORDER_TABLES.json").read_text())
    assert ord_t["smooth_5th_order_gate_passed"] is True
    for m in ("DOPRI5", "TSIT5", "RODAS5P"):
        assert ord_t["python_fixed_h_sweeps"][m]["orders"][-1] >= 4.8
    assert ord_t["cpp_exact_step_fixed_orders"]["DOPRI5 fixed-step"] >= 4.8
    assert ord_t["cpp_exact_step_fixed_orders"]["TSIT5 fixed-step"] >= 4.8
    assert ord_t["cpp_exact_step_fixed_orders"]["RODAS5P(backend=0) Kaps"] >= 4.8
    assert len(ord_t["stiff_prothero_robinson_h_lambda"]) == 4
    assert len(ord_t["stiff_nonnormal_4x4_h_lambda"]["rows"]) == 4
    assert set(ord_t["adaptive_tolerance_work_precision"].keys()) == {"DOPRI5", "TSIT5", "RODAS5P"}


def test_n04_pde_two_ref_crosscheck_admitted() -> None:
    cc = json.loads((N04 / "PDE_REFERENCE_CROSSCHECK.json").read_text())
    assert cc["all_cells_admitted"] is True
    assert cc["all_rhs_ic_bc_parity_ok"] is True
    assert len(cc["cells"]) == 12
    for v in cc["rhs_ic_bc_component_order_diff"].values():
        assert v["y0_max_stencil_scaled_diff"] <= 1e-13
        assert v["perturbed_asymmetric_max_stencil_scaled_diff"] <= 1e-13
    for row in cc["cells"]:
        assert row["admitted"] is True
        assert row["d_ref_l2"] <= row["limit"] and row["d_ref_wrms"] <= row["limit"]
