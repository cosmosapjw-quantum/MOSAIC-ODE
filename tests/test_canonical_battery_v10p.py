"""M10P-N05 canonical 12-problem verification battery tests."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.run_v10p_battery import run_battery

ROOT = Path(__file__).resolve().parents[1]
BATTERY_JSON = ROOT / "research/mosaic_v10p_prodgrade/N05/CANONICAL_BATTERY.json"

REQUIRED_CLASSES = (
    "01_linear_exponential_decay",
    "02_linear_vector_stiff_diag_nonnormal",
    "03_prothero_robinson",
    "04_harmonic_damped_rotation_lawson",
    "05_conservative_hamiltonian",
    "06_manufactured_nonlinear_riccati_event",
    "07_robertson",
    "08_hires",
    "09_van_der_pol_auto_switch",
    "10_oregonator",
    "11_chirped_oscillator_fold_function_only",
    "12_semidiscrete_pdes_nvrtc_parity",
)


def test_canonical_12_problem_battery():
    if BATTERY_JSON.is_file():
        report = json.loads(BATTERY_JSON.read_text(encoding="utf-8"))
    else:
        report = run_battery(write_output=True)

    assert report["schema_version"] == "mosaic-v10p-n05-battery-v1"
    assert "git_commit" in report and "timestamp_utc" in report and "binary_sha256" in report
    assert report["all_passed"] is True
    assert len(report["problems"]) == 12
    ids = tuple(p["id"] for p in report["problems"])
    assert ids == REQUIRED_CLASSES
    by_id = {p["id"]: p for p in report["problems"]}
    for pid in REQUIRED_CLASSES:
        assert by_id[pid]["passed"] is True, f"battery problem failed: {pid} -> {by_id[pid]}"

    # Strict domain invariants from M10P-N05-A3.
    rob = by_id["07_robertson"]["metrics"]
    assert rob["max_mass_drift"] <= 1e-12
    assert rob["min_concentration"] >= 0.0

    ric = by_id["06_manufactured_nonlinear_riccati_event"]["metrics"]
    assert ric["riccati_status"] == 1
    assert abs(ric["riccati_t_event"] - 0.9) <= 1e-7
    assert abs(ric["riccati_y_event"] - 10.0) <= 1e-7

    vdp = by_id["09_van_der_pol_auto_switch"]["metrics"]
    assert vdp["mu_100"]["method_switches"] > 0
    assert vdp["mu_1000"]["method_switches"] > 0

    p11 = by_id["11_chirped_oscillator_fold_function_only"]["metrics"]
    assert p11["chirped"]["method_switches"] == 0
    assert p11["chirped"]["max_amplitude_drift"] <= 1e-6
    assert p11["chirped_auto_allow_fd"]["method_switches"] == 0
    assert p11["chirped_auto_allow_fd"]["max_amplitude_drift"] <= 1e-6
    assert p11["fold_function_only"]["derivative_calls"] == 0
    assert p11["pitchfork_function_only"]["derivative_calls"] == 0

    p12 = by_id["12_semidiscrete_pdes_nvrtc_parity"]["metrics"]
    assert p12["nvrtc_available"] is True
    for k in ("brusselator_1d_expr", "brusselator_2d_expr", "gray_scott_2d_expr", "allen_cahn_2d_expr"):
        assert p12[k]["gpu_used"] is True
        assert p12[k]["max_abs_diff_gpu_vs_cpu"] <= 1e-9
