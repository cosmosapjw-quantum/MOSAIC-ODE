"""M10Q-N07 disjoint calibration 16x5 factorial, interactions, fault recovery, and policy-freeze tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from benchmarks.run_v10q_factorial import ALL_ARMS, FAULTS, INTERACTION_QUADS, maybe_freeze_policy

ROOT = Path(__file__).resolve().parents[1]
N07_DIR = ROOT / "research/mosaic_v10q_qualification/N07"
DRIVER = ROOT / "build-cuda-verify/mosaic_native_factorial_driver"


def test_n07_cli_mutual_exclusion_and_invalid_fault() -> None:
    if not DRIVER.exists():
        pytest.skip(f"{DRIVER} not built")
    invalid = [
        ["--flags", "B", "--case", "0", "--cal-case", "0", "--tau", "1e-4", "--rtol", "1e-6", "--atol", "1e-8", "--coupling", "closed-loop"],
        ["--flags", "B", "--cal-case", "0", "--tau", "1e-4", "--rtol", "1e-6", "--atol", "1e-8", "--coupling", "closed-loop", "--inject-fault", "bogus"],
    ]
    for args in invalid:
        proc = subprocess.run([str(DRIVER), *args], capture_output=True, text=True, check=False)
        assert proc.returncode == 2, (args, proc.returncode, proc.stderr)


def test_n07_diagnostic_schema_audit_and_faults() -> None:
    diag_path = N07_DIR / "FACTORIAL_DIAGNOSTIC_SHARED_HOST.json"
    if not diag_path.is_file():
        pytest.skip("N07 diagnostic not generated yet")
    data = json.loads(diag_path.read_text(encoding="utf-8"))
    assert data["plan_id"] == "MOSAIC-V10Q-QUALIFICATION-20261226"
    assert data["node_id"] == "M10Q-N07"
    assert data["host_dedicated"] is False
    assert data["diagnostic_mode"] == "shared_cpu_diagnostic"
    assert data["official_policy_frozen"] is False
    assert data["cal_case"] == 0 and data["dim"] == 256
    assert data["disjointness"]["sha_overlap_count"] == 0
    assert data["arms_completed"] == 16 and set(data["arms"]) == set(ALL_ARMS)
    assert data["plain_runs_completed"] == 80
    assert data["audited_arm_replays"] == 16
    assert data["total_audited_steps"] > 0
    assert data["total_false_acceptances"] == 0
    assert data["unauthorized_derivative_calls"] == 0
    assert set(data["interactions_7"]) == set(INTERACTION_QUADS)
    for inter in data["interactions_7"].values():
        assert len(inter["raw_wall_clock_log_interaction"]["ci95"]) == 2
        assert inter["raw_wall_clock_log_interaction"]["sign"] in (
            "synergistic_positive", "antagonistic_negative", "inconclusive_straddles_zero"
        )
    assert len(data["fault_injections_4"]) == 4
    assert {f["fault"] for f in data["fault_injections_4"]} == set(FAULTS)
    for f in data["fault_injections_4"]:
        assert f["passed"] is True
        assert f["fallbacks"] >= 1
        assert f["audited_accept_count"] > 0
        assert f["false_acceptances"] == 0
    for arm, rec in data["arms"].items():
        if "A" not in arm:
            assert rec["audit"]["plain_traj_sha256_matched"] is True
            assert rec["audit"]["parity_status"] == "exact_bit_identical"
        else:
            assert rec["audit"]["parity_status"] in (
                "exact_bit_identical",
                "async_probe_arrival_shift_disclosed",
            )
        assert rec["audit"]["false_acceptances"] == 0
        assert "homotopy_steady_state_continue_calls_sum" in rec
        assert "homotopy_step_calls_sum" in rec
        assert "homotopy_folds_detected_sum" in rec
        assert "homotopy_max_path_residual" in rec
    assert not (N07_DIR / "POLICY.json").exists()


def test_n07_maybe_freeze_policy_gates(tmp_path: Path) -> None:
    cost_path = tmp_path / "COST.json"
    cost_path.write_text(
        json.dumps({
            "official_cost_calibration_valid": True,
            "host_dedicated": True,
            "cost_envelope_margin": 0.8,
            "admissible_cell_count": 1,
            "cells": [
                {"cell_id": "cal-3:1e-04", "admission": {"cell_admissible": True}},
                {"cell_id": "cal-0:1e-04", "admission": {"cell_admissible": False}},
            ],
        }),
        encoding="utf-8",
    )
    fac_ok = {
        "arms_completed": 16,
        "plain_runs_completed": 80,
        "total_false_acceptances": 0,
        "unauthorized_derivative_calls": 0,
    }
    assert maybe_freeze_policy(tmp_path, cost_path=cost_path, factorial_summary=fac_ok, host_dedicated=False) is None
    assert not (tmp_path / "POLICY.json").exists()

    with pytest.raises(ValueError):
        maybe_freeze_policy(
            tmp_path,
            cost_path=cost_path,
            factorial_summary={**fac_ok, "total_false_acceptances": 1},
            host_dedicated=True,
        )

    out = maybe_freeze_policy(tmp_path, cost_path=cost_path, factorial_summary=fac_ok, host_dedicated=True)
    assert out is not None and out.is_file()
    pol = json.loads(out.read_text(encoding="utf-8"))
    assert pol["admissible_cells"] == ["cal-3:1e-04"]
    assert pol["abstaining_cells"] == ["cal-0:1e-04"]
    assert len(pol["policy_sha256"]) == 64

    # Enriched policy with cell_routes derived strictly from calibration COST.json
    enriched_cost = tmp_path / "COST_ENRICHED.json"
    enriched_cost.write_text(
        json.dumps({
            "official_cost_calibration_valid": True,
            "host_dedicated": True,
            "cost_envelope_margin": 0.8,
            "admissible_cell_count": 1,
            "cells": [
                {
                    "cell_id": "cal-3:1e-04",
                    "cal_case": 3,
                    "tau": 1e-4,
                    "route": "DOPRI5_DENSE",
                    "rtol": 1e-5,
                    "atol": 1e-7,
                    "admission": {
                        "cell_admissible": True,
                        "empirical_serial_admissible": True,
                        "holdout_pi95_serial_admissible": True,
                    },
                },
                {
                    "cell_id": "cal-0:1e-04",
                    "cal_case": 0,
                    "tau": 1e-4,
                    "route": "RODAS5P_BANDED",
                    "rtol": 1e-4,
                    "atol": 1e-6,
                    "admission": {"cell_admissible": False},
                },
            ],
        }),
        encoding="utf-8",
    )
    out_enr = maybe_freeze_policy(tmp_path, cost_path=enriched_cost, factorial_summary=fac_ok, host_dedicated=True)
    assert out_enr is not None and out_enr.is_file()
    pol_enr = json.loads(out_enr.read_text(encoding="utf-8"))
    assert pol_enr["cell_routes"]["3:1e-04"]["preferred_cold_mode"] == "serial-gpu"
    assert pol_enr["cell_routes"]["0:1e-04"]["preferred_cold_mode"] == "cpu-abstain"


def test_n07_stale_cache_without_w_or_h_verifies_and_rejects_candidate() -> None:
    if not DRIVER.exists():
        pytest.skip(f"{DRIVER} not built")
    cmd = [
        str(DRIVER),
        "--flags", "B",
        "--cal-case", "0",
        "--tau", "1e-4",
        "--rtol", "1e-6",
        "--atol", "1e-8",
        "--coupling", "closed-loop",
        "--inject-fault", "stale_cache",
        "--ic-builtin",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    meta = json.loads(proc.stderr.decode("utf-8"))
    ms = meta["module_stats"]
    assert meta["success"] is True and meta["outputs"] == 101
    assert ms["residual_verifications"] >= 1
    assert ms["bdf1_candidates_verified"] >= 1
    assert ms["aux_proposals_rejected"] >= 1
    assert ms["adapter_rollbacks"] >= 1
    assert meta["counters"]["fallbacks"] >= 1