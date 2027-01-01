"""Unit tests for P08 freeze-and-resume calibration & temporal holdout cost gate.

Synthetic fixtures test runner/gate math and tamper detection ONLY — never
production or campaign evidence.
"""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from benchmarks import recovery_loco as loco
from benchmarks import run_recovery_cost as rrc
from tools import replay_recovery_evidence as p02


def _make_run(spec: dict, mode: str, ms: float, *, rep: int = 0) -> dict:
    is_gpu = mode in ("serial-gpu", "overlap-cowork")
    g = int(is_gpu)
    overlap = mode == "overlap-cowork"
    p = int(overlap)
    is_v = mode == "v-abstain"
    counters = {
        "accepted_steps": 100,
        "rejected_steps": 1,
        "fallbacks": 0,
        "hot_loop_heap_allocs": 0,
        "fd_rhs_evals": 0,
        "jacobian_evals": 101,
        "cuda_kernel_launches": g,
        "cuda_h2d_bytes": 1024 * g,
        "cuda_d2h_bytes": 100000 * g,
        "libtorch_op_launches": 0,
        "rhs_evals": 810,
        "linear_factorizations": 101,
        "linear_solves": 808,
    }
    load_ns = 10_000_000 * g
    ws_ns = 10_000_000 * g
    td_ns = 1_000_000 * g
    body_ns = int(round((ms - 22.0) * 1_000_000)) * g
    return {
        "rep": rep,
        "success": True,
        "status": 0,
        "error": "",
        "is_cal_case": True,
        "gpu": is_gpu,
        "companion_loaded": is_gpu,
        "handoff_occurred": overlap,
        "natural_selection_eligible": not is_gpu,
        "gate_decision": (
            "CausalGateCpuAbstain" if is_v else
            "OverlapCowork" if overlap else
            "FastCudaDeviceResident" if is_gpu else "CpuOnly"
        ),
        "cold_mode": "causal-gate" if is_v else (mode if is_gpu else "gate"),
        "enabled_flags": "BA" if is_gpu else "B",
        "kernel_family": rrc._expected_kernel_family(spec, mode),
        "outputs": 101,
        "route": spec["route"],
        "max_backward_error": 1e-15,
        "accepted_steps": 100,
        "counters": counters,
        "errors_l2_wrms": [spec["tau"] / 2.0, spec["tau"] / 2.0],
        "traj_sha256": "a" * 64,
        "step_fingerprint": "c" * 64,
        "fp_steps": 100,
        "fp_overhead_ns": 1000,
        "cpu_prefix_ns": 5_000_000 * p + (200_000 if is_v else 0),
        "init_thread_total_ns": 21_000_000 * p,
        "companion_load_ns": load_ns,
        "workspace_create_ns": ws_ns,
        "gpu_suffix_ns": body_ns,
        "teardown_ns": td_ns,
        "seconds": ms / 1000.0,
        "process_seconds": (ms + 2.0) / 1000.0,
        "cpu_prefix_steps": 10 * p + (4 if is_v else 0),
        "gpu_suffix_steps": 100 * g - 10 * p,
        "handoff_output_idx": 10 * p,
        "handoff_t": 1.0 * p,
        "handoff_h_proposed": 0.1 * p,
        "launch_count": g,
        "h2d_count": g,
        "d2h_count": 3 * g,
        "cooperative_launch": 0,
        "grid_blocks": g,
        "fallback_triggered": 0,
        "fallback_reason": 0,
        "cpu_fallback_steps": 0,
        "cpu_fallback_rejected_steps": 0,
        "gpu_error_fallbacks": 0,
        "test_init_delay_us": 0,
        "test_cpu_step_delay_us": 0,
        "test_inject_gpu_suffix_fail": 0,
    }


def _fake_preflight() -> dict:
    return {
        "branch": "test",
        "source_commit": "1" * 40,
        "source_tree": "2" * 40,
        "binary_path": "/fake/bin",
        "binary_sha256": rrc.LOCKED_BINARY_SHA256,
        "cuda_lib_path": "/fake/lib.so",
        "cuda_lib_sha256": rrc.LOCKED_CUDA_LIB_SHA256,
        "config_path": "/fake/cfg.json",
        "config_sha256": rrc.EXPECTED_CONFIG_SHA256,
        "cal_ref_sha256": {"cal-0-Radau.npy": "3" * 64},
        "confirm_ref_sha256_count": 8,
        "confirm_ref_sha256_disjoint_overlap": 0,
        "parent_receipts": dict(rrc.EXPECTED_PARENT_RECEIPTS),
        "legacy_s06_cost_sha256": "4" * 64,
    }


def _make_obs_rows(specs: list[dict], cpu_ms: list[float], gpu_ms: list[float]) -> list[dict]:
    rows = []
    for sp, c_ms, g_ms in zip(specs, cpu_ms, gpu_ms, strict=True):
        rows.append({
            "cell_id": sp["cell_id"],
            "cal_case": sp["cal_case"],
            "dim": sp["dim"],
            "tau": sp["tau"],
            "kernel_family": sp["kernel_family"],
            "route": sp["route"],
            "rtol": sp["rtol"],
            "atol": sp["atol"],
            "x": sp["x"],
            "targets": {
                "cpu": c_ms,
                "serial_wall": g_ms,
                "serial_comp": g_ms + 1.0,
                "overlap": g_ms,
            },
        })
    return rows


class TestRecoveryCostGate(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = rrc._load_cell_specs(rrc.DEFAULT_CONFIG)
        self.sp = self.specs[0]

    def test_freeze_manifest_tamper_refused_before_holdout(self) -> None:
        preflight = _fake_preflight()
        obs_rows = _make_obs_rows(
            self.specs,
            [100.0, 120.0, 150.0, 200.0, 240.0, 300.0, 50.0, 60.0, 70.0, 55.0, 65.0, 75.0],
            [50.0, 58.0, 72.0, 95.0, 112.0, 138.0, 40.0, 45.0, 52.0, 42.0, 48.0, 55.0],
        )
        loco_res = loco.evaluate(obs_rows)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "P08_fake"
            (out_dir / "cal_block").mkdir(parents=True)
            cal_raw_sha = rrc._write_new_json(out_dir / "cal_block/block_raw.json", {"ok": True})
            cal_block = {"causal_loco_95": loco_res, "observation_rows": obs_rows, "block_raw_sha256": cal_raw_sha}
            mpath, msha = rrc.write_freeze_manifest(out_dir, preflight, cal_block)

            loaded, got_sha = rrc.verify_freeze_manifest(out_dir, preflight)
            self.assertEqual(got_sha, msha)
            self.assertEqual(loaded["calibration_folds_sha256"], loco_res["calibration_sha256"])

            # Tamper a single byte in freeze_manifest.json -> holdout MUST refuse to start!
            tampered = mpath.read_text(encoding="utf-8").replace("100.0", "101.0", 1)
            mpath.write_text(tampered, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tampered"):
                rrc.verify_freeze_manifest(out_dir, preflight)

            # Even running CLI entrypoint with --phase holdout must abort before _run_block!
            with (
                mock.patch.object(rrc, "_verify_preflight", return_value=preflight),
                mock.patch.object(rrc, "_run_block", side_effect=AssertionError("holdout must not run")),
            ):
                args = Namespace(
                    out_dir=out_dir,
                    summary=Path(td) / "COST.json",
                    binary=Path("/fake/bin"),
                    cuda_lib=Path("/fake/lib.so"),
                    config=rrc.DEFAULT_CONFIG,
                    reps=3,
                    sleep_s=0.0,
                    phase="holdout",
                )
                with self.assertRaisesRegex(ValueError, "tampered"):
                    rrc.run_p08(args)

    def test_freeze_manifest_missing_or_binary_drift_refused(self) -> None:
        preflight = _fake_preflight()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "missing"
            out_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                rrc.verify_freeze_manifest(out_dir, preflight)

        obs_rows = _make_obs_rows(
            self.specs,
            [100.0, 120.0, 150.0, 200.0, 240.0, 300.0, 50.0, 60.0, 70.0, 55.0, 65.0, 75.0],
            [50.0, 58.0, 72.0, 95.0, 112.0, 138.0, 40.0, 45.0, 52.0, 42.0, 48.0, 55.0],
        )
        loco_res = loco.evaluate(obs_rows)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "drift"
            (out_dir / "cal_block").mkdir(parents=True)
            cal_raw_sha = rrc._write_new_json(out_dir / "cal_block/block_raw.json", {"ok": True})
            rrc.write_freeze_manifest(
                out_dir,
                preflight,
                {"causal_loco_95": loco_res, "observation_rows": obs_rows, "block_raw_sha256": cal_raw_sha},
            )
            drifted = dict(preflight, binary_sha256="9" * 64)
            with self.assertRaisesRegex(ValueError, "binary_sha256"):
                rrc.verify_freeze_manifest(out_dir, drifted)

    def test_serial_component_sum_with_unattributed_dominates_wall(self) -> None:
        cpu = [_make_run(self.sp, "A", 100.0, rep=j) for j in range(3)]
        # Each rep individually finishes in 75ms <= 80ms budget, BUT max(I)+max(G)+max(D_incl) > 80ms!
        serial = [
            dict(_make_run(self.sp, "serial-gpu", 75.0, rep=0), companion_load_ns=30_000_000, workspace_create_ns=5_000_000, gpu_suffix_ns=35_000_000, teardown_ns=2_000_000),  # I=35, G=35, D_incl=5
            dict(_make_run(self.sp, "serial-gpu", 75.0, rep=1), companion_load_ns=10_000_000, workspace_create_ns=5_000_000, gpu_suffix_ns=50_000_000, teardown_ns=2_000_000),  # I=15, G=50, D_incl=10
            dict(_make_run(self.sp, "serial-gpu", 75.0, rep=2), companion_load_ns=10_000_000, workspace_create_ns=5_000_000, gpu_suffix_ns=30_000_000, teardown_ns=5_000_000),  # I=15, G=30, D_incl=30
        ]
        # max(I)=35, max(G)=50, max(D_incl)=30 -> sum=115ms > 80ms even though max(T_serial)=75ms!
        overlap = [_make_run(self.sp, "overlap-cowork", 75.0, rep=j) for j in range(3)]
        m = rrc._evaluate_cell_cost_gate(cpu, serial, overlap, natural_handoffs=0)
        self.assertEqual(m["serial_wall_hi_ms"], 75.0)
        self.assertEqual(m["serial_component_sum_hi_ms"], 115.0)
        self.assertFalse(m["serial_pass_08"])
        # Unforced natural_handoffs=0 MUST block overlap_pass_08 even when forced cost <= 0.8*A!
        self.assertTrue(m["overlap_forced_cost_pass_08"])
        self.assertFalse(m["overlap_pass_08"])
        # With unforced natural_handoffs=1 it passes!
        m_nat = rrc._evaluate_cell_cost_gate(cpu, serial, overlap, natural_handoffs=1)
        self.assertTrue(m_nat["overlap_pass_08"])

    def test_exact_08_boundary_and_unattributed_overhead_included(self) -> None:
        cpu = [_make_run(self.sp, "A", 100.0, rep=j) for j in range(3)]
        serial = [
            dict(_make_run(self.sp, "serial-gpu", 80.0, rep=j), companion_load_ns=10_000_000, workspace_create_ns=10_000_000, gpu_suffix_ns=50_000_000, teardown_ns=2_000_000)
            for j in range(3)
        ]
        overlap = [_make_run(self.sp, "overlap-cowork", 80.0, rep=j) for j in range(3)]
        m = rrc._evaluate_cell_cost_gate(cpu, serial, overlap, natural_handoffs=1)
        self.assertEqual(m["unattributed_overhead_hi_ms"], 8.0)
        self.assertEqual(m["d_incl_unattributed_hi_ms"], 10.0)
        self.assertEqual(m["serial_component_sum_td_only_hi_ms"], 72.0)
        self.assertEqual(m["serial_component_sum_hi_ms"], 80.0)
        self.assertTrue(m["serial_pass_08"])
        self.assertTrue(m["overlap_pass_08"])

        # +1 ns pushes both over 0.8 * 100ms!
        serial[0]["seconds"] = 0.080000001
        overlap[0]["seconds"] = 0.080000001
        m2 = rrc._evaluate_cell_cost_gate(cpu, serial, overlap, natural_handoffs=1)
        self.assertFalse(m2["serial_pass_08"])
        self.assertFalse(m2["overlap_pass_08"])

    def test_zero_init_headroom_and_forced_gpu_never_pass(self) -> None:
        cpu = [_make_run(self.sp, "A", 100.0, rep=j) for j in range(3)]
        # Total is 150ms (> 80ms), init is 100ms, so wall - init = 50ms -> zero_init_headroom = +30,000 us!
        serial = [
            dict(_make_run(self.sp, "serial-gpu", 150.0, rep=j), companion_load_ns=50_000_000, workspace_create_ns=50_000_000, gpu_suffix_ns=49_000_000, teardown_ns=1_000_000)
            for j in range(3)
        ]
        # Forced overlap beats 80ms, but natural_handoffs=0 -> MUST NOT pass!
        overlap = [_make_run(self.sp, "overlap-cowork", 60.0, rep=j) for j in range(3)]
        m = rrc._evaluate_cell_cost_gate(cpu, serial, overlap, natural_handoffs=0, natural_serial_gpu_count=0)
        self.assertGreater(m["zero_init_headroom_us"], 0.0)
        self.assertTrue(m["zero_init_positive_diagnostic_only"])
        self.assertFalse(m["zero_init_counts_as_pass"])
        self.assertFalse(m["serial_pass_08"])
        self.assertTrue(m["overlap_forced_cost_pass_08"])
        self.assertFalse(m["overlap_pass_08"])

        verdict = rrc._evaluate_loco_and_gate_cell(
            m,
            {"pi_cpu_ms": [90.0, 110.0], "serial_pi_pass_08": True, "overlap_pi_pass_08": True},
            accuracy_matched=True,
            serial_bound=True,
            overlap_bound=True,
        )
        self.assertFalse(verdict["serial_admissible"])
        self.assertTrue(verdict["overlap_forced_cost_only_admissible"])
        self.assertFalse(verdict["overlap_admissible"])

    def test_negative_or_zero_a_pred_lower_abstains(self) -> None:
        cpu = [_make_run(self.sp, "A", 100.0, rep=j) for j in range(3)]
        serial = [_make_run(self.sp, "serial-gpu", 50.0, rep=j) for j in range(3)]
        overlap = [_make_run(self.sp, "overlap-cowork", 50.0, rep=j) for j in range(3)]
        m = rrc._evaluate_cell_cost_gate(cpu, serial, overlap, natural_handoffs=1)
        for bad_pi in (None, [-5.0, 120.0], [0.0, 120.0]):
            verdict = rrc._evaluate_loco_and_gate_cell(
                m,
                {"pi_cpu_ms": bad_pi, "serial_pi_pass_08": True, "overlap_pi_pass_08": True},
                accuracy_matched=True,
                serial_bound=True,
                overlap_bound=True,
            )
            self.assertFalse(verdict["serial_admissible"])
            self.assertFalse(verdict["overlap_admissible"])
            self.assertFalse(verdict["overlap_forced_cost_only_admissible"])

    def test_serial_gpu_d2h_count_exact_for_step_fingerprint(self) -> None:
        sg = _make_run(self.sp, "serial-gpu", 50.0, rep=0)
        self.assertTrue(rrc._check_path_valid(sg, "serial-gpu"))
        for bad_d2h in (0, 1, 2, 4):
            r = copy.deepcopy(sg)
            r["d2h_count"] = bad_d2h
            self.assertFalse(rrc._check_path_valid(r, "serial-gpu"), f"d2h={bad_d2h} must fail")

    def test_v_abstain_path_rejects_any_gpu_or_forced_flag(self) -> None:
        v_ok = _make_run(self.sp, "v-abstain", 10.0, rep=0)
        self.assertTrue(rrc._check_path_valid(v_ok, "v-abstain"))
        for bad in (
            {"gpu": True},
            {"companion_loaded": True},
            {"launch_count": 1},
            {"natural_selection_eligible": False},
            {"companion_load_ns": 1},
        ):
            r = copy.deepcopy(v_ok)
            r.update(bad)
            self.assertFalse(rrc._check_path_valid(r, "v-abstain"))

    def test_p02_verify_loco_design_require_pi95_recomputation(self) -> None:
        # Tight affine relation in x for pcr_rodas5p_1d so all 6 folds have pi_cpu_lo > 0.
        pcr_xs = [sp["x"] for sp in self.specs[:6]]
        cal_cpu = [round(100.0 + 40.0 * (x - pcr_xs[0]) + (0.4 if i % 2 else -0.4), 3) for i, x in enumerate(pcr_xs)]
        cal_gpu = [round(50.0 + 20.0 * (x - pcr_xs[0]) + (0.3 if i % 2 else -0.3), 3) for i, x in enumerate(pcr_xs)]
        cal_rows = _make_obs_rows(
            self.specs,
            cal_cpu + [50.0, 61.0, 72.0, 54.0, 66.0, 78.0],
            cal_gpu + [41.0, 46.0, 53.0, 43.0, 49.0, 57.0],
        )
        cal_loco = loco.evaluate(cal_rows)
        folds = cal_loco["frozen_folds"]
        sha = cal_loco["calibration_sha256"]

        hold_cpu = [round(v + (0.5 if i % 2 else -0.3), 3) for i, v in enumerate(cal_cpu)]
        hold_gpu = [round(v + (0.4 if i % 2 else -0.2), 3) for i, v in enumerate(cal_gpu)]
        hold_rows = _make_obs_rows(
            self.specs,
            hold_cpu + [51.0, 60.0, 73.0, 55.0, 65.0, 77.0],
            hold_gpu + [40.0, 47.0, 54.0, 44.0, 48.0, 58.0],
        )
        hold_loco = loco.evaluate(hold_rows, frozen=folds, calibration_sha256=sha)

        # Without calibration_rows, P02 MUST reject when require_pi95_recomputation=True!
        res_missing = p02.verify_loco_design(
            hold_rows,
            frozen_folds=folds,
            calibration_sha256=sha,
            fit_source="calibration_frozen",
            expected_cell_count=12,
            require_pi95_recomputation=True,
        )
        self.assertFalse(res_missing["passed"])
        self.assertIn("unverified_frozen_pi95", {e["code"] for e in res_missing["errors"]})

        # With Block 1 calibration_rows, P02 recomputes every PI95 and passes!
        res_ok = p02.verify_loco_design(
            hold_rows,
            frozen_folds=folds,
            calibration_sha256=sha,
            calibration_rows=cal_rows,
            fit_source="calibration_frozen",
            expected_cell_count=12,
            claimed_evaluated_cells=hold_loco["evaluated_cells"],
            claimed_abstained_cells=hold_loco["abstained_cells"],
            require_pi95_recomputation=True,
        )
        self.assertTrue(res_ok["passed"], res_ok["errors"])
        self.assertTrue(res_ok["pi95_recomputed"])
        self.assertEqual(res_ok["evaluated_cells"], hold_loco["evaluated_cells"])
        self.assertEqual(res_ok["abstained_cells"], hold_loco["abstained_cells"])
        self.assertEqual(res_ok["evaluated_cells"] + res_ok["abstained_cells"], 12)
        self.assertGreaterEqual(res_ok["evaluated_cells"], 6)
        self.assertGreaterEqual(res_ok["abstained_cells"], 2)

        # Forged PI95 interval (even with recomputed digest) MUST be caught by P02!
        forged = copy.deepcopy(folds)
        forged["cal-0:1e-04"]["pi_cpu_ms"][0] += 0.5
        forged_sha = hashlib.sha256(loco.freeze_bytes(forged)).hexdigest()
        res_forged = p02.verify_loco_design(
            hold_rows,
            frozen_folds=forged,
            calibration_sha256=forged_sha,
            calibration_rows=cal_rows,
            fit_source="calibration_frozen",
            expected_cell_count=12,
            require_pi95_recomputation=True,
        )
        self.assertFalse(res_forged["passed"])
        self.assertIn("fold_pi_mismatch", {e["code"] for e in res_forged["errors"]})

    def test_determine_p08_status_semantics(self) -> None:
        blk_ok = {
            "counts": {"timed_runs": 108, "total_false_acceptances": 0},
            "v_abstain_block": {"runs_total": 36, "zero_gpu_all": True},
            "natural_selection_holdout": {"total_cells": 12},
        }
        p02_ok = {"passed": True, "errors": []}
        st0, _ = rrc.determine_p08_status(
            cal_block=blk_ok, holdout_block=blk_ok, p02_loco_cal=p02_ok,
            p02_loco_holdout=p02_ok, admissible_any_both=[], expected_reps=3,
        )
        self.assertEqual(st0, "refuted_within_scope")

        st1, _ = rrc.determine_p08_status(
            cal_block=blk_ok, holdout_block=blk_ok, p02_loco_cal=p02_ok,
            p02_loco_holdout=p02_ok, admissible_any_both=["cal-1:1e-08"], expected_reps=3,
        )
        self.assertEqual(st1, "achieved")

        blk_miss = copy.deepcopy(blk_ok)
        blk_miss["counts"]["timed_runs"] = 107
        st2, _ = rrc.determine_p08_status(
            cal_block=blk_miss, holdout_block=blk_ok, p02_loco_cal=p02_ok,
            p02_loco_holdout=p02_ok, admissible_any_both=["cal-1:1e-08"], expected_reps=3,
        )
        self.assertEqual(st2, "blocked")


if __name__ == "__main__":
    unittest.main()
