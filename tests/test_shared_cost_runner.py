"""S06 runner regressions. Synthetic metadata is never production evidence."""
import copy
import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np

from benchmarks import recovery_loco as loco
from benchmarks import run_shared_cost as rsc


def _runs(spec, mode, ms):
    is_gpu = mode != "cpu-abstain"
    g = int(is_gpu)
    handoff = mode == "overlap-cowork"
    p = int(handoff)
    counters = dict(accepted_steps=100, rejected_steps=1, fallbacks=0, hot_loop_heap_allocs=0,
                    fd_rhs_evals=0, jacobian_evals=101, cuda_kernel_launches=g,
                    cuda_h2d_bytes=1024*g, cuda_d2h_bytes=100000*g, rhs_evals=810,
                    linear_factorizations=101, linear_solves=808)
    raw = dict(success=True, status=0, error="", is_cal_case=True,
               gpu=is_gpu, companion_loaded=is_gpu, handoff_occurred=handoff,
               gate_decision="OverlapCowork" if p else "FastCudaDeviceResident" if g else "CpuOnly",
               cold_mode=mode if g else "gate", enabled_flags="BA" if g else "B",
               kernel_family=rsc._family(spec, mode), outputs=101, route=spec["route"],
               max_backward_error=1e-15, accepted_steps=100, counters=counters,
               errors_l2_wrms=[spec["tau"]/2]*2, traj_sha256="a"*64,
               cpu_prefix_ns=11_000_000*p, init_thread_total_ns=21_000_000*p,
               companion_load_ns=10_000_000*g, workspace_create_ns=10_000_000*g,
               gpu_suffix_ns=(ms-22)*1_000_000*g, teardown_ns=1_000_000*g,
               seconds=ms/1000, cpu_prefix_steps=10*p, gpu_suffix_steps=100*g-10*p,
               handoff_output_idx=10*p, handoff_t=1.*p, handoff_h_proposed=.1*p,
               launch_count=g, h2d_count=g, d2h_count=g, cooperative_launch=0, grid_blocks=g,
               fallback_triggered=0, fallback_reason=0, cpu_fallback_steps=0,
               cpu_fallback_rejected_steps=0, gpu_error_fallbacks=0, test_init_delay_us=0,
               test_cpu_step_delay_us=0, test_inject_gpu_suffix_fail=0)
    return dict(runs=[dict(copy.deepcopy(raw), rep=j) for j in range(3)],
                audit=dict(plain_audit_same_path=True, identity=rsc._identity(raw),
                           false_acceptances=0, audited_steps=100, ledger_sha256="b"*64))


def _cells():
    specs = rsc._load_cell_specs(rsc.DEFAULT_S04_CONFIG)[:6]
    cpu = [100, 102, 99, 101, 98, 100]
    gpu = [50, 48, 52, 51, 49, 50]
    return [dict(sp, disagreement_l2_wrms=[0., 0.],
                 modes={m: _runs(sp, m, t) for m, t in zip(rsc.MODES, (a, b, b), strict=True)})
            for sp, a, b in zip(specs, cpu, gpu, strict=True)]


class TestCostRunner(unittest.TestCase):
    def setUp(self):
        self.cells = _cells()
        self.cpu, self.serial, self.overlap = [self.cells[0]["modes"][m]["runs"] for m in rsc.MODES]

    def margin(self):
        return rsc.evaluate_cell_margin(self.cpu, self.serial, self.overlap)

    def test_frozen_archive_guards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaisesRegex(ValueError, "frozen archive"):
                rsc._guard_output_paths(rsc.Q_DIR / "N06/COST.json", root)
            with self.assertRaisesRegex(ValueError, "repo archive"):
                rsc._guard_output_paths(root/"COST.json", rsc.ROOT/"research/tmp_s06")
            with self.assertRaises(FileExistsError):
                rsc._guard_output_paths(root/"COST.json", root)
            rsc._write_new(root/"COST.json", "closed")
            with self.assertRaises(FileExistsError):
                rsc._write_new(root/"COST.json", "replaced")
            self.assertEqual((root/"COST.json").read_text(), "closed")

    def test_causal_covariate_rejects_bad_inputs(self):
        x = rsc.causal_work_covariate
        self.assertLess(x(256, 10., 1e-4), x(1024, 10., 1e-8))
        for bad in [(0, 10., 1e-4), (256, -1., 1e-4), (256, 10., float("nan"))]:
            with self.assertRaises(ValueError):
                x(*bad)

    def test_margin_component_only_false_positive_and_delay(self):
        for r in self.cpu:
            r["seconds"] = .01
        for r in self.serial:
            r.update(seconds=.10805, companion_load_ns=50_000_000, workspace_create_ns=50_000_000,
                     gpu_suffix_ns=7_000_000, teardown_ns=500_000)
        self.overlap[-1]["test_init_delay_us"] = 100
        m = self.margin()
        self.assertFalse(m["serial_pass_08"])
        self.assertTrue(m["component_only_false_positive"])
        self.assertFalse(m["overlap_all_natural_handoff"])
        self.assertFalse(m["overlap_pass_08"])

    def test_margin_natural_handoff_and_serial_boundary(self):
        self.serial[1]["seconds"] = .08
        self.assertTrue(self.margin()["serial_pass_08"])
        self.assertTrue(self.margin()["overlap_pass_08"])
        self.serial[1]["seconds"] = .080000001
        self.assertFalse(self.margin()["serial_pass_08"])

    def test_false_positive_reproduction_and_single_faults(self):
        self.serial[0].update(seconds=.07, gpu_suffix_ns=48_000_000, test_init_delay_us=55,
                              test_inject_gpu_suffix_fail=1, gpu_suffix_steps=0,
                              discarded_gpu_steps=58, cpu_fallback_steps=12)
        self.assertFalse(self.margin()["serial_pass_08"])
        for field, val in (("gpu_suffix_steps", 99), ("cpu_fallback_steps", 1),
                           ("discarded_gpu_steps", 1), ("test_inject_gpu_suffix_fail", 1),
                           ("test_init_delay_us", 1), ("test_cpu_step_delay_us", 1),
                           ("companion_load_ns", 0), ("workspace_create_ns", 0),
                           ("gpu_suffix_ns", 0), ("teardown_ns", 0), ("grid_blocks", 0),
                           ("seconds", .048), ("launch_count", True), ("status", False)):
            with self.subTest(field=field):
                self.serial[0] = dict(self.serial[1], **{field: val})
                self.assertFalse(self.margin()["serial_pass_08"])

    def test_fallback_and_nonhandoff_training(self):
        self.serial[1]["fallback_triggered"] = 1
        self.overlap[0]["handoff_occurred"] = False
        result = rsc.compute_causal_loco(self.cells)
        self.assertFalse(result["uses_post_hoc_accepted_steps"])
        for c in self.cells[1:]:
            self.assertEqual(result["cells"][c["cell_id"]]["serial_abstained_reason"],
                             "fallback_or_non_gpu_in_serial_training")
        self.assertEqual(result["overlap_pi_pass_count"], 0)
        self.assertEqual(result["serial_pi_pass_count"], 0)

    def test_every_repetition_bound_and_accuracy_matched(self):
        self.assertGreater(rsc.compute_causal_loco(self.cells)["serial_pi_pass_count"], 0)
        for field, val in (("route", "wrong"), ("kernel_family", "wrong"), ("rep", True),
                           ("traj_sha256", "9"*64), ("errors_l2_wrms", [1., 2.])):
            with self.subTest(field=field), mock.patch.dict(self.serial[-1], {field: val}):
                self.assertEqual(rsc.compute_causal_loco(self.cells)["serial_pi_pass_count"], 0)
        self.cpu[1]["counters"]["rejected_steps"] += 1
        self.assertEqual(rsc.compute_causal_loco(self.cells)["serial_pi_pass_count"], 0)

    def test_cell_extrema_and_independent_unit(self):
        xs = [rsc._cell_observation(c)["x"] for c in self.cells]
        ys = [60, 65, 70, 65, 70]
        self.assertAlmostEqual(loco._ols_pi95(xs[:-1], ys, xs[-1])[1], 82.17724773435866)
        self.assertAlmostEqual(loco._ols_pi95(xs[:-1]*3, ys*3, xs[-1])[1], 76.96618440095641)
        self.assertIsNone(loco._ols_pi95(xs[:-1], [100]*5, xs[-1]))
        self.cpu[-1]["seconds"] = .098
        self.serial[-1]["seconds"] = .065
        targets = rsc._cell_observation(self.cells[0])["targets"]
        self.assertEqual(targets["cpu"], 98.)
        self.assertEqual(targets["serial_wall"], 65.)
        result = rsc.compute_causal_loco(self.cells)
        self.assertEqual(result["observations_total"], 24)
        self.assertEqual(result["cells"][self.cells[0]["cell_id"]]["residual_df"], 3)

    def test_holdout_does_not_fit_or_pool_routes(self):
        rows = [rsc._cell_observation(c) for c in self.cells]
        rows[0]["route"] = "second_route"
        cal = loco.evaluate(rows)
        folds, sha = cal["frozen_folds"], cal["calibration_sha256"]
        self.assertEqual(folds[rows[0]["cell_id"]]["train"], [])
        rows[1]["targets"]["cpu"] = 1.0
        with mock.patch.object(loco, "_fit", side_effect=AssertionError):
            hold = loco.evaluate(rows, frozen=folds, calibration_sha256=sha)
            self.assertEqual(hold["frozen_folds"], folds)
        self.assertLess(hold["observations_covered"], cal["observations_covered"])

    def test_bad_holdout_and_forged_intervals(self):
        rows = [rsc._cell_observation(c) for c in self.cells]
        cal = loco.evaluate(rows)
        folds, sha = cal["frozen_folds"], cal["calibration_sha256"]
        for v in (float("nan"), 0, True, float("inf")):
            with mock.patch.dict(rows[0]["targets"], cpu=v), self.assertRaises(ValueError):
                loco.evaluate(rows, frozen=folds, calibration_sha256=sha)
        with mock.patch.dict(rows[0], x=1.), self.assertRaises(ValueError):
            loco.evaluate(rows)
        for change in (dict(train=[]), dict(residual_df=100), dict(pi_cpu_ms=[4, 2]),
                       dict(train=[], pi_serial_wall_ms=[1, 2], pi_serial_comp_ms=[1, 2])):
            with mock.patch.dict(folds[rows[0]["cell_id"]], change):
                recomputed = hashlib.sha256(loco.freeze_bytes(folds)).hexdigest()
                for digest in (None, sha, recomputed):
                    with self.assertRaises(ValueError):
                        loco.evaluate(rows, frozen=folds, calibration_sha256=digest)

    def test_trajectory_bound_to_method_and_digest(self):
        sp = self.cells[0]
        traj = np.ones((101, sp["dim"]))
        row = self.cpu[0]
        row["traj_sha256"] = rsc.oracle.compute_traj_sha256(sp["dim"], 101, 100, traj)
        rsc._validate_traj(sp, row, traj)
        for field, v in (("route", "TSIT5_DENSE"), ("traj_sha256", "1"*64)):
            with mock.patch.dict(row, {field: v}), self.assertRaises(ValueError):
                rsc._validate_traj(sp, row, traj)
        traj[0, 1] = float("nan")
        with self.assertRaises(ValueError):
            rsc._validate_traj(sp, row, traj)

    def test_two_synthetic_windows_never_unlock_confirmation(self):
        specs = rsc._load_cell_specs(rsc.DEFAULT_S04_CONFIG)[:6]
        fixtures = {c["cell_id"]: c for c in self.cells}

        def fake_native(_bin, _lib, sp, mode, *, raw_dir, **kwargs):
            if raw_dir.name == "holdout":
                self.assertTrue((raw_dir.parent/"calibration_folds.json").is_file())
            row = dict(fixtures[sp["cell_id"]]["modes"][mode]["runs"][0])
            traj = np.ones((101, sp["dim"]))
            traj[1:] += sp["tau"] / 2
            row["traj_sha256"] = rsc.oracle.compute_traj_sha256(sp["dim"], 101, 100, traj)
            return row, traj

        def fake_audit(_bin, _lib, sp, mode, row, *_):
            audit = fixtures[sp["cell_id"]]["modes"][mode]["audit"]
            return dict(audit, identity=rsc._identity(row))

        def refs(i):
            return np.ones((101, 256 if i == 0 else 1024)), [0., 0.]

        with (tempfile.TemporaryDirectory() as td,
              mock.patch.object(rsc, "_agg_host_snapshot", return_value={}),
              mock.patch.object(rsc, "_verify_q_checksums", return_value={}),
              mock.patch.object(rsc, "_inputs", return_value={}),
              mock.patch.object(rsc.replay_mod, "review", return_value={"hosts": {}}),
              mock.patch.object(rsc, "_load_cell_specs", return_value=specs),
              mock.patch.object(rsc, "_load_refs", new=refs),
              mock.patch.object(rsc, "_run_native_arm", new=fake_native),
              mock.patch.object(rsc, "_audit_one", new=fake_audit)):
            args = Namespace(out=Path(td)/"out.json", raw_dir=Path(td)/"raw", reps=3,
                             binary=Path(__file__), cuda_lib=Path(__file__), config=None,
                             use_ctxc=False, explore_long_horizon=False, ablations_json=None)
            result = rsc.run_s06(args)
            self.assertEqual(json.loads(args.out.read_text()), result)
            self.assertTrue(result["admissible_any_both"])
            self.assertFalse(result["release_eligible"])
            self.assertTrue(result["blocks_s07_s09"])
            self.assertEqual(result["cold_confirmation_processes_to_launch"], 0)
            self.assertEqual(result["calibration_folds_sha256"],
                             rsc._sha256_file(args.raw_dir/"calibration_folds.json"))
            with self.assertRaises(FileExistsError):
                rsc.run_s06(args)
