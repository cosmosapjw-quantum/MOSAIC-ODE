"""P06 public routing, R9 causal gate, PI history handoff, and rollback tests."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

BIN_CUDA = ROOT / "build-cuda-verify/mosaic_cohort_cowork_v10p"
BIN_CPU = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
CAL0_REF_CPU_BINARY = "2548abf526beaa00a97b79bb93e8028a8040209216be32c480e56f149bc57310"
CAL0_REF_CPU_FP = "ba7dce1704cf13f169986947145da47d7fd85db0d2d69a96ff580ffd2dcf915f"
CAL0_REF_GPU_FP = "361262057556b86f76ad24de5a6a47f23222be9bf3b5aa11dd8a75f0b30a5fa7"


def _subproc_api(code: str) -> dict:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, timeout=120)
    if p.returncode != 0:
        raise AssertionError(f"subprocess failed ({p.returncode}): {p.stderr}\n{p.stdout}")
    return json.loads(p.stdout.strip().splitlines()[-1])


class TestRecoveryRouting(unittest.TestCase):
    def test_public_api_unknown_and_unauthorized_abstain_before_dlopen(self):
        lp = str(CUDA_LIB)
        for label, call in (
            ("unknown", f"mosaic_ode.solve_ivp_mosaic(case_id=0, flags='B', use_cold_gate=True, lib_path={lp!r})"),
            ("nan", f"mosaic_ode.solve_ivp_mosaic(case_id=0, flags='B', use_cold_gate=True, has_cost_bounds=True, cpu_prefix_lower_ns=0.0, cpu_residual_lower_ns=1e11, gpu_paid_prefix_ns=0.0, gpu_total_upper_ns=float('nan'), lib_path={lp!r})"),
            ("denied_flag", f"mosaic_ode.solve_ivp_mosaic(case_id=0, flags='BW', allow_gpu_cowork=False, lib_path={lp!r})"),
            ("deriv_forbidden", f"mosaic_ode.solve_ivp_mosaic(case_id=0, flags='BW', derivative_policy='forbidden', lib_path={lp!r})"),
            ("r9_counterexample", f"mosaic_ode.solve_ivp_mosaic(case_id=0, flags='B', use_cold_gate=True, has_cost_bounds=True, cpu_prefix_lower_ns=20_000_000.0, cpu_residual_lower_ns=100_000_000.0, gpu_paid_prefix_ns=20_000_000.0, gpu_total_upper_ns=80_000_000.0, lib_path={lp!r})"),
            ("r9_serial_plus1", f"mosaic_ode.solve_ivp_mosaic(case_id=0, flags='B', use_cold_gate=True, has_cost_bounds=True, cpu_prefix_lower_ns=0.0, cpu_residual_lower_ns=100_000_000_000.0, gpu_paid_prefix_ns=0.0, gpu_total_upper_ns=80_000_000_001.0, lib_path={lp!r})"),
            ("r9_overlap_plus1", f"mosaic_ode.solve_ivp_mosaic(case_id=0, flags='B', use_cold_gate=True, has_cost_bounds=True, cpu_prefix_lower_ns=20_000_000.0, cpu_residual_lower_ns=100_000_000.0, use_overlap_critical_path=True, overlap_critical_path_upper_ns=96_000_001.0, lib_path={lp!r})"),
        ):
            with self.subTest(label=label):
                out = _subproc_api(
                    "import json, pathlib, mosaic_ode\n"
                    f"r = {call}\n"
                    "print(json.dumps({'success': r['success'], 'companion_loaded': r['companion_loaded'], "
                    "'gpu_used': r['gpu_used'], 'gate_decision': r['gate_decision'], "
                    "'mapped': 'libmosaic_cuda_fast.so' in pathlib.Path('/proc/self/maps').read_text()}))\n"
                )
                self.assertFalse(out["companion_loaded"])
                self.assertFalse(out["gpu_used"])
                self.assertFalse(out["mapped"])

    def test_public_api_missing_and_corrupt_companion(self):
        with tempfile.TemporaryDirectory() as td:
            corrupt = Path(td) / "corrupt.so"
            corrupt.write_bytes(b"corrupt ELF bytes")
            for lp in ("/nonexistent/mosaic_missing_p06.so", str(corrupt)):
                with self.subTest(lib=lp):
                    out = _subproc_api(
                        "import json, mosaic_ode\n"
                        f"r = mosaic_ode.solve_ivp_mosaic(case_id=0, flags='B', rtol=1e-6, atol=1e-8, "
                        f"use_cold_gate=True, has_cost_bounds=True, cpu_prefix_lower_ns=0.0, "
                        f"cpu_residual_lower_ns=1e11, gpu_paid_prefix_ns=0.0, gpu_total_upper_ns=1e9, "
                        f"enable_traj_handoff=True, lib_path={lp!r})\n"
                        "print(json.dumps({'success': r['success'], 'gpu_used': r['gpu_used'], "
                        "'companion_loaded': r['companion_loaded'], 'gate_decision': r['gate_decision'], "
                        "'err': r['error_message']}))\n"
                    )
                    self.assertTrue(out["success"])
                    self.assertFalse(out["gpu_used"])
                    self.assertFalse(out["companion_loaded"])
                    self.assertEqual(out["gate_decision"], "CompanionUnavailableCpuAbstain")
                    self.assertTrue(out["err"])

    def test_public_api_solve_ivp_gpu_off_and_r9_boundary(self):
        lp = str(CUDA_LIB)
        off = _subproc_api(
            "import json, pathlib, mosaic_ode\n"
            f"r = mosaic_ode.solve_ivp(None, (0.0, 10.0), None, case_id=0, gpu='off', use_cold_gate=True, "
            f"cost_bounds={{'cpu_prefix_lower_ns': 0, 'cpu_residual_lower_ns': 1e11, "
            f"'gpu_paid_prefix_ns': 0, 'gpu_total_upper_ns': 1e9}}, lib_path={lp!r})\n"
            "print(json.dumps({'ok': r.success, 'gpu': r.gpu_used, 'reason': r.fallback_reason, "
            "'mapped': 'libmosaic_cuda_fast.so' in pathlib.Path('/proc/self/maps').read_text()}))\n"
        )
        self.assertTrue(off["ok"])
        self.assertFalse(off["gpu"])
        self.assertFalse(off["mapped"])
        self.assertEqual(off["reason"], "CapabilityDeniedAbstain")

        for label, cb in (
            ("missing_gpu_paid_prefix", {"cpu_prefix_lower_ns": 0.0, "cpu_residual_lower_ns": 1e11, "gpu_total_upper_ns": 1e9}),
            ("none_gpu_paid_prefix", {"cpu_prefix_lower_ns": 0.0, "cpu_residual_lower_ns": 1e11, "gpu_paid_prefix_ns": None, "gpu_total_upper_ns": 1e9}),
            ("missing_gpu_total_upper", {"cpu_prefix_lower_ns": 0.0, "cpu_residual_lower_ns": 1e11, "gpu_paid_prefix_ns": 0.0}),
            ("missing_overlap_upper", {"cpu_prefix_lower_ns": 0.0, "cpu_residual_lower_ns": 1e11, "use_overlap_critical_path": True}),
        ):
            with self.subTest(partial_cost_bounds=label):
                part = _subproc_api(
                    "import json, pathlib, mosaic_ode\n"
                    f"r = mosaic_ode.solve_ivp(None, (0.0, 10.0), None, case_id=0, use_cold_gate=True, "
                    f"cost_bounds={cb!r}, lib_path={lp!r})\n"
                    "print(json.dumps({'ok': r.success, 'gpu': r.gpu_used, 'reason': r.fallback_reason, "
                    "'mapped': 'libmosaic_cuda_fast.so' in pathlib.Path('/proc/self/maps').read_text()}))\n"
                )
                self.assertTrue(part["ok"])
                self.assertFalse(part["gpu"])
                self.assertFalse(part["mapped"])
                self.assertEqual(part["reason"], "CpuAbstainUnknownCost")

    @unittest.skipUnless(CUDA_LIB.exists(), "requires built build-cuda-verify/libmosaic_cuda_fast.so")
    def test_public_api_r9_exact_handoff_rollback_and_stale_cache(self):
        lp = str(CUDA_LIB)
        pass_r = _subproc_api(
            "import json, mosaic_ode\n"
            f"r = mosaic_ode.solve_ivp_mosaic(case_id=0, flags='B', rtol=1e-6, atol=1e-8, "
            f"use_cold_gate=True, has_cost_bounds=True, cpu_prefix_lower_ns=0.0, "
            f"cpu_residual_lower_ns=100_000_000_000.0, gpu_paid_prefix_ns=0.0, "
            f"gpu_total_upper_ns=80_000_000_000.0, enable_traj_handoff=True, "
            f"emit_step_fingerprint=True, lib_path={lp!r})\n"
            "print(json.dumps({'ok': r['success'], 'gpu': r['gpu_used'], 'ho': r['handoff_occurred'], "
            "'fp_len': len(r['step_fingerprint']), 'fp_steps': r['fp_steps'], "
            "'acc': r['counters']['accepted_steps'], 'ho_off': r['handoff_step_id_offset']}))\n"
        )
        self.assertTrue(pass_r["ok"])
        self.assertTrue(pass_r["gpu"])
        self.assertTrue(pass_r["ho"])
        self.assertEqual(pass_r["fp_len"], 64)
        self.assertEqual(pass_r["fp_steps"], pass_r["acc"])
        self.assertEqual(pass_r["ho_off"], 4)

        rb = _subproc_api(
            "import json, mosaic_ode\n"
            f"r = mosaic_ode.solve_ivp_mosaic(case_id=0, flags='B', rtol=1e-6, atol=1e-8, "
            f"use_cold_gate=True, has_cost_bounds=True, cpu_prefix_lower_ns=0.0, "
            f"cpu_residual_lower_ns=100_000_000_000.0, gpu_paid_prefix_ns=0.0, "
            f"gpu_total_upper_ns=80_000_000_000.0, enable_traj_handoff=True, "
            f"emit_step_fingerprint=True, fault_inject='gpu_kernel_error', lib_path={lp!r})\n"
            "print(json.dumps({'ok': r['success'], 'gpu': r['gpu_used'], 'ho': r['handoff_occurred'], "
            "'gate': r['gate_decision'], 'fb': r['counters']['fallbacks'], "
            "'fp_steps': r['fp_steps'], 'acc': r['counters']['accepted_steps']}))\n"
        )
        self.assertTrue(rb["ok"])
        self.assertFalse(rb["gpu"])
        self.assertFalse(rb["ho"])
        self.assertEqual(rb["gate"], "TrajHandoffGpuRollbackCpu")
        self.assertGreaterEqual(rb["fb"], 1)
        self.assertEqual(rb["fp_steps"], rb["acc"])

        stale = _subproc_api(
            "import json, mosaic_ode\n"
            f"r = mosaic_ode.solve_ivp_mosaic(case_id=0, flags='BM', coupling_mode='closed_loop_solver_coupled', "
            f"rtol=1e-4, atol=1e-6, fault_inject='stale_cache', lib_path={lp!r})\n"
            "print(json.dumps({'ok': r['success'], 'rej': r['module_stats']['aux_proposals_rejected'], "
            "'rb': r['module_stats']['adapter_rollbacks'], 'fb': r['counters']['fallbacks']}))\n"
        )
        self.assertTrue(stale["ok"])
        self.assertGreaterEqual(stale["rej"], 1)
        self.assertGreaterEqual(stale["rb"], 1)
        self.assertGreaterEqual(stale["fb"], 1)

    @unittest.skipUnless(BIN_CPU.exists(), "requires build-verify/mosaic_cohort_cowork_v10p")
    def test_cohort_cpu_fingerprint_matches_reference(self):
        import numpy as np
        from benchmarks import step_oracle as oracle
        from tools.replay_recovery_evidence import compute_step_fingerprint

        # Bind byte identity to the archived P06 executable. On every build
        # verify both the ordinary arm and its shadow against an independent
        # fingerprint and all accepted equations, including the 101 outputs.
        binary = hashlib.sha256(BIN_CPU.read_bytes()).hexdigest()
        cmd = [str(BIN_CPU), "--arm", "A", "--phase", "cold", "--cal-case", "0",
               "--route", "RODAS5P_BANDED", "--rtol", "1e-6", "--atol", "1e-8",
               "--emit-step-fp", "1"]
        plain = subprocess.run(cmd, capture_output=True, timeout=120, check=True)
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "cal0.jsonl"
            shadow = subprocess.run(cmd + ["--audit-ledger", str(ledger)],
                                    capture_output=True, timeout=120, check=True)
            records = oracle.load_step_ledger(ledger)
        self.assertEqual(hashlib.sha256(BIN_CPU.read_bytes()).hexdigest(), binary)
        self.assertEqual(plain.stdout, shadow.stdout)
        self.assertEqual(len(records), 136)
        fp = compute_step_fingerprint(records)
        if binary == CAL0_REF_CPU_BINARY:
            self.assertEqual(fp, CAL0_REF_CPU_FP)
        traj = np.frombuffer(plain.stdout, dtype="<f8").reshape(101, 256)
        traj_sha = oracle.compute_traj_sha256(256, 101, 136, traj)
        for run in (plain, shadow):
            meta = json.loads(run.stderr.strip().splitlines()[-1])
            self.assertTrue(meta["success"] and meta["natural_selection_eligible"])
            self.assertFalse(meta["gpu"])
            self.assertEqual(meta["fp_steps"], 136)
            self.assertEqual(meta["counters"]["accepted_steps"], 136)
            self.assertEqual(meta["step_fingerprint"], fp)
            self.assertEqual(meta["traj_sha256"], traj_sha)
        report = oracle.replay_step_ledger(
            records, rhs=oracle.brusselator_1d_rhs, rodas_W_banded=oracle.brusselator_1d_jac_ab,
            expected_accept_count=136, expected_rtol=1e-6, expected_atol=1e-8,
            require_wrms_match=True, state_atol=1e-11, state_rtol=1e-11, traj_sha256=traj_sha,
        )
        self.assertTrue(report["passed"], report["violations"])
        self.assertEqual(report["false_acceptances"], 0)
        self.assertEqual(report["audited_accept_count"], 136)
        self.assertTrue(report["step_id_order_exact_match"])
        np.testing.assert_array_equal(traj[0], records[0]["y0"])
        np.testing.assert_allclose(traj[0, ::2], 1 + np.sin(2*np.pi*(np.arange(1,129)/129)),
                                   rtol=0, atol=2e-15)
        np.testing.assert_array_equal(traj[0, 1::2], np.full(128, 3.))
        endpoints = {r["t1"]: r["y1"] for r in records}
        for j in range(1, 101):
            np.testing.assert_array_equal(traj[j], endpoints[0.1*j])

    @unittest.skipUnless(BIN_CUDA.exists() and CUDA_LIB.exists(), "requires CUDA cohort binary and .so")
    def test_cohort_serial_gpu_fp_and_probe_exclusion_and_early_cpu(self):
        with tempfile.TemporaryDirectory() as td:
            jdir = Path(td) / "jit"
            env = os.environ.copy()
            env["CUDA_CACHE_PATH"] = str(jdir)
            p = subprocess.run(
                [str(BIN_CUDA), "--arm", "B", "--phase", "cold", "--cal-case", "0",
                 "--route", "RODAS5P_BANDED", "--cold-mode", "serial-gpu",
                 "--rtol", "1e-6", "--atol", "1e-8", "--lib", str(CUDA_LIB),
                 "--emit-step-fp", "1", "--no-stdout-traj"],
                capture_output=True, text=True, env=env, timeout=120, check=True,
            )
            meta = json.loads(p.stderr.strip().splitlines()[-1])
            self.assertTrue(meta["gpu"])
            self.assertFalse(meta["natural_selection_eligible"])
            self.assertEqual(meta["step_fingerprint"], CAL0_REF_GPU_FP)
            self.assertEqual(meta["fp_steps"], 136)

            p2 = subprocess.run(
                [str(BIN_CUDA), "--arm", "B", "--phase", "cold", "--cal-case", "0",
                 "--route", "RODAS5P_BANDED", "--cold-mode", "overlap-cowork",
                 "--test-init-delay-us", "250000", "--rtol", "1e-4", "--atol", "1e-6",
                 "--lib", str(CUDA_LIB), "--emit-step-fp", "1", "--no-stdout-traj"],
                capture_output=True, text=True, env=env, timeout=120, check=True,
            )
            m2 = json.loads(p2.stderr.strip().splitlines()[-1])
            self.assertEqual(m2["kernel_family"], "cpu_finished_before_gpu_ready")
            self.assertFalse(m2["handoff_occurred"])
            self.assertFalse(m2["gpu"])
            self.assertFalse(m2["natural_selection_eligible"])
            self.assertEqual(len(m2["step_fingerprint"]), 64)

    @unittest.skipUnless(CUDA_LIB.exists(), "requires built build-cuda-verify/libmosaic_cuda_fast.so")
    def test_handoff_has_acc_history_and_erk_stale_t_start_guards(self):
        out = _subproc_api(
            "import ctypes, json, numpy as np\n"
            "class HS(ctypes.Structure):\n"
            "    _fields_ = [('struct_size', ctypes.c_uint32), ('handoff_active', ctypes.c_uint32), "
            "('t_start', ctypes.c_double), ('next_output_idx', ctypes.c_uint64), "
            "('step_id_offset', ctypes.c_uint64), ('proposed_h', ctypes.c_double), "
            "('pi_prev_err', ctypes.c_double), ('rejected_streak', ctypes.c_uint32), "
            "('reserved', ctypes.c_uint32), ('rolling_fp_state', ctypes.c_uint8 * 32), "
            "('h_acc', ctypes.c_double)]\n"
            "class ErkCfg(ctypes.Structure):\n"
            "    _fields_ = [('model_id', ctypes.c_int32), ('method_id', ctypes.c_int32), "
            "('side', ctypes.c_int32), ('controller_kind', ctypes.c_int32), "
            "('dim', ctypes.c_size_t), ('n_outputs', ctypes.c_size_t), "
            "('rtol', ctypes.c_double), ('atol', ctypes.c_double), "
            "('initial_step', ctypes.c_double), ('min_step', ctypes.c_double), "
            "('max_step', ctypes.c_double), ('safety', ctypes.c_double), "
            "('min_factor', ctypes.c_double), ('max_factor', ctypes.c_double), "
            "('reject_max_factor', ctypes.c_double), ('max_attempts', ctypes.c_uint64), "
            "('flags', ctypes.c_uint32), ('reserved', ctypes.c_uint32)]\n"
            "class Stats(ctypes.Structure):\n"
            "    _fields_ = [('d', ctypes.c_double * 5), ('u', ctypes.c_uint64 * 11), ('i', ctypes.c_int32 * 6)]\n"
            "class WC(ctypes.Structure):\n"
            "    _fields_ = [('f', ctypes.c_uint64 * 28)]\n"
            "class Api(ctypes.Structure):\n"
            "    _fields_ = [('abi_version', ctypes.c_uint32), ('struct_size', ctypes.c_uint32), "
            "('library_abi_version', ctypes.c_void_p), "
            "('workspace_create', ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(WC), ctypes.POINTER(ctypes.c_void_p))), "
            "('workspace_destroy', ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(WC))), "
            "('workspace_arena_fingerprint', ctypes.c_void_p), ('workspace_is_pointer_stable', ctypes.c_void_p), "
            "('rodas', ctypes.c_void_p), "
            "('erk', ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ErkCfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(Stats), ctypes.POINTER(WC))), "
            "('jc', ctypes.c_void_p), ('jd', ctypes.c_void_p), ('js', ctypes.c_void_p), ('ca', ctypes.c_void_p), "
            "('set_ho', ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(HS))), "
            "('get_fp', ctypes.c_void_p), ('reserved', ctypes.c_void_p * 2)]\n"
            f"lib = ctypes.CDLL({str(CUDA_LIB)!r})\n"
            "fn = lib.mosaic_get_fast_cuda_traj_api_v1\n"
            "fn.argtypes = [ctypes.POINTER(Api)]; fn.restype = ctypes.c_int\n"
            "api = Api(); api.abi_version = 1; api.struct_size = ctypes.sizeof(Api)\n"
            "assert fn(ctypes.byref(api)) == 0\n"
            "ws = ctypes.c_void_p(); wc = WC()\n"
            "assert api.workspace_create(0, 128, 8, ctypes.byref(wc), ctypes.byref(ws)) == 0\n"
            "try:\n"
            "    hs96 = HS(struct_size=96, handoff_active=1, t_start=0.5, next_output_idx=1, step_id_offset=2, proposed_h=1e-2, pi_prev_err=0.5, rejected_streak=0, reserved=1, h_acc=0.0)\n"
            "    rc_96_zero = api.set_ho(ws, ctypes.byref(hs96))\n"
            "    hs88 = HS(struct_size=88, handoff_active=1, t_start=0.5, next_output_idx=1, step_id_offset=2, proposed_h=1e-2, pi_prev_err=0.5, rejected_streak=0, reserved=1, h_acc=1e-2)\n"
            "    rc_88_flag = api.set_ho(ws, ctypes.byref(hs88))\n"
            "    hs_stale = HS(struct_size=96, handoff_active=1, t_start=0.5, next_output_idx=1, step_id_offset=2, proposed_h=1e-2, pi_prev_err=0.5, rejected_streak=0, reserved=1, h_acc=1e-2)\n"
            "    assert api.set_ho(ws, ctypes.byref(hs_stale)) == 0\n"
            "    cfg = ErkCfg(model_id=1, method_id=0, side=8, controller_kind=2, dim=128, n_outputs=2, rtol=1e-6, atol=1e-8, initial_step=1e-2, min_step=1e-15, max_step=1e30, safety=0.9, min_factor=0.2, max_factor=5.0, reject_max_factor=0.5, max_attempts=1000, flags=0, reserved=0)\n"
            "    y0 = np.ones(128, dtype='<f8'); tsched = np.asarray([0.25, 0.75], dtype='<f8'); tout = np.zeros((2, 128), dtype='<f8')\n"
            "    st = Stats(); wc2 = WC()\n"
            "    rc_erk = api.erk(ws, ctypes.byref(cfg), y0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tsched.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tout.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(st), ctypes.byref(wc2))\n"
            "    print(json.dumps({'rc_96_zero': rc_96_zero, 'rc_88_flag': rc_88_flag, 'rc_erk': rc_erk, 'h2d_count': st.u[0], 'wc_sum': int(sum(wc2.f))}))\n"
            "finally:\n"
            "    api.workspace_destroy(ws, ctypes.byref(wc))\n"
        )
        self.assertNotEqual(out["rc_96_zero"], 0)
        self.assertNotEqual(out["rc_88_flag"], 0)
        self.assertNotEqual(out["rc_erk"], 0)
        self.assertEqual(out["h2d_count"], 0)
        self.assertEqual(out["wc_sum"], 0)


if __name__ == "__main__":
    unittest.main()
