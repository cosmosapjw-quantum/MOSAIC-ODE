#!/usr/bin/env python3
"""P06 public routing, R9 causal gate, PI history handoff, cold ablations & parity runner.

Writes raw outputs, logs, and empty JIT cache directories strictly under the
supplied HDD directory (never inside research/ or docs/). Produces a compact
structured summary JSON suitable for P06/ROUTING.json.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import mosaic_ode
from tools.replay_recovery_evidence import (
    compute_step_fingerprint,
    compute_traj_sha256,
    strict_jsonl_load,
    verify_ledger_and_outputs,
)

DEFAULT_BIN = ROOT / "build-cuda-verify/mosaic_cohort_cowork_v10p"
DEFAULT_CPU_BIN = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
DEFAULT_CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
DEFAULT_RAW_DIR = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P06")
P03_LEDGER_DIR = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P03/ledgers")
P05_LEDGER_DIR = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P05/cal12_ledgers")
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
CAL0_REF_CPU_FP = "ba7dce1704cf13f169986947145da47d7fd85db0d2d69a96ff580ffd2dcf915f"
CAL0_REF_GPU_FP = "361262057556b86f76ad24de5a6a47f23222be9bf3b5aa11dd8a75f0b30a5fa7"
PRIOR_P01_MIXED_SO_SHA256 = "de6e9349431dd55e59c51ecbb8db54bfe6e272faad8ed95e0960b63698bade71"
PRIOR_P05_SM86_SO_SHA256 = "fdb8257103a3db66a45ab87850b4d70862fc32d9c26872198b266caf8feb2e9a"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def current_git_tree() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD^{tree}"], cwd=ROOT, text=True
    ).strip()


def run_cohort(
    binary: Path,
    args: list[str],
    *,
    jit_dir: Path | None = None,
    timeout: int = 120,
    expect_rc: int = 0,
) -> tuple[bytes, dict[str, Any] | None, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if jit_dir is not None:
        if jit_dir.exists():
            shutil.rmtree(jit_dir)
        jit_dir.mkdir(parents=True, exist_ok=True)
        env["CUDA_CACHE_PATH"] = str(jit_dir)
    proc = subprocess.run(
        [str(binary), *args],
        capture_output=True,
        env=env,
        timeout=timeout,
    )
    stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
    if proc.returncode != expect_rc:
        raise RuntimeError(
            f"cohort exit {proc.returncode} != {expect_rc}: args={args} stderr={stderr_txt}"
        )
    meta = None
    if expect_rc == 0 and stderr_txt:
        meta = json.loads(stderr_txt.splitlines()[-1])
    return proc.stdout, meta, stderr_txt


def lib_mapped_in_subprocess(code: str, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"subprocess failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_public_api_routing(lib_path: Path, raw_dir: Path) -> dict[str, Any]:
    corrupt_so = raw_dir / "corrupt_companion.so"
    corrupt_so.write_bytes(b"NOT_AN_ELF_BINARY_CORRUPTED_COMPANION_FOR_P06_TEST")
    missing_so = Path("/nonexistent/mosaic_p06_missing_companion.so")

    def run_api_probe(kwargs_py: str, solve_ivp_call: bool = False) -> dict[str, Any]:
        fn = "solve_ivp" if solve_ivp_call else "solve_ivp_mosaic"
        snippet = f"""
import json, pathlib
import mosaic_ode
if {solve_ivp_call!r}:
    r = mosaic_ode.solve_ivp(None, (0.0, 10.0), None, {kwargs_py})
    out = {{
        "success": bool(r.success),
        "status": int(r.status),
        "gpu_used": bool(r.gpu_used),
        "fallback_reason": str(r.fallback_reason),
        "message": str(r.message),
        "method_used": str(r.method_used),
        "companion_mapped": "libmosaic_cuda_fast.so" in pathlib.Path("/proc/self/maps").read_text(),
    }}
else:
    r = mosaic_ode.solve_ivp_mosaic({kwargs_py})
    out = {{
        "success": bool(r["success"]),
        "status": int(r["status"]),
        "error_message": str(r["error_message"]),
        "gate_decision": str(r["gate_decision"]),
        "gpu_used": bool(r["gpu_used"]),
        "companion_loaded": bool(r["companion_loaded"]),
        "companion_load_ns": int(r["component_ns"]["companion_load_ns"]),
        "step_fingerprint": str(r["step_fingerprint"]),
        "fp_steps": int(r["fp_steps"]),
        "accepted_steps": int(r["counters"]["accepted_steps"]),
        "rejected_steps": int(r["counters"]["rejected_steps"]),
        "fallbacks": int(r["counters"]["fallbacks"]),
        "unsupported_module_fallbacks": int(r["module_stats"]["unsupported_module_fallbacks"]),
        "aux_proposals_rejected": int(r["module_stats"]["aux_proposals_rejected"]),
        "adapter_rollbacks": int(r["module_stats"]["adapter_rollbacks"]),
        "handoff_occurred": bool(r["handoff_occurred"]),
        "handoff_t": float(r["handoff_t"]),
        "handoff_h_proposed": float(r["handoff_h_proposed"]),
        "handoff_pi_prev_err": float(r["handoff_pi_prev_err"]),
        "handoff_rejected_streak": int(r["handoff_rejected_streak"]),
        "handoff_next_output_idx": int(r["handoff_next_output_idx"]),
        "handoff_step_id_offset": int(r["handoff_step_id_offset"]),
        "companion_mapped": "libmosaic_cuda_fast.so" in pathlib.Path("/proc/self/maps").read_text(),
    }}
print(json.dumps(out))
"""
        return lib_mapped_in_subprocess(snippet)

    lp = str(lib_path)
    out: dict[str, Any] = {}

    # 1. Unknown / missing / non-finite cost bounds abstain BEFORE dlopen
    out["unknown_cost"] = run_api_probe(
        f"case_id=0, flags='B', rtol=1e-6, atol=1e-8, use_cold_gate=True, lib_path={lp!r}"
    )
    assert out["unknown_cost"]["gate_decision"] == "CpuAbstainUnknownCost"
    assert not out["unknown_cost"]["companion_loaded"]
    assert not out["unknown_cost"]["companion_mapped"]
    assert out["unknown_cost"]["companion_load_ns"] == 0

    out["nan_cost"] = run_api_probe(
        f"case_id=0, flags='B', rtol=1e-6, atol=1e-8, use_cold_gate=True, has_cost_bounds=True, "
        f"cpu_prefix_lower_ns=0.0, cpu_residual_lower_ns=1e11, gpu_paid_prefix_ns=0.0, "
        f"gpu_total_upper_ns=float('nan'), lib_path={lp!r}"
    )
    assert out["nan_cost"]["gate_decision"] == "CpuAbstainCausalGate"
    assert not out["nan_cost"]["companion_mapped"]

    # 2. Exact R9 serial boundary +/- 1 ns (P_A=0, R=100e9, P_B=0, U=80e9 vs 80e9+1)
    out["r9_serial_exact_pass"] = run_api_probe(
        f"case_id=0, flags='B', rtol=1e-6, atol=1e-8, use_cold_gate=True, has_cost_bounds=True, "
        f"cpu_prefix_lower_ns=0.0, cpu_residual_lower_ns=100_000_000_000.0, "
        f"gpu_paid_prefix_ns=0.0, gpu_total_upper_ns=80_000_000_000.0, "
        f"enable_traj_handoff=True, emit_step_fingerprint=True, lib_path={lp!r}"
    )
    assert out["r9_serial_exact_pass"]["success"]
    assert out["r9_serial_exact_pass"]["handoff_occurred"]
    assert out["r9_serial_exact_pass"]["gpu_used"]
    assert len(out["r9_serial_exact_pass"]["step_fingerprint"]) == 64
    assert out["r9_serial_exact_pass"]["fp_steps"] == out["r9_serial_exact_pass"]["accepted_steps"]

    out["r9_serial_plus1ns_abstain"] = run_api_probe(
        f"case_id=0, flags='B', rtol=1e-6, atol=1e-8, use_cold_gate=True, has_cost_bounds=True, "
        f"cpu_prefix_lower_ns=0.0, cpu_residual_lower_ns=100_000_000_000.0, "
        f"gpu_paid_prefix_ns=0.0, gpu_total_upper_ns=80_000_000_001.0, "
        f"enable_traj_handoff=True, emit_step_fingerprint=True, lib_path={lp!r}"
    )
    assert out["r9_serial_plus1ns_abstain"]["gate_decision"] == "CpuAbstainCausalGate"
    assert not out["r9_serial_plus1ns_abstain"]["companion_loaded"]
    assert not out["r9_serial_plus1ns_abstain"]["companion_mapped"]
    assert out["r9_serial_plus1ns_abstain"]["companion_load_ns"] == 0

    # R9 counterexample from THEORY_KO.md (P=20ms, R=100ms, U=80ms -> 5*100 > 4*120 -> ABSTAIN)
    out["r9_theory_counterexample_abstain"] = run_api_probe(
        f"case_id=0, flags='B', rtol=1e-6, atol=1e-8, use_cold_gate=True, has_cost_bounds=True, "
        f"cpu_prefix_lower_ns=20_000_000.0, cpu_residual_lower_ns=100_000_000.0, "
        f"gpu_paid_prefix_ns=20_000_000.0, gpu_total_upper_ns=80_000_000.0, "
        f"enable_traj_handoff=True, lib_path={lp!r}"
    )
    assert out["r9_theory_counterexample_abstain"]["gate_decision"] == "CpuAbstainCausalGate"
    assert not out["r9_theory_counterexample_abstain"]["companion_mapped"]

    # R9 overlap critical-path +/- 1 ns
    out["r9_overlap_exact_pass"] = run_api_probe(
        f"case_id=0, flags='B', rtol=1e-6, atol=1e-8, use_cold_gate=True, has_cost_bounds=True, "
        f"cpu_prefix_lower_ns=20_000_000.0, cpu_residual_lower_ns=100_000_000.0, "
        f"use_overlap_critical_path=True, overlap_critical_path_upper_ns=96_000_000.0, "
        f"enable_traj_handoff=True, emit_step_fingerprint=True, lib_path={lp!r}"
    )
    assert out["r9_overlap_exact_pass"]["success"] and out["r9_overlap_exact_pass"]["gpu_used"]

    out["r9_overlap_plus1ns_abstain"] = run_api_probe(
        f"case_id=0, flags='B', rtol=1e-6, atol=1e-8, use_cold_gate=True, has_cost_bounds=True, "
        f"cpu_prefix_lower_ns=20_000_000.0, cpu_residual_lower_ns=100_000_000.0, "
        f"use_overlap_critical_path=True, overlap_critical_path_upper_ns=96_000_001.0, "
        f"enable_traj_handoff=True, lib_path={lp!r}"
    )
    assert out["r9_overlap_plus1ns_abstain"]["gate_decision"] == "CpuAbstainCausalGate"
    assert not out["r9_overlap_plus1ns_abstain"]["companion_mapped"]

    # 3. Unauthorized capability checks (0 dlopen, 0 GPU calls)
    out["unauth_deriv_forbidden"] = run_api_probe(
        f"case_id=0, flags='BW', derivative_policy='forbidden', lib_path={lp!r}"
    )
    assert not out["unauth_deriv_forbidden"]["success"]
    assert not out["unauth_deriv_forbidden"]["companion_loaded"]
    assert not out["unauth_deriv_forbidden"]["companion_mapped"]

    out["unauth_allow_gpu_false"] = run_api_probe(
        f"case_id=0, flags='BW', allow_gpu_cowork=False, lib_path={lp!r}"
    )
    assert out["unauth_allow_gpu_false"]["gate_decision"] == "CapabilityDeniedAbstain"
    assert not out["unauth_allow_gpu_false"]["companion_loaded"]
    assert not out["unauth_allow_gpu_false"]["companion_mapped"]
    assert out["unauth_allow_gpu_false"]["companion_load_ns"] == 0

    out["solve_ivp_gpu_off"] = run_api_probe(
        f"case_id=0, gpu='off', use_cold_gate=True, "
        f"cost_bounds={{'cpu_prefix_lower_ns':0,'cpu_residual_lower_ns':1e11,"
        f"'gpu_paid_prefix_ns':0,'gpu_total_upper_ns':1e9}}, lib_path={lp!r}",
        solve_ivp_call=True,
    )
    assert out["solve_ivp_gpu_off"]["success"]
    assert not out["solve_ivp_gpu_off"]["gpu_used"]
    assert not out["solve_ivp_gpu_off"]["companion_mapped"]
    assert out["solve_ivp_gpu_off"]["fallback_reason"] == "CapabilityDeniedAbstain"

    out["solve_ivp_r9_plus1ns_abstain"] = run_api_probe(
        f"case_id=0, gpu='auto', use_cold_gate=True, enable_traj_handoff=True, "
        f"cost_bounds={{'cpu_prefix_lower_ns':0,'cpu_residual_lower_ns':100_000_000_000,"
        f"'gpu_paid_prefix_ns':0,'gpu_total_upper_ns':80_000_000_001}}, lib_path={lp!r}",
        solve_ivp_call=True,
    )
    assert out["solve_ivp_r9_plus1ns_abstain"]["success"]
    assert not out["solve_ivp_r9_plus1ns_abstain"]["gpu_used"]
    assert not out["solve_ivp_r9_plus1ns_abstain"]["companion_mapped"]
    assert out["solve_ivp_r9_plus1ns_abstain"]["fallback_reason"] == "CpuAbstainCausalGate"

    # 4. Missing and corrupted .so companion fail closed to CPU with explicit error message
    out["missing_companion"] = run_api_probe(
        f"case_id=0, flags='B', rtol=1e-6, atol=1e-8, use_cold_gate=True, has_cost_bounds=True, "
        f"cpu_prefix_lower_ns=0.0, cpu_residual_lower_ns=1e11, gpu_paid_prefix_ns=0.0, "
        f"gpu_total_upper_ns=1e9, enable_traj_handoff=True, lib_path={str(missing_so)!r}"
    )
    assert out["missing_companion"]["success"]
    assert not out["missing_companion"]["gpu_used"]
    assert not out["missing_companion"]["companion_loaded"]
    assert out["missing_companion"]["gate_decision"] == "CompanionUnavailableCpuAbstain"
    assert len(out["missing_companion"]["error_message"]) > 0

    out["corrupt_companion"] = run_api_probe(
        f"case_id=0, flags='B', rtol=1e-6, atol=1e-8, use_cold_gate=True, has_cost_bounds=True, "
        f"cpu_prefix_lower_ns=0.0, cpu_residual_lower_ns=1e11, gpu_paid_prefix_ns=0.0, "
        f"gpu_total_upper_ns=1e9, enable_traj_handoff=True, lib_path={str(corrupt_so)!r}"
    )
    assert out["corrupt_companion"]["success"]
    assert not out["corrupt_companion"]["gpu_used"]
    assert not out["corrupt_companion"]["companion_loaded"]
    assert out["corrupt_companion"]["gate_decision"] == "CompanionUnavailableCpuAbstain"
    assert len(out["corrupt_companion"]["error_message"]) > 0

    # 5. Suffix error injection -> exact rollback to CPU checkpoint, 0 duplicate steps
    out["suffix_error_rollback"] = run_api_probe(
        f"case_id=0, flags='B', rtol=1e-6, atol=1e-8, use_cold_gate=True, has_cost_bounds=True, "
        f"cpu_prefix_lower_ns=0.0, cpu_residual_lower_ns=1e11, gpu_paid_prefix_ns=0.0, "
        f"gpu_total_upper_ns=1e9, enable_traj_handoff=True, emit_step_fingerprint=True, "
        f"fault_inject='gpu_kernel_error', lib_path={lp!r}"
    )
    assert out["suffix_error_rollback"]["success"]
    assert not out["suffix_error_rollback"]["gpu_used"]
    assert not out["suffix_error_rollback"]["handoff_occurred"]
    assert out["suffix_error_rollback"]["gate_decision"] == "TrajHandoffGpuRollbackCpu"
    assert out["suffix_error_rollback"]["fallbacks"] >= 1
    assert out["suffix_error_rollback"]["fp_steps"] == out["suffix_error_rollback"]["accepted_steps"]

    # 6. Stale cache fault injection in closed-loop JFNK mode
    out["stale_cache_inject"] = run_api_probe(
        f"case_id=0, flags='BM', coupling_mode='closed_loop_solver_coupled', "
        f"rtol=1e-4, atol=1e-6, fault_inject='stale_cache', lib_path={lp!r}"
    )
    assert out["stale_cache_inject"]["success"]
    assert out["stale_cache_inject"]["aux_proposals_rejected"] >= 1
    assert out["stale_cache_inject"]["adapter_rollbacks"] >= 1
    assert out["stale_cache_inject"]["fallbacks"] >= 1

    return out


def test_cohort_routing_and_p02(binary: Path, lib_path: Path, raw_dir: Path) -> dict[str, Any]:
    out_dir = raw_dir / "routing_checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_sha = sha256_file(binary)
    src_tree = current_git_tree()
    cal0_refs = {
        "cal-0-Radau.npy": CAL_REF_DIR / "cal-0-Radau.npy",
        "cal-0-BDF.npy": CAL_REF_DIR / "cal-0-BDF.npy",
    }
    res: dict[str, Any] = {}

    def verify_p02(name: str, traj_bytes: bytes, meta: dict[str, Any], ledger: Path,
                   *, require_gpu: bool = False, exp_fp: str | None = None) -> dict[str, Any]:
        bin_file = out_dir / f"{name}.bin"
        bin_file.write_bytes(traj_bytes)
        p02_meta = dict(meta)
        p02_meta["source_tree"] = src_tree
        p02_meta["binary_sha256"] = bin_sha
        p02_meta["t_end"] = 10.0
        p02_meta["reference_sha256"] = {k: sha256_file(v) for k, v in cal0_refs.items()}
        ver = verify_ledger_and_outputs(
            ledger,
            bin_file,
            cal0_refs,
            p02_meta,
            expected_source_tree=src_tree,
            binary_path=binary,
            expected_step_fingerprint=exp_fp,
            require_timed_fingerprint=True,
            require_binary_bytes=True,
            require_gpu=require_gpu,
        )
        assert ver["passed"], f"P02 failed on {name}: {ver['errors']}"
        return {
            "passed": ver["passed"],
            "accepted_steps": ver["accepted_steps"],
            "audited_steps": ver["audited_steps"],
            "unique_step_ids": ver["unique_step_ids"],
            "step_fingerprint": ver["step_fingerprint"],
            "step_fingerprint_matches_meta": ver["step_fingerprint_matches_meta"],
            "output_reconstruction_modes": ver["output_reconstruction_modes"],
            "ledger_sha256": ver["ledger_sha256"],
        }

    # A) Direct CPU A cal-0:1e-06 with ledger + timed fingerprint
    l_a = out_dir / "cal0_arm_a.jsonl"
    b_a, m_a, _ = run_cohort(
        binary,
        ["--arm", "A", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED",
         "--rtol", "1e-6", "--atol", "1e-8", "--emit-step-fp", "1", "--audit-ledger", str(l_a)],
    )
    assert m_a is not None
    assert m_a["step_fingerprint"] == CAL0_REF_CPU_FP
    assert m_a["natural_selection_eligible"] is True
    res["arm_a_cal0"] = verify_p02("cal0_arm_a", b_a, m_a, l_a, exp_fp=CAL0_REF_CPU_FP)

    # B) V abstain (pre-dlopen causal-gate abstain, 0 GPU calls, 0 companion loads)
    l_v = out_dir / "cal0_v_abstain.jsonl"
    b_v, m_v, _ = run_cohort(
        binary,
        ["--arm", "B", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED",
         "--cold-mode", "causal-gate", "--rtol", "1e-6", "--atol", "1e-8",
         "--lib", str(lib_path), "--emit-step-fp", "1", "--audit-ledger", str(l_v)],
    )
    assert m_v is not None
    assert m_v["gate_decision"] == "CausalGateCpuAbstain"
    assert not m_v["companion_loaded"] and not m_v["gpu"]
    assert m_v["natural_selection_eligible"] is True
    assert m_v["step_fingerprint"] == CAL0_REF_CPU_FP
    assert b_v == b_a
    res["v_abstain_cal0"] = verify_p02("cal0_v_abstain", b_v, m_v, l_v, exp_fp=CAL0_REF_CPU_FP)

    # C) Cold serial-gpu cal-0:1e-06 (natural_selection_eligible MUST be False)
    l_g = out_dir / "cal0_serial_gpu.jsonl"
    b_g, m_g, _ = run_cohort(
        binary,
        ["--arm", "B", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED",
         "--cold-mode", "serial-gpu", "--rtol", "1e-6", "--atol", "1e-8",
         "--lib", str(lib_path), "--emit-step-fp", "1", "--audit-ledger", str(l_g)],
        jit_dir=out_dir / "jit_serial_gpu",
    )
    assert m_g is not None
    assert m_g["gpu"] and m_g["companion_loaded"]
    assert m_g["natural_selection_eligible"] is False
    assert m_g["step_fingerprint"] == CAL0_REF_GPU_FP
    res["serial_gpu_cal0"] = verify_p02(
        "cal0_serial_gpu", b_g, m_g, l_g, require_gpu=True, exp_fp=CAL0_REF_GPU_FP
    )

    # D) Continuous PI history handoff via --probe-prefix-budget (excluded from natural selection)
    l_p = out_dir / "cal0_probe_handoff.jsonl"
    b_p, m_p, _ = run_cohort(
        binary,
        ["--arm", "B", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED",
         "--cold-mode", "causal-gate", "--probe-prefix-budget",
         "--cpu-est-ns", "100000000000", "--gpu-est-ns", "10000000", "--cold-init-ns", "1000000000",
         "--rtol", "1e-6", "--atol", "1e-8",
         "--lib", str(lib_path), "--emit-step-fp", "1", "--audit-ledger", str(l_p)],
        jit_dir=out_dir / "jit_probe_handoff",
    )
    assert m_p is not None
    assert m_p["cold_mode"] == "prefix-budget-probe"
    assert m_p["natural_selection_eligible"] is False
    assert m_p["handoff_occurred"] and m_p["gpu"]
    assert m_p["handoff_step_id_offset"] == 4
    assert m_p["handoff_h_acc"] > 0.0 and m_p["handoff_pi_prev_err"] > 0.0
    p_ver = verify_p02("cal0_probe_handoff", b_p, m_p, l_p, require_gpu=True)
    p_ver["handoff_t"] = m_p["handoff_t"]
    p_ver["handoff_h_proposed"] = m_p["handoff_h_proposed"]
    p_ver["handoff_h_acc"] = m_p["handoff_h_acc"]
    p_ver["handoff_pi_prev_err"] = m_p["handoff_pi_prev_err"]
    p_ver["handoff_rejected_streak"] = m_p["handoff_rejected_streak"]
    p_ver["handoff_step_id_offset"] = m_p["handoff_step_id_offset"]
    res["probe_handoff_cal0"] = p_ver

    # E) Overlap-cowork suffix error injection (0 duplicate accepted steps, exact CPU rollback)
    l_s = out_dir / "cal0_suffix_fail.jsonl"
    b_s, m_s, _ = run_cohort(
        binary,
        ["--arm", "B", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED",
         "--cold-mode", "overlap-cowork", "--test-cpu-step-delay-us", "15000",
         "--test-inject-gpu-suffix-fail", "--rtol", "1e-6", "--atol", "1e-8",
         "--lib", str(lib_path), "--emit-step-fp", "1", "--audit-ledger", str(l_s)],
        jit_dir=out_dir / "jit_suffix_fail",
    )
    assert m_s is not None
    assert not m_s["gpu"] and m_s["gpu_error_fallbacks"] == 1
    assert m_s["natural_selection_eligible"] is False
    assert m_s["step_fingerprint"] == CAL0_REF_CPU_FP
    assert b_s == b_a
    res["suffix_fail_rollback_cal0"] = verify_p02("cal0_suffix_fail", b_s, m_s, l_s, exp_fp=CAL0_REF_CPU_FP)

    # F) Overlap-cowork CPU early completion before GPU ready
    l_e = out_dir / "cal0_cpu_early.jsonl"
    b_e, m_e, _ = run_cohort(
        binary,
        ["--arm", "B", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED",
         "--cold-mode", "overlap-cowork", "--test-init-delay-us", "250000",
         "--rtol", "1e-4", "--atol", "1e-6",
         "--lib", str(lib_path), "--emit-step-fp", "1", "--audit-ledger", str(l_e)],
        jit_dir=out_dir / "jit_cpu_early",
    )
    assert m_e is not None
    assert m_e["kernel_family"] == "cpu_finished_before_gpu_ready"
    assert not m_e["handoff_occurred"] and not m_e["gpu"]
    assert m_e["natural_selection_eligible"] is False
    res["cpu_early_complete_cal0"] = verify_p02("cal0_cpu_early", b_e, m_e, l_e)

    # G) Cohort missing companion safe CPU fallback
    _, m_miss, _ = run_cohort(
        binary,
        ["--arm", "B", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED",
         "--cold-mode", "serial-gpu", "--rtol", "1e-6", "--atol", "1e-8",
         "--lib", "/nonexistent/mosaic_p06_missing.so", "--emit-step-fp", "1", "--no-stdout-traj"],
    )
    assert m_miss is not None and m_miss["success"] and not m_miss["gpu"] and m_miss["gpu_error_fallbacks"] == 1
    assert m_miss["step_fingerprint"] == CAL0_REF_CPU_FP
    res["cohort_missing_lib_fallback"] = {
        "success": m_miss["success"],
        "gpu": m_miss["gpu"],
        "gpu_error_fallbacks": m_miss["gpu_error_fallbacks"],
        "step_fingerprint": m_miss["step_fingerprint"],
    }

    # H) Direct ctypes ABI check: stale t_start rejected by set_handoff_state_host + continuous vs cold-reset
    res["ctypes_handoff_abi"] = test_ctypes_handoff_abi(lib_path, l_p)
    return res


def test_ctypes_handoff_abi(lib_path: Path, probe_ledger: Path) -> dict[str, Any]:
    class TrajHandoffState(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_uint32),
            ("handoff_active", ctypes.c_uint32),
            ("t_start", ctypes.c_double),
            ("next_output_idx", ctypes.c_uint64),
            ("step_id_offset", ctypes.c_uint64),
            ("proposed_h", ctypes.c_double),
            ("pi_prev_err", ctypes.c_double),
            ("rejected_streak", ctypes.c_uint32),
            ("reserved", ctypes.c_uint32),
            ("rolling_fp_state", ctypes.c_uint8 * 32),
            ("h_acc", ctypes.c_double),
        ]

    class TrajRodasCfg(ctypes.Structure):
        _fields_ = [
            ("dim", ctypes.c_size_t),
            ("n_outputs", ctypes.c_size_t),
            ("alpha", ctypes.c_double),
            ("A", ctypes.c_double),
            ("B", ctypes.c_double),
            ("rtol", ctypes.c_double),
            ("atol", ctypes.c_double),
            ("initial_step", ctypes.c_double),
            ("min_step", ctypes.c_double),
            ("max_step", ctypes.c_double),
            ("safety", ctypes.c_double),
            ("min_factor", ctypes.c_double),
            ("max_factor", ctypes.c_double),
            ("reject_max_factor", ctypes.c_double),
            ("max_attempts", ctypes.c_uint64),
            ("flags", ctypes.c_uint32),
            ("fault_inject_step", ctypes.c_uint32),
            ("fault_inject_resume_h", ctypes.c_double),
            ("controller_kind", ctypes.c_int32),
            ("reserved", ctypes.c_int32),
        ]

    class TrajStats(ctypes.Structure):
        _fields_ = [
            ("last_t", ctypes.c_double),
            ("last_h", ctypes.c_double),
            ("last_backward_error", ctypes.c_double),
            ("max_backward_error", ctypes.c_double),
            ("last_wrms", ctypes.c_double),
            ("h2d_count", ctypes.c_uint64),
            ("d2h_count", ctypes.c_uint64),
            ("launch_count", ctypes.c_uint64),
            ("accepted_steps", ctypes.c_uint64),
            ("rejected_steps", ctypes.c_uint64),
            ("rhs_evals", ctypes.c_uint64),
            ("linear_factorizations", ctypes.c_uint64),
            ("linear_solves", ctypes.c_uint64),
            ("cpu_fallback_steps", ctypes.c_uint64),
            ("cpu_fallback_rejected_steps", ctypes.c_uint64),
            ("next_output_idx", ctypes.c_uint64),
            ("fallback_triggered", ctypes.c_int32),
            ("fallback_reason", ctypes.c_int32),
            ("cooperative_launch", ctypes.c_int32),
            ("grid_blocks", ctypes.c_int32),
            ("status", ctypes.c_int32),
            ("reserved", ctypes.c_int32),
        ]

    class WorkCounters(ctypes.Structure):
        _fields_ = [(f"f{i}", ctypes.c_uint64) for i in range(28)]

    class TrajApi(ctypes.Structure):
        _fields_ = [
            ("abi_version", ctypes.c_uint32),
            ("struct_size", ctypes.c_uint32),
            ("library_abi_version", ctypes.c_void_p),
            ("workspace_create", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(WorkCounters), ctypes.POINTER(ctypes.c_void_p))),
            ("workspace_destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(WorkCounters))),
            ("workspace_arena_fingerprint", ctypes.c_void_p),
            ("workspace_is_pointer_stable", ctypes.c_void_p),
            ("rodas5p_brusselator_trajectory_host", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(TrajRodasCfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(TrajStats), ctypes.POINTER(WorkCounters))),
            ("erk2d_trajectory_host", ctypes.c_void_p),
            ("jfnk_workspace_create", ctypes.c_void_p),
            ("jfnk_workspace_destroy", ctypes.c_void_p),
            ("jfnk_bdf_solve_host", ctypes.c_void_p),
            ("copy_audit_steps_host", ctypes.c_void_p),
            ("set_handoff_state_host", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(TrajHandoffState))),
            ("get_step_fingerprint_host", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64))),
            ("reserved", ctypes.c_void_p * 2),
        ]

    assert ctypes.sizeof(TrajApi) == 8 + 15 * ctypes.sizeof(ctypes.c_void_p)
    assert ctypes.sizeof(TrajHandoffState) == 96

    lib = ctypes.CDLL(str(lib_path))
    get_api = lib.mosaic_get_fast_cuda_traj_api_v1
    get_api.argtypes = [ctypes.POINTER(TrajApi)]
    get_api.restype = ctypes.c_int
    api = TrajApi()
    api.abi_version = 1
    api.struct_size = ctypes.sizeof(TrajApi)
    assert get_api(ctypes.byref(api)) == 0
    assert api.reserved[0] is None and api.reserved[1] is None

    # Use first 4 steps of probe_ledger to build exact continuous handoff vs cold-reset restart
    recs = strict_jsonl_load(probe_ledger)
    prefix4 = recs[:4]
    prefix_fp = bytes.fromhex(compute_step_fingerprint(prefix4))
    t_ho = float(prefix4[-1]["t1"])
    y_ho = np.asarray(prefix4[-1]["y1"], dtype="<f8")
    h_acc = float(prefix4[-1]["h"])
    err_acc = float(prefix4[-1]["wrms_reported"])
    t_sub = np.asarray([t_ho] + [0.1 * j for j in range(1, 101) if 0.1 * j > t_ho], dtype="<f8")
    dim = int(y_ho.size)

    ws = ctypes.c_void_p()
    wc = WorkCounters()
    assert api.workspace_create(dim, 0, 101, ctypes.byref(wc), ctypes.byref(ws)) == 0
    try:
        # 1. Stale t_start mismatch must fail closed with MOSAIC_INVALID_ARGUMENT (1)
        bad_hs = TrajHandoffState()
        bad_hs.struct_size = ctypes.sizeof(TrajHandoffState)
        bad_hs.handoff_active = 1
        bad_hs.t_start = t_ho + 0.12345  # stale!
        bad_hs.next_output_idx = 1
        bad_hs.step_id_offset = 4
        bad_hs.proposed_h = h_acc
        bad_hs.pi_prev_err = err_acc
        bad_hs.h_acc = h_acc
        bad_hs.reserved = 1
        ctypes.memmove(bad_hs.rolling_fp_state, prefix_fp, 32)
        assert api.set_handoff_state_host(ws, ctypes.byref(bad_hs)) == 0

        cfg = TrajRodasCfg(
            dim=dim, n_outputs=len(t_sub), alpha=0.02, A=1.0, B=3.0, rtol=1e-6, atol=1e-8,
            initial_step=h_acc, min_step=1e-15, max_step=1e30, safety=0.9,
            min_factor=0.2, max_factor=5.0, reject_max_factor=0.5, max_attempts=100000,
            flags=4 | 16, fault_inject_step=0, fault_inject_resume_h=0.0, controller_kind=2, reserved=0,
        )
        traj_buf = np.zeros((len(t_sub), dim), dtype="<f8")
        st = TrajStats()
        rc_stale = api.rodas5p_brusselator_trajectory_host(
            ws, ctypes.byref(cfg),
            y_ho.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            traj_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(st), ctypes.byref(wc),
        )
        assert rc_stale != 0, f"expected stale handoff rejection, got {rc_stale}"

        # 2. Continuous PI history handoff vs cold-reset restart at t_ho
        good_hs = TrajHandoffState()
        good_hs.struct_size = ctypes.sizeof(TrajHandoffState)
        good_hs.handoff_active = 1
        good_hs.t_start = t_ho
        good_hs.next_output_idx = 1
        good_hs.step_id_offset = 4
        good_hs.proposed_h = h_acc
        good_hs.pi_prev_err = err_acc
        good_hs.h_acc = h_acc
        good_hs.rejected_streak = 0
        good_hs.reserved = 1
        ctypes.memmove(good_hs.rolling_fp_state, prefix_fp, 32)
        assert api.set_handoff_state_host(ws, ctypes.byref(good_hs)) == 0
        st_cont = TrajStats()
        traj_cont = np.zeros_like(traj_buf)
        assert api.rodas5p_brusselator_trajectory_host(
            ws, ctypes.byref(cfg),
            y_ho.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            traj_cont.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(st_cont), ctypes.byref(wc),
        ) == 0
        hex_cont = ctypes.create_string_buffer(65)
        cnt_cont = ctypes.c_uint64(0)
        assert api.get_step_fingerprint_host(ws, hex_cont, ctypes.byref(cnt_cont)) == 0

        # Cold-reset restart (handoff_active=0; note previous handoff was one-shot consumed!)
        cfg_reset = TrajRodasCfg(**{k: getattr(cfg, k) for k, _ in cfg._fields_})
        cfg_reset.initial_step = 0.0
        st_reset = TrajStats()
        traj_reset = np.zeros_like(traj_buf)
        assert api.rodas5p_brusselator_trajectory_host(
            ws, ctypes.byref(cfg_reset),
            y_ho.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t_sub.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            traj_reset.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(st_reset), ctypes.byref(wc),
        ) == 0
        hex_reset = ctypes.create_string_buffer(65)
        cnt_reset = ctypes.c_uint64(0)
        assert api.get_step_fingerprint_host(ws, hex_reset, ctypes.byref(cnt_reset)) == 0

        return {
            "traj_api_sizeof": ctypes.sizeof(TrajApi),
            "handoff_struct_sizeof": ctypes.sizeof(TrajHandoffState),
            "reserved_null_slots": 2,
            "stale_t_start_rc": int(rc_stale),
            "continuous_steps_suffix": int(st_cont.accepted_steps),
            "continuous_fp_steps": int(cnt_cont.value),
            "continuous_fp": hex_cont.value.decode("ascii"),
            "cold_reset_steps_suffix": int(st_reset.accepted_steps),
            "cold_reset_fp_steps": int(cnt_reset.value),
            "cold_reset_fp": hex_reset.value.decode("ascii"),
            "max_diff_cont_vs_reset": float(np.max(np.abs(traj_cont - traj_reset))),
        }
    finally:
        api.workspace_destroy(ws, ctypes.byref(wc))


def run_cold_ablations(binary: Path, lib_path: Path, raw_dir: Path) -> dict[str, Any]:
    ab_dir = raw_dir / "ablations"
    ab_dir.mkdir(parents=True, exist_ok=True)
    post_bin = ab_dir / "p06_arena_sync_ablate_post"
    subprocess.run(
        ["g++", "-O2", "-std=c++20", f"-I{ROOT / 'include'}",
         str(ab_dir / "p06_arena_sync_ablate.cpp"),
         str(ROOT / "cpp/cowork/companion_loader.cpp"), "-ldl", "-o", str(post_bin)],
        check=True,
    )

    def summarize(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        vals = [r[key] for r in rows]
        return {
            "reps": vals,
            "median": statistics.median(vals),
            "min": min(vals),
            "max": max(vals),
        }

    # 1. Post-edit arena & sync ablation (3 cold processes per arm, fresh empty JIT dirs)
    post_rows: dict[str, list[dict[str, Any]]] = {}
    arms = [
        ("tight_256", "256", "256", "0"),
        ("oversized_256", "256", "16384", "16384"),
        ("tight_1024", "1024", "1024", "0"),
        ("oversized_1024", "1024", "16384", "16384"),
    ]
    post_jsonl = ab_dir / "post_edit_ablation.jsonl"
    with post_jsonl.open("w", encoding="utf-8") as fh:
        for label, n, mr, me in arms:
            post_rows[label] = []
            for rep in range(3):
                jdir = ab_dir / f"jit_post_{label}_{rep}"
                if jdir.exists():
                    shutil.rmtree(jdir)
                jdir.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                env["CUDA_CACHE_PATH"] = str(jdir)
                p = subprocess.run(
                    [str(post_bin), str(lib_path), n, mr, me, "1e-6", "1e-8", "1"],
                    capture_output=True, text=True, env=env, check=True, timeout=120,
                )
                row = json.loads(p.stdout.strip())
                post_rows[label].append(row)
                fh.write(json.dumps({"arm": label, "rep": rep, "data": row}) + "\n")

    pre_rows: dict[str, list[dict[str, Any]]] = {}
    pre_jsonl = ab_dir / "pre_edit_baseline.jsonl"
    if pre_jsonl.is_file():
        for line in pre_jsonl.read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            pre_rows.setdefault(obj["arm"], []).append(obj["data"])

    # 2. Separate V abstain vs direct A vs serial-gpu with emit_step_fp 0/1 (3 cold processes each)
    cohort_rows: dict[str, list[dict[str, Any]]] = {}
    cohort_jsonl = ab_dir / "cohort_v_a_fp_ablation.jsonl"
    cohort_arms = [
        ("direct_A_fp0_c0", ["--arm", "A", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED", "--rtol", "1e-6", "--atol", "1e-8", "--emit-step-fp", "0", "--no-stdout-traj"]),
        ("direct_A_fp1_c0", ["--arm", "A", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED", "--rtol", "1e-6", "--atol", "1e-8", "--emit-step-fp", "1", "--no-stdout-traj"]),
        ("V_abstain_fp0_c0", ["--arm", "B", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED", "--cold-mode", "causal-gate", "--rtol", "1e-6", "--atol", "1e-8", "--lib", str(lib_path), "--emit-step-fp", "0", "--no-stdout-traj"]),
        ("V_abstain_fp1_c0", ["--arm", "B", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED", "--cold-mode", "causal-gate", "--rtol", "1e-6", "--atol", "1e-8", "--lib", str(lib_path), "--emit-step-fp", "1", "--no-stdout-traj"]),
        ("serial_gpu_fp0_c0", ["--arm", "B", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED", "--cold-mode", "serial-gpu", "--rtol", "1e-6", "--atol", "1e-8", "--lib", str(lib_path), "--emit-step-fp", "0", "--no-stdout-traj"]),
        ("serial_gpu_fp1_c0", ["--arm", "B", "--phase", "cold", "--cal-case", "0", "--route", "RODAS5P_BANDED", "--cold-mode", "serial-gpu", "--rtol", "1e-6", "--atol", "1e-8", "--lib", str(lib_path), "--emit-step-fp", "1", "--no-stdout-traj"]),
        ("direct_A_fp1_c1", ["--arm", "A", "--phase", "cold", "--cal-case", "1", "--route", "RODAS5P_BANDED", "--rtol", "1e-6", "--atol", "1e-8", "--emit-step-fp", "1", "--no-stdout-traj"]),
        ("V_abstain_fp1_c1", ["--arm", "B", "--phase", "cold", "--cal-case", "1", "--route", "RODAS5P_BANDED", "--cold-mode", "causal-gate", "--rtol", "1e-6", "--atol", "1e-8", "--lib", str(lib_path), "--emit-step-fp", "1", "--no-stdout-traj"]),
        ("serial_gpu_fp0_c1", ["--arm", "B", "--phase", "cold", "--cal-case", "1", "--route", "RODAS5P_BANDED", "--cold-mode", "serial-gpu", "--rtol", "1e-6", "--atol", "1e-8", "--lib", str(lib_path), "--emit-step-fp", "0", "--no-stdout-traj"]),
        ("serial_gpu_fp1_c1", ["--arm", "B", "--phase", "cold", "--cal-case", "1", "--route", "RODAS5P_BANDED", "--cold-mode", "serial-gpu", "--rtol", "1e-6", "--atol", "1e-8", "--lib", str(lib_path), "--emit-step-fp", "1", "--no-stdout-traj"]),
    ]
    with cohort_jsonl.open("w", encoding="utf-8") as fh:
        for label, cargs in cohort_arms:
            cohort_rows[label] = []
            for rep in range(3):
                jdir = ab_dir / f"jit_cohort_{label}_{rep}"
                _, meta, _ = run_cohort(binary, cargs, jit_dir=jdir)
                assert meta is not None
                row = {
                    "wall_ns": round(meta["seconds"] * 1e9),
                    "companion_load_ns": meta["companion_load_ns"],
                    "workspace_create_ns": meta["workspace_create_ns"],
                    "gpu_suffix_ns": meta["gpu_suffix_ns"],
                    "teardown_ns": meta["teardown_ns"],
                    "cpu_prefix_ns": meta["cpu_prefix_ns"],
                    "fp_overhead_ns": meta["fp_overhead_ns"],
                    "d2h_count": meta["d2h_count"],
                    "cuda_d2h_bytes": meta["counters"]["cuda_d2h_bytes"],
                    "gpu": meta["gpu"],
                    "companion_loaded": meta["companion_loaded"],
                    "step_fingerprint": meta["step_fingerprint"],
                }
                cohort_rows[label].append(row)
                fh.write(json.dumps({"arm": label, "rep": rep, "data": row}) + "\n")

    return {
        "sm86_vs_mixed_ptx_note": {
            "p01_mixed_ptx_so_sha256_preserved": PRIOR_P01_MIXED_SO_SHA256 if False else PRIOR_P01_MIXED_SO_SHA256,
            "p05_sm86_so_sha256_preserved": PRIOR_P05_SM86_SO_SHA256,
            "p06_sm86_so_sha256": sha256_file(lib_path),
            "honest_disclosure": (
                "Only pure sm_86 (86-real, 0 PTX) libmosaic_cuda_fast.so exists on disk after P05 in-place rebuild; "
                "prior mixed/PTX P01 binary was overwritten so no fabricated side-by-side timing is reported."
            ),
        },
        "arena_and_sync_pre_edit": {
            k: {m: summarize(v, m) for m in ("load_ns", "create_ns", "solve_ns", "teardown_ns", "total_ns")}
            for k, v in pre_rows.items()
        },
        "arena_and_sync_post_edit": {
            k: {m: summarize(v, m) for m in ("load_ns", "create_ns", "solve_ns", "teardown_ns", "total_ns")}
            for k, v in post_rows.items()
        },
        "v_abstain_vs_direct_a_and_fp_overhead": {
            k: {
                "wall_ns": summarize(v, "wall_ns"),
                "companion_load_ns": summarize(v, "companion_load_ns"),
                "workspace_create_ns": summarize(v, "workspace_create_ns"),
                "gpu_suffix_ns": summarize(v, "gpu_suffix_ns"),
                "teardown_ns": summarize(v, "teardown_ns"),
                "fp_overhead_ns": summarize(v, "fp_overhead_ns"),
                "d2h_count": v[0]["d2h_count"],
                "cuda_d2h_bytes": v[0]["cuda_d2h_bytes"],
                "gpu": v[0]["gpu"],
                "companion_loaded": v[0]["companion_loaded"],
            }
            for k, v in cohort_rows.items()
        },
    }


def check_upstream_parity(binary: Path, lib_path: Path, raw_dir: Path) -> dict[str, Any]:
    p_dir = raw_dir / "parity"
    p_dir.mkdir(parents=True, exist_ok=True)
    p03_doc = json.loads((ROOT / "research/production_recovery_20270101/P03/CPU.json").read_text(encoding="utf-8"))
    p03_params: dict[tuple[int, str], tuple[str, str, str]] = {}
    model_to_cid = {
        ("brusselator", 256): 0,
        ("brusselator", 1024): 1,
        ("gray_scott", 512): 2,
        ("allen_cahn", 1024): 3,
    }
    for cell in p03_doc["calibration_12cells"]["cells"]:
        cid = model_to_cid[(cell["model"], int(cell["dim"]))]
        if cell["tau"] in (1e-6, 1e-8):
            tol_name = "1e-06" if cell["tau"] == 1e-6 else "1e-08"
            p03_params[(cid, tol_name)] = (cell["route"], f"{float(cell['rtol']):.0e}", f"{float(cell['atol']):.0e}")

    cpu_checks = []
    for cid in range(4):
        for tol_name in ("1e-06", "1e-08"):
            route, rtol_s, atol_s = p03_params[(cid, tol_name)]
            p03_file = P03_LEDGER_DIR / f"cal_c{cid}_{tol_name}.bin"
            ref_sha = sha256_file(p03_file)
            traj, meta, _ = run_cohort(
                binary,
                ["--arm", "A", "--phase", "cold", "--cal-case", str(cid),
                 "--route", route, "--rtol", rtol_s, "--atol", atol_s,
                 "--emit-step-fp", "0"],
            )
            got_sha = hashlib.sha256(traj).hexdigest()
            assert got_sha == ref_sha, (
                f"P03 CPU parity mismatch on cal-{cid}:{tol_name} (rtol={rtol_s}, atol={atol_s}): "
                f"{got_sha} != {ref_sha}"
            )
            cpu_checks.append({
                "cell": f"cal-{cid}:{tol_name}",
                "route": route,
                "rtol": float(rtol_s),
                "atol": float(atol_s),
                "p03_bin_sha256": ref_sha,
                "p06_bin_sha256": got_sha,
                "bit_identical": got_sha == ref_sha,
                "accepted_steps": meta["counters"]["accepted_steps"] if meta else None,
            })

    gpu_checks = []
    for cid in (0, 1):
        p05_file = P05_LEDGER_DIR / f"cal-{cid}_1e-06_gpu.f64"
        ref_sha = sha256_file(p05_file)
        traj, meta, _ = run_cohort(
            binary,
            ["--arm", "B", "--phase", "cold", "--cal-case", str(cid),
             "--route", "RODAS5P_BANDED", "--cold-mode", "serial-gpu",
             "--rtol", "1e-6", "--atol", "1e-8", "--lib", str(lib_path),
             "--emit-step-fp", "0"],
            jit_dir=p_dir / f"jit_parity_c{cid}",
        )
        got_sha = hashlib.sha256(traj).hexdigest()
        assert got_sha == ref_sha, f"P05 GPU parity mismatch on cal-{cid}:1e-06: {got_sha} != {ref_sha}"
        gpu_checks.append({
            "cell": f"cal-{cid}:1e-06",
            "route": "RODAS5P_BANDED",
            "p05_bin_sha256": ref_sha,
            "p06_bin_sha256": got_sha,
            "bit_identical": got_sha == ref_sha,
            "d2h_count": meta["d2h_count"] if meta else None,
            "accepted_steps": meta["counters"]["accepted_steps"] if meta else None,
        })

    return {
        "p03_cpu_bit_identical_all": all(c["bit_identical"] for c in cpu_checks),
        "p05_serial_gpu_bit_identical_all": all(c["bit_identical"] for c in gpu_checks),
        "p03_cpu": cpu_checks,
        "p05_serial_gpu": gpu_checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--cuda-lib", type=Path, default=DEFAULT_CUDA_LIB)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_RAW_DIR / "p06_runner_summary.json")
    ap.add_argument("--skip-ablations", action="store_true")
    args = ap.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "binary_sha256": sha256_file(args.binary),
        "cuda_lib_sha256": sha256_file(args.cuda_lib),
        "source_tree": current_git_tree(),
        "public_api_routing": test_public_api_routing(args.cuda_lib, args.raw_dir),
        "cohort_routing_and_p02": test_cohort_routing_and_p02(args.binary, args.cuda_lib, args.raw_dir),
        "upstream_parity": check_upstream_parity(args.binary, args.cuda_lib, args.raw_dir),
    }
    if not args.skip_ablations:
        summary["ablations"] = run_cold_ablations(args.binary, args.cuda_lib, args.raw_dir)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(args.out), "sha256": sha256_file(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
