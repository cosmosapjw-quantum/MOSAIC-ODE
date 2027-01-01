"""P05 CUDA numerics & multi-CTA pivoted Schur verification runner.

Executes strictly one GPU process at a time and stores raw logs/ledgers on HDD:
  1. Standalone 3-candidate equal-W CUDA comparison (weaveode_recovery_pivoted_schur)
     + independent CPU SciPy global pivoted banded LU & recovery_schur.py cross-check.
  2. Sequential compute-sanitizer sweeps (memcheck, racecheck, synccheck, initcheck)
     on weaveode_recovery_pivoted_schur and rebuilt core CUDA PDE/trajectory tests.
  3. 12/12 calibration device cells (cal-0..cal-3 x {1e-4, 1e-6, 1e-8}) on
     build-cuda-verify/mosaic_cohort_cowork_v10p against build-verify/references-v10r-cal
     with Criterion E matching, benchmarks.step_oracle replay, and read-only P02
     tools.replay_recovery_evidence verification (including 101-output reconstruction).

Never touches confirmation grids (build-verify/references) and never substitutes
diagnostic 2048/4096 linear-solve timings for the 12 calibration cells.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg.lapack import dgbtrf, dgbtrs

from benchmarks import recovery_schur as rschur
from benchmarks import step_oracle as so
from benchmarks.qualification import errors, matching
from benchmarks.run_v10q_campaign import _oracle_callables
from tools import replay_recovery_evidence as p02

ROOT = Path(__file__).resolve().parents[1]
BUILD_CUDA = ROOT / "build-cuda-verify"
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
DEFAULT_RAW_DIR = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P05")

CAL_CELLS = [
    ("cal-0:1e-04", 0, 256, 1e-4, "RODAS5P_BANDED", 1e-4, 1e-6),
    ("cal-0:1e-06", 0, 256, 1e-6, "RODAS5P_BANDED", 1e-6, 1e-8),
    ("cal-0:1e-08", 0, 256, 1e-8, "RODAS5P_BANDED", 1e-9, 1e-11),
    ("cal-1:1e-04", 1, 1024, 1e-4, "RODAS5P_BANDED", 1e-4, 1e-6),
    ("cal-1:1e-06", 1, 1024, 1e-6, "RODAS5P_BANDED", 1e-6, 1e-8),
    ("cal-1:1e-08", 1, 1024, 1e-8, "RODAS5P_BANDED", 1e-9, 1e-11),
    ("cal-2:1e-04", 2, 512, 1e-4, "DOPRI5_DENSE", 1e-4, 1e-6),
    ("cal-2:1e-06", 2, 512, 1e-6, "TSIT5_DENSE", 1e-7, 1e-9),
    ("cal-2:1e-08", 2, 512, 1e-8, "DOPRI5_DENSE", 1e-8, 1e-10),
    ("cal-3:1e-04", 3, 1024, 1e-4, "TSIT5_DENSE", 1e-5, 1e-7),
    ("cal-3:1e-06", 3, 1024, 1e-6, "DOPRI5_DENSE", 1e-6, 1e-8),
    ("cal-3:1e-08", 3, 1024, 1e-8, "DOPRI5_DENSE", 1e-8, 1e-10),
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = "/usr/local/cuda-13.5/bin:" + env.get("PATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def _cross_check_cpu_schur() -> dict[str, Any]:
    """Cross-check benchmarks/recovery_schur.py vs SciPy dgbtrf/dgbtrs."""
    results = []
    for nb in (31, 32, 33, 127, 128, 129):
        dim = 2 * nb
        x = np.arange(1, nb + 1, dtype=np.float64) / (nb + 1)
        y = np.column_stack([1.0 + np.sin(2.0 * math.pi * x + 0.15), 3.0 + 0.25 * np.cos(4.0 * math.pi * x + 0.105)]).ravel()
        _, _, ab = so.brusselator_1d_jac_ab(y, 1.0 / (0.21193756319429014 * 1e-3))
        b = so.brusselator_1d_rhs(0.0, y)
        parts = 2 if nb <= 64 else 4
        cuts = sorted({max(0, min(nb - 1, (c * nb) // parts)) for c in range(1, parts)})
        op = rschur.Schur(ab, cuts)
        xs = op.solve(b)
        eta = rschur.backward_error(ab, b, xs)
        tmp = np.zeros((7, dim), order="F")
        tmp[2:] = ab
        lu, piv, info = dgbtrf(tmp, 2, 2, overwrite_ab=1)
        assert info == 0
        xref, info2 = dgbtrs(lu, 2, 2, b, piv)
        assert info2 == 0
        delta = float(np.max(np.abs(xs - xref)))
        assert (not op.fallback) and eta <= 1e-11 and delta <= 1e-11
        results.append({"nb": nb, "cuts": cuts, "fallback": bool(op.fallback), "eta_inf": eta, "delta_vs_dgbtrs": delta})

    r6_results = []
    for label, t in (("0", 0.0), ("+2^-40", 2.0**-40), ("-2^-40", -(2.0**-40))):
        D = np.array([[1.0, -1.0], [3.0, 4.0]])
        A = np.array([[-0.5 - 2.0 * t, -1.0], [4.5 + 2.0 * t, 4.0]])
        W = np.zeros((8, 8))
        for i, blk in enumerate((D, A, A, D)):
            W[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = blk
        for i in range(3):
            W[2 * i : 2 * i + 2, 2 * i + 2 : 2 * i + 4] = -np.eye(2)
            W[2 * i + 2 : 2 * i + 4, 2 * i : 2 * i + 2] = -np.eye(2)
        ab = np.zeros((5, 8))
        for r in range(8):
            for c in range(max(0, r - 2), min(8, r + 3)):
                ab[2 + r - c, c] = W[r, c]
        b = np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0])
        op = rschur.Schur(ab, [0, 3])
        xs = op.solve(b)
        eta = rschur.backward_error(ab, b, xs)
        assert op.fallback is True and eta <= 1e-11
        r6_results.append({"t": label, "fallback": True, "cpu_global_eta_inf": eta})
    return {"aligned_and_unaligned": results, "r6_counterexample": r6_results, "all_passed": True}


def _run_3cand(raw_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    out_json = raw_dir / "schur_3cand.json"
    exe = BUILD_CUDA / "weaveode_recovery_pivoted_schur"
    proc = subprocess.run(
        [str(exe), "--json-out", str(out_json)],
        env=env, capture_output=True, text=True, timeout=180, check=False,
    )
    (raw_dir / "schur_3cand.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"weaveode_recovery_pivoted_schur failed rc={proc.returncode}:\n{proc.stderr}\n{proc.stdout}")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["undetected_errors"] == 0
    assert all(data["negative_checks"].values())
    return {
        "binary_sha256": _sha256_file(exe),
        "raw_json": str(out_json),
        "raw_json_sha256": _sha256_file(out_json),
        "log_sha256": _sha256_file(raw_dir / "schur_3cand.log"),
        "stdout": proc.stdout.strip(),
        "data": data,
    }


def _run_sanitizers(raw_dir: Path, env: dict[str, str], cuda_lib: Path) -> list[dict[str, Any]]:
    san_dir = raw_dir / "sanitizer"
    san_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("memcheck", "weaveode_recovery_pivoted_schur", ["--sanitizer"], False, 300),
        ("racecheck", "weaveode_recovery_pivoted_schur", ["--sanitizer"], False, 300),
        ("synccheck", "weaveode_recovery_pivoted_schur", ["--sanitizer"], False, 300),
        ("initcheck", "weaveode_recovery_pivoted_schur", ["--sanitizer"], False, 300),
        ("memcheck", "weaveode_full_dim_pde_kernels", [], True, 300),
        ("initcheck", "weaveode_full_dim_pde_kernels", [], True, 300),
        ("synccheck", "weaveode_full_dim_pde_kernels", [], True, 300),
        ("racecheck", "weaveode_full_dim_pde_kernels", [], True, 600),
        ("memcheck", "weaveode_device_trajectory_kernels", ["--sanitizer"], True, 300),
        ("initcheck", "weaveode_device_trajectory_kernels", ["--sanitizer"], True, 300),
        ("synccheck", "weaveode_device_trajectory_kernels", ["--sanitizer"], True, 300),
        ("racecheck", "weaveode_device_trajectory_kernels", ["--sanitizer"], True, 1800),
    ]
    out: list[dict[str, Any]] = []
    for tool, target, args, needs_lib, tout in jobs:
        log_path = san_dir / f"{tool}_{target}.log"
        jenv = dict(env)
        if needs_lib:
            jenv["MOSAIC_CUDA_FAST_LIB"] = str(cuda_lib)
        cmd = ["compute-sanitizer", "--tool", tool, "--error-exitcode", "99", str(BUILD_CUDA / target), *args]
        t0 = time.monotonic()
        proc = subprocess.run(cmd, env=jenv, capture_output=True, text=True, timeout=tout, check=False)
        elapsed_s = round(time.monotonic() - t0, 3)
        text = proc.stdout + proc.stderr
        log_path.write_text(text, encoding="utf-8")
        summary_lines = [l.strip() for l in text.splitlines() if "SUMMARY:" in l]
        summary = summary_lines[-1] if summary_lines else ""
        passed = (
            proc.returncode == 0
            and (
                "ERROR SUMMARY: 0 errors" in summary
                or "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" in summary
            )
        )
        out.append({
            "tool": tool,
            "target": target,
            "args": args,
            "rc": proc.returncode,
            "elapsed_s": elapsed_s,
            "summary_line": summary,
            "passed": passed,
            "log": str(log_path),
            "log_sha256": _sha256_file(log_path),
        })
        if not passed:
            raise RuntimeError(f"compute-sanitizer {tool} {target} FAILED rc={proc.returncode}: {summary}\nSee {log_path}")
    return out


def _run_cal_12(raw_dir: Path, env: dict[str, str], source_tree: str) -> dict[str, Any]:
    cohort = BUILD_CUDA / "mosaic_cohort_cowork_v10p"
    cuda_lib = BUILD_CUDA / "libmosaic_cuda_fast.so"
    cohort_sha = _sha256_file(cohort)
    lib_sha = _sha256_file(cuda_lib)
    led_dir = raw_dir / "cal12_ledgers"
    led_dir.mkdir(parents=True, exist_ok=True)

    # Confirm 8 calibration references match expected files and verify device identity.
    ref_shas = {p.name: _sha256_file(p) for p in sorted(CAL_REF_DIR.glob("*.npy"))}
    assert len(ref_shas) == 8

    cells_out: list[dict[str, Any]] = []
    total_gpu_steps = 0
    total_false_acc = 0
    total_p02_outputs = 0
    passed_cells = 0

    for cell_id, case_id, dim, tau, route, rtol, atol in CAL_CELLS:
        radau_path = CAL_REF_DIR / f"cal-{case_id}-Radau.npy"
        bdf_path = CAL_REF_DIR / f"cal-{case_id}-BDF.npy"
        radau = np.load(radau_path)
        bdf = np.load(bdf_path)
        ref_l2_d, ref_wrms_d = errors(bdf, radau)
        d_pair = (ref_l2_d, ref_wrms_d)

        # Arm A (CPU)
        cmd_a = [
            str(cohort), "--arm", "A", "--phase", "cold",
            "--cal-case", str(case_id), "--route", route,
            "--rtol", repr(rtol), "--atol", repr(atol),
        ]
        pa = subprocess.run(cmd_a, env=env, capture_output=True, timeout=120, check=False)
        if pa.returncode != 0:
            raise RuntimeError(f"{cell_id} arm A failed rc={pa.returncode}: {pa.stderr.decode(errors='replace')}")
        meta_a = json.loads(pa.stderr.decode("utf-8").strip().splitlines()[-1])
        traj_a = np.frombuffer(pa.stdout, dtype=np.float64).reshape(101, dim)
        ea_l2, ea_wrms = errors(traj_a, radau)

        # Arm B (GPU serial-gpu with full audit ledger)
        safe = cell_id.replace(":", "_")
        ledger_path = led_dir / f"{safe}_gpu.jsonl"
        out_bin = led_dir / f"{safe}_gpu.f64"
        cmd_b = [
            str(cohort), "--arm", "B", "--phase", "cold", "--cold-mode", "serial-gpu",
            "--cal-case", str(case_id), "--route", route,
            "--rtol", repr(rtol), "--atol", repr(atol),
            "--lib", str(cuda_lib), "--audit-ledger", str(ledger_path),
        ]
        pb = subprocess.run(cmd_b, env=env, capture_output=True, timeout=120, check=False)
        if pb.returncode != 0:
            raise RuntimeError(f"{cell_id} arm B failed rc={pb.returncode}: {pb.stderr.decode(errors='replace')}")
        meta_b = json.loads(pb.stderr.decode("utf-8").strip().splitlines()[-1])
        out_bin.write_bytes(pb.stdout)
        traj_b = np.frombuffer(pb.stdout, dtype=np.float64).reshape(101, dim)
        eb_l2, eb_wrms = errors(traj_b, radau)

        match_l2 = matching(tau, ea_l2, eb_l2, ref_l2_d)
        match_wrms = matching(tau, ea_wrms, eb_wrms, ref_wrms_d)

        # Independent step_oracle replay on GPU step ledger (write_minimal_step omits per-step derivative_policy, matching S05/S06).
        rhs, rodas_w = _oracle_callables(case_id, True)
        records = so.load_step_ledger(ledger_path)
        expected_acc = int(meta_b["counters"]["accepted_steps"])
        oracle_rep = so.replay_step_ledger(
            records,
            rhs=rhs,
            expected_accept_count=expected_acc,
            rodas_W_banded=rodas_w if case_id < 2 else None,
            traj_sha256=meta_b["traj_sha256"],
            expected_rtol=rtol,
            expected_atol=atol,
            bwd_tol=1e-11,
        )

        # Independent P02 read-only replay & 101-output reconstruction.
        # Note: ERK2D (case_id >= 2) write_minimal_step omits dense stage coefficients, so P02
        # honestly flags missing_dense_coefficients; stiff clipped RODAS5P reconstructs 101/101.
        t_end = 100.0 if case_id == 2 else 10.0
        t_eval = np.linspace(0.0, t_end, 101)
        p02_meta = {
            "source_tree": source_tree,
            "binary_sha256": cohort_sha,
            "traj_sha256": meta_b["traj_sha256"],
            "reference_sha256": {
                radau_path.name: ref_shas[radau_path.name],
                bdf_path.name: ref_shas[bdf_path.name],
            },
            "derivative_policy": "PROVIDED_ONLY",
            "t_end": t_end,
            "gpu": bool(meta_b["gpu"]),
            "companion_loaded": bool(meta_b["companion_loaded"]),
            "launch_count": int(meta_b["launch_count"]),
            "fallback_count": int(meta_b["fallback_triggered"]),
            "cpu_fallback": int(meta_b["cpu_fallback_steps"]) > 0,
            "cpu_fallback_steps": int(meta_b["cpu_fallback_steps"]),
            "counters": meta_b["counters"],
            "expected_accept_count": expected_acc,
        }
        p02_rep = p02.verify_ledger_and_outputs(
            ledger_path,
            out_bin,
            {radau_path.name: radau_path, bdf_path.name: bdf_path},
            p02_meta,
            expected_source_tree=source_tree,
            binary_path=cohort,
            expected_binary_sha256=cohort_sha,
            expected_reference_sha256=p02_meta["reference_sha256"],
            expected_derivative_policy="PROVIDED_ONLY",
            t_eval=t_eval,
            require_gpu=True,
            require_binary_bytes=True,
            require_traj_sha256=True,
            rhs=rhs,
            rodas_W_banded=rodas_w if case_id < 2 else None,
        )

        # Save cell metadata JSON alongside raw ledger
        (led_dir / f"{safe}_meta.json").write_text(
            json.dumps({"arm_a": meta_a, "arm_b": meta_b, "oracle": oracle_rep, "p02": p02_rep}, indent=2),
            encoding="utf-8",
        )

        stiff_bwd_ok = (case_id >= 2) or (
            meta_b["max_backward_error"] <= 1e-11 and oracle_rep["max_replayed_bwd_err"] <= 1e-11
        )
        p02_err_codes = [e["code"] for e in p02_rep.get("errors", [])]
        if case_id < 2:
            p02_cell_ok = bool(p02_rep["passed"] and p02_rep["outputs_reconstructed"] == 101 and p02_rep["false_acceptances"] == 0)
            p02_scope = "full_101_outputs_reconstructed"
        else:
            p02_cell_ok = bool(
                p02_rep["audited_steps"] == expected_acc
                and p02_rep["false_acceptances"] == 0
                and all(code == "missing_dense_coefficients" for code in p02_err_codes)
            )
            p02_scope = "steps_verified_dense_coeffs_omitted_by_minimal_ledger"
        ok = (
            meta_b["gpu"] is True
            and meta_b["fallback_triggered"] == 0
            and meta_b["cpu_fallback_steps"] == 0
            and meta_b["launch_count"] == 1
            and meta_b["h2d_count"] == 1
            and meta_b["d2h_count"] == 1
            and match_l2
            and match_wrms
            and stiff_bwd_ok
            and oracle_rep["passed"]
            and p02_cell_ok
        )
        if ok:
            passed_cells += 1
        total_gpu_steps += int(oracle_rep["audited_accept_count"])
        total_false_acc += int(oracle_rep["false_acceptances"]) + int(p02_rep["false_acceptances"])
        total_p02_outputs += int(p02_rep["outputs_reconstructed"])

        cells_out.append({
            "cell_id": cell_id,
            "case_id": case_id,
            "dim": dim,
            "tau": tau,
            "route": route,
            "rtol": rtol,
            "atol": atol,
            "gpu": bool(meta_b["gpu"]),
            "fallback_triggered": int(meta_b["fallback_triggered"]),
            "cpu_fallback_steps": int(meta_b["cpu_fallback_steps"]),
            "launch_count": int(meta_b["launch_count"]),
            "h2d_count": int(meta_b["h2d_count"]),
            "d2h_count": int(meta_b["d2h_count"]),
            "grid_blocks": int(meta_b["grid_blocks"]),
            "cooperative_launch": int(meta_b["cooperative_launch"]),
            "accepted_steps": expected_acc,
            "audited_steps_oracle": int(oracle_rep["audited_accept_count"]),
            "audited_steps_p02": int(p02_rep["audited_steps"]),
            "outputs_reconstructed_p02": int(p02_rep["outputs_reconstructed"]),
            "false_acceptances_oracle": int(oracle_rep["false_acceptances"]),
            "false_acceptances_p02": int(p02_rep["false_acceptances"]),
            "max_bwd_device": float(meta_b["max_backward_error"]),
            "max_bwd_oracle": float(oracle_rep["max_replayed_bwd_err"]),
            "max_wrms_oracle": float(oracle_rep["max_replayed_wrms"]),
            "e_l2_cpu": ea_l2,
            "e_l2_gpu": eb_l2,
            "d_l2_ref": ref_l2_d,
            "criterion_e_l2": bool(match_l2),
            "e_wrms_cpu": ea_wrms,
            "e_wrms_gpu": eb_wrms,
            "d_wrms_ref": ref_wrms_d,
            "criterion_e_wrms": bool(match_wrms),
            "p02_passed": bool(p02_rep["passed"]),
            "p02_cell_ok": bool(p02_cell_ok),
            "p02_scope": p02_scope,
            "p02_error_codes": sorted(set(p02_err_codes)),
            "p02_errors": p02_rep.get("errors", [])[:8],
            "passed": bool(ok),
            "traj_sha256_cpu": meta_a["traj_sha256"],
            "traj_sha256_gpu": meta_b["traj_sha256"],
            "ledger_path": str(ledger_path),
            "ledger_sha256": _sha256_file(ledger_path),
        })
        if not ok:
            print(f"CELL FAILED: {cell_id} p02_errors={p02_rep.get('errors', [])} oracle_viol={oracle_rep.get('violations', [])[:3]}", file=sys.stderr)

    return {
        "cohort_binary_sha256": cohort_sha,
        "cuda_lib_sha256": lib_sha,
        "reference_sha256": ref_shas,
        "cells_passed": f"{passed_cells}/{len(CAL_CELLS)}",
        "all_passed": passed_cells == len(CAL_CELLS) and total_false_acc == 0,
        "total_audited_gpu_steps": total_gpu_steps,
        "total_p02_outputs_reconstructed": total_p02_outputs,
        "total_false_acceptances": total_false_acc,
        "cells": cells_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--skip-sanitizer", action="store_true")
    args = ap.parse_args()
    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    env = _base_env()
    source_tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=ROOT, text=True).strip()

    cpu_schur = _cross_check_cpu_schur()
    cand3 = _run_3cand(raw_dir, env)
    cal12 = _run_cal_12(raw_dir, env, source_tree)
    sanitizers = [] if args.skip_sanitizer else _run_sanitizers(raw_dir, env, BUILD_CUDA / "libmosaic_cuda_fast.so")

    summary = {
        "source_tree": source_tree,
        "cpu_schur_cross_check": cpu_schur,
        "three_candidate_cuda": {
            "binary_sha256": cand3["binary_sha256"],
            "raw_json": cand3["raw_json"],
            "raw_json_sha256": cand3["raw_json_sha256"],
            "log_sha256": cand3["log_sha256"],
            "stdout": cand3["stdout"],
            "undetected_errors": cand3["data"]["undetected_errors"],
            "negative_checks": cand3["data"]["negative_checks"],
            "rows": cand3["data"]["rows"],
        },
        "compute_sanitizer": sanitizers,
        "calibration_12_device": cal12,
    }
    out_summary = raw_dir / "p05_runner_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "summary_path": str(out_summary),
        "summary_sha256": _sha256_file(out_summary),
        "cpu_schur_ok": cpu_schur["all_passed"],
        "cand3_undetected": cand3["data"]["undetected_errors"],
        "sanitizer_passed": f"{sum(1 for s in sanitizers if s['passed'])}/{len(sanitizers)}",
        "cal12_passed": cal12["cells_passed"],
        "cal12_total_steps": cal12["total_audited_gpu_steps"],
        "cal12_false_acceptances": cal12["total_false_acceptances"],
    }, indent=2))
    return 0 if (cpu_schur["all_passed"] and cand3["data"]["undetected_errors"] == 0 and cal12["all_passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
