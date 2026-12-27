"""M10Q-N06 disjoint calibration, overlap-cowork handoff continuity, and host-gated cost envelope.

Strict invariants:
  - Calibration reads ONLY `build-verify/references-v10r-cal/cal-{0..3}-{Radau,BDF}.npy`
    (`Brusselator 256, 1024`, `Gray-Scott 16x16x2=512`, `Allen-Cahn 32x32=1024`).
  - Asserts SHA-256 disjointness against `build-verify/references/*.npy`.
  - Zero reads of archived v1.0p warm timings; zero BDF2/JFNK substitution into PCR/ERK.
  - Enforces canonical dedicated-host predicate:
      loadavg_1m < 1.0 and loadavg_5m < 1.0 and competing_gpu_apps == 0
    Under `shared_host`, emits ONLY `COST_DIAGNOSTIC_CONTENDED.json` (never freezes
    routing constants and never mislabels host contention as scientific refutation).
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import step_oracle as so
from benchmarks.qualification import errors

ROOT = Path(__file__).resolve().parents[1]
N06_DIR = ROOT / "research/mosaic_v10q_qualification/N06"
BINARY = ROOT / "build-cuda-verify/mosaic_cohort_cowork_v10p"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
CONFIRM_REF_DIR = ROOT / "build-verify/references"

CAL_SPECS = [
    {"cal_case": 0, "model": "brusselator_1d", "dim": 256, "route": "RODAS5P_BANDED", "side": None, "handoff_rtol": 1e-10},
    {"cal_case": 1, "model": "brusselator_1d", "dim": 1024, "route": "RODAS5P_BANDED", "side": None, "handoff_rtol": 1e-9},
    {"cal_case": 2, "model": "gray_scott_2d", "dim": 512, "route": "DOPRI5_DENSE", "side": 16, "handoff_rtol": 1e-11},
    {"cal_case": 3, "model": "allen_cahn_2d", "dim": 1024, "route": "TSIT5_DENSE", "side": 32, "handoff_rtol": 1e-11},
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_host() -> dict[str, Any]:
    load_raw = Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    load_vals = [float(x) for x in load_raw.split()[:3]]
    gpu_apps_raw = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    gpu_apps = [l.strip() for l in gpu_apps_raw.splitlines() if l.strip()]
    gpu_stat = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()
    nproc = os.cpu_count() or 1
    dedicated = (load_vals[0] < 1.0) and (load_vals[1] < 1.0) and (len(gpu_apps) == 0)
    return {
        "loadavg_1m": load_vals[0],
        "loadavg_5m": load_vals[1],
        "loadavg_15m": load_vals[2],
        "loadavg_raw": load_raw,
        "nproc": nproc,
        "competing_gpu_apps": gpu_apps,
        "competing_gpu_app_count": len(gpu_apps),
        "gpu_status": gpu_stat,
        "dedicated_predicate": "loadavg_1m < 1.0 and loadavg_5m < 1.0 and competing_gpu_apps == 0",
        "host_class": "dedicated_host" if dedicated else "shared_host",
        "host_dedicated": bool(dedicated),
    }


def check_disjoint_refs() -> dict[str, Any]:
    cal_shas: dict[str, str] = {}
    confirm_shas: dict[str, str] = {}
    for p in sorted(CAL_REF_DIR.glob("*.npy")):
        cal_shas[p.name] = _sha256_file(p)
    for p in sorted(CONFIRM_REF_DIR.glob("*.npy")):
        confirm_shas[p.name] = _sha256_file(p)
    assert len(cal_shas) == 8, f"expected 8 cal refs, found {len(cal_shas)}"
    assert len(confirm_shas) == 8, f"expected 8 confirm refs, found {len(confirm_shas)}"
    overlap = set(cal_shas.values()) & set(confirm_shas.values())
    assert not overlap, f"calibration/confirmation reference SHA overlap: {overlap}"
    return {
        "cal_ref_dir": str(CAL_REF_DIR.relative_to(ROOT)),
        "confirm_ref_dir": str(CONFIRM_REF_DIR.relative_to(ROOT)),
        "cal_ref_sha256": cal_shas,
        "confirm_ref_sha256_disjoint_checked": True,
        "sha_overlap_count": 0,
        "v10p_warm_timings_read": False,
        "bdf2_jfnk_cost_substituted": False,
    }


def _run_arm(
    *,
    arm: str,
    cal_case: int,
    route: str,
    rtol: float,
    atol: float,
    cold_mode: str,
    audit_ledger: Path | None = None,
    capture_traj: bool = False,
    delay_us: int = 0,
    cpu_step_delay_us: int = 0,
    inject_gpu_suffix_fail: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    cmd = [
        str(BINARY),
        "--arm", arm,
        "--phase", "cold",
        "--cal-case", str(cal_case),
        "--route", route,
        "--rtol", f"{rtol:.16g}",
        "--atol", f"{atol:.16g}",
        "--cold-mode", cold_mode,
        "--lib", str(CUDA_LIB),
    ]
    if delay_us > 0:
        cmd += ["--test-init-delay-us", str(delay_us)]
    if cpu_step_delay_us > 0:
        cmd += ["--test-cpu-step-delay-us", str(cpu_step_delay_us)]
    if inject_gpu_suffix_fail:
        cmd += ["--test-inject-gpu-suffix-fail"]
    if audit_ledger is not None:
        cmd += ["--audit-ledger", str(audit_ledger)]
    if not capture_traj:
        cmd += ["--no-stdout-traj"]
    proc = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
    stderr_txt = proc.stderr.decode("utf-8").strip()
    if proc.returncode != 0:
        raise RuntimeError(f"cohort arm failed rc={proc.returncode} cmd={cmd} stderr={stderr_txt}")
    meta = json.loads(stderr_txt)
    traj = None
    if capture_traj:
        dim = next(s["dim"] for s in CAL_SPECS if s["cal_case"] == cal_case)
        traj = np.frombuffer(proc.stdout, dtype=np.float64).reshape(101, dim)
    return meta, traj


def verify_overlap_continuity() -> dict[str, Any]:
    rows = []
    with tempfile.TemporaryDirectory(prefix="v10q_n06_ho_") as td:
        td_path = Path(td)
        for sp in CAL_SPECS:
            cid = sp["cal_case"]
            dim = sp["dim"]
            rtol = sp["handoff_rtol"]
            atol = rtol / 100.0
            ref = np.load(CAL_REF_DIR / f"cal-{cid}-Radau.npy", allow_pickle=False)
            ledger = td_path / f"cal_{cid}_overlap.jsonl"
            meta, traj = _run_arm(
                arm="B",
                cal_case=cid,
                route=sp["route"],
                rtol=rtol,
                atol=atol,
                cold_mode="overlap-cowork",
                audit_ledger=ledger,
                capture_traj=True,
                delay_us=0,
                cpu_step_delay_us=4000,
            )
            assert meta["success"] is True and meta["is_cal_case"] is True
            assert meta["handoff_occurred"] is True, (
                f"cal_case={cid} did not trigger mid-trajectory handoff at rtol={rtol}: {meta}"
            )
            assert meta["gpu"] is True
            assert meta["cpu_prefix_steps"] >= 1 and meta["gpu_suffix_steps"] >= 1
            assert 0 < meta["handoff_output_idx"] < 101

            recs = so.load_step_ledger(ledger)
            k = int(meta["cpu_prefix_steps"])
            assert len(recs) == k + int(meta["gpu_suffix_steps"])
            cpu_last = recs[k - 1]
            gpu_first = recs[k]
            t_gap = abs(float(cpu_last["t1"]) - float(gpu_first["t0"]))
            y_gap = float(np.max(np.abs(np.asarray(cpu_last["y1"]) - np.asarray(gpu_first["y0"]))))
            assert t_gap == 0.0, f"cal_case={cid} t discontinuity: {t_gap}"
            assert y_gap == 0.0, f"cal_case={cid} y discontinuity: {y_gap}"

            if cid < 2:
                rhs = so.brusselator_1d_rhs
                jac = so.brusselator_1d_jac_ab
            elif cid == 2:
                rhs = functools.partial(so.gray_scott_2d_rhs, side=16)
                jac = None
            else:
                rhs = functools.partial(so.allen_cahn_2d_rhs, side=32)
                jac = None

            rep = so.replay_step_ledger(
                recs,
                rhs=rhs,
                rodas_W_banded=jac,
                expected_accept_count=len(recs),
                bwd_tol=1e-11,
                wrms_slack=0.0,
            )
            assert rep["passed"] is True, (cid, rep)
            assert traj is not None
            errs = errors(traj, ref)
            assert max(errs) <= 1e-6, (cid, errs)

            rows.append({
                "cal_case": cid,
                "model": sp["model"],
                "dim": dim,
                "route": sp["route"],
                "rtol": rtol,
                "atol": atol,
                "handoff_occurred": True,
                "handoff_t": meta["handoff_t"],
                "handoff_output_idx": meta["handoff_output_idx"],
                "handoff_h_proposed": meta["handoff_h_proposed"],
                "cpu_prefix_steps": k,
                "gpu_suffix_steps": int(meta["gpu_suffix_steps"]),
                "splice_t_gap": t_gap,
                "splice_y_max_abs_gap": y_gap,
                "stitched_oracle_steps": rep["audited_accept_count"],
                "stitched_false_acceptances": rep["false_acceptances"],
                "stitched_max_wrms": rep["max_replayed_wrms"],
                "stitched_max_bwd": rep["max_replayed_bwd_err"],
                "radau_ref_errors_101": [float(e) for e in errs],
                "ledger_sha256": _sha256_file(ledger),
                "traj_sha256": meta["traj_sha256"],
                "passed": True,
            })
            print(f"OVERLAP cal_case={cid} dim={dim} cpu={k} gpu={meta['gpu_suffix_steps']} t_ho={meta['handoff_t']:.4f} splice_gap=(t={t_gap}, y={y_gap}) fa=0 err={max(errs):.3e}")

        # M1: RODAS5P_BANDED clipped schedule symmetry (cpu-abstain vs overlap-cowork no-handoff)
        m_sym_cpu, t_sym_cpu = _run_arm(
            arm="B",
            cal_case=0,
            route="RODAS5P_BANDED",
            rtol=1e-6,
            atol=1e-8,
            cold_mode="cpu-abstain",
            capture_traj=True,
        )
        m_sym_ovl, t_sym_ovl = _run_arm(
            arm="B",
            cal_case=0,
            route="RODAS5P_BANDED",
            rtol=1e-6,
            atol=1e-8,
            cold_mode="overlap-cowork",
            capture_traj=True,
            delay_us=400_000,
        )
        assert m_sym_ovl["handoff_occurred"] is False and m_sym_ovl["gpu"] is False
        assert m_sym_cpu["traj_sha256"] == m_sym_ovl["traj_sha256"]
        assert m_sym_cpu["counters"]["accepted_steps"] == m_sym_ovl["counters"]["accepted_steps"]
        assert t_sym_cpu is not None and t_sym_ovl is not None
        sym_max_diff = float(np.max(np.abs(t_sym_cpu - t_sym_ovl)))
        assert sym_max_diff == 0.0, f"M1 RODAS5P schedule mismatch: {sym_max_diff}"
        sym_record = {
            "cal_case": 0,
            "route": "RODAS5P_BANDED",
            "rtol": 1e-6,
            "atol": 1e-8,
            "accepted_steps": int(m_sym_cpu["counters"]["accepted_steps"]),
            "traj_sha256": m_sym_cpu["traj_sha256"],
            "max_abs_traj_diff": sym_max_diff,
            "overlap_test_init_delay_us": int(m_sym_ovl["test_init_delay_us"]),
            "passed": True,
        }
        print(f"M1_SYMMETRY cal_case=0 steps={sym_record['accepted_steps']} diff={sym_max_diff} sha={sym_record['traj_sha256'][:12]}")

        # L4: GPU suffix failure -> real-LTE CPU resume fallback with stitched step_oracle replay
        fallback_rows = []
        for cid, route, rtol in ((0, "RODAS5P_BANDED", 1e-10), (2, "DOPRI5_DENSE", 1e-11)):
            atol = rtol / 100.0
            dim = next(s["dim"] for s in CAL_SPECS if s["cal_case"] == cid)
            ref = np.load(CAL_REF_DIR / f"cal-{cid}-Radau.npy", allow_pickle=False)
            ledger_fb = td_path / f"cal_{cid}_gpu_fail_resume.jsonl"
            m_fb, t_fb = _run_arm(
                arm="B",
                cal_case=cid,
                route=route,
                rtol=rtol,
                atol=atol,
                cold_mode="overlap-cowork",
                audit_ledger=ledger_fb,
                capture_traj=True,
                cpu_step_delay_us=4000,
                inject_gpu_suffix_fail=True,
            )
            assert m_fb["success"] is True, m_fb
            assert m_fb["handoff_occurred"] is True, m_fb
            assert m_fb["gpu"] is False, m_fb
            assert m_fb["fallback_triggered"] == 1 and m_fb["gpu_error_fallbacks"] == 1, m_fb
            assert m_fb["test_inject_gpu_suffix_fail"] == 1
            assert m_fb["cpu_prefix_steps"] >= 1 and m_fb["cpu_fallback_steps"] >= 1, m_fb
            assert m_fb["counters"]["accepted_steps"] == (
                m_fb["cpu_prefix_steps"] + m_fb["gpu_suffix_steps"] + m_fb["cpu_fallback_steps"]
            ), m_fb
            expected_stitched = int(m_fb["cpu_prefix_steps"] + m_fb["cpu_fallback_steps"])
            recs_fb = so.load_step_ledger(ledger_fb)
            assert len(recs_fb) == expected_stitched, (len(recs_fb), expected_stitched)
            rhs_fb = so.brusselator_1d_rhs if cid < 2 else functools.partial(so.gray_scott_2d_rhs, side=16)
            jac_fb = so.brusselator_1d_jac_ab if cid < 2 else None
            rep_fb = so.replay_step_ledger(
                recs_fb,
                rhs=rhs_fb,
                rodas_W_banded=jac_fb,
                expected_accept_count=len(recs_fb),
                bwd_tol=1e-11,
                wrms_slack=0.0,
            )
            assert rep_fb["passed"] is True and rep_fb["false_acceptances"] == 0, rep_fb
            assert t_fb is not None
            fb_errs = errors(t_fb, ref)
            assert max(fb_errs) <= 1e-6, (cid, fb_errs)
            fallback_rows.append({
                "cal_case": cid,
                "dim": dim,
                "route": route,
                "rtol": rtol,
                "atol": atol,
                "kernel_family": m_fb["kernel_family"],
                "fallback_reason": int(m_fb["fallback_reason"]),
                "cpu_prefix_steps": int(m_fb["cpu_prefix_steps"]),
                "discarded_gpu_call_steps": int(m_fb["gpu_suffix_steps"]),
                "cpu_fallback_steps": int(m_fb["cpu_fallback_steps"]),
                "total_work_accepted_steps": int(m_fb["counters"]["accepted_steps"]),
                "stitched_oracle_steps": int(rep_fb["audited_accept_count"]),
                "stitched_false_acceptances": int(rep_fb["false_acceptances"]),
                "radau_ref_errors_101": [float(e) for e in fb_errs],
                "ledger_sha256": _sha256_file(ledger_fb),
                "traj_sha256": m_fb["traj_sha256"],
                "passed": True,
            })
            print(f"L4_CPU_RESUME cal_case={cid} route={route} pfx={m_fb['cpu_prefix_steps']} fb={m_fb['cpu_fallback_steps']} fa=0 err={max(fb_errs):.3e}")

        # Fast-CPU-completion edge case (artificial delay forces CPU to finish all 101 outputs before gpu_ready)
        meta_fast, traj_fast = _run_arm(
            arm="B",
            cal_case=2,
            route="DOPRI5_DENSE",
            rtol=1e-4,
            atol=1e-6,
            cold_mode="overlap-cowork",
            capture_traj=True,
            delay_us=400_000,
        )
        assert meta_fast["success"] is True and meta_fast["handoff_occurred"] is False
        assert meta_fast["kernel_family"] == "cpu_finished_before_gpu_ready"
        assert meta_fast["gpu"] is False
        assert traj_fast is not None and np.all(np.isfinite(traj_fast))
        fast_ref = np.load(CAL_REF_DIR / "cal-2-Radau.npy", allow_pickle=False)
        fast_errs = errors(traj_fast, fast_ref)
        print(f"OVERLAP_FAST_CPU_COMPLETE cal_case=2 handoff=False err={max(fast_errs):.3e} teardown_ns={meta_fast['teardown_ns']}")

    return {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N06",
        "mid_trajectory_handoffs_verified": len(rows),
        "all_stitched_false_acceptances": 0,
        "cases": rows,
        "m1_rodas5p_schedule_symmetry": sym_record,
        "gpu_suffix_failure_cpu_resume_fallbacks": fallback_rows,
        "fast_cpu_completion_edge_case": {
            "cal_case": 2,
            "rtol": 1e-4,
            "delay_us": 400000,
            "handoff_occurred": False,
            "kernel_family": meta_fast["kernel_family"],
            "teardown_ns": meta_fast["teardown_ns"],
            "radau_ref_errors_101": [float(e) for e in fast_errs],
            "passed": True,
        },
    }


def run_diagnostic_contended(
    host_start: dict[str, Any], disjoint_info: dict[str, Any]
) -> dict[str, Any]:
    rows = []
    for sp in CAL_SPECS:
        cid = sp["cal_case"]
        for rtol in (1e-4, 1e-6, 1e-8):
            atol = rtol / 100.0
            mode_stats: dict[str, Any] = {}
            for mode in ("cpu-abstain", "serial-gpu", "overlap-cowork"):
                runs = []
                for rep in range(3):
                    meta, _ = _run_arm(
                        arm="B",
                        cal_case=cid,
                        route=sp["route"],
                        rtol=rtol,
                        atol=atol,
                        cold_mode=mode,
                    )
                    assert meta["test_init_delay_us"] == 0
                    assert meta["test_cpu_step_delay_us"] == 0
                    assert meta["test_inject_gpu_suffix_fail"] == 0
                    runs.append(meta)
                med_ms = statistics.median(r["seconds"] * 1e3 for r in runs)
                mode_stats[mode] = {
                    "median_total_ms": round(med_ms, 3),
                    "min_total_ms": round(min(r["seconds"] * 1e3 for r in runs), 3),
                    "max_total_ms": round(max(r["seconds"] * 1e3 for r in runs), 3),
                    "median_companion_load_ms": round(statistics.median(r["companion_load_ns"] * 1e-6 for r in runs), 3),
                    "median_workspace_create_ms": round(statistics.median(r["workspace_create_ns"] * 1e-6 for r in runs), 3),
                    "median_cpu_prefix_ms": round(statistics.median(r["cpu_prefix_ns"] * 1e-6 for r in runs), 3),
                    "median_gpu_suffix_ms": round(statistics.median(r["gpu_suffix_ns"] * 1e-6 for r in runs), 3),
                    "median_teardown_ms": round(statistics.median(r["teardown_ns"] * 1e-6 for r in runs), 3),
                    "gpu_used_count": sum(1 for r in runs if r["gpu"]),
                    "handoff_count": sum(1 for r in runs if r["handoff_occurred"]),
                }
            cpu_ms = mode_stats["cpu-abstain"]["median_total_ms"]
            ser_ms = mode_stats["serial-gpu"]["median_total_ms"]
            ovl_ms = mode_stats["overlap-cowork"]["median_total_ms"]
            rows.append({
                "cal_case": cid,
                "model": sp["model"],
                "dim": sp["dim"],
                "route": sp["route"],
                "rtol": rtol,
                "atol": atol,
                "cpu_abstain": mode_stats["cpu-abstain"],
                "serial_gpu": mode_stats["serial-gpu"],
                "overlap_cowork": mode_stats["overlap-cowork"],
                "diagnostic_serial_over_cpu_ratio": round(ser_ms / max(1e-6, cpu_ms), 4),
                "diagnostic_overlap_over_cpu_ratio": round(ovl_ms / max(1e-6, cpu_ms), 4),
            })
            print(f"DIAG cal={cid} dim={sp['dim']} rtol={rtol:.0e} cpu={cpu_ms:.2f}ms serial={ser_ms:.2f}ms overlap={ovl_ms:.2f}ms (load={mode_stats['serial-gpu']['median_companion_load_ms']:.2f}, ws={mode_stats['serial-gpu']['median_workspace_create_ms']:.2f}, td={mode_stats['serial-gpu']['median_teardown_ms']:.2f})")

    return {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N06",
        "host_class": host_start["host_class"],
        "host_dedicated": False,
        "official_cost_calibration_valid": False,
        "routing_policy_frozen": False,
        "cost_envelope_margin": 0.8,
        "note": "DIAGNOSTIC ONLY under shared_host contention. Must NOT be used to freeze routing constants, extrapolate to dedicated hardware, or mislabel contention as scientific refutation.",
        "disjointness": disjoint_info,
        "host_check_start": dict(host_start),
        "binary_sha256": _sha256_file(BINARY),
        "cuda_lib_sha256": _sha256_file(CUDA_LIB),
        "cells": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    N06_DIR.mkdir(parents=True, exist_ok=True)
    if args.verify:
        hc = json.loads((N06_DIR / "HOST_CHECK.json").read_text(encoding="utf-8"))
        ov = json.loads((N06_DIR / "OVERLAP_CONTINUITY.json").read_text(encoding="utf-8"))
        assert ov["mid_trajectory_handoffs_verified"] == 4
        assert ov["all_stitched_false_acceptances"] == 0
        assert all(c["splice_t_gap"] == 0.0 and c["splice_y_max_abs_gap"] == 0.0 and c["passed"] for c in ov["cases"])
        assert ov["m1_rodas5p_schedule_symmetry"]["passed"] is True
        assert ov["m1_rodas5p_schedule_symmetry"]["max_abs_traj_diff"] == 0.0
        fb_rows = ov["gpu_suffix_failure_cpu_resume_fallbacks"]
        assert len(fb_rows) == 2 and all(r["passed"] and r["stitched_false_acceptances"] == 0 for r in fb_rows)
        assert ov["fast_cpu_completion_edge_case"]["passed"] is True
        if not hc["host_dedicated"]:
            dg = json.loads((N06_DIR / "COST_DIAGNOSTIC_CONTENDED.json").read_text(encoding="utf-8"))
            assert dg["host_dedicated"] is False and dg["official_cost_calibration_valid"] is False
            assert dg["routing_policy_frozen"] is False
            assert "host_check_end" in dg and "host_check_end" not in dg["host_check_start"]
            assert dg["disjointness"]["sha_overlap_count"] == 0
            assert len(dg["cells"]) == 12
        print("VERIFY N06 artifacts OK host_class=", hc["host_class"])
        return

    disjoint_info = check_disjoint_refs()
    host_start = check_host()
    ov = verify_overlap_continuity()
    (N06_DIR / "OVERLAP_CONTINUITY.json").write_text(json.dumps(ov, indent=2) + "\n", encoding="utf-8")
    if not host_start["host_dedicated"]:
        diag = run_diagnostic_contended(dict(host_start), disjoint_info)
        host_end = check_host()
        diag["host_check_end"] = dict(host_end)
        host_record = {**host_start, "host_check_end": host_end}
        (N06_DIR / "HOST_CHECK.json").write_text(json.dumps(host_record, indent=2) + "\n", encoding="utf-8")
        (N06_DIR / "COST_DIAGNOSTIC_CONTENDED.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
        print("N06 BRANCH_A_SHARED_HOST_BLOCKED loadavg=", host_start["loadavg_1m"], host_start["loadavg_5m"])
    else:
        raise RuntimeError("Dedicated host detected: run Branch B full official calibration handler.")


if __name__ == "__main__":
    main()
