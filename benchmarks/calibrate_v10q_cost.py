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
import math
import os
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from benchmarks import step_oracle as so
from benchmarks.calibrate_v10r_policy import _error_ok, select_tolerance
from benchmarks.qualification import errors, matching

ROOT = Path(__file__).resolve().parents[1]
N06_DIR = ROOT / "research/mosaic_v10q_qualification/N06"
BINARY = ROOT / "build-cuda-verify/mosaic_cohort_cowork_v10p"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
CAL_REF_DIR = ROOT / "build-verify/references-v10r-cal"
CONFIRM_REF_DIR = ROOT / "build-verify/references"
TARGETS = (1e-4, 1e-6, 1e-8)
COST_MARGIN = 0.8

CAL_SPECS = [
    {"cal_case": 0, "model": "brusselator_1d", "dim": 256, "route": "RODAS5P_BANDED", "candidate_routes": ("RODAS5P_BANDED",), "kernel_family": "pcr_rodas5p_1d", "side": None, "handoff_rtol": 1e-10},
    {"cal_case": 1, "model": "brusselator_1d", "dim": 1024, "route": "RODAS5P_BANDED", "candidate_routes": ("RODAS5P_BANDED",), "kernel_family": "pcr_rodas5p_1d", "side": None, "handoff_rtol": 1e-9},
    {"cal_case": 2, "model": "gray_scott_2d", "dim": 512, "route": "DOPRI5_DENSE", "candidate_routes": ("DOPRI5_DENSE", "TSIT5_DENSE"), "kernel_family": "erk2d_dense_halo", "side": 16, "handoff_rtol": 1e-11},
    {"cal_case": 3, "model": "allen_cahn_2d", "dim": 1024, "route": "TSIT5_DENSE", "candidate_routes": ("DOPRI5_DENSE", "TSIT5_DENSE"), "kernel_family": "erk2d_dense_halo", "side": 32, "handoff_rtol": 1e-11},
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


def _fit_ols_pi(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_pred: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Fit 2-parameter linear model y = beta0 + beta1 * work and return 95% Student-t PI."""
    n_obs = int(x_train.shape[0])
    p_cols = int(x_train.shape[1])
    xtx = x_train.T @ x_train
    rank = int(np.linalg.matrix_rank(xtx))
    if rank == p_cols:
        cov_inv = np.linalg.inv(xtx)
        beta = cov_inv @ (x_train.T @ y_train)
        used_pinv = False
    else:
        cov_inv = np.linalg.pinv(xtx)
        beta = cov_inv @ (x_train.T @ y_train)
        used_pinv = True

    resid = y_train - (x_train @ beta)
    sse = float(np.sum(resid * resid))
    sst = float(np.sum((y_train - float(np.mean(y_train))) ** 2))
    r2 = 1.0 - (sse / sst) if sst > 0.0 else (1.0 if sse == 0.0 else 0.0)
    df = max(1, n_obs - rank)
    s2 = sse / float(df)
    rmse = math.sqrt(sse / float(max(1, n_obs)))
    s_unbiased = math.sqrt(max(0.0, s2))
    t_crit = float(scipy_stats.t.ppf(1.0 - 0.5 * alpha, df))

    pred_mean = x_pred @ beta
    lev = np.einsum("ij,jk,ik->i", x_pred, cov_inv, x_pred)
    lev = np.maximum(0.0, lev)
    se_pred = s_unbiased * np.sqrt(1.0 + lev)
    lo = pred_mean - t_crit * se_pred
    hi = pred_mean + t_crit * se_pred
    return {
        "beta": [float(v) for v in beta],
        "r2": float(r2),
        "rmse_ms": float(rmse),
        "s_unbiased_ms": float(s_unbiased),
        "df": int(df),
        "rank": rank,
        "used_pinv": used_pinv,
        "t_crit_95": t_crit,
        "pred_mean_ms": [float(v) for v in pred_mean],
        "pred_lo_95_ms": [float(v) for v in lo],
        "pred_hi_95_ms": [float(v) for v in hi],
    }


def evaluate_cost_envelope_models(
    cells: list[dict[str, Any]],
    *,
    margin: float = COST_MARGIN,
) -> dict[str, Any]:
    """Compute per-kernel-family OLS fits, LOCO 95% Student-t PI coverage,
    0.8 margin admission, and bottleneck attribution over calibration cells.
    """
    responses = (
        "cpu_total_ms",
        "serial_init_ms",
        "serial_gpu_body_ms",
        "serial_teardown_ms",
        "serial_component_sum_ms",
        "serial_total_ms",
        "overlap_total_ms",
    )
    family_models: dict[str, Any] = {}
    loco_by_cell: dict[str, dict[str, Any]] = {}
    total_obs_covered = 0
    total_obs_count = 0
    total_med_covered = 0
    total_med_count = 0

    def ran_gpu(r, overlap):
        valid = (r.get("gpu") is True and type(r.get("launch_count")) is int
                 and r["launch_count"] > 0 and all(type(r.get(k)) is int and r[k] == 0
                     for k in ("fallback_triggered", "gpu_error_fallbacks")))
        return valid and (not overlap or (r.get("handoff_occurred") is True and
                          all(type(r.get(k)) is int and r[k] > 0
                              for k in ("cpu_prefix_steps", "gpu_suffix_steps"))))

    families = sorted({c["kernel_family"] for c in cells})
    for fam in families:
        fam_cells = [c for c in cells if c["kernel_family"] == fam]
        obs_rows: list[dict[str, Any]] = []
        for c in fam_cells:
            key = c["cell_id"]
            cpu_runs = c["cpu_abstain"]["runs"]
            ser_runs = c["serial_gpu"]["runs"]
            ovl_runs = c["overlap_cowork"]["runs"]
            assert len(cpu_runs) == len(ser_runs) == len(ovl_runs) >= 1
            for r_i in range(len(cpu_runs)):
                work = float(c["dim"] * cpu_runs[r_i]["accepted_steps"])
                obs_rows.append({
                    "cell_id": key,
                    "work": work,
                    "cpu_total_ms": float(cpu_runs[r_i]["total_ms"]),
                    "serial_total_ms": float(ser_runs[r_i]["total_ms"]),
                    "serial_init_ms": float(ser_runs[r_i]["init_ms"]),
                    "serial_gpu_body_ms": float(ser_runs[r_i]["gpu_suffix_ms"]),
                    "serial_teardown_ms": float(ser_runs[r_i]["teardown_ms"]),
                    "serial_component_sum_ms": float(
                        ser_runs[r_i]["init_ms"]
                        + ser_runs[r_i]["gpu_suffix_ms"]
                        + ser_runs[r_i]["teardown_ms"]
                    ),
                    "overlap_total_ms": float(ovl_runs[r_i]["total_ms"]),
                })

        x_all = np.asarray([[1.0, r["work"]] for r in obs_rows], dtype=np.float64)
        fam_entry: dict[str, Any] = {
            "cell_count": len(fam_cells),
            "obs_count_per_mode": len(obs_rows),
            "feature_definition": "x = [1.0, dim * accepted_steps]",
            "full_ols": {},
            "loco_coverage_95": {},
        }
        fam_obs_cov = 0
        fam_obs_tot = 0
        fam_med_cov = 0
        fam_med_tot = 0

        for resp in responses:
            y_all = np.asarray([r[resp] for r in obs_rows], dtype=np.float64)
            full_fit = _fit_ols_pi(x_all, y_all, x_all)
            fam_entry["full_ols"][resp] = {
                k: full_fit[k] for k in ("beta", "r2", "rmse_ms", "s_unbiased_ms", "df", "rank", "used_pinv", "t_crit_95")
            }

            obs_cov = 0
            med_cov = 0
            cell_preds: dict[str, Any] = {}
            for c in fam_cells:
                cid_key = c["cell_id"]
                tr_idx = [i for i, r in enumerate(obs_rows) if r["cell_id"] != cid_key]
                te_idx = [i for i, r in enumerate(obs_rows) if r["cell_id"] == cid_key]
                if len(tr_idx) < 2:
                    raise ValueError(f"LOCO requires >=2 training obs for {fam}/{cid_key}")
                fit = _fit_ols_pi(x_all[tr_idx], y_all[tr_idx], x_all[te_idx])
                y_te = y_all[te_idx]
                lo_vec = np.asarray(fit["pred_lo_95_ms"], dtype=np.float64)
                hi_vec = np.asarray(fit["pred_hi_95_ms"], dtype=np.float64)
                hits = int(np.sum((y_te >= lo_vec) & (y_te <= hi_vec)))
                obs_cov += hits
                lo_cell = float(np.min(lo_vec))
                hi_cell = float(np.max(hi_vec))
                med_actual = float(np.median(y_te))
                med_hit = bool(lo_cell <= med_actual <= hi_cell)
                med_cov += int(med_hit)
                cell_preds[cid_key] = {
                    "pred_lo_95_ms": round(lo_cell, 6),
                    "pred_hi_95_ms": round(hi_cell, 6),
                    "pred_mean_ms": round(float(np.mean(fit["pred_mean_ms"])), 6),
                    "obs_covered": hits,
                    "obs_total": int(len(te_idx)),
                    "median_actual_ms": round(med_actual, 6),
                    "median_covered": med_hit,
                    "df": fit["df"],
                    "used_pinv": fit["used_pinv"],
                }
                loco_by_cell.setdefault(cid_key, {})[resp] = cell_preds[cid_key]

            fam_entry["loco_coverage_95"][resp] = {
                "held_out_obs_covered": obs_cov,
                "held_out_obs_total": len(obs_rows),
                "obs_coverage_rate": round(obs_cov / max(1, len(obs_rows)), 6),
                "held_out_cell_medians_covered": med_cov,
                "held_out_cell_medians_total": len(fam_cells),
                "cell_median_coverage_rate": round(med_cov / max(1, len(fam_cells)), 6),
            }
            if resp in ("cpu_total_ms", "serial_total_ms", "overlap_total_ms"):
                fam_obs_cov += obs_cov
                fam_obs_tot += len(obs_rows)
                fam_med_cov += med_cov
                fam_med_tot += len(fam_cells)

        fam_entry["loco_primary_3mode_obs_coverage"] = {
            "covered": fam_obs_cov,
            "total": fam_obs_tot,
            "rate": round(fam_obs_cov / max(1, fam_obs_tot), 6),
        }
        fam_entry["loco_primary_3mode_cell_median_coverage"] = {
            "covered": fam_med_cov,
            "total": fam_med_tot,
            "rate": round(fam_med_cov / max(1, fam_med_tot), 6),
        }
        total_obs_covered += fam_obs_cov
        total_obs_count += fam_obs_tot
        total_med_covered += fam_med_cov
        total_med_count += fam_med_tot
        family_models[fam] = fam_entry

    admissible_count = 0
    empirical_admissible_count = 0
    median_ratio_admissible_count = 0
    for c in cells:
        cid_key = c["cell_id"]
        c_lo = float(c["bounds_ms"]["C_lo_ms"])
        c_med = float(c["bounds_ms"]["C_median_ms"])
        i_hi = float(c["bounds_ms"]["I_hi_ms"])
        g_hi = float(c["bounds_ms"]["G_hi_ms"])
        d_hi = float(c["bounds_ms"]["D_hi_ms"])
        s_sum_hi = float(c["bounds_ms"]["serial_component_sum_hi_ms"])
        o_hi = float(c["bounds_ms"]["overlap_total_hi_ms"])
        s_med = float(c["serial_gpu"]["median_total_ms"])
        o_med = float(c["overlap_cowork"]["median_total_ms"])
        budget = margin * c_lo

        loco_cpu_lo = max(0.0, float(loco_by_cell[cid_key]["cpu_total_ms"]["pred_lo_95_ms"]))
        loco_ser_hi = float(loco_by_cell[cid_key]["serial_component_sum_ms"]["pred_hi_95_ms"])
        loco_ovl_hi = float(loco_by_cell[cid_key]["overlap_total_ms"]["pred_hi_95_ms"])
        loco_budget = margin * loco_cpu_lo

        # Measured wall time includes routing and work missing from the component sum.
        # A fast CPU fallback cannot earn a GPU route.
        serial_runs = c["serial_gpu"]["runs"]
        overlap_runs = c["overlap_cowork"]["runs"]
        # A held-out fit also consumes the other cells' timings. None of
        # those may substitute a CPU-only completion for GPU measurements.
        same = [v for v in cells if v["kernel_family"] == c["kernel_family"]]
        serial_real = all(ran_gpu(r, False) for v in same for r in v["serial_gpu"]["runs"])
        overlap_real = all(ran_gpu(r, True) for v in same for r in v["overlap_cowork"]["runs"])
        serial_wall = max(float(r["total_ms"]) for r in serial_runs)
        overlap_wall = max(float(r["total_ms"]) for r in overlap_runs)
        loco_wall_hi = float(loco_by_cell[cid_key]["serial_total_ms"]["pred_hi_95_ms"])
        emp_ser_ok = serial_real and s_sum_hi <= budget and serial_wall <= budget
        emp_ovl_ok = overlap_real and o_hi <= budget and overlap_wall <= budget
        pi_ser_ok = loco_ser_hi <= loco_budget and loco_wall_hi <= loco_budget
        pi_ovl_ok = loco_ovl_hi <= loco_budget
        med_ok = (serial_real and s_med <= margin * c_med) or (overlap_real and o_med <= margin * c_med)
        cell_adm = bool((emp_ser_ok and pi_ser_ok) or (emp_ovl_ok and pi_ovl_ok))
        if emp_ser_ok or emp_ovl_ok:
            empirical_admissible_count += 1
        if med_ok:
            median_ratio_admissible_count += 1
        if cell_adm:
            admissible_count += 1

        init_exhausts = i_hi > budget
        body_exhausts = g_hi > budget
        if cell_adm:
            barrier = "none_admissible"
        elif init_exhausts and body_exhausts:
            barrier = "both"
        elif init_exhausts:
            barrier = "initialization_primary_context"
        elif body_exhausts:
            barrier = "kernel_body"
        else:
            barrier = "combined_overhead_or_prediction_interval"

        c["loco_pi95"] = loco_by_cell[cid_key]
        c["admission"] = {
            "margin": margin,
            "budget_0p8_C_lo_ms": round(budget, 6),
            "loco_budget_0p8_C_lo_95_ms": round(loco_budget, 6),
            "empirical_serial_admissible": bool(emp_ser_ok),
            "empirical_overlap_admissible": bool(emp_ovl_ok),
            "holdout_pi95_serial_admissible": bool(pi_ser_ok),
            "holdout_pi95_overlap_admissible": bool(pi_ovl_ok),
            "median_ratio_admissible": bool(med_ok),
            "cell_admissible": cell_adm,
        }
        c["bottleneck_attribution"] = {
            "init_alone_exhausts_budget": bool(init_exhausts),
            "kernel_body_alone_exhausts_budget": bool(body_exhausts),
            "teardown_alone_exhausts_budget": bool(d_hi > budget),
            "init_share_of_serial_sum": round(i_hi / max(1e-9, s_sum_hi), 6),
            "kernel_body_share_of_serial_sum": round(g_hi / max(1e-9, s_sum_hi), 6),
            "teardown_share_of_serial_sum": round(d_hi / max(1e-9, s_sum_hi), 6),
            "dominant_barrier": barrier,
        }

    return {
        "margin": margin,
        "cell_count": len(cells),
        "admissible_cell_count": admissible_count,
        "empirical_admissible_cell_count": empirical_admissible_count,
        "median_ratio_admissible_cell_count": median_ratio_admissible_count,
        "family_models": family_models,
        "loco_summary_primary_3mode": {
            "obs_covered": total_obs_covered,
            "obs_total": total_obs_count,
            "obs_coverage_rate": round(total_obs_covered / max(1, total_obs_count), 6),
            "cell_medians_covered": total_med_covered,
            "cell_medians_total": total_med_count,
            "cell_median_coverage_rate": round(total_med_covered / max(1, total_med_count), 6),
        },
        "dominant_barrier_counts": {
            b: sum(1 for c in cells if c["bottleneck_attribution"]["dominant_barrier"] == b)
            for b in sorted({c["bottleneck_attribution"]["dominant_barrier"] for c in cells})
        },
    }


def _select_cal_cell_route_and_tol(sp: dict[str, Any], tau: float, ref: np.ndarray, dis: list[float]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """§4.2 tolerance & route selection strictly on calibration grid."""
    if not (dis[0] <= tau / 100.0 and dis[1] <= tau / 100.0):
        raise ValueError(f"calibration reference disagreement {dis} exceeds tau/100 for tau={tau}")
    cid = sp["cal_case"]
    route_winners: list[dict[str, Any]] = []
    search_trace: list[dict[str, Any]] = []
    for route in sp["candidate_routes"]:
        candidates: list[dict[str, Any]] = []
        for k in range(7):
            rtol = tau * (0.1 ** k)
            atol = rtol / 100.0
            runs = []
            for _rep in range(3):
                meta, traj = _run_arm(
                    arm="B",
                    cal_case=cid,
                    route=route,
                    rtol=rtol,
                    atol=atol,
                    cold_mode="cpu-abstain",
                    capture_traj=True,
                )
                assert meta["test_init_delay_us"] == 0
                assert meta["test_cpu_step_delay_us"] == 0
                assert meta["test_inject_gpu_suffix_fail"] == 0
                assert meta["outputs"] == 101
                assert traj is not None
                errs = errors(traj, ref)
                runs.append({
                    "seconds": float(meta["seconds"]),
                    "outputs": int(meta["outputs"]),
                    "errors": errs,
                    "ok": bool(_error_ok(tau, errs, dis)),
                    "accepted_steps": int(meta["counters"]["accepted_steps"]),
                })
            ok_count = sum(1 for r in runs if r["ok"])
            max_errs = [max(r["errors"][0] for r in runs), max(r["errors"][1] for r in runs)]
            cand = {
                "route": route,
                "rtol": rtol,
                "atol": atol,
                "errors": max_errs,
                "disagreement": dis,
                "outputs": 101,
                "median_s": float(statistics.median(r["seconds"] for r in runs)),
                "repeats_ok": ok_count,
                "accepted_steps": int(statistics.median(r["accepted_steps"] for r in runs)),
                "cal_matching_ok": bool(
                    matching(tau, max_errs[0], max_errs[0], dis[0])
                    and matching(tau, max_errs[1], max_errs[1], dis[1])
                ),
            }
            candidates.append(cand)
            search_trace.append({k: cand[k] for k in ("route", "rtol", "atol", "repeats_ok", "median_s", "errors")})
            if ok_count == 3:
                break
        winner = select_tolerance(tau, candidates)
        if winner is not None:
            route_winners.append(winner)
    if not route_winners:
        raise RuntimeError(f"No passing §4.2 tolerance for cal_case={cid} tau={tau}")
    best = min(route_winners, key=lambda c: (c["median_s"], c["route"]))
    return best, search_trace


def run_cost_calibration(
    host_start: dict[str, Any],
    disjoint_info: dict[str, Any],
    *,
    force_diagnostic: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full §4.2 disjoint calibration + 3-mode accuracy-verified sweep + LOCO 95% PI.

    Only emits official `COST.json` (`official_cost_calibration_valid=True`) when BOTH
    `host_start` and `host_end` satisfy the canonical dedicated-host predicate and
    `force_diagnostic` is False.
    """
    rows: list[dict[str, Any]] = []
    for sp in CAL_SPECS:
        cid = sp["cal_case"]
        ref = np.load(CAL_REF_DIR / f"cal-{cid}-Radau.npy", allow_pickle=False)
        bdf = np.load(CAL_REF_DIR / f"cal-{cid}-BDF.npy", allow_pickle=False)
        dis = errors(bdf, ref)
        for tau in TARGETS:
            best, search_trace = _select_cal_cell_route_and_tol(sp, tau, ref, dis)
            route = str(best["route"])
            rtol = float(best["rtol"])
            atol = float(best["atol"])
            mode_stats: dict[str, Any] = {}
            for mode in ("cpu-abstain", "serial-gpu", "overlap-cowork"):
                runs = []
                for _rep in range(3):
                    meta, traj = _run_arm(
                        arm="B",
                        cal_case=cid,
                        route=route,
                        rtol=rtol,
                        atol=atol,
                        cold_mode=mode,
                        capture_traj=True,
                    )
                    assert meta["test_init_delay_us"] == 0
                    assert meta["test_cpu_step_delay_us"] == 0
                    assert meta["test_inject_gpu_suffix_fail"] == 0
                    assert meta["outputs"] == 101
                    assert traj is not None
                    errs = errors(traj, ref)
                    if not _error_ok(tau, errs, dis):
                        raise RuntimeError(
                            f"accuracy failure on cal_case={cid} tau={tau} route={route} mode={mode}: "
                            f"errs={errs} dis={dis}"
                        )
                    load_ms = float(meta["companion_load_ns"]) * 1e-6
                    ws_ms = float(meta["workspace_create_ns"]) * 1e-6
                    pfx_ms = float(meta["cpu_prefix_ns"]) * 1e-6
                    gpu_ms = float(meta["gpu_suffix_ns"]) * 1e-6
                    td_ms = float(meta["teardown_ns"]) * 1e-6
                    runs.append({
                        "total_ms": round(float(meta["seconds"]) * 1e3, 6),
                        "companion_load_ms": round(load_ms, 6),
                        "workspace_create_ms": round(ws_ms, 6),
                        "init_ms": round(load_ms + ws_ms, 6),
                        "cpu_prefix_ms": round(pfx_ms, 6),
                        "gpu_suffix_ms": round(gpu_ms, 6),
                        "teardown_ms": round(td_ms, 6),
                        "accepted_steps": int(meta["counters"]["accepted_steps"]),
                        "rejected_steps": int(meta["counters"]["rejected_steps"]),
                        "rhs_evals": int(meta["counters"]["rhs_evals"]),
                        "linear_factorizations": int(meta["counters"]["linear_factorizations"]),
                        "h2d_count": int(meta["h2d_count"]),
                        "d2h_count": int(meta["d2h_count"]),
                        **{k: meta[k] for k in ("launch_count", "gpu", "handoff_occurred",
                            "fallback_triggered", "gpu_error_fallbacks", "cpu_prefix_steps", "gpu_suffix_steps")},
                        "errors_l2_wrms": [float(e) for e in errs],
                        "traj_sha256": str(meta["traj_sha256"]),
                    })
                mode_stats[mode] = {
                    "median_total_ms": round(statistics.median(r["total_ms"] for r in runs), 3),
                    "min_total_ms": round(min(r["total_ms"] for r in runs), 3),
                    "max_total_ms": round(max(r["total_ms"] for r in runs), 3),
                    "median_companion_load_ms": round(statistics.median(r["companion_load_ms"] for r in runs), 3),
                    "median_workspace_create_ms": round(statistics.median(r["workspace_create_ms"] for r in runs), 3),
                    "median_init_ms": round(statistics.median(r["init_ms"] for r in runs), 3),
                    "median_cpu_prefix_ms": round(statistics.median(r["cpu_prefix_ms"] for r in runs), 3),
                    "median_gpu_suffix_ms": round(statistics.median(r["gpu_suffix_ms"] for r in runs), 3),
                    "median_teardown_ms": round(statistics.median(r["teardown_ms"] for r in runs), 3),
                    "gpu_used_count": sum(1 for r in runs if r["gpu"]),
                    "handoff_count": sum(1 for r in runs if r["handoff_occurred"]),
                    "all_repeats_accurate": True,
                    "runs": runs,
                }
            cpu_runs = mode_stats["cpu-abstain"]["runs"]
            ser_runs = mode_stats["serial-gpu"]["runs"]
            ovl_runs = mode_stats["overlap-cowork"]["runs"]
            c_lo = min(r["total_ms"] for r in cpu_runs)
            c_med = statistics.median(r["total_ms"] for r in cpu_runs)
            c_hi = max(r["total_ms"] for r in cpu_runs)
            i_hi = max(r["init_ms"] for r in ser_runs)
            g_hi = max(r["gpu_suffix_ms"] for r in ser_runs)
            d_hi = max(r["teardown_ms"] for r in ser_runs)
            s_sum_hi = i_hi + g_hi + d_hi
            s_tot_hi = max(r["total_ms"] for r in ser_runs)
            o_tot_hi = max(r["total_ms"] for r in ovl_runs)
            rows.append({
                "cell_id": f"cal-{cid}:{tau:.0e}",
                "cal_case": cid,
                "model": sp["model"],
                "dim": sp["dim"],
                "kernel_family": sp["kernel_family"],
                "tau": tau,
                "route": route,
                "rtol": rtol,
                "atol": atol,
                "disagreement_l2_wrms": [float(d) for d in dis],
                "selection_trace": search_trace,
                "cpu_abstain": mode_stats["cpu-abstain"],
                "serial_gpu": mode_stats["serial-gpu"],
                "overlap_cowork": mode_stats["overlap-cowork"],
                "bounds_ms": {
                    "C_lo_ms": round(c_lo, 6),
                    "C_median_ms": round(c_med, 6),
                    "C_hi_ms": round(c_hi, 6),
                    "I_hi_ms": round(i_hi, 6),
                    "G_hi_ms": round(g_hi, 6),
                    "D_hi_ms": round(d_hi, 6),
                    "serial_component_sum_hi_ms": round(s_sum_hi, 6),
                    "serial_total_hi_ms": round(s_tot_hi, 6),
                    "overlap_total_hi_ms": round(o_tot_hi, 6),
                },
                "diagnostic_serial_over_cpu_ratio": round(mode_stats["serial-gpu"]["median_total_ms"] / max(1e-6, c_med), 4),
                "diagnostic_overlap_over_cpu_ratio": round(mode_stats["overlap-cowork"]["median_total_ms"] / max(1e-6, c_med), 4),
            })
            print(
                f"CAL cal={cid} dim={sp['dim']} tau={tau:.0e} route={route} rtol={rtol:.0e} "
                f"cpu_lo={c_lo:.2f}ms I_hi={i_hi:.2f} G_hi={g_hi:.2f} D_hi={d_hi:.2f} "
                f"ovl_hi={o_tot_hi:.2f}ms"
            )

    host_end = check_host()
    official_valid = (
        (not force_diagnostic)
        and bool(host_start["host_dedicated"])
        and bool(host_end["host_dedicated"])
    )
    model_summary = evaluate_cost_envelope_models(rows, margin=COST_MARGIN)
    negative_refs: list[str] = []
    if (N06_DIR / "COLD_INIT_PROFILE.json").exists():
        negative_refs.append("research/mosaic_v10q_qualification/N06/COLD_INIT_PROFILE.json")
    if official_valid and (N06_DIR / "COST_DIAGNOSTIC_CONTENDED.json").exists():
        negative_refs.append("research/mosaic_v10q_qualification/N06/COST_DIAGNOSTIC_CONTENDED.json")

    payload: dict[str, Any] = {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N06",
        "host_class": "dedicated_host" if official_valid else "shared_host",
        "diagnostic_mode": "dedicated_official" if official_valid else "shared_cpu_diagnostic",
        "host_dedicated": bool(official_valid),
        "official_cost_calibration_valid": bool(official_valid),
        "routing_policy_frozen": False,
        "cost_envelope_margin": COST_MARGIN,
        "admissible_cell_count": model_summary["admissible_cell_count"],
        "accuracy_verified_run_count": len(rows) * 9,
        "note": (
            "Official dedicated-host Branch B cost envelope calibration (§4.2 disjoint grid, 0.8 margin, LOCO 95% Student-t PI)."
            if official_valid
            else "DIAGNOSTIC ONLY under shared_host contention (shared_cpu_diagnostic). Must NOT be used to freeze routing constants, extrapolate to dedicated hardware, or mislabel contention as scientific refutation."
        ),
        "disjointness": disjoint_info,
        "host_check_start": dict(host_start),
        "host_check_end": dict(host_end),
        "binary_sha256": _sha256_file(BINARY),
        "cuda_lib_sha256": _sha256_file(CUDA_LIB),
        "negative_experiments_preserved": negative_refs,
        "cost_model_summary": model_summary,
        "cells": rows,
    }
    return payload, host_end


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--diagnostic", action="store_true", help="Force shared_cpu_diagnostic output (never writes COST.json)")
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
        if hc["host_dedicated"]:
            cost = json.loads((N06_DIR / "COST.json").read_text(encoding="utf-8"))
            assert cost["host_dedicated"] is True and cost["official_cost_calibration_valid"] is True
            assert cost["host_check_start"]["host_dedicated"] is True
            assert cost["host_check_end"]["host_dedicated"] is True
            assert cost["disjointness"]["sha_overlap_count"] == 0
            assert len(cost["cells"]) == 12
            assert cost["accuracy_verified_run_count"] == 108
            assert all(c["bounds_ms"]["G_hi_ms"] > 0.0 for c in cost["cells"])
            assert "cost_model_summary" in cost
            assert set(cost["cost_model_summary"]["family_models"]) == {"pcr_rodas5p_1d", "erk2d_dense_halo"}
        else:
            dg = json.loads((N06_DIR / "COST_DIAGNOSTIC_CONTENDED.json").read_text(encoding="utf-8"))
            assert dg["host_dedicated"] is False and dg["official_cost_calibration_valid"] is False
            assert dg["diagnostic_mode"] == "shared_cpu_diagnostic"
            assert dg["routing_policy_frozen"] is False
            assert "host_check_end" in dg and "host_check_end" not in dg["host_check_start"]
            assert dg["disjointness"]["sha_overlap_count"] == 0
            assert len(dg["cells"]) == 12
            assert dg["accuracy_verified_run_count"] == 108
            assert all(c["bounds_ms"]["G_hi_ms"] > 0.0 for c in dg["cells"])
            assert set(dg["cost_model_summary"]["family_models"]) == {"pcr_rodas5p_1d", "erk2d_dense_halo"}
            assert not (N06_DIR / "COST.json").exists()
        print("VERIFY N06 artifacts OK host_class=", hc["host_class"])
        return

    if (N06_DIR / "NODE_CLOSEOUT.json").exists():
        ap.error("Q-N06 is closed. Use benchmarks.shared_probe with a new output directory.")
    disjoint_info = check_disjoint_refs()
    host_start = check_host()
    ov = verify_overlap_continuity()
    (N06_DIR / "OVERLAP_CONTINUITY.json").write_text(json.dumps(ov, indent=2) + "\n", encoding="utf-8")
    payload, host_end = run_cost_calibration(
        dict(host_start), disjoint_info, force_diagnostic=args.diagnostic
    )
    host_record = {**host_start, "host_check_end": host_end}
    (N06_DIR / "HOST_CHECK.json").write_text(json.dumps(host_record, indent=2) + "\n", encoding="utf-8")
    if payload["official_cost_calibration_valid"]:
        (N06_DIR / "COST.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            "N06 BRANCH_B_DEDICATED_OFFICIAL admissible_cells=",
            payload["admissible_cell_count"],
        )
    else:
        (N06_DIR / "COST_DIAGNOSTIC_CONTENDED.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(
            "N06 SHARED_HOST_DIAGNOSTIC loadavg=",
            host_start["loadavg_1m"],
            host_start["loadavg_5m"],
            "admissible_cells=",
            payload["admissible_cell_count"],
        )


if __name__ == "__main__":
    main()
