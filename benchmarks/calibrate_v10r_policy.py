"""Disjoint half-axis CPU calibration per VALIDATION_PROTOCOL §4.2 (M10R-N01).

Never reads confirmation-grid references. Uses independent sparse Radau/BDF references
on the half-axis calibration grids (Brusselator 256/1024, Gray-Scott 16x16, Allen-Cahn 32x32).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .qualification import errors
from .reaction_reference import problem

CAL_CASES = (
    ("brusselator", 256),
    ("brusselator", 1024),
    ("gray_scott", 512),
    ("allen_cahn", 1024),
)
TARGETS = (1e-4, 1e-6, 1e-8)


def canonical_policy_sha256(policy: dict) -> str:
    body = {k: v for k, v in policy.items() if k != "policy_sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _error_ok(tau: float, errs: list[float], dis: list[float]) -> bool:
    return (
        len(errs) == 2
        and len(dis) == 2
        and all(
            math.isfinite(e)
            and math.isfinite(d)
            and e >= 0.0
            and d >= 0.0
            and e - d > 0.0
            and d <= tau / 100.0
            and e + d <= tau
            for e, d in zip(errs, dis, strict=True)
        )
    )


def select_tolerance(tau: float, candidates: list[dict]) -> dict | None:
    """Pick the largest rtol for a single route where all 3 repeats satisfy §3 bounds."""
    routes = {c.get("route") for c in candidates if "route" in c}
    if len(routes) > 1:
        raise ValueError("select_tolerance expects single-route candidates")
    eligible = []
    for c in candidates:
        if c.get("repeats_ok") != 3 or c.get("outputs", 101) != 101:
            continue
        med = c.get("median_s")
        if not isinstance(med, (int, float)) or not math.isfinite(med) or med <= 0.0:
            continue
        if _error_ok(tau, c.get("errors", []), c.get("disagreement", [])):
            eligible.append(c)
    if not eligible:
        return None
    return max(eligible, key=lambda c: c["rtol"])


def _ensure_cal_references(ref_dir: Path) -> dict[str, str]:
    ref_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for idx, (model, n) in enumerate(CAL_CASES):
        y, rhs, pattern, t = problem(model, n)
        for method in ("Radau", "BDF"):
            out_path = ref_dir / f"cal-{idx}-{method}.npy"
            if out_path.is_file():
                arr = np.load(out_path, allow_pickle=False)
            else:
                sol = solve_ivp(
                    rhs,
                    (0.0, float(t[-1])),
                    y,
                    t_eval=t,
                    rtol=1e-12,
                    atol=1e-14,
                    method=method,
                    jac_sparsity=pattern,
                )
                if not sol.success or sol.y.shape != (n, 101) or not np.isfinite(sol.y).all():
                    raise RuntimeError(f"cal reference failed for {model} {n} {method}: {sol.message}")
                arr = sol.y.T.copy()
                np.save(out_path, arr, allow_pickle=False)
            hashes[f"{idx}-{method}"] = hashlib.sha256(arr.tobytes()).hexdigest()
    return hashes


def _run_driver(binary: Path, case_idx: int, route: str, rtol: float, atol: float, y0: np.ndarray, rhs, ref: np.ndarray) -> dict:
    proc = subprocess.run(
        [str(binary), "cal", str(case_idx), route, f"{rtol:.16g}", f"{atol:.16g}"],
        input=y0.tobytes(),
        capture_output=True,
        timeout=120,
        check=True,
    )
    meta = json.loads(proc.stderr.decode("utf-8"))
    arr = np.frombuffer(proc.stdout, dtype=np.float64).reshape(102, y0.size)
    if not np.allclose(arr[0], rhs(0.0, y0), rtol=1e-12, atol=1e-10) or not np.array_equal(arr[1], ref[0]):
        raise ValueError("cal initial state or stencil mismatch")
    return {
        "errors": errors(arr[1:], ref),
        "outputs": 101,
        **meta,
    }


def calibrate(binary: Path, cal_ref_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_hashes = _ensure_cal_references(cal_ref_dir)
    input_hashes: dict[str, str] = {}
    selected: dict[str, dict] = {}
    all_rows: list[dict] = []
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    binary_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()

    for idx, (model, n_cal) in enumerate(CAL_CASES):
        y0, rhs, _, t_grid = problem(model, n_cal)
        input_hashes[f"{idx}"] = hashlib.sha256(y0.tobytes() + t_grid.tobytes()).hexdigest()
        ref = np.load(cal_ref_dir / f"cal-{idx}-Radau.npy", allow_pickle=False)
        bdf = np.load(cal_ref_dir / f"cal-{idx}-BDF.npy", allow_pickle=False)
        dis = errors(bdf, ref)
        routes = ("RODAS5P_BANDED",) if idx < 2 else ("DOPRI5", "TSIT5")

        for tau in TARGETS:
            route_winners: list[dict] = []
            for route in routes:
                candidates: list[dict] = []
                for k in range(7):
                    rtol = tau * (0.1 ** k)
                    atol = rtol / 100.0
                    runs = []
                    for rep in range(3):
                        row = _run_driver(binary, idx, route, rtol, atol, y0, rhs, ref)
                        row.update(
                            cal_cell=[model, n_cal, tau],
                            host="diagnostic_only",
                            route=route,
                            rtol=rtol,
                            atol=atol,
                            repeat=rep,
                            disagreement=dis,
                        )
                        all_rows.append(row)
                        runs.append(row)
                    max_errs = [max(r["errors"][0] for r in runs), max(r["errors"][1] for r in runs)]
                    ok_count = sum(
                        1
                        for r in runs
                        if r["outputs"] == 101 and _error_ok(tau, r["errors"], dis)
                    )
                    med_s = statistics.median(r["solver_seconds"] for r in runs)
                    candidates.append(
                        {
                            "route": route,
                            "rtol": rtol,
                            "atol": atol,
                            "errors": max_errs,
                            "disagreement": dis,
                            "outputs": 101,
                            "median_s": med_s,
                            "repeats_ok": ok_count,
                            "linear_factorizations": int(statistics.median(r["linear_factorizations"] for r in runs)),
                            "rhs_evals": int(statistics.median(r["rhs_evals"] for r in runs)),
                        }
                    )
                    if ok_count == 3:
                        # Largest rtol passing all 3 repeats found for this route.
                        break
                winner = select_tolerance(tau, candidates)
                if winner is not None:
                    route_winners.append(winner)
            if not route_winners:
                raise RuntimeError(f"No eligible calibration tolerance for {model} n_cal={n_cal} tau={tau}")
            # Minimum median elapsed time; tie-break by route ID alphabetically.
            best = min(route_winners, key=lambda c: (c["median_s"], c["route"]))
            selected[f"{idx}:{tau:.0e}"] = best

    policy = {
        "schema_version": 1,
        "plan_id": "MOSAIC-V10R-PROMOTE-20261225",
        "node_id": "M10R-N01",
        "host": "diagnostic_only",
        "protocol_scope": "Arm-A-only pre-N06 disjoint half-grid calibration (not full two-arm §4.2 AB/BA)",
        "git_commit": git_commit,
        "binary_sha256": binary_sha256,
        "disjoint_from_confirmation": True,
        "confirmation_references_accessed": False,
        "calibration_cases": [list(c) for c in CAL_CASES],
        "calibration_input_sha256": input_hashes,
        "calibration_reference_sha256": ref_hashes,
        "selected": selected,
    }
    policy["policy_sha256"] = canonical_policy_sha256(policy)

    (out_dir / "calibration_runs.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in all_rows),
        encoding="utf-8",
    )
    (out_dir / "CALIBRATION_POLICY.json").write_text(
        json.dumps(policy, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("cal_ref_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    policy = calibrate(args.binary, args.cal_ref_dir, args.out_dir)
    print(json.dumps({"policy_sha256": policy["policy_sha256"], "cells": len(policy["selected"])}))


if __name__ == "__main__":
    main()
