"""Disjoint half-axis CPU calibration v2 (M10P-N01) using unclipped dense explicit routes.

Calibration NEVER reads confirmation-grid references (`build-verify/references/`).
Confirmation runs as a separate explicit subcommand reading the frozen CALIBRATION_POLICY_V2.json.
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

from .calibrate_v10r_policy import CAL_CASES, TARGETS, _error_ok, canonical_policy_sha256, select_tolerance
from .qualification import CELLS, errors, matching
from .reaction_reference import CASES, problem


def _run_driver(
    binary: Path,
    mode: str,
    case_idx: int,
    route: str,
    rtol: float,
    atol: float,
    y0: np.ndarray,
    rhs,
    ref: np.ndarray,
) -> dict:
    proc = subprocess.run(
        [str(binary), mode, str(case_idx), route, f"{rtol:.16g}", f"{atol:.16g}"],
        input=y0.tobytes(),
        capture_output=True,
        timeout=120,
        check=True,
    )
    meta = json.loads(proc.stderr.decode("utf-8"))
    arr = np.frombuffer(proc.stdout, dtype=np.float64).reshape(102, y0.size)
    if not np.allclose(arr[0], rhs(0.0, y0), rtol=1e-12, atol=1e-10) or not np.array_equal(arr[1], ref[0]):
        raise ValueError(f"{mode} initial state or stencil mismatch for case {case_idx}")
    return {
        "errors": errors(arr[1:], ref),
        "outputs": 101,
        **meta,
    }


def _matching_ratio(e: float, d: float) -> float | None:
    if e - d <= 0.0:
        return None
    return (e + d) / (e - d)


def calibrate(binary: Path, cal_ref_dir: Path, out_dir: Path) -> dict:
    cal_resolved = cal_ref_dir.resolve()
    if cal_resolved.name == "references":
        raise ValueError("Refusing to calibrate on confirmation references directory!")
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_hashes: dict[str, str] = {}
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
        ref_hashes[f"{idx}-Radau"] = hashlib.sha256(ref.tobytes()).hexdigest()
        ref_hashes[f"{idx}-BDF"] = hashlib.sha256(bdf.tobytes()).hexdigest()
        dis = errors(bdf, ref)
        routes = ("RODAS5P_BANDED",) if idx < 2 else ("DOPRI5_DENSE", "TSIT5_DENSE")

        for tau in TARGETS:
            route_winners: list[dict] = []
            for route in routes:
                candidates: list[dict] = []
                for k in range(7):
                    rtol = tau * (0.1 ** k)
                    atol = rtol / 100.0
                    runs = []
                    for rep in range(3):
                        row = _run_driver(binary, "cal", idx, route, rtol, atol, y0, rhs, ref)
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
                            "accepted_steps": int(statistics.median(r["accepted_steps"] for r in runs)),
                            "cal_matching_ok": bool(
                                matching(tau, max_errs[0], max_errs[0], dis[0])
                                and matching(tau, max_errs[1], max_errs[1], dis[1])
                            ),
                            "cal_matching_ratios": [
                                _matching_ratio(max_errs[0], dis[0]),
                                _matching_ratio(max_errs[1], dis[1]),
                            ],
                        }
                    )
                    if ok_count == 3:
                        break
                winner = select_tolerance(tau, candidates)
                if winner is not None:
                    route_winners.append(winner)
            if not route_winners:
                raise RuntimeError(f"No eligible calibration tolerance for {model} n_cal={n_cal} tau={tau}")
            best = min(route_winners, key=lambda c: (c["median_s"], c["route"]))
            selected[f"{idx}:{tau:.0e}"] = best

    policy = {
        "schema_version": 2,
        "plan_id": "MOSAIC-V10P-PRODGRADE-20261226",
        "node_id": "M10P-N01",
        "host": "diagnostic_only",
        "protocol_scope": "Arm-A disjoint half-grid unclipped-dense calibration v2 (strict matching<=1.25 checked at confirmation)",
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

    (out_dir / "calibration_runs_v2.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in all_rows),
        encoding="utf-8",
    )
    (out_dir / "CALIBRATION_POLICY_V2.json").write_text(
        json.dumps(policy, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return policy


def confirm(binary: Path, confirm_ref_dir: Path, policy_path: Path, out_path: Path) -> list[dict]:
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    expected_sha = canonical_policy_sha256(policy)
    if policy["policy_sha256"] != expected_sha:
        raise ValueError("CALIBRATION_POLICY_V2.json hash mismatch")
    if policy.get("confirmation_references_accessed") is not False:
        raise ValueError("Policy violated disjoint calibration contract")

    cal_refs = set(policy["calibration_reference_sha256"].values())
    rows: list[dict] = []
    for model, n, tau in CELLS:
        idx = CASES.index((model, n))
        spec = policy["selected"][f"{idx}:{tau:.0e}"]
        y0, rhs, _, _ = problem(model, n)
        ref = np.load(confirm_ref_dir / f"{idx}-Radau.npy", allow_pickle=False)
        bdf = np.load(confirm_ref_dir / f"{idx}-BDF.npy", allow_pickle=False)
        ref_hashes = {
            "Radau": hashlib.sha256(ref.tobytes()).hexdigest(),
            "BDF": hashlib.sha256(bdf.tobytes()).hexdigest(),
        }
        if any(h in cal_refs for h in ref_hashes.values()):
            raise ValueError(f"confirmation reference collides with calibration set for {model} {n}")
        dis = errors(bdf, ref)
        run = _run_driver(binary, "confirm", idx, spec["route"], spec["rtol"], spec["atol"], y0, rhs, ref)
        errs = run["errors"]
        error_ok = _error_ok(tau, errs, dis)
        match_l2 = matching(tau, errs[0], errs[0], dis[0])
        match_wrms = matching(tau, errs[1], errs[1], dis[1])
        strict_passed = bool(match_l2 and match_wrms)
        rows.append(
            {
                "cell": [model, n, tau],
                "host": "diagnostic_only",
                "policy_sha256": expected_sha,
                "route": spec["route"],
                "rtol": spec["rtol"],
                "atol": spec["atol"],
                "errors": errs,
                "disagreement": dis,
                "matching_l2": match_l2,
                "matching_wrms": match_wrms,
                "matching_ratios": [
                    _matching_ratio(errs[0], dis[0]),
                    _matching_ratio(errs[1], dis[1]),
                ],
                "error_ok": error_ok,
                "passed": strict_passed,
                "reference_sha256": ref_hashes,
                "outputs": run["outputs"],
                "solver_seconds": run["solver_seconds"],
                "rhs_evals": run["rhs_evals"],
                "jacobian_evals": run["jacobian_evals"],
                "linear_factorizations": run["linear_factorizations"],
                "accepted_steps": run["accepted_steps"],
                "rejected_steps": run["rejected_steps"],
                "last_backward_error": run.get("last_backward_error", 0.0),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate")
    p_cal.add_argument("binary", type=Path)
    p_cal.add_argument("cal_ref_dir", type=Path)
    p_cal.add_argument("out_dir", type=Path)

    p_con = sub.add_parser("confirm")
    p_con.add_argument("binary", type=Path)
    p_con.add_argument("confirm_ref_dir", type=Path)
    p_con.add_argument("policy_path", type=Path)
    p_con.add_argument("out_path", type=Path)

    args = parser.parse_args()
    if args.cmd == "calibrate":
        policy = calibrate(args.binary, args.cal_ref_dir, args.out_dir)
        print(json.dumps({"policy_sha256": policy["policy_sha256"], "cells": len(policy["selected"])}))
    else:
        rows = confirm(args.binary, args.confirm_ref_dir, args.policy_path, args.out_path)
        passed = sum(1 for r in rows if r["passed"])
        error_ok = sum(1 for r in rows if r["error_ok"])
        print(json.dumps({"strict_matching_passed": passed, "error_ok": error_ok, "total": len(rows)}))


if __name__ == "__main__":
    main()
