"""Evaluate all 12 confirmation cells using a frozen M10R-N01 calibration policy (no retuning)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from .calibrate_v10r_policy import _error_ok, canonical_policy_sha256
from .qualification import CELLS, errors
from .reaction_reference import CASES, problem


def run_confirmation(binary: Path, confirm_ref_dir: Path, policy_path: Path, out_path: Path) -> list[dict]:
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    expected_sha = canonical_policy_sha256(policy)
    if policy["policy_sha256"] != expected_sha:
        raise ValueError("CALIBRATION_POLICY.json hash mismatch")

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
        proc = subprocess.run(
            [
                str(binary),
                "confirm",
                str(idx),
                spec["route"],
                f"{spec['rtol']:.16g}",
                f"{spec['atol']:.16g}",
            ],
            input=y0.tobytes(),
            capture_output=True,
            timeout=120,
            check=True,
        )
        meta = json.loads(proc.stderr.decode("utf-8"))
        arr = np.frombuffer(proc.stdout, dtype=np.float64).reshape(102, n)
        if not np.allclose(arr[0], rhs(0.0, y0), rtol=1e-12, atol=1e-10) or not np.array_equal(arr[1], ref[0]):
            raise ValueError(f"confirmation initial state or stencil mismatch for {model} {n}")
        errs = errors(arr[1:], ref)
        passed = _error_ok(tau, errs, dis)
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
                "reference_sha256": ref_hashes,
                "outputs": 101,
                "passed": passed,
                **meta,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("confirm_ref_dir", type=Path)
    parser.add_argument("policy_path", type=Path)
    parser.add_argument("out_path", type=Path)
    args = parser.parse_args()
    rows = run_confirmation(args.binary, args.confirm_ref_dir, args.policy_path, args.out_path)
    passed = sum(1 for r in rows if r["passed"])
    print(json.dumps({"passed": passed, "total": len(rows)}))
    if passed != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
