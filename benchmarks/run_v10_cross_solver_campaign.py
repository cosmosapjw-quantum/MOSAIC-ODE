"""Collect diagnostic CPU trajectories. Do not synthesize absent GPU timings."""

import argparse
import json
import subprocess
from functools import partial
from pathlib import Path

import numpy as np

from .qualification import CELLS, errors
from .reaction_reference import CASES, problem
from .result_store import Rejected, Store, materialize


def _solve(directory, i, tau, y, n, rhs, data, diagnostic):
    ref, bdf = [
        np.load(directory / "references" / f"{i}-{m}.npy") for m in ("Radau", "BDF")
    ]
    data = {**data, "disagreement": errors(bdf, ref)}
    p = subprocess.run(
        [directory / "mosaic_cohort_cpu", str(i), str(tau)],
        input=y.tobytes(),
        capture_output=True,
        timeout=120,
        check=True,
    )
    array = np.frombuffer(p.stdout, dtype=np.float64).reshape(102, n)
    if not np.allclose(
        array[0], rhs(0, y), rtol=1e-12, atol=1e-10
    ) or not np.array_equal(array[1], ref[0]):
        raise ValueError("initial state or stencil mismatch")
    data.update(
        errors=errors(array[1:], ref),
        solver_seconds=float(p.stderr),
        outputs=101,
    )
    if not np.isfinite(data["solver_seconds"]) or data["solver_seconds"] <= 0:
        raise ValueError("invalid elapsed time")
    if diagnostic and any(
        e + d > tau or d > tau / 100
        for e, d in zip(data["errors"], data["disagreement"])
    ):
        raise Rejected({**data, "failure": "target_miss"})
    return data


def run(directory, *, store=None, refs=None):
    for model, n, tau in CELLS:
        i = CASES.index((model, n))
        y, rhs, _, _ = problem(model, n)
        data = {
            "cell": [model, n, tau],
            "host": "diagnostic_only",
            "route": "RODAS5P_BANDED" if i < 2 else "DOPRI5",
            "rtol": tau,
            "atol": tau / 100,
        }

        solve = partial(
            _solve, directory, i, tau, y, n, rhs, data, store is not None
        )
        options = {
            "problem": model,
            "n": n,
            "method": data["route"],
            "rtol": tau,
            "atol": tau / 100,
            "seed": None,
            "timeout": 120,
        }
        inputs = {
            "initial": y.tobytes(),
            "solver": directory / "mosaic_cohort_cpu",
            **{m: directory / "references" / f"{i}-{m}.npy" for m in ("Radau", "BDF")},
        }
        try:
            data = materialize(store, refs, options, inputs, solve)
            if store is not None:
                data = {**data, "reused_timing": store.last_hit}
        except Rejected as exc:
            data = exc.row
        except (ValueError, subprocess.SubprocessError) as e:
            data["failure"] = str(e)
        yield data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--store",
        type=Path,
        help="reuse diagnostic cells only, never for timing qualification",
    )
    args = parser.parse_args()
    store = Store(args.store) if args.store else None
    refs = {}
    for row in run(args.directory, store=store, refs=refs):
        print(json.dumps(row, allow_nan=False), flush=True)
    if store:
        store.publish(args.store / "cohort.json", refs, purpose="diagnostic_only")
