"""Small original-space factorial for the scalar BDF1 research facade."""

import argparse
import json
import time
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np

from weaveode.homotopy import continuation_newton
from weaveode.interaction import pairwise_log_cost_interaction
from weaveode.problems import PolynomialScalarProblem
from weaveode.telemetry import WorkCounter
from weaveode.topology import radius_components

from .qualification import errors, matching
from .result_store import Store, encode, materialize
from .run_integrated_benchmark import _refine_and_select, _score_grid


def measure(flags):
    y = 0.1
    h = 0.001
    ys = [y]
    work = WorkCounter()
    model = PolynomialScalarProblem(np.array([0.0, 0.0, 1.0]))
    costs = {"search": 0.0, "topology": 0.0, "continuation": 0.0, "refinement": 0.0}
    begin = time.perf_counter()
    for _ in range(100):
        t = time.perf_counter()
        pred = y + h * y * y
        grid = np.array([pred, pred + 0.002, pred - 0.002])
        if "E" in flags:
            grid = np.linspace(pred - 0.016, pred + 0.016, 33)
            work.eess_candidate_evaluations += len(grid)
        scores = _score_grid(
            grid, y, h, model.coefficients, work, atol=1e-10, rtol=1e-8
        )
        indices = np.argsort(scores, kind="stable")[:3]
        costs["search"] += time.perf_counter() - t
        t = time.perf_counter()
        if "T" in flags:
            labels = radius_components(grid[indices, None], 0.0015)
            indices = indices[np.unique(labels, return_index=True)[1]]
            work.topology_evaluations += 1
        costs["topology"] += time.perf_counter() - t
        t = time.perf_counter()
        seeds = grid[indices]
        if "H" in flags:
            roots = []
            for seed in seeds:
                trace = continuation_newton(
                    lambda x, p, seed=seed, y=y: (
                        x - ((1 - p) * seed + p * (y + h * x * x))
                    ),
                    [seed],
                    [0.0, 0.5, 1.0],
                    jacobian=lambda x, p: np.array([[1 - 2 * p * h * x[0]]]),
                    tol=1e-14,
                )
                work += trace.work
                if trace.converged:
                    roots.append(trace.states[-1, 0])
            seeds = np.array(roots)
        costs["continuation"] += time.perf_counter() - t
        t = time.perf_counter()
        y, residual = _refine_and_select(
            model,
            y,
            h,
            seeds,
            pred,
            work,
            atol=1e-10,
            rtol=1e-8,
            certification_tol=1e-6,
        )
        if not (
            residual <= 1e-6
            and abs(y - ys[-1] - h * y * y) < 1e-13
            and abs(y - pred) < 0.001
        ):
            raise ArithmeticError("scalar gate")
        ys.append(y)
        costs["refinement"] += time.perf_counter() - t
    wall = time.perf_counter() - begin
    return {
        "seconds": wall,
        "components": costs,
        "work": asdict(work),
        "errors": errors(
            np.array(ys)[:, None], (1 / (10 - h * np.arange(101)))[:, None]
        ),
    }


def run(*, store=None, refs=None):
    measurements = {}
    for size in range(4):
        for subset in combinations("TEH", size):
            flags = "B" + "".join(subset)
            try:
                options = {
                    "problem": "quadratic_ablation",
                    "method": flags,
                    "seed": None,
                    "rtol": 1e-8,
                    "atol": 1e-10,
                    "h": 0.001,
                    "steps": 100,
                    "certification_tol": 1e-6,
                }
                measurements[flags] = materialize(
                    store,
                    refs,
                    options,
                    {"initial": encode(0.1)},
                    lambda flags=flags: measure(flags),
                )
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                measurements[flags] = {"failure": str(exc)}
    scores = {}
    for a, b in combinations("TEH", 2):
        cases = [measurements[k] for k in ("B", "B" + a, "B" + b, "B" + a + b)]
        if all("errors" in c for c in cases) and all(
            matching(1e-4, min(e), max(e), 0.0)
            for e in zip(*(c["errors"] for c in cases))
        ):
            scores[a + b] = pairwise_log_cost_interaction(
                *(c["seconds"] for c in cases)
            )
    result = {
        "scope": "Python scalar y'=y^2, 101 points, diagnostic_only, one observation per combination",
        "measurements": measurements,
        "pairwise_log_cost_interaction": scores,
        "unavailable": {
            k: "no shared native trajectory driver for these modules"
            for k in ("BWM", "BGETH", "BGETHMW", "BAGETHMW")
        },
        "default": "classical_cpu",
        "pruned": [],
    }
    if store is not None:
        result["cache_summary"] = {
            "hits": store.hits,
            "misses": store.misses,
            "reused_keys": sorted(store.reused_keys),
            "note": "cached diagnostic timings reused" if store.hits else "all diagnostic observations fresh",
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", type=Path, help="reuse diagnostic observations only")
    args = parser.parse_args()
    store = Store(args.store) if args.store else None
    refs = {}
    result = run(store=store, refs=refs)
    if store:
        store.publish(args.store / "interactions.json", refs, purpose="diagnostic_only")
    print(json.dumps(result, allow_nan=False, indent=2))
