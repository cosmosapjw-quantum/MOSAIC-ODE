"""Recompute the cold single-IVP timing criterion. Never issues a release."""

from collections import defaultdict
import math
import numpy as np
from .reaction_reference import CASES

CELLS = tuple((model, n, tau) for model, n in CASES for tau in (1e-4, 1e-6, 1e-8))


def errors(trajectory, ref):
    if (
        trajectory.shape != ref.shape
        or ref.ndim != 2
        or ref.shape[0] != 101
        or not ref.shape[1]
    ):
        raise ValueError("incomplete trajectory")
    if not np.isfinite(ref).all() or not np.isfinite(trajectory).all():
        raise ValueError("nonfinite trajectory")
    diff = trajectory - ref
    scale = np.maximum(1.0, np.max(np.abs(ref), axis=0))
    denominator = np.linalg.norm(ref)
    if not 0 < denominator < math.inf:
        raise ValueError("invalid reference")
    return [
        float(np.linalg.norm(diff) / denominator),
        float(np.sqrt(np.mean((diff / scale) ** 2, axis=1)).max()),
    ]


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def matching(tau, a, b, d):
    if not all(numeric(x) and x >= 0 for x in (tau, a, b, d)):
        return False
    lo = min(a, b) - d
    hi = max(a, b) + d
    return lo > 0 and hi <= tau and d <= tau / 100 and hi / lo <= 1.25


def assess(rows):
    """One input row per pair. Reject malformed, repeated or mixed campaigns."""
    pairs = {}
    processes = set()
    failures = []
    policy = None
    for pos, row in enumerate(rows):
        try:
            cell = tuple(row["cell"])
            i = row["block"]
            if (
                cell not in CELLS
                or type(i) != int
                or not 0 <= i < 15
                or (cell, i) in pairs
            ):
                raise ValueError("unexpected or duplicate pair")
            if (
                row["order"] != ("AB" if i % 2 == 0 else "BA")
                or row["phase"] != "cold_single_ivp"
                or row["host"] != "dedicated_host"
            ):
                raise ValueError("order, timing boundary or host")
            if (
                not row["policy_sha256"]
                or len(bytes.fromhex(row["policy_sha256"])) != 32
            ):
                raise ValueError("missing policy")
            if policy is None:
                policy = row["policy_sha256"]
            if policy != row["policy_sha256"]:
                raise ValueError("mixed policies")
            a, b = row["A"], row["B"]
            for arm in (a, b):
                if (
                    not numeric(arm["seconds"])
                    or not 0 < arm["seconds"] <= 120
                    or arm["outputs"] != 101
                ):
                    raise ValueError("time or trajectory")
                if not all(
                    arm[field] is True
                    for field in (
                        "complete",
                        "empty_cache",
                        "initialization_included",
                        "synchronized",
                    )
                ):
                    raise ValueError("ineligible execution")
                if (
                    not isinstance(arm["process"], str)
                    or not arm["process"]
                    or arm["process"] in processes
                ):
                    raise ValueError("process reuse")
                processes.add(arm["process"])
            if a["gpu"] is not False or type(b["gpu"]) != bool:
                raise ValueError("invalid arm")
            if not all(
                matching(cell[2], a[key], b[key], row["disagreement"][key])
                for key in ("l2", "wrms")
            ):
                raise ValueError("unmatched")
            pairs[cell, i] = (
                math.log(a["seconds"]) - math.log(b["seconds"]),
                a["seconds"] - b["seconds"],
                b["gpu"],
            )
        except (KeyError, IndexError, ValueError, TypeError, OverflowError) as exc:
            failures.append([pos, str(exc)])
    missing = [
        [list(cell), i] for cell in CELLS for i in range(15) if (cell, i) not in pairs
    ]
    result = dict(passed=False, valid=len(pairs), missing=missing, failures=failures)
    if failures or missing:
        return result
    data = np.array([[pairs[c, i] for i in range(15)] for c in CELLS])
    logs = data[:, :, 0]
    rng = np.random.Generator(np.random.PCG64(20261214))
    draw = rng.integers(0, 15, size=(10000, 12, 15))
    samples = logs[np.arange(12)[:, None], draw].mean(axis=(1, 2))
    if np.max(np.abs(logs)) > 700:
        result["failures"].append(["campaign", "unrepresentable speed ratio"])
        return result
    low, high = np.percentile(np.exp(samples), [2.5, 97.5], method="linear")
    families = defaultdict(list)
    for (model, _, _), row in zip(CELLS, logs):
        families[model].append(row.mean())
    ratios = {k: math.exp(np.mean(v)) for k, v in families.items()}
    gpu = int(data[:, :, 2].sum())
    result.update(
        passed=bool(low > 1 and min(ratios.values()) >= 1 and gpu > 0),
        speed=math.exp(logs.mean()),
        families=ratios,
        ci95=[float(low), float(high)],
        gpu_pairs=gpu,
        mean_saved_ms_by_cell=(1000 * data[:, :, 1].mean(axis=1)).tolist(),
    )
    return result
