"""Independent sparse method-of-lines references for the four frozen cells."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp

from benchmarks.result_store import DEFAULT, Store, locked

CASES = (
    ("brusselator", 512),
    ("brusselator", 2048),
    ("gray_scott", 2048),
    ("allen_cahn", 4096),
)


def problem(model, n):
    m = (
        n // 2
        if model == "brusselator"
        else int(np.sqrt(n // (2 if model == "gray_scott" else 1)))
    )
    line = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(m, m), format="lil")
    x = np.arange(1, m + 1, dtype=float) / (m + 1)
    if model == "brusselator":
        diffusion = sparse.kron(0.02 * (m + 1) ** 2 * line, sparse.eye(2), format="csr")
        initial = np.column_stack(
            [1 + np.sin(2 * np.pi * x), 3 * np.ones_like(x)]
        ).ravel()
        boundary = np.zeros(n)
        boundary[:2] = boundary[-2:] = 0.02 * (m + 1) ** 2 * np.array([1, 3])

        def rhs(t, y):
            u, v = y[::2], y[1::2]
            f = diffusion @ y + boundary
            f[::2] += 1 + u * u * v - 4 * u
            f[1::2] += 3 * u - u * u * v
            return f
    elif model == "gray_scott":
        line[0, 0] = line[-1, -1] = -1.0
        lap = sparse.kronsum(line.tocsr(), line.tocsr())
        diffusion = sparse.kron(
            (m + 1) ** 2 * lap, sparse.diags([2e-5, 1e-5]), format="csr"
        )
        inside = np.add.outer((x - 0.5) ** 2, (x - 0.5) ** 2).ravel() < 0.15**2
        initial = np.column_stack([1 - 0.5 * inside, 0.25 * inside]).ravel()

        def rhs(t, y):
            u, v = y[::2], y[1::2]
            f = diffusion @ y
            f[::2] += 0.03 * (1 - u) - u * v * v
            f[1::2] += u * v * v - 0.092 * v
            return f
    elif model == "allen_cahn":
        line[0, -1] = line[-1, 0] = 1
        diffusion = (
            0.05**2
            * (m / 2) ** 2
            * sparse.kronsum(line.tocsr(), line.tocsr(), format="csr")
        )
        x = -1 + np.arange(1, m + 1) * 2 / m
        initial = np.tanh(
            (0.5 - np.sqrt(np.add.outer(x * x, x * x))) / (0.05 * np.sqrt(2))
        ).ravel()

        def rhs(t, y):
            return diffusion @ y + y - y**3
    else:
        raise ValueError(model)
    if initial.size != n:
        raise ValueError(n)
    pattern = abs(diffusion)
    if model != "allen_cahn":
        pattern += sparse.kron(sparse.eye(n // 2), np.ones((2, 2)), format="csr")
    return (
        initial,
        rhs,
        pattern,
        np.linspace(0, 100 if model == "gray_scott" else 10, 101),
    )


def reference(index, method, path, *, store=None):
    model, n = CASES[index]
    y, f, pattern, t = problem(model, n)

    path = Path(path)
    if path.suffix != ".npy":
        path = Path(str(path) + ".npy")
    path = path.parent.resolve() / path.name
    store = store or Store()
    options = {
        "problem": model,
        "n": n,
        "method": method,
        "seed": None,
        "atol": 1e-14,
        "rtol": 1e-12,
    }

    def solve():
        sol = solve_ivp(
            f,
            (0, t[-1]),
            y,
            # The IC is prescribed. Some BDF interpolants round even at t0.
            # Only request unknown values and prepend the exact supplied IC.
            t_eval=t[1:],
            rtol=1e-12,
            atol=1e-14,
            method=method,
            jac_sparsity=pattern,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        if (sol.y.shape != (n, t.size - 1) or not np.array_equal(sol.t, t[1:])
                or not np.isfinite(sol.y).all()):
            raise ValueError("reference output mismatch")
        return np.vstack((y, sol.y.T))

    def check(a):
        if a.shape != (101, n) or not np.array_equal(a[0], y):
            raise ValueError("reference grid mismatch")

    with locked(path.with_suffix(".npy.lock")):
        if path.exists() and not path.is_symlink():
            raise FileExistsError(
                f"preserving original trajectory {path}; use a new alias"
            )
        ref = store.run(
            options,
            {"initial": y.tobytes(), "grid": t.tobytes()},
            solve,
            array=True,
            check=check,
        )
        target = Path(ref["path"])
        if path.is_symlink() and path.resolve() != target:
            raise FileExistsError(f"different reference at {path}; use a new alias")
        if not path.is_symlink():
            path.symlink_to(os.path.relpath(target, path.parent))
        return ref


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int, choices=range(4))
    p.add_argument("method", choices=("Radau", "BDF"))
    p.add_argument("path")
    p.add_argument("--store", type=Path, default=DEFAULT)
    p.add_argument(
        "--independent",
        action="store_true",
        help="compute a fresh uncached reference run",
    )
    args = p.parse_args()
    print(
        json.dumps(
            reference(
                args.index,
                args.method,
                args.path,
                store=Store(args.store, independent=args.independent),
            )
        )
    )
