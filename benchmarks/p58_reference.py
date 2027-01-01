"""Disjoint spatial scaling diagnostic, autonomous Dirichlet Brusselator."""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from benchmarks.reaction_reference import problem
from benchmarks.qualification import errors


def run(n, out):
    if n not in (1536, 2048, 3072, 4096, 6144, 7168, 8192, 10240, 12288, 14336, 16384):
        raise ValueError("outside diagnostic scope")
    y, f, pattern, sched = problem("brusselator", 2*n)
    results = []
    for method in ("BDF", "Radau"):
        path = out/f"{n}-{method}.npy"
        if not path.exists():
            t = time.monotonic()
            sol = solve_ivp(f, (0., 10.), y, t_eval=sched[1:], jac_sparsity=pattern,
                            rtol=1e-12, atol=1e-14, method=method)
            if not sol.success or not np.array_equal(sol.t, sched[1:]) or not np.isfinite(sol.y).all():
                raise RuntimeError(sol.message)
            with path.open("xb") as fh:
                np.save(fh, np.vstack([y, sol.y.T]))
            print(n, method, sol.nfev, sol.nlu, time.monotonic()-t, flush=True)
        results.append(np.load(path, allow_pickle=False))
    print(n, "disagreement", errors(*results), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), Path(sys.argv[2]))
