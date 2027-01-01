"""Fixed-step RODAS5P factor reuse diagnostic, never a campaign runner."""
import json
import os
import platform
from time import perf_counter_ns

import numpy as np
import scipy
from scipy.integrate import solve_ivp

from benchmarks import step_oracle as o
from benchmarks.reaction_reference import problem
from benchmarks.recovery_schur import Schur


def step(t, y, h, cuts):
    # Autonomous Brusselator. Both paths pay for pivot checks and all residuals.
    ab = o.brusselator_1d_jac_ab(y, 1 / (o._RODAS_GAMMA * h))[2]
    op = Schur(ab, cuts)
    u = np.zeros((8, y.size))
    for s in range(8):
        ys = y + o._RODAS_A[s, :s] @ u[:s]
        b = o.brusselator_1d_rhs(t + h*o._RODAS_C[s], ys)
        b += (o._RODAS_C_MAT[s, :s]/h) @ u[:s]
        u[s] = op.solve(b)
    return y + o._RODAS_B @ u, u, op.max_eta, op.fallback


def reference():
    y, rhs, pattern, _ = problem("brusselator", 32)
    ref = solve_ivp(rhs, (0., .1), y, method="Radau", rtol=1e-12, atol=1e-14,
                    jac_sparsity=pattern)
    if not ref.success or ref.t[-1] != .1:
        raise RuntimeError(ref.message)
    return y, ref.y[:, -1]


def compare(y, count):
    h = .1 / count
    a, b = y.copy(), y.copy()
    stage = residual = trajectory = 0.
    for i in range(count):
        a, ua, ra, fa = step(i*h, a, h, [])
        b, ub, rb, fb = step(i*h, b, h, [3, 7, 11])
        if fa or fb:
            raise ArithmeticError("partition fallback")
        stage = max(stage, float(np.max(abs(ua-ub))))
        residual = max(residual, ra, rb)
        trajectory = max(trajectory, float(np.max(abs(a-b))))
    if not np.isfinite([a, b]).all() or max(stage, trajectory) > 1e-11:
        raise ArithmeticError("step mismatch")
    return a, b, dict(steps=count, max_stage_delta=stage, max_state_delta=trajectory,
                      max_eta=residual)


def timing(cells):
    y = problem("brusselator", 2*cells)[0]
    cuts = [[], list(range(63, cells-1, 64))]
    times = [[], []]
    worst = diff = 0.
    reference_pair = None
    for k in [0, 1]:  # warm both CPU paths
        step(0., y, .001, cuts[k])
    for k in [0, 1, 1, 0]*4:
        start = perf_counter_ns()
        a, u, eta, fb = step(0., y, .001, cuts[k])
        times[k].append(perf_counter_ns() - start)
        worst = max(worst, eta)
        if fb:
            raise ArithmeticError("fallback cannot count as split")
        if reference_pair is None:
            reference_pair = (a.copy(), u.copy())
        for x, y_ref in zip((a, u), reference_pair):
            delta = float(np.max(abs(x-y_ref)))
            if not delta <= 1e-11:
                raise ArithmeticError("method mismatch")
            diff = max(diff, delta)
    return dict(cells=cells, whole_ns=times[0], split_ns=times[1],
                split_over_whole=float(np.median(times[1])/np.median(times[0])),
                max_eta=worst, max_stage_or_state_delta=diff, fallbacks=0)


def run():
    y, ref = reference()
    samples = []
    for count in (4, 8, 16, 32):
        a, b, row = compare(y, count)
        row.update(whole_inf=float(np.max(abs(a-ref))), split_inf=float(np.max(abs(b-ref))))
        samples.append(row)
    return dict(scope="CPU FP64 diagnostic only, fixed h, one thread per BLAS pool requested",
                python=platform.python_version(), machine=platform.machine(),
                numpy=np.__version__, scipy=scipy.__version__,
                threads={k: os.environ.get(k) for k in
                         ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                convergence=samples, timing=[timing(n) for n in (128, 512, 2048, 4096, 8192)])


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
