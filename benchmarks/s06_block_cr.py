"""CPU reference for a block-CR / warp-PCR RODAS5P proposal.

One frozen W per step, eight sequential stage solves. Counts describe the
elimination graph, not CUDA timing, throughput, instruction or DRAM counts.
See Zhang, Cohen & Owens, "Fast Tridiagonal Solvers on the GPU" (PPoPP 2010).
The Schur products here preserve noncommuting 2x2 block order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.linalg import solve_banded

from benchmarks import step_oracle as so


WARP = 32   # Architectural warp width, not a timing-derived crossover.
BWD_TOL = 1e-11   # Existing step_oracle default.


def _array(a):
    x = np.asarray(a)
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("finite real input required")
    return np.array(x, dtype=np.float64, copy=True)


def _inverse(d, pre_scale):
    inv = np.linalg.inv(d)
    # Also detect cancellation in a Schur pivot. A scalar multiple of I has
    # condition one even when the entire block is just elimination noise.
    condition = pre_scale * np.linalg.norm(inv, ord=np.inf, axis=(1, 2))
    if not np.all(np.isfinite(condition) & (condition * np.finfo(float).eps < 1)):
        raise np.linalg.LinAlgError("unresolved block pivot, use pivoted band LU")
    return inv


def work(blocks):
    """Logical row updates and non-boundary matrix-vector products per RHS.

    The final inverse and the odd-row inverse count once per original row.
    Source-level barriers of the full-PCR RHS are two per level. A future
    warp core needs shuffles and should measure its own synchronization.
    """
    if type(blocks) is not int or blocks < 1:
        raise ValueError("positive block count required")
    m, cr, dropped, levels, edges = blocks, 0, 0, 0, 0
    while m > WARP:
        levels += 1
        edges += m - 1  # one retained-to-odd incidence per chain edge
        dropped += m // 2
        m = (m + 1) // 2
        cr += m

    def pcr_size(n):
        r = (n - 1).bit_length()
        return r * n, 2 * (r * n - (2**r - 1))

    full, full_edges = pcr_size(blocks)
    core, core_edges = pcr_size(m)
    return dict(blocks=blocks, core_blocks=m, cr_levels=levels,
                full_pcr_factor_rows=full, hybrid_factor_rows=cr + core,
                full_pcr_rhs_rows=full, hybrid_rhs_rows=cr + core + dropped,
                full_pcr_matvecs=full_edges + blocks,
                hybrid_matvecs=2 * edges + core_edges + blocks)


class BlockCR:
    """Factor padded L,D,U of shape (m,2,2) with L[0]=U[-1]=0.

    A singular or unresolved diagonal block can occur even for a nonsingular
    full operator. Reject and let the caller choose pivoted band LU.
    """
    def __init__(self, lower, diagonal, upper):
        l, d, u = map(_array, (lower, diagonal, upper))
        if (d.ndim != 3 or d.shape[1:] != (2, 2) or not len(d)
                or l.shape != d.shape or u.shape != d.shape or l[0].any() or u[-1].any()):
            raise ValueError("invalid block layout or boundary")
        self._rows = (l, d, u)
        self._layers = []
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            self._norm = np.max((abs(l) + abs(d) + abs(u)).sum(axis=2))
            scale = np.linalg.norm(d, ord=np.inf, axis=(1, 2))
            stride = 1
            while stride < len(d):
                # CR compresses the chain by 2. PCR keeps all core rows.
                cr = len(d) > WARP
                keep = np.arange(0, len(d), 2 if cr else 1)
                left = np.maximum(keep - stride, 0)
                right = np.minimum(keep + stride, len(d) - 1)
                gone = None
                if cr:
                    odd = _inverse(d[1::2], scale[1::2])
                    gone = (odd, l[1::2], u[1::2])
                    left_inv, right_inv = odd[left // 2], odd[np.minimum(right // 2, len(odd)-1)]
                else:
                    inv = _inverse(d, scale)
                    left_inv, right_inv = inv[left], inv[right]
                # W_i x_i + L_i x_left + U_i x_right = b_i
                a, b = -l[keep] @ left_inv, -u[keep] @ right_inv
                a[keep < stride] = 0
                b[keep + stride >= len(d)] = 0
                self._layers.append((keep, left, right, a, b, gone))
                before = abs(d[keep]) + abs(a) @ abs(u[left]) + abs(b) @ abs(l[right])
                scale = np.linalg.norm(before, ord=np.inf, axis=(1, 2))
                d = d[keep] + a @ u[left] + b @ l[right]
                l, u = a @ l[left], b @ u[right]
                if not cr:
                    stride *= 2
            self._final = _inverse(d, scale)

    def solve(self, rhs):
        """Solve one flat vector. Return the solution and original residual ratio."""
        l, d, u = self._rows
        f = _array(rhs)
        if f.shape != (2 * len(d),):
            raise ValueError("one flat vector required")
        v = f.reshape(-1, 2, 1)
        stack = []
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for keep, left, right, a, b, gone in self._layers:
                if gone is not None:
                    stack.append((v, gone))
                v = v[keep] + a @ v[left] + b @ v[right]
            x = self._final @ v
            for v, (oi, ol, ou) in reversed(stack):
                full = np.empty_like(v)
                full[::2] = x
                odd_rhs = v[1::2] - ol @ x[:len(ol)]
                odd_rhs[:len(x)-1] -= ou[:len(x)-1] @ x[1:]
                full[1::2] = oi @ odd_rhs
                x = full
            r = d @ x - f.reshape(-1, 2, 1)
            r[1:] += l[1:] @ x[:-1]
            r[:-1] += u[:-1] @ x[1:]
            den = self._norm * np.max(abs(x)) + np.max(abs(f))
            err = np.max(abs(r))
            if den > 0:
                err /= den
        if not np.isfinite(err) or err > BWD_TOL:
            raise np.linalg.LinAlgError("original residual gate failed")
        return x.reshape(-1), float(err)


def brusselator(y, h):
    """Interleaved (u,v) with fixed Dirichlet ends (1,3), W=I/(gamma h)-J."""
    y = _array(y)
    if y.ndim != 1 or not len(y) or len(y) % 2 or not np.isfinite(h) or h <= 0:
        raise ValueError("invalid Brusselator state or step")
    u, v = y[::2], y[1::2]
    c = 0.02 / (1.0 / (len(u) + 1))**2
    shift = 1 / (h * so._RODAS_GAMMA) + 2 * c
    d = np.empty((len(u), 2, 2))
    d[:, 0, 0], d[:, 0, 1] = shift + 4 - 2*u*v, -u*u
    d[:, 1, 0], d[:, 1, 1] = 2*u*v - 3, shift + u*u
    l = np.tile(-c * np.eye(2), (len(u), 1, 1))
    r = l.copy()
    l[0] = r[-1] = 0
    return BlockCR(l, d, r)


def step(y, h):
    """One autonomous trial. Compare each causal stage against pivoted band LU."""
    factor = brusselator(y, h)
    lb, ub, ab = so.brusselator_1d_jac_ab(y, 1/(h*so._RODAS_GAMMA))
    stages = np.zeros((8, y.size))
    max_bwd, max_diff = 0., 0.
    for s in range(8):
        state = y + so._RODAS_A[s, :s] @ stages[:s]
        f = so.brusselator_1d_rhs(0., state) + (so._RODAS_C_MAT[s, :s] / h) @ stages[:s]
        stages[s], bwd = factor.solve(f)
        ref = solve_banded((lb, ub), ab, f)
        max_bwd = max(max_bwd, bwd)
        max_diff = max(max_diff, float(np.max(abs(stages[s] - ref))))
        if not np.allclose(stages[s], ref, rtol=1e-9, atol=1e-10):
            raise ArithmeticError("pivoted stage reference mismatch")
    return y + so._RODAS_B @ stages, stages[-1], max_bwd, max_diff


def _check_outputs(rows, y):
    if rows[0]["t0"] != 0 or rows[-1]["t1"] != 10:
        raise ValueError("incorrect integration interval")
    m = y.shape[1] // 2
    grid = np.arange(1, m+1) / (m+1)
    if not (np.allclose(y[0, ::2], 1 + np.sin(2*np.pi*grid), rtol=0., atol=1e-14)
            and np.all(y[0, 1::2] == 3)):
        raise ValueError("incorrect initial condition")
    ends = {r["t1"]: r["y1"] for r in rows}
    for j in range(1, 101):
        if not np.array_equal(ends.get(.1*j), y[j]):
            raise ValueError("clipped output mismatch")


def paired_replay(binary, folder, case):
    """Generate fresh CPU calibration ledger. Rebuild each W from its own y0,h."""
    if case not in (0, 1):
        raise ValueError("calibration only")
    n = (256, 1024)[case]
    ledger = folder / f"case{case}.jsonl"
    cmd = [str(binary), "--phase", "cold", "--arm", "A", "--cal-case", str(case),
           "--ic-builtin", "--route", "RODAS5P_BANDED", "--rtol", "1e-9", "--atol", "1e-11",
           "--audit-ledger", str(ledger)]
    p = subprocess.run(cmd, capture_output=True, check=True, timeout=120)
    meta = json.loads(p.stderr)
    y = np.frombuffer(p.stdout, dtype=np.float64).reshape(101, n)
    rows = so.load_step_ledger(ledger)
    count = meta["counters"]["accepted_steps"]
    if not (meta["is_cal_case"] and meta["success"] and not meta["gpu"]
            and meta["route"] == "RODAS5P_BANDED" and meta["outputs"] == 101
            and len(rows) == count > 0 and np.isfinite(y).all()
            and so.compute_traj_sha256(n, 101, count, y) == meta["traj_sha256"]
            and np.array_equal(y[0], rows[0]["y0"]) and np.array_equal(y[-1], rows[-1]["y1"])):
        raise ValueError("invalid native trajectory")
    _check_outputs(rows, y)
    check = so.replay_step_ledger(rows, rhs=so.brusselator_1d_rhs,
                                  rodas_W_banded=so.brusselator_1d_jac_ab,
                                  expected_accept_count=count)
    if not (check["passed"] and check["audited_accept_count"] == count
            and check["step_id_order_exact_match"] and check["step_id_set_exact_match"]
            and check["violations_count"] == 0):
        raise ValueError("native step replay failed")
    worst = np.zeros(4)
    for r in rows:
        if (r["method"], r["rtol"], r["atol"]) != ("RODAS5P", 1e-9, 1e-11):
            raise ValueError("route or tolerance mismatch")
        y0 = np.asarray(r["y0"])
        est, e, bwd, diff = step(y0, r["h"])
        wrms = so._wrms(e, y0, est, r["rtol"], np.full(n, r["atol"]))
        if not (np.isfinite(wrms) and wrms <= 1 and np.allclose(est, r["y1"], rtol=1e-9, atol=1e-10)):
            raise ArithmeticError("local acceptance or state mismatch")
        worst = np.maximum(worst, [bwd, diff, np.max(abs(est - r["y1"])), wrms])
    return dict(case=case, dimension=n, accepted_steps_replayed=count, stage_solves=8*count,
                max_bwd=worst[0], max_stage_abs_diff=worst[1],
                max_local_state_abs_diff=worst[2], max_wrms=worst[3], work=work(n//2),
                trajectory_sha256=meta["traj_sha256"],
                ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new untracked ledger directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    cases = [paired_replay(args.binary, args.out, j) for j in (0, 1)]
    if hashlib.sha256(args.binary.read_bytes()).hexdigest() != digest:
        raise ValueError("binary changed")
    print(json.dumps(dict(scope="Local accepted-step reconstruction only. No adaptive rollout or GPU timing.",
                          binary_sha256=digest, cases=cases), indent=2, allow_nan=False))
