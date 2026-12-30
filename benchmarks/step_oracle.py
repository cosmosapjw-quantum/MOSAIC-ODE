"""Independent FP64 step-oracle replayer for M10Q-N03.

Recomputes every accepted step from the original mathematical ODE/PDE RHS (and
analytical/FD Jacobian for Rosenbrock stage systems) using standalone NumPy/SciPy
FP64 code that shares ZERO implementation code with C++/CUDA integrators.

An arm is considered audited ONLY when:
  - audit_kind == "independent_fp64_replay"
  - expected_accept_count > 0
  - audited_accept_count == expected_accept_count
  - step_id_set_exact_match is True
  - false_acceptances == 0 (integer)
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.linalg import solve_banded

# Standalone reference tableaux (independent mathematical constants).
_DOPRI5_C = np.array([0.0, 0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0], dtype=np.float64)
_DOPRI5_A = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0],
        [19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0],
        [9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0, 0.0],
        [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0],
    ],
    dtype=np.float64,
)
_DOPRI5_E = np.array(
    [71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0],
    dtype=np.float64,
)

_TSIT5_C = np.array([0.0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0], dtype=np.float64)
_TSIT5_A = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.161, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.008480655492356992, 0.3354806554923570, 0.0, 0.0, 0.0, 0.0, 0.0],
        [2.8971530571054944, -6.359448489975075, 4.362295432869581, 0.0, 0.0, 0.0, 0.0],
        [5.32586482843926, -11.74888356406283, 7.495539342889836, -0.09249506636175525, 0.0, 0.0, 0.0],
        [5.86145544294642, -12.92096931784711, 8.159367898576159, -0.07158497328140100, -0.02826905039406838, 0.0, 0.0],
        [0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774, 0.0],
    ],
    dtype=np.float64,
)
_TSIT5_E = np.array(
    [
        0.001780011052236019,
        0.0008164344596214759,
        -0.007880878010234571,
        0.14471100717326268,
        -0.5823571654526107,
        0.45808210592923904,
        -1.0 / 66.0,
    ],
    dtype=np.float64,
)

# Frozen RODAS5P tableau (independent FP64 copy of published coefficients).
_RODAS_GAMMA = 0.21193756319429014
_RODAS_C = np.array([0.0, 0.6358126895828704, 0.4095798393397535, 0.9769306725060716, 0.4288403609558664, 1.0, 1.0, 1.0])
_RODAS_B = np.array([-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1.0, 1.0, 1.0])
_RODAS_A = np.zeros((8, 8), dtype=np.float64)
_RODAS_A[1, 0] = 3.0
_RODAS_A[2, :2] = [2.849394379747939, 0.45842242204463923]
_RODAS_A[3, :3] = [-6.954028509809101, 2.489845061869568, -10.358996098473584]
_RODAS_A[4, :4] = [2.8029986275628964, 0.5072464736228206, -0.3988312541770524, -0.04721187230404641]
for _r in (5, 6, 7):
    _RODAS_A[_r, :5] = _RODAS_B[:5]
_RODAS_A[6, 5] = 1.0
_RODAS_A[7, 5] = 1.0
_RODAS_A[7, 6] = 1.0
_RODAS_C_MAT = np.zeros((8, 8), dtype=np.float64)
_RODAS_C_MAT[1, 0] = -14.155112264123755
_RODAS_C_MAT[2, :2] = [-17.97296035885952, -2.859693295451294]
_RODAS_C_MAT[3, :3] = [147.12150275711716, -1.41221402718213, 71.68940251302358]
_RODAS_C_MAT[4, :4] = [165.43517024871676, -0.4592823456491126, 42.90938336958603, -5.961986721573306]
_RODAS_C_MAT[5, :5] = [24.854864614690072, -3.0009227002832186, 47.4931110020768, 5.5814197821558125, -0.6610691825249471]
_RODAS_C_MAT[6, :6] = [30.91273214028599, -3.1208243349937974, 77.79954646070892, 34.28646028294783, -19.097331116725623, -28.087943162872662]
_RODAS_C_MAT[7, :7] = [37.80277123390563, -3.2571969029072276, 112.26918849496327, 66.9347231244047, -40.06618937091002, -54.66780262877968, -9.48861652309627]

_BDF_ERR_CONST = {1: 1.0 / 2.0, 2: 2.0 / 9.0, 3: 3.0 / 22.0, 4: 12.0 / 125.0, 5: 10.0 / 137.0}
_GEAR_L = {
    1: np.array([1.0, 1.0]),
    2: np.array([1.0, 1.5, 0.5]),
    3: np.array([1.0, 11.0 / 6.0, 1.0, 1.0 / 6.0]),
    4: np.array([1.0, 25.0 / 12.0, 35.0 / 24.0, 5.0 / 12.0, 1.0 / 24.0]),
    5: np.array([1.0, 137.0 / 60.0, 15.0 / 8.0, 17.0 / 24.0, 1.0 / 8.0, 1.0 / 120.0]),
}
_RODAS_GAMMA_ROWS = np.linalg.solve(
    (1.0 / _RODAS_GAMMA) * np.eye(8) - _RODAS_C_MAT, np.ones(8)
)


def compute_traj_sha256(dim: int, n_outputs: int, accepted_steps: int, traj: np.ndarray) -> str:
    """Match C++ detail_sha256::compute_traj_sha256 byte-for-byte."""
    arr = np.ascontiguousarray(traj, dtype=np.float64)
    if arr.size != dim * n_outputs:
        raise ValueError(f"traj size {arr.size} != dim*n_outputs ({dim * n_outputs})")
    hdr = struct.pack("<QQQ", int(dim), int(n_outputs), int(accepted_steps))
    return hashlib.sha256(hdr + arr.tobytes()).hexdigest()


def _wrms(vec: np.ndarray, ya: np.ndarray, yb: np.ndarray, rtol: float, atol: np.ndarray) -> float:
    scale = atol + rtol * np.maximum(np.abs(ya), np.abs(yb))
    if not np.all(np.isfinite(scale)) or np.any(scale < 0.0) or not np.all(np.isfinite(vec)):
        return math.inf
    # A zero-error component at zero scale contributes zero, with the
    # original dimension still in the RMS denominator (as in C++).
    if np.any((scale == 0.0) & (vec != 0.0)):
        return math.inf
    ratio = np.divide(vec, scale, out=np.zeros_like(scale, dtype=np.float64), where=scale > 0.)
    return float(np.sqrt(np.mean(ratio * ratio)))


def _finite_vector(value: Any, size: int) -> np.ndarray | None:
    """The wire format is a flat sequence, even for Nordsieck columns."""
    try:
        a = np.asarray(value)
        if a.shape != (size,) or a.dtype.kind not in "fiu":
            return None
        v = np.asarray(a, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if np.all(np.isfinite(v)) else None


def _bdf_left_matches(z: np.ndarray, y0: np.ndarray) -> bool:
    # The endpoint-centered Pascal predictor at x=-1 recovers y0. The
    # corrector adds delta * prod_{j=1}^q (1+x/j), which vanishes there.
    # Bound cancellation per component using absolute polynomial terms.
    q = len(z) - 1
    left = np.sum(z[::2], axis=0) - np.sum(z[1::2], axis=0)
    scale = np.abs(y0) + np.sum(np.abs(z), axis=0)
    # Pascal translation and its inverse amplify 1-norm by at most 2^q
    # each. Include scale changes and correction in the roundoff budget.
    bound = (4 ** q) * (2 * q + 6) * np.finfo(float).eps * scale
    return bool(np.all(np.isfinite(bound)) and np.all(np.abs(left - y0) <= bound))


def _solve_linear_rodas(
    W_dense: np.ndarray | None,
    W_band: tuple[int, int, np.ndarray] | None,
    rhs: np.ndarray,
) -> tuple[np.ndarray, float]:
    if W_band is not None:
        lb, ub, ab = W_band
        u = solve_banded((lb, ub), ab, rhs, overwrite_ab=False, overwrite_b=False, check_finite=True)
        # Recompute matrix-vector product W*u from band storage to measure backward error.
        n = rhs.size
        wu = np.zeros(n, dtype=np.float64)
        for d in range(-lb, ub + 1):
            row_idx = ub - d
            if d >= 0:
                wu[: n - d] += ab[row_idx, d:] * u[d:]
            else:
                k = -d
                wu[k:] += ab[row_idx, : n - k] * u[: n - k]
        # Infinity norm of W from banded entries
        row_abs = np.zeros(n, dtype=np.float64)
        for d in range(-lb, ub + 1):
            row_idx = ub - d
            if d >= 0:
                row_abs[: n - d] += np.abs(ab[row_idx, d:])
            else:
                k = -d
                row_abs[k:] += np.abs(ab[row_idx, : n - k])
        w_inf = float(np.max(row_abs))
    else:
        assert W_dense is not None
        u = np.linalg.solve(W_dense, rhs)
        wu = W_dense @ u
        w_inf = float(np.max(np.sum(np.abs(W_dense), axis=1)))
    res_inf = float(np.max(np.abs(wu - rhs)))
    denom = w_inf * float(np.max(np.abs(u))) + float(np.max(np.abs(rhs))) + 1e-300
    return u, float(res_inf / denom)


def brusselator_1d_rhs(t: float, y: np.ndarray, alpha: float = 0.02, A: float = 1.0, B: float = 3.0) -> np.ndarray:
    """Independent FP64 1D Brusselator RHS matching PDE definition."""
    del t
    N = y.size // 2
    dx = 1.0 / (N + 1)
    coeff = alpha / (dx * dx)
    u = y[0::2]
    v = y[1::2]
    ul = np.empty_like(u)
    ur = np.empty_like(u)
    vl = np.empty_like(v)
    vr = np.empty_like(v)
    ul[0] = 1.0
    ul[1:] = u[:-1]
    ur[-1] = 1.0
    ur[:-1] = u[1:]
    vl[0] = 3.0
    vl[1:] = v[:-1]
    vr[-1] = 3.0
    vr[:-1] = v[1:]
    out = np.empty_like(y)
    out[0::2] = A + u * u * v - (B + 1.0) * u + coeff * (ul - 2.0 * u + ur)
    out[1::2] = B * u - u * u * v + coeff * (vl - 2.0 * v + vr)
    return out


def brusselator_1d_jac_ab(y: np.ndarray, inv_h_gamma: float, alpha: float = 0.02, B: float = 3.0) -> tuple[int, int, np.ndarray]:
    """Return scipy solve_banded (l=2, u=2, ab) for W = inv_h_gamma*I - J(y)."""
    dim = y.size
    N = dim // 2
    dx = 1.0 / (N + 1)
    coeff = alpha / (dx * dx)
    ab = np.zeros((5, dim), dtype=np.float64)
    u = y[0::2]
    v = y[1::2]
    # Main diagonal (row 2)
    ab[2, 0::2] = inv_h_gamma - (2.0 * u * v - (B + 1.0) - 2.0 * coeff)
    ab[2, 1::2] = inv_h_gamma - (-u * u - 2.0 * coeff)
    # Super-diagonal 1 (row 1): (ru, rv) = -u^2
    ab[1, 1::2] = -(u * u)
    # Sub-diagonal 1 (row 3): (rv, ru) = -(B - 2uv)
    ab[3, 0::2] = -(B - 2.0 * u * v)
    # Super/sub-diagonal 2 (rows 0 and 4): -coeff
    ab[0, 2:] = -coeff
    ab[4, :-2] = -coeff
    return 2, 2, ab


def gray_scott_2d_rhs(t: float, y: np.ndarray, side: int) -> np.ndarray:
    """Independent FP64 2D Gray-Scott zero-Neumann stencil RHS."""
    del t
    grid = y.reshape(side, side, 2)
    u = grid[:, :, 0]
    v = grid[:, :, 1]
    u_pad = np.pad(u, 1, mode="edge")
    v_pad = np.pad(v, 1, mode="edge")
    lap_u = u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[:-2, 1:-1] + u_pad[2:, 1:-1] - 4.0 * u
    lap_v = v_pad[1:-1, 2:] + v_pad[1:-1, :-2] + v_pad[:-2, 1:-1] + v_pad[2:, 1:-1] - 4.0 * v
    h2 = float((side + 1) * (side + 1))
    out = np.empty_like(grid)
    out[:, :, 0] = 2.0e-5 * h2 * lap_u - u * v * v + 0.03 * (1.0 - u)
    out[:, :, 1] = 1.0e-5 * h2 * lap_v + u * v * v - 0.092 * v
    return out.reshape(-1)


def allen_cahn_2d_rhs(t: float, y: np.ndarray, side: int) -> np.ndarray:
    """Independent FP64 2D Allen-Cahn periodic stencil RHS."""
    del t
    u = y.reshape(side, side)
    lap = np.roll(u, -1, axis=1) + np.roll(u, 1, axis=1) + np.roll(u, 1, axis=0) + np.roll(u, -1, axis=0) - 4.0 * u
    D = 0.0025 * float(side * side) * 0.25
    return (D * lap + u - u * u * u).reshape(-1)


def load_step_ledger(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def replay_step_ledger(
    records: list[dict[str, Any]],
    *,
    rhs: Callable[[float, np.ndarray], np.ndarray],
    expected_accept_count: int,
    jac_dense: Callable[[float, np.ndarray], np.ndarray] | None = None,
    rodas_W_banded: Callable[[np.ndarray, float], tuple[int, int, np.ndarray]] | None = None,
    time_deriv: Callable[[float, np.ndarray], np.ndarray] | None = None,
    traj_sha256: str | None = None,
    state_atol: float = 1e-10,
    state_rtol: float = 1e-9,
    bwd_tol: float = 1e-11,
    wrms_slack: float = 0.0,
    max_nonneg_tol: float = 1e-10,
    max_bdf_newton_tol_factor: float = 0.1,
    max_jfnk_newton_tol: float = 0.05,
    require_stages: bool = False,
    check_stage_consistency: bool = True,
    branch_det_sign_expected: int | None = None,
) -> dict[str, Any]:
    """Independently verify every accepted step record in FP64 against original equations."""
    violations: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    false_acceptances = 0
    max_wrms = 0.0
    max_bwd = 0.0
    max_state_diff = 0.0
    prev_t1: float | None = None
    prev_y1: np.ndarray | None = None
    prev_y0: np.ndarray | None = None
    prev_h: float | None = None
    prev_bdf_z_post: np.ndarray | None = None
    prev_bdf_q: int = 0
    order_exact_match = True

    expected_ids = set(range(expected_accept_count))

    for idx, rec in enumerate(records):
        sid = rec.get("step_id")
        if not isinstance(sid, int) or isinstance(sid, bool) or sid < 0:
            violations.append({"index": idx, "reason": "invalid_step_id", "step_id": sid})
            false_acceptances += 1
            continue
        if sid in seen_ids:
            violations.append({"step_id": sid, "reason": "duplicate_step_id"})
            false_acceptances += 1
            continue
        seen_ids.add(sid)

        step_bad = False
        if sid != idx:
            order_exact_match = False
            violations.append({"index": idx, "step_id": sid, "reason": "step_id_out_of_order", "expected": idx})
            step_bad = True

        try:
            method = str(rec["method"])
            dim = rec["dim"]
            if type(dim) is not int or dim <= 0:
                raise ValueError("invalid dimension")
            t0 = float(rec["t0"])
            t1 = float(rec["t1"])
            h = float(rec["h"])
            rtol = float(rec["rtol"])
            atol_s = float(rec["atol"])
            y0 = np.asarray(rec["y0"], dtype=np.float64)
            y1 = np.asarray(rec["y1"], dtype=np.float64)
            atol_vec = (
                np.asarray(rec["atol_vec"], dtype=np.float64)
                if "atol_vec" in rec and rec["atol_vec"] is not None
                else np.full(dim, atol_s, dtype=np.float64)
            )
            enforce_nn = bool(rec.get("enforce_nonnegativity", False))
            nn_tol = float(rec.get("nonneg_tol", 0.0))
        except Exception as exc:
            violations.append({"step_id": sid, "reason": f"malformed_record: {exc}"})
            false_acceptances += 1
            continue

        if not (
            math.isfinite(t0)
            and math.isfinite(t1)
            and math.isfinite(h)
            and h > 0.0
            and t1 > t0
            and math.isfinite(rtol) and rtol >= 0.0
            and math.isfinite(atol_s) and atol_s >= 0.0
            and np.all(atol_vec >= 0.0)
            and y0.shape == (dim,)
            and y1.shape == (dim,)
            and atol_vec.shape == (dim,)
            and np.all(np.isfinite(y0))
            and np.all(np.isfinite(y1))
            and np.all(np.isfinite(atol_vec))
        ):
            violations.append({"step_id": sid, "reason": "nonfinite_or_invalid_time_state"})
            false_acceptances += 1
            continue

        t_eps = 16.0 * np.finfo(np.float64).eps * max(1.0, abs(t0), abs(t1))
        if abs((t1 - t0) - h) > t_eps:
            violations.append({"step_id": sid, "reason": "time_step_h_mismatch", "t0": t0, "t1": t1, "h": h})
            step_bad = True

        if prev_t1 is not None:
            gap_eps = 16.0 * np.finfo(np.float64).eps * max(1.0, abs(prev_t1), abs(t0))
            if t0 < prev_t1 - gap_eps:
                violations.append({"step_id": sid, "reason": "non_monotonic_time", "prev_t1": prev_t1, "t0": t0})
                step_bad = True
            elif t0 > prev_t1 + gap_eps:
                violations.append({"step_id": sid, "reason": "time_gap_between_steps", "prev_t1": prev_t1, "t0": t0})
                step_bad = True
        if prev_y1 is not None:
            if prev_y1.shape != y0.shape:
                violations.append({"step_id": sid, "reason": "state_dimension_changed"})
                false_acceptances += 1
                continue
            y_jump = float(np.max(np.abs(y0 - prev_y1)))
            if y_jump > 1e-12 * max(1.0, float(np.max(np.abs(prev_y1)))):
                violations.append({"step_id": sid, "reason": "state_discontinuity", "jump": y_jump})
                step_bad = True

        if enforce_nn:
            if not math.isfinite(nn_tol) or nn_tol < 0.0 or nn_tol > max_nonneg_tol:
                violations.append({"step_id": sid, "reason": "nonneg_tol_inflated", "nonneg_tol": nn_tol})
                step_bad = True
            elif float(np.min(y1)) < -nn_tol:
                violations.append({"step_id": sid, "reason": "nonnegativity_violation", "min_y1": float(np.min(y1))})
                step_bad = True

        if branch_det_sign_expected is not None:
            if "branch_det_sign" not in rec or rec["branch_det_sign"] is None:
                violations.append({"step_id": sid, "reason": "homotopy_branch_sign_missing"})
                step_bad = True
            elif int(rec["branch_det_sign"]) != branch_det_sign_expected:
                violations.append(
                    {
                        "step_id": sid,
                        "reason": "homotopy_branch_discontinuity",
                        "expected": branch_det_sign_expected,
                        "got": rec["branch_det_sign"],
                    }
                )
                step_bad = True

        if "wrms_reported" not in rec or rec["wrms_reported"] is None:
            violations.append({"step_id": sid, "reason": "wrms_reported_missing"})
            step_bad = True
        else:
            wrms_rep = float(rec["wrms_reported"])
            if not math.isfinite(wrms_rep) or wrms_rep < 0.0 or wrms_rep > 1.0 + wrms_slack:
                violations.append({"step_id": sid, "reason": "reported_wrms_exceeds_gate", "wrms_reported": wrms_rep})
                step_bad = True

        cur_bdf_z_post: np.ndarray | None = None
        cur_bdf_q = 0

        if method in ("DOPRI5", "TSIT5"):
            C = _TSIT5_C if method == "TSIT5" else _DOPRI5_C
            A = _TSIT5_A if method == "TSIT5" else _DOPRI5_A
            E = _TSIT5_E if method == "TSIT5" else _DOPRI5_E
            K = np.zeros((7, dim), dtype=np.float64)
            stage_bad = False
            for s in range(7):
                ys = y0 + h * (A[s, :s] @ K[:s]) if s > 0 else y0
                if not np.all(np.isfinite(ys)):
                    stage_bad = True
                    break
                ks = np.asarray(rhs(t0 + C[s] * h, ys), dtype=np.float64)
                if ks.shape != (dim,) or not np.all(np.isfinite(ks)):
                    stage_bad = True
                    break
                K[s] = ks
            if stage_bad:
                violations.append({"step_id": sid, "reason": "rk_stage_nonfinite"})
                step_bad = True
            else:
                y_ref = y0 + h * (A[6, :6] @ K[:6])
                err_ref = h * (E @ K)
                wrms_ref = _wrms(err_ref, y0, y_ref, rtol, atol_vec)
                max_wrms = max(max_wrms, wrms_ref)
                diff = float(np.max(np.abs(y1 - y_ref)))
                max_state_diff = max(max_state_diff, diff)
                if diff > state_atol + state_rtol * float(np.max(np.abs(y_ref))):
                    violations.append({"step_id": sid, "reason": "rk_state_mismatch", "max_diff": diff})
                    step_bad = True
                if not math.isfinite(wrms_ref) or wrms_ref > 1.0 + wrms_slack:
                    violations.append({"step_id": sid, "reason": "rk_wrms_exceeds_one", "wrms_replayed": wrms_ref})
                    step_bad = True
                if require_stages and "stages" not in rec:
                    violations.append({"step_id": sid, "reason": "rk_stages_missing"})
                    step_bad = True
                elif check_stage_consistency and "stages" in rec:
                    st_arr = np.asarray(rec["stages"], dtype=np.float64)
                    if st_arr.shape != (7 * dim,) or not np.all(np.isfinite(st_arr)):
                        violations.append({"step_id": sid, "reason": "rk_stages_malformed_or_nonfinite"})
                        step_bad = True
                    else:
                        sdiff = float(np.max(np.abs(st_arr.reshape(7, dim) - K)))
                        kscale = max(1.0, float(np.max(np.abs(K))))
                        if sdiff > 1e-8 * kscale:
                            violations.append({"step_id": sid, "reason": "rk_dense_stage_corrupted", "stage_diff": sdiff})
                            step_bad = True

        elif method == "RODAS5P":
            inv_hg = 1.0 / (h * _RODAS_GAMMA)
            if "backward_error_reported" not in rec or rec["backward_error_reported"] is None:
                violations.append({"step_id": sid, "reason": "rodas_bwd_reported_missing"})
                step_bad = True
            else:
                bwd_rep = rec["backward_error_reported"]
                if type(bwd_rep) not in (int, float) or not 0 <= bwd_rep <= bwd_tol:
                    violations.append({"step_id": sid, "reason": "rodas_bwd_reported_exceeds_tol", "bwd_reported": bwd_rep})
                    step_bad = True
            f0_ref = np.asarray(rhs(t0, y0), dtype=np.float64)
            ft_ref = np.asarray(time_deriv(t0, y0), dtype=np.float64) if time_deriv is not None else np.zeros(dim)
            if not np.all(np.isfinite(f0_ref)) or not np.all(np.isfinite(ft_ref)):
                violations.append({"step_id": sid, "reason": "rodas_base_rhs_nonfinite"})
                step_bad = True
            else:
                W_band = None
                W_dense = None
                if rodas_W_banded is not None:
                    W_band = rodas_W_banded(y0, inv_hg)
                elif jac_dense is not None:
                    J = np.asarray(jac_dense(t0, y0), dtype=np.float64)
                    W_dense = inv_hg * np.eye(dim) - J
                else:
                    eps_base = math.sqrt(np.finfo(np.float64).eps)
                    J = np.zeros((dim, dim), dtype=np.float64)
                    for col in range(dim):
                        step_c = eps_base * max(1.0, abs(y0[col]))
                        yp = y0.copy()
                        ym = y0.copy()
                        yp[col] += step_c
                        ym[col] -= step_c
                        J[:, col] = (rhs(t0, yp) - rhs(t0, ym)) / (2.0 * step_c)
                    W_dense = inv_hg * np.eye(dim) - J
                U = np.zeros((8, dim), dtype=np.float64)
                stage_bad = False
                for s in range(8):
                    if s == 0:
                        srhs = f0_ref.copy()
                    else:
                        ys = y0 + (_RODAS_A[s, :s] @ U[:s])
                        srhs = np.asarray(rhs(t0 + _RODAS_C[s] * h, ys), dtype=np.float64)
                        srhs = srhs + ((_RODAS_C_MAT[s, :s] / h) @ U[:s])
                    if time_deriv is not None:
                        srhs = srhs + (_RODAS_GAMMA_ROWS[s] * h) * ft_ref
                    if not np.all(np.isfinite(srhs)):
                        stage_bad = True
                        break
                    us, bwd = _solve_linear_rodas(W_dense, W_band, srhs)
                    max_bwd = max(max_bwd, bwd)
                    if not math.isfinite(bwd) or bwd > bwd_tol:
                        violations.append({"step_id": sid, "stage": s, "reason": "rodas_linear_bwd_err", "bwd": bwd})
                        stage_bad = True
                        break
                    U[s] = us
                if stage_bad:
                    step_bad = True
                else:
                    y_ref = y0 + (_RODAS_B @ U)
                    wrms_ref = _wrms(U[7], y0, y_ref, rtol, atol_vec)
                    max_wrms = max(max_wrms, wrms_ref)
                    diff = float(np.max(np.abs(y1 - y_ref)))
                    max_state_diff = max(max_state_diff, diff)
                    scale_y = max(1.0, float(np.max(np.abs(y_ref))))
                    eff_atol = state_atol if (rodas_W_banded is not None or jac_dense is not None) else max(state_atol, 1e-6 * scale_y)
                    if diff > eff_atol + state_rtol * scale_y:
                        violations.append({"step_id": sid, "reason": "rodas_state_mismatch", "max_diff": diff})
                        step_bad = True
                    if not math.isfinite(wrms_ref) or wrms_ref > 1.0 + wrms_slack:
                        violations.append({"step_id": sid, "reason": "rodas_wrms_exceeds_one", "wrms_replayed": wrms_ref})
                        step_bad = True
                    if require_stages and "stages" not in rec:
                        violations.append({"step_id": sid, "reason": "rodas_stages_missing"})
                        step_bad = True
                    elif check_stage_consistency and "stages" in rec:
                        st_arr = np.asarray(rec["stages"], dtype=np.float64)
                        if st_arr.shape != (8 * dim,) or not np.all(np.isfinite(st_arr)):
                            violations.append({"step_id": sid, "reason": "rodas_stages_malformed_or_nonfinite"})
                            step_bad = True
                        else:
                            sdiff = float(np.max(np.abs(st_arr.reshape(8, dim) - U)))
                            uscale = max(1.0, float(np.max(np.abs(U))))
                            if sdiff > 1e-6 * uscale:
                                violations.append({"step_id": sid, "reason": "rodas_dense_stage_corrupted", "stage_diff": sdiff})
                                step_bad = True

        elif method == "BDF":
            q = rec.get("order")
            if type(q) is not int or q not in _BDF_ERR_CONST:
                violations.append({"step_id": sid, "reason": "bdf_invalid_order", "order": q})
                step_bad = True
            elif "y_pred" not in rec or "z1_post" not in rec or "err_or_delta" not in rec:
                violations.append({"step_id": sid, "reason": "bdf_missing_required_fields"})
                step_bad = True
            else:
                expected_tol = max(1e-12, max_bdf_newton_tol_factor / float(q + 1))
                if "newton_tol" in rec and rec["newton_tol"] is not None:
                    ntol_rep = float(rec["newton_tol"])
                    if not math.isfinite(ntol_rep) or ntol_rep <= 0.0 or ntol_rep > expected_tol:
                        violations.append({"step_id": sid, "reason": "bdf_newton_tol_forged", "newton_tol": ntol_rep, "expected_max": expected_tol})
                        step_bad = True
                f1_ref = np.asarray(rhs(t1, y1), dtype=np.float64)
                y_pred = _finite_vector(rec["y_pred"], dim)
                z1_post = _finite_vector(rec["z1_post"], dim)
                delta = _finite_vector(rec["err_or_delta"], dim)
                if (
                    f1_ref.shape != (dim,)
                    or not np.all(np.isfinite(f1_ref))
                    or y_pred is None or z1_post is None or delta is None
                ):
                    violations.append({"step_id": sid, "reason": "bdf_nonfinite_or_bad_shape"})
                    step_bad = True
                else:
                    # The adaptive workspace starts from [y0, h*f0, 0, ...].
                    # A self-consistent forged predictor and correction can
                    # otherwise conceal the step error even at a valid y1.
                    if prev_bdf_z_post is None:
                        f0_ref = _finite_vector(rhs(t0, y0), dim)
                        if f0_ref is None or not _bdf_left_matches(
                            np.stack((y_pred, h * f0_ref)), y0
                        ):
                            violations.append({"step_id": sid, "reason": "bdf_initial_predictor_mismatch"})
                            step_bad = True
                    delta_ref = y1 - y_pred
                    dscale = max(1.0, float(np.max(np.abs(y1))))
                    if float(np.max(np.abs(delta_ref - delta))) > 1e-10 * dscale:
                        violations.append({"step_id": sid, "reason": "bdf_delta_mismatch"})
                        step_bad = True
                    lte_wrms = _BDF_ERR_CONST[q] * _wrms(delta_ref, y0, y1, rtol, atol_vec)
                    max_wrms = max(max_wrms, lte_wrms)
                    if not math.isfinite(lte_wrms) or lte_wrms > 1.0 + wrms_slack:
                        violations.append({"step_id": sid, "reason": "bdf_lte_exceeds_one", "wrms_replayed": lte_wrms})
                        step_bad = True
                    l1 = float(_GEAR_L[q][1])
                    gamma_bdf = h / l1
                    colloc_res = (z1_post - h * f1_ref) / l1
                    colloc_w = _wrms(colloc_res, y0, y1, rtol, atol_vec)
                    # Allow small frozen-Jacobian convergence-rate slack (2x expected_tol) ONLY under verified Newton defect.
                    colloc_gate = 2.0 * expected_tol
                    if jac_dense is not None:
                        J1 = np.asarray(jac_dense(t1, y1), dtype=np.float64)
                        W1 = np.eye(dim) - gamma_bdf * J1
                        defect = np.linalg.solve(W1, colloc_res)
                        defect_w = _wrms(defect, y0, y1, rtol, atol_vec)
                        if not math.isfinite(defect_w) or defect_w > colloc_gate:
                            violations.append(
                                {
                                    "step_id": sid,
                                    "reason": "bdf_collocation_residual",
                                    "newton_defect_wrms": defect_w,
                                    "raw_colloc_wrms": colloc_w,
                                }
                            )
                            step_bad = True
                    elif not math.isfinite(colloc_w) or colloc_w > colloc_gate:
                        violations.append({"step_id": sid, "reason": "bdf_collocation_residual", "res_wrms": colloc_w})
                        step_bad = True

                    size = (q + 1) * dim
                    post = _finite_vector(rec.get("stages"), size)
                    pred = _finite_vector(rec.get("aux"), size)
                    if q == 1 and not require_stages and "stages" not in rec and "aux" not in rec:
                        # Compact BDF1 carries enough information to retain the
                        # entire history. Do not break the chain on promotion.
                        post = np.concatenate((y1, z1_post))
                        pred = np.concatenate((y_pred, y_pred - y0))
                    if post is not None and pred is not None:
                        Z_post = post.reshape(q + 1, dim)
                        Z_pred = pred.reshape(q + 1, dim)
                        if not (_bdf_left_matches(Z_post, y0) and _bdf_left_matches(Z_pred, y0)):
                            violations.append({"step_id": sid, "reason": "bdf_left_endpoint_mismatch"})
                            step_bad = True
                        if not np.array_equal(Z_post[0], y1):
                            violations.append({"step_id": sid, "reason": "bdf_y1_stage_mismatch"})
                            step_bad = True
                        if float(np.max(np.abs(Z_post[1] - z1_post))) > 1e-12 * max(1.0, float(np.max(np.abs(z1_post)))):
                            violations.append({"step_id": sid, "reason": "bdf_z1_post_stage_mismatch"})
                            step_bad = True
                        if float(np.max(np.abs(Z_pred[0] - y_pred))) > 1e-12 * max(1.0, float(np.max(np.abs(y_pred)))):
                            violations.append({"step_id": sid, "reason": "bdf_y_pred_aux_mismatch"})
                            step_bad = True
                        # Independently evaluate the previous polynomial
                        # translated by one new step, including promotion or
                        # truncation. A left-endpoint anchor alone cannot
                        # detect added curvature vanishing at x=-1.
                        if prev_bdf_z_post is None:
                            if (f0_ref is None or np.any(Z_pred[2:] != 0.)
                                    or not np.allclose(Z_pred[1], h * f0_ref, rtol=1e-9, atol=1e-12)):
                                violations.append({"step_id": sid, "reason": "bdf_unbound_initial_history"})
                                step_bad = True
                        elif prev_h is not None:
                            old = np.zeros_like(Z_pred)
                            kmax = min(q, prev_bdf_q)
                            old[:kmax + 1] = prev_bdf_z_post[:kmax + 1]
                            if q == prev_bdf_q + 1:
                                old[q] = _GEAR_L[prev_bdf_q][-1] / q * np.asarray(
                                    records[idx - 1]["err_or_delta"], dtype=np.float64)
                            ratio = h / prev_h
                            with np.errstate(over="ignore", invalid="ignore"):
                                powers = np.power(ratio, np.arange(q + 1))
                                transform = np.array([[math.comb(k, j) * powers[k]
                                                       for k in range(q + 1)] for j in range(q + 1)])
                                expected = transform @ old
                            valid_history = q <= prev_bdf_q + 1 and np.allclose(
                                Z_pred, expected, rtol=1e-9, atol=1e-12)
                            if not valid_history and q == 1:
                                # Repeated rejection may explicitly restart
                                # BDF1 at the original RHS derivative.
                                f0 = _finite_vector(rhs(t0, y0), dim)
                                valid_history = f0 is not None and np.allclose(
                                    Z_pred, np.stack((y0 + h * f0, h * f0)),
                                    rtol=1e-9, atol=1e-12)
                            if not valid_history:
                                violations.append({"step_id": sid, "reason": "bdf_history_chain_mismatch"})
                                step_bad = True
                        lvec = _GEAR_L[q]
                        Z_exp = Z_pred + np.outer(lvec, delta_ref)
                        zdiff = float(np.max(np.abs(Z_post - Z_exp)))
                        zscale = max(1.0, float(np.max(np.abs(Z_post))))
                        if zdiff > 1e-10 * zscale:
                            violations.append({"step_id": sid, "reason": "bdf_nordsieck_update_mismatch", "z_diff": zdiff})
                            step_bad = True
                        cur_bdf_z_post = Z_post
                        cur_bdf_q = q
                        max_state_diff = max(max_state_diff, zdiff)
                    elif "stages" in rec or "aux" in rec:
                        violations.append({"step_id": sid, "reason": "bdf_stages_malformed_or_nonfinite"})
                        step_bad = True
                    else:
                        violations.append({"step_id": sid, "reason": "bdf_stages_missing"})
                        step_bad = True

        elif method == "JFNK":
            ntol_raw = rec.get("newton_tol")
            if ntol_raw is None:
                violations.append({"step_id": sid, "reason": "jfnk_newton_tol_missing"})
                step_bad = True
                newton_tol = max_jfnk_newton_tol
            else:
                newton_tol = float(ntol_raw)
                if not math.isfinite(newton_tol) or newton_tol <= 0.0 or newton_tol > max_jfnk_newton_tol:
                    violations.append({"step_id": sid, "reason": "jfnk_newton_tol_forged", "newton_tol": newton_tol, "max_allowed": max_jfnk_newton_tol})
                    step_bad = True
            use_bdf2 = bool(rec.get("use_bdf2", False))
            if use_bdf2:
                if prev_y0 is None or prev_h is None:
                    violations.append({"step_id": sid, "reason": "jfnk_bdf2_without_history"})
                    step_bad = True
                    prev_t1, prev_y1, prev_y0, prev_h = t1, y1, y0, h
                    false_acceptances += 1
                    continue
                if "y_prev" not in rec or "h_prev" not in rec:
                    violations.append({"step_id": sid, "reason": "jfnk_bdf2_missing_prev_fields"})
                    step_bad = True
                    prev_t1, prev_y1, prev_y0, prev_h = t1, y1, y0, h
                    false_acceptances += 1
                    continue
                h_prev = float(rec["h_prev"])
                y_prev = np.asarray(rec["y_prev"], dtype=np.float64)
                if not (math.isfinite(h_prev) and h_prev > 0.0) or y_prev.shape != (dim,) or not np.all(np.isfinite(y_prev)):
                    violations.append({"step_id": sid, "reason": "jfnk_invalid_prev_history"})
                    step_bad = True
                    prev_t1, prev_y1, prev_y0, prev_h = t1, y1, y0, h
                    false_acceptances += 1
                    continue
                if abs(h_prev - prev_h) > 16.0 * np.finfo(np.float64).eps * max(1.0, abs(prev_h)):
                    violations.append({"step_id": sid, "reason": "jfnk_h_prev_mismatch", "h_prev": h_prev, "expected": prev_h})
                    step_bad = True
                if float(np.max(np.abs(y_prev - prev_y0))) > 1e-12 * max(1.0, float(np.max(np.abs(prev_y0)))):
                    violations.append({"step_id": sid, "reason": "jfnk_y_prev_mismatch"})
                    step_bad = True
            else:
                h_prev = h
                y_prev = y0

            f0_ref = np.asarray(rhs(t0, y0), dtype=np.float64)
            f1_ref = np.asarray(rhs(t1, y1), dtype=np.float64)
            if not np.all(np.isfinite(f0_ref)) or not np.all(np.isfinite(f1_ref)):
                violations.append({"step_id": sid, "reason": "jfnk_rhs_nonfinite"})
                step_bad = True
            else:
                if use_bdf2:
                    omega = h / h_prev
                    c_bdf = (1.0 + omega) / (1.0 + 2.0 * omega)
                    gamma_ref = c_bdf * h
                    psi_ref = ((1.0 + omega) ** 2 / (1.0 + 2.0 * omega)) * y0 - (omega * omega / (1.0 + 2.0 * omega)) * y_prev
                    yp_ref = y0 + h * f0_ref + omega * omega * (y_prev - y0 + h_prev * f0_ref)
                    lte_ref = ((1.0 + omega) / (2.0 + 3.0 * omega)) * (y1 - yp_ref)
                else:
                    gamma_ref = h
                    psi_ref = y0
                    lte_ref = 0.5 * (y1 - (y0 + h * f0_ref))
                res_vec = y1 - psi_ref - gamma_ref * f1_ref
                res_w = _wrms(res_vec, y0, y1, rtol, atol_vec)
                if not math.isfinite(res_w) or res_w > newton_tol:
                    violations.append({"step_id": sid, "reason": "jfnk_original_residual_exceeds_tol", "res_wrms": res_w, "newton_tol": newton_tol})
                    step_bad = True
                lte_w = _wrms(lte_ref, y0, y1, rtol, atol_vec)
                max_wrms = max(max_wrms, lte_w)
                if not math.isfinite(lte_w) or lte_w > 1.0 + wrms_slack:
                    violations.append({"step_id": sid, "reason": "jfnk_lte_exceeds_one", "lte_wrms": lte_w})
                    step_bad = True
        else:
            violations.append({"step_id": sid, "reason": f"unsupported_oracle_method:{method}"})
            step_bad = True

        prev_t1 = t1
        prev_y1 = y1
        prev_y0 = y0
        prev_h = h
        # A change of solver starts a new multistep history.
        prev_bdf_z_post = cur_bdf_z_post
        prev_bdf_q = cur_bdf_q
        if step_bad:
            false_acceptances += 1

    missing_ids = sorted(expected_ids - seen_ids)
    extra_ids = sorted(seen_ids - expected_ids)
    id_match = (
        order_exact_match
        and len(missing_ids) == 0
        and len(extra_ids) == 0
        and len(records) == expected_accept_count
    )
    if missing_ids:
        violations.append({"reason": "missing_step_ids", "count": len(missing_ids), "sample": missing_ids[:8]})
    if extra_ids:
        violations.append({"reason": "extra_step_ids", "count": len(extra_ids), "sample": extra_ids[:8]})

    return {
        "audit_kind": "independent_fp64_replay",
        "expected_accept_count": int(expected_accept_count),
        "audited_accept_count": int(len(seen_ids)),
        "record_count": int(len(records)),
        "step_id_set_exact_match": bool(id_match),
        "step_id_order_exact_match": bool(order_exact_match),
        "false_acceptances": int(false_acceptances),
        "violations_count": int(len(violations)),
        "violations": violations[:32],
        "traj_sha256": traj_sha256,
        "max_replayed_wrms": float(max_wrms),
        "max_replayed_bwd_err": float(max_bwd),
        "max_state_diff": float(max_state_diff),
        "passed": bool(id_match and false_acceptances == 0 and expected_accept_count > 0),
    }
