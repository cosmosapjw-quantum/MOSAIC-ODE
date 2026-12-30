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


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant disallowed in step ledger: {token!r}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key in step ledger: {k!r}")
        out[k] = v
    return out


def _strict_float(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _strict_int(value: Any) -> int | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    if not isinstance(value, (int, np.integer)):
        return None
    return int(value)


def _strict_bool(value: Any) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return None


def _strict_hex64(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _finite_vector(value: Any, size: int) -> np.ndarray | None:
    """The wire format is a flat sequence, even for Nordsieck columns."""
    if not isinstance(value, (list, tuple, np.ndarray)):
        return None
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
            obj = json.loads(
                line,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_no_duplicate_keys,
            )
            if not isinstance(obj, dict):
                raise ValueError("step ledger line must be a JSON object")
            rows.append(obj)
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
    expected_rtol: float | None = None,
    expected_atol: float | None = None,
    expected_atol_vec: np.ndarray | None = None,
    require_nonnegativity: bool | None = None,
    expected_derivative_policy: str | None = None,
    require_wrms_match: bool = False,
    wrms_match_tol: float = 1e-4,
    strict_bdf_transitions: bool = True,
    stages_sha256_bytes_map: dict[int, bytes] | None = None,
    require_stages_sha256_verified: bool = False,
) -> dict[str, Any]:
    """Independently verify every accepted step record in FP64 against original equations."""
    violations: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    false_acceptances = 0
    max_wrms = 0.0
    max_bwd = 0.0
    max_state_diff = 0.0
    fd_fallback_used = False
    prev_t1: float | None = None
    prev_y1: np.ndarray | None = None
    prev_y0: np.ndarray | None = None
    prev_h: float | None = None
    prev_method: str | None = None
    prev_bdf_z_post: np.ndarray | None = None
    prev_bdf_q: int = 0
    order_exact_match = True

    exp_count_strict = _strict_int(expected_accept_count)
    if exp_count_strict is None or exp_count_strict < 0:
        return {
            "audit_kind": "independent_fp64_replay",
            "expected_accept_count": None,
            "audited_accept_count": 0,
            "record_count": len(records) if isinstance(records, list) else 0,
            "step_id_set_exact_match": False,
            "step_id_order_exact_match": False,
            "false_acceptances": 1,
            "violations_count": 1,
            "violations": [{"reason": "invalid_expected_accept_count", "value": repr(expected_accept_count)}],
            "traj_sha256": traj_sha256,
            "max_replayed_wrms": 0.0,
            "max_replayed_bwd_err": 0.0,
            "max_state_diff": 0.0,
            "fd_fallback_used": False,
            "passed": False,
        }
    expected_accept_count = exp_count_strict
    expected_ids = set(range(expected_accept_count))

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            violations.append({"index": idx, "reason": "record_not_dict"})
            false_acceptances += 1
            continue
        sid = _strict_int(rec.get("step_id"))
        if sid is None or sid < 0:
            violations.append({"index": idx, "reason": "invalid_step_id", "step_id": repr(rec.get("step_id"))})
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

        method_raw = rec.get("method")
        dim = _strict_int(rec.get("dim"))
        t0 = _strict_float(rec.get("t0"))
        t1 = _strict_float(rec.get("t1"))
        h = _strict_float(rec.get("h"))
        rtol = _strict_float(rec.get("rtol"))
        atol_s = _strict_float(rec.get("atol"))
        nn_raw = rec.get("enforce_nonnegativity", False)
        enforce_nn = _strict_bool(nn_raw)
        nn_tol_raw = rec.get("nonneg_tol", 0.0)
        nn_tol = _strict_float(nn_tol_raw)
        if (
            not isinstance(method_raw, str)
            or not method_raw
            or dim is None
            or dim <= 0
            or t0 is None
            or t1 is None
            or h is None
            or rtol is None
            or atol_s is None
            or enforce_nn is None
            or nn_tol is None
        ):
            violations.append({"step_id": sid, "reason": "malformed_record_types"})
            false_acceptances += 1
            continue
        method = method_raw
        y0 = _finite_vector(rec.get("y0"), dim)
        y1 = _finite_vector(rec.get("y1"), dim)
        if "atol_vec" in rec and rec["atol_vec"] is not None:
            atol_vec = _finite_vector(rec["atol_vec"], dim)
        else:
            atol_vec = np.full(dim, atol_s, dtype=np.float64)

        if (
            y0 is None
            or y1 is None
            or atol_vec is None
            or h <= 0.0
            or t1 <= t0
            or rtol < 0.0
            or atol_s < 0.0
            or np.any(atol_vec < 0.0)
        ):
            violations.append({"step_id": sid, "reason": "nonfinite_or_invalid_time_state"})
            false_acceptances += 1
            continue

        if expected_rtol is not None:
            if abs(rtol - expected_rtol) > 1e-15 * abs(expected_rtol):
                violations.append({"step_id": sid, "reason": "rtol_mismatch_expected", "got": rtol, "expected": expected_rtol})
                step_bad = True
        if expected_atol is not None:
            if abs(atol_s - expected_atol) > 1e-15 * abs(expected_atol):
                violations.append({"step_id": sid, "reason": "atol_mismatch_expected", "got": atol_s, "expected": expected_atol})
                step_bad = True
        if expected_atol_vec is not None:
            exp_av = _finite_vector(expected_atol_vec, dim)
            if exp_av is None or not np.allclose(atol_vec, exp_av, rtol=1e-15, atol=0.0):
                violations.append({"step_id": sid, "reason": "atol_vec_mismatch_expected"})
                step_bad = True
        elif expected_atol is not None:
            if not np.allclose(atol_vec, expected_atol, rtol=1e-15, atol=0.0):
                violations.append({"step_id": sid, "reason": "atol_vec_forged_against_scalar_atol"})
                step_bad = True

        if expected_derivative_policy is not None:
            if rec.get("derivative_policy") != expected_derivative_policy:
                violations.append(
                    {
                        "step_id": sid,
                        "reason": "derivative_policy_mismatch",
                        "got": rec.get("derivative_policy"),
                        "expected": expected_derivative_policy,
                    }
                )
                step_bad = True

        ulp_t = max(math.ulp(t0), math.ulp(t1), float(np.finfo(np.float64).eps))
        t_eps = 0.5 * ulp_t + 0.5 * math.ulp(h)
        if abs((t1 - t0) - h) > t_eps:
            violations.append({"step_id": sid, "reason": "time_step_h_mismatch", "t0": t0, "t1": t1, "h": h})
            step_bad = True

        if prev_t1 is not None:
            gap_eps = 4.0 * max(math.ulp(prev_t1), math.ulp(t0), float(np.finfo(np.float64).eps))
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
            prev_scale = float(np.max(np.abs(prev_y1)))
            if y_jump > 1e-12 * prev_scale + 1e-15:
                violations.append({"step_id": sid, "reason": "state_discontinuity", "jump": y_jump})
                step_bad = True

        if require_nonnegativity is True and not enforce_nn:
            violations.append({"step_id": sid, "reason": "nonnegativity_required_but_disabled"})
            step_bad = True
        if enforce_nn:
            if nn_tol < 0.0 or nn_tol > max_nonneg_tol:
                violations.append({"step_id": sid, "reason": "nonneg_tol_inflated", "nonneg_tol": nn_tol})
                step_bad = True
            elif float(np.min(y1)) < -nn_tol:
                violations.append({"step_id": sid, "reason": "nonnegativity_violation", "min_y1": float(np.min(y1))})
                step_bad = True

        if branch_det_sign_expected is not None:
            bds = _strict_int(rec.get("branch_det_sign"))
            if bds is None:
                violations.append({"step_id": sid, "reason": "homotopy_branch_sign_missing_or_invalid"})
                step_bad = True
            elif bds != branch_det_sign_expected:
                violations.append(
                    {
                        "step_id": sid,
                        "reason": "homotopy_branch_discontinuity",
                        "expected": branch_det_sign_expected,
                        "got": bds,
                    }
                )
                step_bad = True

        wrms_rep = _strict_float(rec.get("wrms_reported"))
        if wrms_rep is None:
            violations.append({"step_id": sid, "reason": "wrms_reported_missing_or_invalid"})
            step_bad = True
        elif wrms_rep < 0.0 or wrms_rep > 1.0 + wrms_slack:
            violations.append({"step_id": sid, "reason": "reported_wrms_exceeds_gate", "wrms_reported": wrms_rep})
            step_bad = True

        def _check_wrms_match(replayed_wrms: float, label: str) -> None:
            nonlocal step_bad
            if require_wrms_match and wrms_rep is not None and math.isfinite(replayed_wrms):
                tol_w = wrms_match_tol * max(1.0, replayed_wrms) + wrms_match_tol
                if abs(wrms_rep - replayed_wrms) > tol_w:
                    violations.append(
                        {
                            "step_id": sid,
                            "reason": f"{label}_wrms_reported_mismatch",
                            "wrms_reported": wrms_rep,
                            "wrms_replayed": replayed_wrms,
                        }
                    )
                    step_bad = True

        def _check_stages_sha256(expected_arr: np.ndarray | None, tol_abs: np.ndarray | None, label: str, *, expected_nbytes: int | None = None, bdf_check: bool = False) -> None:
            nonlocal step_bad
            if "stages_sha256" not in rec:
                return
            sh = rec["stages_sha256"]
            if not _strict_hex64(sh):
                violations.append({"step_id": sid, "reason": f"{label}_stages_sha256_invalid"})
                step_bad = True
                return
            if stages_sha256_bytes_map is not None:
                if sid not in stages_sha256_bytes_map:
                    violations.append({"step_id": sid, "reason": f"{label}_stages_sha256_missing_sidecar"})
                    step_bad = True
                    return
                raw_b = stages_sha256_bytes_map[sid]
                if hashlib.sha256(raw_b).hexdigest() != sh:
                    violations.append({"step_id": sid, "reason": f"{label}_stages_sha256_mismatch"})
                    step_bad = True
                    return
                req_bytes = expected_nbytes if expected_nbytes is not None else (expected_arr.size * 8 if expected_arr is not None else 0)
                if req_bytes <= 0 or len(raw_b) != req_bytes:
                    violations.append({"step_id": sid, "reason": f"{label}_stages_bytes_size_mismatch"})
                    step_bad = True
                    return
                st_arr = np.frombuffer(raw_b, dtype=np.float64)
                if not np.all(np.isfinite(st_arr)):
                    violations.append({"step_id": sid, "reason": f"{label}_stages_sha256_nonfinite"})
                    step_bad = True
                    return
                if expected_arr is not None and tol_abs is not None:
                    if np.any(np.abs(st_arr.reshape(expected_arr.shape) - expected_arr) > tol_abs):
                        violations.append({"step_id": sid, "reason": f"{label}_stages_sha256_content_corrupted"})
                        step_bad = True
                elif bdf_check and y0 is not None:
                    Z_sc = st_arr.reshape(-1, dim)
                    if not _bdf_left_matches(Z_sc, y0) or not np.array_equal(Z_sc[0], y1):
                        violations.append({"step_id": sid, "reason": f"{label}_stages_sha256_content_corrupted"})
                        step_bad = True
            elif require_stages_sha256_verified:
                violations.append({"step_id": sid, "reason": f"{label}_stages_sha256_unverified"})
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
                ks = _finite_vector(rhs(t0 + C[s] * h, ys), dim)
                if ks is None:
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
                step_scale = float(max(np.max(np.abs(y0)), np.max(np.abs(y_ref))))
                eff_atol = min(state_atol, max(1e-15, 1e-9 * step_scale))
                if diff > eff_atol + state_rtol * float(np.max(np.abs(y_ref))):
                    violations.append({"step_id": sid, "reason": "rk_state_mismatch", "max_diff": diff})
                    step_bad = True
                if not math.isfinite(wrms_ref) or wrms_ref > 1.0 + wrms_slack:
                    violations.append({"step_id": sid, "reason": "rk_wrms_exceeds_one", "wrms_replayed": wrms_ref})
                    step_bad = True
                _check_wrms_match(wrms_ref, "rk")
                kscale = float(max(1.0, np.max(np.abs(K)), np.max(np.abs(y0)), np.max(np.abs(y_ref))))
                k_tol_global = 1e-8 * np.abs(K) + 64.0 * float(np.finfo(np.float64).eps) * kscale
                scale_j = atol_vec + rtol * np.maximum(np.abs(y0), np.abs(y_ref))
                k_tol_cap = 1e-8 * np.abs(K) + (1e-2 * scale_j / h)
                k_tol = np.minimum(k_tol_global, k_tol_cap)
                if require_stages and "stages" not in rec:
                    violations.append({"step_id": sid, "reason": "rk_stages_missing"})
                    step_bad = True
                elif check_stage_consistency and "stages" in rec:
                    st_arr = _finite_vector(rec["stages"], 7 * dim)
                    if st_arr is None:
                        violations.append({"step_id": sid, "reason": "rk_stages_malformed_or_nonfinite"})
                        step_bad = True
                    else:
                        sdiff_mat = np.abs(st_arr.reshape(7, dim) - K)
                        if np.any(sdiff_mat > k_tol):
                            violations.append({"step_id": sid, "reason": "rk_dense_stage_corrupted", "stage_diff": float(np.max(sdiff_mat))})
                            step_bad = True
                if check_stage_consistency and "stages_sha256" in rec:
                    _check_stages_sha256(K, k_tol, "rk")

        elif method == "RODAS5P":
            inv_hg = 1.0 / (h * _RODAS_GAMMA)
            bwd_rep = _strict_float(rec.get("backward_error_reported"))
            if bwd_rep is None:
                violations.append({"step_id": sid, "reason": "rodas_bwd_reported_missing_or_invalid"})
                step_bad = True
            elif bwd_rep < 0.0 or bwd_rep > bwd_tol:
                violations.append({"step_id": sid, "reason": "rodas_bwd_reported_exceeds_tol", "bwd_reported": bwd_rep})
                step_bad = True
            f0_ref = _finite_vector(rhs(t0, y0), dim)
            ft_ref = _finite_vector(time_deriv(t0, y0), dim) if time_deriv is not None else np.zeros(dim)
            if f0_ref is None or ft_ref is None:
                violations.append({"step_id": sid, "reason": "rodas_base_rhs_nonfinite"})
                step_bad = True
            else:
                W_band = None
                W_dense = None
                jac_setup_bad = False
                try:
                    if rodas_W_banded is not None:
                        lb, ub, ab = rodas_W_banded(y0, inv_hg)
                        ab_arr = np.asarray(ab, dtype=np.float64)
                        if (
                            type(lb) is not int or type(ub) is not int or lb < 0 or ub < 0
                            or ab_arr.shape != (lb + ub + 1, dim) or not np.all(np.isfinite(ab_arr))
                        ):
                            raise ValueError("invalid banded Jacobian shape or nonfinite entries")
                        W_band = (lb, ub, ab_arr)
                    elif jac_dense is not None:
                        J = np.asarray(jac_dense(t0, y0), dtype=np.float64)
                        if J.shape != (dim, dim) or not np.all(np.isfinite(J)):
                            raise ValueError(f"invalid dense Jacobian shape {J.shape}, expected ({dim}, {dim})")
                        W_dense = inv_hg * np.eye(dim) - J
                    else:
                        fd_fallback_used = True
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
                except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
                    violations.append({"step_id": sid, "reason": "rodas_invalid_jacobian", "error": str(exc)})
                    jac_setup_bad = True
                U = np.zeros((8, dim), dtype=np.float64)
                stage_bad = jac_setup_bad
                if not stage_bad:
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
                    try:
                        us, bwd = _solve_linear_rodas(W_dense, W_band, srhs)
                    except (np.linalg.LinAlgError, ValueError) as exc:
                        violations.append({"step_id": sid, "stage": s, "reason": "rodas_singular_linear_system", "error": str(exc)})
                        stage_bad = True
                        break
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
                    scale_y = max(1e-15, float(max(np.max(np.abs(y0)), np.max(np.abs(y_ref)))))
                    has_exact_jac = (rodas_W_banded is not None or jac_dense is not None)
                    eff_atol = min(state_atol, max(1e-15, 1e-8 * scale_y)) if has_exact_jac else max(state_atol, 1e-6 * max(1.0, scale_y))
                    if diff > eff_atol + state_rtol * scale_y:
                        violations.append({"step_id": sid, "reason": "rodas_state_mismatch", "max_diff": diff})
                        step_bad = True
                    if not math.isfinite(wrms_ref) or wrms_ref > 1.0 + wrms_slack:
                        violations.append({"step_id": sid, "reason": "rodas_wrms_exceeds_one", "wrms_replayed": wrms_ref})
                        step_bad = True
                    _check_wrms_match(wrms_ref, "rodas")
                    uscale = max(1e-15, float(np.max(np.abs(U))))
                    u_tol = 1e-6 * np.abs(U) + 1e-10 * uscale
                    if require_stages and "stages" not in rec:
                        violations.append({"step_id": sid, "reason": "rodas_stages_missing"})
                        step_bad = True
                    elif check_stage_consistency and "stages" in rec:
                        st_arr = _finite_vector(rec["stages"], 8 * dim)
                        if st_arr is None:
                            violations.append({"step_id": sid, "reason": "rodas_stages_malformed_or_nonfinite"})
                            step_bad = True
                        else:
                            sdiff_mat = np.abs(st_arr.reshape(8, dim) - U)
                            if np.any(sdiff_mat > u_tol):
                                violations.append({"step_id": sid, "reason": "rodas_dense_stage_corrupted", "stage_diff": float(np.max(sdiff_mat))})
                                step_bad = True
                    if check_stage_consistency and "stages_sha256" in rec:
                        _check_stages_sha256(U, u_tol, "rodas")

        elif method == "BDF":
            q = _strict_int(rec.get("order"))
            if q is None or q not in _BDF_ERR_CONST:
                violations.append({"step_id": sid, "reason": "bdf_invalid_order", "order": rec.get("order")})
                step_bad = True
            elif "y_pred" not in rec or "z1_post" not in rec or "err_or_delta" not in rec:
                violations.append({"step_id": sid, "reason": "bdf_missing_required_fields"})
                step_bad = True
            else:
                expected_tol = max(1e-12, max_bdf_newton_tol_factor / float(q + 1))
                if "newton_tol" in rec and rec["newton_tol"] is not None:
                    ntol_rep = _strict_float(rec["newton_tol"])
                    if ntol_rep is None or ntol_rep <= 0.0 or ntol_rep > expected_tol:
                        violations.append({"step_id": sid, "reason": "bdf_newton_tol_forged", "newton_tol": rec.get("newton_tol"), "expected_max": expected_tol})
                        step_bad = True
                f1_ref = _finite_vector(rhs(t1, y1), dim)
                y_pred = _finite_vector(rec["y_pred"], dim)
                z1_post = _finite_vector(rec["z1_post"], dim)
                delta = _finite_vector(rec["err_or_delta"], dim)
                if f1_ref is None or y_pred is None or z1_post is None or delta is None:
                    violations.append({"step_id": sid, "reason": "bdf_nonfinite_or_bad_shape"})
                    step_bad = True
                else:
                    if strict_bdf_transitions and prev_bdf_q == 2 and q == 2 and prev_h is not None:
                        if (h / prev_h) > (1.0 + math.sqrt(2.0) + 1e-6):
                            violations.append({"step_id": sid, "reason": "bdf2_step_ratio_unstable", "ratio": h / prev_h})
                            step_bad = True
                    if strict_bdf_transitions and prev_bdf_q > 0 and q > 1 and q < prev_bdf_q - 1:
                        violations.append({"step_id": sid, "reason": "bdf_multi_order_drop_violation", "prev_order": prev_bdf_q, "order": q})
                        step_bad = True
                    f0_ref: np.ndarray | None = None
                    if prev_bdf_z_post is None:
                        f0_ref = _finite_vector(rhs(t0, y0), dim)
                        if f0_ref is None or not _bdf_left_matches(
                            np.stack((y_pred, h * f0_ref)), y0
                        ):
                            violations.append({"step_id": sid, "reason": "bdf_initial_predictor_mismatch"})
                            step_bad = True
                    delta_ref = y1 - y_pred
                    dscale = max(1e-15, float(np.max(np.abs(y1))))
                    if float(np.max(np.abs(delta_ref - delta))) > 1e-10 * dscale + 1e-15:
                        violations.append({"step_id": sid, "reason": "bdf_delta_mismatch"})
                        step_bad = True
                    lte_wrms = _BDF_ERR_CONST[q] * _wrms(delta_ref, y0, y1, rtol, atol_vec)
                    max_wrms = max(max_wrms, lte_wrms)
                    if not math.isfinite(lte_wrms) or lte_wrms > 1.0 + wrms_slack:
                        violations.append({"step_id": sid, "reason": "bdf_lte_exceeds_one", "wrms_replayed": lte_wrms})
                        step_bad = True
                    _check_wrms_match(lte_wrms, "bdf")
                    l1 = float(_GEAR_L[q][1])
                    gamma_bdf = h / l1
                    colloc_res = (z1_post - h * f1_ref) / l1
                    colloc_w = _wrms(colloc_res, y0, y1, rtol, atol_vec)
                    colloc_gate = 2.0 * expected_tol
                    if jac_dense is not None:
                        J1 = np.asarray(jac_dense(t1, y1), dtype=np.float64)
                        W1 = np.eye(dim) - gamma_bdf * J1
                        try:
                            defect = np.linalg.solve(W1, colloc_res)
                        except np.linalg.LinAlgError as exc:
                            violations.append({"step_id": sid, "reason": "bdf_singular_collocation_matrix", "error": str(exc)})
                            step_bad = True
                        else:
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
                        z1_tol_v = 4.0 * float(np.finfo(np.float64).eps) * np.maximum(1e-15, np.abs(z1_post)) + 1e-15
                        yp_tol_v = 4.0 * float(np.finfo(np.float64).eps) * np.maximum(1e-15, np.abs(y_pred)) + 1e-15
                        if np.any(np.abs(Z_post[1] - z1_post) > z1_tol_v):
                            violations.append({"step_id": sid, "reason": "bdf_z1_post_stage_mismatch"})
                            step_bad = True
                        if np.any(np.abs(Z_pred[0] - y_pred) > yp_tol_v):
                            violations.append({"step_id": sid, "reason": "bdf_y_pred_aux_mismatch"})
                            step_bad = True
                        if prev_bdf_z_post is None:
                            if (f0_ref is None or np.any(Z_pred[2:] != 0.)
                                    or not np.allclose(Z_pred[1], h * f0_ref, rtol=1e-9, atol=np.minimum(atol_vec, 1e-12))):
                                violations.append({"step_id": sid, "reason": "bdf_unbound_initial_history"})
                                step_bad = True
                        elif prev_h is not None:
                            old = np.zeros_like(Z_pred)
                            kmax = min(q, prev_bdf_q)
                            old[:kmax + 1] = prev_bdf_z_post[:kmax + 1]
                            if q == prev_bdf_q + 1:
                                prev_y1_v = _finite_vector(records[idx - 1].get("y1"), dim)
                                prev_yp_v = _finite_vector(records[idx - 1].get("y_pred"), dim)
                                if prev_y1_v is None or prev_yp_v is None:
                                    violations.append({"step_id": sid, "reason": "bdf_prev_delta_unavailable"})
                                    step_bad = True
                                else:
                                    prev_delta_ref = prev_y1_v - prev_yp_v
                                    old[q] = _GEAR_L[prev_bdf_q][-1] / q * prev_delta_ref
                            ratio = h / prev_h
                            with np.errstate(over="ignore", invalid="ignore"):
                                powers = np.power(ratio, np.arange(q + 1))
                                transform = np.array([[math.comb(k, j) * powers[k]
                                                       for k in range(q + 1)] for j in range(q + 1)])
                                expected = transform @ old
                            z_atol = np.minimum(atol_vec, 1e-12)
                            valid_history = q <= prev_bdf_q + 1 and np.allclose(
                                Z_pred, expected, rtol=1e-9, atol=z_atol)
                            if not valid_history and q == 1:
                                f0 = _finite_vector(rhs(t0, y0), dim)
                                valid_history = f0 is not None and np.allclose(
                                    Z_pred, np.stack((y0 + h * f0, h * f0)),
                                    rtol=1e-9, atol=z_atol)
                            if not valid_history:
                                violations.append({"step_id": sid, "reason": "bdf_history_chain_mismatch"})
                                step_bad = True
                        lvec = _GEAR_L[q]
                        Z_exp = Z_pred + np.outer(lvec, delta_ref)
                        zdiff = float(np.max(np.abs(Z_post - Z_exp)))
                        zscale = max(1e-15, float(np.max(np.abs(Z_post))))
                        if zdiff > 1e-10 * zscale + 1e-15:
                            violations.append({"step_id": sid, "reason": "bdf_nordsieck_update_mismatch", "z_diff": zdiff})
                            step_bad = True
                        cur_bdf_z_post = Z_post
                        cur_bdf_q = q
                        max_state_diff = max(max_state_diff, zdiff)
                        if check_stage_consistency and "stages_sha256" in rec:
                            _check_stages_sha256(
                                Z_post,
                                1e-10 * np.maximum(1e-15, np.abs(Z_post)) + 1e-15,
                                "bdf",
                                expected_nbytes=size * 8,
                            )
                    elif "stages" in rec or "aux" in rec:
                        violations.append({"step_id": sid, "reason": "bdf_stages_malformed_or_nonfinite"})
                        step_bad = True
                    elif "stages_sha256" in rec:
                        _check_stages_sha256(None, None, "bdf", expected_nbytes=size * 8, bdf_check=True)
                    else:
                        violations.append({"step_id": sid, "reason": "bdf_stages_missing"})
                        step_bad = True

        elif method == "JFNK":
            ntol_raw = rec.get("newton_tol")
            newton_tol = _strict_float(ntol_raw)
            if newton_tol is None:
                violations.append({"step_id": sid, "reason": "jfnk_newton_tol_missing_or_invalid"})
                step_bad = True
                newton_tol = max_jfnk_newton_tol
            elif newton_tol <= 0.0 or newton_tol > max_jfnk_newton_tol:
                violations.append({"step_id": sid, "reason": "jfnk_newton_tol_forged", "newton_tol": newton_tol, "max_allowed": max_jfnk_newton_tol})
                step_bad = True
            use_bdf2_val = _strict_bool(rec.get("use_bdf2", False))
            if use_bdf2_val is None:
                violations.append({"step_id": sid, "reason": "jfnk_use_bdf2_invalid"})
                step_bad = True
                use_bdf2 = False
            else:
                use_bdf2 = use_bdf2_val
            if "order" in rec and rec["order"] is not None:
                j_ord = _strict_int(rec["order"])
                expected_ord = 2 if use_bdf2 else 1
                if j_ord is None or j_ord != expected_ord:
                    violations.append({"step_id": sid, "reason": "jfnk_invalid_order", "order": rec.get("order"), "expected": expected_ord})
                    step_bad = True
            if use_bdf2:
                if prev_method != "JFNK" or prev_y0 is None or prev_h is None:
                    violations.append({"step_id": sid, "reason": "jfnk_bdf2_without_history"})
                    step_bad = True
                    prev_t1, prev_y1, prev_y0, prev_h, prev_method = t1, y1, y0, h, method
                    prev_bdf_z_post = None
                    prev_bdf_q = 0
                    false_acceptances += 1
                    continue
                h_prev = _strict_float(rec.get("h_prev"))
                y_prev = _finite_vector(rec.get("y_prev"), dim)
                if h_prev is None or h_prev <= 0.0 or y_prev is None:
                    violations.append({"step_id": sid, "reason": "jfnk_invalid_prev_history"})
                    step_bad = True
                    prev_t1, prev_y1, prev_y0, prev_h, prev_method = t1, y1, y0, h, method
                    prev_bdf_z_post = None
                    prev_bdf_q = 0
                    false_acceptances += 1
                    continue
                if abs(h_prev - prev_h) > 16.0 * float(np.finfo(np.float64).eps) * abs(prev_h):
                    violations.append({"step_id": sid, "reason": "jfnk_h_prev_mismatch", "h_prev": h_prev, "expected": prev_h})
                    step_bad = True
                if float(np.max(np.abs(y_prev - prev_y0))) > 1e-12 * float(np.max(np.abs(prev_y0))) + 1e-15:
                    violations.append({"step_id": sid, "reason": "jfnk_y_prev_mismatch"})
                    step_bad = True
            else:
                h_prev = h
                y_prev = y0

            f0_ref = _finite_vector(rhs(t0, y0), dim)
            f1_ref = _finite_vector(rhs(t1, y1), dim)
            if f0_ref is None or f1_ref is None:
                violations.append({"step_id": sid, "reason": "jfnk_rhs_nonfinite"})
                step_bad = True
            else:
                if "f0" in rec and rec["f0"] is not None:
                    f0_rec = _finite_vector(rec["f0"], dim)
                    if f0_rec is None or float(np.max(np.abs(f0_rec - f0_ref))) > 1e-10 * max(1e-15, float(np.max(np.abs(f0_ref)))) + 1e-15:
                        violations.append({"step_id": sid, "reason": "jfnk_f0_mismatch_or_nonfinite"})
                        step_bad = True
                if "f1" in rec and rec["f1"] is not None:
                    f1_rec = _finite_vector(rec["f1"], dim)
                    if f1_rec is None or float(np.max(np.abs(f1_rec - f1_ref))) > 1e-10 * max(1e-15, float(np.max(np.abs(f1_ref)))) + 1e-15:
                        violations.append({"step_id": sid, "reason": "jfnk_f1_mismatch_or_nonfinite"})
                        step_bad = True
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
                _check_wrms_match(lte_w, "jfnk")
        else:
            violations.append({"step_id": sid, "reason": f"unsupported_oracle_method:{method}"})
            step_bad = True

        prev_t1 = t1
        prev_y1 = y1
        prev_y0 = y0
        prev_h = h
        prev_method = method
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
        "fd_fallback_used": bool(fd_fallback_used),
        "passed": bool(id_match and false_acceptances == 0 and expected_accept_count > 0),
    }
