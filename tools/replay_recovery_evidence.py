#!/usr/bin/env python3
"""Standalone read-only scientific verifier and ledger binder for P02.

Recomputes bindings, step fingerprints, 101-point trajectory reconstructions,
LOCO designs, Section F confirmation statistics, and package/replay separation
directly from raw files without trusting summary JSON booleans.

Shares ZERO implementation code with C++/CUDA integrators or with
benchmarks/step_oracle.py, benchmarks/qualification.py,
benchmarks/recovery_loco.py, benchmarks/recovery_probe.py, or
tools/validate_mosaic_shared.py.

Never writes into evidence directories and never issues release or campaign
launch authority.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import struct
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats
from scipy.linalg import solve_banded

# ---------------------------------------------------------------------------
# Constants & Canonical Specs
# ---------------------------------------------------------------------------

STEP_FINGERPRINT_VERSION = "MOSAIC-STEP-FP-V1"
_STEP_FP_INIT = hashlib.sha256(b"MOSAIC-STEP-FP-V1\x00").digest()

STEP_FINGERPRINT_SPEC: dict[str, Any] = {
    "version": STEP_FINGERPRINT_VERSION,
    "algorithm": "SHA-256 rolling chain over little-endian binary frames",
    "init_digest": "SHA256(b'MOSAIC-STEP-FP-V1\\x00')  # 32 bytes",
    "step_frame": "h_k (32B) || uint64_le(step_id) || float64_le(t0) || float64_le(t1) || uint64_le(dim) || float64_le[dim](y1)",
    "update": "h_{k+1} = SHA256(step_frame)",
    "frame_bytes": "64 + 8 * dim",
    "output": "lowercase 64-hex encoding of h_N",
    "ordering": "strictly ascending step_id matching ledger sequence with zero gaps/duplicates",
    "finiteness": "t0, t1, and all dim entries of y1 must be finite IEEE-754 float64",
    "signed_zero": "preserved verbatim via IEEE-754 bit pattern (matches C++ memcpy of double)",
    "intended_use": "Emitted inside timed runs and cross-checked against shadow audit ledgers to detect un-audited interior step divergence",
}

CONFIRM_CELLS: tuple[tuple[str, int, float], ...] = (
    ("brusselator", 512, 1e-4),
    ("brusselator", 512, 1e-6),
    ("brusselator", 512, 1e-8),
    ("brusselator", 2048, 1e-4),
    ("brusselator", 2048, 1e-6),
    ("brusselator", 2048, 1e-8),
    ("gray_scott", 2048, 1e-4),
    ("gray_scott", 2048, 1e-6),
    ("gray_scott", 2048, 1e-8),
    ("allen_cahn", 4096, 1e-4),
    ("allen_cahn", 4096, 1e-6),
    ("allen_cahn", 4096, 1e-8),
)

MODEL_FAMILIES: tuple[str, ...] = ("brusselator", "gray_scott", "allen_cahn")
PAIRS_PER_CELL = 15
BANDS_COUNT = 3
PAIRS_PER_BAND_PER_CELL = 5
BOOTSTRAP_SEED = 20261214
BOOTSTRAP_DRAWS = 10000
CAL_T_SPANS: dict[int, float] = {0: 10.0, 1: 10.0, 2: 100.0, 3: 10.0}
LOCO_METRICS: tuple[str, ...] = ("cpu", "serial_wall", "serial_comp", "overlap")
PACKAGE_FLAGS: tuple[str, ...] = (
    "wheel_ok",
    "sdist_ok",
    "origin_relocation_ok",
    "missing_fallback_ok",
    "rollback_ok",
)

_DERIVATIVE_POLICIES = frozenset(
    {"FUNCTION_ONLY", "FORBIDDEN", "PROVIDED_ONLY", "ALLOW_FD"}
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_UNSET = object()

# Independent dense-output polynomial constants matching published tableaux.
_DOPRI5_DENSE_D = np.array(
    [
        -12715105075.0 / 11282082432.0,
        0.0,
        87487479700.0 / 32700410799.0,
        -10690763975.0 / 1880347072.0,
        701980252875.0 / 199316789632.0,
        -1453857185.0 / 822651844.0,
        69997945.0 / 29380423.0,
    ],
    dtype=np.float64,
)
_TSIT5_DENSE_D = np.array(
    [
        -0.9094322442332105,
        0.1675905547539352,
        1.8545989824582099,
        -4.869163534275712,
        0.38023592987152477,
        2.098977270253027,
        1.2771930411722257,
    ],
    dtype=np.float64,
)
_RODAS5P_DENSE_H = np.array(
    [
        [
            25.948786856663858, -2.5579724845846235, 10.433815404888879, -2.3679251022685204,
            0.524948541321073, 1.1241088310450404, 0.4272876194431874, -0.17202221070155493,
        ],
        [
            -9.91568850695171, -0.9689944594115154, 3.0438037242978453, -24.495224566215796,
            20.176138334709044, 15.98066361424651, -6.789040303419874, -6.710236069923372,
        ],
        [
            11.419903575922262, 2.8879645146136994, 72.92137995996029, 80.12511834622643,
            -52.072871366152654, -59.78993625266729, -0.15582684282751913, 4.883087185713722,
        ],
    ],
    dtype=np.float64,
)

# Independent RODAS5P tableau for optional equation-level replay (zero import coupling).
_RODAS_GAMMA = 0.21193756319429014
_RODAS_C = np.array(
    [0.0, 0.6358126895828704, 0.4095798393397535, 0.9769306725060716, 0.4288403609558664, 1.0, 1.0, 1.0],
    dtype=np.float64,
)
_RODAS_B = np.array(
    [-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1.0, 1.0, 1.0],
    dtype=np.float64,
)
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


# ---------------------------------------------------------------------------
# Errors & Strict JSON / Type Validation
# ---------------------------------------------------------------------------

class VerificationError(ValueError):
    """Structured failure raised on tampering, drift, or contract violation."""

    def __init__(self, code: str, message: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.detail = detail or {}


def _err(errors: list[dict[str, Any]], code: str, message: str, **detail: Any) -> None:
    item: dict[str, Any] = {"code": code, "message": message}
    if detail:
        item["detail"] = detail
    errors.append(item)


def _reject_constant(token: str) -> Any:
    raise VerificationError("nonfinite_json_constant", f"disallowed JSON constant {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerificationError("duplicate_json_key", f"duplicate key {k!r}", {"key": k})
        out[k] = v
    return out


def _assert_finite_tree(value: Any, path: str = "$") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise VerificationError("nonfinite_number", f"non-finite float at {path}", {"path": path, "value": repr(value)})
    elif isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise VerificationError("invalid_json_key", f"non-string key at {path}")
            _assert_finite_tree(v, f"{path}.{k}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_finite_tree(item, f"{path}[{idx}]")


def strict_json_loads(raw: str | bytes) -> Any:
    """Parse JSON strictly: reject duplicate keys, NaN/Inf tokens, and float overflow."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise VerificationError("invalid_utf8", f"UTF-8 decode failed: {exc}") from exc
    elif isinstance(raw, str):
        text = raw
    else:
        raise VerificationError("invalid_json_input", f"expected str or bytes, got {type(raw).__name__}")
    try:
        obj = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except VerificationError:
        raise
    except json.JSONDecodeError as exc:
        raise VerificationError("malformed_json", f"JSON syntax error: {exc}") from exc
    _assert_finite_tree(obj)
    # Double-check canonical serialization refuses NaN/Inf
    json.dumps(obj, allow_nan=False)
    return obj


def strict_json_load(path: str | Path) -> Any:
    p = Path(path)
    if not p.is_file():
        raise VerificationError("missing_file", f"file not found: {p}", {"path": str(p)})
    return strict_json_loads(p.read_bytes())


def strict_jsonl_load(path: str | Path) -> list[dict[str, Any]]:
    """Sequentially read JSONL lines strictly (read-only, single-threaded)."""
    p = Path(path)
    if not p.is_file():
        raise VerificationError("missing_file", f"ledger not found: {p}", {"path": str(p)})
    rows: list[dict[str, Any]] = []
    with p.open("rb") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            if not raw_line.strip():
                continue
            obj = strict_json_loads(raw_line)
            if not isinstance(obj, dict):
                raise VerificationError(
                    "malformed_ledger_row",
                    f"line {line_no} is not a JSON object",
                    {"line": line_no},
                )
            rows.append(obj)
    return rows


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise VerificationError("missing_file", f"file not found: {p}", {"path": str(p)})
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_int(v: Any) -> bool:
    return type(v) is int or (isinstance(v, np.integer) and not isinstance(v, np.bool_))


def _is_float_num(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return False
    if not isinstance(v, (int, float, np.integer, np.floating)):
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError, OverflowError):
        return False


def _is_bool(v: Any) -> bool:
    return type(v) is bool or isinstance(v, np.bool_)


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and bool(_HEX64_RE.fullmatch(v))


def _is_hex40(v: Any) -> bool:
    return isinstance(v, str) and bool(_HEX40_RE.fullmatch(v))


def _is_nonempty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _as_finite_f64_vec(value: Any, size: int | None = None) -> np.ndarray | None:
    if not isinstance(value, (list, tuple, np.ndarray)):
        return None
    if isinstance(value, (list, tuple)):
        if any(not _is_float_num(x) for x in value):
            return None
        arr = np.asarray([float(x) for x in value], dtype="<f8")
    else:
        if value.ndim != 1 or value.dtype.kind not in "fiu":
            return None
        arr = np.ascontiguousarray(value, dtype="<f8")
    if size is not None and arr.shape != (size,):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def _normalize_policy(policy: Any) -> str | None:
    if not isinstance(policy, str) or not policy.strip():
        return None
    norm = policy.strip().upper()
    return norm if norm in _DERIVATIVE_POLICIES else None


def compute_traj_sha256(dim: int, n_outputs: int, accepted_steps: int, traj: np.ndarray) -> str:
    """Match IEEE-754 little-endian trajectory hash framing."""
    arr = np.ascontiguousarray(traj, dtype="<f8")
    if arr.size != dim * n_outputs:
        raise VerificationError(
            "traj_size_mismatch",
            f"traj has {arr.size} elements, expected {dim * n_outputs}",
        )
    hdr = struct.pack("<QQQ", int(dim), int(n_outputs), int(accepted_steps))
    return hashlib.sha256(hdr + arr.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Lightweight Deterministic Step Fingerprint (MOSAIC-STEP-FP-V1)
# ---------------------------------------------------------------------------

def compute_step_fingerprint(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_offset: int = 0,
    verify_order: bool = True,
) -> str:
    """Compute MOSAIC-STEP-FP-V1 rolling SHA-256 chain over accepted steps.

    Each step record must provide:
      - ``step_id``: non-negative strict integer
      - ``t0``, ``t1``: finite IEEE-754 float64
      - ``y1``: finite 1-D float64 vector of length ``dim`` (optional ``dim`` field cross-checked)

    Returns lowercase 64-char hex digest.
    """
    if not _is_int(expected_offset) or int(expected_offset) < 0:
        raise VerificationError("invalid_offset", f"expected_offset must be non-negative int, got {expected_offset!r}")
    if not records:
        raise VerificationError("empty_records", "cannot fingerprint an empty step sequence")
    digest = _STEP_FP_INIT
    seen_ids: set[int] = set()
    prev_sid: int | None = None
    pack_hdr = struct.Struct("<QddQ")
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise VerificationError("malformed_ledger_row", f"record {idx} is not a mapping")
        sid = rec.get("step_id")
        if not _is_int(sid) or int(sid) < 0:
            raise VerificationError("invalid_step_id", f"invalid step_id {sid!r} at index {idx}")
        sid_i = int(sid)
        if sid_i in seen_ids:
            raise VerificationError("duplicate_step_id", f"duplicate step_id {sid_i}", {"step_id": sid_i})
        seen_ids.add(sid_i)
        if verify_order:
            exp_sid = int(expected_offset) + idx
            if sid_i != exp_sid:
                raise VerificationError(
                    "step_id_order_mismatch",
                    f"expected step_id {exp_sid} at index {idx}, got {sid_i}",
                    {"index": idx, "expected": exp_sid, "got": sid_i},
                )
        elif prev_sid is not None and sid_i <= prev_sid:
            raise VerificationError(
                "step_id_not_monotonic",
                f"step_id {sid_i} not strictly greater than {prev_sid}",
            )
        prev_sid = sid_i

        t0_raw = rec.get("t0")
        t1_raw = rec.get("t1")
        if not _is_float_num(t0_raw) or not _is_float_num(t1_raw):
            raise VerificationError("nonfinite_time", f"non-finite or invalid t0/t1 at step_id {sid_i}")
        t0 = float(t0_raw)
        t1 = float(t1_raw)
        if t1 <= t0:
            raise VerificationError("invalid_time_interval", f"t1 <= t0 at step_id {sid_i}", {"t0": t0, "t1": t1})

        dim_raw = rec.get("dim")
        y1 = _as_finite_f64_vec(rec.get("y1"), int(dim_raw) if _is_int(dim_raw) and int(dim_raw) > 0 else None)
        if y1 is None or y1.size == 0:
            raise VerificationError("invalid_y1", f"missing, wrong-size, or non-finite y1 at step_id {sid_i}")
        if dim_raw is not None and (not _is_int(dim_raw) or int(dim_raw) != int(y1.size)):
            raise VerificationError("dim_mismatch", f"dim mismatch at step_id {sid_i}")

        frame = digest + pack_hdr.pack(sid_i, t0, t1, int(y1.size)) + y1.tobytes()
        digest = hashlib.sha256(frame).digest()
    return digest.hex()


def benchmark_step_fingerprint(records: Sequence[Mapping[str, Any]], repeats: int = 20) -> dict[str, Any]:
    """Measure Python overhead of MOSAIC-STEP-FP-V1 on real or fixture records."""
    if repeats < 1 or not records:
        raise ValueError("repeats >= 1 and non-empty records required")
    # Warm once, then measure wall-clock ns across repeats
    fp = compute_step_fingerprint(records)
    # Also measure pure hashing cost with pre-parsed float64 buffers (closer to C++ hot loop)
    preparsed = [
        (int(r["step_id"]), float(r["t0"]), float(r["t1"]), int(len(r["y1"])), np.asarray(r["y1"], dtype="<f8").tobytes())
        for r in records
    ]
    pack_hdr = struct.Struct("<QddQ")
    t0_full = time.perf_counter_ns()
    for _ in range(repeats):
        out = compute_step_fingerprint(records)
        if out != fp:
            raise VerificationError("fingerprint_nondeterministic", "fingerprint changed across repeats")
    t1_full = time.perf_counter_ns()
    t0_raw = time.perf_counter_ns()
    for _ in range(repeats):
        d = _STEP_FP_INIT
        for sid, s0, s1, dim, yb in preparsed:
            d = hashlib.sha256(d + pack_hdr.pack(sid, s0, s1, dim) + yb).digest()
        if d.hex() != fp:
            raise VerificationError("fingerprint_mismatch", "preparsed chain diverged from record chain")
    t1_raw = time.perf_counter_ns()
    n_steps = len(records)
    total_payload_bytes = sum(64 + len(yb) for _, _, _, _, yb in preparsed)
    return {
        "spec_version": STEP_FINGERPRINT_VERSION,
        "step_count": n_steps,
        "dim": int(preparsed[0][3]),
        "repeats": repeats,
        "fingerprint": fp,
        "python_record_total_us": (t1_full - t0_full) / (1000.0 * repeats),
        "python_record_per_step_us": (t1_full - t0_full) / (1000.0 * repeats * n_steps),
        "python_preparsed_bytes_total_us": (t1_raw - t0_raw) / (1000.0 * repeats),
        "python_preparsed_bytes_per_step_us": (t1_raw - t0_raw) / (1000.0 * repeats * n_steps),
        "total_hashed_bytes": total_payload_bytes,
    }


# ---------------------------------------------------------------------------
# Dense Polynomial & Clipped Endpoint Reconstruction
# ---------------------------------------------------------------------------

def _eval_dense_step(rec: Mapping[str, Any], t_query: float, dim: int) -> tuple[np.ndarray | None, str | None]:
    """Reconstruct state at t_query in (t0, t1) from declared dense coefficients or stages."""
    t0 = float(rec["t0"])
    t1 = float(rec["t1"])
    h = t1 - t0
    if not (h > 0.0) or not (t0 <= t_query <= t1):
        return None, None
    theta = max(0.0, min(1.0, (t_query - t0) / h))
    y0 = _as_finite_f64_vec(rec.get("y0"), dim)
    y1 = _as_finite_f64_vec(rec.get("y1"), dim)
    if y0 is None or y1 is None:
        return None, None

    # 1. Explicit monomial/scaled polynomial coefficients in theta: sum_{k=0}^{d} c_k * theta^k
    if "dense_coeffs" in rec and rec["dense_coeffs"] is not None:
        coeffs = rec["dense_coeffs"]
        if not isinstance(coeffs, list) or not coeffs:
            return None, None
        degree = len(coeffs) - 1
        mat = np.empty((degree + 1, dim), dtype=np.float64)
        for k, row in enumerate(coeffs):
            v = _as_finite_f64_vec(row, dim)
            if v is None:
                return None, None
            mat[k] = v
        basis = str(rec.get("dense_basis", "theta")).lower()
        u = (theta - 1.0) if basis in ("s", "nordsieck", "theta_minus_1") else theta
        val = mat[degree].copy()
        for k in range(degree - 1, -1, -1):
            val = val * u + mat[k]
        return val, "dense_poly"

    method = str(rec.get("method", "")).upper()
    if "stages" not in rec or rec["stages"] is None:
        return None, None

    # 2. Method-specific continuous dense output matching step_audit_jsonl.hpp & C++ integrators
    if method in ("DOPRI5", "TSIT5"):
        st = _as_finite_f64_vec(rec["stages"], 7 * dim)
        if st is None:
            return None, None
        K = st.reshape(7, dim)
        d = _TSIT5_DENSE_D if method == "TSIT5" else _DOPRI5_DENSE_D
        one_m_th = 1.0 - theta
        r1 = y0
        r2 = y1 - r1
        r3 = h * K[0] - r2
        r4 = r2 - h * K[6] - r3
        r5 = h * (d @ K)
        y_out = r1 + theta * (r2 + one_m_th * (r3 + theta * (r4 + one_m_th * r5)))
        return y_out, f"dense_{method.lower()}"

    if method == "RODAS5P":
        st = _as_finite_f64_vec(rec["stages"], 8 * dim)
        if st is None:
            return None, None
        U = st.reshape(8, dim)
        r0 = _RODAS5P_DENSE_H[0] @ U
        r1 = _RODAS5P_DENSE_H[1] @ U
        r2 = _RODAS5P_DENSE_H[2] @ U
        th1m = theta * (1.0 - theta)
        y_out = y0 + theta * (y1 - y0) + th1m * (r0 + theta * (r1 + theta * r2))
        return y_out, "dense_rodas5p"

    if method == "BDF":
        q = rec.get("order")
        if not _is_int(q) or int(q) < 1 or int(q) > 5:
            return None, None
        q_i = int(q)
        st = _as_finite_f64_vec(rec["stages"], (q_i + 1) * dim)
        if st is None:
            return None, None
        Z = st.reshape(q_i + 1, dim)
        s = theta - 1.0
        val = Z[q_i].copy()
        for k in range(q_i - 1, -1, -1):
            val = val * s + Z[k]
        return val, "dense_bdf"

    return None, None


def _reconstruct_outputs_detailed(
    records: Sequence[Mapping[str, Any]],
    t_eval: np.ndarray,
    dim: int,
    *,
    endpoint_tol: float = 1e-12,
) -> tuple[np.ndarray, dict[str, int], list[str]]:
    """Reconstruct output array (len(t_eval), dim) returning per-point reconstruction modes."""
    if not records:
        raise VerificationError("empty_records", "no step records to reconstruct outputs from")
    n_out = int(t_eval.size)
    out = np.empty((n_out, dim), dtype="<f8")
    modes: dict[str, int] = {}
    point_modes: list[str] = []

    def _bump(m: str) -> None:
        modes[m] = modes.get(m, 0) + 1
        point_modes.append(m)

    t_start = float(records[0]["t0"])
    y_start = _as_finite_f64_vec(records[0].get("y0"), dim)
    if y_start is None:
        raise VerificationError("invalid_initial_state", "step 0 y0 missing or non-finite")

    for j, tq_raw in enumerate(t_eval):
        tq = float(tq_raw)
        if j == 0 and abs(tq - t_start) <= endpoint_tol:
            out[j] = y_start
            _bump("initial")
            continue
        # Check exact/clipped right endpoint match first
        ep_hits = [r for r in records if abs(float(r["t1"]) - tq) <= endpoint_tol]
        if len(ep_hits) == 1:
            yv = _as_finite_f64_vec(ep_hits[0].get("y1"), dim)
            if yv is None:
                raise VerificationError("invalid_endpoint_state", f"output {j} y1 invalid")
            out[j] = yv
            _bump("clipped_endpoint")
            continue
        if len(ep_hits) > 1:
            raise VerificationError(
                "duplicate_scheduled_endpoint",
                f"multiple steps ({len(ep_hits)}) match output time t={tq}",
                {"output_index": j, "t_query": tq, "hits": len(ep_hits)},
            )
        # Otherwise require bracketing step with valid dense coefficients or stages
        brackets = [r for r in records if float(r["t0"]) - endpoint_tol <= tq <= float(r["t1"]) + endpoint_tol]
        if not brackets:
            raise VerificationError(
                "missing_output_step",
                f"no accepted step covers output time t={tq}",
                {"output_index": j, "t_query": tq},
            )
        yv, mode = _eval_dense_step(brackets[0], tq, dim)
        if yv is None or mode is None or not np.all(np.isfinite(yv)):
            raise VerificationError(
                "missing_dense_coefficients",
                f"output {j} at t={tq} lies inside step {brackets[0].get('step_id')} without dense coefficients/stages",
                {"output_index": j, "t_query": tq, "step_id": brackets[0].get("step_id")},
            )
        out[j] = yv
        _bump(mode)
    return out, modes, point_modes


def reconstruct_outputs(
    records: Sequence[Mapping[str, Any]],
    t_eval: np.ndarray,
    dim: int,
    *,
    endpoint_tol: float = 1e-12,
) -> tuple[np.ndarray, dict[str, int]]:
    """Reconstruct output array (len(t_eval), dim) via clipped endpoints or dense output."""
    out, modes, _ = _reconstruct_outputs_detailed(records, t_eval, dim, endpoint_tol=endpoint_tol)
    return out, modes


# ---------------------------------------------------------------------------
# Optional Independent Brusselator-1D RODAS5P Residual Check (for cal0)
# ---------------------------------------------------------------------------

def brusselator_1d_rhs(t: float, y: np.ndarray, alpha: float = 0.02, A: float = 1.0, B: float = 3.0) -> np.ndarray:
    del t
    n = y.size // 2
    dx = 1.0 / (n + 1)
    coeff = alpha / (dx * dx)
    u = y[0::2]
    v = y[1::2]
    ul = np.empty_like(u)
    ur = np.empty_like(u)
    vl = np.empty_like(v)
    vr = np.empty_like(v)
    ul[0], ul[1:] = 1.0, u[:-1]
    ur[-1], ur[:-1] = 1.0, u[1:]
    vl[0], vl[1:] = 3.0, v[:-1]
    vr[-1], vr[:-1] = 3.0, v[1:]
    out = np.empty_like(y)
    out[0::2] = A + u * u * v - (B + 1.0) * u + coeff * (ul - 2.0 * u + ur)
    out[1::2] = B * u - u * u * v + coeff * (vl - 2.0 * v + vr)
    return out


def brusselator_1d_W_banded(y: np.ndarray, inv_hg: float, alpha: float = 0.02, B: float = 3.0) -> tuple[int, int, np.ndarray]:
    dim = y.size
    n = dim // 2
    dx = 1.0 / (n + 1)
    coeff = alpha / (dx * dx)
    ab = np.zeros((5, dim), dtype=np.float64)
    u = y[0::2]
    v = y[1::2]
    ab[2, 0::2] = inv_hg - (2.0 * u * v - (B + 1.0) - 2.0 * coeff)
    ab[2, 1::2] = inv_hg - (-u * u - 2.0 * coeff)
    ab[1, 1::2] = -(u * u)
    ab[3, 0::2] = -(B - 2.0 * u * v)
    ab[0, 2:] = -coeff
    ab[4, :-2] = -coeff
    return 2, 2, ab


def _wrms_norm(vec: np.ndarray, ya: np.ndarray, yb: np.ndarray, rtol: float, atol: float) -> float:
    scale = atol + rtol * np.maximum(np.abs(ya), np.abs(yb))
    if not np.all(np.isfinite(scale)) or np.any(scale < 0.0) or not np.all(np.isfinite(vec)):
        return math.inf
    if np.any((scale == 0.0) & (vec != 0.0)):
        return math.inf
    ratio = np.divide(vec, scale, out=np.zeros_like(scale), where=scale > 0.0)
    return float(np.sqrt(np.mean(ratio * ratio)))


def _replay_rodas5p_step(
    rec: Mapping[str, Any],
    rhs: Callable[[float, np.ndarray], np.ndarray],
    W_banded_fn: Callable[[np.ndarray, float], tuple[int, int, np.ndarray]],
    *,
    bwd_tol: float = 1e-11,
    state_atol: float = 1e-10,
    state_rtol: float = 1e-9,
    wrms_match_tol: float = 1e-4,
) -> tuple[bool, list[str], float, float]:
    reasons: list[str] = []
    dim = int(rec["dim"])
    t0 = float(rec["t0"])
    h = float(rec["h"])
    rtol = float(rec["rtol"])
    atol = float(rec["atol"])
    y0 = _as_finite_f64_vec(rec["y0"], dim)
    y1 = _as_finite_f64_vec(rec["y1"], dim)
    if y0 is None or y1 is None:
        return False, ["nonfinite_state"], math.inf, math.inf
    inv_hg = 1.0 / (h * _RODAS_GAMMA)
    lb, ub, ab = W_banded_fn(y0, inv_hg)
    f0 = rhs(t0, y0)
    U = np.zeros((8, dim), dtype=np.float64)
    max_bwd = 0.0
    # Compute ||W||_inf once from band storage
    row_abs = np.zeros(dim, dtype=np.float64)
    for d in range(-lb, ub + 1):
        ri = ub - d
        if d >= 0:
            row_abs[: dim - d] += np.abs(ab[ri, d:])
        else:
            k = -d
            row_abs[k:] += np.abs(ab[ri, : dim - k])
    w_inf = float(np.max(row_abs))

    for s in range(8):
        if s == 0:
            srhs = f0.copy()
        else:
            ys = y0 + (_RODAS_A[s, :s] @ U[:s])
            srhs = rhs(t0 + _RODAS_C[s] * h, ys) + ((_RODAS_C_MAT[s, :s] / h) @ U[:s])
        us = solve_banded((lb, ub), ab, srhs, overwrite_ab=False, overwrite_b=False, check_finite=True)
        wu = np.zeros(dim, dtype=np.float64)
        for d in range(-lb, ub + 1):
            ri = ub - d
            if d >= 0:
                wu[: dim - d] += ab[ri, d:] * us[d:]
            else:
                k = -d
                wu[k:] += ab[ri, : dim - k] * us[: dim - k]
        res_inf = float(np.max(np.abs(wu - srhs)))
        bwd = res_inf / (w_inf * float(np.max(np.abs(us))) + float(np.max(np.abs(srhs))) + 1e-300)
        max_bwd = max(max_bwd, bwd)
        if not math.isfinite(bwd) or bwd > bwd_tol:
            reasons.append(f"rodas_bwd_exceeds_tol:{bwd:.3e}")
            return False, reasons, math.inf, max_bwd
        U[s] = us

    y_ref = y0 + (_RODAS_B @ U)
    wrms_ref = _wrms_norm(U[7], y0, y_ref, rtol, atol)
    scale_y = max(1e-15, float(max(np.max(np.abs(y0)), np.max(np.abs(y_ref)))))
    eff_atol = min(state_atol, max(1e-15, 1e-8 * scale_y))
    diff = float(np.max(np.abs(y1 - y_ref)))
    if diff > eff_atol + state_rtol * scale_y:
        reasons.append(f"rodas_state_mismatch:{diff:.3e}")
    if not math.isfinite(wrms_ref) or wrms_ref > 1.0:
        reasons.append(f"rodas_wrms_exceeds_one:{wrms_ref:.3e}")
    wrms_rep = rec.get("wrms_reported")
    if _is_float_num(wrms_rep):
        tol_w = wrms_match_tol * max(1.0, wrms_ref) + wrms_match_tol
        if abs(float(wrms_rep) - wrms_ref) > tol_w:
            reasons.append(f"rodas_wrms_reported_mismatch:{float(wrms_rep):.3e}_vs_{wrms_ref:.3e}")
    return len(reasons) == 0, reasons, wrms_ref, max_bwd


# ---------------------------------------------------------------------------
# 1. Ledger & Output Binding Verifier
# ---------------------------------------------------------------------------

def _check_derivative_policy(
    policy: str | None,
    meta: Mapping[str, Any],
    rec: Mapping[str, Any] | None,
    errors: list[dict[str, Any]],
    *,
    context: str,
) -> None:
    # Even when caller omits expected_derivative_policy, enforce any declared policy on meta/record.
    meta_pol = meta.get("derivative_policy")
    eff_raw: Any = policy if policy is not None else meta_pol
    if rec is not None and eff_raw is None:
        eff_raw = rec.get("derivative_policy")
    if eff_raw is None:
        return
    norm = _normalize_policy(eff_raw)
    if norm is None:
        _err(errors, "invalid_derivative_policy", f"unknown derivative policy {eff_raw!r}", context=context)
        return
    if rec is not None:
        rec_pol = rec.get("derivative_policy")
        if rec_pol is not None:
            rec_norm = _normalize_policy(rec_pol)
            if rec_norm is None or rec_norm != norm:
                _err(
                    errors,
                    "unauthorized_derivative_policy",
                    f"record derivative_policy {rec_pol!r} mismatches expected {norm}",
                    context=context,
                    step_id=rec.get("step_id"),
                )
        # Check BOTH derivative_mode_used and deriv_mode independently so neither can mask the other.
        for mode_key in ("derivative_mode_used", "deriv_mode"):
            if mode_key not in rec or rec[mode_key] is None:
                continue
            used_raw = rec[mode_key]
            if not isinstance(used_raw, str) or not used_raw.strip():
                _err(
                    errors,
                    "unauthorized_derivative_mode",
                    f"step {mode_key}={used_raw!r} is invalid under policy {norm}",
                    context=context,
                    step_id=rec.get("step_id"),
                )
                continue
            used = used_raw.strip().upper()
            if norm in ("FUNCTION_ONLY", "FORBIDDEN") and used not in ("NONE", "FUNCTION_ONLY", "RHS_ONLY"):
                _err(
                    errors,
                    "unauthorized_derivative_mode",
                    f"step {mode_key}={used!r} forbidden under policy {norm}",
                    context=context,
                    step_id=rec.get("step_id"),
                )
            elif norm == "PROVIDED_ONLY" and used in ("FD", "FINITE_DIFF", "FINITE_DIFFERENCE", "AD_FALLBACK"):
                _err(
                    errors,
                    "unauthorized_derivative_mode",
                    f"step {mode_key}={used!r} forbidden under policy {norm}",
                    context=context,
                    step_id=rec.get("step_id"),
                )
    else:
        if meta_pol is not None and policy is not None:
            meta_norm = _normalize_policy(meta_pol)
            if meta_norm is None or meta_norm != norm:
                _err(
                    errors,
                    "unauthorized_derivative_policy",
                    f"meta derivative_policy {meta_pol!r} mismatches expected {norm}",
                    context=context,
                )
        counters = meta.get("counters") if isinstance(meta.get("counters"), Mapping) else {}
        # Check BOTH top-level meta and counters independently so zero in counters cannot mask meta.
        for fname in ("fd_rhs_evals", "jvp_evals", "jacobian_evals", "time_deriv_evals"):
            sources: list[tuple[str, Any]] = []
            if fname in meta and meta[fname] is not None:
                sources.append((f"meta.{fname}", meta[fname]))
            if fname in counters and counters[fname] is not None:
                sources.append((f"counters.{fname}", counters[fname]))
            for label, val in sources:
                if not _is_int(val) or int(val) < 0:
                    _err(errors, "invalid_derivative_counter", f"invalid {label}={val!r}", context=context)
                    continue
                iv = int(val)
                if norm in ("FUNCTION_ONLY", "FORBIDDEN") and iv > 0:
                    _err(
                        errors,
                        "unauthorized_derivative_usage",
                        f"{label}={iv} forbidden under derivative policy {norm}",
                        context=context,
                    )
                elif norm == "PROVIDED_ONLY" and fname == "fd_rhs_evals" and iv > 0:
                    _err(
                        errors,
                        "unauthorized_derivative_usage",
                        f"{label}={iv} forbidden under derivative policy {norm}",
                        context=context,
                    )


def _check_device_and_fallback(
    meta: Mapping[str, Any],
    *,
    expected_device: Mapping[str, Any] | None,
    require_gpu: bool,
    errors: list[dict[str, Any]],
) -> None:
    gpu_flag = meta.get("gpu")
    if gpu_flag is not None and not _is_bool(gpu_flag):
        _err(errors, "invalid_gpu_flag", f"meta.gpu must be bool, got {gpu_flag!r}")
        return
    claims_gpu = bool(gpu_flag) if gpu_flag is not None else False
    if require_gpu and not claims_gpu:
        _err(errors, "missing_gpu_execution", "require_gpu=True but meta.gpu is not True")

    # Strict type validation on boolean fallback/loader flags regardless of GPU claim
    for bkey in ("cpu_fallback", "companion_loaded"):
        if bkey in meta and meta[bkey] is not None and not _is_bool(meta[bkey]):
            _err(errors, "invalid_fallback_flag", f"meta.{bkey} must be bool, got {meta[bkey]!r}")

    # Strict non-negative int validation on launch_count / gpu_suffix_steps even when GPU not claimed
    for ckey in ("launch_count", "gpu_suffix_steps"):
        if ckey in meta and meta[ckey] is not None:
            cv = meta[ckey]
            if not _is_int(cv) or int(cv) < 0:
                _err(errors, "invalid_fallback_counter", f"meta.{ckey} must be non-negative int, got {cv!r}")

    # Check disguised CPU fallback whenever GPU success is claimed (or explicit fallback flag set)
    counters = meta.get("counters") if isinstance(meta.get("counters"), Mapping) else {}
    fb_fields = (
        ("meta.fallback_count", meta.get("fallback_count")),
        ("meta.fallback_triggered", meta.get("fallback_triggered")),
        ("meta.cpu_fallback_steps", meta.get("cpu_fallback_steps")),
        ("meta.cpu_fallback_rejected_steps", meta.get("cpu_fallback_rejected_steps")),
        ("meta.gpu_error_fallbacks", meta.get("gpu_error_fallbacks")),
        ("meta.fallbacks", meta.get("fallbacks")),
        ("counters.fallbacks", counters.get("fallbacks")),
    )
    if claims_gpu or require_gpu:
        if meta.get("cpu_fallback") is True:
            _err(errors, "disguised_cpu_fallback", "cpu_fallback=True while claiming GPU execution")
        for label, val in fb_fields:
            if val is None:
                continue
            if not _is_int(val) or int(val) < 0:
                _err(errors, "invalid_fallback_counter", f"{label} must be non-negative int, got {val!r}")
            elif int(val) > 0:
                _err(errors, "disguised_cpu_fallback", f"{label}={val} while claiming GPU execution")
        if meta.get("companion_loaded") is False:
            _err(errors, "disguised_cpu_fallback", "companion_loaded=False while claiming GPU execution")
        if _is_int(meta.get("launch_count")) and int(meta["launch_count"]) == 0:
            _err(errors, "disguised_cpu_fallback", "launch_count=0 while claiming GPU execution")
        if _is_int(meta.get("gpu_suffix_steps")) and int(meta["gpu_suffix_steps"]) == 0:
            _err(errors, "disguised_cpu_fallback", "gpu_suffix_steps=0 while claiming GPU execution")
        dev_name = meta.get("device_name")
        if isinstance(dev_name, str) and dev_name.strip().upper().startswith("CPU"):
            _err(errors, "wrong_device", f"device_name={dev_name!r} indicates CPU while claiming GPU")

    if expected_device is not None:
        for key in ("device_id", "device_name", "device_uuid", "compute_capability"):
            if key not in expected_device or expected_device[key] is None:
                continue
            exp_val = expected_device[key]
            got_val = meta.get(key)
            if got_val is None:
                _err(errors, "device_identity_missing", f"missing meta.{key}, expected {exp_val!r}")
            elif key == "device_id":
                if not _is_int(got_val) or int(got_val) != int(exp_val):
                    _err(errors, "wrong_device", f"meta.device_id={got_val!r} != expected {exp_val!r}")
            elif str(got_val).strip() != str(exp_val).strip():
                _err(errors, "wrong_device", f"meta.{key}={got_val!r} != expected {exp_val!r}")


def verify_ledger_and_outputs(
    ledger_path: str | Path,
    output_bin_path_or_array: str | Path | np.ndarray,
    reference_paths: Mapping[str, str | Path] | Sequence[str | Path] | None,
    meta: Mapping[str, Any] | str | Path,
    *,
    expected_source_tree: str | None = None,
    binary_path: str | Path | None = None,
    expected_binary_sha256: str | None = None,
    expected_reference_sha256: Mapping[str, str] | None = None,
    expected_step_fingerprint: str | None = None,
    expected_device: Mapping[str, Any] | None = None,
    expected_derivative_policy: str | None = None,
    expected_step_id_offset: int = 0,
    expected_n_outputs: int = 101,
    t_eval: Sequence[float] | np.ndarray | None = None,
    endpoint_tol: float = 1e-12,
    state_tol: float = 1e-12,
    continuity_tol: float = 0.0,
    require_exact_endpoints: bool = True,
    require_timed_fingerprint: bool = False,
    require_binary_bytes: bool = False,
    require_traj_sha256: bool = True,
    require_gpu: bool = False,
    rhs: Callable[[float, np.ndarray], np.ndarray] | None = None,
    rodas_W_banded: Callable[[np.ndarray, float], tuple[int, int, np.ndarray]] | None = None,
    historical_missing_raw_ledger_rows: int | None = None,
    historical_missing_false_acceptances: Any = _UNSET,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Read-only verification joining raw ledger, host outputs, references, and metadata."""
    errors: list[dict[str, Any]] = []
    meta_obj: Mapping[str, Any]
    meta_path_sha: str | None = None
    if isinstance(meta, (str, Path)):
        meta_path_sha = sha256_file(meta)
        loaded_meta = strict_json_load(meta)
        if not isinstance(loaded_meta, Mapping):
            raise VerificationError("malformed_meta", "metadata JSON must be an object")
        meta_obj = loaded_meta
    elif isinstance(meta, Mapping):
        # Validate no NaN/Inf anywhere in caller-supplied mapping
        _assert_finite_tree(dict(meta))
        json.dumps(dict(meta), allow_nan=False)
        meta_obj = meta
    else:
        raise VerificationError("malformed_meta", f"unsupported meta type {type(meta).__name__}")

    is_synthetic = bool(synthetic or (meta_obj.get("synthetic") is True))
    ledger_sha = sha256_file(ledger_path)
    records = strict_jsonl_load(ledger_path)

    # 1. Source tree, binary, and reference bindings
    if expected_source_tree is not None:
        if not _is_hex40(expected_source_tree):
            _err(errors, "invalid_source_tree", f"expected_source_tree not 40-hex: {expected_source_tree!r}")
        got_tree = meta_obj.get("source_tree")
        if not _is_hex40(got_tree) or got_tree != expected_source_tree:
            _err(errors, "source_tree_mismatch", f"meta.source_tree={got_tree!r} != {expected_source_tree!r}")

    # Always validate format of any declared binary_sha256 / traj_sha256 / reference_sha256
    has_meta_bin = "binary_sha256" in meta_obj
    meta_bin = meta_obj.get("binary_sha256")
    if has_meta_bin and not _is_hex64(meta_bin):
        _err(errors, "invalid_binary_sha256", f"meta.binary_sha256 must be 64-hex, got {meta_bin!r}")

    computed_binary_sha: str | None = None
    binary_bytes_hashed = False
    if binary_path is not None:
        computed_binary_sha = sha256_file(binary_path)
        binary_bytes_hashed = True
        if not has_meta_bin or not _is_hex64(meta_bin):
            _err(errors, "missing_binary_sha256", "binary_path supplied but meta.binary_sha256 missing/invalid")
        elif meta_bin != computed_binary_sha:
            _err(errors, "binary_sha256_mismatch", f"meta.binary_sha256={meta_bin!r} != file {computed_binary_sha!r}")
    elif require_binary_bytes:
        _err(errors, "missing_binary_path", "require_binary_bytes=True requires binary_path to hash bytes directly")
    if expected_binary_sha256 is not None:
        if not _is_hex64(expected_binary_sha256):
            _err(errors, "invalid_binary_sha256", f"expected_binary_sha256 not 64-hex: {expected_binary_sha256!r}")
        actual = computed_binary_sha if computed_binary_sha is not None else meta_bin
        if not _is_hex64(actual) or actual != expected_binary_sha256:
            _err(errors, "binary_sha256_mismatch", f"binary sha {actual!r} != expected {expected_binary_sha256!r}")

    ref_hashes: dict[str, str] = {}
    ref_map: dict[str, Path] = {}
    if isinstance(reference_paths, Mapping):
        ref_map = {str(k): Path(v) for k, v in reference_paths.items()}
    elif reference_paths is not None:
        ref_map = {Path(v).name: Path(v) for v in reference_paths}
    for name, rpath in ref_map.items():
        if not rpath.is_file():
            _err(errors, "missing_reference", f"reference file missing: {rpath}", name=name)
            continue
        rsha = sha256_file(rpath)
        ref_hashes[name] = rsha
        if expected_reference_sha256 is not None and name in expected_reference_sha256:
            if not _is_hex64(expected_reference_sha256[name]) or rsha != expected_reference_sha256[name]:
                _err(
                    errors,
                    "reference_sha256_mismatch",
                    f"reference {name} sha {rsha} != expected {expected_reference_sha256[name]!r}",
                )
    if expected_reference_sha256 is not None:
        for name, exp_rsha in expected_reference_sha256.items():
            if not _is_hex64(exp_rsha):
                _err(errors, "invalid_reference_sha256", f"expected reference_sha256[{name!r}]={exp_rsha!r} not 64-hex")
            if name not in ref_map:
                _err(errors, "missing_reference", f"expected reference {name!r} not supplied")

    if "reference_sha256" in meta_obj:
        meta_refs = meta_obj.get("reference_sha256")
        if not isinstance(meta_refs, Mapping) or not meta_refs:
            _err(errors, "invalid_reference_sha256", f"meta.reference_sha256 must be non-empty mapping, got {meta_refs!r}")
        else:
            for rname, rdig in meta_refs.items():
                if not _is_nonempty_str(rname) or not _is_hex64(rdig):
                    _err(errors, "invalid_reference_sha256", f"meta.reference_sha256[{rname!r}]={rdig!r} invalid")
                elif ref_hashes:
                    if rname not in ref_hashes:
                        _err(errors, "missing_reference", f"meta.reference_sha256 entry {rname!r} not in reference_paths")
                    elif ref_hashes[rname] != rdig:
                        _err(errors, "reference_sha256_mismatch", f"meta.reference_sha256[{rname!r}]={rdig} != disk {ref_hashes[rname]}")

    # 2. Missing historical Q 29,900 rows must remain strictly null / unverified
    hist_missing = (
        historical_missing_raw_ledger_rows
        if historical_missing_raw_ledger_rows is not None
        else meta_obj.get("historical_missing_raw_ledger_rows")
    )
    hist_fa = (
        historical_missing_false_acceptances
        if historical_missing_false_acceptances is not _UNSET
        else meta_obj.get("historical_missing_false_acceptances", None)
    )
    hist_status = "none_declared"
    if hist_missing is not None:
        if not _is_int(hist_missing) or int(hist_missing) < 0:
            _err(errors, "invalid_historical_missing_count", f"historical_missing_raw_ledger_rows={hist_missing!r}")
        elif int(hist_missing) > 0:
            if hist_fa is not None:
                _err(
                    errors,
                    "fabricated_historical_rows",
                    f"{hist_missing} missing historical rows cannot claim false_acceptances={hist_fa!r}",
                )
            if meta_obj.get("historical_missing_status") == "verified":
                _err(
                    errors,
                    "fabricated_historical_rows",
                    f"{hist_missing} missing historical rows cannot be marked verified",
                )
            hist_status = "unverified"
        else:
            hist_status = "none_missing"
    elif hist_fa is not None:
        _err(errors, "invalid_historical_missing_fa", "historical_missing_false_acceptances set without missing row count")

    # 3. Device identity, disguised CPU fallback, and meta-level derivative policy
    _check_device_and_fallback(meta_obj, expected_device=expected_device, require_gpu=require_gpu, errors=errors)
    _check_derivative_policy(expected_derivative_policy, meta_obj, None, errors, context="meta")

    # 4. Step ledger checks: accepted == audited == unique > 0, strict monotonic ordering, zero gaps/dups/NaN
    if not records:
        _err(errors, "empty_ledger", "step ledger contains 0 accepted records")
    seen_ids: set[int] = set()
    dup_ids: list[int] = []
    out_of_order = False
    dim: int | None = None
    prev_t1: float | None = None
    prev_y1: np.ndarray | None = None
    replayed_fa = 0
    ode_replayed = bool(rhs is not None and rodas_W_banded is not None and len(records) > 0)
    max_bwd: float | None = 0.0 if ode_replayed else None
    max_wrms: float | None = 0.0 if ode_replayed else None

    for idx, rec in enumerate(records):
        sid = rec.get("step_id")
        if not _is_int(sid) or int(sid) < 0:
            _err(errors, "invalid_step_id", f"invalid step_id {sid!r} at index {idx}")
            replayed_fa += 1
            continue
        sid_i = int(sid)
        if sid_i in seen_ids:
            dup_ids.append(sid_i)
            _err(errors, "duplicate_step_id", f"duplicate step_id {sid_i}", step_id=sid_i)
            replayed_fa += 1
            continue
        seen_ids.add(sid_i)
        exp_sid = int(expected_step_id_offset) + idx
        if sid_i != exp_sid:
            out_of_order = True
            _err(errors, "step_id_order_mismatch", f"index {idx}: got step_id {sid_i}, expected {exp_sid}")

        rdim = rec.get("dim")
        if not _is_int(rdim) or int(rdim) <= 0:
            _err(errors, "invalid_dim", f"invalid dim {rdim!r} at step_id {sid_i}")
            replayed_fa += 1
            continue
        rdim_i = int(rdim)
        if dim is None:
            dim = rdim_i
        elif rdim_i != dim:
            _err(errors, "dim_changed", f"dim changed {dim}->{rdim_i} at step_id {sid_i}")
            replayed_fa += 1
            continue

        t0_raw, t1_raw, h_raw = rec.get("t0"), rec.get("t1"), rec.get("h")
        if not (_is_float_num(t0_raw) and _is_float_num(t1_raw) and _is_float_num(h_raw)):
            _err(errors, "nonfinite_time", f"invalid t0/t1/h at step_id {sid_i}")
            replayed_fa += 1
            continue
        t0, t1, h = float(t0_raw), float(t1_raw), float(h_raw)
        if h <= 0.0 or t1 <= t0:
            _err(errors, "invalid_time_interval", f"non-positive interval at step_id {sid_i}", t0=t0, t1=t1, h=h)
            replayed_fa += 1
            continue
        ulp_t = max(math.ulp(t0), math.ulp(t1), float(np.finfo(np.float64).eps))
        if abs((t1 - t0) - h) > 0.5 * ulp_t + 0.5 * math.ulp(h):
            _err(errors, "step_h_mismatch", f"(t1-t0)!=h at step_id {sid_i}", t0=t0, t1=t1, h=h)

        y0 = _as_finite_f64_vec(rec.get("y0"), rdim_i)
        y1 = _as_finite_f64_vec(rec.get("y1"), rdim_i)
        if y0 is None or y1 is None:
            _err(errors, "nonfinite_state", f"y0/y1 invalid or non-finite at step_id {sid_i}")
            replayed_fa += 1
            continue

        if prev_t1 is not None:
            gap_eps = 4.0 * max(math.ulp(prev_t1), math.ulp(t0), float(np.finfo(np.float64).eps))
            if abs(t0 - prev_t1) > gap_eps:
                _err(errors, "time_discontinuity", f"t0={t0} != prev_t1={prev_t1} at step_id {sid_i}")
        if prev_y1 is not None:
            if continuity_tol == 0.0:
                if not np.array_equal(y0.view(np.uint64), prev_y1.view(np.uint64)):
                    jump = float(np.max(np.abs(y0 - prev_y1)))
                    _err(errors, "state_discontinuity", f"y0 != prev_y1 bit-exact at step_id {sid_i} (max_diff={jump:.3e})")
            else:
                jump = float(np.max(np.abs(y0 - prev_y1)))
                if jump > continuity_tol * max(1.0, float(np.max(np.abs(prev_y1)))):
                    _err(errors, "state_discontinuity", f"state jump {jump:.3e} at step_id {sid_i}")

        _check_derivative_policy(expected_derivative_policy, meta_obj, rec, errors, context="step")

        if rhs is not None and rodas_W_banded is not None:
            if str(rec.get("method", "")).upper() != "RODAS5P":
                replayed_fa += 1
                _err(
                    errors,
                    "unsupported_replay_method",
                    f"step {sid_i} method {rec.get('method')!r} cannot be replayed with RODAS5P oracle",
                )
            else:
                ok_step, step_reasons, wrms_s, bwd_s = _replay_rodas5p_step(rec, rhs, rodas_W_banded)
                if math.isfinite(wrms_s) and max_wrms is not None:
                    max_wrms = max(max_wrms, wrms_s)
                if math.isfinite(bwd_s) and max_bwd is not None:
                    max_bwd = max(max_bwd, bwd_s)
                if not ok_step:
                    replayed_fa += 1
                    _err(errors, "equation_replay_failure", f"step {sid_i} failed RODAS5P replay", reasons=step_reasons)

        for opt_num in ("rtol", "atol", "wrms_reported", "backward_error_reported", "nonneg_tol"):
            if opt_num in rec and rec[opt_num] is not None and not _is_float_num(rec[opt_num]):
                replayed_fa += 1
                _err(errors, "nonfinite_field", f"step {sid_i} field {opt_num}={rec[opt_num]!r} is invalid/non-finite")

        prev_t1 = t1
        prev_y1 = y1

    unique_count = len(seen_ids)
    expected_ids = set(range(int(expected_step_id_offset), int(expected_step_id_offset) + len(records)))
    order_ok = (not out_of_order) and (not dup_ids) and (seen_ids == expected_ids) and unique_count > 0

    counters = meta_obj.get("counters") if isinstance(meta_obj.get("counters"), Mapping) else {}
    accepted_meta = counters.get("accepted_steps", meta_obj.get("accepted_steps"))
    if accepted_meta is None:
        _err(errors, "missing_accepted_steps", "meta missing accepted_steps counter")
        accepted_steps = None
    elif not _is_int(accepted_meta) or int(accepted_meta) <= 0:
        _err(errors, "invalid_accepted_steps", f"invalid accepted_steps={accepted_meta!r}")
        accepted_steps = None
    else:
        accepted_steps = int(accepted_meta)
        if accepted_steps != unique_count or accepted_steps != len(records):
            _err(
                errors,
                "step_count_mismatch",
                f"accepted={accepted_steps}, ledger_rows={len(records)}, unique={unique_count}",
            )

    # 5. Deterministic step fingerprint & timed-run binding
    step_fp: str | None = None
    try:
        step_fp = compute_step_fingerprint(records, expected_offset=int(expected_step_id_offset))
    except VerificationError as exc:
        _err(errors, exc.code, str(exc), **exc.detail)

    has_meta_fp = "step_fingerprint" in meta_obj
    fp_meta = meta_obj.get("step_fingerprint")
    meta_fp_valid = False
    exp_fp_ok = True
    if expected_step_fingerprint is not None:
        if not _is_hex64(expected_step_fingerprint) or step_fp is None or step_fp != expected_step_fingerprint:
            exp_fp_ok = False
            _err(
                errors,
                "step_fingerprint_mismatch",
                f"computed {step_fp} != expected {expected_step_fingerprint!r}",
            )
    if has_meta_fp:
        if not _is_hex64(fp_meta) or step_fp is None or step_fp != fp_meta:
            _err(
                errors,
                "step_fingerprint_mismatch",
                f"computed {step_fp} != meta.step_fingerprint {fp_meta!r}",
            )
        else:
            meta_fp_valid = True
    elif require_timed_fingerprint:
        _err(errors, "missing_timed_fingerprint", "meta.step_fingerprint required but absent")

    # Timed internal counts are verified ONLY when meta itself emitted a matching valid 64-hex fingerprint.
    if has_meta_fp:
        fp_match: bool | None = bool(meta_fp_valid and exp_fp_ok)
    else:
        fp_match = None
    timed_verified = bool(meta_fp_valid and exp_fp_ok)
    timed_internal_step_count = accepted_steps if timed_verified else None
    timed_false_acceptances = 0 if (timed_verified and replayed_fa == 0 and not errors) else None

    # 6. Load raw host output binary/array & reconstruct all 101 outputs
    raw_traj: np.ndarray | None = None
    output_modes: dict[str, int] = {}
    computed_traj_sha: str | None = None
    if dim is not None and records:
        if _is_float_num(meta_obj.get("t_end")):
            t_end_meta = float(meta_obj["t_end"])
            end_tol = 4.0 * max(math.ulp(t_end_meta), float(np.finfo(np.float64).eps))
            last_t1_val = float(records[-1]["t1"]) if _is_float_num(records[-1].get("t1")) else math.nan
            if math.isfinite(last_t1_val) and last_t1_val > t_end_meta + end_tol:
                _err(
                    errors,
                    "trailing_step_past_t_end",
                    f"last step t1={last_t1_val} exceeds meta.t_end={t_end_meta}",
                )
        if isinstance(output_bin_path_or_array, np.ndarray):
            arr = np.ascontiguousarray(output_bin_path_or_array, dtype="<f8")
            if arr.shape != (expected_n_outputs, dim):
                _err(errors, "output_shape_mismatch", f"array shape {arr.shape} != ({expected_n_outputs}, {dim})")
            else:
                raw_traj = arr
        else:
            op = Path(output_bin_path_or_array)
            if not op.is_file():
                _err(errors, "missing_output", f"output binary not found: {op}")
            else:
                raw_bytes = op.read_bytes()
                exp_bytes = expected_n_outputs * dim * 8
                if len(raw_bytes) != exp_bytes:
                    _err(errors, "output_size_mismatch", f"output bytes {len(raw_bytes)} != {exp_bytes}")
                else:
                    raw_traj = np.frombuffer(raw_bytes, dtype="<f8").reshape(expected_n_outputs, dim)

        if raw_traj is not None:
            if not np.all(np.isfinite(raw_traj)):
                _err(errors, "nonfinite_output", "host output array contains NaN or Inf")
            else:
                if t_eval is not None:
                    t_grid = np.asarray(t_eval, dtype=np.float64)
                else:
                    t0_g = float(records[0]["t0"])
                    t1_g = float(meta_obj["t_end"]) if _is_float_num(meta_obj.get("t_end")) else float(records[-1]["t1"])
                    t_grid = np.linspace(t0_g, t1_g, expected_n_outputs, dtype=np.float64)
                if t_grid.shape != (expected_n_outputs,):
                    _err(errors, "invalid_t_eval", f"t_eval length {t_grid.size} != {expected_n_outputs}")
                else:
                    try:
                        recon, output_modes, point_modes = _reconstruct_outputs_detailed(
                            records, t_grid, dim, endpoint_tol=endpoint_tol
                        )
                    except VerificationError as exc:
                        _err(errors, exc.code, str(exc), **exc.detail)
                    else:
                        # Enforce exact IEEE-754 bit equality on EVERY initial/clipped endpoint independently
                        # even when other points in the same trajectory use dense polynomial evaluation.
                        bad_ep_idxs: list[int] = []
                        max_dense_diff = 0.0
                        bad_dense_idxs: list[int] = []
                        for j_idx, pmode in enumerate(point_modes):
                            if pmode in ("initial", "clipped_endpoint") and require_exact_endpoints:
                                if not np.array_equal(raw_traj[j_idx].view(np.uint64), recon[j_idx].view(np.uint64)):
                                    bad_ep_idxs.append(j_idx)
                            else:
                                d_j = float(np.max(np.abs(raw_traj[j_idx] - recon[j_idx])))
                                s_j = max(1.0, float(np.max(np.abs(raw_traj[j_idx]))))
                                max_dense_diff = max(max_dense_diff, d_j)
                                if d_j > state_tol * s_j:
                                    bad_dense_idxs.append(j_idx)
                        if bad_ep_idxs:
                            max_d = max(float(np.max(np.abs(raw_traj[j] - recon[j]))) for j in bad_ep_idxs)
                            _err(
                                errors,
                                "output_reconstruction_mismatch",
                                f"clipped/initial outputs differ bit-for-bit at {len(bad_ep_idxs)} indices (max_diff={max_d:.3e})",
                                indices=bad_ep_idxs[:8],
                                max_diff=max_d,
                            )
                        if bad_dense_idxs:
                            _err(
                                errors,
                                "output_reconstruction_mismatch",
                                f"reconstructed dense outputs differ at {len(bad_dense_idxs)} indices (max_diff={max_dense_diff:.3e})",
                                indices=bad_dense_idxs[:8],
                                max_diff=max_dense_diff,
                            )
                if accepted_steps is not None:
                    computed_traj_sha = compute_traj_sha256(dim, expected_n_outputs, accepted_steps, raw_traj)
                    has_meta_traj = "traj_sha256" in meta_obj
                    meta_traj_sha = meta_obj.get("traj_sha256")
                    if has_meta_traj:
                        if not _is_hex64(meta_traj_sha):
                            _err(errors, "invalid_traj_sha256", f"meta.traj_sha256 must be 64-hex, got {meta_traj_sha!r}")
                        elif meta_traj_sha != computed_traj_sha:
                            _err(
                                errors,
                                "traj_sha256_mismatch",
                                f"computed {computed_traj_sha} != meta.traj_sha256 {meta_traj_sha!r}",
                            )
                    elif require_traj_sha256:
                        _err(errors, "missing_traj_sha256", "meta.traj_sha256 required but absent")

    passed = len(errors) == 0 and order_ok and accepted_steps == unique_count and unique_count > 0
    return {
        "verifier": "tools/replay_recovery_evidence.py",
        "step_fingerprint_spec": STEP_FINGERPRINT_VERSION,
        "passed": passed,
        "error_count": len(errors),
        "errors": errors,
        "ledger_sha256": ledger_sha,
        "meta_sha256": meta_path_sha,
        "binary_sha256": computed_binary_sha or meta_obj.get("binary_sha256"),
        "binary_bytes_hashed": binary_bytes_hashed,
        "reference_sha256": ref_hashes,
        "traj_sha256": computed_traj_sha,
        "accepted_steps": accepted_steps,
        "audited_steps": len(records),
        "unique_step_ids": unique_count,
        "step_id_offset": int(expected_step_id_offset),
        "step_id_order_exact_match": order_ok,
        "step_fingerprint": step_fp,
        "step_fingerprint_matches_meta": fp_match,
        "shadow_fingerprint_matches_expected": (None if expected_step_fingerprint is None else exp_fp_ok),
        "timed_internal_step_count": timed_internal_step_count,
        "timed_false_acceptances": timed_false_acceptances,
        "false_acceptances": replayed_fa,
        "ode_equations_replayed": ode_replayed,
        "max_replayed_wrms": max_wrms if ode_replayed else None,
        "max_replayed_bwd_err": max_bwd if ode_replayed else None,
        "outputs_reconstructed": sum(output_modes.values()),
        "output_reconstruction_modes": output_modes,
        "historical_missing_raw_ledger_rows": int(hist_missing) if _is_int(hist_missing) else None,
        "historical_missing_false_acceptances": None if (_is_int(hist_missing) and int(hist_missing) > 0) else hist_fa,
        "historical_status": hist_status,
        "synthetic_only": is_synthetic,
        "release_eligible": False,
        "release_authority": False,
        "launch_authority": False,
    }


# ---------------------------------------------------------------------------
# 2. LOCO Design Verifier
# ---------------------------------------------------------------------------

def _independent_ols_pi95(xs: list[float], ys: list[float], x_new: float) -> list[float] | None:
    n = len(xs)
    if n < 3 or len(ys) != n or not all(_is_float_num(v) for v in (*xs, *ys, x_new)):
        return None
    mx = float(np.mean(xs))
    my = float(np.mean(ys))
    ss = math.fsum((x - mx) ** 2 for x in xs)
    if not ss > 0.0:
        return None
    slope = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / ss
    resid = math.fsum(((y - my) - slope * (x - mx)) ** 2 for x, y in zip(xs, ys, strict=True))
    sigma = math.sqrt(resid / (n - 2))
    if sigma <= math.ulp(max(abs(y) for y in ys)):
        return None
    pred = my + slope * (x_new - mx)
    half = float(stats.t.ppf(0.975, df=n - 2)) * sigma * math.sqrt(1.0 + 1.0 / n + ((x_new - mx) ** 2) / ss)
    lo, hi = pred - half, pred + half
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        return None
    return [lo, hi]


def _check_loco_rows(
    rows: Sequence[Mapping[str, Any]],
    errors: list[dict[str, Any]],
    *,
    cov_rel_tol: float,
    target_rel_tol: float,
    label: str = "row",
) -> dict[str, dict[str, Any]]:
    seen_cell_ids: set[str] = set()
    seen_cell_route: set[tuple[Any, ...]] = set()
    seen_design: set[tuple[Any, ...]] = set()
    seen_family_route_x: list[tuple[str, str, float, str]] = []
    seen_target_vecs: list[tuple[str, str, dict[str, float | None], str]] = []
    checked: dict[str, dict[str, Any]] = {}

    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            _err(errors, "malformed_loco_row", f"{label} {idx} is not a mapping")
            continue
        if row.get("uses_post_hoc_accepted_steps") is True or "accepted_steps" in (row.get("covariates") or {}):
            _err(errors, "post_hoc_covariate", f"{label} {idx} uses post-hoc accepted_steps")
        cid = row.get("cell_id")
        if not _is_nonempty_str(cid):
            _err(errors, "invalid_cell_id", f"{label} {idx} has invalid cell_id {cid!r}")
            continue
        if cid in seen_cell_ids:
            _err(errors, "duplicate_cell_id", f"duplicate cell_id {cid!r}")
            continue
        seen_cell_ids.add(cid)

        cal_case = row.get("cal_case")
        dim = row.get("dim")
        tau = row.get("tau")
        rtol = row.get("rtol")
        atol = row.get("atol")
        kf = row.get("kernel_family")
        route = row.get("route")
        if not _is_int(cal_case) or int(cal_case) not in CAL_T_SPANS:
            _err(errors, "invalid_cal_case", f"{label} {cid}: invalid cal_case={cal_case!r}")
            continue
        if not _is_int(dim) or int(dim) <= 0:
            _err(errors, "invalid_dim", f"{label} {cid}: invalid dim={dim!r}")
            continue
        if not all(_is_float_num(v) and float(v) > 0.0 for v in (tau, rtol, atol)):
            _err(errors, "nonfinite_or_nonpositive_param", f"{label} {cid}: invalid tau/rtol/atol")
            continue
        if not (_is_nonempty_str(kf) and _is_nonempty_str(route)):
            _err(errors, "invalid_family_or_route", f"{label} {cid}: invalid kernel_family/route")
            continue

        x = math.log10(int(dim)) + math.log10(CAL_T_SPANS[int(cal_case)]) - math.log10(float(tau))
        if "x" in row:
            if not _is_float_num(row["x"]) or abs(float(row["x"]) - x) > 1e-12 * max(1.0, abs(x)):
                _err(errors, "covariate_drift", f"{label} {cid}: x={row['x']!r} != causal {x!r}")

        cell_key = row.get("cell", cid)
        cr_key = (str(cell_key), route)
        if cr_key in seen_cell_route:
            _err(errors, "duplicate_cell_route", f"duplicate (cell, route)={cr_key!r}")
        seen_cell_route.add(cr_key)

        design_key = (int(cal_case), int(dim), float(tau), kf, route, float(rtol), float(atol))
        if design_key in seen_design:
            _err(errors, "duplicate_loco_design", f"{label} {cid}: duplicated design {design_key!r}")
        seen_design.add(design_key)

        for pkf, proute, px, pcid in seen_family_route_x:
            if pkf == kf and proute == route and abs(x - px) <= cov_rel_tol * max(1.0, abs(x), abs(px)):
                _err(
                    errors,
                    "cloned_covariate",
                    f"{label} {cid}: covariate x={x!r} near-duplicates {pcid} (x={px!r}) within ({kf}, {route})",
                )
                break
        seen_family_route_x.append((kf, route, x, cid))

        targets = row.get("targets")
        if not isinstance(targets, Mapping) or set(targets.keys()) != set(LOCO_METRICS):
            _err(errors, "invalid_targets", f"{label} {cid}: targets must contain exactly {LOCO_METRICS}")
            continue
        clean_targets: dict[str, float | None] = {}
        bad_t = False
        for m in LOCO_METRICS:
            tv = targets[m]
            if tv is None:
                clean_targets[m] = None
            elif not _is_float_num(tv) or float(tv) <= 0.0:
                _err(errors, "nonfinite_or_nonpositive_target", f"{label} {cid}: target {m}={tv!r}")
                bad_t = True
            else:
                clean_targets[m] = float(tv)
        if bad_t:
            continue
        non_null_keys = {m for m in LOCO_METRICS if clean_targets[m] is not None}
        if len(non_null_keys) >= 2:
            for pkf, proute, ptargets, pcid in seen_target_vecs:
                if pkf != kf or proute != route:
                    continue
                p_non_null = {m for m in LOCO_METRICS if ptargets[m] is not None}
                if p_non_null != non_null_keys:
                    continue
                if all(
                    abs(float(clean_targets[m]) - float(ptargets[m])) <= target_rel_tol * max(float(clean_targets[m]), float(ptargets[m]))
                    for m in non_null_keys
                ):
                    _err(
                        errors,
                        "cloned_targets",
                        f"{label} {cid}: target vector near-duplicates {pcid} within ({kf}, {route})",
                    )
                    break
        seen_target_vecs.append((kf, route, clean_targets, cid))

        checked[cid] = {
            "cal_case": int(cal_case),
            "dim": int(dim),
            "tau": float(tau),
            "kernel_family": kf,
            "route": route,
            "rtol": float(rtol),
            "atol": float(atol),
            "x": x,
            "design": [int(cal_case), int(dim), float(tau), kf, route, float(rtol), float(atol)],
            "targets": clean_targets,
        }
    return checked


def verify_loco_design(
    rows: Sequence[Mapping[str, Any]],
    *,
    frozen_folds: Mapping[str, Any] | None = None,
    calibration_sha256: str | None = None,
    calibration_rows: Sequence[Mapping[str, Any]] | None = None,
    fit_source: str | None = None,
    post_holdout_refit: bool = False,
    expected_cell_count: int | None = None,
    claimed_evaluated_cells: int | None = None,
    claimed_abstained_cells: int | None = None,
    uses_post_hoc_accepted_steps: bool = False,
    require_pi95_recomputation: bool = False,
    cov_rel_tol: float = 1e-6,
    target_rel_tol: float = 1e-9,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Validate LOCO cell-extrema design against pseudoreplication, noisy clones, NaN, bad denominators, and refits."""
    errors: list[dict[str, Any]] = []
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        _err(errors, "empty_loco_rows", "LOCO rows must be a non-empty sequence")
        return {
            "passed": False,
            "error_count": len(errors),
            "errors": errors,
            "pi95_recomputed": False,
            "synthetic_only": bool(synthetic),
            "release_eligible": False,
            "release_authority": False,
        }

    is_synthetic = bool(
        synthetic
        or any(isinstance(r, Mapping) and r.get("synthetic") is True for r in rows)
        or (calibration_rows is not None and any(isinstance(r, Mapping) and r.get("synthetic") is True for r in calibration_rows))
    )

    if post_holdout_refit or (isinstance(fit_source, str) and "refit" in fit_source.lower()):
        _err(errors, "post_holdout_refit", "refitting on holdout window is forbidden")
    if fit_source is not None and fit_source not in ("calibration", "calibration_frozen"):
        _err(errors, "invalid_fit_source", f"unexpected fit_source={fit_source!r}")
    if fit_source == "calibration_frozen" and frozen_folds is None:
        _err(errors, "missing_frozen_folds", "fit_source='calibration_frozen' requires frozen_folds")
    if uses_post_hoc_accepted_steps:
        _err(errors, "post_hoc_covariate", "LOCO covariates must be strictly causal, never accepted_steps")

    checked = _check_loco_rows(rows, errors, cov_rel_tol=cov_rel_tol, target_rel_tol=target_rel_tol, label="row")
    cal_checked: dict[str, dict[str, Any]] | None = None
    if calibration_rows is not None:
        if not isinstance(calibration_rows, Sequence) or isinstance(calibration_rows, (str, bytes)) or not calibration_rows:
            _err(errors, "invalid_calibration_rows", "calibration_rows must be a non-empty sequence")
        else:
            cal_checked = _check_loco_rows(
                calibration_rows, errors, cov_rel_tol=cov_rel_tol, target_rel_tol=target_rel_tol, label="cal_row"
            )

    total_cells = len(rows)
    if expected_cell_count is not None and total_cells != int(expected_cell_count):
        _err(errors, "wrong_denominator", f"got {total_cells} cells, expected {expected_cell_count}")

    # Verify frozen folds (no self-leakage, exact digest, exact training sets, non-finite safety)
    evaluated = 0
    abstained = 0
    by_mode = {m: {"covered": 0, "total": 0} for m in LOCO_METRICS}
    pi95_recomputed = False
    if frozen_folds is not None:
        if not isinstance(frozen_folds, Mapping):
            _err(errors, "invalid_frozen_folds", "frozen_folds must be a mapping")
        else:
            canonical: bytes | None = None
            try:
                _assert_finite_tree(dict(frozen_folds))
                canonical = (json.dumps(frozen_folds, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
            except (VerificationError, ValueError, TypeError) as exc:
                _err(errors, "nonfinite_frozen_fold", f"frozen_folds contains invalid or non-finite value: {exc}")
            if canonical is not None:
                digest = hashlib.sha256(canonical).hexdigest()
                if calibration_sha256 is not None and digest != calibration_sha256:
                    _err(errors, "calibration_sha256_mismatch", f"frozen digest {digest} != {calibration_sha256}")
            if set(frozen_folds.keys()) != set(checked.keys()):
                _err(errors, "fold_coverage_mismatch", "frozen_folds keys do not match cell set")

            fit_src_checked: dict[str, dict[str, Any]] | None = None
            if fit_source == "calibration":
                fit_src_checked = checked
            elif fit_source == "calibration_frozen" and cal_checked is not None:
                fit_src_checked = cal_checked

            if fit_src_checked is not None:
                pi95_recomputed = True
            elif fit_source == "calibration_frozen" and require_pi95_recomputation:
                _err(
                    errors,
                    "unverified_frozen_pi95",
                    "calibration_rows required to recompute PI95 under fit_source='calibration_frozen'",
                )

            for cid, r in checked.items():
                if cid not in frozen_folds:
                    continue
                fold = frozen_folds[cid]
                if not isinstance(fold, Mapping):
                    _err(errors, "invalid_fold", f"fold {cid} is not a mapping")
                    continue
                expected_train = {k for k, other in checked.items() if k != cid and (other["kernel_family"], other["route"]) == (r["kernel_family"], r["route"])}
                train_list = fold.get("train")
                if not isinstance(train_list, list) or len(train_list) != len(set(train_list)):
                    _err(errors, "duplicate_fold_train", f"fold {cid} has duplicate or invalid train list")
                else:
                    if cid in train_list:
                        _err(errors, "self_leakage", f"held cell {cid} appears in its own train list")
                    if set(train_list) != expected_train:
                        _err(errors, "fold_train_mismatch", f"fold {cid} train set differs from expected LOCO peers")
                if fold.get("design") != r["design"]:
                    _err(errors, "fold_design_drift", f"fold {cid} design mismatch")
                if not _is_float_num(fold.get("x_causal")) or abs(float(fold["x_causal"]) - r["x"]) > 1e-12 * max(1.0, abs(r["x"])):
                    _err(errors, "fold_covariate_drift", f"fold {cid} x_causal mismatch")
                if fold.get("residual_df") != max(0, len(expected_train) - 2):
                    _err(errors, "fold_df_mismatch", f"fold {cid} residual_df mismatch")
                if fit_src_checked is not None:
                    if not expected_train <= set(fit_src_checked.keys()):
                        _err(errors, "fold_train_mismatch", f"calibration_rows missing train peers for {cid}")
                    else:
                        train_rows = [fit_src_checked[k] for k in sorted(expected_train)]
                        for m in LOCO_METRICS:
                            ys = [tr["targets"][m] for tr in train_rows]
                            exp_pi = None if any(y is None for y in ys) else _independent_ols_pi95([tr["x"] for tr in train_rows], [float(y) for y in ys], r["x"])
                            got_pi = fold.get(f"pi_{m}_ms")
                            if (exp_pi is None) != (got_pi is None):
                                _err(errors, "fold_pi_mismatch", f"fold {cid} {m}: presence mismatch")
                            elif exp_pi is not None and got_pi is not None:
                                if not (isinstance(got_pi, list) and len(got_pi) == 2 and all(_is_float_num(v) for v in got_pi) and got_pi[0] < got_pi[1]):
                                    _err(errors, "invalid_pi", f"fold {cid} {m}: invalid interval {got_pi!r}")
                                elif not (math.isclose(got_pi[0], exp_pi[0], rel_tol=1e-9, abs_tol=1e-12) and math.isclose(got_pi[1], exp_pi[1], rel_tol=1e-9, abs_tol=1e-12)):
                                    _err(errors, "fold_pi_mismatch", f"fold {cid} {m}: {got_pi} != {exp_pi}")
                # Evaluate coverage/abstention
                cpu_pi = fold.get("pi_cpu_ms")
                cpu_ok = isinstance(cpu_pi, list) and len(cpu_pi) == 2 and all(_is_float_num(v) for v in cpu_pi) and cpu_pi[0] > 0 and cpu_pi[0] < cpu_pi[1] and r["targets"]["cpu"] is not None
                if cpu_ok:
                    evaluated += 1
                    for m in LOCO_METRICS:
                        iv = fold.get(f"pi_{m}_ms")
                        obs = r["targets"][m]
                        if isinstance(iv, list) and len(iv) == 2 and all(_is_float_num(v) for v in iv) and iv[0] < iv[1] and obs is not None:
                            by_mode[m]["total"] += 1
                            by_mode[m]["covered"] += int(iv[0] <= obs <= iv[1])
                else:
                    abstained += 1
    else:
        pi95_recomputed = True
        for cid, r in checked.items():
            train_rows = [other for k, other in checked.items() if k != cid and (other["kernel_family"], other["route"]) == (r["kernel_family"], r["route"])]
            ys_cpu = [tr["targets"]["cpu"] for tr in train_rows]
            pi_cpu = None if any(y is None for y in ys_cpu) else _independent_ols_pi95([tr["x"] for tr in train_rows], [float(y) for y in ys_cpu], r["x"])
            if pi_cpu is not None and pi_cpu[0] > 0 and r["targets"]["cpu"] is not None:
                evaluated += 1
                for m in LOCO_METRICS:
                    ys = [tr["targets"][m] for tr in train_rows]
                    iv = None if any(y is None for y in ys) else _independent_ols_pi95([tr["x"] for tr in train_rows], [float(y) for y in ys], r["x"])
                    obs = r["targets"][m]
                    if iv is not None and obs is not None:
                        by_mode[m]["total"] += 1
                        by_mode[m]["covered"] += int(iv[0] <= obs <= iv[1])
            else:
                abstained += 1

    if claimed_evaluated_cells is not None and claimed_evaluated_cells != evaluated:
        _err(errors, "wrong_denominator", f"claimed evaluated_cells={claimed_evaluated_cells} != {evaluated}")
    if claimed_abstained_cells is not None and claimed_abstained_cells != abstained:
        _err(errors, "wrong_denominator", f"claimed abstained_cells={claimed_abstained_cells} != {abstained}")
    if claimed_evaluated_cells is not None and claimed_abstained_cells is not None:
        if claimed_evaluated_cells + claimed_abstained_cells != total_cells:
            _err(errors, "wrong_denominator", "evaluated + abstained does not equal total cells")

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "total_cells": total_cells,
        "unique_cells": len(checked),
        "evaluated_cells": evaluated,
        "abstained_cells": abstained,
        "per_mode_coverage": by_mode,
        "pi95_recomputed": pi95_recomputed,
        "synthetic_only": is_synthetic,
        "release_eligible": False,
        "release_authority": False,
    }


# ---------------------------------------------------------------------------
# 3. Section F Confirmation Statistics Verifier
# ---------------------------------------------------------------------------

def _canonical_cell(raw_cell: Any) -> tuple[str, int, float] | None:
    if isinstance(raw_cell, (list, tuple)) and len(raw_cell) == 3:
        model, n, tau = raw_cell
        if isinstance(model, str) and _is_int(n) and _is_float_num(tau):
            key = (model, int(n), float(tau))
            return key if key in CONFIRM_CELLS else None
    return None


def _norm_cache_path(raw: Any) -> str | None:
    if not _is_nonempty_str(raw):
        return None
    return str(Path(raw.strip()).resolve(strict=False))


def verify_confirmation_stats(
    pairs: Sequence[Mapping[str, Any]],
    clock_bound_b: float,
    *,
    phase: str = "cold",
    gate_passed: bool | None = None,
    gate_status: str | None = None,
    require_gate: bool = True,
    preregistered_band_map: Mapping[str, int] | None = None,
    preregistered_band_map_sha256: str | None = None,
    claimed_summary: Mapping[str, Any] | None = None,
    expected_device: Mapping[str, Any] | None = None,
    require_gpu_b: bool = True,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Independent recomputation of Section F confirmation stats and cold-run isolation."""
    errors: list[dict[str, Any]] = []
    if phase not in ("cold", "warm"):
        _err(errors, "invalid_phase", f"phase must be 'cold' or 'warm', got {phase!r}")
    if not _is_float_num(clock_bound_b) or float(clock_bound_b) < 0.0:
        _err(errors, "invalid_clock_bound", f"clock_bound_b must be finite >= 0, got {clock_bound_b!r}")
    b_bound = float(clock_bound_b) if _is_float_num(clock_bound_b) and float(clock_bound_b) >= 0.0 else math.inf

    if preregistered_band_map is not None:
        if not isinstance(preregistered_band_map, Mapping) or not preregistered_band_map:
            _err(errors, "invalid_band_map", "preregistered_band_map must be a non-empty mapping")
        else:
            bm_bytes = json.dumps(preregistered_band_map, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            bm_sha = hashlib.sha256(bm_bytes).hexdigest()
            if not _is_hex64(preregistered_band_map_sha256) or bm_sha != preregistered_band_map_sha256:
                _err(
                    errors,
                    "band_map_sha256_mismatch",
                    f"preregistered_band_map SHA {bm_sha} != {preregistered_band_map_sha256!r}",
                )

    # Enforce S06/P08 pre-launch gate
    if gate_passed is False or (gate_status is not None and gate_status != "achieved"):
        _err(
            errors,
            "confirmation_after_failed_gate",
            f"confirmation run disallowed when gate_passed={gate_passed!r}, gate_status={gate_status!r}",
        )
    elif require_gate and gate_passed is not True:
        _err(
            errors,
            "missing_gate_attestation",
            "confirmation verification requires explicit gate_passed=True",
        )

    if not isinstance(pairs, Sequence) or isinstance(pairs, (str, bytes)):
        _err(errors, "malformed_pairs", "pairs must be a sequence")
        return {"passed": False, "error_count": len(errors), "errors": errors, "release_authority": False}
    is_synthetic = bool(synthetic or any(isinstance(r, Mapping) and r.get("synthetic") is True for r in pairs))

    seen_pairs: dict[tuple[tuple[str, int, float], int], tuple[float, str, int, bool]] = {}
    seen_pids: set[str] = set()
    seen_caches: set[str] = set()
    band_counts: dict[tuple[tuple[str, int, float], int], int] = {}

    for idx, row in enumerate(pairs):
        if not isinstance(row, Mapping):
            _err(errors, "malformed_pair", f"pair {idx} is not a mapping")
            continue
        cell = _canonical_cell(row.get("cell"))
        blk = row.get("block")
        if cell is None or not _is_int(blk) or not (0 <= int(blk) < PAIRS_PER_CELL):
            _err(errors, "invalid_pair_key", f"pair {idx} has invalid cell={row.get('cell')!r} block={blk!r}")
            continue
        blk_i = int(blk)
        key = (cell, blk_i)
        if key in seen_pairs:
            _err(errors, "duplicate_pair", f"duplicate pair {key!r}")
            continue

        order = row.get("order")
        exp_order = "AB" if blk_i % 2 == 0 else "BA"
        if order != exp_order:
            _err(errors, "invalid_order", f"pair {key}: order={order!r}, expected {exp_order!r}")
            continue

        # Bind time_band rigidly to canonical block schedule or hash-locked preregistered_band_map.
        if preregistered_band_map is not None and isinstance(preregistered_band_map, Mapping):
            bm_key = f"{cell[0]}:{cell[1]}:{cell[2]}:{blk_i}"
            exp_band = preregistered_band_map.get(bm_key)
            if not _is_int(exp_band) or not (0 <= int(exp_band) < BANDS_COUNT):
                _err(errors, "time_band_schedule_mismatch", f"pair {key}: missing/invalid preregistered band for {bm_key}")
                continue
            exp_band_i = int(exp_band)
        else:
            exp_band_i = blk_i // PAIRS_PER_BAND_PER_CELL
        band_raw = row.get("time_band", row.get("stratum", exp_band_i))
        if not _is_int(band_raw) or not (0 <= int(band_raw) < BANDS_COUNT):
            _err(errors, "invalid_time_band", f"pair {key}: invalid time_band={band_raw!r}")
            continue
        band_i = int(band_raw)
        if band_i != exp_band_i:
            _err(
                errors,
                "time_band_schedule_mismatch",
                f"pair {key}: time_band={band_i} != scheduled {exp_band_i}",
            )
            continue

        arm_a = row.get("A")
        arm_b = row.get("B")
        if not isinstance(arm_a, Mapping) or not isinstance(arm_b, Mapping):
            _err(errors, "malformed_arm", f"pair {key}: arms A/B must be mappings")
            continue

        arm_bad = False
        for arm_name, arm in (("A", arm_a), ("B", arm_b)):
            sec = arm.get("seconds")
            if not _is_float_num(sec) or not (0.0 < float(sec) <= 120.0):
                _err(errors, "invalid_seconds", f"pair {key} arm {arm_name}: seconds={sec!r}")
                arm_bad = True
            out_cnt = arm.get("outputs")
            if not _is_int(out_cnt) or int(out_cnt) != 101:
                _err(errors, "invalid_outputs", f"pair {key} arm {arm_name}: outputs={out_cnt!r} (must be strict int 101)")
                arm_bad = True
            for req_flag in ("complete", "synchronized"):
                if arm.get(req_flag) is not True:
                    _err(errors, "ineligible_arm", f"pair {key} arm {arm_name}: {req_flag}={arm.get(req_flag)!r}")
                    arm_bad = True
            if phase == "cold":
                for cold_flag in ("empty_cache", "initialization_included"):
                    if arm.get(cold_flag) is not True:
                        _err(errors, "ineligible_cold_arm", f"pair {key} arm {arm_name}: {cold_flag}={arm.get(cold_flag)!r}")
                        arm_bad = True
                pid_raw = arm.get("pid", arm.get("process"))
                valid_pid = (_is_int(pid_raw) and int(pid_raw) >= 0) or _is_nonempty_str(pid_raw)
                if not valid_pid:
                    _err(errors, "missing_pid", f"pair {key} arm {arm_name}: invalid/missing pid/process {pid_raw!r}")
                    arm_bad = True
                else:
                    pid_s = str(int(pid_raw)) if _is_int(pid_raw) else pid_raw.strip()
                    if pid_s in seen_pids:
                        _err(errors, "reused_pid", f"pair {key} arm {arm_name}: reused pid/process {pid_s!r}")
                        arm_bad = True
                    seen_pids.add(pid_s)
                cache_raw = arm.get("jit_cache_dir", arm.get("cuda_cache_path"))
                cache_norm = _norm_cache_path(cache_raw)
                if cache_norm is None:
                    _err(errors, "missing_jit_cache_dir", f"pair {key} arm {arm_name}: missing jit_cache_dir")
                    arm_bad = True
                else:
                    if cache_norm in seen_caches:
                        _err(errors, "reused_jit_cache_dir", f"pair {key} arm {arm_name}: reused JIT cache {cache_norm!r}")
                        arm_bad = True
                    seen_caches.add(cache_norm)

        if arm_a.get("gpu") is not False or not _is_bool(arm_b.get("gpu")):
            _err(errors, "invalid_arm_gpu", f"pair {key}: A.gpu must be False and B.gpu must be bool")
            arm_bad = True
        if arm_b.get("gpu") is True:
            # Require explicit non-fallback evidence fields on every GPU arm.
            if arm_b.get("companion_loaded") is not True:
                _err(errors, "disguised_cpu_fallback", f"pair {key} arm B: companion_loaded must be bool True")
                arm_bad = True
            lc = arm_b.get("launch_count")
            if not _is_int(lc) or int(lc) <= 0:
                _err(errors, "disguised_cpu_fallback", f"pair {key} arm B: launch_count must be strict int > 0, got {lc!r}")
                arm_bad = True
            fc = arm_b.get("fallback_count")
            if not _is_int(fc) or int(fc) != 0:
                _err(errors, "disguised_cpu_fallback", f"pair {key} arm B: fallback_count must be strict int 0, got {fc!r}")
                arm_bad = True
            if arm_b.get("cpu_fallback") is not False:
                _err(errors, "disguised_cpu_fallback", f"pair {key} arm B: cpu_fallback must be bool False")
                arm_bad = True
            _check_device_and_fallback(arm_b, expected_device=expected_device, require_gpu=True, errors=errors)
        if arm_bad:
            continue

        log_ratio = math.log(float(arm_a["seconds"])) - math.log(float(arm_b["seconds"]))
        if not math.isfinite(log_ratio) or abs(log_ratio) > 700.0:
            _err(errors, "unrepresentable_ratio", f"pair {key}: log_ratio={log_ratio!r}")
            continue
        seen_pairs[key] = (log_ratio, str(order), band_i, bool(arm_b["gpu"]))
        band_counts[(cell, band_i)] = band_counts.get((cell, band_i), 0) + 1

    # Verify exact denominators: 12 cells x 15 pairs = 180, 3 bands x 5 pairs per cell
    expected_total = len(CONFIRM_CELLS) * PAIRS_PER_CELL
    missing = [(c, b) for c in CONFIRM_CELLS for b in range(PAIRS_PER_CELL) if (c, b) not in seen_pairs]
    if missing:
        _err(
            errors,
            "wrong_denominator",
            f"missing {len(missing)} pairs out of {expected_total}",
            missing_count=len(missing),
            sample=[{"cell": list(c), "block": b} for c, b in missing[:5]],
        )
    for c in CONFIRM_CELLS:
        for s in range(BANDS_COUNT):
            cnt = band_counts.get((c, s), 0)
            if cnt != PAIRS_PER_BAND_PER_CELL:
                _err(
                    errors,
                    "wrong_band_denominator",
                    f"cell {c} band {s} has {cnt} pairs, expected {PAIRS_PER_BAND_PER_CELL}",
                )

    if claimed_summary is not None:
        p_key = "cold_pairs" if phase == "cold" else "warm_pairs"
        if p_key in claimed_summary and claimed_summary[p_key] != len(seen_pairs):
            _err(
                errors,
                "wrong_denominator",
                f"claimed {p_key}={claimed_summary[p_key]} != actual {len(seen_pairs)}",
            )
        if "cell_count" in claimed_summary and claimed_summary["cell_count"] != len(CONFIRM_CELLS):
            _err(errors, "wrong_denominator", f"claimed cell_count={claimed_summary['cell_count']} != 12")

    if errors or len(seen_pairs) != expected_total:
        return {
            "passed": False,
            "error_count": len(errors),
            "errors": errors,
            "phase": phase,
            "valid_pairs": len(seen_pairs),
            "expected_pairs": expected_total,
            "missing_pairs": len(missing),
            "unique_pids": len(seen_pids),
            "unique_jit_caches": len(seen_caches),
            "synthetic_only": is_synthetic,
            "release_eligible": False,
            "release_authority": False,
        }

    # Exact Section F recomputation
    logs = np.array(
        [[seen_pairs[(c, i)][0] for i in range(PAIRS_PER_CELL)] for c in CONFIRM_CELLS],
        dtype=np.float64,
    )
    orders = [[seen_pairs[(c, i)][1] for i in range(PAIRS_PER_CELL)] for c in CONFIRM_CELLS]
    bands = [[seen_pairs[(c, i)][2] for i in range(PAIRS_PER_CELL)] for c in CONFIRM_CELLS]
    gpu_flags = np.array(
        [[seen_pairs[(c, i)][3] for i in range(PAIRS_PER_CELL)] for c in CONFIRM_CELLS],
        dtype=bool,
    )
    gpu_pairs = int(gpu_flags.sum())
    if require_gpu_b:
        if phase == "cold" and gpu_pairs <= 0:
            _err(errors, "zero_cold_gpu_pairs", "cold confirmation requires gpu_pairs > 0")
        elif phase == "warm" and gpu_pairs != expected_total:
            _err(errors, "incomplete_warm_gpu_pairs", f"warm confirmation requires 180 GPU pairs, got {gpu_pairs}")

    cell_means = logs.mean(axis=1)
    overall_log_mean = float(cell_means.mean())
    overall_ratio = float(math.exp(overall_log_mean))

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draw = rng.integers(0, PAIRS_PER_CELL, size=(BOOTSTRAP_DRAWS, len(CONFIRM_CELLS), PAIRS_PER_CELL))
    boot_logs = logs[np.arange(len(CONFIRM_CELLS))[:, None], draw].mean(axis=(1, 2))
    log_lo, log_hi = (float(x) for x in np.percentile(boot_logs, [2.5, 97.5], method="linear"))
    ratio_lo, ratio_hi = (float(x) for x in np.percentile(np.exp(boot_logs), [2.5, 97.5], method="linear"))

    model_log_means: dict[str, float] = {}
    model_ratios: dict[str, float] = {}
    for fam in MODEL_FAMILIES:
        idxs = [k for k, (m, _, _) in enumerate(CONFIRM_CELLS) if m == fam]
        mlog = float(cell_means[idxs].mean())
        model_log_means[fam] = mlog
        model_ratios[fam] = float(math.exp(mlog))

    # 3^3 = 27 ordered stratum-synchronized resamples
    band_means: list[float] = []
    for s in range(BANDS_COUNT):
        vals = [float(logs[k, i]) for k in range(len(CONFIRM_CELLS)) for i in range(PAIRS_PER_CELL) if bands[k][i] == s]
        band_means.append(float(np.mean(vals)))
    stratum_resamples = [(band_means[a] + band_means[b] + band_means[c]) / 3.0 for a, b, c in itertools.product(range(BANDS_COUNT), repeat=3)]
    time_band_log_q025 = float(np.percentile(stratum_resamples, 2.5, method="linear"))
    lobo_log_means = {
        str(drop): float(np.mean([band_means[s] for s in range(BANDS_COUNT) if s != drop]))
        for drop in range(BANDS_COUNT)
    }

    ab_vals = [float(logs[k, i]) for k in range(len(CONFIRM_CELLS)) for i in range(PAIRS_PER_CELL) if orders[k][i] == "AB"]
    ba_vals = [float(logs[k, i]) for k in range(len(CONFIRM_CELLS)) for i in range(PAIRS_PER_CELL) if orders[k][i] == "BA"]
    ab_log_gain = float(np.mean(ab_vals))
    ba_log_gain = float(np.mean(ba_vals))

    # Cross-check partition identity
    by_family = 0.5 * model_log_means["brusselator"] + 0.25 * model_log_means["gray_scott"] + 0.25 * model_log_means["allen_cahn"]
    by_order = (8.0 / 15.0) * ab_log_gain + (7.0 / 15.0) * ba_log_gain
    if not math.isclose(by_family, overall_log_mean, rel_tol=1e-12, abs_tol=1e-15):
        _err(errors, "partition_mismatch", "model-family weighted mean diverges from overall mean")
    if not math.isclose(by_order, overall_log_mean, rel_tol=1e-12, abs_tol=1e-15):
        _err(errors, "partition_mismatch", "AB/BA weighted mean diverges from overall mean")

    # Section F threshold checks (unrounded!)
    if not (ratio_lo > 1.0):
        _err(errors, "ratio_ci_below_one", f"CI95 ratio lower bound {ratio_lo} <= 1.0")
    if not (log_lo > b_bound):
        _err(errors, "log_lcb_below_clock_bound", f"log LCB {log_lo} <= clock bound b={b_bound}")
    for fam, rat in model_ratios.items():
        if not (rat >= 1.0):
            _err(errors, "model_point_below_one", f"model {fam} point estimate {rat} < 1.0")
    if not (time_band_log_q025 > 0.0):
        _err(errors, "time_band_q025_nonpositive", f"3^3 stratum resample 2.5% log {time_band_log_q025} <= 0.0")
    if not (ab_log_gain > 0.0):
        _err(errors, "ab_log_gain_nonpositive", f"AB mean log gain {ab_log_gain} <= 0.0")
    if not (ba_log_gain > 0.0):
        _err(errors, "ba_log_gain_nonpositive", f"BA mean log gain {ba_log_gain} <= 0.0")

    if claimed_summary is not None:
        for k, actual in (
            ("cold_log_lcb", log_lo),
            ("time_band_log_q025", time_band_log_q025),
            ("ab_log_gain", ab_log_gain),
            ("ba_log_gain", ba_log_gain),
        ):
            if k in claimed_summary and (not _is_float_num(claimed_summary[k]) or not math.isclose(float(claimed_summary[k]), actual, rel_tol=1e-12, abs_tol=1e-12)):
                _err(errors, "summary_mismatch", f"claimed {k}={claimed_summary[k]!r} != recomputed {actual!r}")
        if "overall_ratio" in claimed_summary:
            cr = claimed_summary["overall_ratio"]
            if not _is_float_num(cr) or not math.isclose(float(cr), overall_ratio, rel_tol=1e-9, abs_tol=1e-9):
                _err(errors, "summary_mismatch", f"claimed overall_ratio={cr!r} != recomputed {overall_ratio!r}")
        if "ratio_ci95" in claimed_summary:
            ci = claimed_summary["ratio_ci95"]
            if (
                not isinstance(ci, list)
                or len(ci) != 2
                or not all(_is_float_num(v) for v in ci)
                or not math.isclose(float(ci[0]), ratio_lo, rel_tol=1e-9, abs_tol=1e-9)
                or not math.isclose(float(ci[1]), ratio_hi, rel_tol=1e-9, abs_tol=1e-9)
            ):
                _err(errors, "summary_mismatch", f"claimed ratio_ci95={ci!r} != recomputed [{ratio_lo}, {ratio_hi}]")

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "phase": phase,
        "valid_pairs": len(seen_pairs),
        "expected_pairs": expected_total,
        "gpu_pairs": gpu_pairs,
        "unique_pids": len(seen_pids),
        "unique_jit_caches": len(seen_caches),
        "clock_bound_b": b_bound,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "overall_log_mean": overall_log_mean,
        "overall_ratio": overall_ratio,
        "log_ci95": [log_lo, log_hi],
        "ratio_ci95": [ratio_lo, ratio_hi],
        "model_log_means": model_log_means,
        "model_ratios": model_ratios,
        "band_log_means": band_means,
        "time_band_log_q025": time_band_log_q025,
        "stratum_resample_count": len(stratum_resamples),
        "lobo_log_means": lobo_log_means,
        "ab_log_gain": ab_log_gain,
        "ba_log_gain": ba_log_gain,
        "synthetic_only": is_synthetic,
        "release_eligible": False,
        "release_authority": False,
    }


# ---------------------------------------------------------------------------
# 4. Package Manifest vs Independent Replay Receipt Separation
# ---------------------------------------------------------------------------

_ISSUER_KEYS = frozenset({"issuer", "publisher", "signer", "author", "org", "organization"})


def _canonical_issuer(value: str) -> str:
    norm = unicodedata.normalize("NFKC", value)
    cleaned = "".join(ch for ch in norm if unicodedata.category(ch) not in ("Cf", "Cc", "Cs"))
    return re.sub(r"\s+", " ", cleaned).strip().casefold()


def _collect_issuers(obj: Any, errors: list[dict[str, Any]], label: str) -> set[str]:
    found: set[str] = set()

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                if isinstance(k, str) and k.strip().casefold() in _ISSUER_KEYS:
                    if not isinstance(v, str):
                        _err(errors, "invalid_issuer", f"{label}.{path}.{k} must be string, got {v!r}")
                    else:
                        canon = _canonical_issuer(v)
                        if not canon:
                            _err(errors, "invalid_issuer", f"{label}.{path}.{k} canonicalized to empty string")
                        else:
                            found.add(canon)
                _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f"{path}[{i}]")

    _walk(obj, "$")
    return found


def verify_package_receipt(
    package_manifest: Mapping[str, Any] | str | Path,
    replay_receipt: Mapping[str, Any] | str | Path,
    *,
    expected_required_outputs: Mapping[str, str] | None = None,
    require_package_file_sha256: bool = False,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Enforce issuer and artifact/hash separation between package manifest and replay receipt."""
    errors: list[dict[str, Any]] = []
    pkg_file_sha: str | None = None
    rep_file_sha: str | None = None

    if isinstance(package_manifest, (str, Path)):
        pkg_file_sha = sha256_file(package_manifest)
        pkg = strict_json_load(package_manifest)
    else:
        _assert_finite_tree(dict(package_manifest))
        pkg = package_manifest
    if isinstance(replay_receipt, (str, Path)):
        rep_file_sha = sha256_file(replay_receipt)
        rep = strict_json_load(replay_receipt)
    else:
        _assert_finite_tree(dict(replay_receipt))
        rep = replay_receipt

    if not isinstance(pkg, Mapping) or not isinstance(rep, Mapping):
        raise VerificationError("malformed_receipt", "package_manifest and replay_receipt must be JSON objects")

    is_synthetic = bool(synthetic or (pkg.get("synthetic") is True) or (rep.get("synthetic") is True))

    if pkg_file_sha is not None and rep_file_sha is not None and pkg_file_sha == rep_file_sha:
        _err(errors, "self_attestation", "package manifest and replay receipt are identical files")

    pkg_issuer = pkg.get("issuer")
    rep_issuer = rep.get("issuer")
    if not _is_nonempty_str(pkg_issuer) or not _is_nonempty_str(rep_issuer):
        _err(errors, "missing_issuer", "both package_manifest and replay_receipt require non-empty top-level issuer")

    pkg_issuers = _collect_issuers(pkg, errors, "package_manifest")
    rep_issuers = _collect_issuers(rep, errors, "replay_receipt")
    issuer_overlap = sorted(pkg_issuers & rep_issuers)
    distinct_issuer = bool(pkg_issuers and rep_issuers and not issuer_overlap)
    if issuer_overlap:
        _err(
            errors,
            "self_attestation",
            f"overlapping canonical issuer/signer identities between package and replay: {issuer_overlap}",
        )

    pkg_rsha = pkg.get("receipt_sha256")
    rep_rsha = rep.get("receipt_sha256")
    if not _is_hex64(pkg_rsha) or not _is_hex64(rep_rsha):
        _err(errors, "invalid_receipt_sha256", "both receipt_sha256 fields must be valid 64-hex digests")
    elif pkg_rsha == rep_rsha:
        _err(errors, "self_attestation", "replay_receipt.receipt_sha256 equals package_manifest.receipt_sha256")
    if pkg_file_sha is not None and rep_rsha is not None and rep_rsha == pkg_file_sha:
        _err(errors, "self_attestation", "replay receipt_sha256 equals package manifest file digest")
    if rep_file_sha is not None and pkg_rsha is not None and pkg_rsha == rep_file_sha:
        _err(errors, "self_attestation", "package receipt_sha256 collides with replay receipt file digest")
    if rep.get("package_receipt_sha256") != pkg_rsha:
        _err(
            errors,
            "unbound_package_receipt",
            f"replay_receipt.package_receipt_sha256={rep.get('package_receipt_sha256')!r} != {pkg_rsha!r}",
        )

    # Bind replay receipt to the actual package manifest file digest (or canonical payload digest).
    pkg_file_ref = rep.get("package_file_sha256")
    if pkg_file_sha is not None:
        if not _is_hex64(pkg_file_ref) or pkg_file_ref != pkg_file_sha:
            _err(
                errors,
                "unbound_package_file",
                f"replay_receipt.package_file_sha256={pkg_file_ref!r} != package file sha {pkg_file_sha}",
            )
    elif require_package_file_sha256 or "package_file_sha256" in rep:
        canon_pkg_sha = hashlib.sha256(
            json.dumps(pkg, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        if not _is_hex64(pkg_file_ref) or pkg_file_ref != canon_pkg_sha:
            _err(
                errors,
                "unbound_package_file",
                f"replay_receipt.package_file_sha256={pkg_file_ref!r} != canonical package sha {canon_pkg_sha}",
            )

    for key in ("candidate_sha256", "wheel_sha256", "sdist_sha256"):
        pv, rv = pkg.get(key), rep.get(key)
        if not _is_hex64(pv) or not _is_hex64(rv):
            _err(errors, "invalid_artifact_sha256", f"{key} must be valid 64-hex in both manifests")
        elif pv != rv:
            _err(errors, "artifact_sha256_mismatch", f"{key} differs: pkg={pv} replay={rv}")
    if not _is_hex64(pkg.get("s01_rollback_wheel_sha256")):
        _err(errors, "invalid_rollback_sha256", "missing or invalid s01_rollback_wheel_sha256")

    for flag in PACKAGE_FLAGS:
        if pkg.get(flag) is not True:
            _err(errors, "package_flag_failed", f"package_manifest.{flag}={pkg.get(flag)!r}")

    acc, aud, fa = rep.get("accepted_steps"), rep.get("audited_steps"), rep.get("false_acceptances")
    if not (_is_int(acc) and _is_int(aud) and int(acc) > 0 and int(acc) == int(aud)):
        _err(errors, "replay_step_mismatch", f"accepted={acc!r}, audited={aud!r}")
    if not (_is_int(fa) and int(fa) == 0):
        _err(errors, "replay_false_acceptances", f"false_acceptances={fa!r}")

    # Always require replay_receipt.outputs to be a non-empty mapping of valid 64-hex digests.
    rep_outputs = rep.get("outputs")
    if not isinstance(rep_outputs, Mapping) or not rep_outputs:
        _err(errors, "missing_replay_outputs", "replay_receipt.outputs must be a non-empty mapping of 64-hex digests")
    else:
        for ok, ov in rep_outputs.items():
            if not _is_nonempty_str(ok) or not _is_hex64(ov):
                _err(errors, "invalid_replay_outputs", f"replay_receipt.outputs[{ok!r}]={ov!r} must be 64-hex")
        if expected_required_outputs is not None and dict(rep_outputs) != dict(expected_required_outputs):
            _err(errors, "replay_outputs_mismatch", "replay_receipt.outputs does not match required upstream outputs")

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "package_issuer": pkg_issuer,
        "replay_issuer": rep_issuer,
        "package_receipt_sha256": pkg_rsha,
        "replay_receipt_sha256": rep_rsha,
        "distinct_issuer": distinct_issuer,
        "distinct_receipt_hash": bool(
            _is_hex64(pkg_rsha)
            and _is_hex64(rep_rsha)
            and pkg_rsha != rep_rsha
            and (pkg_file_sha is None or rep_rsha != pkg_file_sha)
        ),
        "synthetic_only": is_synthetic,
        "release_eligible": False,
        "release_authority": False,
    }


# ---------------------------------------------------------------------------
# 5. Real Preserved Artifact Replayers (S10 HOLD & HDD cal0)
# ---------------------------------------------------------------------------

def verify_s10_hold(
    s10_path: str | Path,
    s06_path: str | Path,
) -> dict[str, Any]:
    """Read-only verification of preserved S10 HOLD and S06 COST raw files."""
    errors: list[dict[str, Any]] = []
    s10_sha = sha256_file(s10_path)
    s06_sha = sha256_file(s06_path)
    s10 = strict_json_load(s10_path)
    s06 = strict_json_load(s06_path)

    s10_s06_sha = s10.get("upstream_nodes", {}).get("S06", {}).get("output_sha256")
    if s10_s06_sha != s06_sha:
        _err(errors, "s06_binding_mismatch", f"S10 binds S06={s10_s06_sha!r}, disk sha={s06_sha!r}")

    decision = s10.get("decision")
    if decision != "HOLD":
        _err(errors, "unexpected_decision", f"expected HOLD on preserved S10, got {decision!r}")
    if s06.get("outcome") != "refuted_within_scope":
        _err(errors, "unexpected_s06_outcome", f"expected refuted_within_scope, got {s06.get('outcome')!r}")
    if s06.get("admissible_any_both") != []:
        _err(errors, "unexpected_admissible_cells", f"expected empty admissible_any_both, got {s06.get('admissible_any_both')!r}")
    if s06.get("blocks_s07_s09") is not True or s06.get("cold_confirmation_processes_to_launch") != 0:
        _err(errors, "stop_rule_mismatch", "S06 failed to enforce stop rule")
    if s10.get("cold_confirmation_processes_launched") != 0 or s10.get("cold_confirmation_verified") is not False:
        _err(errors, "stop_rule_mismatch", "S10 indicates confirmation run despite S06 failure")
    for blocked_id in ("S07", "S09"):
        if s10.get("upstream_nodes", {}).get(blocked_id, {}).get("execution_state") != "blocked":
            _err(errors, "blocked_state_mismatch", f"{blocked_id} must be blocked")

    # Preserve historical Q missing 29,900 rows strictly as null / unverified
    hist_missing = s10.get("historical_missing_raw_ledger_rows")
    hist_fa = s10.get("historical_missing_false_acceptances")
    if hist_missing != 29900 or hist_fa is not None:
        _err(
            errors,
            "fabricated_historical_rows",
            f"expected 29900 missing rows with null FA, got rows={hist_missing!r}, fa={hist_fa!r}",
        )

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "s10_sha256": s10_sha,
        "s06_sha256": s06_sha,
        "decision": decision,
        "promotion_refused": True,
        "s06_outcome": s06.get("outcome"),
        "s06_admissible_any_both": s06.get("admissible_any_both"),
        "s06_cal_audited_steps_declared": s06.get("cal_block", {}).get("total_audited_steps"),
        "s06_holdout_audited_steps_declared": s06.get("holdout_block", {}).get("total_audited_steps"),
        "raw_step_ledgers_replayed": False,
        "cold_confirmation_processes_launched": s10.get("cold_confirmation_processes_launched"),
        "historical_missing_raw_ledger_rows": hist_missing,
        "historical_missing_false_acceptances": hist_fa,
        "historical_status": "unverified",
        "release_eligible": False,
        "release_authority": False,
    }


def verify_cal0_archive(
    cal0_dir: str | Path,
    refs_dir: str | Path,
    *,
    replay_ode_equations: bool = True,
    benchmark_fp_repeats: int = 20,
) -> dict[str, Any]:
    """Read-only replay of all 3 cal0 shadow ledgers (408 steps, 3x101 outputs)."""
    root = Path(cal0_dir)
    rdir = Path(refs_dir)
    errors: list[dict[str, Any]] = []
    radau_path = rdir / "cal-0-Radau.npy"
    bdf_path = rdir / "cal-0-BDF.npy"
    probe_json_path = root / "PROBE.json"
    probe = strict_json_load(probe_json_path)
    expected_hashes = probe["hashes"]
    expected_refs = {
        "cal-0-Radau.npy": expected_hashes["cal-0-Radau.npy"],
        "cal-0-BDF.npy": expected_hashes["cal-0-BDF.npy"],
    }
    t_grid = np.linspace(0.0, 10.0, 101, dtype=np.float64)
    modes_out: dict[str, Any] = {}
    total_steps = 0
    total_fa = 0
    fp_bench_sample: dict[str, Any] | None = None

    for mode in ("cpu-abstain", "serial-gpu", "probe"):
        shadow_ledger = root / f"{mode}-shadow.jsonl"
        shadow_bin = root / f"{mode}-shadow.bin"
        shadow_meta_path = root / f"{mode}-shadow.json"
        plain_bin = root / f"{mode}.bin"
        plain_meta_path = root / f"{mode}.json"

        shadow_res = verify_ledger_and_outputs(
            shadow_ledger,
            shadow_bin,
            {"cal-0-Radau.npy": radau_path, "cal-0-BDF.npy": bdf_path},
            shadow_meta_path,
            expected_reference_sha256=expected_refs,
            expected_n_outputs=101,
            t_eval=t_grid,
            require_exact_endpoints=True,
            require_gpu=(mode != "cpu-abstain"),
            rhs=brusselator_1d_rhs if replay_ode_equations else None,
            rodas_W_banded=brusselator_1d_W_banded if replay_ode_equations else None,
        )
        # Also verify plain timed run output matches shadow output byte-for-byte
        # while keeping timed_internal_step_count strictly null (no step fingerprint emitted by cfd84103).
        plain_meta = strict_json_load(plain_meta_path)
        plain_bytes = plain_bin.read_bytes()
        shadow_bytes = shadow_bin.read_bytes()
        plain_shadow_bytes_equal = (plain_bytes == shadow_bytes)
        plain_emits_fp = ("step_fingerprint" in plain_meta)
        plain_fp_matched: bool | None = None
        if plain_emits_fp:
            pfp = plain_meta.get("step_fingerprint")
            if not _is_hex64(pfp) or pfp != shadow_res["step_fingerprint"]:
                plain_fp_matched = False
                _err(
                    errors,
                    "plain_shadow_fingerprint_mismatch",
                    f"{mode}: plain step_fingerprint={pfp!r} != shadow {shadow_res['step_fingerprint']!r}",
                )
            else:
                plain_fp_matched = True
        if not plain_shadow_bytes_equal:
            _err(errors, "plain_shadow_output_mismatch", f"{mode}: plain.bin != shadow.bin")
        if not shadow_res["passed"]:
            _err(errors, "cal0_mode_failed", f"{mode} failed shadow replay", mode_errors=shadow_res["errors"])

        # Prefix handoff continuity check for probe mode
        handoff_ok: bool | None = None
        if mode == "probe":
            recs = strict_jsonl_load(shadow_ledger)
            sm = strict_json_load(shadow_meta_path)
            handoff_ok = bool(
                sm.get("handoff_occurred") is True
                and sm.get("cpu_prefix_steps") == 4
                and sm.get("gpu_suffix_steps") == len(recs) - 4
                and sm.get("handoff_t") == recs[3]["t1"]
                and sm.get("handoff_t") == recs[4]["t0"]
                and np.array_equal(
                    np.asarray(recs[3]["y1"], dtype="<f8").view(np.uint64),
                    np.asarray(recs[4]["y0"], dtype="<f8").view(np.uint64),
                )
            )
            if not handoff_ok:
                _err(errors, "probe_handoff_mismatch", "probe handoff state continuity failed")

        if mode == "cpu-abstain" and benchmark_fp_repeats > 0:
            fp_bench_sample = benchmark_step_fingerprint(strict_jsonl_load(shadow_ledger), repeats=benchmark_fp_repeats)

        total_steps += int(shadow_res["audited_steps"])
        total_fa += int(shadow_res["false_acceptances"])
        modes_out[mode] = {
            "passed": shadow_res["passed"] and (plain_fp_matched is not False),
            "ledger_sha256": shadow_res["ledger_sha256"],
            "traj_sha256": shadow_res["traj_sha256"],
            "accepted_steps": shadow_res["accepted_steps"],
            "audited_steps": shadow_res["audited_steps"],
            "unique_step_ids": shadow_res["unique_step_ids"],
            "step_id_order_exact_match": shadow_res["step_id_order_exact_match"],
            "false_acceptances": shadow_res["false_acceptances"],
            "shadow_step_fingerprint": shadow_res["step_fingerprint"],
            "outputs_reconstructed": shadow_res["outputs_reconstructed"],
            "output_reconstruction_modes": shadow_res["output_reconstruction_modes"],
            "max_replayed_wrms": shadow_res["max_replayed_wrms"],
            "max_replayed_bwd_err": shadow_res["max_replayed_bwd_err"],
            "plain_shadow_bytes_equal": plain_shadow_bytes_equal,
            "plain_emits_step_fingerprint": plain_emits_fp,
            "plain_step_fingerprint_matches_shadow": plain_fp_matched,
            "timed_internal_step_count": shadow_res["accepted_steps"] if plain_fp_matched is True else None,
            "timed_false_acceptances": 0 if (plain_fp_matched is True and shadow_res["false_acceptances"] == 0 and shadow_res["passed"]) else None,
            "handoff_continuity_ok": handoff_ok,
        }

    # Verify reference files were untouched & match PROBE.json
    radau_sha = sha256_file(radau_path)
    bdf_sha = sha256_file(bdf_path)
    if radau_sha != expected_refs["cal-0-Radau.npy"] or bdf_sha != expected_refs["cal-0-BDF.npy"]:
        _err(errors, "reference_sha256_mismatch", "cal0 reference files differ from PROBE.json hashes")

    return {
        "passed": len(errors) == 0 and total_steps == 408 and total_fa == 0,
        "error_count": len(errors),
        "errors": errors,
        "cal0_dir": str(root),
        "refs_dir": str(rdir),
        "probe_json_sha256": sha256_file(probe_json_path),
        "reference_sha256": {"cal-0-Radau.npy": radau_sha, "cal-0-BDF.npy": bdf_sha},
        "total_shadow_steps_replayed": total_steps,
        "total_outputs_reconstructed": sum(m["outputs_reconstructed"] for m in modes_out.values()),
        "total_false_acceptances": total_fa,
        "ode_equations_replayed": replay_ode_equations,
        "modes": modes_out,
        "step_fingerprint_overhead_python": fp_bench_sample,
        "release_eligible": False,
        "release_authority": False,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point (Read-Only)
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_s10 = sub.add_parser("verify-s10", help="Read-only replay of preserved S10 HOLD & S06 COST")
    p_s10.add_argument("--s10", type=Path, required=True)
    p_s10.add_argument("--s06", type=Path, required=True)

    p_cal = sub.add_parser("verify-cal0", help="Read-only replay of preserved cal0 raw probe archive")
    p_cal.add_argument("--cal0-dir", type=Path, required=True)
    p_cal.add_argument("--refs-dir", type=Path, required=True)
    p_cal.add_argument("--no-ode-replay", action="store_true")

    p_led = sub.add_parser("verify-ledger", help="Read-only replay of one raw step ledger and output binary")
    p_led.add_argument("--ledger", type=Path, required=True)
    p_led.add_argument("--output", type=Path, required=True)
    p_led.add_argument("--meta", type=Path, required=True)
    p_led.add_argument("--expected-fingerprint", type=str, default=None)
    p_led.add_argument("--expected-source-tree", type=str, default=None)
    p_led.add_argument("--expected-binary-sha256", type=str, default=None)
    p_led.add_argument("--derivative-policy", type=str, default=None)
    p_led.add_argument("--require-gpu", action="store_true")

    p_pkg = sub.add_parser("verify-package", help="Verify issuer and hash separation of package & replay receipts")
    p_pkg.add_argument("--package-manifest", type=Path, required=True)
    p_pkg.add_argument("--replay-receipt", type=Path, required=True)

    p_fp = sub.add_parser("fingerprint", help="Compute MOSAIC-STEP-FP-V1 for a JSONL ledger")
    p_fp.add_argument("--ledger", type=Path, required=True)
    p_fp.add_argument("--offset", type=int, default=0)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "verify-s10":
            res = verify_s10_hold(args.s10, args.s06)
        elif args.cmd == "verify-cal0":
            res = verify_cal0_archive(args.cal0_dir, args.refs_dir, replay_ode_equations=not args.no_ode_replay)
        elif args.cmd == "verify-ledger":
            res = verify_ledger_and_outputs(
                args.ledger,
                args.output,
                None,
                args.meta,
                expected_step_fingerprint=args.expected_fingerprint,
                expected_source_tree=args.expected_source_tree,
                expected_binary_sha256=args.expected_binary_sha256,
                expected_derivative_policy=args.derivative_policy,
                require_gpu=args.require_gpu,
            )
        elif args.cmd == "verify-package":
            res = verify_package_receipt(args.package_manifest, args.replay_receipt)
        elif args.cmd == "fingerprint":
            recs = strict_jsonl_load(args.ledger)
            res = {
                "spec": STEP_FINGERPRINT_VERSION,
                "step_count": len(recs),
                "step_fingerprint": compute_step_fingerprint(recs, expected_offset=args.offset),
            }
            print(json.dumps(res, indent=2, allow_nan=False))
            return 0
        else:
            raise AssertionError(f"unhandled command {args.cmd}")
    except VerificationError as exc:
        print(json.dumps({"passed": False, "error_code": exc.code, "message": str(exc), "detail": exc.detail}, indent=2))
        return 2

    print(json.dumps(res, indent=2, allow_nan=False))
    return 0 if res.get("passed") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
