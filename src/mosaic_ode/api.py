"""Production SciPy-compatible public facade for MOSAIC-ODE (`mosaic_ode.solve_ivp`)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Callable, Sequence

import numpy as np

from weaveode import _native as _native_core

SUPPORTED_METHODS = ("AUTO", "DOPRI5", "TSIT5", "RODAS5P", "BDF", "LAWSON", "JFNK")
_POLICY_MAP = {
    "FUNCTION_ONLY": "forbidden",
    "FORBIDDEN": "forbidden",
    "PROVIDED_ONLY": "provided_only",
    "ALLOW_FD": "allow_fd",
}
_GPU_MODES = ("auto", "off", "on")
_CHEB_NODES_6 = 0.5 * (1.0 - np.cos(np.arange(6, dtype=np.float64) * math.pi / 5.0))
_CHEB_WEIGHTS_6 = np.array([0.5, -1.0, 1.0, -1.0, 1.0, -0.5], dtype=np.float64)


class MosaicDenseOutput:
    """Continuous dense output over ``[t_min, t_max]`` with strict domain checking.

    Never extrapolates silently: querying before solve completion or outside
    ``[t_min, t_max]`` raises ``ValueError``.
    """

    def __init__(
        self,
        *,
        t_starts: np.ndarray | None = None,
        t_ends: np.ndarray | None = None,
        node_vals: np.ndarray | None = None,
        hermite_y0: np.ndarray | None = None,
        hermite_f0: np.ndarray | None = None,
        hermite_y1: np.ndarray | None = None,
        hermite_f1: np.ndarray | None = None,
        lawson_t0: float | None = None,
        lawson_y0: np.ndarray | None = None,
        lawson_blocks: np.ndarray | None = None,
        completed: bool = False,
    ) -> None:
        self._completed = bool(completed)
        self._t_starts = None if t_starts is None else np.ascontiguousarray(t_starts, dtype=np.float64)
        self._t_ends = None if t_ends is None else np.ascontiguousarray(t_ends, dtype=np.float64)
        self._node_vals = None if node_vals is None else np.ascontiguousarray(node_vals, dtype=np.float64)
        self._hermite_y0 = None if hermite_y0 is None else np.ascontiguousarray(hermite_y0, dtype=np.float64)
        self._hermite_f0 = None if hermite_f0 is None else np.ascontiguousarray(hermite_f0, dtype=np.float64)
        self._hermite_y1 = None if hermite_y1 is None else np.ascontiguousarray(hermite_y1, dtype=np.float64)
        self._hermite_f1 = None if hermite_f1 is None else np.ascontiguousarray(hermite_f1, dtype=np.float64)
        self._lawson_t0 = lawson_t0
        self._lawson_y0 = None if lawson_y0 is None else np.ascontiguousarray(lawson_y0, dtype=np.float64)
        self._lawson_blocks = (
            None if lawson_blocks is None else np.ascontiguousarray(lawson_blocks, dtype=np.float64)
        )
        self._lawson_t_end = (
            None if (self._t_ends is None or self._t_ends.size == 0) else float(self._t_ends[-1])
        )

        if self._lawson_blocks is not None and self._lawson_t0 is not None and self._lawson_t_end is not None:
            self.t_min = float(self._lawson_t0)
            self.t_max = float(self._lawson_t_end)
            self.n_dim = int(self._lawson_y0.shape[0]) if self._lawson_y0 is not None else 0
        elif self._t_starts is not None and self._t_ends is not None and self._t_starts.size > 0:
            self.t_min = float(self._t_starts[0])
            self.t_max = float(self._t_ends[-1])
            if self._node_vals is not None:
                self.n_dim = int(self._node_vals.shape[2])
            elif self._hermite_y0 is not None:
                self.n_dim = int(self._hermite_y0.shape[1])
            else:
                self.n_dim = 0
        else:
            self.t_min = math.nan
            self.t_max = math.nan
            self.n_dim = 0
            self._completed = False

    def _eval_scalar(self, t_val: float) -> np.ndarray:
        if self._lawson_blocks is not None and self._lawson_t0 is not None and self._lawson_y0 is not None:
            dt = t_val - self._lawson_t0
            out = np.empty(self.n_dim, dtype=np.float64)
            for k in range(self._lawson_blocks.shape[0]):
                damp = float(self._lawson_blocks[k, 0])
                omega = float(self._lawson_blocks[k, 1])
                phase = omega * dt
                exp_arg = -damp * dt
                if exp_arg < -1500.0:
                    out[2 * k] = 0.0
                    out[2 * k + 1] = 0.0
                    continue
                x0 = float(self._lawson_y0[2 * k])
                x1 = float(self._lawson_y0[2 * k + 1])
                if exp_arg < -700.0:
                    sc = math.exp(0.5 * exp_arg)
                    x0 = (x0 * sc) * sc
                    x1 = (x1 * sc) * sc
                    c = math.cos(phase)
                    s = math.sin(phase)
                else:
                    e = math.exp(exp_arg)
                    c = e * math.cos(phase)
                    s = e * math.sin(phase)
                out[2 * k] = c * x0 - s * x1
                out[2 * k + 1] = s * x0 + c * x1
            return out

        assert self._t_starts is not None and self._t_ends is not None
        idx = int(np.searchsorted(self._t_ends, t_val, side="left"))
        if idx >= self._t_ends.size:
            idx = self._t_ends.size - 1
        t0 = float(self._t_starts[idx])
        t1 = float(self._t_ends[idx])
        h = t1 - t0
        if not (h > 0.0):
            if self._node_vals is not None:
                return self._node_vals[idx, 0].copy()
            assert self._hermite_y0 is not None
            return self._hermite_y0[idx].copy()
        theta = max(0.0, min(1.0, (t_val - t0) / h))

        if self._node_vals is not None:
            diffs = theta - _CHEB_NODES_6
            exact = np.where(np.abs(diffs) <= 1e-15)[0]
            if exact.size > 0:
                return self._node_vals[idx, int(exact[0])].copy()
            basis = _CHEB_WEIGHTS_6 / diffs
            return (basis @ self._node_vals[idx]) / np.sum(basis)

        assert (
            self._hermite_y0 is not None
            and self._hermite_f0 is not None
            and self._hermite_y1 is not None
            and self._hermite_f1 is not None
        )
        s2 = theta * theta
        s3 = s2 * theta
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + theta
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2
        return (
            h00 * self._hermite_y0[idx]
            + (h10 * h) * self._hermite_f0[idx]
            + h01 * self._hermite_y1[idx]
            + (h11 * h) * self._hermite_f1[idx]
        )

    def __call__(self, t: float | np.ndarray) -> np.ndarray:
        if not self._completed:
            raise ValueError("MosaicDenseOutput cannot be evaluated before solve completion")
        arr = np.asarray(t, dtype=np.float64)
        if arr.ndim == 0:
            val = float(arr)
            if not math.isfinite(val) or val < self.t_min or val > self.t_max:
                raise ValueError(
                    f"t={val!r} is outside dense output domain [{self.t_min!r}, {self.t_max!r}]"
                )
            return self._eval_scalar(val)
        if arr.ndim != 1:
            raise ValueError("t must be a scalar or 1D array")
        out = np.empty((self.n_dim, arr.size), dtype=np.float64)
        for j in range(arr.size):
            val = float(arr[j])
            if not math.isfinite(val) or val < self.t_min or val > self.t_max:
                raise ValueError(
                    f"t[{j}]={val!r} is outside dense output domain [{self.t_min!r}, {self.t_max!r}]"
                )
            out[:, j] = self._eval_scalar(val)
        return out


@dataclass
class OdeResult:
    """SciPy-compatible ODE result object with MOSAIC-ODE provenance fields."""

    t: np.ndarray
    y: np.ndarray
    sol: MosaicDenseOutput | None
    t_events: list[np.ndarray] | None
    y_events: list[np.ndarray] | None
    nfev: int
    njev: int
    nlu: int
    status: int
    message: str
    success: bool
    method_used: str
    method_switches: int
    gpu_used: bool
    coupling_mode: str
    max_backward_error: float | None = None
    max_residual_wrms: float | None = None
    false_acceptances: int | None = None
    nvrtc_compile_ns: int = 0
    derivative_calls: int = 0
    dropped_events: int = 0
    fallback_reason: str = ""

    def keys(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self))

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.keys()

    def __getitem__(self, key: str) -> Any:
        if key not in self.keys():
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default) if key in self.keys() else default

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.keys()}


def _normalize_method(method: str) -> str:
    if not isinstance(method, str):
        raise TypeError("method must be a string")
    m = method.strip().upper()
    if m not in SUPPORTED_METHODS:
        raise ValueError(f"unsupported method {method!r}; expected one of {SUPPORTED_METHODS}")
    return m


def _normalize_gpu(gpu: str) -> str:
    if not isinstance(gpu, str):
        raise TypeError("gpu must be a string in {'auto', 'off', 'on'}")
    g = gpu.strip().lower()
    if g not in _GPU_MODES:
        raise ValueError(f"gpu must be one of {_GPU_MODES}, got {gpu!r}")
    return g


def _normalize_policy(
    derivative_policy: str | None,
    *,
    method: str,
    has_provided_deriv: bool,
) -> str:
    if derivative_policy is None:
        if has_provided_deriv:
            return "provided_only"
        if method in ("RODAS5P", "BDF", "JFNK", "AUTO"):
            return "allow_fd"
        return "provided_only"
    if not isinstance(derivative_policy, str):
        raise TypeError("derivative_policy must be a string or None")
    key = derivative_policy.strip().upper()
    if key not in _POLICY_MAP:
        raise ValueError(
            f"unknown derivative_policy {derivative_policy!r}; "
            "expected 'FUNCTION_ONLY', 'PROVIDED_ONLY', or 'ALLOW_FD'"
        )
    return _POLICY_MAP[key]


def _normalize_t_span(t_span: Sequence[float]) -> tuple[float, float]:
    if len(t_span) != 2:
        raise ValueError("t_span must have length 2")
    t0 = float(t_span[0])
    t_end = float(t_span[1])
    if not (math.isfinite(t0) and math.isfinite(t_end) and t_end > t0):
        raise ValueError(f"t_span must satisfy finite t0 < t_end, got ({t0!r}, {t_end!r})")
    return t0, t_end


def _normalize_t_eval(t_eval: Any, t0: float, t_end: float) -> np.ndarray | None:
    if t_eval is None:
        return None
    arr = np.ascontiguousarray(t_eval, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("t_eval must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("t_eval values must be finite")
    if arr.size > 1 and not np.all(np.diff(arr) > 0.0):
        raise ValueError("t_eval must be strictly increasing")
    if float(arr[0]) < t0 or float(arr[-1]) > t_end:
        raise ValueError("values in t_eval are not properly sorted within t_span")
    return arr


def _normalize_events(events: Any) -> list[dict[str, Any]]:
    if events is None:
        return []
    seq = [events] if callable(events) else list(events)
    specs: list[dict[str, Any]] = []
    for ev in seq:
        if not callable(ev):
            raise TypeError("each event must be callable")
        direction = int(getattr(ev, "direction", 0))
        if direction not in (-1, 0, 1):
            raise ValueError("event direction must be -1, 0, or +1")
        terminal = bool(getattr(ev, "terminal", False))
        tol = float(getattr(ev, "tol", 1.0e-13))
        if not (math.isfinite(tol) and tol > 0.0):
            raise ValueError("event tol must be finite and positive")
        specs.append({"fn": ev, "direction": direction, "terminal": terminal, "tol": tol})
    return specs


def _normalize_atol(atol: float | Sequence[float] | np.ndarray, dim: int) -> tuple[float, np.ndarray | None]:
    arr = np.asarray(atol, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr)
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError("atol must be finite and positive")
        return val, None
    if arr.ndim != 1 or arr.size != dim:
        raise ValueError(f"vector atol must have shape ({dim},)")
    if not np.all(np.isfinite(arr)) or not np.all(arr > 0.0):
        raise ValueError("vector atol entries must be finite and positive")
    arr_c = np.ascontiguousarray(arr, dtype=np.float64)
    return float(np.min(arr_c)), arr_c


def _normalize_jac_banded(jac_banded: Any, dim: int) -> tuple[int, int, Callable] | None:
    if jac_banded is None:
        return None
    if not (isinstance(jac_banded, (tuple, list)) and len(jac_banded) == 3):
        raise ValueError("jac_banded must be a (lower_bw, upper_bw, callable) 3-tuple")
    lb, ub, fn = jac_banded
    if not (isinstance(lb, int) and isinstance(ub, int) and lb >= 0 and ub >= 0):
        raise ValueError("jac_banded bandwidths must be non-negative integers")
    if lb >= dim or ub >= dim:
        raise ValueError("jac_banded bandwidths must be smaller than state dimension")
    if not callable(fn):
        raise TypeError("jac_banded[2] must be callable")
    return lb, ub, fn


def _normalize_stencil(stencil: dict[str, Any] | None) -> tuple[str, str, int, int]:
    if stencil is None:
        return "ode", "zero_neumann", 1, 1
    if not isinstance(stencil, dict):
        raise TypeError("stencil must be a dict or None")
    mode = str(stencil.get("mode", "ode")).strip().lower()
    if mode not in ("ode", "stencil_1d", "stencil_2d"):
        raise ValueError(f"unsupported stencil mode {mode!r}")
    boundary = str(stencil.get("boundary", "zero_neumann")).strip().lower()
    if boundary not in ("zero_neumann", "periodic"):
        raise ValueError(f"unsupported stencil boundary {boundary!r}")
    nx = int(stencil.get("nx", 1))
    ny = int(stencil.get("ny", 1))
    if nx < 1 or ny < 1:
        raise ValueError("stencil grid extents nx and ny must be >= 1")
    return mode, boundary, nx, ny


def _normalize_rhs_expr(rhs_expr: str | Sequence[str]) -> list[str]:
    if isinstance(rhs_expr, str):
        return [rhs_expr]
    if not isinstance(rhs_expr, (list, tuple)) or len(rhs_expr) == 0:
        raise ValueError("rhs_expr must be a non-empty string or sequence of strings")
    out: list[str] = []
    for item in rhs_expr:
        if not isinstance(item, str):
            raise TypeError("all rhs_expr entries must be strings")
        out.append(item)
    return out


def _dense_from_native_dict(raw: dict[str, Any], *, completed: bool) -> MosaicDenseOutput | None:
    t0s = raw.get("dense_t0")
    t1s = raw.get("dense_t1")
    nodes = raw.get("dense_nodes")
    if t0s is not None and t1s is not None and nodes is not None:
        return MosaicDenseOutput(t_starts=t0s, t_ends=t1s, node_vals=nodes, completed=completed)
    hy0 = raw.get("hermite_y0")
    hf0 = raw.get("hermite_f0")
    hy1 = raw.get("hermite_y1")
    hf1 = raw.get("hermite_f1")
    if t0s is not None and t1s is not None and hy0 is not None and hf0 is not None and hy1 is not None and hf1 is not None:
        return MosaicDenseOutput(
            t_starts=t0s,
            t_ends=t1s,
            hermite_y0=hy0,
            hermite_f0=hf0,
            hermite_y1=hy1,
            hermite_f1=hf1,
            completed=completed,
        )
    return None


def _derive_counts(counters: dict[str, Any]) -> tuple[int, int, int, int]:
    nfev = int(counters.get("rhs_evals", 0))
    njev = int(counters.get("jacobian_evals", 0)) + int(counters.get("jvp_evals", 0))
    nlu = int(counters.get("linear_factorizations", 0))
    deriv_calls = (
        int(counters.get("jacobian_evals", 0))
        + int(counters.get("jvp_evals", 0))
        + int(counters.get("fd_rhs_evals", 0))
        + int(counters.get("time_deriv_evals", 0))
    )
    return nfev, njev, nlu, deriv_calls


def _solve_jfnk_python(
    fun: Callable[[float, np.ndarray], np.ndarray],
    t0: float,
    t_end: float,
    y0: np.ndarray,
    *,
    t_eval: np.ndarray | None,
    dense_output: bool,
    event_specs: list[dict[str, Any]],
    rtol: float,
    atol_scalar: float,
    atol_vec: np.ndarray | None,
    jac: Callable | None,
    jac_banded: tuple[int, int, Callable] | None,
    jvp: Callable | None,
    policy: str,
    max_steps: int,
    initial_step: float,
    max_step: float,
    audit_ledger: str | None = None,
) -> OdeResult:
    """Matrix-free FP64 BDF1/BDF2 Newton-GMRES/JFNK with original discrete residual gating."""
    if policy == "forbidden":
        raise ValueError("method='JFNK' requires derivative permission (forbidden under FUNCTION_ONLY)")
    if jvp is None and jac is None and jac_banded is None and policy != "allow_fd":
        raise ValueError("method='JFNK' requires jvp/jac/jac_banded under PROVIDED_ONLY policy")

    from scipy.sparse.linalg import LinearOperator, gmres

    dim = int(y0.size)
    rhs_evals = 0
    jvp_evals = 0
    jac_evals = 0
    fd_rhs_evals = 0
    max_res_wrms = 0.0
    t_cur = t0
    y_cur = y0.copy()
    rhs_evals += 1
    f_cur = np.ascontiguousarray(fun(t_cur, y_cur), dtype=np.float64)
    if f_cur.shape != (dim,) or not np.all(np.isfinite(f_cur)):
        raise ValueError("initial RHS evaluation failed or returned non-finite values")

    atol_arr = atol_vec if atol_vec is not None else np.full(dim, atol_scalar, dtype=np.float64)

    def _wrms(vec: np.ndarray, ya: np.ndarray, yb: np.ndarray) -> float:
        scale = atol_arr + rtol * np.maximum(np.abs(ya), np.abs(yb))
        return float(np.sqrt(np.mean((vec / scale) ** 2)))

    def _make_jvp_fn(t_next: float, y_base: np.ndarray, f_base: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        nonlocal jvp_evals, jac_evals, fd_rhs_evals, rhs_evals
        if jvp is not None:
            def _apply_jvp(v: np.ndarray) -> np.ndarray:
                nonlocal jvp_evals
                jvp_evals += 1
                return np.ascontiguousarray(jvp(t_next, y_base, v), dtype=np.float64)
            return _apply_jvp
        if jac_banded is not None:
            lb, ub, bfn = jac_banded
            jac_evals += 1
            band = np.ascontiguousarray(bfn(t_next, y_base), dtype=np.float64)
            jw = lb + ub + 1
            if band.shape != (dim, jw):
                raise ValueError(f"jac_banded returned shape {band.shape}, expected {(dim, jw)}")

            def _apply_band(v: np.ndarray) -> np.ndarray:
                out = np.zeros(dim, dtype=np.float64)
                for r in range(dim):
                    c_lo = max(0, r - lb)
                    c_hi = min(dim, r + ub + 1)
                    out[r] = float(np.dot(band[r, (c_lo + lb - r):(c_hi + lb - r)], v[c_lo:c_hi]))
                return out
            return _apply_band
        if jac is not None:
            jac_evals += 1
            J = np.ascontiguousarray(jac(t_next, y_base), dtype=np.float64)
            if J.shape != (dim, dim):
                raise ValueError(f"jac returned shape {J.shape}, expected {(dim, dim)}")
            return lambda v: J @ v

        def _apply_fd(v: np.ndarray) -> np.ndarray:
            nonlocal fd_rhs_evals, rhs_evals
            vn = float(np.linalg.norm(v))
            if vn == 0.0:
                return np.zeros(dim, dtype=np.float64)
            eps = math.sqrt(np.finfo(np.float64).eps) * max(1.0, float(np.linalg.norm(y_base))) / vn
            fd_rhs_evals += 1
            rhs_evals += 1
            fp = np.ascontiguousarray(fun(t_next, y_base + eps * v), dtype=np.float64)
            return (fp - f_base) / eps

        return _apply_fd

    span = t_end - t0
    f0_norm = max(float(np.linalg.norm(f_cur)), 1.0)
    h_cur = initial_step if initial_step > 0.0 else min(max_step, span, max(1e-6, 0.01 / f0_norm))
    y_prev = y_cur.copy()
    h_prev = h_cur
    has_bdf2 = False

    ts_out: list[float] = [t0]
    ys_out: list[np.ndarray] = [y0.copy()]
    eval_idx = 0
    if t_eval is not None:
        ts_out = []
        ys_out = []
        if float(t_eval[0]) == t0:
            ts_out.append(t0)
            ys_out.append(y0.copy())
            eval_idx = 1

    seg_t0: list[float] = []
    seg_t1: list[float] = []
    seg_y0: list[np.ndarray] = []
    seg_f0: list[np.ndarray] = []
    seg_y1: list[np.ndarray] = []
    seg_f1: list[np.ndarray] = []

    t_events: list[list[float]] = [[] for _ in event_specs]
    y_events: list[list[np.ndarray]] = [[] for _ in event_specs]
    terminal_hit = False
    newton_tol = 0.05
    attempts = 0
    accepted = 0
    status = 0
    msg = "The solver successfully reached the end of the integration interval."

    def _hermite(s: float, h_s: float, y0s: np.ndarray, f0s: np.ndarray, y1s: np.ndarray, f1s: np.ndarray) -> np.ndarray:
        s2 = s * s
        s3 = s2 * s
        return (
            (2.0 * s3 - 3.0 * s2 + 1.0) * y0s
            + (s3 - 2.0 * s2 + s) * h_s * f0s
            + (-2.0 * s3 + 3.0 * s2) * y1s
            + (s3 - s2) * h_s * f1s
        )

    audit_fp = open(audit_ledger, "w", encoding="utf-8") if audit_ledger is not None else None
    try:
        while t_cur < t_end and not terminal_hit:
            if attempts >= max_steps:
                status = -1
                msg = "Maximum number of JFNK step attempts reached."
                break
            attempts += 1
            h = min(h_cur, max_step, t_end - t_cur)
            if not (h >= 1e-15 and t_cur + h > t_cur):
                status = -1
                msg = "Step size underflow in JFNK."
                break
            t_next = t_end if (t_cur + h >= t_end) else (t_cur + h)
            h = t_next - t_cur
            use_bdf2 = has_bdf2 and h <= 2.0 * h_prev
            if use_bdf2:
                omega = h / h_prev
                c_bdf = (1.0 + omega) / (1.0 + 2.0 * omega)
                gamma_s = c_bdf * h
                psi = ((1.0 + omega) ** 2 / (1.0 + 2.0 * omega)) * y_cur - (omega * omega / (1.0 + 2.0 * omega)) * y_prev
                y_guess = y_cur + omega * (y_cur - y_prev)
            else:
                gamma_s = h
                psi = y_cur
                y_guess = y_cur + h * f_cur

            y_it = y_guess.copy()
            converged = False
            f_it = f_cur
            for _nit in range(12):
                rhs_evals += 1
                f_it = np.ascontiguousarray(fun(t_next, y_it), dtype=np.float64)
                if f_it.shape != (dim,):
                    raise ValueError(f"JFNK rhs returned shape {f_it.shape}, expected {(dim,)}")
                if not np.all(np.isfinite(f_it)):
                    break
                res_vec = y_it - psi - gamma_s * f_it
                res_w = _wrms(res_vec, y_cur, y_it)
                if not math.isfinite(res_w):
                    break
                if res_w <= newton_tol:
                    converged = True
                    break
                jv_op = _make_jvp_fn(t_next, y_it, f_it)
                lin_op = LinearOperator((dim, dim), matvec=lambda v, op=jv_op, g=gamma_s: v - g * op(v), dtype=np.float64)
                delta, info = gmres(lin_op, -res_vec, rtol=1e-4, atol=0.0, restart=min(dim, 20), maxiter=5)
                if info != 0 or not np.all(np.isfinite(delta)):
                    break
                alpha = 1.0
                improved = False
                while alpha >= 0.125:
                    y_cand = y_it + alpha * delta
                    rhs_evals += 1
                    f_cand = np.ascontiguousarray(fun(t_next, y_cand), dtype=np.float64)
                    if f_cand.shape != (dim,):
                        raise ValueError(f"JFNK rhs returned shape {f_cand.shape}, expected {(dim,)}")
                    if np.all(np.isfinite(f_cand)):
                        rw_cand = _wrms(y_cand - psi - gamma_s * f_cand, y_cur, y_cand)
                        if math.isfinite(rw_cand) and rw_cand < res_w:
                            y_it = y_cand
                            f_it = f_cand
                            improved = True
                            break
                    alpha *= 0.5
                if not improved:
                    break

            if converged:
                # Independent original discrete residual check before acceptance.
                rhs_evals += 1
                f_chk = np.ascontiguousarray(fun(t_next, y_it), dtype=np.float64)
                if f_chk.shape != (dim,):
                    raise ValueError(f"JFNK rhs returned shape {f_chk.shape}, expected {(dim,)}")
                res_chk = _wrms(y_it - psi - gamma_s * f_chk, y_cur, y_it)
                if use_bdf2:
                    omega = h / h_prev
                    yp = y_cur + h * f_cur + omega * omega * (y_prev - y_cur + h_prev * f_cur)
                    lte = ((1.0 + omega) / (2.0 + 3.0 * omega)) * (y_it - yp)
                else:
                    lte = 0.5 * (y_it - (y_cur + h * f_cur))
                lte_w = _wrms(lte, y_cur, y_it)
                if math.isfinite(res_chk) and res_chk <= newton_tol and math.isfinite(lte_w) and lte_w <= 1.0:
                    max_res_wrms = max(max_res_wrms, res_chk)
                    t_stop = t_next
                    y_stop = y_it
                    f_stop = f_chk
                    # Minimal event scan on cubic Hermite interpolant.
                    if event_specs:
                        from scipy.optimize import brentq

                        earliest_term: float | None = None
                        hits: list[tuple[float, int, np.ndarray, bool]] = []
                        for ei, spec in enumerate(event_specs):
                            ev_fn = spec["fn"]
                            direc = spec["direction"]
                            grid = np.linspace(0.0, 1.0, 9)
                            vals: list[float] = []
                            for s in grid:
                                ev_raw = ev_fn(t_cur + s * h, _hermite(float(s), h, y_cur, f_cur, y_it, f_chk))
                                if np.ndim(ev_raw) != 0:
                                    raise ValueError("JFNK event function must return a scalar")
                                ev_v = float(ev_raw)
                                if not math.isfinite(ev_v):
                                    raise ValueError("nonfinite JFNK event function")
                                vals.append(ev_v)
                            if accepted == 0 and vals[0] == 0.0:
                                outgoing = next((v for v in vals[1:] if v != 0.0), 0.0)
                                if direc == 0 or direc * outgoing > 0:
                                    hits.append((t_cur, ei, y_cur.copy(), spec["terminal"]))
                            for k in range(8):
                                va, vb = vals[k], vals[k + 1]
                                dir_crossed = 0
                                exact_at_b = False
                                if va < 0.0 < vb:
                                    dir_crossed = 1
                                elif va > 0.0 > vb:
                                    dir_crossed = -1
                                elif va != 0.0 and vb == 0.0:
                                    if k + 1 < 8:
                                        vc = vals[k + 2]
                                        if va < 0.0 < vc:
                                            dir_crossed = 1
                                            exact_at_b = True
                                        elif va > 0.0 > vc:
                                            dir_crossed = -1
                                            exact_at_b = True
                                    else:
                                        dir_crossed = 1 if va < 0.0 else -1
                                        exact_at_b = True
                                if dir_crossed != 0 and (direc == 0 or direc == dir_crossed):
                                    if exact_at_b:
                                        sr = float(grid[k + 1])
                                    else:
                                        sa, sb = float(grid[k]), float(grid[k + 1])
                                        sr = brentq(
                                            lambda s, fn=ev_fn: float(fn(t_cur + s * h, _hermite(s, h, y_cur, f_cur, y_it, f_chk))),
                                            sa,
                                            sb,
                                            xtol=max(1e-13, spec["tol"] / h),
                                        )
                                    tr = t_cur + sr * h
                                    min_fp64_tol = 4.0 * float(np.finfo(np.float64).eps) * max(1.0, abs(t_cur), abs(t_next))
                                    if min_fp64_tol >= 0.01 * max(1.0, h) or abs((tr - t_cur) - sr * h) > spec["tol"]:
                                        raise ValueError("insufficient time resolution for JFNK event")
                                    yr = _hermite((tr - t_cur) / h, h, y_cur, f_cur, y_it, f_chk)
                                    hits.append((tr, ei, yr, spec["terminal"]))
                        hits.sort(key=lambda item: (item[0], item[1]))
                        for tr, ei, yr, is_term in hits:
                            if earliest_term is not None and tr > earliest_term:
                                break
                            t_events[ei].append(tr)
                            y_events[ei].append(yr)
                            if is_term:
                                earliest_term = tr
                                terminal_hit = True
                                t_stop = tr
                                y_stop = yr
                                rhs_evals += 1
                                f_stop = np.ascontiguousarray(fun(tr, yr), dtype=np.float64)
                                if f_stop.shape != (dim,):
                                    raise ValueError(f"JFNK rhs returned shape {f_stop.shape}, expected {(dim,)}")
                                status = 1
                                msg = "A termination event occurred."

                    if dense_output:
                        # The event and samples use this full-step cubic. A new
                        # Hermite fit to the terminal state changes earlier values.
                        seg_t0.append(t_cur)
                        seg_t1.append(t_next)
                        seg_y0.append(y_cur.copy())
                        seg_f0.append(f_cur.copy())
                        seg_y1.append(y_it.copy())
                        seg_f1.append(f_chk.copy())

                    if t_eval is not None:
                        # The next representable time above t_stop belongs to the
                        # next step. Advance the cursor only for emitted samples.
                        while eval_idx < t_eval.size and float(t_eval[eval_idx]) <= t_stop:
                            tq = float(t_eval[eval_idx])
                            s = max(0.0, min(1.0, (tq - t_cur) / h))
                            ts_out.append(tq)
                            ys_out.append(_hermite(s, h, y_cur, f_cur, y_it, f_chk))
                            eval_idx += 1
                    elif t_stop > t_cur:
                        ts_out.append(t_stop)
                        ys_out.append(y_stop.copy())

                    if audit_fp is not None:
                        import json as _json
                        rec = {
                            "step_id": int(accepted),
                            "method": "JFNK",
                            "dim": int(dim),
                            "order": 2 if use_bdf2 else 1,
                            "t0": float(t_cur),
                            "t1": float(t_next),
                            "t_stop": float(t_stop),
                            "h": float(h),
                            "h_prev": float(h_prev) if use_bdf2 else 0.0,
                            "use_bdf2": bool(use_bdf2),
                            "rtol": float(rtol),
                            "atol": float(atol_scalar),
                            "wrms_reported": float(lte_w),
                            "res_wrms_reported": float(res_chk),
                            "newton_tol": float(newton_tol),
                            "y0": [float(v) for v in y_cur],
                            "y_prev": [float(v) for v in y_prev],
                            "y1": [float(v) for v in y_it],
                            "f0": [float(v) for v in f_cur],
                            "f1": [float(v) for v in f_chk],
                            "err_or_delta": [float(v) for v in lte],
                            "enforce_nonnegativity": False,
                            "nonneg_tol": 0.0,
                        }
                        if atol_vec is not None:
                            rec["atol_vec"] = [float(v) for v in atol_vec]
                        audit_fp.write(_json.dumps(rec) + "\n")

                    y_prev = y_cur
                    h_prev = h
                    has_bdf2 = True
                    y_cur = y_stop
                    f_cur = f_stop
                    t_cur = t_stop
                    accepted += 1
                    exp = (1.0 / 3.0) if use_bdf2 else 0.5
                    factor = 3.0 if lte_w == 0.0 else max(0.2, min(3.0, 0.9 * (lte_w ** (-exp))))
                    h_cur = h * factor
                    continue
                factor = max(0.2, min(0.5, 0.9 * (lte_w ** (-0.5)))) if (math.isfinite(lte_w) and lte_w > 0.0) else 0.5
                h_cur = h * factor
            else:
                h_cur = 0.5 * h

    except BaseException:
        if audit_fp is not None:
            audit_fp.close()
        raise
    if audit_fp is not None:
        audit_fp.close()
    success = status in (0, 1)
    t_arr = np.asarray(ts_out, dtype=np.float64)
    y_arr = np.vstack(ys_out).T if ys_out else np.empty((dim, 0), dtype=np.float64)
    sol = None
    if dense_output and success and seg_t0:
        sol = MosaicDenseOutput(
            t_starts=np.asarray(seg_t0, dtype=np.float64),
            t_ends=np.asarray(seg_t1, dtype=np.float64),
            hermite_y0=np.asarray(seg_y0, dtype=np.float64),
            hermite_f0=np.asarray(seg_f0, dtype=np.float64),
            hermite_y1=np.asarray(seg_y1, dtype=np.float64),
            hermite_f1=np.asarray(seg_f1, dtype=np.float64),
            completed=True,
        )
        if terminal_hit:
            sol.t_max = t_cur  # Restrict the domain without refitting the cubic.
    te_out = None
    ye_out = None
    if event_specs:
        te_out = [np.asarray(xs, dtype=np.float64) for xs in t_events]
        ye_out = [
            np.vstack(xs) if xs else np.empty((0, dim), dtype=np.float64)
            for xs in y_events
        ]
    return OdeResult(
        t=t_arr,
        y=y_arr,
        sol=sol,
        t_events=te_out,
        y_events=ye_out,
        nfev=rhs_evals,
        njev=jac_evals + jvp_evals,
        nlu=0,
        status=status,
        message=msg,
        success=success,
        method_used="JFNK",
        method_switches=0,
        gpu_used=False,
        coupling_mode="python_callback_jfnk_gil_held",
        max_backward_error=None,
        max_residual_wrms=float(max_res_wrms),
        false_acceptances=None,
        nvrtc_compile_ns=0,
        derivative_calls=jac_evals + jvp_evals + fd_rhs_evals,
        dropped_events=0,
        fallback_reason="",
    )


def solve_ivp(
    fun: Callable[[float, np.ndarray], np.ndarray] | None,
    t_span: Sequence[float],
    y0: Any,
    method: str = "AUTO",
    t_eval: Any = None,
    dense_output: bool = False,
    events: Any = None,
    rtol: float = 1e-6,
    atol: float | Sequence[float] | np.ndarray = 1e-8,
    jac: Callable | None = None,
    jac_banded: tuple[int, int, Callable] | None = None,
    jvp: Callable | None = None,
    derivative_policy: str | None = None,
    gpu: str = "auto",
    rhs_expr: str | Sequence[str] | None = None,
    module_flags: str | None = None,
    params: Any = None,
    stencil: dict[str, Any] | None = None,
    max_step: float | None = None,
    *,
    time_derivative: Callable | None = None,
    is_autonomous: bool = False,
    initial_step: float | None = None,
    max_steps: int = 100000,
    enforce_nonnegativity: bool = False,
    nonneg_tol: float = 1e-14,
    prefer_bdf_for_stiff: bool = False,
    lawson_blocks: Any = None,
    lawson_residual: Callable | None = None,
    case_id: int | None = None,
    coupling_mode: str = "shadow_sidecar_verified",
    lib_path: str | None = None,
    nvrtc_lib_path: str | None = None,
    cache_dir: str | None = None,
    use_cold_gate: bool = False,
    cost_bounds: dict[str, Any] | None = None,
    enable_traj_handoff: bool = False,
    emit_step_fingerprint: bool = False,
    fault_inject: str = "none",
) -> OdeResult:
    """Solve an initial value problem ``dy/dt = f(t, y)`` with SciPy-compatible API.

    Nonnegativity is available on the callback polyalgorithm only. Built-in
    problems have fixed routes, scalar tolerances and internal step selection.
    A missing independent step audit is reported as false_acceptances=None.
    """
    norm_method = _normalize_method(method)
    if enforce_nonnegativity:
        if norm_method in ("JFNK", "LAWSON") or case_id is not None or rhs_expr is not None:
            raise ValueError("enforce_nonnegativity requires the callback polyalgorithm")
        if not math.isfinite(nonneg_tol) or nonneg_tol < 0:
            raise ValueError("nonneg_tol must be finite and nonnegative")
    norm_gpu = _normalize_gpu(gpu)
    t0, t_end = _normalize_t_span(t_span)
    t_eval_arr = _normalize_t_eval(t_eval, t0, t_end)
    event_specs = _normalize_events(events)

    rtol_f = float(rtol)
    if not (math.isfinite(rtol_f) and rtol_f >= 0.0):
        raise ValueError("rtol must be finite and non-negative")
    max_step_f = math.inf if max_step is None else float(max_step)
    if not (max_step_f > 0.0 and not math.isnan(max_step_f)):
        raise ValueError("max_step must be positive")
    init_step_f = 0.0 if initial_step is None else float(initial_step)
    if not (math.isfinite(init_step_f) and init_step_f >= 0.0):
        raise ValueError("initial_step must be finite and non-negative")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    has_provided_deriv = any(x is not None for x in (jac, jac_banded, jvp, time_derivative))
    policy = _normalize_policy(
        derivative_policy,
        method=norm_method,
        has_provided_deriv=has_provided_deriv,
    )

    # Strict validation of module_flags if provided.
    flags_str = "B" if module_flags is None else str(module_flags)
    if module_flags is not None:
        if not flags_str:
            raise ValueError("module_flags cannot be empty")
        allowed = set("BWETHMGA")
        seen: set[str] = set()
        for ch in flags_str:
            if ch not in allowed:
                raise ValueError(f"unknown module flag {ch!r} in {flags_str!r}")
            if ch in seen:
                raise ValueError(f"duplicate module flag {ch!r} in {flags_str!r}")
            seen.add(ch)
        if "B" not in seen:
            raise ValueError("module_flags must include base backbone 'B'")

    # Reject cross-route kwargs fail-closed (zero silent ignores).
    if case_id is not None and (fun is not None or rhs_expr is not None):
        raise ValueError("case_id cannot be combined with fun or rhs_expr")
    if case_id is None and lib_path is not None:
        raise ValueError("lib_path is only supported in built-in case_id mode")
    if rhs_expr is None and (nvrtc_lib_path is not None or cache_dir is not None):
        raise ValueError("nvrtc_lib_path and cache_dir are only supported in rhs_expr mode")
    if rhs_expr is None and (params is not None or stencil is not None):
        raise ValueError("params and stencil are only supported in rhs_expr mode")
    if norm_method != "LAWSON" and (lawson_blocks is not None or lawson_residual is not None):
        raise ValueError("lawson_blocks and lawson_residual are only supported for method='LAWSON'")
    if case_id is None and str(coupling_mode).strip().lower() not in ("shadow", "shadow_sidecar_verified"):
        raise ValueError("coupling_mode is only supported in built-in case_id mode")
    if prefer_bdf_for_stiff and (case_id is not None or rhs_expr is not None or norm_method in ("LAWSON", "JFNK")):
        raise ValueError("prefer_bdf_for_stiff is only supported for callback AUTO/DOPRI5/TSIT5/RODAS5P/BDF polyalgorithm")

    # =========================================================================
    # Path 1: Built-in native PDE driver (fun is None, rhs_expr is None, case_id is set)
    # =========================================================================
    if fun is None and rhs_expr is None and case_id is not None:
        if dense_output or event_specs:
            raise ValueError("built-in case_id mode does not support dense_output or events")
        if t_eval_arr is not None:
            expected_grid = np.linspace(t0, t_end, int(t_eval_arr.size), dtype=np.float64)
            if t_eval_arr.size < 2 or not np.allclose(
                t_eval_arr, expected_grid, rtol=0.0, atol=1e-14 * max(1.0, abs(t_end - t0))
            ):
                raise ValueError(
                    "built-in case_id mode only supports uniform t_eval spanning [t0, t_end] with >= 2 points"
                )
        n_out = 101 if t_eval_arr is None else int(t_eval_arr.size)
        y0_opt = None if y0 is None else np.ascontiguousarray(y0, dtype=np.float64)
        if np.ndim(atol) or not math.isfinite(float(atol)) or float(atol) <= 0:
            raise ValueError("built-in case_id mode requires a positive finite scalar atol")
        atol_s = float(atol)
        if not isinstance(case_id, (int, np.integer)) or isinstance(case_id, bool) or not 0 <= case_id <= 3:
            raise ValueError("case_id must be an integer in [0, 3]")
        if init_step_f or math.isfinite(max_step_f) or has_provided_deriv:
            raise ValueError("built-in mode does not accept step overrides or derivative callbacks")
        if norm_gpu == "off" and flags_str != "B":
            raise ValueError("gpu='off' requires the CPU-only built-in flags 'B'")
        if norm_gpu == "on" and flags_str == "B":
            raise ValueError("gpu='on' requires a GPU-enabled module configuration")
        cm = str(coupling_mode).strip().lower()
        if cm in ("closed_loop", "closed_loop_solver_coupled"):
            cm_native = "closed_loop_solver_coupled"
        elif cm in ("shadow", "shadow_sidecar_verified"):
            cm_native = "shadow_sidecar_verified"
        else:
            raise ValueError(f"unknown coupling_mode {coupling_mode!r}")

        fixed = "DOPRI5" if case_id >= 2 else (
            "JFNK" if cm_native == "closed_loop_solver_coupled" else "RODAS5P"
        )
        if norm_method not in ("AUTO", fixed):
            raise ValueError(f"built-in case and coupling require method={fixed!r} or AUTO")
        cb = cost_bounds or {}
        use_ov = bool(cb.get("use_overlap_critical_path", False))
        if cost_bounds is None or not cb:
            has_cb = False
        elif use_ov:
            has_cb = (
                cb.get("cpu_residual_lower_ns") is not None
                and cb.get("overlap_critical_path_upper_ns") is not None
            )
        else:
            has_cb = (
                cb.get("cpu_residual_lower_ns") is not None
                and cb.get("gpu_paid_prefix_ns") is not None
                and cb.get("gpu_total_upper_ns") is not None
            )
        raw = _native_core.solve_ivp_mosaic(
            case_id=int(case_id),
            flags=flags_str,
            rtol=rtol_f,
            atol=atol_s,
            tau=max(rtol_f, 1e-8),
            y0=y0_opt,
            t_span=(t0, t_end),
            n_outputs=n_out,
            max_attempts=int(max_steps),
            lib_path=lib_path,
            derivative_policy=policy,
            use_cold_gate=bool(use_cold_gate),
            coupling_mode=cm_native,
            require_gpu=(norm_gpu == "on"),
            allow_gpu_cowork=(norm_gpu != "off"),
            has_cost_bounds=has_cb,
            cpu_prefix_lower_ns=float(cb["cpu_prefix_lower_ns"]) if cb.get("cpu_prefix_lower_ns") is not None else 0.0,
            cpu_residual_lower_ns=float(cb["cpu_residual_lower_ns"]) if cb.get("cpu_residual_lower_ns") is not None else 0.0,
            gpu_paid_prefix_ns=float(cb["gpu_paid_prefix_ns"]) if cb.get("gpu_paid_prefix_ns") is not None else 0.0,
            gpu_total_upper_ns=float(cb["gpu_total_upper_ns"]) if cb.get("gpu_total_upper_ns") is not None else 0.0,
            use_overlap_critical_path=use_ov,
            overlap_critical_path_upper_ns=float(cb["overlap_critical_path_upper_ns"]) if cb.get("overlap_critical_path_upper_ns") is not None else 0.0,
            enable_traj_handoff=bool(enable_traj_handoff),
            emit_step_fingerprint=bool(emit_step_fingerprint),
            fault_inject=str(fault_inject),
        )
        counters = raw.get("counters", {})
        nfev, njev, nlu, deriv_calls = _derive_counts(counters)
        ok = bool(raw["success"])
        if norm_gpu == "on" and not raw["gpu_used"]:
            raise RuntimeError(
                "gpu='on' requested but built-in solve did not use a GPU"
                + ("" if ok else f" (native error: {raw.get('error_message', 'unknown')})")
            )
        return OdeResult(
            t=raw["t"],
            y=raw["y"].T.copy(),
            sol=None,
            t_events=None,
            y_events=None,
            nfev=nfev,
            njev=njev,
            nlu=nlu,
            status=0 if ok else -1,
            message="The solver successfully reached the end of the integration interval." if ok else str(raw.get("error_message", "native solve failed")),
            success=ok,
            method_used=str(raw.get("route", norm_method)),
            method_switches=0,
            gpu_used=bool(raw.get("gpu_used", False)),
            coupling_mode=str(raw.get("coupling_mode", cm_native)),
            max_backward_error=None,
            max_residual_wrms=None,
            false_acceptances=None,
            nvrtc_compile_ns=int(counters.get("nvrtc_compile_ns", 0)),
            derivative_calls=deriv_calls,
            dropped_events=0,
            fallback_reason=str(raw.get("gate_decision", "")) if not bool(raw.get("gpu_used", False)) else "",
        )

    # Reject non-default module_flags on non-case_id routes fail-closed (no silent ignore).
    if module_flags is not None:
        raise ValueError(
            "module_flags is only supported in built-in case_id mode; omit module_flags for fun/rhs_expr/LAWSON routes"
        )

    # Validate y0 for all non-case_id paths.
    if y0 is None:
        raise ValueError("y0 is required unless case_id is provided")
    y0_arr = np.ascontiguousarray(y0, dtype=np.float64)
    if y0_arr.ndim != 1 or y0_arr.size == 0 or not np.all(np.isfinite(y0_arr)):
        raise ValueError("y0 must be a non-empty finite 1D float64 array")
    dim = int(y0_arr.size)
    atol_scalar, atol_vec = _normalize_atol(atol, dim)

    # =========================================================================
    # Path 2: Pure AST / NVRTC rhs_expr solve (zero Python callbacks, GIL released)
    # =========================================================================
    if rhs_expr is not None:
        if fun is not None:
            raise ValueError("pass either fun or rhs_expr, not both")
        if event_specs:
            raise ValueError("events are not supported directly in rhs_expr mode")
        if atol_vec is not None:
            raise ValueError("vector atol is not supported in rhs_expr mode")
        if has_provided_deriv:
            raise ValueError("derivative callbacks are not supported in rhs_expr mode")
        expr_list = _normalize_rhs_expr(rhs_expr)
        mode, boundary, nx, ny = _normalize_stencil(stencil)
        params_arr = (
            np.empty(0, dtype=np.float64)
            if params is None
            else np.ascontiguousarray(params, dtype=np.float64)
        )
        if params_arr.ndim != 1 or not np.all(np.isfinite(params_arr)):
            raise ValueError("params must be a finite 1D float64 array")

        # Fail-closed strict validation BEFORE any GPU/NVRTC call.
        _native_core.validate_rhs_expr(
            expressions=expr_list,
            domain_mode=mode,
            lap1d_boundary=boundary,
            num_params=int(params_arr.size),
            grid_nx=nx,
            grid_ny=ny,
            y_len=dim,
        )

        # Build strictly increasing schedule covering [t0, t_end] with n_outputs >= 2.
        if t_eval_arr is None:
            sched = np.linspace(t0, t_end, 101, dtype=np.float64)
            keep_mask = None
        else:
            pts: list[float] = [t0]
            for v in t_eval_arr:
                vf = float(v)
                if vf > pts[-1]:
                    pts.append(vf)
            if t_end > pts[-1]:
                pts.append(t_end)
            sched = np.asarray(pts, dtype=np.float64)
            keep_mask = np.searchsorted(sched, t_eval_arr)

        if norm_method == "LAWSON":
            raise ValueError("method='LAWSON' is not supported with rhs_expr")
        if policy == "forbidden" and norm_method in ("RODAS5P", "BDF", "JFNK"):
            raise ValueError(f"method={norm_method!r} requires derivative permission (forbidden under FUNCTION_ONLY)")

        raw_expr = _native_core.solve_rhs_expr(
            expressions=expr_list,
            t_span=(t0, t_end),
            y0=y0_arr,
            params=params_arr,
            domain_mode=mode,
            lap1d_boundary=boundary,
            grid_nx=nx,
            grid_ny=ny,
            t_schedule=sched,
            method=norm_method,
            gpu=norm_gpu,
            dense_output=bool(dense_output),
            derivative_policy=policy,
            rtol=rtol_f,
            atol=atol_scalar,
            max_steps=int(max_steps),
            initial_step=init_step_f,
            max_step=min(max_step_f, 1.0e30),
            nvrtc_lib_path=nvrtc_lib_path,
            cache_dir=cache_dir,
            is_autonomous=bool(is_autonomous),
        )
        if not raw_expr["success"] and norm_gpu == "on":
            raise RuntimeError(raw_expr.get("error_message") or "NVRTC GPU solve failed")

        t_full = raw_expr["t"]
        y_full = raw_expr["y"]  # shape (n_outputs, dim)
        if keep_mask is not None and raw_expr["success"]:
            t_out = t_full[keep_mask]
            y_out = y_full[keep_mask].T.copy()
        else:
            t_out = t_full
            y_out = y_full.T.copy() if y_full.ndim == 2 else np.empty((dim, 0), dtype=np.float64)

        counters = raw_expr.get("counters", {})
        nfev, njev, nlu, deriv_calls = _derive_counts(counters)
        ok = bool(raw_expr["success"])
        sol = _dense_from_native_dict(raw_expr, completed=ok) if dense_output else None
        gpu_used = bool(raw_expr.get("gpu_used", False))
        return OdeResult(
            t=t_out,
            y=y_out,
            sol=sol,
            t_events=None,
            y_events=None,
            nfev=nfev,
            njev=njev,
            nlu=nlu,
            status=0 if ok else -1,
            message="The solver successfully reached the end of the integration interval." if ok else str(raw_expr.get("error_message", "rhs_expr solve failed")),
            success=ok,
            method_used=str(raw_expr.get("method_used", norm_method)),
            method_switches=int(raw_expr.get("method_switches", 0)),
            gpu_used=gpu_used,
            coupling_mode="nvrtc_gpu_single_launch" if gpu_used else "ast_cpu_gil_released",
            max_backward_error=None,
            max_residual_wrms=float(raw_expr["max_residual_wrms"]) if norm_method == "JFNK" else None,
            false_acceptances=None,
            nvrtc_compile_ns=int(raw_expr.get("nvrtc_compile_ns", 0)),
            derivative_calls=deriv_calls,
            dropped_events=0,
            fallback_reason=str(raw_expr.get("fallback_reason", "")),
        )

    # =========================================================================
    # Path 3: LAWSON damped-rotation carrier (pure native GIL-released if no residual)
    # =========================================================================
    if norm_method == "LAWSON":
        if norm_gpu == "on":
            raise ValueError("gpu='on' is not supported for method='LAWSON' (CPU-only route)")
        if lawson_blocks is None:
            raise ValueError("method='LAWSON' requires lawson_blocks of shape (n_blocks, 2)")
        blocks_arr = np.ascontiguousarray(lawson_blocks, dtype=np.float64)
        if blocks_arr.ndim != 2 or blocks_arr.shape[1] != 2 or blocks_arr.shape[0] * 2 != dim:
            raise ValueError("lawson_blocks must have shape (dim // 2, 2) with even dim")
        if event_specs:
            raise ValueError("events are not yet supported with method='LAWSON'")
        if atol_vec is not None:
            raise ValueError("vector atol is not supported in LAWSON mode")
        if has_provided_deriv:
            raise ValueError("derivative callbacks are not supported in LAWSON mode")
        if fun is not None and lawson_residual is not None:
            full_rhs = fun
            res_rhs = lawson_residual
            subtract_gen = False
        elif lawson_residual is not None:
            full_rhs = None
            res_rhs = lawson_residual
            subtract_gen = False
        elif fun is not None:
            full_rhs = None
            res_rhs = fun
            subtract_gen = True
        else:
            full_rhs = None
            res_rhs = None
            subtract_gen = False

        if dense_output and res_rhs is not None:
            raise ValueError(
                "dense_output=True is only supported for pure linear LAWSON (no nonlinear residual)"
            )

        raw_law = _native_core.solve_lawson(
            blocks=blocks_arr,
            t_span=(t0, t_end),
            y0=y0_arr,
            t_eval=t_eval_arr,
            residual_rhs=res_rhs,
            full_rhs=full_rhs,
            rtol=rtol_f,
            atol=atol_scalar,
            max_steps=int(max_steps),
            initial_step=init_step_f,
            max_step=max_step_f,
            subtract_generator=subtract_gen,
        )
        counters = raw_law.get("counters", {})
        nfev, njev, nlu, deriv_calls = _derive_counts(counters)
        ok = bool(raw_law["success"])
        sol = None
        if dense_output and ok and res_rhs is None:
            sol = MosaicDenseOutput(
                t_starts=np.array([t0], dtype=np.float64),
                t_ends=np.array([t_end], dtype=np.float64),
                lawson_t0=t0,
                lawson_y0=y0_arr,
                lawson_blocks=blocks_arr,
                completed=True,
            )
        return OdeResult(
            t=raw_law["t"],
            y=raw_law["y"].T.copy(),
            sol=sol,
            t_events=None,
            y_events=None,
            nfev=nfev,
            njev=njev,
            nlu=nlu,
            status=0 if ok else -1,
            message="The solver successfully reached the end of the integration interval." if ok else "LAWSON integration failed",
            success=ok,
            method_used="LAWSON",
            method_switches=0,
            gpu_used=False,
            coupling_mode="native_lawson_gil_released" if res_rhs is None else "lawson_callback_gil_held",
            max_backward_error=None,
            max_residual_wrms=None,
            false_acceptances=None,
            nvrtc_compile_ns=0,
            derivative_calls=deriv_calls,
            dropped_events=0,
            fallback_reason="",
        )

    # =========================================================================
    # Path 4: Python callable ODE solve (GIL strictly held for callbacks)
    # =========================================================================
    if fun is None or not callable(fun):
        raise ValueError("fun must be callable (or provide rhs_expr / case_id / lawson_blocks)")
    if jac is not None and not callable(jac):
        raise TypeError("jac must be callable or None")
    if jvp is not None and not callable(jvp):
        raise TypeError("jvp must be callable or None")
    if time_derivative is not None and not callable(time_derivative):
        raise TypeError("time_derivative must be callable or None")
    banded_norm = _normalize_jac_banded(jac_banded, dim)

    if policy == "forbidden" and has_provided_deriv:
        raise ValueError("derivatives passed while derivative_policy='FUNCTION_ONLY'")
    if policy == "forbidden" and norm_method in ("RODAS5P", "BDF", "JFNK"):
        raise ValueError(f"method={norm_method!r} requires derivative permission (forbidden under FUNCTION_ONLY)")

    if norm_gpu == "on":
        raise ValueError(
            "gpu='on' is not supported for Python callable ODE routes "
            "(use rhs_expr or built-in case_id with a GPU-enabled configuration)"
        )
    if norm_method == "JFNK":
        if time_derivative is not None:
            raise ValueError("time_derivative is not supported with method='JFNK'")
        return _solve_jfnk_python(
            fun,
            t0,
            t_end,
            y0_arr,
            t_eval=t_eval_arr,
            dense_output=bool(dense_output),
            event_specs=event_specs,
            rtol=rtol_f,
            atol_scalar=atol_scalar,
            atol_vec=atol_vec,
            jac=jac,
            jac_banded=banded_norm,
            jvp=jvp,
            policy=policy,
            max_steps=int(max_steps),
            initial_step=init_step_f,
            max_step=max_step_f,
        )
    if jvp is not None:
        raise ValueError(f"jvp is only supported with method='JFNK' in solve_ivp (not {norm_method!r})")

    raw_poly = _native_core.solve_poly_session(
        method=norm_method,
        rhs=fun,
        t_span=(t0, t_end),
        y0=y0_arr,
        t_eval=t_eval_arr,
        dense_output=bool(dense_output),
        events=event_specs if event_specs else None,
        rtol=rtol_f,
        atol=atol_vec if atol_vec is not None else atol_scalar,
        jac=jac,
        jac_banded=banded_norm,
        jvp=jvp,
        time_derivative=time_derivative,
        is_autonomous=bool(is_autonomous),
        derivative_policy=policy,
        max_steps=int(max_steps),
        initial_step=init_step_f,
        max_step=max_step_f,
        enforce_nonnegativity=bool(enforce_nonnegativity),
        nonneg_tol=float(nonneg_tol),
        prefer_bdf_for_stiff=bool(prefer_bdf_for_stiff),
        max_dense_dim=max(256, dim) if (norm_method in ("RODAS5P", "BDF") or jac is not None or banded_norm is not None) else 256,
    )
    counters = raw_poly.get("counters", {})
    nfev, njev, nlu, deriv_calls = _derive_counts(counters)
    ok = bool(raw_poly["success"])
    term_hit = bool(raw_poly.get("terminal_event", False))
    status = 1 if (ok and term_hit) else (0 if ok else -1)
    if status == 1:
        msg = "A termination event occurred."
    elif status == 0:
        msg = "The solver successfully reached the end of the integration interval."
    else:
        default_msg = f"integration failed with native status {raw_poly['status']}"
        if raw_poly["status"] == 5 and not is_autonomous and time_derivative is None and policy == "provided_only":
            default_msg = (
                "native status 5 (MOSAIC_PERMISSION_DENIED): implicit method under PROVIDED_ONLY "
                "requires time_derivative for non-autonomous ODEs (pass is_autonomous=True, "
                "time_derivative=..., or derivative_policy='ALLOW_FD')"
            )
        elif raw_poly["status"] == 2 and event_specs:
            default_msg = "native status 2 (MOSAIC_NUMERICAL_FAILURE): integration or event time-resolution failure"
        msg = str(raw_poly.get("error_message", default_msg))
    sol = _dense_from_native_dict(raw_poly, completed=ok) if (dense_output and ok) else None
    t_events_out = raw_poly.get("t_events") if event_specs else None
    y_events_out = raw_poly.get("y_events") if event_specs else None

    return OdeResult(
        t=raw_poly["t"],
        y=raw_poly["y"].T.copy(),
        sol=sol,
        t_events=t_events_out,
        y_events=y_events_out,
        nfev=nfev,
        njev=njev,
        nlu=nlu,
        status=status,
        message=msg,
        success=ok,
        method_used=str(raw_poly.get("method_used", norm_method)),
        method_switches=int(raw_poly.get("method_switches", 0)),
        gpu_used=False,
        coupling_mode="python_callback_poly_gil_held",
        max_backward_error=None,
        max_residual_wrms=None,
        false_acceptances=None,
        nvrtc_compile_ns=0,
        derivative_calls=deriv_calls,
        dropped_events=int(raw_poly.get("dropped_events", 0)),
        fallback_reason="",
    )


__all__ = ["MosaicDenseOutput", "OdeResult", "SUPPORTED_METHODS", "solve_ivp"]
