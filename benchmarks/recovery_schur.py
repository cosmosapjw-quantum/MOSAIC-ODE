"""CPU reference for an exact separator solve on the original FP64 W.

One object belongs to one frozen (h, J) attempt. This is neither a parallel
implementation nor a policy. The lower and upper scalar bandwidths are 2 in
W and up to 3 in the block-tridiagonal interface. No dense whole matrix.
"""
import math
import operator

import numpy as np
from scipy.linalg.lapack import dgbcon, dgbtrf, dgbtrs


def _array(x):
    a = np.asarray(x)
    if a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError("finite real entries required")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("outside FP64")
    return a


def _vector(b, n):
    v = _array(b)
    if v.shape != (n,):
        raise ValueError("expected one original-space vector")
    return v


def _band(ab):
    a = _array(ab)
    if a.ndim != 2 or a.shape[0] != 5 or not a.shape[1] or a.shape[1] % 2:
        raise ValueError("expected a (5, 2*n) band")
    # Input and extracted sub-bands may carry ignored LAPACK padding.
    a = a.copy()
    for k in (1, 2):
        a[2-k, :k] = 0
        a[2+k, -k:] = 0
    return a


def _diagonals(a):
    w, n = a.shape[0] // 2, a.shape[1]
    for k in range(-min(w, n-1), min(w, n-1)+1):
        j = slice(max(0, -k), n-max(0, k))
        yield slice(max(0, k), n-max(0, -k)), j, a[w+k, j]


def _norm(a):
    rows = np.zeros(a.shape[1])
    for i, _, col in _diagonals(a):
        rows[i] += np.abs(col)
    return rows.max()


def _exponent(a):
    return math.frexp(np.max(np.abs(a)))[1]


def _eta(a, b, x):
    # Scale W, x, b separately by powers of two before multiplying.
    # Avoid false acceptance from an overflowing ||W||*||x|| + ||b||.
    if not np.any(x):
        return 1. if np.any(b) else 0.
    if not np.any(a):
        return 1. if np.any(b) else math.inf
    wa, wx = _exponent(a), _exponent(x)
    joint = wa + wx
    scale = max(joint, _exponent(b)) if np.any(b) else joint
    with np.errstate(under='ignore'):
        mat, sol = np.ldexp(a, -wa), np.ldexp(x, -wx)
        res = np.ldexp(b, -scale)
        den = np.max(np.abs(res)) + math.ldexp(_norm(mat)*np.max(np.abs(sol)), joint-scale)
        for i, j, col in _diagonals(mat):
            res[i] -= np.ldexp(col * sol[j], joint-scale)
        return float(np.max(np.abs(res)) / den) if den > 0 else math.inf


def backward_error(ab, b, x):
    """Normwise infinity backward error. Both vectors are in original order."""
    a = _band(ab)
    return _eta(a, _vector(b, a.shape[1]), _vector(x, a.shape[1]))


class _LU:
    def __init__(self, band, reference=None):
        w = self.width = band.shape[0] // 2
        tmp = np.zeros((3*w+1, band.shape[1]), order='F')
        tmp[w:] = band
        self.lu, self.piv, info = dgbtrf(tmp, w, w, overwrite_ab=1)
        if info or not np.isfinite(self.lu).all():
            raise np.linalg.LinAlgError("unusable pivoted band LU")
        size = _norm(band)
        rc, info = dgbcon(w, w, self.lu, self.piv, size, norm='I')
        eps = np.finfo(float).eps
        # Reject a split if the estimated relative amplification (including
        # cancellation vs the unsplit scale) threatens half the FP64 digits.
        # This heuristic is not a condition certificate. Always check W x.
        if (info or not math.isfinite(rc) or rc <= eps or
                (reference is not None and rc * min(size, reference) <= math.sqrt(eps)*reference)):
            raise np.linalg.LinAlgError("unsafe band conditioning")

    def solve(self, rhs):
        rhs = rhs[:, None] if rhs.ndim == 1 else rhs
        x, info = dgbtrs(self.lu, self.width, self.width, rhs, self.piv)
        if info or not np.isfinite(x).all():
            raise np.linalg.LinAlgError("nonfinite band solve")
        return x


def _entries(a, rows, cols):
    d = rows - cols
    return np.where(abs(d) <= 2, a[np.clip(2+d, 0, 4), cols], 0.)


class Schur:
    """Retain sorted unique zero-based two-component blocks in cuts.

    Singular/unsafe partitions retry with a whole partial-pivoted band LU.
    The fallback flag is sticky across all subsequent RHS of this attempt.
    A failed whole solve raises LinAlgError and must never count as accepted.
    """
    def __init__(self, ab, cuts):
        self._a = _band(ab)
        n = self._a.shape[1] // 2
        idx = []
        for c in cuts:
            if isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)):
                raise ValueError("separator must be an integer")
            c = operator.index(c)
            if c < 0 or c >= n or (idx and c <= idx[-1]):
                raise ValueError("separators must be strictly increasing in range")
            idx.append(c)
        self._gamma = np.array([j for c in idx for j in (2*c, 2*c+1)], dtype=np.intp)
        self._parts = []
        self._whole = None
        self.max_eta = 0.
        self.fallback = False
        if not idx:
            self._whole = _LU(self._a)
            return
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                self._split(n, idx)
        except (FloatingPointError, np.linalg.LinAlgError):
            self._recover()

    def _recover(self):
        self.fallback = True
        self._parts.clear()
        self._whole = _LU(self._a)

    def _split(self, n, idx):
        a, gamma = self._a, self._gamma
        reference = _norm(a)
        s = np.zeros((7, len(gamma)))
        # K includes direct couplings between consecutive retained cells.
        for i, j, diag in _diagonals(s):
            diag[:] = _entries(a, gamma[i], gamma[j])
        for p, (left, right) in enumerate(zip([-1]+idx, idx+[n])):
            lo, hi = 2*(left+1), 2*right
            if lo == hi:
                continue
            lu = _LU(_band(a[:, lo:hi]), reference)
            # Only the first/last cell touches the separator. Do not
            # duplicate the rows if the gap consists of a single cell.
            edge = np.unique([0, 1, hi-lo-2, hi-lo-1])
            interface = slice(max(0, 2*p-2), min(2*p+2, len(gamma)))
            near = gamma[interface]
            e = np.zeros((hi-lo, len(near)))
            e[edge] = _entries(a, lo+edge[:, None], near)
            f = _entries(a, near[:, None], lo+edge)
            t = lu.solve(e)
            g = np.arange(interface.start, interface.stop)
            s[3+g[:, None]-g, g] -= f @ t[edge]
            self._parts.append((slice(lo, hi), lu, interface, edge, f, t))
        self._condensed = _LU(s, reference)

    def _solve(self, b):
        if self._whole is not None:
            return self._whole.solve(b)[:, 0]
        g = b[self._gamma]
        x = np.empty_like(b)
        for part, lu, interface, edge, f, _ in self._parts:
            x[part] = lu.solve(b[part])[:, 0]
            g[interface] -= f @ x[part][edge]
        v = self._condensed.solve(g)[:, 0]
        x[self._gamma] = v
        for part, _, interface, _, _, t in self._parts:
            x[part] -= t @ v[interface]
        return x

    def solve(self, b):
        b = _vector(b, self._a.shape[1])
        while True:
            try:
                with np.errstate(over='raise', invalid='raise', divide='raise'):
                    x = self._solve(b)
                    if not np.isfinite(x).all():
                        raise np.linalg.LinAlgError("nonfinite solution")
                    eta = _eta(self._a, b, x)
                    if not eta <= 1.e-11:
                        raise np.linalg.LinAlgError("original residual rejected")
                self.max_eta = max(self.max_eta, eta)
                return x
            except (FloatingPointError, np.linalg.LinAlgError):
                if self._whole is not None:
                    raise
                self._recover()
