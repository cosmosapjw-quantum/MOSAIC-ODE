"""Independently expand the two calibration grids and check every dense sample."""
import numpy as np

from benchmarks.step_oracle import _DOPRI5_E, _TSIT5_E

# Quartic continuous extensions from the registered RK methods.
_D = {
    "DOPRI5": [-12715105075/11282082432, 0., 87487479700/32700410799,
               -10690763975/1880347072, 701980252875/199316789632,
               -1453857185/822651844, 69997945/29380423],
    "TSIT5": [-.9094322442332105, .1675905547539352, 1.8545989824582099,
              -4.869163534275712, .38023592987152477, 2.098977270253027, 1.2771930411722257],
}


def lift_index(cid):
    """Enumerate generators from representatives, independently of C++ radius IDs."""
    n, s = {2: (16, 2), 3: (32, 1)}[cid]
    out = np.full((n, n, s), -1, dtype=int)
    r = 0
    for a in range(n//2 + int(s == 1)):
        for b in range(a+1):
            i, j = (a, b) if s == 2 else (n//2-1+a, n//2-1+b)
            for x in (i, (n-3+s-i) % n):
                for y in (j, (n-3+s-j) % n):
                    for k in range(s):
                        out[x, y, k] = out[y, x, k] = r+k
            r += s
    if out.min() < 0 or np.unique(out).size != r:
        raise ValueError("orbit partition")
    return out.ravel()


def lift_and_check(path, cell, dof, count, trajectory, times):
    n, cid = cell["dim"], cell["cal_case"]
    if cid not in (2, 3) or n != {2: 512, 3: 1024}[cid] or dof not in (0, {2: 72, 3: 153}[cid]):
        raise ValueError("calibration shape")
    method = cell["route"].split("_")[0]
    d = np.array(_D[method])
    e = _DOPRI5_E if method == "DOPRI5" else _TSIT5_E
    width = dof or n
    size = count*(10+9*width)
    if path.stat().st_size != 8*size or count <= 0:
        raise ValueError("stage log length")
    data = np.fromfile(path, dtype=np.float64).reshape(count, -1)
    header, payload = data[:, :10], data[:, 10:].reshape(count, 9, width)
    if not (np.isfinite(data).all() and np.all(header[:, 0] == 6.25)
            and np.array_equal(header[:, 1], np.arange(count))
            and np.all(header[:, 2] == width)
            and np.all(header[:, 3] == (1 if method == "DOPRI5" else 2))
            and np.all(header[:, 7] == cell["rtol"]) and np.all(header[:, 8] == cell["atol"])):
        raise ValueError("stage log integrity")
    if dof:
        payload = np.take(payload, lift_index(cid), axis=2)
    rows = []
    out = 0
    for k, (meta, v) in enumerate(zip(header, payload, strict=True)):
        left, right, h, rt, at, wrms = meta[4:]
        y0, y1, stages = v[0], v[1], v[2:]
        if h <= 0 or right <= left:
            raise ValueError("nonpositive step")
        scale = at + rt * np.maximum(np.abs(y0), np.abs(y1))
        delta = np.zeros(n)
        magnitude = np.zeros(n)
        for coeff, stage in zip(e, stages, strict=True):
            term = coeff * stage
            delta += term
            magnitude += np.abs(term)
        reconstructed = np.sqrt(np.mean((h * delta / scale)**2))
        # The two seven-term dot products may differ by FMA contraction.
        # Propagate both rounding errors through the RMS triangle inequality.
        eps = np.finfo(float).eps
        bound = 2 * (2*len(e)+2) * eps * np.sqrt(np.mean((h*magnitude/scale)**2))
        bound += (n+4)*eps*max(wrms, reconstructed)
        if not (np.isfinite(bound) and 0 <= wrms <= 1 and 0 <= reconstructed <= 1
                and abs(wrms - reconstructed) <= bound):
            raise ValueError("stage WRMS mismatch")
        rows.append(dict(step_id=k, dim=n, method=method, order=5, t0=left, t1=right,
                         h=h, rtol=rt, atol=at, wrms_reported=wrms, y0=y0, y1=y1,
                         stages=stages.ravel()))
        # Check the same chart in expanded coordinates, using Horner form.
        while out < len(times) and times[out] <= right:
            if times[out] < left:
                raise ValueError("gap")
            q = (times[out]-left) / h
            a = y1-y0
            b = h*stages[0]-a
            c = a-h*stages[6]-b
            z = h*(d @ stages)
            value = y0 + q*(a + (1-q)*(b + q*(c + (1-q)*z)))
            if not np.allclose(value, trajectory[out], rtol=1e-12, atol=1e-13):
                raise ValueError("dense output mismatch")
            out += 1
    if out != 101:
        raise ValueError("incomplete dense output")
    return rows
