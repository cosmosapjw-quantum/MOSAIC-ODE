"""Periodic 2D face transport, Bianchi directional clocks and observation controls."""
import json
import sys
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import expm_multiply


def peak(a):
    return float(np.max(np.abs(a)))


def faces(n):
    x, y = np.indices((n, n))*(2*np.pi/n)
    return ((1+np.cos(x+np.pi/n)*np.sin(y)/4)*(n*n/8),
            (1+np.sin(x)*np.cos(y+np.pi/n)/4)*(n*n/16))


def direct(v, fx, fy):
    a = v.reshape(fx.shape)
    out = np.zeros_like(a, dtype=float)
    for axis, rate in enumerate((fx, fy)):
        j = rate*(np.roll(a, -1, axis)-a)
        out += j-np.roll(j, 1, axis)
    return out.ravel()


def system(n):
    x, y = np.indices((n, n))*(2*np.pi/n)
    u = 1+np.cos(x)*np.sin(y)/4
    idx = np.arange(n*n).reshape(n, n)
    parts = []
    for axis, rate in enumerate(faces(n)):
        a = sparse.csr_matrix((rate.ravel(), (idx.ravel(), np.roll(
            idx, -1, axis).ravel())), shape=(n*n, n*n))
        a = a+a.T
        parts.append(a-sparse.diags(a @ np.ones(n*n)))
    return u.ravel(), *parts


def maps(ids):
    labels = np.unique(ids.ravel(), return_inverse=True)[1].ravel()
    p = sparse.csr_matrix((np.ones(ids.size), (np.arange(ids.size), labels)))
    return p, sparse.diags(1./np.bincount(labels)) @ p.T


def orbit(n):
    if n < 4 or n % 4:
        raise ValueError("require positive multiple of four")
    i, j = np.indices((n, n))
    k = n//2
    return maps(np.minimum.reduce([n*i+j, n*((i+k)%n)+(j+k)%n,
                                   n*((-i)%n)+(k-j)%n, n*((k-i)%n)+(-j)%n]))


def compress(u, generators, p, r):
    """Gate for the analytic orbit only. Never apply to arbitrary proposed maps."""
    z = r @ u
    eps = np.finfo(float).eps
    if not np.isfinite(z).all() or peak(u-p @ z) > 16*eps*peak(u):
        raise ValueError("initial condition breaks the orbit")
    reduced = []
    for a in generators:
        b = r @ a @ p
        d = a @ p-p @ b
        if not np.isfinite(a.data).all() or abs(d).sum(axis=1).max() > 32*eps*peak(a.data):
            raise ValueError("operator breaks the orbit")
        reduced.append(b)
    return z, reduced


def history(a, u, stop=1., count=100):
    return expm_multiply(a, u, start=0., stop=stop, num=count+1)


def cart(n):
    u, x, y = system(n)
    p, r = orbit(n)
    a = x+y
    z, (b,) = compress(u, [a], p, r)
    h = history(a, u)
    v = history(b, z)
    w = v @ p.T
    # Isolated initial Fourier mode and the constant are not closed here.
    mode = u-1
    f = a @ mode
    leak = f-mode*((mode @ f)/(mode @ mode))
    # Diagnostic using the exact-generator contraction inequality. FP64 row
    # sums and numerical exponentials do not give a certified enclosure.
    d = a @ p-p @ b
    return dict(n=n, quotient=len(z), nnz=[a.nnz, b.nnz],
                face_error=peak(a @ u-direct(u, *faces(n))),
                modal_leakage=peak(leak), lift_error=peak(w-h),
                defect_estimate=float(peak(u-p @ z)+abs(d).sum(axis=1).max()*peak(z)),
                min_output=float(w.min()), mass_drift=peak(w.mean(axis=1)-u.mean()),
                variance_growth=float(np.diff(w.var(axis=1)).max()),
                terminal_range=[float(h[-1].min()), float(h[-1].max())])


def bianchi(n):
    u, x, y = system(n)
    p, r = orbit(n)
    a, b = 1.5*x+0.5*y, 0.5*x+1.5*y
    z, (c, d) = compress(u, [a, b], p, r)

    def two(v, f, g):
        h = history(f, v, .5, 50)
        return np.vstack((h, history(g, h[-1], .5, 50)[1:]))

    h = two(u, a, b)
    w = two(z, c, d) @ p.T
    rev = two(z, d, c) @ p.T
    avg = expm_multiply((a+b)*.5, u)
    t = np.linspace(0, 1, 101)
    volume = (1+t)**3
    proper = w/volume[:, None]
    # Independent proper-density equation. Restart at the rate jump.
    q = u.copy()
    err = 0.
    for j, g in enumerate((a, b)):
        off = 50*j
        sample = t[off:off+51]
        sol = solve_ivp(lambda s, f: g @ f-3*f/(1+s), (sample[0], sample[-1]),
                        q, method="DOP853", t_eval=sample, max_step=1./max(-g.diagonal()),
                        rtol=1e-12, atol=1e-14)
        if not sol.success or not np.isfinite(sol.y).all():
            raise RuntimeError(sol.message)
        q = sol.y[:, -1]
        err = max(err, peak(sol.y.T-proper[off:off+51]))
    return dict(n=n, proper_dop853=err, lift_error=peak(h-w), commutator=peak(a @ (b @ u)-b @ (a @ u)),
                reverse_order_gap=peak(w[-1]-rev[-1]), average_error=peak(h[-1]-avg),
                proper_inventory_drift=peak(proper.mean(axis=1)*volume-u.mean()),
                final_proper_mean=float(proper[-1].mean()), min_proper=float(proper.min()))


def obstruction(n):
    u, x, y = system(n)
    a = x+y
    p, r = orbit(n)
    z, (b,) = compress(u, [a], p, r)
    v = history(b, z)
    mass = np.asarray(p.sum(axis=0)).ravel()
    # Coarsen to 2x2 cells. Adjacent pulses agree after observation at t=0 only.
    i, j = np.indices((n, n))
    _, q = maps((i//2)*(n//2)+j//2)
    delta = np.zeros(n*n)
    delta[:2] = [1., -1.]
    dt = 1./n**2
    after = expm_multiply(a*dt, delta)
    impulse = np.zeros(n*n)
    impulse[0] = 1.
    return dict(n=n, same_input=peak(q @ delta), derivative_gap=peak(q @ (a @ delta)),
                output_gap=peak(q @ after),
                two_hop=float(expm_multiply(a*dt, impulse)[2]),
                naive_mean_drift=peak(v.mean(axis=1)-z.mean()),
                weighted_mean_drift=peak((v @ mass)/len(u)-u.mean()),
                left_residual=peak(b.T @ mass), right_residual=peak(b @ np.ones(len(z))))


if __name__ == "__main__":
    doc = dict(numpy=np.__version__, scipy=scipy.__version__, cart=cart(64),
               bianchi=bianchi(32), observation=obstruction(32))
    Path(sys.argv[1]).write_text(json.dumps(doc, allow_nan=False, indent=2)+"\n")
