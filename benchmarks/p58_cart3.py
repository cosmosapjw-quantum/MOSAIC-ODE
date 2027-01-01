"""3D periodic diffusion and four compartment tests. No fitted atomic rates."""
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply
from scipy.stats import poisson

TIMES = np.linspace(0, 1, 101)
# Unit-free manufactured rates, source column -> destination row.
# WU shell fractions only are rounded inputs, renormalized on purpose.
SHELL = np.array([.694419, .130992, .174590])
MODELS = {
    "REI": ([1, 0, 0], [(0, 1, 4.), (0, 2, 1.)]),
    "CR": ([1, .5, 0], [(0, 1, 2.), (1, 2, 3.)]),
    "HE": ([.5, .25, 0], [(0, 2, 1.), (0, 1, 2.), (1, 2, 4.)]),
    "HH": ([1, 0, 0, 0], [(0, j+1, 2*w) for j, w in enumerate(SHELL/SHELL.sum())]),
}


def peak(x):
    return float(np.max(np.abs(x)))


def grid(n=16):
    if not isinstance(n, int) or n < 3:
        raise ValueError("integer side >= 3")
    i = np.arange(n**3).reshape((n,)*3)
    x, y, z = np.indices(i.shape)*((2*np.pi)/n)
    u = 1 + .25*np.cos(x)*np.sin(y)*np.cos(z)
    q = sparse.csr_matrix((i.size, i.size))
    for axis, (a, b, c) in enumerate(((x, y, z), (y, z, x), (z, x, y))):
        w = (1 + .25*np.cos(a+np.pi/n)*np.sin(b)*np.cos(c))*n*n/(8*2**axis)
        edge = sparse.csr_matrix((w.ravel(), (i.ravel(), np.roll(i, -1, axis).ravel())),
                                 shape=q.shape)
        q += edge + edge.T
    return (q - sparse.diags(np.asarray(q.sum(axis=1)).ravel())).tocsr(), u.ravel()


def network(key):
    rates, links = MODELS[key]
    k = np.zeros((len(rates),)*2)
    for source, dest, w in links:
        k[dest, source] += w
        k[source, source] -= w
    return k, np.array(rates, dtype=float)


def orbit(q, u, degree):
    """Columns P^j u, P stochastic. Q is the fixed symmetric FV generator."""
    r = float(-q.diagonal().min())
    p = sparse.eye(len(u), format="csr") + q/r
    values = np.empty((degree+1, len(u)))
    values[0] = u
    for j in range(degree):
        values[j+1] = p @ values[j]
    return r, values


def weights(r, k, d, tol=1e-13):
    k, d = np.asarray(k), np.asarray(d)
    if (d.ndim != 1 or not len(d) or k.shape != (len(d), len(d))
            or not np.isrealobj(k) or not np.isrealobj(d)):
        raise ValueError("one mobility for every transition state")
    k, d = k.astype(float), d.astype(float)
    if (not np.isfinite(k).all() or not np.isfinite(d).all() or np.any(d < 0)
            or np.min(k-np.diag(k.diagonal())) < 0 or np.any(k.diagonal() > 0)
            or np.any(abs(k.sum(0)) > 8*np.finfo(float).eps*abs(k).sum(0))
            or not np.isfinite(r) or r <= 0 or not 0 < tol < 1):
        raise ValueError("requires a conservative transition matrix and nonnegative rates")
    lam = float(max(r*d-k.diagonal()))
    if lam == 0:
        raise ValueError("stationary model")
    m = int(poisson.isf(tol, lam))
    while poisson.sf(m, lam) > tol:
        m += 1
    a = r*d/lam
    b = np.eye(len(d)) + k/lam - np.diag(a)
    # Each power m of the joint Markov matrix is a polynomial of degree m in P.
    coef = np.zeros((m+1, len(d), m+1))
    coef[0, 0, 0] = 1.
    for j in range(m):
        coef[j+1, :, :j+1] = b @ coef[j, :, :j+1]
        coef[j+1, :, 1:j+2] += a[:, None]*coef[j, :, :j+1]
    pmf = poisson.pmf(np.arange(m+1), lam*TIMES[:, None])
    w = (pmf @ coef.reshape(m+1, -1)).reshape(len(TIMES), len(d), m+1)
    return w, float(poisson.sf(m, lam))


def study(n=16):
    q, u = grid(n)
    r = float(-q.diagonal().min())
    cases = {"3D": (np.zeros((1, 1)), np.ones(1))}
    cases.update({key: network(key) for key in MODELS})
    channels = {key: weights(r, k, d) for key, (k, d) in cases.items()}
    degree = max(w.shape[-1]-1 for w, _ in channels.values())
    _, rows = orbit(q, u, degree)
    # A span{1,u} projection can fit t=0 exactly, but not the derivative.
    v = u-u.mean()
    slope = q @ u
    leakage = peak(slope - v*(v @ slope)/(v @ v))
    out = dict(side=n, snapshots=len(TIMES), numpy=np.__version__, scipy=scipy.__version__,
               max_exit=r, closure_defect=leakage, nnz=q.nnz, column_defect=peak(q.sum(0)))
    uncoupled = expm_multiply(q, u, start=0, stop=1, num=len(TIMES))
    for key, (k, d) in cases.items():
        w, tail = channels[key]
        size = w.shape[-1]
        approx = w @ rows[:size]
        if key == "3D":
            ref = uncoupled[:, None, :]
        else:
            joint = sparse.kron(sparse.diags(d), q) + sparse.kron(k, sparse.eye(len(u)))
            initial = np.zeros((len(k), len(u)))
            initial[0] = u
            ref = expm_multiply(joint.tocsr(), initial.ravel(), start=0, stop=1,
                                num=len(TIMES)).reshape(approx.shape)
        exact_mean = np.array([expm(t*k)[:, 0] for t in TIMES])*u.mean()
        means = approx.mean(axis=2)
        # Wrong model: all species inherit the mobility of the incident population.
        wrong = exact_mean[:, :, None] * expm_multiply(
            q*d[0], u, start=0, stop=1, num=len(TIMES))[:, None, :]/u.mean()
        out[key] = dict(degree=size-1, variables=int(len(k)*len(u)), error=peak(approx-ref),
                        truncation_bound=peak(u)*tail, min_value=float(approx.min()),
                        mass_defect=peak(means.sum(1)-u.mean()), mean_error=peak(means-exact_mean),
                        equal_mobility_error=peak(wrong-ref), final=means[-1].tolist(),
                        coefficient_min=float(w.min()),
                        commutator=peak(k*(d[None, :]-d[:, None])))
    return out


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(study(), indent=2, allow_nan=False)+"\n")
