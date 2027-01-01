"""P58 shared-host geometry crossover. One IVP, 101 outputs per fresh process."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from benchmarks import p58_sphere as sphere, p58_cart2, p58_cart3
from benchmarks.p56_campaign import check, digest, save, sha, snapshot
from benchmarks.qualification import errors

ORDERS = ("AB", "BA", "BA", "AB")


def peak(a):
    return float(np.max(np.abs(a)))


def problem(name):
    if name == "cart2":
        u, x, y = p58_cart2.system(64)
        return x+y, u, 4, 0.
    if name == "cart3":
        q, u = p58_cart3.grid(16)
        return q, u, 6, 0.
    check(name == "s2", "unknown case")
    n, j = 32, 64
    mu, phi = sphere.grid(n, j)
    u = 1+(3*mu[:, None]**2-1)/8 + (1-mu[:, None]**2)*np.cos(2*phi)/8
    ids = np.arange(n*j).reshape(n, j)
    a = ids[:-1].ravel()
    b = ids[1:].ravel()
    faces = (mu[1:]+mu[:-1])/2
    dx = np.repeat(sphere.D*(1-faces**2)*(n/2)**2, j)
    dy = np.repeat(sphere.D*(j/(2*np.pi))**2/(1-mu**2), j)
    edge = sparse.csr_matrix((np.r_[dx,dy], (np.r_[a,ids.ravel()],
                              np.r_[b,np.roll(ids,-1,axis=1).ravel()])), shape=(n*j,n*j))
    q = edge+edge.T
    return q-sparse.diags(q @ np.ones(n*j)), u.ravel(), 4, sphere.K


def omission(r, norm):
    check(math.isfinite(r) and r > 0 and math.isfinite(norm) and norm >= 0, "scale")
    for m in range(2, 1025):
        bound = 4*norm*math.exp(math.hypot(r,m)-r-m*math.asinh(m/r))
        if bound <= 1e-12:
            return m, bound
    raise ValueError("degree capacity")


def encode(q, u, d, k):
    n = len(u)
    check(u.shape == (n,) and q.shape == (n,n) and np.isfinite(u).all()
          and k >= 0 and np.isfinite(k), "inputs")
    q = q.tocsr(copy=True)
    q.sum_duplicates()
    q.sort_indices()
    check(np.isfinite(q.data).all() and (q-q.T).nnz == 0, "symmetry")
    diag = q.diagonal()
    q.setdiag(0.)
    q.eliminate_zeros()
    check((q.data > 0).all() and np.diff(q.indptr).max() <= d, "face")
    idx = np.tile(np.arange(n, dtype="<i4"), (d, 1))
    rates = np.zeros((d,n), dtype="<f8")
    row = np.repeat(np.arange(n), np.diff(q.indptr))
    slots = np.arange(len(row))-q.indptr[row]
    idx[slots,row], rates[slots,row] = q.indices, q.data
    s = rates.sum(axis=0)
    r = float(s.max())
    check(peak(diag+s) <= 16*np.finfo(float).eps*r, "row sum")
    m, bound = omission(r, float(np.linalg.norm(u-u.mean())))
    packet = (struct.pack("<iiid", n,d,m,k) + u.astype("<f8").tobytes()
              + idx.tobytes() + rates.tobytes())
    return packet, dict(n=n,d=d,m=m,kappa=k,r=r,tail_bound=bound,input_sha=sha(packet))


def reference(name, q, u, k):
    h = expm_multiply(q, u, start=0,stop=1,num=101)
    if name == "s2":
        h = u.mean()+(h-u.mean())*np.exp(-k*sphere.T[:,None])
        z = sphere.angular_exp(u.reshape(32,64)).reshape(h.shape)
        check(peak(z-h) < 1e-10, "spherical reference disagreement")
        return z, peak(z-h)
    return h, None


def inspect(m, y, ref, info, outer, role):
    check(type(m["core_ns"]) is int and 0 < m["core_ns"] < outer <= 120_000_000_000
          and m["m"] == info["m"] and math.isclose(m["r"],info["r"],rel_tol=1e-13)
          and m["gpu"] == int(role == "B"), "metadata")
    check(y.shape == ref.shape and len(y) == 101 and np.isfinite(y).all(), "shape")
    drift = peak(y.mean(axis=1)-ref[0].mean())
    err = peak(y-ref)
    check(err <= 1e-8 and drift <= 1e-10 and y.min() >= 0 and
          peak(y[0]-ref[0]) < 1e-11, "accuracy")
    return dict(mass_drift=drift,linf=err,minimum=float(y.min()),errors=errors(y,ref))


def arm(path, role, packet, info, ref, folder):
    env = dict(os.environ, CUDA_DEVICE_MAX_CONNECTIONS="1")
    for var in ("CUDA_DEVICE_MAX_COPY_CONNECTIONS","CUDA_SCALE_LAUNCH_QUEUES",
                "CUDA_DISABLE_JIT","CUDA_FORCE_PRELOAD_LIBRARIES"):
        env.pop(var, None)
    cmd = [str(path.resolve())]
    with tempfile.TemporaryDirectory(dir=folder) as fresh:
        env["CUDA_CACHE_PATH"] = str(Path(fresh).resolve())
        start = time.monotonic_ns()
        p = subprocess.run(cmd,input=packet,capture_output=True,env=env,timeout=120)
        end = time.monotonic_ns()
    check(p.returncode == 0, (role,p.returncode,p.stderr[:1000]))
    m = json.loads(p.stderr)
    y = np.frombuffer(p.stdout,dtype="<f8").reshape(ref.shape)
    stats = inspect(m,y,ref,info,end-start,role)
    return dict(meta=m,start_ns=start,end_ns=end,outer_ns=end-start,
                output_sha=sha(p.stdout),role=role,**stats), y


def campaign(args):
    files = [args.cpu,args.gpu,Path(__file__),Path(sphere.__file__),
             Path(p58_cart2.__file__),Path(p58_cart3.__file__)]
    pins = {f.name:digest(f) for f in files}
    check(len(pins) == len(files) and digest(args.cpu) != digest(args.gpu), "identities")
    check(not args.out.exists(), "output exists")
    args.out.parent.mkdir(exist_ok=True,parents=True)
    cases = {}
    doc = dict(files=pins,cases=cases,orders=ORDERS,connections=1,
               numpy=np.__version__,scipy=scipy.__version__,host=snapshot())
    paths = dict(A=args.cpu,B=args.gpu)
    for name in ("s2", "cart2", "cart3"):
        q, u, d, k = problem(name)
        packet, info = encode(q,u,d,k)
        ref, gap = reference(name,q,u,k)
        pairs = []
        cases[name] = dict(**info,reference_sha=sha(ref.tobytes()),angular_gap=gap,pairs=pairs)
        for order in ORDERS:
            pair = dict(order=order,before=snapshot())
            outputs = {}
            for role in order:
                pair[role], outputs[role] = arm(paths[role],role,packet,info,ref,args.out.parent)
            a, b = [pair[c]["outer_ns"] for c in "AB"]
            pair.update(after=snapshot(),speedup=a/b,net=b<a,save20=5*b<=4*a,
                        linf_ab=peak(outputs["A"]-outputs["B"]))
            pairs.append(pair)
            print(name,order,a,b,a/b,pair['linf_ab'],flush=True)
    check({f.name:digest(f) for f in files} == pins, "inputs changed")
    save(args.out,doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("cpu","gpu","out"):
        p.add_argument("--"+key,type=Path,required=True)
    campaign(p.parse_args())
