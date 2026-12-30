"""S06 shared GPU forced-serial calibration. Fresh child per IVP, no confirmation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile
import time

import numpy as np
import scipy

from benchmarks import step_oracle as oracle
from benchmarks import shared_probe as sp
from benchmarks.s06_independent import grid, _arms, _metadata, _same, _match
from benchmarks.s06_ledger import lift_and_check
from benchmarks.s06_block_cr import _check_outputs


def write(path, row):
    with path.open("a") as file:
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=file)


def layout():
    rng = random.Random(20261230)
    for block in range(4):
        if block % 2 == 0:
            cells = list(grid().values())
            rng.shuffle(cells)
            orders = {}
            for c in cells:
                seq = list(_arms(c["cal_case"]))
                rng.shuffle(seq)
                orders[c["cell_id"]] = seq
        for c in cells[::(-1 if block % 2 else 1)]:
            seq = orders[c["cell_id"]]
            for slot, arm in enumerate(reversed(seq) if block % 2 else seq):
                yield block, slot, c, arm


def snapshot():
    p = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.free,"
                        "utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
                       text=True, capture_output=True, timeout=20, check=True)
    return dict(load=os.getloadavg(), gpu=p.stdout.strip(), utc_ns=time.time_ns())


def digest(b):
    return hashlib.sha256(b).hexdigest()


def launch(build, c, arm, ledger=None, trace=None):
    binary = build / "s06"
    i, gpu = c["cal_case"], arm != "A"
    cmd = [str(binary), "--cal-case", str(i), "--phase", "cold",
           "--route", c["route"], "--rtol", repr(c["rtol"]), "--atol", repr(c["atol"]),
           "--arm", "B" if gpu else "A"]
    lib = build / (arm + ".so") if gpu else None
    if gpu:
        cmd += ["--lib", str(lib), "--cold-mode", "serial-gpu"]
    elif i >= 2:
        cmd.append("--s06-orbits")
    if ledger:
        cmd += ["--s06-audit-f64" if not gpu and i >= 2 else "--audit-ledger", str(ledger)]
    record = dict(cell=c["cell_id"], arm=arm, binary=sp.digest(binary),
                  library=sp.digest(lib) if lib else None)
    with tempfile.TemporaryDirectory(prefix="s06-cache-") as temp:
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   CUDA_CACHE_PATH=temp)
        env.pop("MOSAIC_S06_INIT_TRACE", None)
        if trace:
            env["MOSAIC_S06_INIT_TRACE"] = str(trace)
        record["utc_ns"] = time.time_ns()
        t = time.perf_counter_ns()
        result = subprocess.run(cmd, capture_output=True, env=env, timeout=120)
        record["process_ns"] = time.perf_counter_ns()-t
    if result.returncode:
        raise RuntimeError([c["cell_id"], arm, result.returncode, result.stderr.decode()[-2000:]])
    m = json.loads(result.stderr)
    y = np.frombuffer(result.stdout, np.float64).reshape(101, c["dim"])
    record.update(meta=m, stdout_sha256=digest(result.stdout))
    sp.require(np.isfinite(y).all() and m["traj_sha256"] ==
               oracle.compute_traj_sha256(c["dim"], 101, m["counters"]["accepted_steps"], y),
               "native digest")
    return record, y


def timed(out, build):
    plan = list(layout())
    sp.write(out/"plan.json", dict(schedule=[[b, k, c["cell_id"], a] for b,k,c,a in plan],
              single_ivp=True, policy_use=False, release_eligible=False,
              source_config=sp.digest(sp.CONFIG), python=platform.python_version(),
              scipy=scipy.__version__, numpy=np.__version__, kernel=platform.release(),
              module_loading=os.getenv("CUDA_MODULE_LOADING", "runtime default"),
              cuda_cache_disable=os.getenv("CUDA_CACHE_DISABLE", "runtime default"),
              harness=sp.digest(Path(__file__)), first=snapshot()))
    for block, slot, c, arm in plan:
        if not slot:
            write(out/"load.jsonl", dict(block=block, cell=c["cell_id"], **snapshot()))
        r, _ = launch(build, c, arm)
        r.update(block=block, slot=slot)
        write(out/"runs.jsonl", r)
        _metadata(r, c)
        print(block, c["cell_id"], arm, r["meta"]["hybrid_tag"],
              round(1000*r["meta"]["seconds"], 4), flush=True)
    write(out/"load.jsonl", dict(final=True, **snapshot()))


def profile(out, build):
    # Never charge these instrumented diagnostics to a timed run.
    for j in range(3):
        for i in (0, 1, 2, 3):
            c = grid()[f"cal-{i}:1e-08"]
            for arm in _arms(i)[1:][::(-1 if j % 2 else 1)]:
                path = out / f"trace-{j}-{i}-{arm}.jsonl"
                r, _ = launch(build, c, arm, trace=path)
                phases = [json.loads(line) for line in path.read_text().splitlines()]
                r.update(trial=j, phases=phases)
                write(out/"profile.jsonl", r)
                _metadata(r, c)
                sp.require([p["event"] for p in phases] == ["init","rodas" if i<2 else "erk"]
                           and all(p["lean"] == int("L" in arm) for p in phases), "trace")
                print(j, i, arm, phases[0]["get_device"], flush=True)

def check_dense(rows, y, t, f):
    # Independently reconstruct stages even for compact GPU endpoint ledgers.
    from benchmarks.s06_ledger import _D
    name = rows[0]["method"]
    a = oracle._TSIT5_A if name == "TSIT5" else oracle._DOPRI5_A
    b = oracle._TSIT5_C if name == "TSIT5" else oracle._DOPRI5_C
    j = 0
    worst = 0.
    for r in rows:
        u, v = np.asarray(r["y0"]), np.asarray(r["y1"])
        h, start = r["h"], r["t0"]
        stages = np.zeros((7, len(u)))
        for i in range(7):
            stages[i] = f(start + h*b[i], u + h*(a[i, :i] @ stages[:i]))
        d = v-u
        l = h*stages[0]-d
        k = d-h*stages[6]-l
        z = h*(np.asarray(_D[name]) @ stages)
        while j < len(t) and t[j] <= r["t1"]:
            q = (t[j]-start)/h
            dense = u + q*(d+(1-q)*(l+q*(k+(1-q)*z)))
            sp.require(np.allclose(dense, y[j], rtol=1e-12, atol=1e-13), "dense sample")
            worst = max(worst, float(np.max(abs(dense-y[j]))))
            j += 1
    sp.require(j == len(t) == 101, "incomplete sampling")
    return worst


def audit(out, build, data):
    import gzip
    import shutil
    refs = {}
    runs = [json.loads(s) for s in (data/"runs.jsonl").read_text().splitlines()]
    for cid, c in grid().items():
        i = c["cal_case"]
        if i not in refs:
            refs[i] = sp.references(c)
        ref, gap, t = refs[i]
        f, jac = sp._oracle_callables(i, True)
        for arm in _arms(i):
            full = i >= 2 and arm == "A"
            path = out / (cid.replace(":","_")+"-"+arm+(".f64" if full else ".jsonl"))
            start = time.perf_counter_ns()
            r, y = launch(build, c, arm, ledger=path)
            m = r["meta"]
            _metadata(r, c)
            count = m["counters"]["accepted_steps"]
            sp.require(np.allclose(y[0], ref[0], rtol=0, atol=1e-13), "initial state")
            recs = (lift_and_check(path, c, m["orbit_dof"], count, y, t) if full
                    else oracle.load_step_ledger(path))
            sp.require(recs and recs[0]["t0"] == t[0] and recs[-1]["t1"] == t[-1]
                       and np.allclose(recs[0]["y0"], y[0], rtol=0, atol=1e-13)
                       and np.allclose(recs[-1]["y1"], y[-1], rtol=1e-12, atol=1e-13)
                       and all(z["method"]==c["route"].split("_")[0]
                               and z["dim"] == c["dim"] and sp.scalar_budget(z, c)
                               for z in recs), "ledger fields or endpoints")
            dense_error = 0.
            if i < 2:
                _check_outputs(recs, y)
            elif not full:
                dense_error = check_dense(recs, y, t, f)
            proof = oracle.replay_step_ledger(recs, rhs=f, rodas_W_banded=jac,
                       expected_accept_count=count, wrms_slack=0., require_stages=full)
            r.update(ledger_sha256=sp.digest(path), ledger_bytes=path.stat().st_size,
                     errors=sp.errors(y, ref), gap=gap, dense_max=dense_error,
                     audited=proof["audited_accept_count"], false_acceptances=proof["false_acceptances"],
                     passed=proof["passed"], verification=proof,
                     audit_ns=time.perf_counter_ns()-start)
            write(out/"audit.jsonl", r)
            sp.require(proof["passed"] and proof["step_id_order_exact_match"] and
                       proof["violations_count"] == 0 and proof["false_acceptances"]==0
                       and r["audited"]==count, str(proof)[:900])
            if arm == "A":
                cpu = r
            else:
                _match(cpu, r, c["tau"])
            observed = [x for x in runs if x["cell"] == cid and x["arm"] == arm]
            sp.require(len(observed)==4, "timing coverage")
            for x in observed:
                _same(x, r)
            # Compress one deterministic numerical record per cell and build.
            with path.open("rb") as src, gzip.open(str(path)+".gz", "xb", compresslevel=1) as dst:
                shutil.copyfileobj(src,dst)
            with gzip.open(str(path)+".gz","rb") as src:
                sp.require(hashlib.file_digest(src,"sha256").hexdigest()==r["ledger_sha256"], "raw ledger")
            path.unlink()
            with gzip.open(str(path)+".outputs.gz", "xb", compresslevel=1) as dst:
                dst.write(y.tobytes())
            print(cid,arm,count,proof["max_replayed_wrms"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("timed", "audit", "profile"))
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    a = parser.parse_args()
    out, build = a.out.resolve(), a.build.resolve()
    out.mkdir(parents=True,exist_ok=False)
    try:
        if a.task == "timed":
            timed(out, build)
        elif a.task == "audit":
            audit(out, build, a.data)
        else:
            profile(out, build)
    except Exception as exc:
        sp.write(out/"failure.json",dict(error=str(exc)[:3000],release_eligible=False))
        raise


if __name__ == "__main__":
    main()
