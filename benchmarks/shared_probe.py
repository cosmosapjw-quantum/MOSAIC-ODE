"""Concurrent-work friendly paired calibration. Does not run or certify Q confirmation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import tempfile
import time

import numpy as np
from scipy import __version__ as scipy_version
from scipy.integrate import solve_ivp

from benchmarks import step_oracle as oracle
from benchmarks.calibrate_v10r_policy import CAL_CASES
from benchmarks.qualification import errors, matching
from benchmarks.reaction_reference import problem
from benchmarks.run_v10q_campaign import _oracle_callables

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "research/mosaic_v10q_qualification/N06/COST_DIAGNOSTIC_CONTENDED.json"
MODES = ("cpu-orbit", "orbit-control", "control", "cpu-abstain", "serial-gpu", "overlap-cowork")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def snapshot():
    """Collect aggregate load only. No demand for an idle host or GPU."""
    result = dict(host="shared", load1=os.getloadavg()[0], gpu=None, utc_ns=time.time_ns())
    if shutil.which("nvidia-smi"):
        try:
            p = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.free",
                                "--format=csv,noheader,nounits"], timeout=3,
                               check=True, text=True, capture_output=True)
            result["gpu"] = [list(map(int, x.split(","))) for x in p.stdout.splitlines()]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return result


def orders(blocks, seed):
    require(type(blocks) is int and 2 <= blocks <= 64, "2 to 64 paired blocks")
    rng = np.random.Generator(np.random.PCG64(seed))
    return [x for _ in range(blocks) for x in
            (("AB", "BA") if rng.integers(2) else ("BA", "AB"))]


def summarize(rows, plan):
    require(len(rows) == len(plan) and len(rows) >= 4 and len(rows) % 2 == 0, "coverage")
    logs = []
    for j, (r, o) in enumerate(zip(rows, plan, strict=True)):
        require(type(r["block"]) is int and r["block"] == j // 2 and r["order"] == o,
                "wrong block or order")
        require({plan[2*(j//2)], plan[2*(j//2)+1]} == {"AB","BA"}, "order balance")
        a, b = r["a"], r["b"]
        require(all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in (a,b)),
                "invalid elapsed seconds")
        logs.append(math.log(a) - math.log(b))
    block = np.array(logs).reshape(-1, 2).mean(axis=1)
    rng = np.random.Generator(np.random.PCG64(20261230))
    draws = rng.choice(block, (10000, len(block)), replace=True).mean(axis=1)
    return dict(ratio=math.exp(block.mean()), interval=np.exp(np.quantile(draws,[.025,.975])).tolist(),
                order_ratio={o: math.exp(np.mean([z for z,k in zip(logs,plan) if k==o]))
                             for o in ("AB","BA")}, blocks=len(block), release_eligible=False)


def device_observed(meta, mode):
    if mode not in ("serial-gpu", "overlap-cowork") or meta.get("gpu") is not True:
        return False
    for k in ("fallback_triggered", "gpu_error_fallbacks", "fallbacks", "discarded_gpu_steps",
              "cpu_fallback_steps", "fallback_reason"):
        if type(meta.get(k)) is not int or meta[k] != 0:
            return False
    for k in ("accepted", "gpu_suffix_steps", "launch_count", "h2d_count", "d2h_count"):
        if type(meta.get(k)) is not int or meta[k] <= 0:
            return False
    p = meta.get("cpu_prefix_steps")
    if type(p) is not int or p < 0 or p + meta["gpu_suffix_steps"] != meta["accepted"]:
        return False
    if mode == "serial-gpu":
        return p == 0 and meta.get("handoff_occurred") is False
    return (p > 0 and meta.get("handoff_occurred") is True
            and type(meta.get("handoff_output_idx")) is int and 0 < meta["handoff_output_idx"] < 101
            and all(type(meta.get(k)) in (int, float) and math.isfinite(meta[k]) and meta[k] > 0
                    for k in ("handoff_t", "handoff_h_proposed")))


def scalar_budget(row, c):
    vec = row.get("atol_vec")
    return (row["rtol"] == c["rtol"] and row["atol"] == c["atol"]
            and (vec is None or (isinstance(vec, list) and len(vec) == c["dim"]
                                 and all(x == c["atol"] for x in vec))))


def references(cell):
    y, rhs, sparsity, t = problem(*CAL_CASES[cell["cal_case"]])
    tables = []
    for method in ("Radau", "BDF"):
        s = solve_ivp(rhs,(0.,t[-1]),y,t_eval=t[1:],rtol=1e-12,atol=1e-14,
                      method=method,jac_sparsity=sparsity)
        require(s.success and s.y.shape == (len(y),100), "incomplete independent reference")
        tables.append(np.vstack((y,s.y.T)))
    return tables[0], errors(tables[1],tables[0]), t


def run_arm(args, cell, label, ledger=None, measured=None):
    use_orbit = args.mode == "orbit-control" or (args.mode == "cpu-orbit" and label == "B")
    mode = "cpu-abstain" if args.mode in ("cpu-orbit", "orbit-control") else args.mode
    arm = "A" if args.mode == "control" else label
    cmd = [str(args.binary), "--phase", "cold", "--arm", arm, "--cal-case", str(cell["cal_case"]),
           "--route", cell["route"], "--rtol", repr(cell["rtol"]), "--atol", repr(cell["atol"])]
    if arm == "B":
        cmd += ["--cold-mode", mode]
        if args.cuda_lib:
            cmd += ["--lib",str(args.cuda_lib)]
    if use_orbit:
        cmd.append("--s06-orbits")
    prefix = -1
    if ledger:
        flag = "--s06-audit-f64" if args.mode in ("cpu-orbit", "orbit-control") else "--audit-ledger"
        cmd += [flag, str(ledger)]
        if arm == "B" and mode == "overlap-cowork":
            require(measured is not None, "need actual timed handoff")
            prefix = measured["cpu_prefix_steps"] if measured["handoff_occurred"] else 0
            require(type(prefix) is int and 0 <= prefix <= measured["accepted"] and
                    bool(prefix) == measured["handoff_occurred"], "bad prefix")
            cmd += ["--audit-prefix", str(prefix)]
    with tempfile.TemporaryDirectory(prefix="mosaic-cache-") as cache:
        env = dict(os.environ,CUDA_CACHE_PATH=cache)
        for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
            env[k] = "1"
        # This harness waits for one child at a time. Count its system + user
        # CPU separately, never as a substitute for cold elapsed wall time.
        u0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.perf_counter_ns()
        p = subprocess.run(cmd,env=env,capture_output=True,timeout=120)
        dt = time.perf_counter_ns() - start
        u1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        child_ns = round(1e9*((u1.ru_utime-u0.ru_utime)+(u1.ru_stime-u0.ru_stime)))
    require(p.returncode == 0, f"native exit {p.returncode}")
    m = json.loads(p.stderr)
    n = cell["dim"]
    y = np.frombuffer(p.stdout,dtype=np.float64).reshape(101,n)
    count = m["counters"]["accepted_steps"]
    require(m["success"] is True and m["is_cal_case"] is True and m["route"]==cell["route"]
            and m["outputs"]==101 and m["status"]==0 and type(count) is int and count>0
            and m["cold_mode"] == ("gate" if arm == "A" else mode), "native metadata")
    require(m.get("audit_prefix") == prefix, "unauthorized or missing shadow override")
    expected = {2: 72, 3: 153}.get(cell["cal_case"]) if use_orbit else 0
    require(m["orbit_dof"] == expected, "unexpected orbit dimension")
    require(np.isfinite(y).all() and oracle.compute_traj_sha256(n,101,count,y)==m["traj_sha256"],
            "trajectory or raw digest")
    require(type(m["gpu"]) is bool and (arm=="B" or not m["gpu"]), "unexpected device")
    if mode in ("control","cpu-abstain"):
        require(not m["gpu"] and m["launch_count"]==0, "GPU in CPU control")
    require(all(m[k]==0 for k in ("test_init_delay_us", "test_cpu_step_delay_us",
                                    "test_inject_gpu_suffix_fail")), "test instrumentation active")
    m["fallbacks"] = m["counters"]["fallbacks"]
    keep = ("fallbacks", "discarded_gpu_steps", "cpu_fallback_steps", "fallback_reason",
            "orbit_dof","handoff_h_proposed","handoff_t","handoff_output_idx","cpu_prefix_steps","gpu_suffix_steps",
            "h2d_count","d2h_count","seconds","route","cold_mode","gpu","launch_count","handoff_occurred",
            "fallback_triggered","gpu_error_fallbacks","traj_sha256","kernel_family")
    return dict(**{k:m[k] for k in keep}, accepted=count, process_ns=dt, child_cpu_ns=child_ns), y


def audit(args, c, label, plain, y, t, path):
    audit_start = time.perf_counter_ns()
    other, ya = run_arm(args,c,label,path,plain)
    require(all(other[k]==v for k,v in plain.items() if k not in ("seconds","process_ns","child_cpu_ns","errors"))
            and ya.tobytes()==y.tobytes(), "plain/audit path or trajectory mismatch")
    full_rk = args.mode in ("cpu-orbit", "orbit-control")
    if full_rk:
        from benchmarks.s06_ledger import lift_and_check
        recs = lift_and_check(path, c, plain["orbit_dof"], plain["accepted"], y, t)
    else:
        recs = oracle.load_step_ledger(path)
    require(recs and recs[0]["t0"]==t[0] and recs[-1]["t1"]==t[-1] and
            np.allclose(recs[0]["y0"],y[0],rtol=0,atol=1e-13) and
            np.allclose(recs[-1]["y1"],y[-1],rtol=1e-12,atol=1e-13), "ledger endpoints")
    expected = c["route"].split("_")[0]
    require(all(r["dim"]==c["dim"] and r["method"].split("_")[0]==expected
                and scalar_budget(r, c) for r in recs),
            "ledger route or tolerance mismatch")
    if plain["handoff_occurred"]:
        j = plain["cpu_prefix_steps"]
        require(0 < j < len(recs) and recs[j-1]["t1"] == recs[j]["t0"] == plain["handoff_t"]
                and np.searchsorted(t, plain["handoff_t"], side="right") == plain["handoff_output_idx"],
                "ledger does not coincide with observed boundary")
    f, jac = _oracle_callables(c["cal_case"],True)
    a = oracle.replay_step_ledger(recs,rhs=f,rodas_W_banded=jac,
                                  expected_accept_count=plain["accepted"],wrms_slack=0., require_stages=full_rk)
    require(a["passed"] is True and a["step_id_set_exact_match"] is True
            and a["step_id_order_exact_match"] is True and a["violations_count"]==0
            and type(a["false_acceptances"]) is int and a["false_acceptances"]==0
            and a["audited_accept_count"]==plain["accepted"], "independent replay failed")
    return dict(ledger_sha256=digest(path), ledger_bytes=path.stat().st_size,
                full_rk=full_rk, audit_ns=time.perf_counter_ns()-audit_start,
                audited=a["audited_accept_count"], false_acceptances=0)


def write(path, record):
    with path.open("x") as f:
        json.dump(record,f,indent=2,allow_nan=False)
        f.write("\n")


def run(args):
    plan = orders(args.blocks,args.seed)
    cells = json.loads(CONFIG.read_text())["cells"]
    c = next((r for r in cells if r["cell_id"]==args.cell),None)
    require(c is not None,"unknown calibration cell")
    if args.mode in ("cpu-orbit", "orbit-control"):
        require(c["cal_case"] in (2, 3) and c["route"] in ("DOPRI5_DENSE","TSIT5_DENSE"),
                "dense reaction diffusion calibration required")
    if args.mode in ("serial-gpu","overlap-cowork"):
        require(args.cuda_lib is not None and args.cuda_lib.is_file(),"GPU companion required")
    spec = {k:c[k] for k in ("cell_id","cal_case","dim","tau","route","rtol","atol")}
    contract = dict(schema=1, mode=args.mode, source_config=digest(CONFIG), cell=spec,
                    plan=plan, seed=args.seed, release_eligible=False, binary=digest(args.binary),
                    cuda_lib=digest(args.cuda_lib) if args.cuda_lib else None,
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy_version,
                    sources={p.name:digest(p) for p in (Path(__file__),Path(oracle.__file__))})
    if args.mode in ("cpu-orbit", "orbit-control"):
        contract["sources"]["s06_ledger.py"] = digest(Path(__file__).with_name("s06_ledger.py"))
    out = args.out.resolve()
    for base in (ROOT/"research",ROOT/"docs",ROOT/".git"):
        require(not out.is_relative_to(base), "use a fresh results directory outside the archives")
    out.mkdir(parents=True,exist_ok=False)
    write(out/"plan.json",contract)
    rows = []
    try:
        ref, dis, t = references(c)
        for j, order in enumerate(plan):
            before = snapshot()
            # Both clocked processes finish before either shadow replay begins.
            arms = {k:run_arm(args,c,k) for k in order}
            after = snapshot()
            r = dict(block=j//2,order=order,before=before,after=after)
            for k in order:
                m, y = arms[k]
                require(np.allclose(y[0],ref[0],rtol=0,atol=1e-13),"initial state")
                m["errors"] = errors(y,ref)
                r[k.lower()] = m["seconds"]
                r[k] = m
            require(all(matching(c["tau"],*x) for x in zip(r["A"]["errors"],r["B"]["errors"],dis,
                                                            strict=True)), "strict error match")
            r["max_abs_delta"] = float(np.max(np.abs(arms["A"][1] - arms["B"][1])))
            if args.mode in ("control", "orbit-control"):
                require(r["A"]["traj_sha256"]==r["B"]["traj_sha256"],"A/A drift")
            for k in order:
                extension = "f64" if args.mode in ("cpu-orbit", "orbit-control") else "jsonl"
                path = out/f"{j:03}-{k}.{extension}"
                m, y = arms[k]
                info = audit(args,c,k,m,y,t,path)
                m.update(info)
                if not args.keep_ledgers:
                    path.unlink()
            rows.append(r)
            write(out/f"pair-{j:03}.json",r)
        require(digest(args.binary)==contract["binary"] and
                (not args.cuda_lib or digest(args.cuda_lib)==contract["cuda_lib"]), "build changed")
        summary = summarize(rows,plan)
        summary["process"] = summarize([dict(r, a=r["A"]["process_ns"],
                                              b=r["B"]["process_ns"]) for r in rows], plan)
        summary["child_cpu"] = summarize([dict(r, a=r["A"]["child_cpu_ns"],
                                                b=r["B"]["child_cpu_ns"]) for r in rows],plan)
        summary["process_and_replay"] = summarize(
            [dict(r, a=r["A"]["process_ns"]+r["A"]["audit_ns"],
                  b=r["B"]["process_ns"]+r["B"]["audit_ns"]) for r in rows], plan)
        observed = sum(device_observed(r["B"],args.mode) for r in rows)
        result = dict(contract=contract, summary=summary, pairs=len(rows), gpu_pairs=observed,
                      complete_gpu_coverage=observed==len(rows),
                      total_replayed=sum(r[k]["audited"] for r in rows for k in "AB"),
                      reference_gap=dis, controls_only=True, rows=rows)
        write(out/"result.json",result)
        return result
    except Exception as e:
        write(out/"failure.json",dict(completed=len(rows),reason=str(e),release_eligible=False))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--mode",choices=MODES,default="control")
    p.add_argument("--cell",default="cal-3:1e-08")
    p.add_argument("--blocks",default=4,type=int)
    p.add_argument("--cuda-lib",type=Path)
    p.add_argument("--seed",type=int,default=20261230)
    p.add_argument("--keep-ledgers",action="store_true")
    args=p.parse_args()
    args.binary=args.binary.resolve()
    print(json.dumps(run(args)["summary"],allow_nan=False))


if __name__=="__main__":
    main()
