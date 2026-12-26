"""Non-timing CPU checks for the qualification branch. Never writes the closed N05 battery."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from mosaic_ode import solve_ivp

from benchmarks import run_v10p_battery as battery
from benchmarks.qualification import CELLS, errors, matching
from benchmarks.reaction_reference import CASES, problem, reference
from benchmarks.result_store import Store, digest, read_table
from benchmarks.run_v10p_qualification import (
    DEFAULT_N01_POLICY, DEFAULT_POLICY, preconfirm_estimates_ns, verify_frozen_policy,
)


def native(exe, cid, spec, costs, arm, y0):
    init, cpu, gpu = costs
    cmd = [str(exe), "--arm", arm, "--phase", "cold", "--case", str(cid),
           "--route", spec["route"], "--rtol", str(spec["rtol"]), "--atol", str(spec["atol"]),
           "--cpu-est-ns", str(cpu), "--gpu-est-ns", str(gpu), "--cold-init-ns", str(init)]
    p = subprocess.run(cmd, input=y0.tobytes(), capture_output=True, check=True, timeout=120)
    meta = json.loads(p.stderr)
    if meta["gpu"] is not False or meta["success"] is not True or meta["outputs"] != 101:
        raise ValueError("unexpected routing or failed trajectory")
    y = np.frombuffer(p.stdout, dtype=np.float64).reshape(101, y0.size)
    if not np.array_equal(y0, y[0]) or not np.isfinite(y).all():
        raise ValueError("invalid native solution")
    return y, meta


def compare(old, new, refs):
    policy = verify_frozen_policy(DEFAULT_POLICY, DEFAULT_N01_POLICY)
    for model, n, tau in CELLS:
        cid = CASES.index((model, n))
        spec = policy["arm_a_routes"][f"{cid}:{tau:.0e}"]
        costs = preconfirm_estimates_ns(policy, cid, tau)
        y0 = problem(model, n)[0]
        before, _ = native(old, cid, spec, costs, "B", y0)
        a, ma = native(new, cid, spec, costs, "A", y0)
        b, mb = native(new, cid, spec, costs, "B", y0)
        for meta in (ma, mb):
            if (meta["false_acceptances"] is not None or meta["audited_accept_count"] != 0
                    or meta["audit_kind"] != "not_run"):
                raise ValueError("unmeasured independent audit must be explicit")
        radau, bdf = refs[cid, "Radau"], refs[cid, "BDF"]
        ea, eb, d = errors(a, radau), errors(b, radau), errors(bdf, radau)
        yield dict(cell=[model, n, tau], l2_wrms_a=ea, l2_wrms_b=eb, disagreement=d,
                   matched=all(matching(tau, *x) for x in zip(ea, eb, d, strict=True)),
                   identical=before.tobytes() == a.tobytes() == b.tobytes(),
                   output_sha256=digest(b.tobytes()), accepted=mb["counters"]["accepted_steps"])


def decay():
    def stop(t, y):
        return t - 0.625
    stop.terminal = True
    grid = np.linspace(0, 1, 41)
    for tol in (1e-3, 1e-5, 1e-7):
        r = solve_ivp(lambda t, y: -2*y, (0., 1.), [1.], method="JFNK", t_eval=grid,
                      rtol=tol, atol=tol/100, events=stop, jvp=lambda t, y, v: -2*v,
                      dense_output=True)
        if not (r.success and r.status == 1 and np.array_equal(r.t, grid[:26])):
            raise ValueError("terminal grid mismatch")
        yield dict(rtol=tol, nfev=r.nfev, samples=len(r.t),
                   max_error=float(np.max(abs(r.y[0] - np.exp(-2*r.t)))),
                   dense_difference=float(np.max(abs(r.sol(r.t) - r.y))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    old, new = args.baseline.resolve(), args.candidate.resolve()
    if digest(old) == digest(new):
        parser.error("supply two distinct driver builds")
    refs, hashes = {}, {}
    store = Store()
    with TemporaryDirectory() as temp:
        for cid in range(len(CASES)):
            for method in ("Radau", "BDF"):
                name = f"{cid}-{method}.npy"
                receipt = reference(cid, method, Path(temp) / name, store=store)
                refs[cid, method] = read_table(receipt)
                hashes[name] = receipt["sha256"]
        cells = list(compare(old, new, refs))
        saved = battery.REF_DIR
        try:
            battery.REF_DIR = Path(temp)
            live = battery.run_battery(write_output=False)
        finally:
            battery.REF_DIR = saved
    decay_runs = list(decay())
    ok = (all(x["matched"] and x["identical"] for x in cells)
          and all(a["max_error"] > b["max_error"] for a, b in zip(decay_runs, decay_runs[1:]))
          and all(x["dense_difference"] <= 1e-13 for x in decay_runs)
          and all(p["passed"] for p in live["problems"][:11]))
    print(json.dumps(dict(scope="CPU diagnostic only", cpu_passed=ok, baseline_sha256=digest(old),
                          candidate_sha256=digest(new), references=hashes, cells=cells,
                          jfnk_decay=decay_runs, live_battery=live), indent=2, allow_nan=False))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
