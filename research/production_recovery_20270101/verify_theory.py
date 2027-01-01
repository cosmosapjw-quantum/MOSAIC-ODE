"""Reproduce the small exact example and the diagnostic budget arithmetic."""
from decimal import Decimal
from fractions import Fraction as Q
import json
from pathlib import Path

from benchmarks.recovery_loco import causal_work_covariate, _ols_pi95

HERE = Path(__file__).resolve().parent


def det(a):
    if not a:
        return Q(1)
    return sum((-1)**j * v * det([row[:j]+row[j+1:] for row in a[1:]])
               for j, v in enumerate(a[0]) if v)


def exact(t):
    # Only two columns depend on t. Three exact evaluations fix both quadratics.
    w = [[Q(-int(abs(i-j) == 2)) for j in range(8)] for i in range(8)]
    for i in range(0, 8, 2):
        v = Q(3) if i in (0, 6) else Q(15, 4)+t
        w[i][i:i+2] = [7-2*v, -1]
        w[i+1][i:i+2] = [2*v-3, 4]
    h = [r[2:6] for r in w[2:6]]
    if det(h) != 4*t*(8*t-7) or det(w) != 2*(12*t+1)*(52*t-37):
        raise ArithmeticError("determinant formula")


def check():
    for t in (Q(-1), Q(0), Q(1)):
        exact(t)
    old = json.loads((HERE.parent/"mosaic_shared_20261230/S06/COST.json").read_text())
    for key in ("cal_block", "holdout_block"):
        cells = old[key]["cells"]
        print(key, "positive headroom (us)",
              {k: v["margin"]["zero_init_headroom_us"] for k, v in cells.items()
               if v["margin"]["zero_init_headroom_us"] > 0})
        print("mismatches", [(k, mode) for k, v in cells.items()
                             for mode, ok in v["plain_audit_same_path"].items() if not ok])
    x = [causal_work_covariate(d, 10, tau) for d in (256, 1024) for tau in (1e-4, 1e-6, 1e-8)]
    y = [60, 65, 70, 65, 70]
    hi = [_ols_pi95(x[:-1]*n, y*n, x[-1])[1] for n in (1, 3)]
    if not hi[0] > 80 > hi[1]:
        raise ArithmeticError("pseudoreplication example")
    print("serial upper (ms)", hi)
    p = json.loads((HERE/"PROBE.json").read_text(), parse_float=Decimal)["records"]
    budget = p["cpu-abstain"]["meta"]["seconds"] * 800_000_000
    for k in ("serial-gpu", "probe"):
        m = p[k]["meta"]
        residual = m["seconds"]*10**9 - m["companion_load_ns"] - m["workspace_create_ns"]
        print(k, "budget (ns)", budget, "wall less setup (ns)", residual, "ratio", residual/budget)


if __name__ == "__main__":
    check()
