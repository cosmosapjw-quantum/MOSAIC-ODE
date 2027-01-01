"""Review the chronological P58 reserve cohort without invoking its predictor.

The new runs have no ledgers. Check numerical identities against the earlier
independently replayed CPU and GPU histories. Counterfactual choices on CPU
abstentions are counted only, never assigned an unobserved GPU latency.
"""
from fractions import Fraction
import json
from pathlib import Path
from statistics import median

from benchmarks.p56_campaign import check, digest, sha
from benchmarks.p56_review import read
from benchmarks.p57_review import route, compare
from benchmarks.qualification import matching

ROOT = Path(__file__).resolve().parents[1]/"research/p58_shared_20270101"
GRIDS = (4096, 6144, 8192, 12288, 16384)
ORDERS = ("AB", "BA", "AB", "BA", "AVBWO", "OWBVA", "BOWAV", "VAWOB")
RATIO = {"V": 5, "W": 4}
RT, AT, TARGET = 1.e-9, .01*1.e-9, 1.e-8
PHASES = ("setup_ns", "h2d_ns", "kernel_ns", "d2h_ns", "release_ns", "close_ns")
RESULT = ("accepted", "rejected", "max_eta", "hash", "output_sha", "y_sha", "errors", "gap")
PI = ("packet", "prefix_hash", "prefix_t", "prefix_h", "prefix_prev", "prefix_prev_rejected",
      "prefix_next", "prefix_accepted", "prefix_rejected", "gpu_accepted", "echo")


def budget(n, past, paid, num):
    """Derive the native profile, predicted residual without reserve and reserve."""
    check(4 <= len(past) <= 7 and num in (4, 5), "calibration count or ratio")
    lo = min(z["A"]["outer_ns"] for z in past)
    bs = [z["B"] for z in past]
    residuals = [m["outer_ns"] - m["prefix_ns"] for m in bs]
    reserve = max(abs(residuals[j]-residuals[j-1]) for j in range(1,len(bs)))
    bridge = max(m["joined_ns"] - m["prefix_ns"] for m in bs)
    slope = max(Fraction(m["joined_ns"],m["prefix_ns"])-1 for m in bs)
    h, d = slope.numerator, slope.denominator
    post = sum(max(m[k] for m in bs) for k in PHASES)
    io = max(m["outer_ns"]-m["ns"] for m in bs)
    overhead = max(m["ns"]-m["joined_ns"]-sum(m[k] for k in PHASES) for m in bs)
    rest = io + overhead + post
    plain = rest + max(bridge,(h*paid+d-1)//d)
    gate, join = bs[0]["gate_hash"], min(160,4+1000000//n)
    line = (f"p58v1 {n} {RT} {AT} {len(bs)} {gate} {join} {num} {lo} "
            f"{bridge} {rest+reserve} {h} {d}\n").encode()
    return (lo,plain+reserve,gate,join,line),plain,reserve


def history(n,c):
    """Bind to cold A/B ledger identities and any observed CPU gate packet."""
    a = c["audit"]
    for key in "AB":
        m, r = a[key], c["replay"][key]
        check(m["shadow"] is True and m["cells"]==n and m["role"]==key
              and (m["rtol"],m["atol"],m["target"])==(RT,AT,TARGET)
              and r["passed"] is True and r["outputs"]==101 and r["fingerprint"]==m["hash"]
              and r["audited_accept_count"]==m["accepted"]
              and r["audited_reject_count"]==m["rejected"]
              and r["false_acceptances"]==r["violations_count"]==0, "shadow evidence")
        route(m,(0,0,a["B"]["gate_hash"],min(160,4+1000000//n),b""))
    r = c["replay"]["B"]
    check(r["checkpoint_verified"] and r["gate_verified"] and r["echo_verified"]
          and r["checkpoint_packet"]==a["B"]["packet"], "cold handoff")
    packets = {tuple(m[k] for k in PI) for row in c["rows"]+[a] for m in row.values()
               if m["role"]=="V" and not m["gpu"]}
    check(len(packets)<=1,"cold gate")
    return packets


def verify(n, c, cold, last=0):
    check(n in GRIDS and len(c["rows"])==len(c["loads"])==8,"design")
    packets = history(n,cold)
    gate = cold["audit"]["B"]["gate_hash"]
    forced = dict(plain_misses=0, guarded_misses=0)
    auto = {k:dict(plain_votes=0, lost_votes=0, same_admitted_plain_misses=0,
                   forecast_misses=0, ceiling_misses=0, paired_misses=0) for k in RATIO}
    rows = c["rows"]
    for i,(order,z) in enumerate(zip(ORDERS,rows,strict=True)):
        if n!=4096:
            order = order.replace("O","")
        check(set(z)==set(order), "denominator")
        for k in order:
            m = z[k]
            role = "B" if k=="O" else "V" if k in RATIO else k
            tag = str(i)+(k if k in "VWO" else "")
            check(m["label"]==tag and m["role"]==role and m["shadow"] is False
                  and m["cells"]==n and last<m["start_ns"]
                  and (m["rtol"],m["atol"],m["target"])==(RT,AT,TARGET), "arm identity")
            last = m["end_ns"]
            num = RATIO.get(k,5)
            costs = (0,0,gate,min(160,4+1000000//n),b"")
            if k in RATIO:
                costs,plain,jump = budget(n,rows[:i],m["paid_ns"],num)
                vote = 5*(m["paid_ns"]+plain)<=num*costs[0]
                s = auto[k]
                s["plain_votes"] += int(vote)
                s["lost_votes"] += int(vote and not m["gpu"])
                if m["gpu"]:
                    check(vote, "reserve expanded admission")
                    residual = m["outer_ns"]-m["paid_ns"]
                    s["same_admitted_plain_misses"] += int(residual>plain)
                    s["forecast_misses"] += int(residual>plain+jump)
                    s["ceiling_misses"] += int(5*m["outer_ns"]>num*costs[0])
                    s["paired_misses"] += int(5*m["outer_ns"]>num*z["A"]["outer_ns"])
            route(m,costs,num)
            ref = cold["audit"]["B" if m["gpu"] else "A"]
            check(all(m[t]==ref[t] for t in RESULT), "output or input identity")
            check(all(matching(TARGET,*v) for v in
                      zip(z["A"]["errors"],m["errors"],m["gap"],strict=True)), "accuracy")
            if k in RATIO and not m["gpu"]:
                packets.add(tuple(m[t] for t in PI))
                check(m["prefix_hash"]==gate and 0<m["packet"]<2**64 and len(packets)==1
                      and m["prefix_prev_rejected"]==0 and 0<m["prefix_t"]<10
                      and m["prefix_h"]>0 and 0<=m["prefix_prev"]<=1, "abstention")
            else:
                check(all(m[t]==ref[t] for t in PI), "checkpoint")
        if i>=4:
            b = z["B"]
            _,u,jump = budget(n,rows[:i],b["prefix_ns"],5)
            residual = b["outer_ns"]-b["prefix_ns"]
            forced["plain_misses"] += int(residual>u)
            forced["guarded_misses"] += int(residual>u+jump)
    result = dict(forced=forced)
    for k in ("BVWO" if n==4096 else "BVW"):
        s = result[k] = compare(rows[4:],k)
        kernels = [z[k]["kernel_ns"] for z in rows[4:] if z[k]["gpu"]]
        s["kernel_ns"] = median(kernels) if kernels else None
        if k in RATIO:
            s.update(auto[k])
    return result,last


def review(root=ROOT):
    guard, cold = root/"guard", root/"cold"
    g, prior = read(guard/"GUARD.json"), read(cold/"COLD.json")
    check(g["release_eligible"] is False and prior["release_eligible"] is False
          and set(g["cells"])==set(map(str,GRIDS)), "scope")
    pins = prior["inputs"]["files"].copy()
    check(pins==prior["done"]["files"], "cold drift")
    del pins["p57.so"]
    del pins["cohort58"]
    pins["guard"] = "808fc69f800698439c59b3ec9b0e6bf1787a5589a1f9ac7ff134384eceef368b"
    pins["reg.so"] = "7e71ba1140ad6e220e213b67ee89fbd1cba383f22e22f34e04bcc470a7cf28d1"
    check(len(pins)==len(set(pins.values()))==24 and g["pins"]==pins
          and g["driver"]==digest(Path(__file__).with_name("p58_guard.py")), "pins")
    last = max(x["row"]["end_ns"] for x in prior["controls"].values())
    reports = {}
    for n in GRIDS:
        raw, old = guard/f"{n}.json", cold/f"{n}.json"
        check(digest(raw)==g["cells"][str(n)] and digest(old)==prior["files"][str(n)],
              "cell SHA")
        reports[n],last = verify(n,read(raw),read(old),last)
    return reports


if __name__=="__main__":
    print(json.dumps(review(),indent=2,allow_nan=False))
