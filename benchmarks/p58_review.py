"""Independent reconstruction of the online policy and full LAPACK shadow replay."""
from fractions import Fraction
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.p56_campaign import check, digest, sha
from benchmarks.p56_replay import replay57
from benchmarks.qualification import errors
from benchmarks.p57_campaign import ROLES
from benchmarks.p56_review import read
from benchmarks.p57_campaign import AT, RT, TARGET, paths
from benchmarks.p57_review import route, compare, replay_one
from benchmarks.p58_campaign import CAL, GRIDS, RATIO, identity, parser, plan
from benchmarks.qualification import matching

PARTS = ("setup_ns","h2d_ns","kernel_ns","d2h_ns","release_ns","close_ns")
CONTROLS = {"drop":(-92,4),"missing":(-90,4),"reject":(0,0),"async_missing":(-90,160)}
SAME = ("hash","output_sha","accepted","rejected","max_eta","errors","gap","y_sha")


def costs(n, past, p, num):
    # Deliberately recompute from the entire prefix of the evidence.
    lo = min(z["A"]["outer_ns"] for z in past)
    b = [z["B"] for z in past]
    gate = b[0]["gate_hash"]
    j = min(160,4+1000000//n)
    bridges = [m["joined_ns"]-m["prefix_ns"] for m in b]
    slope = max(Fraction(x,m["prefix_ns"]) for x,m in zip(bridges,b,strict=True))
    rest = (max(m["outer_ns"]-m["ns"] for m in b)
            + sum(max(m[k] for m in b) for k in PARTS)
            + max(m["ns"]-m["joined_ns"]-sum(m[k] for k in PARTS) for m in b))
    h,d = slope.numerator,slope.denominator
    s = (f"p58v1 {n} {RT} {AT} {len(b)} {gate} {j} {num} {lo} "
         f"{max(bridges)} {rest} {h} {d}\n").encode()
    return lo,rest+max(max(bridges),(p*h+d-1)//d),gate,j,s


def names(label,k):
    return (label+k if k in ("V","W","O") else label,
            "V" if k in RATIO else "B" if k=="O" else k)


def verify(n,c,start=0):
    rows = c["rows"]
    gate = rows[0]["B"]["gate_hash"]
    frozen = max(z["B"]["outer_ns"]-z["B"]["prefix_ns"] for z in rows[:len(CAL)])
    counts = dict(frozen=0,expanding=0)
    abstain=None
    fields=("packet","prefix_hash","prefix_rejected","prefix_t","prefix_h","prefix_prev",
            "prefix_prev_rejected","prefix_next")
    for i,((label,order),z) in enumerate(zip(plan(n),rows,strict=True)):
        check(set(z)==set(order),"denominator")
        for k in order:
            m=z[k]
            check(names(label,k)==(m["label"],m["role"]) and m["cells"]==n
                  and m["shadow"] is False and m["rtol"]==RT and m["atol"]==AT
                  and m["target"]==TARGET and start<m["start_ns"],"timed identity/order")
            start=m["end_ns"]
            num=RATIO.get(k,5)
            budget=costs(n,rows[:i],m["paid_ns"],num) if k in RATIO else (
                0,0,gate,min(160,4+1000000//n),b"")
            route(m,budget,num)
            if k in RATIO and not m["gpu"]:
                current=tuple(m[t] for t in fields)
                check(0<m["packet"]<2**64 and m["prefix_hash"]==gate and
                      m["prefix_prev_rejected"] in (0,1) and 0<m["prefix_h"] and
                      0<m["prefix_t"]<10 and 0<m["prefix_next"]<=100 and
                      (abstain is None or abstain==current),"abstention checkpoint")
                abstain=current
            ref=c["audit"]["B" if m["gpu"] else "A"]
            check(all(m[t]==ref[t] for t in SAME),"replay binding")
            if m["gpu"]:
                check(all(m[t]==ref[t] for t in ("packet","prefix_hash","prefix_accepted",
                      "prefix_rejected","prefix_t","prefix_h","prefix_prev","prefix_prev_rejected",
                      "prefix_next","gpu_accepted")),"handoff mismatch")
            check(m["gap"]==z["A"]["gap"] and m["y_sha"]==z["A"]["y_sha"] and
                  all(matching(TARGET,*x) for x in
                      zip(z["A"]["errors"],m["errors"],m["gap"],strict=True)), "accuracy")
        if i>=len(CAL):
            m=z["B"]
            rest=m["outer_ns"]-m["prefix_ns"]
            counts["frozen"]+=int(rest>frozen)
            counts["expanding"]+=int(rest>costs(n,rows[:i],m["prefix_ns"],5)[1])
    valid=rows[len(CAL):]
    summary={"forced_misses":counts}
    for k in ("B","V","W","O") if n<=4096 else ("B","V","W"):
        result=summary[k]=compare(valid,k)
        ms=[z[k] for z in valid if z[k]["gpu"]]
        result["kernel_ns"]=median(m["kernel_ns"] for m in ms) if ms else None
        if k in RATIO:
            result["forecast_misses"]=sum(m["outer_ns"]-m["paid_ns"]>m["gpu_hi"] for m in ms)
            result["ceiling_misses"]=sum(5*m["outer_ns"]>RATIO[k]*m["cpu_lo"] for m in ms)
            result["paired_misses"]=sum(z[k]["gpu"] and
                5*z[k]["outer_ns"]>RATIO[k]*z["A"]["outer_ns"] for z in valid)
    check(set(c["audit"])==set(c["replay"])==set("ABV"),"shadow count")
    for k,m in c["audit"].items():
        check(names("audit",k)==(m["label"],m["role"]) and m["cells"]==n and
              m["shadow"] is True and (m["rtol"],m["atol"],m["target"])==(RT,AT,TARGET)
              and m["start_ns"]>start,"audit")
        route(m,costs(n,rows,m["paid_ns"],5))
        r=c["replay"][k]
        check(r["passed"] is True and r["outputs"]==101 and
              r["false_acceptances"]==r["violations_count"]==0 and
              r["fingerprint"]==m["hash"] and r["audited_accept_count"]==m["accepted"] and
              r["audited_reject_count"]==m["rejected"], "replay metadata")
        if k=="V" and not m["gpu"] and abstain:
            check(abstain==tuple(m[t] for t in fields),"abstention shadow")
        check(all(m[t]==c["audit"]["B" if m["gpu"] else "A"][t] for t in SAME),"shadow binding")
    return summary,start


def fault(d,m,rad,bdf):
    # The campaign uses a common ctrl stem. First authenticate that original
    # record and role, then translate the tag for the older replay vocabulary.
    k=m["role"]
    path=d/f"4096-ctrl-{k}.ledger"
    check(m["mode"]==ROLES[k] and m["label"]=="ctrl" and m["ledger"]==path.name and
          m["code"]==CONTROLS[k][0] and digest(path)==m["ledger_sha"] and
          digest(path.with_suffix(".out"))==m["output_sha"] and
          sha(rad[0].tobytes())==m["y_sha"], "control identity")
    out=np.fromfile(path.with_suffix(".out"),dtype="<f8").reshape(rad.shape)
    check(errors(out,rad)==m["errors"] and errors(bdf,rad)==m["gap"],"fault accuracy")
    alias={"drop":"discard","reject":"rejection"}.get(k,k)
    r=replay57(rad[0],out,path,dict(m,label=alias),RT,AT)
    check(r["passed"] and r["outputs"]==101 and not r["false_acceptances"],r)
    return r


def review(a):
    d=a.out
    pre,post=read(d/"inputs.json"),read(d/"done.json")
    check(len(pre["files"])==24 and len(set(pre["files"].values()))==24,"identities")
    check(pre["files"]==post["files"]==identity(a),"inputs")
    a.report.mkdir(exist_ok=False)
    start=0
    report=dict(inputs=pre,done=post,controls={},summary={},files={},release_eligible=False)
    for n in GRIDS:
        rad,bdf=(np.load(p,mmap_mode="r") for p in paths(a,n))
        c=dict(rows=[],loads=[],audit={},replay={})
        def obtain(label,k):
            name,r=names(label,k)
            return read(d/f"{n}-{name}-{r}.json")
        for label,order in plan(n):
            c["loads"].append(read(d/f"host-{n}-{label}.json"))
            c["rows"].append({k:obtain(label,k) for k in order})
        for k in "ABV":
            m=c["audit"][k]=obtain("audit",k)
            c["replay"][k]=replay_one(d,m,rad,bdf)
        report["summary"][n],start=verify(n,c,start)
        if n==4096:
            for k,(rc,j) in CONTROLS.items():
                m=obtain("ctrl",k)
                check(m["role"]==k and m["label"]=="ctrl" and m["code"]==rc and m["cells"]==n and
                      m["shadow"] is True and m["join_after"]==j and m["connections"]=="1" and
                      m["profile_sha"] is None and (m["rtol"],m["atol"],m["target"])==(RT,AT,TARGET),
                      "control")
                if rc:
                    check(m["fallback"] and m["launches"]==int(rc==-92) and
                          all(m[t]==c["audit"]["A"][t] for t in SAME),"rollback")
                else:
                    check(m["gpu"] and m["prefix_prev_rejected"]==1,"rejection")
                report["controls"][k]=dict(row=m,replay=fault(d,m,rad,bdf))
        data=json.dumps(c,separators=(",",":"),allow_nan=False).encode()+b"\n"
        (a.report/f"{n}.json").write_bytes(data)
        report["files"][n]=sha(data)
    (a.report/"COLD.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=parser()
    p.add_argument("--report",type=Path,required=True)
    review(p.parse_args())
