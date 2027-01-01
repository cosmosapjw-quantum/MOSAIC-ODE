"""Independent process-clock, policy and full-trajectory checks for P57."""
from statistics import median
from pathlib import Path

import numpy as np

from benchmarks.p56_campaign import check, digest, save, sha
from benchmarks.p56_review import read
from benchmarks.p56_replay import replay57
from benchmarks.p57_campaign import (ABLATE, AT, CAL, GRIDS, ROLES, RT, TARGET,
                                      VALID, identity, parser, paths)
from benchmarks.qualification import errors, matching


def budget(n, training):
    check(len(training)==3, "calibration count")
    lo = min(row["A"]["outer_ns"] for row in training)
    hi = max(row["B"]["outer_ns"]-row["B"]["prefix_ns"] for row in training)
    gate = training[0]["B"]["gate_hash"]
    join = min(160, 4+10**6//n)
    b = f"p57v1 {n} {RT} {AT} 3 {gate} {join} 5 {lo} {hi}\n".encode()
    return lo,hi,gate,join,b


def route(m, costs, numerator=5):
    n,r = m["cells"],m["role"]
    lo,hi,gate,join,b = costs
    parts = ("setup_ns","h2d_ns","kernel_ns","d2h_ns","release_ns","close_ns")
    boot = ("boot_start","boot_loaded","boot_ready","work_start","work_end","joined_ns",
            "dl_ns","overlap_ns")
    for k in parts+boot+("start_ns","end_ns","outer_ns","ns","prefix_ns","paid_ns","cpu_lo",
            "gpu_hi","selected","gpu","launches","capacity","blocks","gpu_accepted",
            "prefix_accepted","prefix_rejected","accepted","rejected","join_after","gate_hash",
            "packet","echo","hash","code","fallback","pivots_fallback","gate_num","gate_den"):
        check(type(m[k]) is int and m[k]>=0,"noninteger "+k)
    check(0<m["ns"]<m["outer_ns"]==m["end_ns"]-m["start_ns"]<=120_000_000_000,"clock")
    check(m["gate_num"]==numerator and m["gate_den"]==5 and m["connections"]==(None if r=="D" else "1"),
          "design or connection")
    check(m["mode"]==ROLES[r] and not (m["code"] or m["fallback"] or m["pivots_fallback"])
          and m["max_eta"]<=1e-11 and m["accepted"]>=100, "route failure")
    if r=="V":
        check(m["profile_sha"]==sha(b) and (m["cpu_lo"],m["gpu_hi"])==(lo,hi) and
              m["prefix_ns"]<=m["paid_ns"]<=m["ns"], "budget")
        select = int(5*(m["paid_ns"]+hi)<=numerator*lo)
    else:
        check(not (m["paid_ns"] or m["cpu_lo"] or m["gpu_hi"]) and m["profile_sha"] is None,
              "unexpected costs")
        select = int(r!="A")
    check(m["selected"]==m["gpu"]==m["launches"]==select, "policy")
    point = 0 if r=="A" else join if select and r in ("B","V") else 4
    check(m["join_after"]==m["prefix_accepted"]==point and m["gate_hash"]==(gate if point else 0)
          and (0<m["prefix_ns"]<m["ns"] if point else m["prefix_ns"]==0), "gate or join")
    if not select:
        check(not any(m[k] for k in parts+boot+("echo","gpu_accepted","capacity","blocks")),
              "device work without selection")
        return
    check(m["gpu_accepted"]==m["accepted"]-point>0 and m["echo"]==m["packet"] and
          m["blocks"]==(n+127)//128<=m["capacity"],"device")
    check(max(m["prefix_ns"],m["paid_ns"])<=m["boot_start"]<m["boot_loaded"]<m["boot_ready"]
          <=m["joined_ns"] and m["dl_ns"]==m["boot_loaded"]-m["boot_start"], "bootstrap")
    check(all(m[k]>0 for k in parts) and m["joined_ns"]+sum(m[k] for k in parts)<=m["ns"],
          "timeline")
    if point>4:
        check(max(m["prefix_ns"],m["paid_ns"])<=m["work_start"]<m["work_end"]<=m["joined_ns"],
              "parallel CPU interval")
    else:
        check(m["work_start"]==m["work_end"]==0,"serial")
    check(m["overlap_ns"]==max(0,min(m["work_end"],m["boot_ready"])-
                               max(m["work_start"],m["boot_loaded"])), "overlap")


def initial(m):
    return m["boot_ready"]-m["boot_loaded"]+m["setup_ns"]


def compare(rows, r):
    a=[pair["A"]["outer_ns"] for pair in rows]
    b=[pair[r]["outer_ns"] for pair in rows]
    gpu=sum(pair[r]["gpu"] for pair in rows)
    return dict(cpu_ns=median(a),other_ns=median(b),speedup=median(a)/median(b),
                wins=sum(x>y for x,y in zip(a,b,strict=True)),gpu=gpu,
                worst=max(b)/min(a),strict_08=gpu==len(b) and 5*max(b)<=4*min(a),
                observed=gpu==len(b) and median(a)>median(b))


def verify_cell(n,c):
    costs=budget(n,c["c"])
    lo,hi,gate,join,b=costs
    same=("hash","output_sha","errors","gap","accepted","rejected","max_eta","y_sha")
    for stage,orders in (("d",ABLATE if n in (8192,16384) else ()),("c",CAL),("v",VALID)):
        for i,(row,order) in enumerate(zip(c[stage],orders,strict=True)):
            check(set(row)==set(order),"block")
            for role in order:
                m=row[role]
                check(m["label"]==f"{stage}{i}" and m["role"]==role and m["cells"]==n and
                      m["shadow"] is False and m["rtol"]==RT and m["atol"]==AT and
                      m["target"]==TARGET,"row")
                route(m,costs)
                origin = ("S" if role in "DS" else "B") if m["gpu"] else "A"
                reference = c["audit"][origin]
                check(all(m[f]==reference[f] for f in same),"unbound "+role)
                if m["gpu"]:
                    check(all(m[f]==reference[f] for f in ("packet","prefix_hash","prefix_t",
                          "prefix_prev","prefix_prev_rejected","prefix_h","prefix_next",
                          "prefix_rejected","gpu_accepted","echo","capacity")), "unbound PI")
                elif role=="V":
                    abstain=c["audit"]["V"]
                    check(not abstain["gpu"] and m["prefix_hash"]==gate and
                          all(m[f]==abstain[f] for f in ("packet","prefix_t","prefix_prev",
                              "prefix_prev_rejected","prefix_h","prefix_next","prefix_rejected")),
                          "unbound abstention checkpoint")
                a = c["audit"]["A"]
                check(a["y_sha"]==m["y_sha"] and a["gap"]==m["gap"] and
                      all(matching(TARGET,*v) for v in zip(a["errors"],m["errors"],m["gap"],
                                                          strict=True)), "unmatched")
    check(set(c["audit"])==set("ABV"+("S" if c["d"] else "")), "audit set")
    for role,m in c["audit"].items():
        check(m["label"]=="audit" and m["role"]==role and m["cells"]==n and
              m["shadow"] is True and m["rtol"]==RT and m["atol"]==AT and
              m["target"]==TARGET,"audit design")
        route(m,costs)
    report = {r:compare(c["v"],r) for r in ("B","V")}
    report.update(strict_policy_votes=sum(5*(pair["V"]["paid_ns"]+hi)<=4*lo for pair in c["v"]),
                  overruns=sum(pair["B"]["outer_ns"]-pair["B"]["prefix_ns"]>hi for pair in c["v"]),
                  auto_overruns=sum(pair["V"]["gpu"] and pair["V"]["outer_ns"]-
                                     pair["V"]["paid_ns"]>hi for pair in c["v"]),
                  cpu_below=sum(pair["A"]["outer_ns"]<lo for pair in c["v"]),
                  setup=median(initial(row["B"]) for row in c["v"]),
                  overlap=median(row["B"]["overlap_ns"] for row in c["v"]))
    if c["d"]:
        report["serial"]={r:dict(init=median(initial(p[r]) for p in c["d"]),
                                 outer=median(p[r]["outer_ns"] for p in c["d"])) for r in "DS"}
    return report


def replay_one(d,m,rad,bdf):
    p=d/m["ledger"]
    check(p==d/f"{m['cells']}-{m['label']}-{m['role']}.ledger" and p.parent==d and
          digest(p)==m["ledger_sha"] and
          digest(p.with_suffix(".out"))==m["output_sha"] and sha(rad[0].tobytes())==m["y_sha"],
          "ledger or output changed")
    out=np.fromfile(p.with_suffix(".out"),dtype="<f8").reshape(rad.shape)
    check(errors(out,rad)==m["errors"] and errors(bdf,rad)==m["gap"],"error drift")
    r=replay57(rad[0],out,p,m,RT,AT)
    print(m["cells"],m["role"],r["passed"],r["examples"],flush=True)
    check(r["passed"] and r["outputs"]==101 and not r["false_acceptances"],"replay")
    return r


def review(a):
    d=a.out
    inputs=read(d/"inputs.json")
    check(inputs["files"]==identity(a)==read(d/"done.json")["files"],"identity drift")
    seal=read(d/"freeze.json")
    report=dict(inputs=inputs,done=read(d/"done.json"),cells={},controls={},release_eligible=False)
    cells=report["cells"]
    end=0
    count=0
    for stage,orders in (("d",ABLATE),("c",CAL),("v",VALID)):
        for n in ((8192,16384) if stage=="d" else GRIDS):
            c=cells.setdefault(str(n),dict(d=[],c=[],v=[],loads={},audit={},replay={}))
            c["loads"][stage]=read(d/f"load-{stage}-{n}.json")
            for i,order in enumerate(orders):
                row={}
                for role in order:
                    m=row[role]=read(d/f"{n}-{stage}{i}-{role}.json")
                    check(end<m["start_ns"]<m["end_ns"],"time order")
                    end=m["end_ns"]
                    count+=1
                c[stage].append(row)
    check(count==124,"denominator")
    for n in GRIDS:
        c=cells[str(n)]
        line=budget(n,c["c"])[4]
        check(line==(d/f"{n}.profile").read_bytes() and seal[str(n)]==sha(line),"profile")
        rad,bdf=(np.load(p,mmap_mode="r") for p in paths(a,n))
        y=np.column_stack([1+np.sin(2*np.pi*np.arange(1,n+1)/(n+1)),np.full(n,3)]).ravel()
        check(rad.shape==bdf.shape==(101,2*n) and np.max(abs(y-rad[0]))<1e-14 and
              np.array_equal(rad[0],bdf[0]),"initial state")
        for r in ("ABV"+("S" if c["d"] else "")):
            m=c["audit"][r]=read(d/f"{n}-audit-{r}.json")
            check(m["label"]=="audit" and m["role"]==r and m["shadow"] is True and
                  m["cells"]==n and m["rtol"]==RT and m["atol"]==AT,"shadow")
            c["replay"][r]=replay_one(d,m,rad,bdf)
        c["summary"]=verify_cell(n,c)
        if n==4096:
            for role,label,rc,join in (("drop","discard",-92,4),("missing","missing",-90,4),
                                       ("reject","rejection",0,0),("async_missing","async_missing",-90,160)):
                m=read(d/f"{n}-{label}-{role}.json")
                check(m["label"]==label and m["role"]==role and m["mode"]==ROLES[role]
                      and m["shadow"] is True and m["cells"]==4096 and m["target"]==TARGET
                      and m["rtol"]==RT and m["atol"]==AT and m["code"]==rc
                      and m["join_after"]==join and m["connections"]=="1" and
                      m["profile_sha"] is None,"fault")
                if rc:
                    check(m["fallback"] and m["launches"]==int(rc==-92) and
                          all(m[k]==c["audit"]["A"][k] for k in ("hash","output_sha")),"rollback")
                else:
                    check(m["gpu"] and m["prefix_prev_rejected"]==1,"rejection")
                report["controls"][role]=dict(row=m,replay=replay_one(d,m,rad,bdf))
    audits=[z for c in cells.values() for z in c["replay"].values()]+[
            z["replay"] for z in report["controls"].values()]
    check(len(audits)==24,"missing shadows")
    report.update(timed=count,ledgers=len(audits),accepted=sum(x["audited_accept_count"] for x in audits),
                  rejected=sum(x["audited_reject_count"] for x in audits),
                  false_acceptances=sum(x["false_acceptances"] for x in audits))
    return report


if __name__=="__main__":
    p=parser()
    p.add_argument("--report",type=Path,required=True)
    args=p.parse_args()
    save(args.report,review(args))
