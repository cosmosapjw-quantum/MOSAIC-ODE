"""Check the independent refinement and time-separated legacy control."""
from pathlib import Path

import numpy as np

from benchmarks.p56_campaign import check, digest, save, sha
from benchmarks.p56_review import read, verify_join
from benchmarks.p57_campaign import CAL, VALID, paths
from benchmarks.p57_refine import REPEAT, SMALL, files, options
from benchmarks.p57_review import budget, compare, replay_one, route, verify_cell


def verify_repeat(rows, primary):
    old = primary["audit"]["S"]
    costs = budget(8192,primary["c"])
    for i,(block,order) in enumerate(zip(rows,REPEAT,strict=True)):
        check(set(block)==set(order),"repeat arms")
        for role,m in block.items():
            check(m["label"]==f"r{i}" and m["role"]==role and m["cells"]==8192
                  and m["shadow"] is False and m["end_ns"]-m["start_ns"]==m["outer_ns"]
                  and m["ns"] < m["outer_ns"] <= 120_000_000_000, "repeat input")
            if role=="O":
                check(m["mode"]=="train" and m["gpu"]==1 and m["prefix_accepted"]==4 and
                      m["paid_ns"]==m["gpu_hi"]==m["cpu_lo"]==0, "legacy")
                # The original forced CLI has no profile argument in use.
                verify_join({"profile_sha": None, **m})
                ref=old
            else:
                route(m,costs)
                ref=primary["audit"]["B" if m["gpu"] else "A"]
            check(all(m[k]==ref[k] for k in ("y_sha","hash","output_sha","errors","gap",
                      "rtol","atol","target","accepted","rejected","max_eta","packet","echo")),
                  "unmatched repeat")
    return {role:compare(rows,role) for role in ("O","V")}


def review(a):
    pins=read(a.out/"inputs.json")
    check(pins["files"]==read(a.out/"done.json")["files"]==files(a),"build drift")
    legacy=read(a.old_report)["inputs"]["files"]
    check(all(legacy[p.name]==digest(p) for p in (a.old_binary,a.old_lib)), "legacy drift")
    original=read(a.report_primary)
    primary=original["cells"]["8192"]
    for k in ("cohort57","p57.so","8192-Radau.npy","8192-BDF.npy","p57_campaign.py"):
        check(pins["files"][k]==original["inputs"]["files"][k],"new pins")
    seal=read(a.out/"freeze.json")
    report=dict(inputs=pins,done=read(a.out/"done.json"),cells={},repeat=[],release_eligible=False)
    end=max(m["end_ns"] for m in original["cells"]["16384"]["v"][-1].values())
    count=0
    for stage,grids,orders in (("c",SMALL,CAL),("v",SMALL,VALID),("r",(8192,),REPEAT)):
        for n in grids:
            if stage=="r":
                blocks=report["repeat"]
                report["repeat_load"]=read(a.out/"load-r-8192.json")
            else:
                c=report["cells"].setdefault(str(n),dict(d=[],c=[],v=[],loads={},audit={},replay={}))
                c["loads"][stage]=read(a.out/f"load-{stage}-{n}.json")
                blocks=c[stage]
            for i,order in enumerate(orders):
                row={}
                for role in order:
                    m=row[role]=read(a.out/f"{n}-{stage}{i}-{role}.json")
                    check(end<m["start_ns"]<m["end_ns"],"time order")
                    end=m["end_ns"]
                    count+=1
                blocks.append(row)
    check(count==48,"denominator")
    line=budget(8192,primary["c"])[4]
    check(line==(a.out/"8192.profile").read_bytes()==(a.primary/"8192.profile").read_bytes()
          and sha(line)==seal["8192"],"prior gate")
    report["summary"]=verify_repeat(report["repeat"],primary)
    for n in SMALL:
        c=report["cells"][str(n)]
        line=budget(n,c["c"])[4]
        check(line==(a.out/f"{n}.profile").read_bytes() and seal[str(n)]==sha(line),"profile")
        rad,bdf=(np.load(p,mmap_mode="r") for p in paths(a,n))
        y=np.column_stack([1+np.sin(2*np.pi*np.arange(1,n+1)/(n+1)),np.full(n,3)]).ravel()
        check(rad.shape==bdf.shape==(101,2*n) and np.max(abs(y-rad[0]))<1e-14 and
              np.array_equal(rad[0],bdf[0]),"initial state")
        for r in "ABV":
            m=c["audit"][r]=read(a.out/f"{n}-audit-{r}.json")
            c["replay"][r]=replay_one(a.out,m,rad,bdf)
        c["summary"]=verify_cell(n,c)
    checks=[v for c in report["cells"].values() for v in c["replay"].values()]
    report.update(timed=count,ledgers=len(checks),accepted=sum(x["audited_accept_count"] for x in checks),
                  rejected=sum(x["audited_reject_count"] for x in checks),
                  false_acceptances=sum(x["false_acceptances"] for x in checks))
    return report


if __name__=="__main__":
    p=options()
    p.add_argument("--report_primary",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    args=p.parse_args()
    save(args.report,review(args))
