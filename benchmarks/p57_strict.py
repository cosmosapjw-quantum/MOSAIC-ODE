"""Time-separated 4/5 gate sensitivity study. No refitting or grid deletion."""
from pathlib import Path

import numpy as np

from benchmarks.p56_campaign import check,digest,save,sha,snapshot
from benchmarks.p56_review import read
from benchmarks.p57_campaign import GRIDS,paths,parser,run_arm
from benchmarks.p57_refine import SMALL
from benchmarks.p57_review import budget,compare,replay_one,route

GRIDS8=tuple(sorted(GRIDS+SMALL))
ORDERS=("AV","VA","VA","AV")


def fixed(c,n):
    lo,hi,gate,j,raw=budget(n,c["c"])
    fields=raw.decode().split()
    check(fields[-3]=="5","base gate")
    fields[-3]="4"
    return lo,hi,gate,j,(" ".join(fields)+"\n").encode()


def freeze(a,orig):
    pins={p.name:digest(p) for p in (a.binary,a.library,Path(__file__),
         Path(__file__).with_name("p57_campaign.py"),a.main,a.refined,
         *[p for n in GRIDS8 for p in paths(a,n)])}
    for src in orig:
        for k,h in src["inputs"]["files"].items():
            if k in pins:
                check(pins[k]==h,"input drift")
    return pins


def execute(a,orig,cells):
    a.out.mkdir(exist_ok=False,parents=True)
    pins=freeze(a,orig)
    seal={}
    for n in GRIDS8:
        path=a.out/f"{n}.profile"
        path.write_bytes(fixed(cells[str(n)],n)[4])
        seal[n]=digest(path)
    save(a.out/"pins.json",dict(files=pins,profiles=seal,start=snapshot()))
    for n in GRIDS8:
        for i,order in enumerate(ORDERS):
            row={r:run_arm(a,n,r,"s"+str(i),seal[n]) for r in order}
            print(n,order,row["V"]["gpu"],row["A"]["outer_ns"],row["V"]["outer_ns"],flush=True)
        save(a.out/f"{n}-load.json",snapshot())
    save(a.out/"done.json",dict(files=freeze(a,orig),end=snapshot()))
    for n in GRIDS8:
        run_arm(a,n,"V","audit",seal[n],True)


def inspect(a,orig,cells):
    pins=read(a.out/"pins.json")
    check(pins["files"]==freeze(a,orig)==read(a.out/"done.json")["files"],"input pins")
    out=dict(inputs=pins,cells={},release_eligible=False)
    end=max(row["end_ns"] for row in orig[1]["repeat"][-1].values())
    count=0
    for n in GRIDS8:
        c=cells[str(n)]
        costs=fixed(c,n)
        check(costs[4]==(a.out/f"{n}.profile").read_bytes()
              and pins["profiles"][str(n)]==sha(costs[4]),"refitted")
        audit=read(a.out/f"{n}-audit-V.json")
        check(audit["shadow"] is True and audit["role"]=="V" and audit["label"]=="audit" and
              audit["cells"]==n and audit["gate_den"]==5,"wrong audit")
        route(audit,costs,4)
        rad,bdf=(np.load(p,mmap_mode="r") for p in paths(a,n))
        replay=replay_one(a.out,audit,rad,bdf)
        rows=[]
        for i,order in enumerate(ORDERS):
            row={}
            for r in order:
                m=row[r]=read(a.out/f"{n}-s{i}-{r}.json")
                check(m["cells"]==n and m["role"]==r and m["label"]==f"s{i}" and not m["shadow"]
                      and end<m["start_ns"]<m["end_ns"],"block mismatch")
                end=m["end_ns"]
                route(m,costs,4 if r=="V" else 5)
                ref=c["audit"]["B" if m["gpu"] else "A"]
                check(all(m[k]==ref[k] for k in ("hash","output_sha","errors","y_sha","gap",
                      "accepted","rejected","max_eta","rtol","atol","target")),"accuracy")
                if r=="V":
                    check(all(m[k]==audit[k] for k in ("gpu","prefix_hash","packet","echo","prefix_t",
                          "prefix_prev","prefix_prev_rejected","prefix_next","prefix_h","gpu_accepted",
                          "prefix_rejected","hash","output_sha","rtol","atol","target")),"PI drift")
                count+=1
            rows.append(row)
        out["cells"][str(n)]=dict(rows=rows,summary=compare(rows,"V"),audit=audit,replay=replay,
                                  load=read(a.out/f"{n}-load.json"))
    check(count==64,"denominator")
    out.update(timed=count,ledgers=len(GRIDS8))
    return out


if __name__=="__main__":
    p=parser()
    p.add_argument("--main",type=Path,required=True)
    p.add_argument("--refined",type=Path,required=True)
    p.add_argument("--report",type=Path)
    args=p.parse_args()
    sources=[read(args.main),read(args.refined)]
    cells={**sources[0]["cells"],**sources[1]["cells"]}
    if args.report:
        save(args.report,inspect(args,sources,cells))
    else:
        execute(args,sources,cells)
