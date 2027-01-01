"""New chronological cohort with an empirical one-jump reserve. No tuning."""
import json
from pathlib import Path

from benchmarks.p56_campaign import check, digest, sha, snapshot
from benchmarks.p57_campaign import run_arm, TARGET
from benchmarks.p58_campaign import CAL, VALID, RATIO, identity, parser, profile
from benchmarks.p58_risk import update
from benchmarks.qualification import matching

GRIDS = (4096,6144,8192,12288,16384)


def orders(n):
    for order in CAL+VALID:
        yield order if n==4096 else order.replace("O","")


def guarded(state,rows,num):
    # Add the largest previously observed absolute single-block residual
    # jump to the non-bridge reserve. Binding includes every previous pair.
    rs=[z["B"]["outer_ns"]-z["B"]["prefix_ns"] for z in rows]
    jump=max(abs(x-y) for x,y in zip(rs,rs[1:]))
    fields=profile(state,num).split()
    fields[10]=str(int(fields[10])+jump)
    return " ".join(fields)+"\n"


def run(a):
    d=a.out
    d.mkdir(exist_ok=False,parents=True)
    pins=identity(a)
    check(len(pins)==24 and len(set(pins.values()))==24,"ambiguous profile provenance")
    data=dict(pins=pins,driver=digest(Path(__file__)),cells={},release_eligible=False)
    for n in GRIDS:
        rows=[]
        state=None
        loads=[]
        for i,order in enumerate(orders(n)):
            row={}
            loads.append(snapshot())
            for k in order:
                tag=str(i)
                role=k
                mark=None
                if k in RATIO:
                    tag+=k
                    role="V"
                    line=guarded(state,rows,RATIO[k])
                    (d/f"{n}.profile").write_text(line)
                    mark=sha(line.encode())
                elif k=="O":
                    tag+="O"
                    role="B"
                opt=type(a)(**vars(a))
                if k=="O":
                    opt.library=a.old
                m=row[k]=run_arm(opt,n,role,tag,mark)
            for m in row.values():
                check(all(matching(TARGET,*v) for v in zip(m["errors"],
                      row["A"]["errors"],m["gap"],strict=True)),"accuracy")
            state=update(state,row["A"],row["B"])
            rows.append(row)
            print(n,i,*(f"{k}={m['outer_ns']//10**6}/{m['gpu']}" for k,m in row.items()),flush=True)
        check(identity(a)==pins,"binary drift")
        packed=dict(rows=rows,loads=loads)
        buf=(json.dumps(packed,allow_nan=False,separators=(",",":"))+"\n").encode()
        (d/f"{n}.json").write_bytes(buf)
        data["cells"][n]=sha(buf)
    (d/"GUARD.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    run(parser().parse_args())
