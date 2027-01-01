"""Odd terminal tile. Same IC, PI, checkpoint and full output in all three DSOs."""
import json
from pathlib import Path
import subprocess
import os
import tempfile
import numpy as np

from benchmarks.p56_campaign import sha, digest, check, save
from benchmarks.p57_campaign import RT, AT
from benchmarks.reaction_reference import problem


def check_tail(folder):
    n = 4095
    y = problem("brusselator",2*n)[0].astype("<f8").tobytes()
    exe = folder/"guard"
    results = dict(exe=digest(exe),ic=sha(y),runs=[])
    for lib in ("p57.so","p58.so","reg.so"):
        with tempfile.TemporaryDirectory() as dr:
            proc=subprocess.run([str(exe),"train",str(n),repr(RT),repr(AT),
                                 str(folder/lib),"-","-","160"],input=y,capture_output=True,
                env=dict(os.environ,CUDA_DEVICE_MAX_CONNECTIONS="1",CUDA_CACHE_PATH=dr),
                check=True,timeout=120)
        m=json.loads(proc.stderr)
        check(m["gpu"]==m["launches"]==1 and m["echo"]==m["packet"] and not m["code"] and
              m["join_after"]==160 and m["max_eta"]<=1e-11 and
              len(proc.stdout)==len(y)*101 and proc.stdout.startswith(y) and
              np.isfinite(np.frombuffer(proc.stdout,dtype="<f8")).all(),"odd tile")
        results["runs"].append(dict(lib=lib,sha=digest(folder/lib),meta=m,out=sha(proc.stdout)))
    runs=results["runs"]
    check(len({r["out"] for r in runs})==1 and all(len({r["meta"][k] for r in runs})==1
          for k in ("packet","hash","accepted","rejected","max_eta")),"odd PI mismatch")
    return results


if __name__=="__main__":
    save(Path("PARTIAL.json"),check_tail(Path("bin")))
