"""Driver-only primary context timing. No IVP or warm-context credit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


def design():
    return [(i, mode) for i in range(8)
            for mode in (("default", "lazy") if i % 2 == 0 else ("lazy", "default"))]


def measure(exe, path):
    if os.getenv("CUDA_FORCE_PRELOAD_LIBRARIES") is not None:
        raise ValueError("default preload required")
    binary = hashlib.sha256(exe.read_bytes()).hexdigest()
    with path.open("x") as out:
        for block, mode in design():
            env = os.environ.copy()
            if mode == "lazy":
                env["CUDA_FORCE_PRELOAD_LIBRARIES"] = "0"
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.free",
                    "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
            with tempfile.TemporaryDirectory() as cache:
                env["CUDA_CACHE_PATH"] = cache
                stamp, start = time.time_ns(), time.perf_counter_ns()
                data = subprocess.check_output([str(exe.resolve())], timeout=30, env=env)
                elapsed = time.perf_counter_ns() - start
            print(json.dumps(dict(json.loads(data), block=block, mode=mode, gpu=gpu,
                  load=os.getloadavg(), binary=binary, process_ns=elapsed, utc_ns=stamp)),
                  file=out, flush=True)


def analyze(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    keys = ("init", "get", "retain", "bind", "stream", "release", "to_stream", "process_ns")
    end = 0
    for r, key in zip(rows, design(), strict=True):
        if ((r["block"], r["mode"]) != key or r["binary"] != rows[0]["binary"]
                or r["utc_ns"] < end or r["active_before"] != 0
                or not all(type(r[k]) is int and r[k] > 0 for k in keys)
                or sum(r[k] for k in keys[:5]) != r["to_stream"]
                or r["process_ns"] < r["to_stream"] + r["release"]):
            raise ValueError("driver evidence mismatch")
        end = r["utc_ns"] + r["process_ns"]
    result = {}
    for mode in ("default", "lazy"):
        group = [r for r in rows if r["mode"] == mode]
        result[mode] = {k: statistics.median(r[k] for r in group)/1e6 for k in keys}
        result[mode]["min_to_stream_ms"] = min(r["to_stream"] for r in group)/1e6
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--exe", type=Path)
    args = p.parse_args()
    if args.exe:
        measure(args.exe, args.path)
    print(json.dumps(analyze(args.path), indent=2))
