"""Idle-GPU diagnostic sub-phase profiler for cold CUDA initialization (M10Q-N06).

Measures fresh cold-process initialization sub-phases strictly for engineering
diagnosis (never freezes routing constants or substitutes for dedicated-host
Branch B calibration):
  1. `libcudart` sub-phases (`dlopen`, `cudaGetDevice`, `cudaDeviceGetAttribute`,
     first context creation via `cudaStreamCreateWithFlags`, `cudaMallocHost` x2,
     `cudaMalloc` x25, teardown) vs single consolidated allocation.
  2. `libmosaic_cuda_fast.so` cold `first_workspace_create_ms` vs same-PID warm
     `second_workspace_create_ms` for both `(1024, 0, 101)` and `(0, 1024, 101)`.
  3. `CUDA_MODULE_LOADING=EAGER` vs `LAZY` cold `dlopen + workspace_create`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
N06_DIR = ROOT / "research/mosaic_v10q_qualification/N06"
OUT_PATH = N06_DIR / "COLD_INIT_PROFILE.json"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
REPEATS = 5


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_host_detailed() -> dict[str, Any]:
    load_raw = Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    load_vals = [float(x) for x in load_raw.split()[:3]]
    gpu_apps_raw = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    gpu_apps = [line.strip() for line in gpu_apps_raw.splitlines() if line.strip()]
    gpu_info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,persistence_mode,pstate,temperature.gpu,clocks.sm,clocks.mem,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    dedicated = (load_vals[0] < 1.0) and (load_vals[1] < 1.0) and (len(gpu_apps) == 0)
    return {
        "loadavg_1m": load_vals[0],
        "loadavg_5m": load_vals[1],
        "loadavg_15m": load_vals[2],
        "loadavg_raw": load_raw,
        "nproc": os.cpu_count() or 1,
        "competing_gpu_apps": gpu_apps,
        "competing_gpu_app_count": len(gpu_apps),
        "gpu_info": gpu_info,
        "dedicated_predicate": "loadavg_1m < 1.0 and loadavg_5m < 1.0 and competing_gpu_apps == 0",
        "host_class": "dedicated_host" if dedicated else "shared_host",
        "host_dedicated": bool(dedicated),
    }


def _summarize(samples: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = list(samples[0].keys())
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [s[k] for s in samples]
        out[k] = {
            "median": round(statistics.median(vals), 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }
    return out


def _run_libcudart_subphases() -> dict[str, Any]:
    probe = r"""
import ctypes, json, time
t0 = time.perf_counter()
cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so")
t1 = time.perf_counter()

dev = ctypes.c_int(0)
t_a = time.perf_counter()
rc = cudart.cudaGetDevice(ctypes.byref(dev))
t_b = time.perf_counter()
assert rc == 0, rc

val = ctypes.c_int(0)
t_c = time.perf_counter()
rc = cudart.cudaDeviceGetAttribute(ctypes.byref(val), 16, 0)
t_d = time.perf_counter()
assert rc == 0, rc

stream = ctypes.c_void_p()
cudart.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
t_e = time.perf_counter()
rc = cudart.cudaStreamCreateWithFlags(ctypes.byref(stream), 1)
t_f = time.perf_counter()
assert rc == 0, rc

h1 = ctypes.c_void_p()
h2 = ctypes.c_void_p()
cudart.cudaMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
t_g = time.perf_counter()
assert cudart.cudaMallocHost(ctypes.byref(h1), 9000) == 0
assert cudart.cudaMallocHost(ctypes.byref(h2), 830000) == 0
t_h = time.perf_counter()

cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cudart.cudaFree.argtypes = [ctypes.c_void_p]
ptrs = [ctypes.c_void_p() for _ in range(25)]
t_i = time.perf_counter()
for p in ptrs:
    assert cudart.cudaMalloc(ctypes.byref(p), 32768) == 0
t_j = time.perf_counter()

cudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
cudart.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
for p in ptrs:
    cudart.cudaFree(p)
cudart.cudaFreeHost(h1)
cudart.cudaFreeHost(h2)
cudart.cudaStreamDestroy(stream)
t_k = time.perf_counter()

# Warm consolidated single-allocation comparison
hs = ctypes.c_void_p()
ds = ctypes.c_void_p()
t_l = time.perf_counter()
assert cudart.cudaMallocHost(ctypes.byref(hs), 840000) == 0
t_m = time.perf_counter()
assert cudart.cudaMalloc(ctypes.byref(ds), 25 * 32768) == 0
t_n = time.perf_counter()
cudart.cudaFree(ds)
cudart.cudaFreeHost(hs)

print(json.dumps({
    "dlopen_cudart_ms": (t1 - t0) * 1e3,
    "cudaGetDevice_cuInit_ms": (t_b - t_a) * 1e3,
    "cudaDeviceGetAttribute_ms": (t_d - t_c) * 1e3,
    "first_ctx_cudaStreamCreate_ms": (t_f - t_e) * 1e3,
    "cudaMallocHost_2x_ms": (t_h - t_g) * 1e3,
    "cudaMalloc_25x_ms": (t_j - t_i) * 1e3,
    "teardown_ms": (t_k - t_j) * 1e3,
    "single_alloc_cudaMallocHost_1x_ms": (t_m - t_l) * 1e3,
    "single_alloc_cudaMalloc_1x_ms": (t_n - t_m) * 1e3,
}))
"""
    samples = [
        json.loads(subprocess.check_output([sys.executable, "-B", "-c", probe], text=True))
        for _ in range(REPEATS)
    ]
    return {"repeats": REPEATS, "summary_ms": _summarize(samples), "raw_samples_ms": samples}


def _run_fast_cuda_cold_vs_warm(
    max_rodas: int, max_erk: int, module_loading: str | None = None
) -> dict[str, Any]:
    probe = f"""
import ctypes, json, time
class WorkCounters(ctypes.Structure):
    _fields_ = [(f"f{{i}}", ctypes.c_uint64) for i in range(26)]
class TrajApi(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("library_abi_version", ctypes.c_void_p),
        ("workspace_create", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(WorkCounters), ctypes.POINTER(ctypes.c_void_p))),
        ("workspace_destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(WorkCounters))),
        ("pad", ctypes.c_ubyte * 512),
    ]
t0 = time.perf_counter()
lib = ctypes.CDLL({str(CUDA_LIB)!r})
t1 = time.perf_counter()
api = TrajApi(abi_version=1, struct_size=ctypes.sizeof(TrajApi))
rc_api = lib.mosaic_get_fast_cuda_traj_api_v1(ctypes.byref(api))
t2 = time.perf_counter()
assert rc_api == 0, rc_api
wc = WorkCounters()
ws1 = ctypes.c_void_p()
assert api.workspace_create({max_rodas}, {max_erk}, 101, ctypes.byref(wc), ctypes.byref(ws1)) == 0
t3 = time.perf_counter()
ws2 = ctypes.c_void_p()
assert api.workspace_create({max_rodas}, {max_erk}, 101, ctypes.byref(wc), ctypes.byref(ws2)) == 0
t4 = time.perf_counter()
api.workspace_destroy(ws2, ctypes.byref(wc))
api.workspace_destroy(ws1, ctypes.byref(wc))
t5 = time.perf_counter()
print(json.dumps({{
    "dlopen_fast_cuda_ms": (t1 - t0) * 1e3,
    "get_traj_api_ms": (t2 - t1) * 1e3,
    "first_workspace_create_ms": (t3 - t2) * 1e3,
    "second_workspace_create_ms": (t4 - t3) * 1e3,
    "workspace_destroy_both_ms": (t5 - t4) * 1e3,
}}))
"""
    env = dict(os.environ)
    if module_loading is not None:
        env["CUDA_MODULE_LOADING"] = module_loading
    samples = [
        json.loads(subprocess.check_output([sys.executable, "-B", "-c", probe], env=env, text=True))
        for _ in range(REPEATS)
    ]
    summary = _summarize(samples)
    first_med = summary["first_workspace_create_ms"]["median"]
    second_med = summary["second_workspace_create_ms"]["median"]
    return {
        "max_dim_rodas5p": max_rodas,
        "max_dim_erk2d": max_erk,
        "max_outputs": 101,
        "cuda_module_loading": module_loading or "default",
        "repeats": REPEATS,
        "primary_context_share_of_first_create": round(1.0 - (second_med / max(1e-9, first_med)), 6),
        "summary_ms": summary,
        "raw_samples_ms": samples,
    }


def _verify_profile(data: dict[str, Any]) -> None:
    assert data["plan_id"] == "MOSAIC-V10Q-QUALIFICATION-20261226"
    assert data["node_id"] == "M10Q-N06"
    assert data["diagnostic_only"] is True
    assert data["official_cost_calibration_valid"] is False
    assert data["routing_policy_frozen"] is False
    assert data["host_check_start"]["competing_gpu_app_count"] == 0
    assert data["host_check_end"]["competing_gpu_app_count"] == 0
    for key in ("rodas5p_1024", "erk2d_1024"):
        entry = data["fast_cuda_companion_cold_vs_warm"][key]
        assert entry["summary_ms"]["second_workspace_create_ms"]["median"] < 5.0
        assert entry["primary_context_share_of_first_create"] > 0.90
    for mode in ("EAGER", "LAZY"):
        entry = data["module_loading_mode_comparison"][mode]
        assert entry["repeats"] == REPEATS
        assert entry["primary_context_share_of_first_create"] > 0.90


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        data = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        _verify_profile(data)
        print("VERIFY COLD_INIT_PROFILE OK")
        return

    host_start = check_host_detailed()
    if host_start["competing_gpu_app_count"] != 0:
        raise RuntimeError(f"GPU not idle: {host_start['competing_gpu_apps']}")

    profile = {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N06",
        "diagnostic_only": True,
        "official_cost_calibration_valid": False,
        "routing_policy_frozen": False,
        "note": "Idle-GPU cold CUDA initialization sub-phase breakdown. Host CPU loadavg remained shared_host so values are engineering diagnostics only and never freeze routing constants.",
        "cuda_lib_path": str(CUDA_LIB.relative_to(ROOT)),
        "cuda_lib_sha256": _sha256_file(CUDA_LIB),
        "host_check_start": host_start,
        "libcudart_subphases": _run_libcudart_subphases(),
        "fast_cuda_companion_cold_vs_warm": {
            "rodas5p_1024": _run_fast_cuda_cold_vs_warm(1024, 0),
            "erk2d_1024": _run_fast_cuda_cold_vs_warm(0, 1024),
        },
        "module_loading_mode_comparison": {
            "EAGER": _run_fast_cuda_cold_vs_warm(0, 1024, module_loading="EAGER"),
            "LAZY": _run_fast_cuda_cold_vs_warm(0, 1024, module_loading="LAZY"),
        },
        "host_check_end": check_host_detailed(),
    }
    _verify_profile(profile)
    N06_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print("WROTE", OUT_PATH)
    print(
        "LIBCUDART_MEDIAN_MS:",
        {k: v["median"] for k, v in profile["libcudart_subphases"]["summary_ms"].items()},
    )
    for k, entry in profile["fast_cuda_companion_cold_vs_warm"].items():
        print(
            f"FAST_CUDA {k}: first={entry['summary_ms']['first_workspace_create_ms']['median']:.3f}ms "
            f"second={entry['summary_ms']['second_workspace_create_ms']['median']:.3f}ms "
            f"ctx_share={entry['primary_context_share_of_first_create']:.4f}"
        )
    for mode, entry in profile["module_loading_mode_comparison"].items():
        print(
            f"MOD_LOAD {mode}: dlopen={entry['summary_ms']['dlopen_fast_cuda_ms']['median']:.3f}ms "
            f"first_ws={entry['summary_ms']['first_workspace_create_ms']['median']:.3f}ms"
        )


if __name__ == "__main__":
    main()
