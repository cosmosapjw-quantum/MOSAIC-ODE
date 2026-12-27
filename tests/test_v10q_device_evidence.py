"""M10Q-N05 device evidence, ABI isolation, exact-h, graph parity, and sanitizer verification tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
N05_DIR = ROOT / "research/mosaic_v10q_qualification/N05"


def test_n05_evidence_json_and_sanitizer_matrix() -> None:
    device = json.loads((N05_DIR / "DEVICE.json").read_text(encoding="utf-8"))
    san = json.loads((N05_DIR / "SANITIZER_SUMMARY.json").read_text(encoding="utf-8"))
    parity = json.loads((N05_DIR / "PARITY_ULP.json").read_text(encoding="utf-8"))

    assert device["pde_step_stats_sizeof_bytes"] == 40
    assert parity["identical_input_max_ulp"] <= 4
    assert parity["arena_nvrtc_parity_cupti_malloc_free"] == 0
    assert "arena_nvrtc_parity" in parity["cupti_scope_note"]
    assert parity["nvrtc_fast_ode"]["ptx_cache_repaired_hit"] == 1
    assert len(parity["nvrtc_fast_ode"]["trajectory_lines"]) >= 4

    assert san["execution_mode"] == "strictly_sequential_single_gpu"
    assert san["compute_sanitizer_passed"] == 18
    assert san["compute_sanitizer_total"] == 18
    assert all(r["passed"] for r in san["runs"])
    assert len(san["unmeasured_sanitizer_cells"]) >= 4
    assert any(r["tool"] == "initcheck" and r["target"] == "full_dim_pde_kernels" for r in san["runs"])
    assert any(r["tool"] == "racecheck" and r["target"] == "device_trajectory_kernels" for r in san["runs"])
    assert any(r["tool"] == "synccheck" and r["target"] == "graph_stream_check_nograph" for r in san["runs"])
    assert any(r["tool"] == "synccheck" and r["target"] == "libtorch_graph_epoch_nograph" for r in san["runs"])

    gd = device["cuda_graph_and_dyn_smem"]
    assert gd["vector_epoch_graph_on_vs_off_bitwise_identical"] is True
    assert gd["libtorch_graphepoch_on_vs_off_bitwise_identical"] is True
    assert gd["dyn_smem_pcr_on_equals_off"] is True
    assert "DESCENDING_WS_OK" in gd["descending_multi_workspace_regression"]
    by_tag = {r["kernel_path"]: r for r in gd["dyn_smem_launch_matrix"]}
    assert by_tag["smem_512"]["cooperative_launch"] == 0 and by_tag["smem_512"]["grid_blocks"] == 1
    assert by_tag["dyn_smem_1024"]["cooperative_launch"] == 0 and by_tag["dyn_smem_1024"]["grid_blocks"] == 1
    assert by_tag["dyn_smem_2048"]["cooperative_launch"] == 0 and by_tag["dyn_smem_2048"]["grid_blocks"] == 1
    assert by_tag["coop_4096"]["cooperative_launch"] == 1 and by_tag["coop_4096"]["grid_blocks"] >= 2

    replays = device["step_oracle_gpu_replays"]
    assert replays["arms_passed"] == "9/9"
    assert replays["total_audited_steps"] == 1402
    assert replays["total_false_acceptances"] == 0
    assert replays["arms"]["pcr_dyn_smem_1024"]["t0_shifted"] is True
    assert all(len(a["ledger_sha256"]) == 64 for a in replays["arms"].values())

    reload_ev = device["companion_runtime_reload_and_recovery"]
    assert len(reload_ev["companion_reload_checks"]) == 3
    assert (ROOT / reload_ev["log"]).is_file()


def test_n05_companion_abi_isolation_and_no_libtorch_leak() -> None:
    device = json.loads((N05_DIR / "DEVICE.json").read_text(encoding="utf-8"))
    libs = device["companion_libraries_relocatable"]
    cf = libs["libmosaic_cuda_fast.so"]
    nf = libs["libmosaic_nvrtc_fast.so"]
    mg = libs["libmosaic_gpu.so"]

    assert "$ORIGIN/" in cf["runpath"] and "$ORIGIN/" in nf["runpath"] and "$ORIGIN/" in mg["runpath"]
    assert cf["sym_count"] == 4
    assert not any("libtorch" in s.lower() or "libnvrtc" in s.lower() for s in cf["needed"])
    assert nf["sym_count"] == 1
    assert not any("libtorch" in s.lower() for s in nf["needed"])
    assert any("libnvrtc" in s.lower() for s in nf["needed"])
    assert any("libtorch" in s.lower() for s in mg["needed"])


def test_n05_cuda_fast_elf_symbols_and_no_leak() -> None:
    lib_path = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
    if not lib_path.is_file():
        if os.getenv("MOSAIC_REQUIRE_CUDA", "0") == "1":
            pytest.fail("MOSAIC_REQUIRE_CUDA=1 but libmosaic_cuda_fast.so missing")
        pytest.skip("build-cuda-verify/libmosaic_cuda_fast.so not built")
    syms = sorted(
        l.split()[2]
        for l in subprocess.check_output(["nm", "-D", "--defined-only", str(lib_path)], text=True).splitlines()
        if len(l.split()) >= 3
    )
    assert syms == [
        "mosaic_get_fast_cuda_api_v1",
        "mosaic_get_fast_cuda_pde_api_v1",
        "mosaic_get_fast_cuda_traj_api_v1",
        "mosaic_get_fast_cuda_vector_api_v1",
    ]
    ldd = subprocess.check_output(["ldd", str(lib_path)], text=True)
    assert "libtorch" not in ldd.lower()
    assert "libnvrtc" not in ldd.lower()


def test_n05_cuda_graph_disable_env_parity_live() -> None:
    lib_path = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
    if not lib_path.is_file():
        if os.getenv("MOSAIC_REQUIRE_CUDA", "0") == "1":
            pytest.fail("MOSAIC_REQUIRE_CUDA=1 but libmosaic_cuda_fast.so missing")
        pytest.skip("build-cuda-verify/libmosaic_cuda_fast.so not built")

    probe = (
        "import ctypes, json, struct, sys\n"
        "lib = ctypes.CDLL(sys.argv[1])\n"
        "class Bruss(ctypes.Structure):\n"
        "    _fields_ = [('alpha', ctypes.c_double), ('A', ctypes.c_double), ('B', ctypes.c_double)]\n"
        "class EpochCfg(ctypes.Structure):\n"
        "    _fields_ = [('dim', ctypes.c_int32), ('max_attempts', ctypes.c_int32), ('model_id', ctypes.c_int32), ('allow_graph', ctypes.c_int32), ('t0', ctypes.c_double), ('h0', ctypes.c_double), ('atol', ctypes.c_double), ('bparams', Bruss)]\n"
        "class EpochStats(ctypes.Structure):\n"
        "    _fields_ = [('t_final', ctypes.c_double), ('h_final', ctypes.c_double), ('max_residual', ctypes.c_double), ('attempts', ctypes.c_uint32), ('accepted', ctypes.c_uint32), ('accept_mask', ctypes.c_uint32), ('host_launches', ctypes.c_uint32), ('graph_used', ctypes.c_int32), ('reserved', ctypes.c_int32)]\n"
        "WS_CREATE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))\n"
        "WS_DESTROY = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)\n"
        "EPOCH_RUN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(EpochCfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(EpochStats), ctypes.c_void_p)\n"
        "class VecApi(ctypes.Structure):\n"
        "    _fields_ = [('abi_version', ctypes.c_uint32), ('struct_size', ctypes.c_uint32), ('library_abi_version', ctypes.c_void_p), ('ws_create', WS_CREATE), ('ws_destroy', WS_DESTROY)] + [(f'f{i}', ctypes.c_void_p) for i in range(11)] + [('epoch_run', EPOCH_RUN), ('res', ctypes.c_void_p * 5)]\n"
        "api = VecApi()\n"
        "api.abi_version = 1\n"
        "api.struct_size = ctypes.sizeof(VecApi)\n"
        "lib.mosaic_get_fast_cuda_vector_api_v1.argtypes = [ctypes.POINTER(VecApi)]\n"
        "lib.mosaic_get_fast_cuda_vector_api_v1.restype = ctypes.c_int\n"
        "assert lib.mosaic_get_fast_cuda_vector_api_v1(ctypes.byref(api)) == 0\n"
        "ws = ctypes.c_void_p()\n"
        "work = (ctypes.c_byte * 512)()\n"
        "assert api.ws_create(16, work, ctypes.byref(ws)) == 0\n"
        "y0 = (ctypes.c_double * 16)(*[1.0 + 0.0625 * i for i in range(16)])\n"
        "kd = (ctypes.c_double * 16)(*[10.0 + 5.0 * i for i in range(16)])\n"
        "yo = (ctypes.c_double * 16)()\n"
        "cfg = EpochCfg(dim=16, max_attempts=16, model_id=0, allow_graph=1, t0=0.0, h0=0.01, atol=1e-3)\n"
        "st = EpochStats()\n"
        "assert api.epoch_run(ws, ctypes.byref(cfg), y0, kd, yo, ctypes.byref(st), work) == 0\n"
        "api.ws_destroy(ws, work)\n"
        "hx = lambda x: struct.pack('<d', x).hex()\n"
        "print(json.dumps({'graph_used': st.graph_used, 'host_launches': st.host_launches, 'attempts': st.attempts, 'accepted': st.accepted, 'mask': st.accept_mask, 't': hx(st.t_final), 'h': hx(st.h_final), 'r': hx(st.max_residual), 'y': bytes(yo).hex()}))\n"
    )
    res = {}
    for flag in ("0", "1"):
        env = {**os.environ, "MOSAIC_DISABLE_CUDA_GRAPH": flag}
        out = subprocess.check_output([sys.executable, "-B", "-c", probe, str(lib_path)], env=env, text=True, timeout=30)
        res[flag] = json.loads(out.strip())
    assert res["0"]["graph_used"] == 1 and res["0"]["host_launches"] == 1
    assert res["1"]["graph_used"] == 0 and res["1"]["host_launches"] == 16
    for k in ("attempts", "accepted", "mask", "t", "h", "r", "y"):
        assert res["0"][k] == res["1"][k], f"graph ON vs OFF mismatch on {k}"


def test_n05_pde_step_stats_header_layout() -> None:
    hdr = (ROOT / "include/mosaic_ode/pde_cuda_kernels.hpp").read_text(encoding="utf-8")
    assert "int reserved_pad{0};" in hdr
    assert "static_assert(sizeof(PdeStepStats) == 40" in hdr
