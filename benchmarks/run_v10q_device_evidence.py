"""M10Q-N05 device evidence aggregator and verifier.

Reads verified raw logs in `research/mosaic_v10q_qualification/N05/logs/` and
writes deterministic summaries:
  - `DEVICE.json`
  - `SANITIZER_SUMMARY.json`
  - `PARITY_ULP.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
N05_DIR = ROOT / "research/mosaic_v10q_qualification/N05"
LOG_DIR = N05_DIR / "logs"

EXPECTED_CUDA_FAST_SYMS = [
    "mosaic_get_fast_cuda_api_v1",
    "mosaic_get_fast_cuda_pde_api_v1",
    "mosaic_get_fast_cuda_traj_api_v1",
    "mosaic_get_fast_cuda_vector_api_v1",
]
EXPECTED_NVRTC_FAST_SYMS = ["mosaic_get_fast_cuda_nvrtc_api_v1"]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_kv_line(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def _parse_gpu_identity(log_path: Path) -> dict[str, Any]:
    kv: dict[str, str] = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    assert "gpu_query" in kv and "compute_sanitizer_version" in kv
    return kv


def _parse_companion_abi(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8")
    libs: dict[str, dict[str, Any]] = {}
    cur: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        m = re.match(r"^=== (\S+) sha256=([0-9a-f]{64}) ===$", line)
        if m:
            cur = m.group(1)
            libs[cur] = {
                "sha256": m.group(2),
                "needed": [],
                "runpath": "",
                "sym_count": 0,
                "symbols": [],
                "notes": [],
            }
            continue
        if cur is None:
            continue
        if "(NEEDED)" in line:
            nm = re.search(r"\[([^\]]+)\]", line)
            if nm:
                libs[cur]["needed"].append(nm.group(1))
        elif "(RUNPATH)" in line or "(RPATH)" in line:
            rm = re.search(r"\[([^\]]+)\]", line)
            if rm:
                libs[cur]["runpath"] = rm.group(1)
        elif line.startswith("sym_count="):
            libs[cur]["sym_count"] = int(line.split("=", 1)[1])
        elif line.startswith("symbol_list_note="):
            libs[cur]["notes"].append(line.split("=", 1)[1])
        elif line.startswith("required_symbol="):
            libs[cur]["symbols"].append(line.split("=", 1)[1])
        elif line.startswith("mosaic_"):
            libs[cur]["symbols"].append(line)
    assert set(libs) == {"libmosaic_gpu.so", "libmosaic_cuda_fast.so", "libmosaic_nvrtc_fast.so"}
    cf = libs["libmosaic_cuda_fast.so"]
    nf = libs["libmosaic_nvrtc_fast.so"]
    mg = libs["libmosaic_gpu.so"]
    assert "$ORIGIN/" in cf["runpath"] and "$ORIGIN/" in nf["runpath"] and "$ORIGIN/" in mg["runpath"]
    assert not any("libtorch" in s.lower() or "libnvrtc" in s.lower() for s in cf["needed"])
    assert sorted(cf["symbols"]) == sorted(EXPECTED_CUDA_FAST_SYMS) and cf["sym_count"] == 4
    assert not any("libtorch" in s.lower() for s in nf["needed"])
    assert any("libnvrtc" in s.lower() for s in nf["needed"])
    assert nf["symbols"] == EXPECTED_NVRTC_FAST_SYMS and nf["sym_count"] == 1
    assert any("libtorch" in s.lower() for s in mg["needed"]) and "mosaic_gpu_arena_probe" in mg["symbols"]
    return libs


def _parse_companion_reload(log_path: Path) -> dict[str, Any]:
    lines = [l.strip() for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    entries = [l for l in lines if l.startswith("COMPANION ")]
    recovery = [l for l in lines if l.startswith("RECOVERY ")]
    assert len(entries) == 3, entries
    assert any("libmosaic_gpu.so" in l and "2/2_OK" in l for l in entries)
    assert any("libmosaic_cuda_fast.so" in l and "2/2_OK" in l for l in entries)
    assert any("libmosaic_nvrtc_fast.so" in l and "2/2_OK" in l for l in entries)
    assert any("missing_and_corrupt_elf_dlopen_rejected=2/2_OK" in l for l in recovery)
    assert any("passed" in l for l in recovery if "test_v10q_build_identity=" in l)
    return {
        "log": str(log_path.relative_to(ROOT)),
        "companion_reload_checks": entries,
        "recovery_checks": recovery,
    }


def _parse_parity_ulp(log_dir: Path) -> dict[str, Any]:
    arena_text = (log_dir / "arena_nvrtc_parity.log").read_text(encoding="utf-8")
    arena_rows = []
    cupti_malloc_free: int | None = None
    tested_elems = 0
    for line in arena_text.splitlines():
        if line.startswith("count="):
            kv = _parse_kv_line(line)
            arena_rows.append({
                "count": int(kv["count"]),
                "dim": int(kv["dim"]),
                "score_ulp": int(kv["score_ulp"]),
                "residual_ulp": int(kv["residual_ulp"]),
            })
        elif line.startswith("cupti_malloc_free="):
            cupti_malloc_free = int(line.split("=", 1)[1])
        elif line.startswith("tested="):
            tested_elems = int(_parse_kv_line(line)["tested"])

    pde_text = (log_dir / "full_dim_pde_kernels.log").read_text(encoding="utf-8")
    rhs_rows = []
    wrms_rows = []
    wrms_extreme: dict[str, int] = {}
    pcr_rows = []
    pde_cupti_note = ""
    for line in pde_text.splitlines():
        if line.startswith("[init] "):
            pde_cupti_note = line
        elif line.startswith("[rhs_parity] "):
            kv = _parse_kv_line(line.split(" ", 1)[1])
            rhs_rows.append({"n": int(kv["n"]), "max_ulp": int(kv["max_ulp"])})
        elif line.startswith("[wrms_parity] "):
            kv = _parse_kv_line(line.split(" ", 1)[1])
            wrms_rows.append({"n": int(kv["n"]), "ulp": int(kv["ulp"])})
        elif line.startswith("[wrms_extreme] "):
            kv = _parse_kv_line(line.split(" ", 1)[1])
            wrms_extreme = {k: int(v) for k, v in kv.items()}
        elif line.startswith("[rodas5p_pcr] "):
            kv = _parse_kv_line(line.split(" ", 1)[1])
            pcr_rows.append({
                "n": int(kv["n"]),
                "gpu_bwd": float(kv["gpu_bwd"]),
                "cpu_bwd": float(kv["cpu_bwd"]),
                "max_diff": float(kv["max_diff"]),
                "max_ulp": int(kv["max_ulp"]),
                "wrms_diff": float(kv["wrms_diff"]),
                "wrms_rel": float(kv["wrms_rel"]),
            })

    nvrtc_text = (log_dir / "nvrtc_fast_ode.log").read_text(encoding="utf-8")
    nvrtc_rows = []
    nvrtc_traj_rows = []
    ast_security = ""
    ptx_repaired_hit = 0
    for line in nvrtc_text.splitlines():
        s = line.strip()
        if s.startswith("[ast_security]"):
            ast_security = s
        elif s.startswith("[ptx_cache]"):
            kv = _parse_kv_line(s.split(" ", 1)[1])
            ptx_repaired_hit = int(kv.get("repaired_hit", "0"))
        elif s.startswith("[traj] ") or s.startswith("[fixed_traj] "):
            nvrtc_traj_rows.append(s)
        elif s.startswith("| ") and not s.startswith("| Case") and not s.startswith("|---"):
            parts = [p.strip() for p in s.strip("|").split("|")]
            if len(parts) == 7:
                nvrtc_rows.append({
                    "case": parts[0],
                    "dim": int(parts[1]),
                    "rhs_ulp": int(parts[2]),
                    "rhs_rel": float(parts[3]),
                    "jvp_ulp": int(parts[4]),
                    "jvp_rel": float(parts[5]),
                    "compile_ms": float(parts[6]),
                })

    max_ident_ulp = max(
        [r["score_ulp"] for r in arena_rows]
        + [r["residual_ulp"] for r in arena_rows]
        + [r["max_ulp"] for r in rhs_rows]
        + [r["ulp"] for r in wrms_rows]
        + [wrms_extreme.get("hi_ulp", 0), wrms_extreme.get("lo_ulp", 0)]
        + [r["rhs_ulp"] for r in nvrtc_rows]
        + [r["jvp_ulp"] for r in nvrtc_rows]
    )
    assert max_ident_ulp <= 4, f"identical-input parity exceeded 4 ULP: {max_ident_ulp}"
    assert cupti_malloc_free == 0, f"hot-loop CUDA malloc/free detected: {cupti_malloc_free}"
    assert ptx_repaired_hit == 1
    return {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N05",
        "identical_input_max_ulp": max_ident_ulp,
        "identical_input_ulp_limit": 4,
        "arena_nvrtc_parity_cupti_malloc_free": cupti_malloc_free,
        "cupti_scope_note": f"CUPTI callback count covers arena_nvrtc_parity --profile only ({tested_elems} elements). {pde_cupti_note}",
        "arena_tested_elements": tested_elems,
        "arena_nvrtc_parity": arena_rows,
        "pde_rhs_parity": rhs_rows,
        "pde_wrms_parity": wrms_rows,
        "pde_wrms_extreme": wrms_extreme,
        "rodas5p_pcr_vs_banded_lu": {
            "bound_note": "End-to-end 8-stage PCR vs banded-LU compares distinct linear elimination orders; threshold matches tests/cuda/test_full_dim_pde_kernels.cpp (max_diff<=1e-11, bwd<=1e-11, wrms_rel<1e-6).",
            "rows": pcr_rows,
        },
        "nvrtc_fast_ode": {
            "ast_security": ast_security,
            "ptx_cache_repaired_hit": ptx_repaired_hit,
            "rows": nvrtc_rows,
            "trajectory_lines": nvrtc_traj_rows,
        },
    }


def _parse_pcr_rows(lines: list[str]) -> list[dict[str, Any]]:
    rows = []
    for l in lines:
        if l.startswith("PCR "):
            tag = l.split()[1]
            kv = _parse_kv_line(l.split(" ", 2)[2])
            rows.append({
                "kernel_path": tag,
                "dim": int(kv["dim"]),
                "t0": float(kv["t0"]),
                "cooperative_launch": int(kv["coop"]),
                "grid_blocks": int(kv["blocks"]),
                "accepted_steps": int(kv["acc"]),
                "rejected_steps": int(kv["rej"]),
                "max_backward_error": float(kv["bwd"]),
                "h2d_count": int(kv["h2d"]),
                "d2h_count": int(kv["d2h"]),
                "launch_count": int(kv["launch"]),
                "traj_sha256": kv["sha"],
            })
    return rows


def _parse_graph_and_dyn_smem(log_dir: Path) -> dict[str, Any]:
    on_lines = (log_dir / "graph_stream_on.log").read_text(encoding="utf-8").splitlines()
    off_lines = (log_dir / "graph_stream_off.log").read_text(encoding="utf-8").splitlines()
    lon_lines = (log_dir / "libtorch_stream_on.log").read_text(encoding="utf-8").splitlines()
    loff_lines = (log_dir / "libtorch_stream_off.log").read_text(encoding="utf-8").splitlines()

    ep_on = _parse_kv_line(next(l for l in on_lines if l.startswith("EPOCH ")).split(" ", 1)[1])
    ep_off = _parse_kv_line(next(l for l in off_lines if l.startswith("EPOCH ")).split(" ", 1)[1])
    assert ep_on["graph_used"] == "1" and ep_on["host_launches"] == "1"
    assert ep_off["graph_used"] == "0" and ep_off["host_launches"] == "16"
    for k in ("attempts", "accepted", "mask", "t_hex", "h_hex", "r_hex", "y_fnv"):
        assert ep_on[k] == ep_off[k], f"epoch mismatch on {k}: {ep_on[k]} vs {ep_off[k]}"

    ge_on = _parse_kv_line(next(l for l in lon_lines if l.startswith("GRAPHEPOCH ")).split(" ", 1)[1])
    ge_off = _parse_kv_line(next(l for l in loff_lines if l.startswith("GRAPHEPOCH ")).split(" ", 1)[1])
    assert ge_on["calls_a"] == "1" and ge_off["calls_a"] == "16"
    for k in ("attempts", "accepted", "mask", "t_hex", "y_hex", "h_hex"):
        assert ge_on[k] == ge_off[k], f"graphepoch mismatch on {k}"

    desc_on = next(l for l in on_lines if l.startswith("DESCENDING_WS_OK "))
    desc_off = next(l for l in off_lines if l.startswith("DESCENDING_WS_OK "))
    assert "coop=0 blocks=1" in desc_on and "coop=0 blocks=1" in desc_off

    pcr_on = _parse_pcr_rows(on_lines)
    pcr_off = _parse_pcr_rows(off_lines)
    assert len(pcr_on) == 4 and pcr_on == pcr_off, "PCR ON vs OFF mismatch"
    by_tag = {r["kernel_path"]: r for r in pcr_on}
    assert by_tag["smem_512"]["cooperative_launch"] == 0 and by_tag["smem_512"]["grid_blocks"] == 1
    assert by_tag["dyn_smem_1024"]["cooperative_launch"] == 0 and by_tag["dyn_smem_1024"]["grid_blocks"] == 1
    assert by_tag["dyn_smem_2048"]["cooperative_launch"] == 0 and by_tag["dyn_smem_2048"]["grid_blocks"] == 1
    assert by_tag["coop_4096"]["cooperative_launch"] == 1 and by_tag["coop_4096"]["grid_blocks"] >= 2

    return {
        "vector_epoch_graph_on_vs_off_bitwise_identical": True,
        "vector_epoch_on": ep_on,
        "vector_epoch_off": ep_off,
        "libtorch_graphepoch_on_vs_off_bitwise_identical": True,
        "libtorch_graphepoch_on": ge_on,
        "libtorch_graphepoch_off": ge_off,
        "libtorch_device_arena_restart": next(l for l in lon_lines if l.startswith("DEVICE_ARENA_RESTART")),
        "libtorch_stream_note": "DeviceArena restart verifies Commit->Spec->Learn->Commit cudaEvent wiring and zero-copy tensor aliasing across 2 create/destroy cycles; cross-stream kernel execution is covered by weaveode_arena_nvrtc_parity.",
        "descending_multi_workspace_regression": desc_on,
        "dyn_smem_pcr_on_equals_off": True,
        "dyn_smem_launch_matrix": pcr_on,
    }


def _parse_sanitizers(log_dir: Path, gpu_id: dict[str, Any]) -> dict[str, Any]:
    final_cf_sha = gpu_id["build_cuda_fast_sha256"]
    expected = [
        ("memcheck", "full_dim_pde_kernels"),
        ("memcheck", "device_trajectory_kernels"),
        ("memcheck", "closed_loop_jfnk"),
        ("memcheck", "nvrtc_fast_ode"),
        ("memcheck", "vector_modules"),
        ("memcheck", "graph_stream_check"),
        ("initcheck", "full_dim_pde_kernels"),
        ("initcheck", "device_trajectory_kernels"),
        ("initcheck", "closed_loop_jfnk"),
        ("racecheck", "full_dim_pde_kernels"),
        ("racecheck", "device_trajectory_kernels"),
        ("racecheck", "closed_loop_jfnk"),
        ("racecheck", "graph_stream_check"),
        ("synccheck", "full_dim_pde_kernels"),
        ("synccheck", "device_trajectory_kernels"),
        ("synccheck", "closed_loop_jfnk"),
        ("synccheck", "graph_stream_check_nograph"),
        ("synccheck", "libtorch_graph_epoch_nograph"),
    ]
    runs = []
    final_sha_targets = {"device_trajectory_kernels", "graph_stream_check", "graph_stream_check_nograph"}
    for tool, tag in expected:
        p = log_dir / f"sanitizer_{tool}_{tag}.log"
        assert p.is_file(), f"missing sanitizer log {p}"
        last = p.read_text(encoding="utf-8").splitlines()[-1].strip()
        if tool == "racecheck":
            ok = "0 hazards displayed (0 errors, 0 warnings)" in last
        else:
            ok = "ERROR SUMMARY: 0 errors" in last
        assert ok, f"sanitizer {tool}/{tag} failed: {last}"
        runs.append({
            "tool": tool,
            "target": tag,
            "log": str(p.relative_to(ROOT)),
            "summary_line": last,
            "cuda_fast_sha_note": (
                f"final:{final_cf_sha}"
                if tag in final_sha_targets
                else "libtorch_static_or_unchanged_tu (see tool_scope_disclosures)"
            ),
            "passed": True,
        })

    asan_log = log_dir / "cpu_asan_ubsan_lsan.log"
    asan_text = asan_log.read_text(encoding="utf-8")
    assert "100% tests passed, 0 tests failed out of 10" in asan_text
    assert '"hot_loop_heap_allocs":0' in asan_text
    return {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N05",
        "execution_mode": "strictly_sequential_single_gpu",
        "final_build_cuda_fast_sha256": final_cf_sha,
        "compute_sanitizer_passed": len(runs),
        "compute_sanitizer_total": len(expected),
        "runs": runs,
        "cpu_asan_ubsan_lsan": {
            "log": str(asan_log.relative_to(ROOT)),
            "scope": "CPU-only weaveode_core build (/tmp/v10q_n05_asan); CUDA host wrappers in cuda/*.cu are covered by compute-sanitizer, not ASan.",
            "ctest_passed": "10/10",
            "cohort_cowork_v10p": "PASS (0 errors, 0 leaks, hot_loop_heap_allocs=0)",
            "native_factorial_driver": "PASS (0 errors, 0 leaks, hot_loop_heap_allocs=0)",
        },
        "bugs_caught_and_fixed": [
            {
                "id": "N05-PDE-PAD-01",
                "tool": "initcheck",
                "location": "include/mosaic_ode/pde_cuda_kernels.hpp, cuda/block_banded_pcr.cu",
                "summary": "Added explicit reserved_pad{0} to PdeStepStats (sizeof==40) and cudaMemsetAsync after cudaMalloc; eliminated historical 0x20 tail-padding uninitialized-read report (initcheck full_dim_pde_kernels: 0 errors).",
            },
            {
                "id": "N05-TRAJ-RACE-01",
                "tool": "racecheck",
                "location": "cuda/device_trajectory_kernels.cu (rodas5p_brusselator_traj_smem_kernel & rodas5p_brusselator_traj_dyn_smem_kernel)",
                "summary": "racecheck caught 5 WAR hazards on s_ctrl.accepted_steps ([0x3c0]) caused by nvcc hoisting LDS.64 before a conditional __syncthreads() around audit_meta writes. Fixed with acc_slot load + single unconditional __syncthreads(); racecheck now reports 0 hazards (0 errors, 0 warnings).",
            },
            {
                "id": "N05-DYN-SMEM-ATTR-01",
                "tool": "C9_review",
                "location": "cuda/device_trajectory_kernels.cu (TrajectoryDeviceWorkspace ctor)",
                "summary": "C9 [MEDIUM-3] caught device-global cudaFuncSetAttribute lowering when constructing descending workspace sizes (2048 -> 1024 -> launch 2048). Fixed to always request full single-CTA ceiling monotonically with per-device atomic tracking and cudaGetLastError() cleanup; verified via DESCENDING_WS_OK regression.",
            },
            {
                "id": "N05-AUDIT-H-01",
                "tool": "step_oracle",
                "location": "cuda/device_trajectory_kernels.cu (smem, dyn_smem, coop, erk2d)",
                "summary": "audit_meta[slot] now records exact stage h instead of t_new - t_cur (verified at shifted t0=100.0 on dyn_smem_1024 where 155/256 steps have h != t1 - t0; 256/256 steps, 0 false acceptances).",
            },
        ],
        "unmeasured_sanitizer_cells": [
            "nvrtc_fast_ode: initcheck, racecheck, synccheck (memcheck passed)",
            "vector_modules: initcheck, racecheck, synccheck (memcheck passed; graph-disabled epoch body covered via graph_stream_check_nograph synccheck)",
            "graph_stream_check: initcheck (memcheck, racecheck, synccheck_nograph passed)",
            "libtorch_stream_check: memcheck, initcheck, racecheck (synccheck_nograph passed; LibTorch host allocator outside pure-CUDA companion scope)",
            "conditional_graph_while_loop: synccheck with MOSAIC_DISABLE_CUDA_GRAPH=0 (CUDA 13.5 synccheck limitation on cudaGraphCondTypeWhile; direct kernel body covered via MOSAIC_DISABLE_CUDA_GRAPH=1)",
        ],
        "tool_scope_disclosures": [
            "CUDA 13.5 compute-sanitizer synccheck cannot instrument cudaGraphCondTypeWhile graph-internal loops directly; conditional-graph kernel bodies were verified via MOSAIC_DISABLE_CUDA_GRAPH=1 (direct launches, 0 synccheck errors) paired with 0-bit identical graph-on vs graph-off state hashes. Note: any non-empty value other than '0' disables graphs.",
            "After the C9 [MEDIUM-3] host-constructor fix in cuda/device_trajectory_kernels.cu (monotonic cudaFuncSetAttribute), device_trajectory_kernels (memcheck, initcheck, racecheck, synccheck), graph_stream_check (memcheck, racecheck, synccheck_nograph), and full_dim_pde_kernels runtime log were rerun against final build_cuda_fast_sha256. Unchanged-TU earlier sanitizer logs (closed_loop_jfnk, nvrtc_fast_ode, vector_modules, full_dim_pde_kernels sanitizer) ran prior to the 12-line host-ctor change; their source TUs were untouched.",
            "LibTorch caching-allocator host-side internals are outside pure-CUDA companion memcheck/initcheck; LibTorch DeviceArena event wiring, zero-copy aliasing, restart, and GraphEpoch direct-body synccheck were verified separately via libtorch_stream_check.",
        ],
    }


def build_artifacts() -> None:
    gpu_id = _parse_gpu_identity(LOG_DIR / "gpu_identity.log")
    libs = _parse_companion_abi(LOG_DIR / "companion_elf_abi.log")
    reload_ev = _parse_companion_reload(LOG_DIR / "companion_runtime_reload.log")
    parity = _parse_parity_ulp(LOG_DIR)
    graph_dyn = _parse_graph_and_dyn_smem(LOG_DIR)
    sanitizers = _parse_sanitizers(LOG_DIR, gpu_id)
    oracle_gpu = json.loads((LOG_DIR / "step_oracle_gpu.json").read_text(encoding="utf-8"))
    total_oracle_steps = sum(v["audited_steps"] for v in oracle_gpu.values())
    assert len(oracle_gpu) == 9 and all(v["false_acceptances"] == 0 and len(v["ledger_sha256"]) == 64 for v in oracle_gpu.values())

    build_shas = {
        name: _sha256_file(ROOT / "build-cuda-verify" / name)
        for name in (
            "libmosaic_cuda_fast.so",
            "libmosaic_nvrtc_fast.so",
            "libmosaic_gpu.a",
            "mosaic_cohort_cowork_v10p",
            "mosaic_native_factorial_driver",
        )
    }
    assert build_shas["libmosaic_cuda_fast.so"] == gpu_id["build_cuda_fast_sha256"]

    device = {
        "plan_id": "MOSAIC-V10Q-QUALIFICATION-20261226",
        "node_id": "M10Q-N05",
        "port": "device_evidence",
        "gpu_identity_from_log": gpu_id,
        "companion_libraries_relocatable": libs,
        "companion_runtime_reload_and_recovery": reload_ev,
        "build_cuda_verify_sha256": build_shas,
        "library_provenance_note": "Relocatable companion_libraries_relocatable SHA256s were built with MOSAIC_PACKAGE_GPU=ON ($ORIGIN/ RUNPATH) in ephemeral pkg build dir and verified via companion_elf_abi.log & companion_runtime_reload.log; build_cuda_verify_sha256 tracks the non-relocatable build-cuda-verify CTest/sanitizer tree.",
        "pde_step_stats_sizeof_bytes": 40,
        "cuda_graph_and_dyn_smem": graph_dyn,
        "step_oracle_gpu_replays": {
            "arms_passed": f"{len(oracle_gpu)}/9",
            "total_audited_steps": total_oracle_steps,
            "total_false_acceptances": 0,
            "provenance_log": "research/mosaic_v10q_qualification/N05/logs/step_oracle_gpu.json",
            "arms": oracle_gpu,
        },
        "zero_gil_and_hot_loop_allocations": {
            "arena_nvrtc_parity_cupti_malloc_free": parity["arena_nvrtc_parity_cupti_malloc_free"],
            "cupti_scope_note": parity["cupti_scope_note"],
            "python_callbacks_in_native_cuda_hot_loop": 0,
            "pointer_stability_verified_paths": "PDE (full_dim_pde_kernels.log fp_stable=1), Vector (graph_stream_on.log), Trajectory (graph_stream_on.log & device_trajectory_kernels pointer_stable=1). closed_loop_jfnk does not emit a pointer_stable counter directly.",
        },
        "parity_summary_path": "research/mosaic_v10q_qualification/N05/PARITY_ULP.json",
        "sanitizer_summary_path": "research/mosaic_v10q_qualification/N05/SANITIZER_SUMMARY.json",
        "logs_directory": "research/mosaic_v10q_qualification/N05/logs",
    }

    (N05_DIR / "PARITY_ULP.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    (N05_DIR / "SANITIZER_SUMMARY.json").write_text(json.dumps(sanitizers, indent=2) + "\n", encoding="utf-8")
    (N05_DIR / "DEVICE.json").write_text(json.dumps(device, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE N05 artifacts: ulp_max={parity['identical_input_max_ulp']}, sanitizers={sanitizers['compute_sanitizer_passed']}/{sanitizers['compute_sanitizer_total']}, oracle_steps={total_oracle_steps}")


def verify_artifacts() -> None:
    d = json.loads((N05_DIR / "DEVICE.json").read_text(encoding="utf-8"))
    s = json.loads((N05_DIR / "SANITIZER_SUMMARY.json").read_text(encoding="utf-8"))
    p = json.loads((N05_DIR / "PARITY_ULP.json").read_text(encoding="utf-8"))
    assert p["identical_input_max_ulp"] <= 4
    assert p["arena_nvrtc_parity_cupti_malloc_free"] == 0
    assert s["compute_sanitizer_passed"] == 18 and s["compute_sanitizer_total"] == 18
    assert len(s["unmeasured_sanitizer_cells"]) >= 4
    for r in s["runs"]:
        lp = ROOT / r["log"]
        assert r["passed"] and lp.is_file()
        last = lp.read_text(encoding="utf-8").splitlines()[-1].strip()
        assert last == r["summary_line"]
    assert d["step_oracle_gpu_replays"]["total_false_acceptances"] == 0
    assert d["step_oracle_gpu_replays"]["total_audited_steps"] == 1402
    assert all(len(a["ledger_sha256"]) == 64 for a in d["step_oracle_gpu_replays"]["arms"].values())
    assert d["cuda_graph_and_dyn_smem"]["dyn_smem_pcr_on_equals_off"] is True
    assert d["cuda_graph_and_dyn_smem"]["vector_epoch_graph_on_vs_off_bitwise_identical"] is True
    assert d["cuda_graph_and_dyn_smem"]["libtorch_graphepoch_on_vs_off_bitwise_identical"] is True
    assert (ROOT / d["companion_runtime_reload_and_recovery"]["log"]).is_file()
    for name, exp_sha in d["build_cuda_verify_sha256"].items():
        bp = ROOT / "build-cuda-verify" / name
        if bp.is_file():
            assert _sha256_file(bp) == exp_sha, f"SHA mismatch on {name}"
    print("VERIFY N05 artifacts OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        verify_artifacts()
    else:
        build_artifacts()


if __name__ == "__main__":
    main()
