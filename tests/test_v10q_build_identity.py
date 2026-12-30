"""M10Q-N01 build identity, frozen DAG guard, and CUDA-required negative tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY_ENV = {
    **os.environ,
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def test_mosaic_require_cuda_fails_when_driver_or_lib_missing(tmp_path: Path) -> None:
    """Under MOSAIC_REQUIRE_CUDA=1, missing driver OR missing CUDA companion .so must fail."""
    empty_dir = tmp_path / "empty_cuda"
    empty_dir.mkdir()
    script_both = (
        "import importlib.util, os, pathlib, sys\n"
        "os.environ['MOSAIC_REQUIRE_CUDA'] = '1'\n"
        "spec = importlib.util.spec_from_file_location('tf', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "mod.DRIVER = pathlib.Path(sys.argv[2]) / 'missing_driver'\n"
        "mod.CUDA_LIB = pathlib.Path(sys.argv[2]) / 'libmosaic_cuda_fast.so'\n"
        "mod.test_closed_loop_live_coupling_telemetry()\n"
    )
    proc_both = subprocess.run(
        [sys.executable, "-B", "-c", script_both, str(ROOT / "tests/test_v10p_factorial.py"), str(empty_dir)],
        env=PY_ENV,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_both.returncode != 0
    combined_both = (proc_both.stdout + proc_both.stderr).lower()
    assert "skipped" not in combined_both
    assert "missing driver" in combined_both

    # Keep a real existing file as DRIVER so the CUDA_LIB-only check executes.
    fake_driver = empty_dir / "existing_driver"
    fake_driver.write_bytes(b"")
    script_lib = (
        "import importlib.util, os, pathlib, sys\n"
        "os.environ['MOSAIC_REQUIRE_CUDA'] = '1'\n"
        "spec = importlib.util.spec_from_file_location('tf', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "mod.DRIVER = pathlib.Path(sys.argv[2])\n"
        "mod.CUDA_LIB = pathlib.Path(sys.argv[3]) / 'libmosaic_cuda_fast.so'\n"
        "mod.test_closed_loop_live_coupling_telemetry()\n"
    )
    proc_lib = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            script_lib,
            str(ROOT / "tests/test_v10p_factorial.py"),
            str(fake_driver),
            str(empty_dir),
        ],
        env=PY_ENV,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_lib.returncode != 0
    combined_lib = (proc_lib.stdout + proc_lib.stderr).lower()
    assert "skipped" not in combined_lib
    assert "missing cuda lib" in combined_lib


def _build_stub_so(tmp_path: Path, name: str, source: str) -> Path:
    c_path = tmp_path / f"{name}.c"
    so_path = tmp_path / f"{name}.so"
    c_path.write_text(source, encoding="utf-8")
    cc = subprocess.run(
        ["gcc", "-shared", "-fPIC", f"-I{ROOT / 'include'}", str(c_path), "-o", str(so_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert cc.returncode == 0, f"gcc failed building negative ABI stub: {cc.stderr}"
    return so_path


def _find_factorial_driver() -> Path:
    cuda_driver = ROOT / "build-cuda-verify/mosaic_native_factorial_driver"
    if cuda_driver.is_file():
        return cuda_driver
    if os.getenv("MOSAIC_REQUIRE_CUDA", "0") == "1":
        pytest.fail(f"MOSAIC_REQUIRE_CUDA=1 but {cuda_driver} is missing")
    cpu_driver = ROOT / "build-verify/mosaic_native_factorial_driver"
    if cpu_driver.is_file():
        return cpu_driver
    pytest.skip("mosaic_native_factorial_driver not built")


def _run_bg_with_lib(driver: Path, lib_path: Path) -> dict:
    env = {**PY_ENV, "MOSAIC_CUDA_FAST_LIB": str(lib_path)}
    proc = subprocess.run(
        [
            str(driver),
            "--flags",
            "BG",
            "--case",
            "0",
            "--tau",
            "1e-4",
            "--rtol",
            "1e-6",
            "--atol",
            "1e-8",
            "--ic-builtin",
            "--no-stdout-traj",
            "--coupling",
            "closed-loop",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"driver crashed or exited unexpectedly rc={proc.returncode} stderr={proc.stderr!r}"
    )
    return json.loads(proc.stderr)


def test_bad_abi_and_missing_symbol_companions_rejected_by_loader(tmp_path: Path) -> None:
    """Wrong ABI version on real mosaic_get_fast_cuda_api_v1 and missing symbol must both fall back."""
    driver = _find_factorial_driver()

    bad_abi_so = _build_stub_so(
        tmp_path,
        "libbad_abi",
        (
            "#include <stdint.h>\n"
            '#include "mosaic_ode/companion_loader.hpp"\n'
            "static uint32_t stub_lib_abi(void) { return 999999u; }\n"
            "mosaic_status mosaic_get_fast_cuda_api_v1(mosaic_fast_cuda_api_v1 *out) {\n"
            "    if (!out) return MOSAIC_INVALID_ARGUMENT;\n"
            "    out->abi_version = 999999u;\n"
            "    out->struct_size = (uint32_t)sizeof(mosaic_fast_cuda_api_v1);\n"
            "    out->library_abi_version = stub_lib_abi;\n"
            "    return MOSAIC_OK;\n"
            "}\n"
        ),
    )
    res_bad = _run_bg_with_lib(driver, bad_abi_so)
    assert res_bad["companion_loaded"] is False
    assert res_bad["gpu_used"] is False
    assert res_bad["fallbacks"] >= 1

    missing_sym_so = _build_stub_so(
        tmp_path,
        "libmissing_sym",
        "int unrelated_symbol(void) { return 42; }\n",
    )
    res_miss = _run_bg_with_lib(driver, missing_sym_so)
    assert res_miss["companion_loaded"] is False
    assert res_miss["gpu_used"] is False
    assert res_miss["fallbacks"] >= 1


def test_python_gpu_on_callable_and_lawson_raise_value_error() -> None:
    import numpy as np
    from mosaic_ode import solve_ivp

    with pytest.raises(ValueError, match="callable"):
        solve_ivp(lambda t, y: -y, (0.0, 1.0), np.array([1.0]), method="DOPRI5", gpu="on")

    with pytest.raises(ValueError, match="LAWSON"):
        solve_ivp(
            None,
            (0.0, 1.0),
            np.array([1.0, 0.0]),
            method="LAWSON",
            lawson_blocks=np.array([[0.1, 1.0]]),
            gpu="on",
        )


def test_python_gpu_on_builtin_bad_companion_raises_runtime_error(tmp_path: Path) -> None:
    from mosaic_ode import solve_ivp

    bad_so = tmp_path / "libmosaic_cuda_fast.so"
    bad_so.write_bytes(b"not-a-valid-elf")
    with pytest.raises(RuntimeError, match="did not use a GPU"):
        solve_ivp(
            None,
            (0.0, 1.0),
            None,
            case_id=0,
            module_flags="BG",
            gpu="on",
            lib_path=str(bad_so),
        )


def test_python_gpu_on_rhs_expr_missing_nvrtc_raises_runtime_error(tmp_path: Path) -> None:
    import numpy as np
    from mosaic_ode import solve_ivp

    with pytest.raises(RuntimeError):
        solve_ivp(
            None,
            (0.0, 1.0),
            np.array([1.0]),
            rhs_expr=["-y[0]"],
            method="DOPRI5",
            gpu="on",
            nvrtc_lib_path=str(tmp_path / "missing_nvrtc.so"),
        )


def test_extended_abi_struct_size_missing_path_and_nvrtc_negatives(tmp_path: Path) -> None:
    """Reject truncated struct_size, missing .so, corrupted sub-ABI, and bad NVRTC ABI/symbols."""
    driver = _find_factorial_driver()

    # 1. Missing explicit companion path must fail closed on lookup and fall back to CPU.
    res_missing = _run_bg_with_lib(driver, tmp_path / "does_not_exist_libmosaic_cuda_fast.so")
    assert res_missing["companion_loaded"] is False
    assert res_missing["gpu_used"] is False
    assert res_missing["fallbacks"] >= 1

    valid_fast_dummies = (
        "#include <stdint.h>\n"
        '#include "mosaic_ode/companion_loader.hpp"\n'
        "static uint32_t stub_lib_abi(void) { return MOSAIC_FAST_CUDA_ABI_VERSION; }\n"
        "static mosaic_status stub_create(size_t m, mosaic_work_counters *w, void **h) { (void)m; (void)w; (void)h; return MOSAIC_INTERNAL_ERROR; }\n"
        "static void stub_destroy(void *h, mosaic_work_counters *w) { (void)h; (void)w; }\n"
        "static int stub_free(void *h) { (void)h; return 0; }\n"
        "static mosaic_status stub_submit(void *h, const mosaic_capabilities_result_v2 *c, size_t d, const double *v1, const double *w1, const double *v2, const double *w2, double win, uint64_t g, uint64_t *rem, mosaic_work_counters *wk, int *sub) { (void)h;(void)c;(void)d;(void)v1;(void)w1;(void)v2;(void)w2;(void)win;(void)g;(void)rem;(void)wk;(void)sub; return MOSAIC_INTERNAL_ERROR; }\n"
        "static mosaic_status stub_poll(void *h, uint64_t g, mosaic_work_counters *wk, int *r, int *reg, double *nr) { (void)h;(void)g;(void)wk;(void)r;(void)reg;(void)nr; return MOSAIC_INTERNAL_ERROR; }\n"
        "static mosaic_status stub_finish(void *h, mosaic_work_counters *wk) { (void)h;(void)wk; return MOSAIC_INTERNAL_ERROR; }\n"
        "static void fill_valid_fast(mosaic_fast_cuda_api_v1 *out) {\n"
        "    out->abi_version = MOSAIC_FAST_CUDA_ABI_VERSION;\n"
        "    out->struct_size = (uint32_t)sizeof(mosaic_fast_cuda_api_v1);\n"
        "    out->library_abi_version = stub_lib_abi;\n"
        "    out->probe_create = stub_create;\n"
        "    out->probe_destroy = stub_destroy;\n"
        "    out->probe_has_free_slot = stub_free;\n"
        "    out->probe_submit_jvp = stub_submit;\n"
        "    out->probe_poll = stub_poll;\n"
        "    out->probe_finish = stub_finish;\n"
        "}\n"
    )

    # 2. Truncated struct_size ONLY (all probe_* pointers valid) must be rejected.
    bad_size_so = _build_stub_so(
        tmp_path,
        "libbad_struct_size",
        valid_fast_dummies
        + (
            "mosaic_status mosaic_get_fast_cuda_api_v1(mosaic_fast_cuda_api_v1 *out) {\n"
            "    if (!out) return MOSAIC_INVALID_ARGUMENT;\n"
            "    fill_valid_fast(out);\n"
            "    out->struct_size = 8u;\n"
            "    return MOSAIC_OK;\n"
            "}\n"
        ),
    )
    res_size = _run_bg_with_lib(driver, bad_size_so)
    assert res_size["companion_loaded"] is False
    assert res_size["gpu_used"] is False
    assert res_size["fallbacks"] >= 1

    # 3. Valid main API (api_valid == true) + corrupted traj sub-ABI: assert traj getter actually ran.
    cohort_bin = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
    assert cohort_bin.is_file(), f"missing cohort binary {cohort_bin}; build mosaic_cohort_cowork_v10p first"
    traj_marker = tmp_path / "traj_getter_called.flag"
    bad_traj_so = _build_stub_so(
        tmp_path,
        "libbad_traj_abi",
        valid_fast_dummies
        + (
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            '#include "mosaic_ode/trajectory_cuda_kernels.hpp"\n'
            "mosaic_status mosaic_get_fast_cuda_api_v1(mosaic_fast_cuda_api_v1 *out) {\n"
            "    if (!out) return MOSAIC_INVALID_ARGUMENT;\n"
            "    fill_valid_fast(out);\n"
            "    return MOSAIC_OK;\n"
            "}\n"
            "mosaic_status mosaic_get_fast_cuda_traj_api_v1(mosaic_fast_cuda_traj_api_v1 *out) {\n"
            '    const char *p = getenv("MOSAIC_TRAJ_STUB_MARKER");\n'
            '    if (p) { FILE *f = fopen(p, "w"); if (f) { fputs("called", f); fclose(f); } }\n'
            "    if (!out) return MOSAIC_INVALID_ARGUMENT;\n"
            "    out->abi_version = 424242u;\n"
            "    out->struct_size = (uint32_t)sizeof(mosaic_fast_cuda_traj_api_v1);\n"
            "    return MOSAIC_OK;\n"
            "}\n"
        ),
    )
    p_traj = subprocess.run(
        [
            str(cohort_bin),
            "--phase", "cold", "--arm", "B", "--cal-case", "3",
            "--route", "DOPRI5_DENSE", "--rtol", "1e-4", "--atol", "1e-6",
            "--cold-mode", "serial-gpu", "--lib", str(bad_traj_so),
            "--no-stdout-traj",
        ],
        env={**PY_ENV, "MOSAIC_TRAJ_STUB_MARKER": str(traj_marker)},
        capture_output=True, text=True, timeout=30,
    )
    assert p_traj.returncode == 0, p_traj.stderr
    assert traj_marker.is_file() and traj_marker.read_text(encoding="utf-8") == "called", (
        "main API failed before reaching mosaic_get_fast_cuda_traj_api_v1"
    )
    m_traj = json.loads(p_traj.stderr)
    assert m_traj["gpu"] is False
    assert m_traj["fallback_triggered"] == 1

    # 4. NVRTC isolated bad abi_version, isolated truncated struct_size, and missing symbol.
    import numpy as np
    from mosaic_ode import solve_ivp

    valid_nvrtc_dummies = (
        "#include <stdint.h>\n"
        '#include "mosaic_ode/nvrtc_fast_api.hpp"\n'
        "static uint32_t stub_nvrtc_abi(void) { return MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION; }\n"
        "static mosaic_status stub_compile(const mosaic_nvrtc_ast_spec *s, mosaic_nvrtc_compile_info *i, mosaic_work_counters *w, char *e, size_t el, void **h) { (void)s;(void)i;(void)w;(void)e;(void)el;(void)h; return MOSAIC_INTERNAL_ERROR; }\n"
        "static void stub_ndestroy(void *h, mosaic_work_counters *w) { (void)h;(void)w; }\n"
        "static mosaic_status stub_rhs(void *h, double t, const double *y, size_t yl, const double *p, size_t pl, double *f, mosaic_work_counters *w) { (void)h;(void)t;(void)y;(void)yl;(void)p;(void)pl;(void)f;(void)w; return MOSAIC_INTERNAL_ERROR; }\n"
        "static mosaic_status stub_jvp(void *h, double t, const double *y, const double *v, size_t yl, const double *p, size_t pl, double *f, double *jv, mosaic_work_counters *w) { (void)h;(void)t;(void)y;(void)v;(void)yl;(void)p;(void)pl;(void)f;(void)jv;(void)w; return MOSAIC_INTERNAL_ERROR; }\n"
        "static mosaic_status stub_traj(void *h, const mosaic_nvrtc_traj_config *c, const double *y0, size_t yl, const double *p, size_t pl, const double *ts, double *to, mosaic_nvrtc_traj_stats *st, mosaic_work_counters *w) { (void)h;(void)c;(void)y0;(void)yl;(void)p;(void)pl;(void)ts;(void)to;(void)st;(void)w; return MOSAIC_INTERNAL_ERROR; }\n"
        "static void fill_valid_nvrtc(mosaic_fast_cuda_nvrtc_api_v1 *out) {\n"
        "    out->abi_version = MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION;\n"
        "    out->struct_size = (uint32_t)sizeof(mosaic_fast_cuda_nvrtc_api_v1);\n"
        "    out->library_abi_version = stub_nvrtc_abi;\n"
        "    out->program_compile = stub_compile;\n"
        "    out->program_destroy = stub_ndestroy;\n"
        "    out->eval_rhs_host = stub_rhs;\n"
        "    out->eval_jvp_host = stub_jvp;\n"
        "    out->trajectory_host = stub_traj;\n"
        "}\n"
    )
    bad_nvrtc_abi = _build_stub_so(
        tmp_path,
        "libbad_nvrtc_abi",
        valid_nvrtc_dummies
        + (
            "mosaic_status mosaic_get_fast_cuda_nvrtc_api_v1(mosaic_fast_cuda_nvrtc_api_v1 *out) {\n"
            "    if (!out) return MOSAIC_INVALID_ARGUMENT;\n"
            "    fill_valid_nvrtc(out);\n"
            "    out->abi_version = 777777u;\n"
            "    return MOSAIC_OK;\n"
            "}\n"
        ),
    )
    bad_nvrtc_size = _build_stub_so(
        tmp_path,
        "libbad_nvrtc_size",
        valid_nvrtc_dummies
        + (
            "mosaic_status mosaic_get_fast_cuda_nvrtc_api_v1(mosaic_fast_cuda_nvrtc_api_v1 *out) {\n"
            "    if (!out) return MOSAIC_INVALID_ARGUMENT;\n"
            "    fill_valid_nvrtc(out);\n"
            "    out->struct_size = 8u;\n"
            "    return MOSAIC_OK;\n"
            "}\n"
        ),
    )
    bad_nvrtc_sym = _build_stub_so(
        tmp_path,
        "libbad_nvrtc_sym",
        "int wrong_nvrtc_symbol(void) { return 1; }\n",
    )
    for bad_nv, pat in (
        (bad_nvrtc_abi, r"NVRTC companion ABI validation failed"),
        (bad_nvrtc_size, r"NVRTC companion ABI validation failed"),
        (bad_nvrtc_sym, r"undefined symbol|missing mosaic_get_fast_cuda_nvrtc_api_v1"),
    ):
        with pytest.raises(RuntimeError, match=pat):
            solve_ivp(
                None, (0.0, 1.0), np.array([1.0]),
                rhs_expr=["-y[0]"], method="DOPRI5", gpu="on",
                nvrtc_lib_path=str(bad_nv),
            )


def test_mosaic_require_cuda_fails_on_step_oracle_and_device_evidence_when_missing(tmp_path: Path) -> None:
    """Under MOSAIC_REQUIRE_CUDA=1, missing CUDA_LIB must fail (never skip) in step_oracle & device_evidence."""
    script_so = (
        "import importlib.util, os, pathlib, sys\n"
        "os.environ['MOSAIC_REQUIRE_CUDA'] = '1'\n"
        "spec = importlib.util.spec_from_file_location('tso', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "mod.CUDA_LIB = pathlib.Path(sys.argv[2]) / 'missing.so'\n"
        "mod.test_oracle_cohort_gpu_all_3_pde_families_and_native_jfnk(pathlib.Path(sys.argv[2]))\n"
    )
    p_so = subprocess.run(
        [sys.executable, "-B", "-c", script_so, str(ROOT / "tests/test_v10q_step_oracle.py"), str(tmp_path)],
        env=PY_ENV, capture_output=True, text=True, timeout=30,
    )
    assert p_so.returncode != 0
    out_so = (p_so.stdout + p_so.stderr).lower()
    assert "skipped" not in out_so and "assertionerror" in out_so

    script_de = (
        "import importlib.util, os, pathlib, sys\n"
        "os.environ['MOSAIC_REQUIRE_CUDA'] = '1'\n"
        "spec = importlib.util.spec_from_file_location('tde', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "mod.ROOT = pathlib.Path(sys.argv[2])\n"
        "mod.test_n05_cuda_fast_elf_symbols_and_no_leak()\n"
    )
    p_de = subprocess.run(
        [sys.executable, "-B", "-c", script_de, str(ROOT / "tests/test_v10q_device_evidence.py"), str(tmp_path)],
        env=PY_ENV, capture_output=True, text=True, timeout=30,
    )
    assert p_de.returncode != 0
    out_de = (p_de.stdout + p_de.stderr).lower()
    assert "skipped" not in out_de and "mosaic_require_cuda=1" in out_de and "missing" in out_de
