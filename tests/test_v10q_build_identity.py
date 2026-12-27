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
