from __future__ import annotations
from pathlib import Path
import os
import numpy
from setuptools import Extension, find_packages, setup
ROOT = Path(__file__).parent
native = Extension(
    "weaveode._native",
    sources=[
        "cpp/core.cpp",
        "cpp/capabilities.cpp",
        "cpp/routing/work_model.cpp",
        "cpp/cowork/companion_loader.cpp",
        "cpp/cowork/rhs_ast.cpp",
        "cpp/cowork/integrated_driver.cpp",
        "cpp/integrators/dopri5_session.cpp",
        "cpp/integrators/lawson_exp.cpp",
        "cpp/integrators/rodas5p_causal.cpp",
        "cpp/integrators/bdf_nordsieck.cpp",
        "cpp/integrators/poly_session.cpp",
        "cpp/python_module.cpp",
    ],
    include_dirs=[str(ROOT / "include"), numpy.get_include()],
    libraries=["dl"] if os.name == "posix" else [],
    language="c++",
    extra_compile_args=["-std=c++20", "-O3", "-Wall", "-Wextra", "-Wpedantic"],
)
# The isolated packaging script stages the optional C++ runtime in the
# temporary wheel source tree. A regular CPU build has no CUDA build dependency.
gpu = os.environ.get("MOSAIC_PACKAGE_GPU") == "1"
GPU_COMPANION_LIBS = (
    "libmosaic_gpu.so",
    "libmosaic_cuda_fast.so",
    "libmosaic_nvrtc_fast.so",
)
if gpu:
    missing_gpu_libs = [
        lib
        for lib in GPU_COMPANION_LIBS
        if not (ROOT / "src/mosaic_ode" / lib).is_file()
    ]
    if missing_gpu_libs:
        raise RuntimeError(
            "build the companion libraries with scripts/package_release_v1.sh first: missing "
            + ", ".join(missing_gpu_libs)
        )

setup(
    package_data={"mosaic_ode": list(GPU_COMPANION_LIBS)} if gpu else {},
    name="mosaic-ode",
    version="0.2.0a0",
    description="GPU-assisted topology-aware online-adaptive integrated ODE solver pre-product",
    package_dir={"": "src"},
    packages=find_packages("src"),
    ext_modules=[native],
    install_requires=["numpy>=1.26", "scipy>=1.11", "torch>=2.2"],
    python_requires=">=3.11",
)
