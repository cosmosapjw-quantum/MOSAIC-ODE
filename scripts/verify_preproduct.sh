#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

if ! command -v nvcc >/dev/null 2>&1; then
  if [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
  else
    latest_cuda_bin="$(ls -d /usr/local/cuda-*/bin 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "$latest_cuda_bin" && -x "$latest_cuda_bin/nvcc" ]]; then
      export PATH="$latest_cuda_bin:$PATH"
    fi
  fi
fi

export PYTHONDONTWRITEBYTECODE=1

BUILD_JOBS="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"

"$PYTHON" -B setup.py build_ext --inplace

run_static_checks() {
  "$PYTHON" -B -c 'import ast, pathlib; [ast.parse(p.read_text(encoding="utf-8"), filename=str(p)) for p in [pathlib.Path("setup.py"), *(q for d in ("src", "benchmarks", "tools", "scripts", "harness/tools", "tests") for q in pathlib.Path(d).rglob("*.py"))]]'
  "$PYTHON" -B tools/render_mosaic_v10_plan.py --check
  "$PYTHON" -B tools/validate_mosaic_v10_plan.py --require-repo
  "$PYTHON" -B tools/validate_mosaic_v10q.py
  "$PYTHON" -B tools/validate_mosaic_shared.py --self-test
  "$PYTHON" -B harness/tools/validate_harness.py
  git diff --check
}

admit_rc=0
git research admit 67108864 || admit_rc=$?
if [[ "$admit_rc" -ne 0 ]]; then
  if [[ "$admit_rc" -eq 75 && "${MOSAIC_ALLOW_FIXTURE_VERIFY:-0}" == "1" ]]; then
    echo "git research admit deferred rebuild (exit 75); running static checks and bounded existing build-verify CTest only (rebuild skipped)." >&2
    run_static_checks
    if [[ -f build-verify/CTestTestfile.cmake ]]; then
      ctest --test-dir build-verify --output-on-failure
    else
      echo "No existing build-verify CTest directory available under deferral." >&2
      exit 75
    fi
    exit 0
  fi
  echo "git research admit rejected CMake build-verify batch (exit $admit_rc)." >&2
  exit "$admit_rc"
fi

if [[ "${MOSAIC_CLEAN_WHEEL_TEST:-0}" == "1" && -d build-verify/wheel-test && ! -L build-verify/wheel-test ]]; then
  rm -rf build-verify/wheel-test
fi
cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release
cmake --build build-verify --parallel "$BUILD_JOBS"
cmake --build build-verify --target mosaic_cohort_cowork_v10p --parallel "$BUILD_JOBS"

PYTHONPATH=src:. "$PYTHON" -B -m pytest -p no:cacheprovider -q
run_static_checks
ctest --test-dir build-verify --output-on-failure

if [[ "${MOSAIC_SKIP_CUDA_VERIFY:-0}" == "1" ]]; then
  if [[ "${MOSAIC_REQUIRE_CUDA:-0}" == "1" ]]; then
    echo 'MOSAIC_SKIP_CUDA_VERIFY=1 conflicts with MOSAIC_REQUIRE_CUDA=1.' >&2
    exit 1
  fi
  echo 'MOSAIC_SKIP_CUDA_VERIFY=1; CUDA execution remains unverified.'
elif command -v nvcc >/dev/null 2>&1; then
  cuda_admit_rc=0
  git research admit 268435456 || cuda_admit_rc=$?
  if [[ "$cuda_admit_rc" -ne 0 ]]; then
    echo "git research admit rejected CUDA/LibTorch build-cuda-verify batch (exit $cuda_admit_rc)." >&2
    exit "$cuda_admit_rc"
  fi
  CUDA_ARGS=(-DWEAVEODE_ENABLE_CUDA=ON -DWEAVEODE_ENABLE_NVRTC=ON)
  if "$PYTHON" -c "import torch" >/dev/null 2>&1; then
    TORCH_CMAKE_PREFIX="$("$PYTHON" -c "import torch; print(torch.utils.cmake_prefix_path)")"
    echo "CUDA compiler and LibTorch found; configuring CUDA + NVRTC + LibTorch verification."
    CUDA_ARGS+=(-DWEAVEODE_ENABLE_LIBTORCH=ON "-DCMAKE_PREFIX_PATH=${TORCH_CMAKE_PREFIX}")
  else
    echo "CUDA compiler found (without LibTorch); configuring CUDA + NVRTC verification."
  fi
  cmake -S . -B build-cuda-verify -DCMAKE_BUILD_TYPE=Release "${CUDA_ARGS[@]}"
  cmake --build build-cuda-verify --parallel "$BUILD_JOBS"
  cmake --build build-cuda-verify --target mosaic_cohort_cowork_v10p --parallel "$BUILD_JOBS"
  ctest --test-dir build-cuda-verify --output-on-failure
else
  echo 'CUDA compiler not found; CUDA execution remains source-only/unverified.'
fi
