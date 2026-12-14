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

"$PYTHON" setup.py build_ext --inplace
PYTHONPATH=src:. "$PYTHON" -m pytest -q
"$PYTHON" -m compileall -q src benchmarks tools
"$PYTHON" tools/render_mosaic_v10_plan.py --check
"$PYTHON" tools/validate_mosaic_v10_plan.py --require-repo
"$PYTHON" harness/tools/validate_harness.py
cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release
cmake --build build-verify --parallel
ctest --test-dir build-verify --output-on-failure
git diff --check

if command -v nvcc >/dev/null 2>&1; then
  CUDA_ARGS=(-DWEAVEODE_ENABLE_CUDA=ON -DWEAVEODE_ENABLE_NVRTC=ON)
  if "$PYTHON" -c "import torch" >/dev/null 2>&1; then
    TORCH_CMAKE_PREFIX="$("$PYTHON" -c "import torch; print(torch.utils.cmake_prefix_path)")"
    echo "CUDA compiler and LibTorch found; configuring CUDA + NVRTC + LibTorch verification."
    CUDA_ARGS+=(-DWEAVEODE_ENABLE_LIBTORCH=ON "-DCMAKE_PREFIX_PATH=${TORCH_CMAKE_PREFIX}")
  else
    echo "CUDA compiler found (without LibTorch); configuring CUDA + NVRTC verification."
  fi
  cmake -S . -B build-cuda-verify -DCMAKE_BUILD_TYPE=Release "${CUDA_ARGS[@]}"
  cmake --build build-cuda-verify --parallel
  ctest --test-dir build-cuda-verify --output-on-failure
else
  echo 'CUDA compiler not found; CUDA execution remains source-only/unverified.'
fi
