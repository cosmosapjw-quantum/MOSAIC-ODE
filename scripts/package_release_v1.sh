#!/usr/bin/env bash
# Build a local research package and recovery material from one clean commit.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [[ -n "$(git status --porcelain --untracked-files=all)" ]]; then
    echo "A clean committed tree is required." >&2
    exit 2
fi
out=$(realpath -m "${1:?output directory}")
python=$(realpath -s "${PYTHON:-$(command -v python3)}")
commit=$(git rev-parse HEAD)
mkdir -p "$out"
if [[ -n "$(ls -A "$out")" ]]; then echo "Output directory must be empty." >&2; exit 2; fi
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
git archive --format=zip -o "$out/source.zip" "$commit"
git bundle create "$out/source.bundle" HEAD
git bundle verify "$out/source.bundle"
unzip -tq "$out/source.zip"
unzip -q "$out/source.zip" -d "$stage"
cd "$stage"
if [[ "${MOSAIC_PACKAGE_GPU:-0}" == 1 ]]; then
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH="$("$python" -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
        -DWEAVEODE_ENABLE_CUDA=ON -DWEAVEODE_ENABLE_NVRTC=ON \
        -DWEAVEODE_ENABLE_LIBTORCH=ON -DMOSAIC_PACKAGE_GPU=ON
    cmake --build build --target mosaic_gpu -j2
    cp build/libmosaic_gpu.so src/mosaic_ode/
    readelf -d src/mosaic_ode/libmosaic_gpu.so | grep -E 'NEEDED|RPATH|RUNPATH'
fi
"$python" setup.py bdist_wheel --dist-dir "$out"
cd "$out"
printf '%s\n' "$commit" > SOURCE_COMMIT
sha256sum SOURCE_COMMIT *.whl source.zip source.bundle > SHA256SUMS
sha256sum -c SHA256SUMS
