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
    cmake --build build --target mosaic_gpu mosaic_cuda_fast mosaic_nvrtc_fast -j2
    cp build/libmosaic_gpu.so build/libmosaic_cuda_fast.so build/libmosaic_nvrtc_fast.so src/mosaic_ode/

    verify_elf_deps_and_symbols() {
        local lib_cuda="src/mosaic_ode/libmosaic_cuda_fast.so"
        local lib_nvrtc="src/mosaic_ode/libmosaic_nvrtc_fast.so"
        local lib_gpu="src/mosaic_ode/libmosaic_gpu.so"

        for lib in "$lib_gpu" "$lib_cuda" "$lib_nvrtc"; do
            if [[ ! -f "$lib" ]]; then
                echo "ERROR: missing companion library $lib" >&2
                exit 3
            fi
            echo "=== ELF deps: $lib ==="
            readelf -d "$lib" | grep -E 'NEEDED|RPATH|RUNPATH'
            if ! readelf -d "$lib" | grep -E '\((RPATH|RUNPATH)\)' | grep -q '\$ORIGIN/'; then
                echo "ERROR: $lib missing relocatable \$ORIGIN/ RPATH/RUNPATH" >&2
                exit 3
            fi
        done

        local needed_cuda needed_nvrtc needed_gpu
        needed_cuda=$(readelf -d "$lib_cuda" | grep -E '\(NEEDED\)' || true)
        needed_nvrtc=$(readelf -d "$lib_nvrtc" | grep -E '\(NEEDED\)' || true)
        needed_gpu=$(readelf -d "$lib_gpu" | grep -E '\(NEEDED\)' || true)

        if printf '%s\n' "$needed_cuda" | grep -qi 'libtorch'; then
            echo "ERROR: $lib_cuda must not carry libtorch DT_NEEDED" >&2
            exit 3
        fi
        if printf '%s\n' "$needed_cuda" | grep -qi 'libnvrtc'; then
            echo "ERROR: $lib_cuda must not carry libnvrtc DT_NEEDED" >&2
            exit 3
        fi
        if printf '%s\n' "$needed_nvrtc" | grep -qi 'libtorch'; then
            echo "ERROR: $lib_nvrtc must not carry libtorch DT_NEEDED" >&2
            exit 3
        fi
        if ! printf '%s\n' "$needed_nvrtc" | grep -qi 'libnvrtc'; then
            echo "ERROR: $lib_nvrtc must carry libnvrtc DT_NEEDED" >&2
            exit 3
        fi
        if ! printf '%s\n' "$needed_gpu" | grep -qi 'libtorch'; then
            echo "ERROR: $lib_gpu must carry libtorch DT_NEEDED" >&2
            exit 3
        fi

        local syms_cuda expected_cuda syms_nvrtc expected_nvrtc syms_gpu count_cuda count_nvrtc count_gpu
        syms_cuda=$(nm -D --defined-only "$lib_cuda" | awk 'NF>=3 {print $3}' | sort)
        count_cuda=$(printf '%s\n' "$syms_cuda" | sed '/^$/d' | wc -l)
        expected_cuda=$(printf '%s\n' \
            mosaic_get_fast_cuda_api_v1 \
            mosaic_get_fast_cuda_pde_api_v1 \
            mosaic_get_fast_cuda_traj_api_v1 \
            mosaic_get_fast_cuda_vector_api_v1)
        echo "=== Exported symbols ($count_cuda): $lib_cuda ==="
        printf '%s\n' "$syms_cuda"
        if [[ "$count_cuda" -ne 4 || "$syms_cuda" != "$expected_cuda" ]]; then
            echo "ERROR: $lib_cuda exported symbols mismatch (expected strictly 4 exact C ABI symbols)" >&2
            exit 3
        fi

        syms_nvrtc=$(nm -D --defined-only "$lib_nvrtc" | awk 'NF>=3 {print $3}' | sort)
        count_nvrtc=$(printf '%s\n' "$syms_nvrtc" | sed '/^$/d' | wc -l)
        expected_nvrtc="mosaic_get_fast_cuda_nvrtc_api_v1"
        echo "=== Exported symbols ($count_nvrtc): $lib_nvrtc ==="
        printf '%s\n' "$syms_nvrtc"
        if [[ "$count_nvrtc" -ne 1 || "$syms_nvrtc" != "$expected_nvrtc" ]]; then
            echo "ERROR: $lib_nvrtc exported symbols mismatch (expected strictly 1 exact C ABI symbol)" >&2
            exit 3
        fi

        syms_gpu=$(nm -D --defined-only "$lib_gpu" | awk 'NF>=3 {print $3}' | sort)
        count_gpu=$(printf '%s\n' "$syms_gpu" | sed '/^$/d' | wc -l)
        echo "=== Exported symbols count: $lib_gpu -> $count_gpu ==="
        if [[ "$count_gpu" -lt 1 ]] || ! printf '%s\n' "$syms_gpu" | grep -qx 'mosaic_gpu_arena_probe'; then
            echo "ERROR: $lib_gpu missing required mosaic_gpu_arena_probe symbol" >&2
            exit 3
        fi
    }

    verify_elf_deps_and_symbols
fi
"$python" setup.py bdist_wheel --dist-dir "$out"
cd "$out"
printf '%s\n' "$commit" > SOURCE_COMMIT
sha256sum SOURCE_COMMIT *.whl source.zip source.bundle > SHA256SUMS
sha256sum -c SHA256SUMS
