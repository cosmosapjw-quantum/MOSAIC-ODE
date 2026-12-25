# M10R-N02 Adversarial C9 Review

**Auditor:** Isolated Gemini subagent (`967b9838-d0ac-41ba-a22f-4e5075acff9e`, `TypeName="research"`, `Model="inherit"`).
**Model Policy:** 100% Gemini execution — zero local LLMs, zero Bonsai 27B.
**Initial Verdict:** `CHANGES_REQUIRED` (F1–F4 `HIGH`, F5–F7 `MEDIUM`, F8 `LOW`)
**Fix Round 1 Scoped Re-Review Verdict:** **`PASS_WITH_MINOR_NOTES`** (zero blockers).

## Summary of Fixes Verified

- **F1 (`FIXED`):** `probe_create`/`probe_destroy` now accept `mosaic_work_counters *` and bill cold CUDA context init/teardown ns into `cuda_sync_ns` (`~235.6 ms` native / `205–305 ms` under sanitizer; teardown `0.76–1.60 ms`).
- **F2 (`FIXED`):** `submit_jvp_sample` drains `cudaStreamSynchronize(stream)` on any post-enqueue CUDA error, bills sync ns, updates attempt budgets if a kernel launched, clears `s.pending = false`, and returns `MOSAIC_INTERNAL_ERROR`.
- **F3 (`FIXED`):** `CompanionLoader` fails closed on `explicit_path` or non-empty `MOSAIC_CUDA_FAST_LIB`, removes CWD `./` and hardcoded `build-cuda-verify/` fallbacks, and preserves the first error message (`MOSAIC_CUDA_FAST_LIB=/nonexistent/foo.so` exits `rc=1` in `1.409 ms`).
- **F4 (`PARTIAL`, honestly scoped):** `CompanionLoader::load_if_beneficial(LibTorchCuda)` cleanly falls back to `CpuOnly` (`++work.fallbacks`, deferred to `M10R-N04/N05`); `solve_windows` remains in `mosaic_gpu` for backwards compatibility while the unified zero-LibTorch driver arrives in `M10R-N05`.
- **F5 (`FIXED`):** RAII `NdProbeGuard` declared after `CompanionLoader`, checked multiplication for `nd_jac_scratch` (skipped when `sys.jvp != nullptr`), `probe_has_free_slot` checked before JVP callbacks, `dense_implicit_eligible` gate, small-cheap guard in `WorkModelColdGate`, and `dim=16` end-to-end test in `test_cowork_switcher.cpp` (`FORBIDDEN`: 0 callbacks; `PROVIDED_ONLY`: `transitions=1, jvp=8, launches=8`).
- **F6 (`FIXED`, documented tradeoffs):** 9-double reduction enforces device orthonormality (`|g00-1|, |g11-1|, |g01| <= 1e-6`, `dim==1: |g11| <= 1e-12`) and checks `nr * window > 24.0 -> Stiff` before `Oscillatory`. Inherited tradeoffs: 2-random-vector Rayleigh vs Gershgorin/Arnoldi, positive-eigenvalue blind spot, tiny-skew `Oscillatory`, and cancellation above `||w|| ~ 1e8`.
- **F7 (`FIXED`):** `companion_loader.hpp` passes `gcc -std=c11 -Wall -Wextra -Wpedantic -x c -fsyntax-only`; `mosaic_get_fast_cuda_api_v1` validates caller-initialized `abi_version` and `struct_size`; `nm -D` on `libmosaic_cuda_fast.so` exports strictly 1 symbol (`mosaic_get_fast_cuda_api_v1`).
- **F8 (`FIXED`):** Verified 2-slot simultaneous saturation + 3rd rejected under `racecheck`, invalid windows, `dim=65536` NaN, coupled `oscillatory_plus_stiff_orth`, `jordan`, `ALLOW_FD` pairwise `f0 == nullptr`, and small-cheap gate.

## Minor Residual Notes (Non-Blocking)

- `test_cowork_switcher.cpp` `dim=16` test checks telemetry/status but not analytic trajectory error against `exp(-200*t)`.
- `MOSAIC_PACKAGE_GPU=ON` relocatable `$ORIGIN` RPATH build/smoke deferred to `M10R-N06`.
- True cold CUDA primary-context creation (`~236 ms` native) defines the cold crossover floor for `FastCuda` against pure CPU (`1.35–1.59 ms` startup).
