# M10P-N02 Independent Adversarial C9 Review

- **Reviewer:** `d13ae1a9-fcc2-4447-a812-b6d4d326e492` (isolated `research` subagent, Gemini `Model="inherit"`, zero local LLMs)
- **Plan / Node:** `MOSAIC-V10P-PRODGRADE-20261226` / `M10P-N02`
- **Base Commit:** `a9214efce9d4c91c109e1b3604c89b3a4dcdc6db`
- **Final Verdict:** **`APPROVED`** (after Fix Round 1 hardening pass resolving all `MEDIUM` items + bonus `smem` WAR race fix)

## Verified Binaries
- `build-cuda-verify/libmosaic_cuda_fast.so`: `8cb0241f6d56857d92732b712f1439315fef1796f0ab41471364ce9c77fc7673`
- `build-cuda-verify/weaveode_device_trajectory_kernels`: `ff98a9c678cba215308a55d37f9932f005f1a9dca1f19fa657fb4c26bafcb8ec`

## Audit Summary & Fix Round 1 Verification

| Item | Sev. | Final Status | Tag | Summary |
|---|---|---|---|---|
| **#1** | `MEDIUM` | **FIXED** | `DEFENDED` | `scalars`/`flags_buf` made `volatile` in `rodas5p_brusselator_traj_coop_kernel`; post-loop `fin = load_u64_volatile(&ctrls[ctrl_idx])` in both `rodas5p_coop` and `erk2d`. PTX verified: `rodas5p_coop` `ld.volatile=57/st.volatile=229`, `erk2d` `ld.volatile=36/st.volatile=72`. |
| **Bonus** | `HIGH` (caught in Round 1 rebuild) | **FIXED** | `DEFENDED` | Added uniform `__syncthreads()` before `if (i == 0)` on `max_attempts`/`inject_fault` exits and `else` reject branch in `rodas5p_brusselator_traj_smem_kernel`, eliminating 4-hazard `STS.64 [0x7240]` WAR race. |
| **#2** | `MEDIUM` | **FIXED** | `DEFENDED` | `compute_sanitizer.log` (140 lines, newer than both binaries) carries ALL 4 tools with matching SHA-256s: `memcheck` (`0 errors, RC=0`), `racecheck` (`0 hazards, RC=0`), `synccheck` (`0 errors, RC=0`), `initcheck` (`0 errors, RC=0`). |
| **#3** | `MEDIUM` | **DOCUMENTED** | `DEFENDED` | `MOSAIC_TRAJ_CTRL_PI` CPU fallback to `Integral` (retaining full WRMS `<= 1.0` LTE gating) documented in `trajectory_cuda_kernels.hpp`. |
| **#4** | `LOW` | **FIXED** | `DEFENDED` | Synchronous `cudaMemcpy` from stack-local `htab` in workspace constructor eliminates stack-unwind UB. |
| **#5c/5d** | `LOW` | **FIXED** | `DEFENDED` | `work.fallbacks += 1u` on `configure_schedule` failure; `fault_inject_resume_h` gated behind `MOSAIC_TRAJ_FLAG_INJECT_PCR_FAILURE`. |

## Static, ABI, Linkage & Discovery Checks
- `gcc -std=c11 -Wall -Wextra -Wpedantic -Iinclude -fsyntax-only -x c include/mosaic_ode/trajectory_cuda_kernels.hpp`: `C11_OK`.
- `nm -D --defined-only build-cuda-verify/libmosaic_cuda_fast.so`: strictly **4** symbols (`mosaic_get_fast_cuda_api_v1`, `mosaic_get_fast_cuda_pde_api_v1`, `mosaic_get_fast_cuda_traj_api_v1`, `mosaic_get_fast_cuda_vector_api_v1`); `void *reserved[8]` zero-initialized for `M10P-N04`.
- `readelf -d`: `libmosaic_cuda_fast.so` has zero `libtorch` and zero `libnvrtc`; `weaveode_device_trajectory_kernels` has zero `libtorch` and zero `libcudart`.
- `--fmad=false` confirmed on all 6 `.cu` TUs; 0 implicit struct padding bytes.
- `kDevDopri5`/`kDevTsit5` match `cpp/integrators/dopri5_session.cpp` **70/70 tokens verbatim**.
- `CompanionLoader` probes `<origin_dir>/../mosaic_ode/libmosaic_cuda_fast.so` and keeps `MOSAIC_CUDA_FAST_LIB` fail-closed.
- Zero edits to frozen `v1.0`, closed `v1.0r`, closed `M10P-N01`, `docs/ssot`, or `benchmarks/qualification.py`.

## Non-Blocking Residual Notes (`LOW` / `TRADEOFF`)
- `#5a/5b` intermediate CPU-fallback `max_backward_error` / stale `last_wrms` telemetry.
- `#6` non-injected `SINGULAR_BLOCK`/`BWD_ERR`/`NONFINITE` exit branches and `rodas5p_coop<false>` PTX-verified but not runtime-forced in tests.
- `#7` cooperative launch failure returns `MOSAIC_INTERNAL_ERROR` rather than falling back to `<false>`.
- `#8` unknown `cfg.flags` bits ignored; `#9` `arena_fingerprint()` returns single `d_out_pack` pointer (`is_pointer_stable()` checks all 29 pointers); `#10` `dladdr` symlink relative dir; `#11` ~1 GiB total footprint at full max `(65536, 1024)`; `#12` benign test-only `dlopen` handle.
