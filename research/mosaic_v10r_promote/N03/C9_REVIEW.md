# M10R-N03 Adversarial C9 Review

**Auditor:** Isolated Gemini subagent (`b295ff7c-2428-4e41-90bc-f10dd0dff0b1`, `TypeName="research"`, `Model="inherit"`).
**Model Policy:** 100% Gemini execution — zero local LLMs, zero Bonsai 27B.
**Initial Verdict:** `CHANGES_REQUIRED` (F1 `HIGH`, F2–F6 `MEDIUM`, F7–F9 `LOW`).
**Fix Round 1 Scoped Re-Review Verdict:** **`PASS_WITH_MINOR_NOTES`** (zero blockers; F1–F8 `FIXED`, F9 non-blocking minor residuals).

## Summary of Resolutions

- **F1 (`FIXED`):** Removed `DeviceStepSummary` and `reinterpret_cast`; `rodas5p_finalize_summary_kernel` writes all 6 fields directly to `PdeStepStats *` (sentinel-tested `999.0`/`777` -> `0.0`/`0`).
- **F2 (`FIXED` — parity scope):** `cpu_bwd` and `gpu_bwd` both asserted `<= 1e-13` (`n=16384`: `gpu_bwd=1.640e-14`, `cpu_bwd=1.336e-16`, `max_diff=3.997e-15`). `<= 4 ULP` (`0–1 ULP` measured) governs bitwise-comparable RHS & identical-input WRMS kernels; end-to-end PCR vs banded LU is governed by backward error `<= 1e-13`, `max_diff <= 1e-11`, and `wrms_rel <= 1e-6` (`C[7,j]/h ~ 1e5` amplification of `~1e-16` elimination-order rounding).
- **F3 (`FIXED` — scope boundary):** Pentadiagonal PCR, CUDA FFT/block-Krylov sweeps, and hardware CUPTI allocation counters are scoped out / deferred beyond this slice; zero hot-loop device allocation is backed by static code audit + `arena_fingerprint()` / `is_pointer_stable()`.
- **F4 (`FIXED`):** Expanded tests and `compute-sanitizer` coverage to odd-periodic Allen–Cahn (`side=17, 33`), non-16-aligned Gray–Scott (`side=17`) & Allen–Cahn (`side=18`), global PCR singular/fallback (`n=514, 2048`), `RODAS5P` PCR at `n=16384`, Brusselator window at `n=514`, `atol_vec != nullptr`, and 60 warmed `window_bdf1_solve_host` stability calls.
- **F5 (`FIXED`):** Two-pass `dnrm2`-style max-scaled double-double WRMS (`hi_ulp=0`, `lo_ulp=0`, `zero_scale_inf=1`).
- **F6 (`FIXED`):** `validate_window_cfg` enforces `side == 0` for Brusselator 1D; `tile_grid` guarded to 2D; `window_copy_if_ok_kernel` prevents stale odd-periodic scratch writes on failure.
- **F7/F8 (`FIXED`):** Global flag reads converted to `atomicAdd(..., 0)`; explicit `isfinite` guards added in `rodas5p_stage0_bwd_reduce_kernel`.
- **F9 (`PARTIAL`, non-blocking):** `drain_stream_on_error` added to main host/async returns, aliasing guards added on `d_y == d_y_new_out` and `d_atol_vec == d_y_new_out`, and `work.fallbacks` incremented on window abort. Non-blocking watch items: inner-loop `cudaGetLastError()` early returns inside `window_bdf1_precond_solve` / `brusselator_bdf1_window_sweep`, `brusselator_bdf1_factor_init_kernel` hardcoded `0.02/1.0/3.0`, and pre-existing `cowork_switcher` concurrent-load flake.
