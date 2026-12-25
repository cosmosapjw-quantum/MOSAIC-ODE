# M10R-N01 Independent C9 Review

**Reviewer:** Isolated Gemini subagent (`3c7cb5cb-ca58-47d4-8aa4-f9e09e9ddcf3`, `TypeName="research"`, `Model="inherit"`).
**Model Policy:** 100% Gemini execution — zero local LLMs, zero Bonsai 27B.
**Initial Verdict:** `CHANGES_REQUIRED` (1 HIGH, 2 MEDIUM, 3 LOW) -> **All actionable findings fixed and re-verified.**

## Findings & Resolutions

1. **[HIGH] `evaluate_dense()` corrupted output after rejected/failed/yielded trial (`rodas5p_causal.cpp`):**
   - Root cause: `run_stage_attempt()` mutated `u_stages_` in place without clearing `has_last_step_`.
   - Fix: Clear `has_last_step_ = false;` at the top of `run_stage_attempt()` before trial stages mutate `u_stages_`; re-set `has_last_step_ = true;` only on accepted commit.
   - Regression test: Added rejected-trial + `SessionAdvance::Yield` check in `tests/cpp/test_rodas5p_persistent_session.cpp` verifying `evaluate_dense()` returns `MOSAIC_INVALID_ARGUMENT`.
2. **[MEDIUM] `Rodas5pWorkspace::configure()` retained stale `schedule_`, `epochs_`, `next_schedule_idx_`:**
   - Fix: Reset `schedule_.clear(); epochs_ = {}; next_schedule_idx_ = 1;` in `configure()`.
   - Regression test: Added `configure_schedule()` -> `configure()` -> `advance_to()` check returning `MOSAIC_INVALID_ARGUMENT` with 0 callbacks.
3. **[MEDIUM] `VALIDATION_PROTOCOL.md §3/§4.2` scoping, `E - d > 0` guard, and metadata provenance:**
   - Fix: Added `_error_ok()` enforcing `e >= 0`, `d >= 0`, finiteness, `e - d > 0`, `d <= tau/100`, `e + d <= tau` across `calibrate_v10r_policy.py`, `run_v10r_cpu_confirmation.py`, and `tests/test_v10r_calibration.py`. Enforced single-route input in `select_tolerance()`. Recorded `host: "diagnostic_only"`, `protocol_scope` (Arm-A-only pre-N06 calibration), `git_commit`, `binary_sha256`, and `calibration_input_sha256`. Added runtime disjointness check and nonzero exit on failure in `run_v10r_cpu_confirmation.py`. Regenerated `CALIBRATION_POLICY.json` (`fb8d4da7...`) and `cpu_confirmation_12cells.jsonl` (`12/12` passed).
4. **[LOW] `dense_H` order label (`Order-5` vs global order 4 / $O(h^5)$ local):**
   - Fix: Relabeled comments in `include/mosaic_ode/poly_backbone.hpp` and `tests/cpp/test_rodas5p_persistent_session.cpp` to global order 4 ($O(h^5)$ local, degree-4). Noted algebraic equivalence `H u == D k` (`max diff 3.62e-13`) and stiff Prothero–Robinson local order reduction (`4.074` at $\lambda = -10^4$) in `REPORT_KO.md`.
5. **[LOW] Test & CLI hardening:**
   - Replaced `std::atof` with `std::strtod` + end-pointer check and asserted `SessionAdvance` return enum in `benchmarks/cohort_cpu_v10r.cpp`. Added `AllocGuard` around `evaluate_dense()`, invalid `theta`/`nullptr` checks, and policy-match/disjointness assertions in `tests/test_v10r_calibration.py`.
6. **[LOW] Notes mirroring existing `PersistentExplicitSession` / `solve_to_end`:**
   - Preserved unchanged (`completed_` early return, `MOSAIC_INTERNAL_ERROR` retry, clipped `std::max(proposed_h_, h * factor)` retention) and recorded under residual risks for downstream nodes.

## Re-Verification Status

- `build-verify` Release CTest: `6/6` passed (`rodas5p_persistent_session`: `Brusselator64` factorizations `417 -> 139`, RHS `3334 -> 1109`, `0` heap allocs, `dense_H` local order `5.065`).
- `build-verify/asan` ASan/UBSan CTest: `6/6` passed (`asan_ubsan.log`).
- Disjoint half-grid calibration (`policy_sha256: fb8d4da749974605267195b3e3bbd73ed428c479b9a43d4e1fa38547b714d72c`) and unretuned 12-cell confirmation: **`12/12` passed**.
- Frozen `MOSAIC-V10-PROD-20261214` / `research/mosaic_v10/` / `benchmarks/cohort_cpu.cpp`: untouched.
