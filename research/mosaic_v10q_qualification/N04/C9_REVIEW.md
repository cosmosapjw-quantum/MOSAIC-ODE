# M10Q-N04 Independent C9 Adversarial Review & Resolution Record

- **Plan:** `MOSAIC-V10Q-QUALIFICATION-20261226`
- **Node:** `M10Q-N04` (`numerical_battery`)
- **Base SHA:** `d23335b09c75ee664e3eadf150d47aaff4d9bf8b`
- **Independent Reviewer:** `02b8c002-b32e-4bbe-9a11-d5918213aa89` (`research`, Gemini `Model="inherit"`)
- **Initial Verdict:** `NEEDS_MORE_EVIDENCE` (0 Critical, 3 High, 3 Medium, 1 Low)
- **Post-Fix Status:** All 3 High findings + actionable Medium/Low findings resolved and re-verified live.

## Finding-by-Finding Resolution

### High Findings
1. **Same `last_t1_ - last_t0_` rounding bug in `bdf_nordsieck.cpp:878` (live-reproduced `fa=159`/`401` on `t0=1e4, h<<t0`):**
   - Fixed `cpp/integrators/bdf_nordsieck.cpp:878` to record `rec.h = h_cur_;` (exact step size fed to Nordsieck/Newton).
   - Added regression test `test_oracle_bdf_large_t0_small_h_exact_h_audit` in `tests/test_v10q_step_oracle.py`.
   - GPU `audit_meta` `h_eff = t_new - t_cur` fix (`cuda/device_trajectory_kernels.cu`) scheduled for `M10Q-N05`.
2. **PDE RHS IC/BC/component-order parity checked only `y0` (masking BCs and symmetry):**
   - Expanded `benchmarks/run_v10q_battery.py` to verify BOTH `y0` AND a fixed-seed asymmetric perturbed state (`rng(20261227)`, `y0 + 0.1 * N(0,1)`), exercising non-constant boundary/ring cells and axis orientation across all 4 PDE systems (`<= 1e-13` stencil-scaled).
3. **NVRTC 4/4 not `step_oracle` audited; `traj_sha256` only echoed:**
   - Explicitly labeled NVRTC 4/4 entries `"audit_scope": "parity_only_no_step_ledger", "false_acceptances": null` (never counted as step-oracle audited).
   - Added active `compute_traj_sha256(...) == meta["traj_sha256"]` verification AND `final_ledger_y1_matches_traj_end` check across native closed-loop JFNK and all 4 cohort GPU PDE routes (`bruss512`, `bruss2048`, `gray_scott2048`, `allen_cahn4096`).

### Medium & Low Findings
4. Added strict assertions on Robertson BDF (`r7b["success"]`, mass drift, `min_conc >= -1e-10`, `rel_l2 <= 1e-4`), Riccati (`terminal_event`, no post-event samples, dense OOB rejection), Chirp `forbidden` `method_switches == 0`, Pitchfork negative branch (`y0 = -0.05 -> -1.0`), Problem 12 (`coupling_mode == "closed-loop"`, `jfnk_gpu_solves > 0`, `fallback_triggered == 0`), stiff `h*lambda` PR/NN4 exact step/zero-rejection assertions, and clarified Problem 04 `LAWSON` `audit_note`.
5. Added `endpoint_err` and `interior_max_err` separation on `brusselator_1d_512_native_closed_loop` and Problems 5, 6 (`tanh`), and 7.
6. Rebuilt `build-verify/mosaic_cohort_cowork_v10p` (explicit `EXCLUDE_FROM_ALL` target) alongside `build-cuda-verify` so CPU fallback shares the `rodas5p_causal.cpp` and `bdf_nordsieck.cpp` fixes.
7. Residual risks recorded for `M10Q-N05..N09`: GPU `audit_meta` `rec.h`, `brusselator_2048` `tau=1e-8` tight ~10% `d_ref` margin, and NVRTC step-level ledger support.
