# C9 Independent Adversarial Review — `M10Q-N06` (`cost_envelope`, Official Dedicated-Host `refuted_within_scope`)

## Official Dedicated-Host Branch B Result (2026-12-29)

- **Host:** `dedicated_host` pre/post (`loadavg` `0.48/0.54/0.85` → `0.71/0.59/0.85`, `competing_gpu_apps == 0`, RTX 3070 Ti `0% → 1%`)
- **Artifact:** `research/mosaic_v10q_qualification/N06/COST.json` (`official_cost_calibration_valid: true`, `108/108` accuracy-verified runs, `0` SHA overlap vs confirmation refs, `routing_policy_frozen: false`)
- **Outcome:** **`completed` / `refuted_within_scope`** (`admissible_cell_count: 0/12`, both empirical and median ratio; `dominant_barrier_counts: {"both": 12}`).
  - `I_hi`: `141.34–149.01 ms` across all 12 cells (CUDA primary context + `cuInit` floor).
  - `G_hi` vs `0.8 × C_lo`: `cal-0` `16.43/3.66, 21.18/4.78, 58.16/13.28 ms`; `cal-1` `63.93/16.46, 82.26/21.89, 225.94/56.58 ms`; `cal-2` `1.72/0.66, 2.38/0.86, 3.77/1.31 ms`; `cal-3` `2.20/2.02, 2.25/2.18, 4.22/4.04 ms`.
  - LOCO 95% Student-`t` PI primary 3-mode holdout coverage: **`100/108 = 92.59%`** observations, **`33/36 = 91.67%`** cell medians.
  - Refreshed `OVERLAP_CONTINUITY.json`: `4/4` mid-trajectory handoffs (`1,337` stitched steps, `splice_gap=(0.0, 0.0)`, `fa=0`), `M1` `136` steps `0.0` diff, `L4` `RODAS5P_BANDED` `35+540=575` (`total_work=1115`) + `DOPRI5_DENSE` `30+149=179` (`754` steps, `fa=0`).
- **Historical shared-host diagnostic retained untouched:** `COST_DIAGNOSTIC_CONTENDED.json` (listed in `COST.json["negative_experiments_preserved"]`).
- **Audit pending:** C9 Pass 6 independent audit recorded in `N10/C9_REVIEW.md`.

---

## Prior Branch A (`shared_host`) Review — Auditor `c1d393ba-86fd-4572-bdd1-0ccb49ff814c`

- **Auditor Subagent:** `c1d393ba-86fd-4572-bdd1-0ccb49ff814c` (Gemini, `TypeName="research"`, `Model="inherit"`)
- **Verdict:** **`PASS_WITH_MINOR_NOTES`** (`0 Critical`, `0 High`, `1 Medium` pre-Branch-B note, `7 Low` notes)
- **Base Commit:** `0048363d01138008f2d6c2f63946aaef99eb41b2`

## Verified Clean

1. Default `--case` confirmation dimensions (`512, 2048, 2048, 4096`, `side=32, 64`) and `cold_mode="gate"` are completely preserved.
2. `overlap-cowork` thread safety verified (release-acquire `init_done`/`init_ok`, unconditional `init_thr.join()` on all non-throwing paths, zero data races, `cs.destroy()` inside timed window).
3. Strict calibration-vs-confirmation disjointness verified by independent re-hash of all 16 `.npy` files (`0` overlap between `build-verify/references-v10r-cal` and `build-verify/references`). Zero reads of `v10p` warm timings; zero BDF2/JFNK substitution.
4. `OVERLAP_CONTINUITY.json`: all 4 calibration cases verified mid-trajectory handoffs (`splice_t_gap == 0.0`, `splice_y_max_abs_gap == 0.0`, initial pass `1,334/1,334` -> current hardened run `1,337/1,337` stitched `step_oracle` steps, `0` false acceptances, max Radau error `2.748e-9`) plus fast-CPU completion edge case (`handoff_occurred: false`). Diagnostic timing runs pass `0` delay flags.
5. `HOST_CHECK.json` (`12.18 / 13.56` start, `13.61 / 13.79` end, `0` GPU apps -> `shared_host`) and `COST_DIAGNOSTIC_CONTENDED.json` honestly record `official_cost_calibration_valid: false`, `routing_policy_frozen: false`, no `COST.json`/`POLICY.json` created, and `blocked` (NOT `refuted_within_scope`).
6. Frozen `SSOT_QUALIFICATION.json`, `benchmarks/qualification.py`, `v1.0`/`v1.0r`/`v1.0p` ledgers, and `docs/ssot/mosaic-v1.0q-qualification-20261226/SHA256SUMS` (11/11) untouched. Pre-existing `M AGENTS.md` untouched.

## Pre-Branch-B Remediation Completed (Idle-GPU Hardening Pass, 2026-12-27)

All deferred items from auditor `c1d393ba-86fd-4572-bdd1-0ccb49ff814c` are now implemented and verified (while keeping `M10Q-N06` `blocked` under `shared_host` `loadavg 7.03/10.01 >= 1.0`):

- **M1 (`RODAS5P_BANDED` schedule symmetry):** `overlap-cowork` now sets `unclipped_dense_schedule = is_dense_route(route)` and steps clipped to `t_grid[out_j]` for `RODAS5P_BANDED` / non-dense routes. Verified 0-bit identity vs `cpu-abstain` (`cal_case=0`, `rtol=1e-6`, `136` steps, `max_abs_traj_diff == 0.0`, `traj_sha256 == 579097eb376b...`).
- **L1 (RAII thread join guard):** Added `ThreadJoinGuard` around `init_thr` declared after `CompanionSession` and captured atomics/counters.
- **L2 (Telemetry delay/fault flags):** Serialized `test_init_delay_us`, `test_cpu_step_delay_us`, and `test_inject_gpu_suffix_fail` in `ArmTelemetry` and asserted all three are `0` on every diagnostic timing run.
- **L3 (Audit truncation guard):** Checked `copy_audit_steps_host != nullptr`, `accepted_steps > 0`, and `total_st == st.accepted_steps && copied_st == st.accepted_steps` in `overlap-cowork`.
- **L4 (GPU suffix failure -> real-LTE CPU resume):** Resumes `advance_cpu_loop(false)` from the exact handoff checkpoint with delta-based 26-field `accumulate_work_counters_delta` accounting (zero prefix double-counting, preserving discarded GPU API fallback work in `counters.accepted_steps`). Verified across `RODAS5P_BANDED` (real PCR fault injection, `33+542=575` stitched steps, `542` discarded internal GPU-API fallback steps counted in `total_work_accepted_steps=1117`, `fa=0`) and `DOPRI5_DENSE` (simulated suffix failure, `28+151=179` stitched steps, `0` discarded GPU steps, `fa=0`), totaling `754` stitched fallback steps.
- **L5 (Mutually-exclusive CLI validation):** Rejected conflicting `--case`/`--cal-case`, `--high-dim-pcr`, `--phase warm-pairs`, `--phase warm`, and `--arm A` + `--cold-mode` combinations with exit `2` (verified via ASan+UBSan+LSan and `tests/test_v10q_cost_envelope.py`).
- **L6 (Non-mutating host dicts):** Stored sibling top-level `host_check_start` and `host_check_end` in `COST_DIAGNOSTIC_CONTENDED.json` without mutating `host_start`.
- **Cold CUDA init sub-phase profile (`COLD_INIT_PROFILE.json`):** Measured on idle RTX 3070 Ti (`0` competing GPU apps): `cudaGetDevice` `64.728 ms` + `first_ctx_cudaStreamCreate` `98.164 ms` dominate (`rodas5p_1024`: `first=164.355 ms` vs `second=0.200 ms`, `primary_context_share=0.9988`; `erk2d_1024`: `first=160.620 ms` vs `second=0.091 ms`, `primary_context_share=0.9994`). Single-alloc consolidation saves `<0.05 ms`; `CUDA_MODULE_LOADING=LAZY` vs `EAGER` saves `~10.9 ms` (`155.731` vs `166.596 ms`).
