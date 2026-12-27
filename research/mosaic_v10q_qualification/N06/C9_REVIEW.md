# C9 Independent Adversarial Review — `M10Q-N06` (`cost_envelope`, Branch A `shared_host`)

- **Auditor Subagent:** `c1d393ba-86fd-4572-bdd1-0ccb49ff814c` (Gemini, `TypeName="research"`, `Model="inherit"`)
- **Verdict:** **`PASS_WITH_MINOR_NOTES`** (`0 Critical`, `0 High`, `1 Medium` pre-Branch-B note, `7 Low` notes)
- **Base Commit:** `0048363d01138008f2d6c2f63946aaef99eb41b2`

## Verified Clean

1. Default `--case` confirmation dimensions (`512, 2048, 2048, 4096`, `side=32, 64`) and `cold_mode="gate"` are completely preserved.
2. `overlap-cowork` thread safety verified (release-acquire `init_done`/`init_ok`, unconditional `init_thr.join()` on all non-throwing paths, zero data races, `cs.destroy()` inside timed window).
3. Strict calibration-vs-confirmation disjointness verified by independent re-hash of all 16 `.npy` files (`0` overlap between `build-verify/references-v10r-cal` and `build-verify/references`). Zero reads of `v10p` warm timings; zero BDF2/JFNK substitution.
4. `OVERLAP_CONTINUITY.json`: all 4 calibration cases verified mid-trajectory handoffs (`splice_t_gap == 0.0`, `splice_y_max_abs_gap == 0.0`, stitched `step_oracle` `1,334/1,334` steps, `0` false acceptances, max Radau error `2.74e-9`) plus fast-CPU completion edge case (`handoff_occurred: false`). Diagnostic timing runs pass `0` delay flags.
5. `HOST_CHECK.json` (`12.18 / 13.56` start, `13.61 / 13.79` end, `0` GPU apps -> `shared_host`) and `COST_DIAGNOSTIC_CONTENDED.json` honestly record `official_cost_calibration_valid: false`, `routing_policy_frozen: false`, no `COST.json`/`POLICY.json` created, and `blocked` (NOT `refuted_within_scope`).
6. Frozen `SSOT_QUALIFICATION.json`, `benchmarks/qualification.py`, `v1.0`/`v1.0r`/`v1.0p` ledgers, and `docs/ssot/mosaic-v1.0q-qualification-20261226/SHA256SUMS` (11/11) untouched. Pre-existing `M AGENTS.md` untouched.

## Deferred Notes Before Any Future Branch B Dedicated-Host Calibration

- **M1 (`RODAS5P_BANDED` solver-mode asymmetry):** `cpu-abstain` calls clipped `advance_to`, whereas `overlap-cowork` sets `unclipped_dense_schedule = true`. Before running official Branch B dedicated-host calibration, match `unclipped_dense_schedule` across both arms (or report clipped vs unclipped CPU baselines separately).
- **L1–L6:** Add RAII join guard (`std::jthread`) around `init_thr`, serialize `test_init_delay_us`/`test_cpu_step_delay_us` in telemetry, add `total_st != st.accepted_steps` truncation check and CPU resume on GPU suffix failure in `overlap-cowork`, tighten CLI mutually-exclusive validation for `--cal-case`/`--case`/`--phase warm-pairs`, and avoid mutating `host_start` dict in-place in `calibrate_v10q_cost.py`.
