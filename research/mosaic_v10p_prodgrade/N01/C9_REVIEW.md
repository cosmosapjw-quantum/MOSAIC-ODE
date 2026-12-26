# M10P-N01 Independent Adversarial C9 Review

- **Reviewer:** `4197d949-0bf9-48e2-809c-69848d9425d3` (isolated `research` subagent, Gemini `Model="inherit"`, zero local LLMs)
- **Plan / Node:** `MOSAIC-V10P-PRODGRADE-20261226` / `M10P-N01`
- **Base Commit:** `5b9bd6736fd46879e0559640df0519e69fd369d9`
- **Final Verdict:** **`PASS_WITH_MINOR_NOTES`** (after Fix Round 1 resolving `F1–F7`)

## Round-0 Findings & Round-1 Resolution

| ID | Round-0 Sev. | Round-1 Status | Evidence Tag | Summary |
|---|---|---|---|---|
| **F1** | `HIGH` | **FIXED** | `DEFENDED` | Deferred regime switches via `pending_switch_` / `pending_target_method_` / `pending_switch_h_` to start of next `advance_one_step`; cleared on `configure()`, terminal event, and completion. Outgoing dense output remains valid across switching step (`VdP mu=100` `saw_switch_dense_ok`). |
| **F2** | `MEDIUM` | **FIXED** | `DEFENDED` | `find_step_events` always executes into `step_event_buf_` (`max(max_recorded_events, num_events)`), tracks `dropped_event_count()`, and stores terminal events in dedicated `terminal_event_record_` / `terminal_event_state_`. |
| **F3** | `MEDIUM` | **FIXED** | `DEFENDED` | Added `has_jac_inf_norm_` to `Rodas5pWorkspace` & `BdfNordsieckWorkspace` (fixing exact-zero-`J` `1e9` lock-in), removed double dwell, and guarded `probe_regime==0` / `probe_trigger`. Verified on piecewise `lambda=200 -> 1` (`switches=2`, final `Tsit5`, `err=1.673e-06`, `0` allocs). |
| **F4** | `MEDIUM` | **FIXED** | `DEFENDED` | `truncate_to_event` clears `completed_ = false` across `PersistentExplicitSession`, `Rodas5pWorkspace`, `BdfNordsieckWorkspace`, and `PolyAutoSession` terminal path. |
| **F5** | `LOW` | **FIXED** | `DEFENDED` | Interior `gb == 0` peeks ahead to reject even-multiplicity tangential zeros; `brent_dekker_refine` returns smaller `|f|` endpoint when `span <= eff_t_tol`. Tangential, exact-endpoint, tiny-span, and `NaN` event tests pass. |
| **F6** | `LOW` | **FIXED** | `DEFENDED` | Multi-step fixed-order `BDF1–5` dense global orders verified (`1.022 / 2.000 / 3.012 / 4.022 / 5.030`); `AllocGuard` wraps `BdfNordsieckWorkspace::advance_to`, `psess`, `nssess`, `osess`, and `pssess`. |
| **F7** | `LOW` | **FIXED** | `DEFENDED` | `jacobian_dense` fallback inside `has_banded_j` gated by `dim <= config.max_dense_dim`; remaining `max_attempts` budget forwarded across switches. |

## Independent Verification Checks (Round 1)
- **Immutable paths untouched:** `SSOT.json`, `SSOT.md`, `SSOT_REMEDIATION.json`, `docs/ssot`, `research/mosaic_v10`, `research/mosaic_v10r_promote`, `benchmarks/qualification.py`, `benchmarks/cohort_cpu.cpp` (`IMMUTABLE_OK`).
- **Fresh timestamp chain:** sources < `mosaic_cohort_cpu_v10p` < `asan/weaveode_dense_events_autoswitch_test` < `asan_ubsan.log` < `CALIBRATION_POLICY_V2.json` < `cpu_confirmation_12cells.jsonl`.
- **`DT_NEEDED` (`build-verify/mosaic_cohort_cpu_v10p`):** only `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` (zero `libtorch`, zero `libcudart`).
- **`asan_ubsan.log`:** `9/9` passed (`0.70s`), `0` sanitizer errors.
- **Hashes & disjoint confirmation:**
  - `policy_sha256`: `84a2764eda4cad0244ba7bbdb2dd72706d9b28df88261dc27c412822973d630c` (MATCH)
  - `binary_sha256`: `f108fc60992f90af4d7caf8e3c64f03133baf01403660606b09e5aa986de316c` (MATCH)
  - Zero reference overlap between calibration (`cal_runs=75`) and confirmation (`disjoint_from_confirmation: true`, `confirmation_references_accessed: false`).
  - Independent `matching(tau, E, E, d) <= 1.25` check: **`12/12` PASSED** (`Gray-Scott 2048`: `1.000001 / 1.000534 / 1.017416`; `Brusselator bwd`: `1.020e-16..1.490e-16`).

## Residual Minor Notes (Non-Blocking, `LOW`)
- **N1 (`LOW`, `INFORMATIVE_FAILURE`):** `poly_session.cpp:798-808` increments `dropped_events_` even for the preserved terminal event when `event_count_ == max_recorded_events`. Skip `++dropped_events_` when `term_hit && i == found - 1` in a future touch.
- **N2 (`LOW`, `INFORMATIVE_FAILURE`):** Within a single step, if `>= step_buf_cap` non-terminal crossings occur strictly earlier than a terminal crossing, `insert_event_chronological` drops the later terminal event. Harmless under normal adaptive stepping with `max_recorded_events=64`.
- **N3 (`LOW`, `TRADEOFF`):** `switch_to_method` archives `prev_view.counters`/`attempts` before checking `rem_attempts == 0` / `span <= 0.0` / sub-solver `configure` return status.
- **Calibration note (`F8`):** Under diagnostic-host `median_s` noise, `allen_cahn 4096 1e-4` moved from `DOPRI5_DENSE` (Round 0) to `TSIT5_DENSE rtol=1e-5` (Round 1), still achieving ratio `(1.000000, 1.000000)`. `kTsit5DenseD` uses the minimum-norm nullspace solution satisfying all 8 order-4 Butcher trees (`<= 8.535e-16`).
- **Audit boundary:** Read-only auditor did not re-run CUDA CTests (`20/20 + 1/1`) or full `pytest` (`92 passed`), relying on implementer report logs for those runs.
