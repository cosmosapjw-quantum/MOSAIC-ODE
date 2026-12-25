# M10R-N05 Adversarial C9 Review

**Auditor:** Isolated Gemini subagent (`1f50179f-9518-4332-845c-d9f5ab1641be`, `TypeName="research"`, `Model="inherit"`).
**Model Policy:** 100% Gemini execution — zero local LLMs, zero Bonsai 27B.
**Initial Verdict:** `CHANGES_REQUIRED` (F1–F2 `HIGH`, F3–F5 `MEDIUM`, F6–F8 `LOW`).
**Fix Round 1 Scoped Re-Review Verdict:** **`APPROVED`** (all F1–F8 verified `FIXED` on disk against final rebuilt binaries, fresh L3 JSONL/ledger/policy, and fresh sanitizer logs).

## Summary of Resolutions

- **F1 (`FIXED` — `HIGH`):** Isolated synthetic `DIAG_STIFF` `GraphEpoch` step/residual counters into `epoch_proxy_counters` (`graph_epoch_proxy_{accepted,rejected,residual_evals}=4/12/16`) while keeping CUDA launches/bytes/sync/`graph_epoch_ns` billed; all 16 arms match `accepted_steps=107, rejected_steps=1`. Marked `coupling_mode: "shadow_sidecar_verified"` in `INTERACTION_LEDGER.json` (`pruned: []`).
- **F2 (`FIXED` — `HIGH`):** Preserved raw `pairwise_log_cost_interaction` verbatim AND added `cold_init_s`, `active_seconds`, `cold_init_subtracted_interaction` (point + 10,000-draw PCG64 bootstrap CI, seed `20261214`), `cold_init_amortization_shift_log`, `cab_over_min_ca_cb`, `active_cab_over_min_ca_cb`, `direct_contrasts`, and `baseline_pstate_warning` (`B` `23.90 ms` vs non-`G` GPU arms `9.15 ms`). All 7 raw quads honestly labeled `"confounded_by_shared_cold_init"`. Fixed `_choose_arm_b_policy` to test active `TE` CI lower bound `> 0` AND `bte_active_s <= ba_active_s` (never `TH`), freezing `enabled_module_flags_when_cpu_wins: "B"` and `enabled_module_flags_when_gpu_admitted: "BA"`.
- **F3 (`FIXED` — `MEDIUM`):** Pure native Brusselator (`case_id < 2`) with `MOSAIC_DERIV_FORBIDDEN` returns `MOSAIC_PERMISSION_DENIED` (`5`, 0 RHS/Jacobian evals). `cpp/python_module.cpp` rejects `forbidden` + non-`None` `jacobian` before the `rhs` branch and enforces `PyCallable_Check(jac_obj)`.
- **F4 (`FIXED` — `MEDIUM`):** Added `DiscreteResidualKind::ExplicitRkOutputCheck` for DOPRI5 output checks; removed erroneous `false_acceptances += 1` on blocked rejections; incremented `counters.jacobian_evals += 1` on `used_gpu_pcr` (`BG=108` vs `B=107`).
- **F5 (`FIXED` — `MEDIUM`):** Fresh post-edit timestamps strictly ordered; `asan_ubsan.log` (`8/8`, `0.36s`) and `compute_sanitizer.log` (`memcheck:BAGETHMW` `7205` launches `0` errors `RC=0`, `racecheck:BAGETHMW` `7205` launches `0` hazards `RC=0`, `synccheck:BAETHMW` `4180` launches `0` errors `RC=0`, `synccheck:BG` graceful CPU fallback `0` errors `RC=0`) carry exact UTC timestamps and binary SHA-256s matching the final campaign binaries.
- **F6–F8 (`FIXED` — `LOW`):** Added `eess_stencil_calls` (`BT`/`BTH=108`), documented `RTLD_NODELETE` in `include/mosaic_ode/companion_loader.hpp`, added `json_escape` in `benchmarks/native_factorial_driver.cpp`, and raised `ValueError` for invalid `case_id` in `cpp/python_module.cpp`.

## Verified Hash Chain & Non-Blocking Residuals

- `driver_sha256`: `ee251b810bc39e613d755cc5a1330157ec23faf0d65ad16e489d7ab58f3111d8`
- `cuda_lib_sha256`: `ed8dc9ccffa1ada442ea7b2d691d920e643534f2f55dfad10fb2d9f904bb47b3`
- `raw_jsonl_sha256`: `ec1fa63e47504283944553b7c613d29281728cbcf8a074e47d3c54928a6a6532`
- `upstream_calibration_policy_sha256` (`M10R-N01`): `fb8d4da749974605267195b3e3bbd73ed428c479b9a43d4e1fa38547b714d72c`
- `policy_sha256` (`FROZEN_CONFIRMATION_POLICY.json`): `7fd5d6f3246ce37a33a3b77acca34e6c8f85b74b402610075a4c3e1213a2a757`
- Non-blocking residuals for `M10R-N06`: `shared_host` loadavg `[4.89, 4.66, 5.01] -> [10.31, 5.9, 5.4]`; CUDA 13.5 `synccheck` does not instrument device-side conditional graph launch (`BG` cleanly falls back to CPU with `0` errors); `coupling_mode: "shadow_sidecar_verified"` (closed-loop auxiliary proposal injection beyond `M10R-N05`); `baseline_pstate_warning` also affects active `G_ETH` / `MW_BGETH` CIs.
