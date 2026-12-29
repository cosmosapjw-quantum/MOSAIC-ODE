# Independent C9 Audit Record — `MOSAIC-V10Q-QUALIFICATION-20261226` (`M10Q-N10`)

## Pass 5 — Dedicated-Host Launchers (`N08`/`N09`), `cell_routes`, & Pass 4 LOW Closures Delta Audit (`e5ec4fa..11ca136` + `N10/`)

- **Auditor Subagent:** `601507ae-a91a-40f3-b10f-f87b16a2ce2f` (Gemini, `TypeName="research"`, `Model="inherit"`, strictly read-only)
- **Overall Verdict:** **`PASS_WITH_MINOR_NOTES`**
- **Severity Counts:** **`CRITICAL`: 0 | `HIGH`: 0 | `MEDIUM`: 0 | `LOW`: 5**

### Pass 4 LOW 1–4 Closures Verified
- **`LOW-1` (`cpp/cowork/integrated_driver.cpp:2504-2522`):** **CLOSED** — `!flag_w && !flag_h` `stale_cache` perturbs candidate (`+10.0`), evaluates real FP64 `eval_bdf_wrms(...)`, bills `residual_verify_ns`, increments `residual_verifications`/`bdf1_candidates_verified`, and rejects into `aux_proposals_rejected`/`adapter_rollbacks`/`counters.fallbacks`.
- **`LOW-2` (`run_v10q_external.py:236-268`, `run_v10q_campaign.py:48-78,114-121,372-395`):** **CLOSED** — non-dict JSON, corrupt JSON, `admissible_cells=True/False/[123]/[""]/[]/None/dict/str`, and `require_cell_routes=True` rejected cleanly with zero `TypeError`/`AttributeError`.
- **`LOW-3` (`run_v10q_campaign.py:134-196`):** **CLOSED** — strict `type(...) is int` on `warmups`/`outputs`, `a_arm.get("gpu") is False`, `b_arm.get("gpu") is True`, and dict/iterable guards on `row`, `cell`, `A`, `B`, `dis`, and `cold_rows`.
- **`LOW-4` (`run_v10q_external.py:20-21,123-131,194-224`):** **CLOSED** — `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` set before `import numpy`/`import scipy` and enforced in child subprocesses (`_run_scipy_subproc`, `_run_mosaic_cpu_cal`, `_run_mosaic_cold_confirm`).

### Launcher & Policy Enrichment Verified
- `run_v10q_factorial.py:224-266` (`maybe_freeze_policy`): derives `cell_routes` strictly from calibration `COST.json` (`serial-gpu`/`overlap-cowork`/`cpu-abstain`), backward-compatible with minimal dicts.
- `run_v10q_external.py:271-458,608-615`: `confirmation_15_ab_ba_pairs_implemented: True`; publishes `speed_ratio`/`PCG64(20261214)` CI95 only when pre/post `host_dedicated`, `pairs == 15`, and strict two-metric matching holds on all 15 AB/BA pairs; contaminated `host_end` writes `EXTERNAL_CONTAMINATED_ABORT.json`.
- `run_v10q_campaign.py:224-577`: plain timed arm without `--audit-ledger`, `--cold-mode` only on `phase=="cold" and arm=="B"`, `CUDA_CACHE_PATH` popped/removed before audit replay, replay cached only on `audit_sha == plain_sha and replay_passed`, refuses `0` processes if pre-flight fails; `runner_ready_for_dedicated_host: true`, `join_gate_ready_for_dedicated_host: true`, `live_launcher_implemented: true` aligned 4/4 across code, `N09/*`, and `N10/RELEASE_DECISION.json`.

### Deferred Low Notes (non-blocking for `HOLD`, tighten before live dedicated-host N09)
1. `run_v10q_campaign.py:529-541`: include `blocks == 15` and `join["passed"]` in `official_campaign_valid` / `CAMPAIGN.json` filename gate.
2. `cohort_cowork_v10p.cpp:2096-2099`: forward `is_cal_case` in `phase == "warm"` Arm B branch (unaffected by `run_live_v10q_campaign`, where `is_cal_case=False`).
3. `run_v10q_external.py:271-281,422-432`: validate policy directly inside `run_dedicated_confirmation_external_matrix` and distinguish `pairs != 15` from host contamination label.
4. `run_v10q_campaign.py:295-296`: kill/reap `proc` on `TimeoutExpired` in `_execute_timed_arm_and_audit` before removing `cache_dir`.
5. `tests/test_v10q_external.py:94-96`: assert child process observed `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS == "1"`.

*(Pre-existing wording note outside delta: `N09/NODE_CLOSEOUT.json:10` says `"loadavg >= 1.0 and competing_gpu_apps >= 1"`, whereas violation predicate is `or`.)*

### Verified-Clean Highlights (Pass 5)
- Frozen files untouched; empty `git diff 11ca1368393f34881e671380403e30e8b6d20003` across packaged dirs; `docs/ssot/mosaic-v1.0q-qualification-20261226` (`11/11`) and `N06..N09` `SHA256SUMS` (`6/6`, `2/2`, `2/2`, `3/3`) OK; zero `COST.json`/`POLICY.json`/`EXTERNAL.json`/`CAMPAIGN.json`.
- All `14/14` `*sha256*` fields in `N10/PACKAGE_VERIFICATION.json` valid 64-hex matching `N10/logs/*.sha256`; `source.zip` (`fe62c75b...`) identical 4/4; all 4 `lifecycle_*.log` headers confirm `11ca136` and reinstall OK.
- Read-only `pytest` (`18 passed in 10.86s`) and `tools/validate_mosaic_v10q.py` OK.

---

## Pass 4 — Pass 3 Remediation Delta & Clean Repackage Audit (`0076695..c2f2ed5` + `N10/`)

- **Auditor Subagent:** `96548e8d-c87e-48ac-8e05-b31037bd0d45` (Gemini, `TypeName="research"`, `Model="inherit"`, strictly read-only)
- **Overall Verdict:** **`PASS_WITH_MINOR_NOTES`**
- **Severity Counts:** **`CRITICAL`: 0 | `HIGH`: 0 | `MEDIUM`: 0 | `LOW`: 4**

### Pass 3 Closures Verified
- **`M1` (`benchmarks/run_v10q_external.py`):** **CLOSED** — `verify_policy_for_external()` enforces file existence, JSON parse, `canonical_policy_sha256`, and non-empty `admissible_cells`; `official_ready = False` unconditionally (`confirmation_15_ab_ba_pairs_implemented: False`); `best_m is None` marks rows `failed` (`mosaic_cal_tolerance_sweep_unmet`, `m_err=None`) without wasted solve or `[inf, inf]`; `OPENBLAS/OMP/MKL_NUM_THREADS=1` pinned in `_run_mosaic_cpu_cal`.
- **`M2` (`benchmarks/run_v10q_campaign.py` + `N09/*` + `tests/test_v10q_campaign.py`):** **CLOSED** — `runner_ready_for_dedicated_host: false`, `join_gate_ready_for_dedicated_host: true`, `live_launcher_implemented: false` aligned across code, `N09/CAMPAIGN_READINESS.json`, `N09/NODE_CLOSEOUT.json`, and `N10/RELEASE_DECISION.json`; `join_and_assess_v10q_campaign` enforces `type(block) is int and 0 <= block < 15`, `order`, `host == "dedicated_host"`, duplicate `(cell, block)`, finite `0 < seconds <= 120`, `outputs == 101`, `complete is True`, `synchronized is True`, and two-metric `matching()` on `warm_rows` (23 adversarial probes rejected).
- **`L2` (`benchmarks/run_v10q_factorial.py`):** **CLOSED** — `expected_dim` derived from `CAL_SPECS`, `N07_AUDIT` prints actual `exact_matches` (`16/16`), `--verify` asserts `plain_runs_completed == 80`.
- **`L3` (`cpp/cowork/integrated_driver.cpp`):** **CLOSED** — `homotopy_min_alignment` gated on `(hrc == MOSAIC_OK || hres.steps_taken > 0) && std::isfinite(hres.min_alignment)` (`int32_t`, zero warnings).
- **`L5` (`N06/C9_REVIEW.md:24`):** **CLOSED** — updated `L4` split matches `N06/OVERLAP_CONTINUITY.json` (`33+542=575`, `total_work_accepted_steps=1117`, `28+151=179`, `754` total, `fa=0`).
- **`L6` (`mosaic_cache`):** **CLOSED** — unused variable removed from `benchmarks/run_v10q_external.py`.

### Deferred Low Notes (non-blocking, tracked for dedicated-host follow-up)
1. Pass 3 `L4` synthetic `stale_cache` fallback branch when `!flag_w && !flag_h` (`cpp/cowork/integrated_driver.cpp:2504`; `N07` `BAGETHMW` exercises real residual rejection via lines `2164`/`2354`).
2. `admissible_cells` truthiness check vs `isinstance(..., list)` and `pol.get(...)` outside `try` in `run_v10q_external.py:162` / `run_v10q_campaign.py:70,161`.
3. Minor warm-row strict `type(...) is int` (`warmups`/`outputs`), `a_arm.get("gpu") is False`, and malformed dict/iterable guard gaps in `join_and_assess_v10q_campaign` (`run_v10q_campaign.py:88-127`).
4. In-process SciPy BLAS/OpenMP thread pinning nuance in `_run_scipy_cal` (`run_v10q_external.py:136-147`; no impact while `official_ready = False` and `speed_ratios_published = 0`).

### Verified-Clean Highlights (Pass 4)
- Frozen files untouched (`0076695..c2f2ed5` and `2d9d2e0..c2f2ed5`); unstaged `M AGENTS.md` untouched; `docs/ssot/mosaic-v1.0q-qualification-20261226` (`11/11`) and `N06..N09` `SHA256SUMS` (`6/6`, `2/2`, `2/2`, `3/3`) all OK; zero `COST.json`/`POLICY.json`/`EXTERNAL.json`/`CAMPAIGN.json`.
- Empty `git diff c2f2ed5ea837c69731a69a90429a8e11f69cd5a2` across packaged dirs; all `14/14` `*sha256*` fields in `N10/PACKAGE_VERIFICATION.json` valid 64-hex matching `N10/logs/*.sha256`; `source.zip` (`fa92587a...`) identical across all 4 packages; zero C/C++/CUDA warnings.
- `pytest` (`13 passed`), `tools/validate_mosaic_v10q.py` OK, `run_v10q_{factorial,external,campaign}` `--verify` / `--verify-readiness` all OK.

---

## Pass 3 — Phase 1–4 Full Delta Audit (`2d9d2e0..0076695` + initial repackaged `N10/`)

- **Auditor Subagent:** `28e07a06-df33-43ed-991c-3c3fb76762f7` (Gemini, `TypeName="research"`, `Model="inherit"`, strictly read-only)
- **Overall Verdict:** **`PASS_WITH_MINOR_NOTES`** (`CRITICAL: 0 | HIGH: 0 | MEDIUM: 2 | LOW: 6`)
- **Dispositions:** `M1`, `M2`, `L2`, `L3`, `L5`, and `L6` (`mosaic_cache`) **resolved in `c2f2ed5`** (verified in Pass 4); `L1` (`N10/` closeout & `SHA256SUMS`) **resolved here**; `L4` (synthetic `stale_cache` branch) and remaining `L6` provenance notes (`cp311` bundle SHA `e51a680c...` / `c87dde91...` across `git bundle`, contended `handoff_count==0` vs `OVERLAP_CONTINUITY.json` `4/4`, `EXECUTION_STATE.json` `qualified_limited` vs `RELEASE_DECISION.json` `HOLD`) honestly disclosed.

---

## Pass 2 — Pre-Branch-B Hardening & Clean Repackage Delta Audit (`7464e03..2679b64` + `N10/`)

- **Auditor Subagent:** `f5e57082-5321-430a-893b-33ff0fc7997f` (Gemini, `TypeName="research"`, `Model="inherit"`, strictly read-only)
- **Overall Verdict:** **`PASS_WITH_MINOR_NOTES`**
- **Severity Counts:** **`CRITICAL`: 0 | `HIGH`: 0 | `MEDIUM`: 0 | `LOW`: 4**

### Findings & Dispositions
1. **`LOW-A` (pending-audit pin in `tests/test_v10q_release_decision.py`):** **Resolved** — populated `c9_auditor_id` (`f5e57082-5321-430a-893b-33ff0fc7997f`) and `c9_verdict` (`PASS_WITH_MINOR_NOTES`) in `N10/NODE_CLOSEOUT.json` and pinned both current & prior auditor IDs in `tests/test_v10q_release_decision.py`.
2. **`LOW-B` (historical-vs-current phrasing in `N06/C9_REVIEW.md:12` & `N10/C9_REVIEW.md`):** `N10/C9_REVIEW.md` **resolved** here (`1,337` stitched overlap steps, `29,904` total audited steps + `754` `L4` fallback stitched steps). `N06/C9_REVIEW.md:12` retained untouched to keep Commit 1 (`2679b64`) clean; all current JSON artifacts, `README.md`, and `CHANGELOG.md` consistently state `1,337` and `29,904`.
3. **`LOW-C` (`DOPRI5_DENSE` `L4` synthetic suffix failure label):** **Resolved** — annotated `DOPRI5_DENSE (simulated suffix failure)` alongside `RODAS5P_BANDED (real PCR fault injection)` in `N10/RELEASE_DECISION.json`.
4. **`LOW-D` (minor CLI hygiene in `cohort_cowork_v10p.cpp`):** Noted for next Branch B edit — reject negative `--test-init-delay-us` / `--test-cpu-step-delay-us` with exit `2` (currently ignored while serialized; `L2` already asserts `0` on diagnostic runs).

### Verified-Clean Highlights (Pass 2)
- Frozen `SSOT_QUALIFICATION.json`, `benchmarks/qualification.py`, `v1.0`/`v1.0r`/`v1.0p`, `docs/ssot/mosaic-v1.0q-qualification-20261226/` (`11/11` OK), and `cuda/*.cu` untouched vs `7464e03`; `AGENTS.md` unstaged block preserved.
- `ThreadJoinGuard` ordering, `26/26` `accumulate_work_counters_delta` fields matching `include/mosaic_ode/c_api.h:199-227`, `M1` 0-bit `RODAS5P_BANDED` schedule symmetry (`136` steps), `L2`–`L6` enforcement, `COLD_INIT_PROFILE.json` recomputed stats (`cudaGetDevice` `64.728 ms` + `first_ctx_cudaStreamCreate` `98.164 ms`, `99.88%–99.94%` primary context), `COST_DIAGNOSTIC_CONTENDED.json` (12 cells), and `OVERLAP_CONTINUITY.json` (`1,337` + `754` steps, `fa=0`) all independently confirmed.
- `LOW-2` (`README.md:13`), `MEDIUM-1` (`.github/workflows/ci.yml` `fetch-depth: 0`), and `LOW-3` (`N10/logs/*` `SOURCE_COMMIT=2679b64...` headers + verbose lifecycle checks) confirmed resolved.
- `38/38` `*sha256*` JSON fields in `N06/` & `N10/` valid 64 lowercase hex matching `N10/logs/*.sha256` (`source.zip` `d18725f3...` identical across all 4 packages); `N06/SHA256SUMS` (`6/6`) and `N10/SHA256SUMS` (`18/18`) 100% covered; empty `git diff 2679b64009b8729b9b0e197ad03ddf81c619da97` across packaged dirs.

---

## Pass 1 — Prior Whole-Branch Final Release Audit (`eb55e39..5dabb1d` + initial `N10/`)

- **Auditor Subagent:** `602ca416-84b6-49ea-8bc8-89b6aee9d187` (Gemini, `TypeName="research"`, `Model="inherit"`, strictly read-only)
- **Overall Verdict:** **`PASS_WITH_MINOR_NOTES`** (`CRITICAL: 0 | HIGH: 0 | MEDIUM: 2 | LOW: 4`)
- **All findings now resolved across Commit 1 (`2679b64`) and Commit 2:** `MEDIUM-1` (shallow-clone CI guard + `fetch-depth: 0`), `MEDIUM-2` (64-hex `source_commit_file_sha256` + test), `LOW-1` (`companion_loader.cpp:180-192` search order), `LOW-2` (`README.md:13` `20/20 + 2/2` wording), `LOW-3` (persisted `HOST_CHECK.json`, serial/overlap `workspace_create` distinction, full `SOURCE_COMMIT` headers and verbose lifecycle logs across all 4 wheels), and `LOW-4` (`test_v10q_release_decision.py` cross-checks).
