# MOSAIC-V10P-PRODGRADE-20261226 Whole-Branch Independent Adversarial C9 Final Review

- **Reviewer:** `3719327b-83fe-46b5-8e07-e8687c6aecaf` (isolated `research` subagent, Gemini `Model="inherit"`, zero local LLMs, zero Bonsai 27B)
- **Scope Audited:** `1fd33a4..cbee565` (`M10P-N01`–`M10P-N06`, 99 files changed, `+42,511 / -539`)
- **Audit Verdict:** **`PASS_WITH_MINOR_NOTES`** (zero `CRITICAL`/`HIGH` blockers, zero `[REJECTED_SHORTCUT]`, zero false acceptances)
- **Terminal Release Decision Ruling:** **`SCOPED_RC`** (`PRODUCTION_RELEASE` **REFUSED** because `cold_official["passed"] == False`)

## 1. Independent Quantitative & Gate Verification

| Check | Status | Tag | Verified Result |
|---|---|---|---|
| Cold 180-pair qualification (`cold_pairs.jsonl`) | PASS (error match) / FAIL (official host) | `DEFENDED` | `180/180` strict `matching()<=1.25` (`0` `gray_scott` misses, max ratio `1.077788`), `360` unique procs/PIDs, `0` false acceptances, `gpu_pairs=0` (frozen gate abstention), `host="shared_host"` (`loadavg` `18.95..40.24`), `assess(cold_rows)` **`passed=False`**, PCG64 `0.9764x [0.9359, 1.0176]`. Even counterfactual `dedicated_host` yields `passed=False` (`gpu_pairs=0`). |
| Warm 180-pair device-resident GPU (`warm_pairs.jsonl`) | PASS | `DEFENDED` | `180/180` strict `matching()<=1.25` (max ratio `1.077789`), **`gpu=180/180`**, **`h2d=1/d2h=1/launch=1`**, `0` fallbacks, `0` false acceptances, max Brusselator `bwd=2.066e-14`. Overall **`1.0902x [1.0804, 1.1013]`**: `allen_cahn` **`3.8411x`**, `gray_scott` **`1.3183x`**, `brusselator` clipped `0.5282x`. |
| `MOSAIC_TRAJ_FLAG_CLIP_OUTPUTS` fairness | PASS | `DEFENDED` | Opt-in `4u` (default `0u`) only lands on output grid points (`107/136/381` matching CPU `RODAS5P_BANDED`); tolerances, DD WRMS, `bwd<=1e-11`, and `matching()` unchanged; `step_fixed` appears only in fixed-step crossover diagnostic. |
| Policy & provenance chain (`N01 -> N04 -> N06`) | PASS | `DEFENDED` | `N01` (`84a2764e...`) -> `N04` (`842dbd11...`) -> `N06` (`QUALIFICATION.json`) exact match; `N01..N05` `NODE_CLOSEOUT.json` artifact SHA-256s `25/25` match; `finalize-only` verbatim raw-file preservation. |
| Separated `high_dim_crossover.json` & `external_scipy.json` | PASS | `TRADEOFF` / `INFORMATIVE_FAILURE` | Strictly excluded from `assess`. Crossovers: PCR `4.300x/4.014x` (`16384`), Brusselator unclipped `5.827x` (`16384`), Gray-Scott `5.025x/4.921x` (`8192`), Allen-Cahn `9.802x/9.894x` (`16384`). SciPy `30/30` meet `tau`, `3/30` strictly matched (`5.91x`/`12.81x`/`11.17x`), honest unmatched `DOP853` `gs2048 1e-8` `0.7087x`. |
| 3-Library GPU Wheel & `wheel_smoke.log` (`cbee565`) | PASS | `DEFENDED` | `libmosaic_cuda_fast.so`: `4` symbols, `0 libtorch`, `0 libnvrtc`, `$ORIGIN/`; `libmosaic_nvrtc_fast.so`: `1` symbol, `0 libtorch`, `$ORIGIN/`; `libmosaic_gpu.so`: `154` symbols, `libtorch`, `$ORIGIN/`. `python -I` smoke: `ENV_MUTATION_CHECK=ZERO`, `AUTO_DENSE_EVENTS_OK`, `NVRTC_GPU_OK: diff=0.000e+00`, `BAGETHMW_CLOSED_LOOP_OK: gpu=True fa=0`, `WHEEL_SMOKE=PASS`. |
| Sanitizers (`asan_ubsan.log`, `device_suite.log`) | PASS w/ note | `DEFENDED` / `INFORMATIVE_FAILURE` | `ASan/UBSan 10/10` + harness smoke (`CTEST_RC=0`); `compute-sanitizer` **`21/21` `memcheck`/`racecheck`/`synccheck` `0` errors/`0` hazards**; `4/5` `initcheck` `0` errors. |
| Immutability | PASS | `DEFENDED` | Zero edits to `SSOT.json` (`HOLD`), `SSOT_REMEDIATION.json` (`SCOPED_RC`), `docs/ssot/*`, `benchmarks/qualification.py`, `benchmarks/cohort_cpu.cpp`, `tests/test_v10_closeout.py`, `tests/test_v10r_closeout.py`, `cuda/block_banded_pcr.cu`. |

## 2. Disclosed Non-Blocking Minor Notes
1. **Pre-existing v1.0r `initcheck` note (`OVERALL_RC=1` in `device_suite.log`):** `weaveode_full_dim_pde_kernels` `initcheck` flagged `174` uninitialized-byte diagnostics on the 40-byte D2H copy of `PdeStepStats` at offset `0x20` inside untouched `cuda/block_banded_pcr.cu` (`stats_out->status` IS assigned at line 775; `cudaMalloc` at line 1273 leaves 4-byte tail padding uninitialized). Benign for `memcheck`/`racecheck`/`synccheck` and numerics.
2. **CUDA 13.5 conditional-graph `synccheck`:** Does not instrument device-side conditional graph launches inside `vector_graph_epoch` (disclosed in `device_suite.log` and `SUPPORT_MATRIX.json`).
3. **`M10P-N04` `HIGH-1`:** Legacy steady-state `homotopy_continue` inside `H` rescue has 0% acceptance (`homotopy_verified_bdf1 == 0`); disclosed in `N04/REPORT_KO.md`, `N04/C9_REVIEW.md`, and `SUPPORT_MATRIX.json`.
4. **Provenance base-commit distinction:** `QUALIFICATION.json["git_commit_base"]`, `asan_ubsan.log`, and `device_suite.log` record `bef67eb` (pre-commit working tree of `M10P-N06`), while `N06/SOURCE_COMMIT` and `N06/wheel_smoke.log` record clean commit `cbee565eb8a2baeb450cc6081a7657fca9c196ba`.

## 3. Conditions for Future `PRODUCTION_RELEASE`
`PRODUCTION_RELEASE` requires (a) dedicated host measurement (`/proc/loadavg` 1m & 5m both `< 1.0`), (b) cold single-IVP GPU admission achieving `ci95_low > 1.0` and every model family geomean `>= 1.0` under frozen `benchmarks.qualification.assess()`, and (c) clean `initcheck` on `cuda/block_banded_pcr.cu`.
