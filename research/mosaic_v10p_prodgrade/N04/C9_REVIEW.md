# M10P-N04 Independent Adversarial C9 Review

- **Reviewer:** `868b60f8-62b7-4f3c-8554-13a305bf96bd` (isolated `research` subagent, Gemini `Model="inherit"`, zero local LLMs)
- **Plan / Node:** `MOSAIC-V10P-PRODGRADE-20261226` / `M10P-N04`
- **Base Commit:** `14d12d2d9e5bd547ed4524595d1a488254255b27`
- **Final Verdict:** **`PASS_WITH_MINOR_NOTES`** (zero `CRITICAL` defects, zero false acceptances, `MEDIUM-1` closed via bounded `BAGETHMW` `racecheck`)

## Verified Binaries & Policy Chain
- `build-cuda-verify/libmosaic_cuda_fast.so`: `16c0269b1801e2fd8677b1d1974ef8b97bcfecc59266a951df35b71e47587b39` (strictly **4** exported symbols, 0 `libtorch`, 0 `libnvrtc`, `--fmad=false`)
- `build-cuda-verify/weaveode_closed_loop_jfnk`: `cba32f28093d56468a3468227f6c2977964c17868d3c051f397f719b0797e0a0`
- `build-cuda-verify/mosaic_native_factorial_driver`: `b878610af49f2c5dd23f092c0e61877de2cd1f1d8c406ead1ac376d6d1b5c032` (0 `libtorch`, 0 `libcudart`, 0 `libnvrtc`)
- `FROZEN_PRODGRADE_POLICY.json` `policy_sha256`: `842dbd11d2db2dc4e7a09adc546a195be741940eb405cab7b465989da147f4cf` (chains `M10P-N01` `84a2764eda4cad0244ba7bbdb2dd72706d9b28df88261dc27c412822973d630c`)
- `raw_factorial_closed_loop.jsonl`: `1a8ec6209103d639d67c77bde7fcfdfd9d72d7b4b99d41d3615a88ccf4cbb1eb` (80 unique procs, `unavailable: {}`, `total_false_acceptances: 0`, `all_repeats_matched_tau: true`)
- `INTERACTION_LEDGER_CLOSED_LOOP.json`: `a2da23b4162b35a8d69009036614410a3ebd1a2a4a608ee9fec32390e88c3a4c` (PCG64 seed `20261214` 10k bootstrap verified `< 1e-12`)

## Key Findings & Disclosures

| ID | Sev. | Tag | Status / Disclosure |
|---|---|---|---|
| **HIGH-1** | `HIGH` | `TRADEOFF` / `INFORMATIVE_FAILURE` | **Disclosed:** Legacy steady-state `homotopy_continue` (`f(y; B=lambda)=0`) runs inside `H` rescue with **0%** acceptance (`homotopy_verified_bdf1 == 0`), accounting for 99.3% of `BEH`'s `90.167 s` (`N=55289`) and driving the headline `5.17x` `BETH`-vs-`BEH` ratio (`T` genuinely pruned `7695->1710` wasted calls). All accepted `H` rescues (`854/855/10/31`) came exclusively from the subsequent `s=0.5` BDF Newton homotopy; `eess_seeds_accepted == 0` in `BGETHMW`/`BAGETHMW` (dominated by `W`). |
| **MEDIUM-1** | `MEDIUM` | `DEFENDED` (closed) | **Closed:** Appended bounded `mosaic_native_factorial_driver --flags BAGETHMW --case 0 --tau 1e-4 --rtol 1e-6 --atol 1e-8 --coupling closed-loop --max-attempts 15` `compute-sanitizer --tool racecheck` to `N04/compute_sanitizer.log` (`2026-12-26T07:36:37Z..07:36:48Z`, **`0 hazards displayed (0 errors, 0 warnings)`**, `RC=3` expected from `--max-attempts 15`, covering all 6 co-executing CUDA kernels). |
| **MEDIUM-2** | `MEDIUM` | `TRADEOFF` | **Disclosed:** `calibrate_device_resident_cold_gate_from_cal_only` hard-codes `bdf_rtol_scale=0.01` and `rescue_trigger_wrms=50.0` (while `cal_cpu_median_ns` and `rtol/atol` derive strictly from `M10P-N01` `cal-0`/`cal-1`, and `n=2048/4096` were untouched). `decision_basis` (`enabled_module_flags_when_gpu_admitted: "BA"`, `measured_l3_companion_cold_init_ns_median: 221303110.0`) summarizes the `n=512` L3 factorial run. |
| **MEDIUM-3** | `MEDIUM` | `TRADEOFF` | **Disclosed:** Minor accounting nuances: (a) `work.fallbacks` 2x double-counts failed `homotopy_continue`; (b) `counters.online_update_*` vs `module_stats.adapter_*` diverges slightly when `M` on/`G` off (`BM`: `759 vs 755`); (c) `std::vector<double> psi_hom(dim)` allocates inside the `H` rescue loop; (d) `G_ETH`/`MW_BGETH` reflect Amdahl dilution / `W` suppressing `E+T+H`, conservatively withheld from `synergy_positive_active`. |
| **LOW-1..8** | `LOW` | `TRADEOFF` | Non-blocking hygiene notes: `restart>0` non-finite `beta` SMW fault flag, stale `f_cur` on stagnation, dead `smw_eta`, partial `isfinite` host config validation, `cpu_smw` init on `M&&G` GPU fallback, ignored `sys.rhs` return on `psi_hom` setup, `closed_loop` separate `long double` residual/Milne check, and `cuda_kernel_launches` count on failed launch / pageable host buffers. |

## Core Verification Highlights
- **False-acceptance gate (`DEFENDED`):** Every accepted step unconditionally re-evaluates CPU `sys.rhs`, `long double` discrete BDF1/BDF2 residual (`<= 0.05`), and variable-step Milne LTE (`<= 1.0`). Zero false acceptances across all 80 runs; `CouplingMode::ShadowSidecarVerified` preserved untouched (`tests/test_v10r_factorial.py` passes).
- **ABI & barriers (`DEFENDED`):** `gcc -std=c11 -Wall -Wextra -Wpedantic -Werror -fsyntax-only` `C11_OK`, `sizeof(mosaic_fast_cuda_traj_api_v1) == 128`, strictly 4 symbols, zero `libtorch`/`libnvrtc`, zero missing `__syncthreads()` or `nvcc 13.5` hoisting hazards.
- **Immutability:** zero edits to `cuda/mosaic_cuda_fast.map`, `docs/ssot/*`, `research/mosaic_v10r_promote/*`, `research/mosaic_v10p_prodgrade/N01..N03/*`.
