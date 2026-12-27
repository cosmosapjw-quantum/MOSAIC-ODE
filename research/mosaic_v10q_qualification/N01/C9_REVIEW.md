# M10Q-N01 Independent C9 Review & Resolution

- **Reviewer:** Isolated Gemini `research` subagent (`11479230-91e4-42fc-9858-518d7c7ace34`)
- **Initial Verdict:** `NEEDS_MORE_EVIDENCE` (0 CRITICAL, 4 HIGH, 3 MEDIUM, 3 LOW)
- **Disposition:** All 4 HIGH and actionable MEDIUM/LOW findings resolved and re-verified before closing `M10Q-N01`.

## Findings & Fixes Applied
1. **HIGH-1 (`BUILD.json` Problem 12 misstated as unrun):** Fixed — explicitly recorded that Problem 12 **executed** (NVRTC 4/4 GPU + Brusselator 1D native GPU, Gray–Scott/Allen–Cahn native CPU `flags='B'`) and failed strictly because `false_acceptances=None != 0` pending `M10Q-N03`.
2. **HIGH-2 (`test_bad_abi_companion_rejected_by_loader` wrong symbol & weak assertions):** Fixed — stub now exports real `mosaic_get_fast_cuda_api_v1` with `abi_version=999999u` + `library_abi_version() -> 999999u`, plus a second stub missing `mosaic_get_fast_cuda_api_v1`; strictly requires `build-cuda-verify/mosaic_native_factorial_driver` under `MOSAIC_REQUIRE_CUDA=1`; asserts `companion_loaded is False`, `gpu_used is False`, and `fallbacks >= 1` on `rc == 0` (no tautological `rc != 0`).
3. **HIGH-3 (`test_python_gpu_on_rejects_bad_abi_and_missing_lib` misattributed):** Fixed — split into 3 explicit tests asserting `ValueError` (callable & `LAWSON`), `RuntimeError` (`"did not use a GPU"` on built-in bad companion), and `RuntimeError` (`rhs_expr=["-y[0]"]` missing NVRTC).
4. **HIGH-4 (Python 3.11 & 3.13 `157/158`):** Fixed — updated `tests/test_solve_ivp_production.py:67` to preserve installed wheel origin instead of overriding `PYTHONPATH=ROOT/src` (cp312 `.so`) and capture stderr; reran clean wheels (`158 passed, 2 failed` due solely to `-y0` typo in new test; after `-y0 -> -y[0]`, `9/9` passed on 3.11, 3.12, and 3.13).
5. **MEDIUM-5 (provenance/logs/freeze hashes/EXCLUDE_FROM_ALL):** Fixed — saved `ctest_cpu_release.log`, `ctest_cuda.log`, `py311/312/313_freeze_sha256.txt`, recorded all 5 `EXCLUDE_FROM_ALL` targets, scoped `asan_ubsan_lsan.log` honestly to CPU `weaveode_core` + CPU cohort smoke, and added `test_frozen_prodgrade_policy_sha_and_chain` to archived-JSON list.
6. **MEDIUM-6 (`api.py:921` `gpu='on'` skipped when `ok=False`):** Fixed — raises `RuntimeError` whenever `norm_gpu == "on" and not raw["gpu_used"]` regardless of `ok`. Early C++ abort before CPU fallback carried to `M10Q-N02`.
7. **MEDIUM-7 (legacy `false_acceptances == 0` caveat):** Fixed — explicitly noted in `BUILD.json` under `python_312_live_cuda_pytest`.
8. **LOW-8 (missing `CUDA_LIB`-only test):** Fixed — `test_mosaic_require_cuda_fails_when_driver_or_lib_missing` tests both missing driver and real-file-driver + missing `CUDA_LIB`.

## Residual Risks Carried Forward
- `M10Q-N02`: Early C++ abort on built-in `gpu='on'` companion failure; full 7×3 API/event matrix; `.github/workflows/ci.yml` CPU/CUDA split check before `M10Q-N10`.
- `M10Q-N03`: Independent FP64 step-oracle replay replacing unaudited `false_acceptances=None` / legacy `0`.
- `M10Q-N05`: Sanitizer (`initcheck`/`memcheck`/`racecheck`/`synccheck`) + ASan/LSan on Python `_native` & CUDA companion paths.
