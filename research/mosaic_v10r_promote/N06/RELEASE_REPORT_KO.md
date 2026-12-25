# M10R-N06 출시 자격 검증 보고서 — 180쌍 Cold/Warm AB/BA, 고차원 GPU PCR 교차점, SciPy 대조 및 새니타이저 매트릭스

**계획:** `MOSAIC-V10R-PROMOTE-20261225` · **노드:** `M10R-N06` · **기준 커밋:** `045ca246ff4c86fef372e3e54c2a5a3991d13acc`
**동결 정책 체인:** `M10R-N05` `policy_sha256 = 7fd5d6f3246ce37a33a3b77acca34e6c8f85b74b402610075a4c3e1213a2a757` ← `M10R-N01` `fb8d4da749974605267195b3e3bbd73ed428c479b9a43d4e1fa38547b714d72c`
**정책:** Gemini 단독 수행(Bonsai 27B 및 로컬 LLM 미사용). 동결 `MOSAIC-V10-PROD-20261214` (`HOLD`) 및 `N01`–`N05` 기록은 불변 유지.
**지원 범위:** `identity_mass_ode` 주력(`cold_gpu_speedup_claim = false`), `regular_mass = experimental`, `dae = research_only`.

> **중요:** 이 보고서는 **정식 Cold 자격(`assess`)**, **Cold 진단 요약**, **Warm 180쌍(GPU PCR 포함)**, **고차원 GPU PCR 교차점**, **외부 SciPy 비교**, **새니타이저 매트릭스**를 엄격히 분리한다. 서로 다른 측정 경계를 절대 혼합하지 않는다.

## 1. 정식 Cold 단일 IVP 자격 (`benchmarks.qualification.assess` 원문)

- **호스트 분류 (`/proc/loadavg`):** 시작 `[4.42, 5.31, 5.51]`, 종료 `[24.01, 11.65, 7.76]` → 전 행 **`host = "shared_host"`** (정직 기록; `"dedicated_host"` 위조 없음).
- **독립성:** 12셀 × 15블록 = 180쌍(신규 OS 프로세스 360개, 팔별 빈 임시 `CUDA_CACHE_PATH` 생성·즉시 삭제, `policy_sha256` 동일 검증, 고유 `uuid-pid` ID).
- **`cold_official` 판정 (`benchmarks/qualification.py::assess` 무수정 실행):**
  - **`passed`: `false`**
  - **`valid`: `0 / 180`** (180행 전원 `"order, timing boundary or host"` — `host == "shared_host"`).
  - **`PRODUCTION_RELEASE` 불가.**

## 2. Cold 180쌍 진단 요약 (`official = false`, `shared_host` 및 `gpu_pairs = 0`)

- **오류 정확도 한계(`E + d <= tau`, `d <= tau/100`, `E - d > 0`):** **`180 / 180` 쌍 통과**, `false_acceptances_total = 0`, `fallbacks_total = 0`.
- **엄격 `matching()` 결과:** **`135 / 180` 유효**, **`45 / 180` `"unmatched"` (전원 `gray_scott 2048`)**.
  - 원인(솔버 결함 아님): `DOPRI5` 오차가 매우 작아 외부 참조 불일치(`d_l2 = 1.491e-11`, `d_wrms = 1.726e-11`)가 오차의 ~12%를 차지하여, `A`·`B` 궤적이 비트 일치함에도 `(E + d)/(E - d)`가 `1.25`를 미세 초과(`tau=1e-4, 1e-6`: `l2` 비 `1.2655`; `tau=1e-8`: `l2` 비 `1.2750`, `wrms` 비 `1.2513`). `E + d = 1.42e-10`은 목표 `tau=1e-8`보다 70배 작다.
  - 임계값(`1.25`) 완화, 참조 재생성, 쌍 교체 일체 없음 — 원문 보존.
- **`WorkModelColdGate` 기권/GPU 실행 비율:** **`abstentions_cpu_only = 180 / 180` (`gpu_pairs = 0`)**.
  - 동결 `cold_init_ns_measured_median = 125.86 ms`가 12개 확인 셀의 `0.8 * cpu_est_ns`를 모두 초과하여 제로-`dlopen` CPU `"B"` 경로 선택(콜드 GPU 가속 주장 불가).
- **비-`gray_scott` 9셀(135쌍) 진단 부트스트랩(`PCG64(20261214)`, 10,000회, 비공식):**
  - 전체 `A/B` 기하평균 **`0.9973`**, 95% CI **`[0.9485, 1.0483]`** (`brusselator: 1.0054`, `allen_cahn: 0.9813`).

| 모델 | 차원 | `tau` | 경로 | `med A (s)` | `med B (s)` | `A/B` | `gpu` | `l2` (`d`) | `(E+d)/(E-d)` | `matching()` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `brusselator` | 512 | `1e-4` | `RODAS5P_BANDED` | 0.02833 | 0.02833 | 1.000 | 0/15 | `5.617e-6` (`4.48e-11`) | 1.0000 | `PASS` |
| `brusselator` | 512 | `1e-6` | `RODAS5P_BANDED` | 0.03487 | 0.03576 | 0.975 | 0/15 | `1.418e-7` (`4.48e-11`) | 1.0006 | `PASS` |
| `brusselator` | 512 | `1e-8` | `RODAS5P_BANDED` | 0.06494 | 0.06883 | 0.944 | 0/15 | `1.203e-9` (`4.48e-11`) | 1.0775 | `PASS` |
| `brusselator` | 2048 | `1e-4` | `RODAS5P_BANDED` | 0.05810 | 0.07149 | 0.813 | 0/15 | `5.616e-6` (`4.50e-11`) | 1.0000 | `PASS` |
| `brusselator` | 2048 | `1e-6` | `RODAS5P_BANDED` | 0.08157 | 0.06095 | 1.338 | 0/15 | `1.417e-7` (`4.50e-11`) | 1.0006 | `PASS` |
| `brusselator` | 2048 | `1e-8` | `RODAS5P_BANDED` | 0.15253 | 0.15258 | 1.000 | 0/15 | `1.202e-9` (`4.50e-11`) | 1.0778 | `PASS` |
| `gray_scott` | 2048 | `1e-4` | `DOPRI5` | 0.02250 | 0.02088 | 1.078 | 0/15 | `1.272e-10` (`1.49e-11`) | **1.2655** | `unmatched` |
| `gray_scott` | 2048 | `1e-6` | `DOPRI5` | 0.02388 | 0.02400 | 0.995 | 0/15 | `1.272e-10` (`1.49e-11`) | **1.2655** | `unmatched` |
| `gray_scott` | 2048 | `1e-8` | `DOPRI5` | 0.01953 | 0.01784 | 1.095 | 0/15 | `1.233e-10` (`1.49e-11`) | **1.2750** | `unmatched` |
| `allen_cahn` | 4096 | `1e-4` | `DOPRI5` | 0.03632 | 0.04881 | 0.744 | 0/15 | `1.973e-9` (`1.00e-12`) | 1.0010 | `PASS` |
| `allen_cahn` | 4096 | `1e-6` | `TSIT5` | 0.05449 | 0.04045 | 1.347 | 0/15 | `9.244e-10` (`1.00e-12`) | 1.0022 | `PASS` |
| `allen_cahn` | 4096 | `1e-8` | `DOPRI5` | 0.03636 | 0.04346 | 0.837 | 0/15 | `2.618e-10` (`1.00e-12`) | 1.0077 | `PASS` |

## 3. Warm 180쌍 AB/BA (`warm_pairs.jsonl`, Cold와 엄격 분리)

- **실행 구성:** 셀당 워밍업 3회 후 재사용 워크스페이스에서 15 AB/BA 교대 블록 실행(매 IVP 수치 상태 초기화).
- **강성 `brusselator` GPU PCR 전용(6셀, 90쌍):**
  - `valid = 90 / 90` 엄격 매칭 통과, `gpu_pairs = 90 / 90`, `pcr_steps_total = 18,870`, **`pcr_fallbacks_total = 0`**, **`false_acceptances_total = 0`**.
  - 전체 `A/B` 기하평균 **`0.3592x`**, 95% CI **`[0.3560, 0.3626]`** (셀별 `geomean_speedup`: `n=512` `0.222–0.230x`; `n=2048` `0.566–0.575x`). 즉 확인 차원(`n<=2048`)에서는 워밍업 후에도 CPU 밴드 LU가 GPU PCR보다 빠르다.
- **명시적 2D(`gray_scott`, `allen_cahn`, 90쌍):** 제로-`dlopen` CPU `DOPRI5`/`TSIT5` 유지(`gpu = 0/90`, 셀별 `geomean_speedup`: `0.933–1.092x`). 정확도 한계 **`180/180` 통과**(`matching()`은 Cold와 동일하게 `gray_scott` 45쌍 `unmatched`).

## 4. 고차원 GPU PCR vs CPU 밴드 LU 교차점 (`high_dim_crossover.json`, `diagnostic_only`, `shared_host`)

동일 `h = 1e-3, rtol = 1e-8, atol = 1e-10` 및 동일 초기상태에서 측정(`warmups=3, repeats=5, steps=10`, H2D/D2H·동기화 전액 포함). 주: `cpu_bwd = 0.0`은 `Rodas5pWorkspace::factor_banded_lu`가 `last_backward_error_`를 미기록하기 때문이며 오차 0을 의미하지 않는다.

| `n` | CPU 1-step (µs) | GPU 1-step (µs) | 1-step 속도비 | CPU 10-step (µs) | GPU 10-step (µs) | 10-step 속도비 | `multi_max_diff` | `gpu_bwd` | `fallback` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 91.9 | 480.7 | 0.191x | 922.4 | 4489.5 | 0.205x | `4.00e-15` | `2.84e-16` | 0 |
| 2048 | 376.7 | 573.2 | 0.657x | 3716.1 | 6647.6 | 0.559x | `2.66e-15` | `7.62e-16` | 0 |
| **4096** | 699.6 | 649.5 | **1.077x** | 7051.2 | 7277.1 | 0.969x | `3.55e-15` | `1.47e-15` | 0 |
| **8192** | 1529.2 | 705.0 | **2.169x** | 15938.0 | 8019.1 | **1.988x** | `2.53e-14` | `3.87e-15` | 0 |
| **16384** | 3116.0 | 1004.4 | **3.102x** | 31462.2 | 10032.3 | **3.136x** | `3.24e-14` | `1.64e-14` | 0 |

- 경험적 교차점: **1-step `n = 4096` (`1.077x`)**, **10-step `n = 8192` (`1.988x`)**; `n = 16384`에서 **`3.10–3.14x`**. 전 차원 `pointer_stable = true`, `pcr_fallback = 0`.

## 5. 외부 SciPy 비교 (`external_scipy.json`, `scipy 1.18.1`, `assess()`와 엄격 분리)

- **30/30 항목 목표 `tau` 달성**(`misses = []`). 엄격 오차 매칭(`matched_vs_arm_a = True`)은 2건:
  - `brusselator 512 tau=1e-4 Radau`: Cold Arm A `0.0283s` vs `Radau` `0.1121s` (**`3.96x`**).
  - `brusselator 2048 tau=1e-4 Radau`: Cold Arm A `0.0581s` vs `Radau` `0.6454s` (**`11.11x`**).
- 나머지 28건은 오차 미매칭(`raw_ratio`는 참고치이며 매칭 속도비 주장에 사용 금지): 특히 `gray_scott 2048`에서 `DOP853`은 원시 시간이 더 빠르나(`0.0075–0.0142s` vs Cold Arm A `0.0195–0.0239s`, Warm Arm A `0.0065–0.0067s`), `Arm A`의 오차(`1.23–1.27e-10`)가 `DOP853`(`7.48e-10–5.02e-6`)보다 6–40,000배 작다.

## 6. ELF 격리·패키징 및 새니타이저 매트릭스

- **제로-LibTorch/제로-`libcudart` 확인:** `build-verify/mosaic_cohort_cowork_v10r` 및 `build-cuda-verify/mosaic_cohort_cowork_v10r`의 `DT_NEEDED` = `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`만 존재.
- **재배치 가능 GPU 휠 지원:** `scripts/package_release_v1.sh` 및 `setup.py`가 `MOSAIC_PACKAGE_GPU=1` 시 `libmosaic_gpu.so` + `libmosaic_cuda_fast.so` 양쪽을 빌드·검증·동봉(컨트롤러가 클린 커밋에서 휠 스모크 실행).
- **`ASan/UBSan` (`asan_ubsan.log`):** `ctest build-verify/asan` **`8/8` (`0.40s`, `RC=0`)** + `mosaic_cohort_cowork_v10r` 4개 스모크(`A/B cold c0`, `A cold c2`, `A cold c3`) 전원 **`RC=0`**.
- **`compute-sanitizer` (`device_suite.log`, 2026-12-25T12:52:00Z–12:56:55Z):** 전 5개 활성 CUDA 바이너리(`weaveode_nd_shadow_probe`, `weaveode_full_dim_pde_kernels`, `weaveode_vector_modules`, `mosaic_native_factorial_driver` `BAGETHMW`/`BAETHMW`+`BG` 폴백, `mosaic_cohort_cowork_v10r --arm B --phase warm`) 대상 `memcheck` / `racecheck` / `synccheck` **전건 `0 errors`, `0 hazards`, `0 warnings`, `RC=0`**.
- **클린 커밋 격리 GPU 휠 스모크 (`wheel_smoke.log`, `SOURCE_COMMIT = 6a5553099e1420e7209605aa391127348148b395`):** `mosaic_ode-0.2.0a0-cp312-cp312-linux_x86_64.whl` (`59ab13f2...`) 내 `libmosaic_cuda_fast.so` (제로 `libtorch`, 공개 심볼 3개, `$ORIGIN/../nvidia/cuda_runtime/lib:$ORIGIN/../nvidia/cu13/lib`) 및 `libmosaic_gpu.so` 동봉 확인. `MOSAIC_CUDA_FAST_LIB` 미설정 `python -I` 격리 환경에서 자동 로드(`loaded=true`, `load_ns=201370`) 및 `B` vs `BAGETHMW` `max_diff=4.130e-14` (`WHEEL_SMOKE=PASS`).

## 7. 최종 출시 판정 (`release_decision = SCOPED_RC`)

- `QUALIFICATION.json`의 보수적 자동 계산값은 `cold_diag["all_error_matched_180"] == False`(`gray_scott` 45쌍의 참조 불일치 비 `1.2655 > 1.25`)로 인해 **`"HOLD"`**를 보존하며, `cold_official["passed"] == false`이므로 **`PRODUCTION_RELEASE`는 불가**하다.
- 전 브랜치 독립 Gemini 적대적 C9 승격 감사(`b343e698-8a57-49d0-8e8a-88a99afe9a64`, **`PASS_WITH_MINOR_NOTES`**, 블로커 0건) 및 클린 커밋 격리 GPU 휠 스모크(`WHEEL_SMOKE=PASS`)를 거쳐 최종 **`SCOPED_RC`**를 확정했다. 모든 범위 제한(`shared_host`, cold `gpu_pairs=0`, `45/180` `gray_scott` 외부 참조 불일치 비, `M10R-N05` `shadow_sidecar_verified`, warm `n<=2048` CPU 우세, `n>=4096` 고차원 GPU PCR 교차, `cold_gpu_speedup_claim=false`, `regular_mass=experimental`, `dae=research_only`)을 투명하게 공개한다.
