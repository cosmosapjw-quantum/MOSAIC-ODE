# M10R-N05 실행 보고서 — 통합 제로-LibTorch 네이티브 다중 모듈 드라이버(`B,W,E,T,H,M,G,A`) 및 8조합 L3 요인 실험 원장

**계획:** `MOSAIC-V10R-PROMOTE-20261225` · **노드:** `M10R-N05` · **판정:** `completed / qualified_limited`
**정책:** Gemini 단독 수행(Bonsai 27B 및 로컬 LLM 미사용). 동결 `MOSAIC-V10-PROD-20261214` (`371bd47`, `HOLD`) 및 `N01`–`N04` 기록은 일체 수정하지 않았다.

## 핵심 구현 및 의존성 격리

1. **통합 제로-LibTorch 드라이버 (`include/mosaic_ode/integrated_driver.hpp`, `cpp/cowork/integrated_driver.cpp`):**
   - `weaveode_core`, `mosaic_native_factorial_driver`, `src/weaveode/_native*.so` 모두 **`libtorch` 및 `libcudart` `DT_NEEDED` 0개**(`libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`만 링크)이며, 비-`B` 플래그 또는 `WorkModelColdGate` 승인 시에만 `CompanionLoader`로 `libmosaic_cuda_fast.so`를 동적 로드한다(`RTLD_NODELETE` 적용으로 Python 동일 프로세스 반복 `dlopen`/`dlclose` CUDA fatbin 종료 크래시 방지).
   - 8개 플래그(`B, W, E, T, H, M, G, A`) 전체가 단일 `verify_step_residual_fp64` 잔차 검증 경로를 공유하며(`RODAS5P` 임베디드 검증 및 DOPRI5 `ExplicitRkOutputCheck` 구분), 차단된 기각을 `false_acceptances`로 오집계하던 버그와 `G`의 합성 `DIAG_STIFF` `GraphEpoch` 카운터 혼입(`epoch_proxy_counters`로 분리)을 수정했다.
   - 순수 네이티브 `Brusselator` (`case_id < 2`)에서 `MOSAIC_DERIV_FORBIDDEN`은 `MOSAIC_PERMISSION_DENIED`(RHS/Jacobian 평가 0회)를 반환한다.
   - **결합 모드(`coupling_mode`):** `"shadow_sidecar_verified"` — 보조 모듈(`W, E, T, H, M, A`)은 사이드카 검증/텔레메트리로 실행되며, `GraphEpoch`는 `DIAG_STIFF` 조건부 그래프 실행 검증 트라이얼이고(전 16암 `accepted_steps=107, rejected_steps=1` 일치), `RODAS5P`가 궤적 채택을 독점한다(조기 모듈 삭제 없음, `pruned: []`).
2. **Python 파사드 (`cpp/python_module.cpp`, `src/mosaic_ode/__init__.py`, `setup.py`):**
   - `solve_ivp_mosaic` 및 `companion_status` 노출. 순수 네이티브 빌트인 실행은 `Py_BEGIN_ALLOW_THREADS` / `Py_END_ALLOW_THREADS`로 **GIL을 해제**하고, Python 콜백 모드에서는 GIL을 유지하며 `forbidden`+`jacobian` 및 비호출형 `jacobian`을 사전 차단한다. `case_id` 범위 이탈은 `ValueError`를 발생시킨다.

## 80회 비캐시 L3 요인 실험 결과 (`n=512` Brusselator, `tau=1e-4`, 16암 × 5 신규 OS 프로세스)

- **호스트:** `shared_host` (`/proc/loadavg`: `[4.89, 4.66, 5.01] -> [10.31, 5.9, 5.4]`)
- **`unavailable`:** `{}` (8개 필수 조합 `B, BTE, BTH, BEH, BWM, BGETH, BGETHMW, BAGETHMW` + 8개 구성 암 전원 완료)
- **`total_false_acceptances`:** **`0`** · **`all_repeats_matched_tau`:** `true` · **`fallbacks_sum`:** `0` · **`L2/WRMS` 편차:** `1.81e-15 / 3.94e-16`
- **콜드 초기화 기준선:** `cold_init_ns_measured_median = 125.86 ms` (CPU `B` `step_solve_ns = 23.90 ms` 대비 비-`G` GPU 암 `9.15 ms` P-state 비대칭 경고 `baseline_pstate_warning` 기록)

| 쿼드 | 원시 `point [95% CI]` | 활성(콜드 초기화 제거) `point [95% CI]` | 시프트 | 라벨 |
|---|---:|---:|---:|---|
| `TE` | `+1.9362 [+1.5937, +2.6420]` | `+0.0339 [-0.0903, +0.7098]` | `+1.9023` | `confounded_by_shared_cold_init` |
| `TH` | `+1.7409 [+1.5026, +2.4631]` | `-0.1303 [-0.2462, +0.5302]` | `+1.8711` | `confounded_by_shared_cold_init` |
| `EH` | `+0.3704 [+0.1038, +1.0308]` | `-1.8370 [-1.9532, -1.1636]` | `+2.2074` | `confounded_by_shared_cold_init` |
| `WM` | `+1.5548 [+1.3237, +2.3976]` | `-0.4438 [-0.5639, +0.2214]` | `+1.9986` | `confounded_by_shared_cold_init` |
| `G_ETH` | `+1.8068 [+1.5641, +2.5241]` | `+0.3376 [+0.2283, +0.9985]` | `+1.4692` | `confounded_by_shared_cold_init` |
| `MW_BGETH` | `+1.9658 [+1.7922, +2.6459]` | `+0.8874 [+0.7735, +1.5492]` | `+1.0785` | `confounded_by_shared_cold_init` |
| `A_BGETHMW` | `+1.5200 [+1.3912, +2.2217]` | `-0.8976 [-1.0093, -0.2342]` | `+2.4176` | `confounded_by_shared_cold_init` |

- **직접 알고리즘 대비:** `T` 프루닝(`9 -> 2` 후보)을 적용한 `BETH`가 `BEH` 대비 **벽시계 `3.07x` / 활성 `4.00x` 고속**. `BT`/`BTH`의 3점 스텐실 실행은 `eess_stencil_calls = 108`로 명시 분리했다.

## 동결 확인 정책 (`FROZEN_CONFIRMATION_POLICY.json`)

- **`policy_sha256`:** `7fd5d6f3246ce37a33a3b77acca34e6c8f85b74b402610075a4c3e1213a2a757`
- **상위 체인:** `M10R-N01` `CALIBRATION_POLICY.json` (`fb8d4da749974605267195b3e3bbd73ed428c479b9a43d4e1fa38547b714d72c`)
- **규칙:** `work_model_cold_gate_auto` (`enabled_module_flags_when_cpu_wins: "B"`, `enabled_module_flags_when_gpu_admitted: "BA"` — `TH` 오류 분기 수정 후 활성 `TE` CI 하한 `> 0` 및 `bte_active <= ba_active` 조건 미충족에 따라 최단 GPU 암 `"BA"` 동결).

## 검증 증거 및 `qualified_limited` 사유

- `build-verify` CPU CTest: **`8/8` passed** (`0.04s`)
- `build-verify/asan` ASan/UBSan CTest: **`8/8` passed** (`0.36s`, `asan_ubsan.log`)
- `build-cuda-verify` CUDA+LibTorch CTest: **`20/20` passed** (`7.13s`, `cowork_switcher` 통과)
- `compute-sanitizer` (최종 바이너리 `ee251b81...` / `ed8dc9cc...`, `compute_sanitizer.log`):
  - `memcheck:BAGETHMW`: `7205` launches, **`0` errors**, `RC=0`
  - `racecheck:BAGETHMW`: `7205` launches, **`0` hazards**, `RC=0`
  - `synccheck:BAETHMW`: `4180` launches, **`0` errors**, `RC=0`
  - `synccheck:BG`: **`0` errors**, `RC=0` (CUDA 13.5 `synccheck` 조건부 그래프 미지원 시 CPU 안전 폴백 `pcr_fb=108, fa=0`)
- `pytest`: **`88 passed`** (`20.37s`)
- 적대적 C9 재감사(`1f50179f-9518-4332-845c-d9f5ab1641be`): **`APPROVED`** (`C9_REVIEW.md`)
- **`qualified_limited` 사유:** `coupling_mode: "shadow_sidecar_verified"`, `shared_host` 부하 및 P-state 비대칭, CUDA 13.5 `synccheck`의 조건부 그래프 미계측(폴백 경로만 검증).
- 다음 실행 노드: `M10R-N06` (180쌍 콜드/웜 AB/BA 자격 평가, 고차원 GPU PCR 교차점, SciPy 비교, 재배치 가능 휠, 전체 샌니타이저 매트릭스 및 전 브랜치 C9 승격 게이트)