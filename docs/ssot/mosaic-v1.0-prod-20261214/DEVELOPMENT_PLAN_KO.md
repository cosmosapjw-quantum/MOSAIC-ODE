# MOSAIC-ODE v1.0 전체 개발계획서 (`DEVELOPMENT_PLAN_KO`)

> **For agentic workers:** 사용자가 지정한 기존 노드(`M10-N01`–`M10-N12`) 또는 R/C 단계만 수행한다. 새 DAG 노드를 자동 생성하지 않으며, 모든 수치 수락은 `FP64` 원 방정식 잔차 게이트를 통과해야 한다.

**Plan ID:** `MOSAIC-V10-PROD-20261214` · **버전:** `1.0.0` · **대상 릴리스:** `v1.0.0` · **기준선 커밋:** `a799934c32cdb08d37eb2e335e98ce23f243b73e`.

**Goal:** `VigilODE`의 Polyalgorithmic 라우팅·인과적 축소·몫 전처리·FRG 이동 WRMS 가드를 `MOSAIC-ODE` C++20 코어에 이식하고, **LibTorch C++20/CUDA + 7대 Custom CUDA/NVRTC 커널 + 비대칭 3-스트림 CPU–GPU Cowork**로 고전 솔버의 병목을 극복하여 검증된 Production Release `v1.0.0`에 도달한다.

**Tech Stack:** C ABI v2, C++20, CUDA C++17/20 (CUDA 13.5 + NVRTC, SM 8.0+ / 로컬 `sm_86`), LibTorch 2.15+cu132 (`at::Tensor`, `torch::nn::Module`, `at::linalg`, `at::cuda::CUDAStream`, `at::cuda::CUDAGraph`), Python 3.12 파사드.

**Spec:** [연구계획서](RESEARCH_PLAN_KO.md), [공통 규약](COMMON_CONTRACTS.md), [인터페이스](INTERFACES.md), [검증 프로토콜](VALIDATION_PROTOCOL.md).

## 전역 불변식

- 고정 **12개 노드**(`M10-N01`–`M10-N12`), 각 이론 R10 + 코딩 C10 = **총 240개 유한 스케치**; 최초 스냅샷은 모두 `NOT_RUN`.
- 이산 원 방정식 잔차 `r_n(u_n;h_n)=0` 및 `FP64` 인증 게이트가 모든 ML/위상/EESS/저정밀도 제안보다 우선한다.
- ODE가 주력, 정칙 질량행렬이 실험적, DAE는 연구 전용이다.
- 핫루프에 Python GIL을 배제하고 LibTorch C++20/CUDA와 커스텀 CUDA 커널을 제로-카피 협업으로 운용한다.
- 단독 모듈이 약해 보여도 `M10-N11` 다인자 상호작용 절제(`B,W,E,T,H,M,G,A`) 전에 제거하지 않는다.

## 고정 12-노드 DAG

실선(`-->`)은 전역 유일 이름의 데이터 포트(`required_inputs`), 점선(`-.->`)은 종료 판정 합류(`decision_dependencies`)다.

```mermaid
flowchart TD
  N01["M10-N01 SSOT·표현·계측·Poly C++20 계약"]
  N02["M10-N02 CPU Polyalgorithmic 백본·영구 세션"]
  N03["M10-N03 CUDA+LibTorch Arena·NVRTC 융합잔차"]
  N04["M10-N04 비대칭 CPU-GPU Cowork·섀도우 프로빙"]
  N05["M10-N05 STEP/WINDOW/FULL·GPU 인과커널"]
  N06["M10-N06 축소 위상(H0/H1)·디바이스 EESS"]
  N07["M10-N07 다중레인 호모토피·접힘·특이끝점"]
  N08["M10-N08 공유선형화·몫전처리·Block-Krylov"]
  N09["M10-N09 LibTorch 온라인학습·FP64 인증게이트"]
  N10["M10-N10 조건부 CUDA Graph 투기적 에폭"]
  N11["M10-N11 상호작용 절제·G0-MOSAIC 자격검증"]
  N12["M10-N12 v1.0.0 패키징·지원표·종결"]
  N01 --> N02
  N01 --> N03
  N02 --> N04
  N03 --> N04
  N02 --> N05
  N03 --> N05
  N04 -.-> N05
  N03 --> N06
  N02 --> N07
  N06 --> N07
  N05 --> N08
  N06 --> N08
  N07 --> N08
  N03 --> N09
  N04 --> N09
  N08 --> N09
  N04 --> N10
  N07 --> N10
  N08 --> N10
  N09 --> N10
  N10 --> N11
  N05 -.-> N11
  N07 -.-> N11
  N08 -.-> N11
  N09 -.-> N11
  N11 --> N12
  N01 -.-> N12
  N02 -.-> N12
  N03 -.-> N12
  N04 -.-> N12
  N05 -.-> N12
  N06 -.-> N12
  N07 -.-> N12
  N08 -.-> N12
  N09 -.-> N12
  N10 -.-> N12
```

## 노드 요약표

| ID | 목표 | 선행 노드 | 출력 포트 | 계획 상태 |
|---|---|---|---|---|
| [M10-N01](nodes/M10-N01.md) | SSOT·표현·계측 접합 및 Polyalgorithmic C++20 코어 계약 | 없음 | `core_abi_v2`, `capability_contract`, `work_telemetry_contract` | `ready` |
| [M10-N02](nodes/M10-N02.md) | CPU Polyalgorithmic 백본 포트폴리오 및 영구 세션 스위처 | M10-N01 | `cpu_poly_backbone`, `persistent_session_api`, `work_model_cpu` | `planned` |
| [M10-N03](nodes/M10-N03.md) | CUDA 13.5 + LibTorch DeviceArena, SoA CandidateBundle 및 NVRTC 융합 RHS/잔차 엔진 | M10-N01 | `device_arena_runtime`, `nvrtc_fused_residual`, `fp64_parity_gate` | `planned` |
| [M10-N04](nodes/M10-N04.md) | 비대칭 CPU–GPU Cowork 스케줄러 및 무정지 섀도우 프로빙 | M10-N02, M10-N03 | `cowork_scheduler`, `shadow_probe_switcher` | `planned` |
| [M10-N05](nodes/M10-N05.md) | 다중 범위(STEP/WINDOW/FULL) 공유 인자 및 GPU 인과 스테이지/윈도우 커널 | M10-N02, M10-N03, M10-N04 | `multiscope_window_engine`, `causal_stage_cuda_kernels` | `planned` |
| [M10-N06](nodes/M10-N06.md) | 축소 공간 위상 관측기(H0/H1) 및 영속적 디바이스 상주 EESS 커널 | M10-N03 | `gpu_topology_observer`, `device_eess_population` | `planned` |
| [M10-N07](nodes/M10-N07.md) | 다중 레인 호모토피·접힘 추적 및 특이 끝점 엔진 | M10-N02, M10-N06 | `multilane_homotopy_engine`, `branch_endgame_auditor` | `planned` |
| [M10-N08](nodes/M10-N08.md) | 위상 유도 공유 선형화 그룹, 다항식 몫 전처리 및 Block/Multi-RHS Krylov 커널 | M10-N05, M10-N06, M10-N07 | `shared_lin_block_krylov`, `quotient_preconditioner_cuda` | `planned` |
| [M10-N09](nodes/M10-N09.md) | 비동기 혼합 정밀도(FP32/TF32) LibTorch C++ 현-IVP 온라인 학습 및 FP64 원 방정식 인증 게이트 | M10-N03, M10-N04, M10-N08 | `native_cuda_online_learner`, `fp64_certification_authority` | `planned` |
| [M10-N10](nodes/M10-N10.md) | LibTorch at::cuda::CUDAGraph + 조건부 CUDA Graph 투기적 에폭 통합 | M10-N04, M10-N07, M10-N08, M10-N09 | `cuda_graph_epoch_runtime` | `planned` |
| [M10-N11](nodes/M10-N11.md) | 다인자 상호작용 절제(B,W,E,T,H,M,G,A) 및 G0-MOSAIC 공정 벤치마크 자격 검증 | M10-N05, M10-N07, M10-N08, M10-N09, M10-N10 | `interaction_ablation_ledger`, `g0_mosaic_qualification_report` | `planned` |
| [M10-N12](nodes/M10-N12.md) | Production Release v1.0.0 패키징, 안정 ABI/Wheel 고정, 지원 매트릭스 및 종결 게이트 | M10-N01, M10-N02, M10-N03, M10-N04, M10-N05, M10-N06, M10-N07, M10-N08, M10-N09, M10-N10, M10-N11 | `support_matrix_v1`, `release_package_v1`, `dag_closeout_v1` | `planned` |

---

## M10-N01 — SSOT·표현·계측 접합 및 Polyalgorithmic C++20 코어 계약

**목표:** weaveode V0 부트스트랩(0.2.0a0)을 정식 mosaic_ode C ABI v2 및 C++20 무할당 세션 코어 계약으로 접합하고, VigilODE의 0-콜백 Capabilities 질의, DerivativePolicy, K/U 스테이지-잔차 단위 변환, FRG 이동 WRMS 가드, CPU+GPU+LibTorch 통합 WorkCounters를 확정한다.

**계획 상태:** `ready` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N01`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N01/`.

### 선행 입력과 의존성

- MOSAIC-ODE 기준선 commit a799934c32cdb08d37eb2e335e98ce23f243b73e (v0.2.0a0 pre-product bootstrap)
- harness/SCIENTIFIC_CONTRACT.md, harness/VALIDATION_MATRIX.md, docs/design/MOSAIC_ODE_INTEGRATED_PREPRODUCT_DESIGN.md
- VigilODE 참조 계약: capabilities.rs, registry.rs, automatic.rs, COMMON_CONTRACTS.md (K/U 변환 및 이동 WRMS 가드)
- 현재 C ABI/C++ 원시 계층: include/weaveode/c_api.h, include/weaveode/candidate_bundle.hpp, cpp/core.cpp

| producer | port | 진입 조건 |
|---|---|---|
| 없음 | 없음 | 루트 기준 입력에서 시작 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `core_abi_v2` | C ABI v2 헤더 및 weaveode v1 하위 호환 심과 오류/부분상태 반환 규약 |
| `capability_contract` | 0-콜백 사전 Capabilities 질의, DerivativePolicy 및 MosaicRouteId 허용 판정기 |
| `work_telemetry_contract` | CPU/GPU/LibTorch/NVRTC/실패/거절/힙할당 전수 계수 WorkCounters 및 이동 WRMS 가드 |

### 가정·적용 범위

- 주력 범위는 유한 전진 구간 항등 질량 ODE이며 정칙 질량행렬은 실험적, DAE는 연구 전용이다.
- Capabilities 질의는 사용자 콜백 호출 및 솔버 워크스페이스 할당 없이 실행 가능성과 거부 사유를 반환한다.
- K-스테이지는 상태 단위, RHS는 상태/시간 단위이며 투영 잔차와 물리 잔차 부호는 별도 필드로 구분한다.

### 범위 밖 목표

- 고전 적분기 본체 최적화 또는 CUDA 수치 커널 실행 성능 주장
- 기존 weaveode v1 C ABI 심볼 삭제 또는 DAE 주력 범위 확대
- 전체 외부 솔버 벤치마크 캠페인 실행

### 현재 소스 접점

- include/weaveode/c_api.h
- include/weaveode/candidate_bundle.hpp
- cpp/core.cpp
- cpp/python_module.cpp
- src/weaveode/contracts.py
- src/weaveode/telemetry.py

### 신규 파일 위치 — proposed

- include/mosaic_ode/c_api.h
- include/mosaic_ode/capabilities.hpp
- include/mosaic_ode/telemetry.hpp
- cpp/capabilities.cpp
- tests/cpp/test_capabilities_and_units.cpp
- research/mosaic_v10/N01/REPORT_KO.md

### 인터페이스·계산식 — proposed

- mosaic_derivative_policy { FORBIDDEN, PROVIDED_ONLY, ALLOW_FD } 및 replay_safe_callbacks 계약.
- PolySolverSession::query_capabilities(problem, options) -> CapabilitiesQueryResult (0 callbacks, 0 allocs).
- 이동 WRMS 가드 B_guard = (rho + kappa_s * eps_hat) / (1 - kappa_s) 및 K/U 변환 k = T_stage(h) u.
- mosaic_work_counters: rhs/jvp/jac/fd/lu/krylov/shadow/cuda_launch/h2d/d2h/nvrtc_ns/sync_ns/online/fallback/heap_alloc.

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N01-A1 | Capabilities 질의가 모든 지원/미지원 조합에서 사용자 콜백 0회·워크스페이스 할당 0회로 일관된 허용/거부 코드를 반환한다. | C++ 단위 테스트 및 콜백 진입 감시 카운터 검증 |
| N01-A2 | DerivativePolicy::Forbidden 및 ProvidedOnly에서 무허가 J/JVP/FD/df_dt 진입이 0회이며 사전 거절된다. | 실패 주입 및 권한 위반 부정 테스트 |
| N01-A3 | K/U 스테이지 변환, 투영 대 물리 잔차 부호, 이동 WRMS 가드(B_guard) 및 0-스케일 규칙이 유리수/고정밀 픽스처와 일치한다. | 정상 및 부호·h차수 오염 부정 픽스처 대조 |
| N01-A4 | 실패·거절·부분 종료 시에도 WorkCounters가 유실 없이 보존되며 기존 weaveode v1 C/Python 회귀 100%가 유지된다. | ctest 및 pytest 전체 회귀 실행 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `theory` | K/U 변환식 또는 이동 WRMS 가드가 비대칭 스케일/부호 반례에서 실패한다. | 반례를 기록하고 변환식과 가드 상계를 교정한 뒤 N02로 전달한다. |
| `implementation` | Capabilities 질의와 실제 드라이버 진입 조건이 어긋나거나 콜백을 조기 호출한다. | 공유 검증 함수를 단일화하고 콜백 호출 시 실패하는 RED 픽스처를 추가한다. |
| `input_dependency` | 기존 weaveode ABI v1 테스트와 새 v2 헤더 심볼이 충돌한다. | mosaic_ode v2 네임스페이스와 weaveode v1 호환 심을 분리 보존한다. |
| `environment` | C++20 엄격 경고(-Wall -Wextra -Wpedantic)에서 구조체 패딩·부호 경고가 발생한다. | 명시적 고정 폭 타입(uint64_t/int64_t)과 static_assert로 ABI 레이아웃을 고정한다. |

**Fallback:** 신규 v2 C ABI를 사용하지 않는 호출자는 기존 weaveode v1 ABI 및 Python 파사드를 무변경 유지한다.

### 유한 자원·종료 규약

```json
{
  "source_files_initial_max": 20,
  "representation_fixtures_max": 10,
  "numerical_benchmark_runs": 0,
  "unit_test_wall_seconds_max": 60,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N01
- `required_artifacts`: REPORT_KO.md, NODE_CLOSEOUT.json, REPRESENTATION_BRIDGE.md
- `next_port_consumers`: M10-N02, M10-N03

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** 원 이산 잔차 r_n(u_n;h_n)=0, 국소 오차, 제약, 분기 연속성의 4중 수락 조건과 물리 단위를 고정한다. 산출: `REPRESENTATION_BRIDGE.md: target contract`
- [ ] **R2.** VigilODE capabilities/registry/automatic 정책과 MOSAIC-ODE SCIENTIFIC_CONTRACT.md의 권한 규칙을 1:1 매핑한다. 산출: `CAPABILITY_MATRIX.json`
- [ ] **R3.** K-스테이지(상태 단위)와 U-스테이지(RODAS5P/BDF) 간 변환 T_stage(h) 및 main/embedded/dense 출력 행 대응을 정식화한다. 산출: `REPRESENTATION_BRIDGE.md: stage transforms`
- [ ] **R4.** 투영 잔차와 원 물리 공간 잔차 부호, 그리고 유일 결함 소유권(defect_id) 분리 규칙을 유도한다. 산출: `REPRESENTATION_BRIDGE.md: residual signs`
- [ ] **R5.** 엔드포인트 변화에 따른 이동 WRMS 스케일 변동률 kappa_s와 가드 B_guard = (rho + kappa_s*eps_hat)/(1-kappa_s)를 유도한다. 산출: `WRMS_GUARD_DERIVATION.md`
- [ ] **R6.** 0-스케일, NaN/Inf, 음수 h, 비자율 df/dt 누락, 무허가 FD 진입에 대한 유한 반례 6종을 구성한다. 산출: `N01_COUNTEREXAMPLES.json`
- [ ] **R7.** CPU/GPU/LibTorch/NVRTC/온라인/폴백/힙할당을 누락 없이 포괄하는 WorkCounters 보존 법칙을 정의한다. 산출: `TELEMETRY_SCHEMA.json`
- [ ] **R8.** C ABI v2와 weaveode v1 호환 심의 이진 레이아웃·상태 코드·부분 결과 반환 의미를 확정한다. 산출: `ABI_V2_SPEC.md`
- [ ] **R9.** N02(CPU 백본)와 N03(CUDA/LibTorch 아레나)이 소비할 C++20 헤더 시그니처와 진입 조건을 고정한다. 산출: `PORT_HANDOFF_N01.json`
- [ ] **R10.** 모든 이론 유도·반례·미해결 경계를 정리하고 N01 이론 단계를 동결한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** 기준선 HEAD와 기존 pytest/ctest 녹색 상태를 기록하고 N01 계약 테스트 RED 픽스처를 정의한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** include/weaveode 및 src/weaveode 계측·계약 호출 지점을 전수 조사해 소스 브리지를 작성한다. 산출: `SOURCE_BRIDGE_N01.json`
- [ ] **C3.** K/U 부호·h차수 오류, 무허가 도함수 호출, 이동 WRMS 오염을 검출하는 최소 단위 테스트 사양을 확정한다. 산출: `FIXTURE_SPEC_N01.json`
- [ ] **C4.** 단일 writer·독립 read-only 검토 및 자원 상한(60s, 파일<=20)을 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C5.** include/mosaic_ode/{c_api.h,capabilities.hpp,telemetry.hpp}와 cpp/capabilities.cpp를 구현한다. 산출: `cpp/capabilities.cpp`
- [ ] **C6.** tests/cpp/test_capabilities_and_units.cpp를 빌드하고 정상/부정 픽스처 및 기존 ctest 회귀를 검증한다. 산출: `ctest_n01.log`
- [ ] **C7.** C++ 이동 WRMS 가드와 Python contracts.py 사이의 FP64 일치성 및 0-콜백/0-할당 성질을 확인한다. 산출: `parity_n01.json`
- [ ] **C8.** 기존 weaveode Python/C ABI v1 테스트 41+건 전체 회귀와 verify_preproduct.sh 통과를 확인한다. 산출: `regression_n01.log`
- [ ] **C9.** 단일 독립 diff 리뷰를 수행하고 지적된 계약/경고 결함만 최소 수정 후 재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N01 출력 포트 3종을 EXECUTION_STATE.json에 기록하고 N02/N03 ready 전이를 확정한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C6`. 기대 판정: test_capabilities_and_units 및 기존 C/C++ 스모크 100% 통과

```bash
cmake --build build-verify --parallel && ctest --test-dir build-verify --output-on-failure
```

단계: `post_C8`. 기대 판정: 전체 preproduct + SSOT + CUDA/LibTorch 검증 통과

```bash
./scripts/verify_preproduct.sh
```

---

## M10-N02 — CPU Polyalgorithmic 백본 포트폴리오 및 영구 세션 스위처

**목표:** VigilODE의 검증된 다중 알고리즘 포트폴리오(DOPRI5/TSIT5 영구 FSAL 세션, LawsonDopri5 감쇠-회전, Magnus/Krylov-phi 지수 적분기, RODAS5P 인과 공유 기저/Dense/Banded/SparseLuSymReuse/검증된 분리형 FFT, 가변차수 BDF1–BDF5)를 무할당 C++20 코어로 구축하고 고정소수점 WorkModel CPU 비용 다항식을 확립한다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N02`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N02/`.

### 선행 입력과 의존성

- M10-N01 출력 포트: core_abi_v2, capability_contract, work_telemetry_contract
- VigilODE 참조 설계: DESIGN_KO.md (명제 C1–C3), SWITCHING.md, work_model.rs, routing_a1..a3.rs
- 기존 Python 참조 적분기: src/weaveode/integrators.py, src/weaveode/nonlinear.py

| producer | port | 진입 조건 |
|---|---|---|
| M10-N01 | `core_abi_v2` | ABI v2 헤더 컴파일 및 v1 회귀 통과 |
| M10-N01 | `capability_contract` | 0-콜백 Capabilities 및 DerivativePolicy 검증 통과 |
| M10-N01 | `work_telemetry_contract` | WorkCounters 및 이동 WRMS 가드 통과 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `cpu_poly_backbone` | 무할당 C++20 DOPRI5/TSIT5, Lawson/Magnus, RODAS5P(인과·Dense·Band·SparseSym·FFT), BDF1–5 엔진 |
| `persistent_session_api` | 관찰점·윈도우 경계에서 FSAL·제어기 이력·워크스페이스를 보존하는 영구 스텝 세션 |
| `work_model_cpu` | 고정소수점(2^16) 차원 다항식 P(n)=a0+a1*n+a2*n^2+a3*n^3 기반 CPU Ir 비용 모델 |

### 가정·적용 범위

- 워밍업 완료 후 적분 핫루프 내부에서는 동적 힙 할당(malloc/new)과 Python 콜백을 금지한다.
- Lawson 감쇠-회전 캐리어 및 분리형 주기 확산 FFT 경로는 호출자가 선언하고 원 연산자 일치 검사를 통과한 경우에만 사용한다.
- 인과적 공유 기저 RODAS5P는 엄밀한 하삼각 계수(a_ij, c_ij) 검사를 통과한 경우에만 활성화한다.

### 범위 밖 목표

- GPU 커널 실행 또는 CPU-GPU 비동기 섀도우 프로빙 구현(N03/N04 담당)
- 다중 스텝 올앳원스 윈도우(W>=2) 또는 위상/EESS/호모토피 통합(N05–N07 담당)
- DAE index>=2 자동 초기화

### 현재 소스 접점

- src/weaveode/integrators.py
- src/weaveode/nonlinear.py
- cpp/core.cpp
- include/mosaic_ode/capabilities.hpp

### 신규 파일 위치 — proposed

- cpp/integrators/dopri5_session.cpp
- cpp/integrators/lawson_exp.cpp
- cpp/integrators/rodas5p_causal.cpp
- cpp/integrators/bdf_nordsieck.cpp
- cpp/routing/work_model.cpp
- tests/cpp/test_poly_cpu_backbone.cpp
- research/mosaic_v10/N02/REPORT_KO.md

### 인터페이스·계산식 — proposed

- PersistentSession::step_to(t_end, budget) — 관찰점 경계 FSAL·PI 제어기·워크스페이스 무손실 유지.
- Rodas5pCausalSolver: Q^T J_0 Q = B, W_m = I_m - h*gamma*B (명제 C1), Dense/Banded/SparseLuSymReuse/SeparableFFT 백엔드.
- LawsonDopri5Solver: e^{tA} = e^{-dt}(cos(wt)I + sin(wt)R) O(n) 작용 + 비선형 나머지 N(t,y).
- WorkModelCpu::estimate_ir(counters, dim, rhs_cost) -> checked u128 fixed-point Ir.

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N02-A1 | DOPRI5/TSIT5 및 RODAS5P가 해석해/제조해에서 관측 전역 수렴 차수 >= 4.8을 달성하고 BDF2–5가 각 이론 차수를 충족한다. | 다중 허용오차(1e-4, 1e-6, 1e-8) 수렴 기울기 테스트 |
| N02-A2 | Robertson(양수성·질량 보존), HIRES, Van der Pol(mu=1e2,1e3), Oregonator, Brusselator-1D(Banded) 반복 스텝을 안정 완주한다. | C++ 통합 수치 회귀 테스트 |
| N02-A3 | 워밍업 이후 스텝 핫루프 힙 할당 횟수가 0회이며, 관찰점 분할 DOPRI5 세션이 단독 실행과 비트 동일하다. | 할당 인터포지션 계측 및 비트 동치 테스트 |
| N02-A4 | 선언 불일치 분리형 FFT·비하삼각 계수·무허가 도함수 요청을 원 연산자 잔차/사전 검사로 100% 거절한다. | 부정 선언 거절 테스트 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | RODAS5P 공유 기저 투영 누출이 커서 원 공간 잔차 상계를 초과한다. | 기저 차원 m을 상한 내 확장하거나 보호된 원-공간 대역/밀집 RODAS5P로 결정론적 폴백한다. |
| `numerical` | BDF 고차(order 4–5)가 강성 진동자(oregonator)에서 스텝 언더플로 경향을 보인다. | 자동 차수 강등(BDF1–2) 또는 RODAS5P 보호 경로로 전환하고 실패 기록을 보존한다. |
| `implementation` | 핫루프 내부에서 std::vector 재할당이 발생한다. | 사전 할당된 Arena/Workspace 슬라이스만 사용하도록 수정하고 할당 인터포지션 테스트로 차단한다. |
| `theory` | Lawson 캐리어 비선형 나머지 N의 강성 한계에서 차수 저하가 발생한다. | 고전 차수 적용 범위를 계약에 명시하고 강성 나머지 검출 시 RODAS5P로 위임한다. |

**Fallback:** 희소/분리형/인과 축소 백엔드 실패 시 동일 수락 상태에서 보호된 대역/밀집 RODAS5P 또는 BDF1–2로 결정론적 폴백한다.

### 유한 자원·종료 규약

```json
{
  "native_run_wall_seconds_max": 120,
  "memory_gib_max": 4,
  "max_steps_per_case": 100000,
  "numerical_threads": 1,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N02
- `required_artifacts`: REPORT_KO.md, NODE_CLOSEOUT.json, CPU_CONVERGENCE_RESULTS.json
- `next_port_consumers`: M10-N04, M10-N05, M10-N07

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** DOPRI5/TSIT5, Lawson, Magnus, RODAS5P, BDF1–5의 시간 차수·안정성 영역·단위 규약을 통합 정리한다. 산출: `POLY_PORTFOLIO_THEORY.md: taxonomy`
- [ ] **R2.** VigilODE 명제 C1(공유 기저 인과 제거) 및 C3(하삼각 호모토피 정칙성)의 투영 누출 오차 경계를 확인한다. 산출: `POLY_PORTFOLIO_THEORY.md: causal projection`
- [ ] **R3.** Lawson 감쇠-회전 흐름 O(n) 대수 작용과 원 연산자 일치 검증 잔차 기준을 유도한다. 산출: `POLY_PORTFOLIO_THEORY.md: lawson carrier`
- [ ] **R4.** 주기 확산 분리형 FFT resolvent의 원 CSC 연산자 완전 일치 조건과 거절 경계를 유도한다. 산출: `POLY_PORTFOLIO_THEORY.md: separable fft`
- [ ] **R5.** BDF1–5 Nordsieck 가변 차수/간격 제어 및 damped Newton/Broyden/Anderson 수렴 조건을 정리한다. 산출: `POLY_PORTFOLIO_THEORY.md: bdf nordsieck`
- [ ] **R6.** 관찰점 분할 영구 세션에서 FSAL·PI 제어기 상태 보존이 비트 동치를 유지하는 조건을 증명한다. 산출: `POLY_PORTFOLIO_THEORY.md: session invariance`
- [ ] **R7.** VigilODE WorkModel v2 고정소수점(2^16) 다항식 가중치의 오버플로 없는 u128 산술 범위를 검증한다. 산출: `WORK_MODEL_CPU_SPEC.json`
- [ ] **R8.** 강성 한계주기(oregonator) 및 비정규 선형 문제 반례에서 BDF 대 RODAS5P 거동을 대조 분석한다. 산출: `N02_STABILITY_ANALYSIS.md`
- [ ] **R9.** N04(Cowork 스케줄러), N05(윈도우), N07(호모토피)가 소비할 C++20 세션 인터페이스를 확정한다. 산출: `PORT_HANDOFF_N02.json`
- [ ] **R10.** 이론 검증·반례·계수 출처(provenance)를 동결하고 코딩 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** N01 포트 가용성을 확인하고 4대 적분기 군의 차수·할당·FSAL RED 테스트를 먼저 작성한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** 기존 integrators.py/nonlinear.py 및 VigilODE 계수/로직을 C++20 무할당 워크스페이스 설계로 매핑한다. 산출: `SOURCE_MAP_N02.json`
- [ ] **C3.** robertson/hires/van_der_pol/oregonator/brusselator_1d 참조해(rtol=1e-12) 픽스처를 고정한다. 산출: `REF_FIXTURES_N02.json`
- [ ] **C4.** 단일 스레드·메모리 4GiB·120s 캡 및 할당 인터포지션 계측 배치를 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C5.** dopri5_session.cpp, lawson_exp.cpp, rodas5p_causal.cpp, bdf_nordsieck.cpp, work_model.cpp를 구현한다. 산출: `cpp/integrators/`
- [ ] **C6.** test_poly_cpu_backbone.cpp를 빌드·실행하여 차수, 보존량, 양수성, 거절·롤백, 0-할당을 검증한다. 산출: `ctest_n02.log`
- [ ] **C7.** 선언 불일치 분리형 FFT 및 비하삼각 계수 부정 픽스처 거절을 검증한다. 산출: `negative_n02.log`
- [ ] **C8.** Python 파사드 바인딩 호환성과 기존 전체 회귀 스위트 통과를 확인한다. 산출: `regression_n02.log`
- [ ] **C9.** 단일 독립 수치·코드 리뷰를 수행하고 지적 결함만 수정 후 재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N02 출력 포트 3종을 EXECUTION_STATE.json에 기록하고 종결 보고서를 남긴다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C6`. 기대 판정: test_poly_cpu_backbone 차수·0할당·부정거절 전체 통과

```bash
cmake --build build-verify --parallel && ctest --test-dir build-verify -R poly_cpu_backbone --output-on-failure
```

단계: `post_C8`. 기대 판정: 전체 회귀 및 하네스 통과

```bash
./scripts/verify_preproduct.sh
```

---

## M10-N03 — CUDA 13.5 + LibTorch DeviceArena, SoA CandidateBundle 및 NVRTC 융합 RHS/잔차 엔진

**목표:** 로컬 RTX 3070(sm_86, CUDA 13.5) + LibTorch(2.15+cu132) 위에서 실제 실행되는 무할당 디바이스 상주 런타임을 구축한다. c10::cuda::CUDACachingAllocator 기반 영구 SoA DeviceArena와 3개 at::cuda::CUDAStream(commit/spec/learn), SHA-256 디스크 PTX 캐시 기반 NVRTC 런타임 RHS/JVP 특수화기, 그리고 커스텀 nvrtc_fused_rhs_residual_wrms_kernel을 완성하고 FP64 CPU 패리티를 입증한다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N03`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N03/`.

### 선행 입력과 의존성

- M10-N01 출력 포트: core_abi_v2, work_telemetry_contract
- 기존 CUDA 소스 평면: cuda/candidate_bundle.cuh, cuda/vector_candidate_score.cu, cuda/runtime_rhs_nvrtc.cpp
- 로컬 검증 환경: NVIDIA RTX 3070 (sm_86), CUDA 13.5 (nvcc/nvrtc), LibTorch 2.15.0+cu132

| producer | port | 진입 조건 |
|---|---|---|
| M10-N01 | `core_abi_v2` | C ABI v2 및 상태 코드 확정 |
| M10-N01 | `work_telemetry_contract` | GPU 런치·전송·NVRTC·동기화 계수기 확정 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `device_arena_runtime` | LibTorch 영구 SoA 슬랩, commit/spec/learn 스트림 및 제로카피 StridedCandidateView |
| `nvrtc_fused_residual` | SHA-256 디스크 PTX 캐시 기반 NVRTC ODE 식 컴파일러 및 단일 패스 융합 RHS+잔차+WRMS 커널 |
| `fp64_parity_gate` | CPU 참조 대 GPU 융합 커널 FP64 <= 4 ULP 패리티 및 비유한/0-스케일 차단 검증 게이트 |

### 가정·적용 범위

- LibTorch at::Tensor의 연속 디바이스 슬랩에서 data_ptr<T>()를 제로-카피로 추출해 커스텀 .cu/.ptx 커널과 직접 공유한다.
- NVRTC 특수화 대상은 선언된 제한 ODE 수식 계약(AST/IR)이며, 미지원 불투명 콜백은 CPU 폴백으로 투명 위임한다.
- GPU 속도 향상 주장은 이 노드에서 하지 않으며, 패리티·무할당·오버헤드 계측 정확성만 확립한다.

### 범위 밖 목표

- 비대칭 CPU-GPU 전환 스케줄링 또는 섀도우 프로빙 정책(N04 담당)
- 다중 스텝 윈도우·위상·호모토피·Block-Krylov·CUDA Graph 캡처(N05–N10 담당)
- 사전 GPU 속도 우위 홍보

### 현재 소스 접점

- cuda/candidate_bundle.cuh
- cuda/candidate_score.cu
- cuda/vector_candidate_score.cu
- cuda/runtime_rhs_nvrtc.cpp
- CMakeLists.txt
- tests/cpp/test_libtorch_bridge.cpp
- cpp/core.cpp
- include/mosaic_ode/telemetry.hpp
- research/mosaic_v10/N03/START_SPEC.json

### 신규 파일 위치 — proposed

- include/mosaic_ode/libtorch_runtime.hpp
- cuda/device_arena.cu
- cuda/fused_rhs_residual.cu
- cuda/nvrtc_cache.cpp
- tests/cuda/test_arena_nvrtc_parity.cu
- research/mosaic_v10/N03/REPORT_KO.md

### 인터페이스·계산식 — proposed

- DeviceArena: commit_stream/spec_stream/learn_stream (at::cuda::CUDAStream) + 사전 할당된 SoA torch::Tensor 슬랩.
- DeviceArena::device_view(count, dim) -> stride가 명시된 비소유 SoA 뷰. 기존 CandidateBundleDevice의 후보 우선 인덱싱과 분리하고 경계에서만 변환한다.
- NvrtcRhsCache::compile_or_load(expr_ir, arch) -> CUfunction (SHA-256 디스크 PTX 캐시, 컴파일 시간 계측).
- nvrtc_fused_rhs_residual_wrms_kernel: STEP BDF1 잔차·이동 스케일·안정적 FP64 감축. WINDOW 조합은 같은 인자를 소비하는 N05가 담당한다.

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N03-A1 | RTX 3070(sm_86)에서 DeviceArena가 워밍업 후 에폭 중 cudaMalloc/cudaFree 0회로 LibTorch 텐서와 커스텀 커널 간 제로-카피 포인터를 공유한다. | CUDA 프로파일/할당 훅 및 포인터 동등성 테스트 |
| N03-A2 | NVRTC 융합 커널의 FP64 잔차 및 WRMS 점수가 CPU 참조(weaveode_vector_bdf1_scores_from_rhs) 대비 <= 4 ULP 이내 일치한다. | Robertson/Van der Pol/선형 시스템 다차원 패리티 테스트 |
| N03-A3 | NVRTC SHA-256 디스크 캐시의 콜드 컴파일/웜 캐시 히트 및 소스 변경 시 캐시 무효화가 정확히 동작하고 시간이 WorkCounters에 기록된다. | 캐시 히트·무효화·타이밍 단위 테스트 |
| N03-A4 | compute-sanitizer --tool memcheck 및 racecheck에서 오류 0건이며, NaN/Inf/0-스케일 입력을 안전하게 차단한다. | compute-sanitizer 실실행 및 부정 입력 테스트 |
| N03-A5 | 활성 후보의 비유한 스케일과 점수를 성공으로 반환하지 않는다. 비정방·부분 활성 SoA에서 잔차와 점수가 후보별로 정확히 대응한다. | START_SPEC.json 고정밀 대조, 패딩·마스크 보호값 및 스트림 간 재사용 검사 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `gpu_runtime` | LibTorch CUDA 스트림과 커스텀 커널 스트림 간 동기화 누락으로 레이스가 발생한다. | c10::cuda::CUDAStreamGuard와 cudaEventRecord/StreamWaitEvent를 명시적 경계로 강제한다. |
| `gpu_runtime` | NVRTC 컴파일 실패 또는 드라이버 PTX 버전 불일치가 발생한다. | 컴파일 로그를 WorkCounters/오류 객체에 보존하고 CPU 백본(N02)으로 무손실 폴백한다. |
| `numerical` | GPU Warp-Shuffle 합산 순서로 인해 극단 조건수에서 CPU 대비 ULP 차이가 확대된다. | 정규화 제곱합, 보상 합산과 연산 순서를 점검하고 독립 고정밀 기준으로 재검증한다. 4 ULP 초과 시 포트 승격을 보류한다. |
| `environment` | GPU 없는 CI 환경에서 빌드가 깨진다. | WEAVEODE_ENABLE_CUDA/LIBTORCH를 선택 옵션으로 유지하고 CPU-only 패스 회귀를 보존한다. |

**Fallback:** CUDA 디바이스 부재, NVRTC 미지원 콜백, 또는 디바이스 메모리 부족 시 M10-N02 CPU 경로로 자동 무손실 폴백한다.

### 유한 자원·종료 규약

```json
{
  "device_pool_gib_max": 2.0,
  "candidates_max": 256,
  "state_dimension_max": 4096,
  "test_wall_seconds_max": 60,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N03
- `required_artifacts`: REPORT_KO.md, NODE_CLOSEOUT.json, FP64_PARITY_REPORT.json
- `next_port_consumers`: M10-N04, M10-N05, M10-N06, M10-N09

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** 후보 우선 기존 뷰와 차원 우선 SoA의 stride·최대 용량·마스크 불변식을 정의하고 스레드 배치별 연속 접근과 감축 비용을 비교한다. 산출: `CUDA_ARENA_DESIGN.md: layout`
- [ ] **R2.** LibTorch c10::cuda::CUDACachingAllocator와 커스텀 커널 포인터 수명·스트림 동기화 불변식을 정식화한다. 산출: `CUDA_ARENA_DESIGN.md: libtorch interop`
- [ ] **R3.** 제한 ODE 수식 IR 문법과 허용 연산을 고정한다. AD JVP는 별도 권한이 명시된 경우만 허용하고 FUNCTION_ONLY·Forbidden·미제공 ProvidedOnly에서는 생성·실행을 금지한다. 산출: `NVRTC_IR_SPEC.md`
- [ ] **R4.** SHA-256 PTX 캐시 키(수식 IR + 아키텍처 + 정밀도 + ABI 버전) 무효화 완전성을 검증한다. 산출: `NVRTC_IR_SPEC.md: cache key`
- [ ] **R5.** 스케일·감축 오버플로 반례와 고정밀 기준값을 먼저 고정한다. FP64 잔차와 WRMS 각각 4 ULP 이내인지 입력 범위별로 검증한다. 산출: `FP64_PARITY_THEORY.md`
- [ ] **R6.** 핀드 호스트 스테이징과 3-스트림 이벤트 의존 그래프에서 교착(deadlock) 부재를 증명한다. 산출: `CUDA_ARENA_DESIGN.md: stream graph`
- [ ] **R7.** 단일 런치·H2D/D2H·NVRTC 콜드/웜 비용의 계측 분해식을 WorkCounters에 매핑한다. 산출: `GPU_OVERHEAD_MODEL.md`
- [ ] **R8.** 비지원 콜백 및 디바이스 OOM 시 CPU 참조 경로로의 안전한 폴백 계약을 확정한다. 산출: `CUDA_ARENA_DESIGN.md: fallback`
- [ ] **R9.** N04/N05/N06/N09가 공유할 DeviceArena 및 융합 커널 런처 인터페이스를 고정한다. 산출: `PORT_HANDOFF_N03.json`
- [ ] **R10.** 이론 및 인터페이스를 동결하고 코딩 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** START_SPEC.json의 스케일·제곱합 넘침 및 제곱 언더플로 세 건을 기존 CPU 함수에서 RED로 재현하고, 신규 GPU 패리티·stride·무할당 테스트의 초기 실패를 기록한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** 기존 cuda/*.cu 파일과 test_libtorch_bridge.cpp를 신규 DeviceArena 구조로 매핑한다. 산출: `SOURCE_MAP_N03.json`
- [ ] **C3.** 선형·Robertson·Van der Pol·극단 스케일/NaN CPU-GPU 패리티 픽스처를 정의한다. 산출: `PARITY_FIXTURES_N03.json`
- [ ] **C4.** RTX 3070 2 GiB 풀 캡과 compute-sanitizer 실행 절차를 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C5.** CPU 기준의 비유한 스케일 및 감축 결함부터 수정하고 DeviceArena, 제한 IR, PTX 캐시와 융합 커널을 단계별로 구현한다. 산출: `cuda/fused_rhs_residual.cu`
- [ ] **C6.** test_arena_nvrtc_parity.cu를 빌드·실행해 <= 4 ULP 패리티와 에폭 내 0-할당을 검증한다. 산출: `ctest_cuda_n03.log`
- [ ] **C7.** compute-sanitizer(memcheck, racecheck) 실실행으로 메모리·스트림 레이스 0건을 확인한다. 산출: `sanitizer_n03.log`
- [ ] **C8.** NVRTC 콜드/웜 캐시 히트율·시간 및 미지원 콜백 CPU 폴백을 계측 검증한다. 산출: `nvrtc_cache_n03.json`
- [ ] **C9.** 단일 독립 CUDA/LibTorch 코드 리뷰 후 지적 결함만 수정·재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N03 출력 포트 3종을 EXECUTION_STATE.json에 기록하고 종결한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C6`. 기대 판정: CUDA + NVRTC + LibTorch 패리티 테스트 100% 통과

```bash
ctest --test-dir build-cuda-verify -R arena_nvrtc_parity --no-tests=error --timeout 60 --output-on-failure
```

단계: `post_C7`. 기대 판정: memcheck 실기 오류 0건

```bash
timeout 60s compute-sanitizer --tool memcheck --error-exitcode 1 ./build-cuda-verify/weaveode_arena_nvrtc_parity
```

단계: `post_C7`. 기대 판정: racecheck 실기 오류 0건

```bash
timeout 60s compute-sanitizer --tool racecheck --error-exitcode 1 ./build-cuda-verify/weaveode_arena_nvrtc_parity
```

---

## M10-N04 — 비대칭 CPU–GPU Cowork 스케줄러 및 무정지 섀도우 프로빙

**목표:** CPU 영구 세션을 유지하면서 GPU spec_stream에서 대안 적분기를 시험한다. VigilODE의 구간 우위 기권과 확정 상태 전환을 재사용해 고주파 오라우팅과 전환 대기 비용을 줄이고, 첫 IVP의 초기화·JIT 비용까지 회수 가능한 경우만 GPU로 보낸다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N04`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N04/`.

### 선행 입력과 의존성

- M10-N02 출력 포트: cpu_poly_backbone, persistent_session_api, work_model_cpu
- M10-N03 출력 포트: device_arena_runtime, nvrtc_fused_residual
- VigilODE 참조: SWITCHING.md (고속 진동 32x 오라우팅 분석), routing_a1.rs, routing_a2.rs, routing_a3.rs

| producer | port | 진입 조건 |
|---|---|---|
| M10-N02 | `cpu_poly_backbone` | 4대 CPU 솔버 군 차수·0할당 검증 완료 |
| M10-N02 | `persistent_session_api` | FSAL/제어기 영구 세션 비트 동치 검증 완료 |
| M10-N02 | `work_model_cpu` | CPU Ir 다항식 모델 검증 완료 |
| M10-N03 | `device_arena_runtime` | 3-스트림 LibTorch/CUDA 아레나 무할당 검증 완료 |
| M10-N03 | `nvrtc_fused_residual` | NVRTC 융합 커널 FP64 패리티 검증 완료 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `cowork_scheduler` | WorkModel-Cowork 교차 게이트 및 구간 우위 기권 기반 비대칭 CPU-GPU 배분 스케줄러 |
| `shadow_probe_switcher` | GPU spec_stream 무정지 비동기 섀도우 프로빙 및 히스테리시스 Polyalgorithmic 레짐 스위처 |

### 가정·적용 범위

- 무정지 섀도우 프로빙은 replay_safe_callbacks == true 및 선언된 도함수 권한 범위 내에서만 실행한다.
- 폐기된 섀도우 프로브의 모든 RHS/JVP/GPU 런치/전송 비용은 WorkCounters에 누락 없이 과금한다.
- CPU 주 타임라인은 섀도우 프로브가 완료될 때까지 절대 블로킹 대기하지 않고 폴링(cudaEventQuery)만 수행한다.

### 범위 밖 목표

- 다중 스텝 올앳원스 윈도우 커널 또는 Block-Krylov 선형 솔버 구현(N05/N08 담당)
- 온라인 학습 가중치로 강제 레짐 전환 수행(항상 관측 잔차/비용 우위 기반)
- 사전학습 신경망 분류기 기반 강성 분류

### 현재 소스 접점

- cpp/routing/work_model.cpp
- cuda/device_arena.cu
- include/mosaic_ode/libtorch_runtime.hpp

### 신규 파일 위치 — proposed

- include/mosaic_ode/cowork.hpp
- cpp/cowork/cowork_scheduler.cpp
- cpp/cowork/shadow_probe.cpp
- cuda/shadow_regime_probe.cu
- tests/cpp/test_cowork_switcher.cpp
- research/mosaic_v10/N04/REPORT_KO.md

### 인터페이스·계산식 — proposed

- CoworkScheduler::evaluate_crossover(dim, rhs_ir, K, W, telemetry) -> { CPU_FAST_LANE, ASYNC_SHADOW_PROBE, GPU_INTERNAL_SPEC }.
- ShadowProbeLauncher: 핀드 스냅샷을 spec_stream으로 비동기 복사 후 강성 비·감쇠회전 결함·단기 대안 Route 시험.
- HysteresisPolicy: 대안 비용 상한 <= 현 경로 비용 하한 × 0.8, 최소 확정 윈도우 2개, 전환 후 유예 4개. 비용 구간이 겹치면 현 경로 유지.
- shadow_regime_probe_kernel: 허가된 수식과 재생 가능한 스냅샷만 시험한다. 세션·상태 세대가 지난 결과는 폐기하고 모든 시험 비용을 합산한다.

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N04-A1 | 소차원(n <= 8) 저비용 비강성 ODE에서 GPU 기권이 동작해 CPU 단독 영구 세션 대비 오버헤드 <= 5%를 유지한다. | 교차 게이트 기권 및 벽시계 대조 테스트 |
| N04-A2 | 고주파 진동 문제(chirped/선형 회전)에서 암시적 JVP 경로로의 오라우팅이 0건이며, 선언된 Lawson 또는 명시적 경로를 유지한다. | VigilODE 고속 진동 회귀 재현 테스트 |
| N04-A3 | Van der Pol(mu=1e2, 1e3)의 비강성↔강성 전환 경계에서 무정지 섀도우 프로빙으로 DOPRI5↔RODAS5P/BDF 전환이 자동 수행된다. | 전환 세그먼트 텔레메트리 및 정확도 검증 |
| N04-A4 | 섀도우 프로빙 중 CPU 주 타임라인 블로킹 동기화가 0회이며, 모든 폐기 프로브 비용이 WorkCounters에 기록된다. | CUDA 이벤트 폴링 추적 및 비용 보존 테스트 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | 고주파 진동의 높은 명시적 작업량을 강성으로 오판해 암시적 경로로 전환한다. | 섀도우 프로브의 감쇠-회전/허수축 스펙트럼 잔차 판별과 구간 우위 기권으로 차단한다. |
| `gpu_runtime` | 비동기 섀도우 프로브가 GPU 자원을 과점하거나 완료 전 스냅샷 버퍼가 덮어쓰인다. | 더블 버퍼 핀드 스냅샷 및 프로브당 <= 16 스텝 엄격 예산 캡으로 방지한다. |
| `implementation` | replay_safe_callbacks == false인 상태에서 섀도우 프로빙이 실행된다. | 사전 능력 검사에서 섀도우 프로빙을 비활성화하고 부정 테스트로 검증한다. |
| `numerical` | 빈번한 왕복 전환(chattering)으로 총비용이 증가한다. | 최소 유지 윈도우(>= 2) 및 쿨다운(>= 4) 히스테리시스를 강제한다. |

**Fallback:** replay_safe_callbacks 미충족, GPU 미가용, 또는 섀도우 예산 초과 시 즉시 영구 CPU 단일 세션으로 퇴각한다.

### 유한 자원·종료 규약

```json
{
  "shadow_probe_attempts_max": 16,
  "concurrent_shadow_streams_max": 1,
  "calibration_wall_seconds_max": 120,
  "memory_gib_max": 4,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N04
- `required_artifacts`: REPORT_KO.md, NODE_CLOSEOUT.json, COWORK_CROSSOVER_CALIBRATION.json
- `next_port_consumers`: M10-N05(decision), M10-N09, M10-N10

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** WorkModel-Cowork 교차 부등식 T_CPU(n,C_f,m) > T_GPU(n,K,W,C_f) + T_launch + T_xfer + T_sync + T_JIT를 정식화한다. 산출: `COWORK_COST_MODEL.md`
- [ ] **R2.** VigilODE A1–A3 기권 정책을 평가한다. CPU Ir를 보정한 시간과 GPU 비용을 같은 단위로 비교하며 첫 IVP에 미래 호출의 JIT 상각을 적용하지 않는다. 산출: `COWORK_COST_MODEL.md: abstention`
- [ ] **R3.** 강성(음의 실수축 고유값)과 고주파 진동(허수축 지배 고유값)을 분리하는 저비용 섀도우 진단량을 유도한다. 산출: `REGIME_DISCRIMINATOR.md`
- [ ] **R4.** 히스테리시스 전환 상태 기계의 유한 전환 상계와 채터링 부재 조건을 증명한다. 산출: `HYSTERESIS_FSM.md`
- [ ] **R5.** 더블 버퍼 핀드 스냅샷과 cudaEventQuery 기반 무정지 비동기 프로빙의 데이터 일관성을 증명한다. 산출: `ASYNC_SHADOW_PROTOCOL.md`
- [ ] **R6.** VigilODE 32x 고속 진동 슬로다운 및 소차원 GPU 지연 역전 반례를 교차 모델로 검증한다. 산출: `N04_COUNTEREXAMPLES.json`
- [ ] **R7.** 전환 경계에서 수락된 상태·지역 오차(local order 6 -> global order 5) 합성 일관성 조건을 확인한다. 산출: `SWITCHING_CONSISTENCY.md`
- [ ] **R8.** 폐기 섀도우 프로브 비용이 전체 WorkCounters 및 max_steps 예산 불변식에 합산되는 규칙을 고정한다. 산출: `BUDGET_ACCOUNTING.md`
- [ ] **R9.** N05/N09/N10이 소비할 CoworkScheduler 및 ShadowProbeVerdict 인터페이스를 확정한다. 산출: `PORT_HANDOFF_N04.json`
- [ ] **R10.** 이론 모델·교차식·반례를 동결하고 코딩 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** N02/N03 포트 가용성을 확인하고 고속 진동 오라우팅 및 소차원 GPU 역전 RED 테스트를 작성한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** RTX 3070 + Ryzen 5900X에서 커널 런치/H2D/D2H/동기화 마이크로벤치마크로 초기 교차 상수를 측정한다. 산출: `MICROBENCH_HW_N04.json`
- [ ] **C3.** 비강성·강성 전환(Van der Pol)·고주파 진동(chirped)·비재생 콜백 테스트 픽스처를 고정한다. 산출: `FIXTURES_N04.json`
- [ ] **C4.** 프로브 예산 캡(16 시도) 및 단일 섀도우 스트림 제약을 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C5.** cowork_scheduler.cpp, shadow_probe.cpp, cuda/shadow_regime_probe.cu를 구현한다. 산출: `cpp/cowork/cowork_scheduler.cpp`
- [ ] **C6.** test_cowork_switcher.cpp를 빌드·실행해 기권·무정지 전환·비용 계수 정확성을 검증한다. 산출: `ctest_n04.log`
- [ ] **C7.** 진동·강성 전환과 늦게 도착한 프로브를 재현하고 비재생 콜백의 추가 호출 0회, 전환 전후 오차·상태·폐기 비용을 검증한다. 산출: `cowork_profile_n04.json`
- [ ] **C8.** compute-sanitizer racecheck 및 CPU-only 폴백 회귀를 검증한다. 산출: `sanitizer_n04.log`
- [ ] **C9.** 단일 독립 동시성·수치 리뷰 후 지적 결함만 수정·재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N04 출력 포트 2종을 EXECUTION_STATE.json에 기록하고 종결한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C6`. 기대 판정: test_cowork_switcher 기권·진동무오라우팅·전환 통과

```bash
ctest --test-dir build-cuda-verify -R cowork_switcher --output-on-failure
```

단계: `post_C8`. 기대 판정: compute-sanitizer racecheck 오류 0건

```bash
compute-sanitizer --tool racecheck ./build-cuda-verify/weaveode_cowork_switcher_test
```

---

## M10-N05 — 다중 범위(STEP/WINDOW/FULL) 공유 인자 및 GPU 인과 스테이지/윈도우 커널

**목표:** STEP, WINDOW(W in {2,4,8}), FULL(연구·주기 경계 게이트)이 동일한 이산 잔차 인자 R_{a:b}(z)=[r_a,...,r_{b-1}]^T=0을 공유하도록 통합하고, VigilODE 명제 C2의 8-스테이지 동시 인과 전파와 W in {2,4,8} 올앳원스 윈도우 블록-야코비/블록-삼각/오버랩-슈바르츠 전처리를 커스텀 CUDA 커널 및 LibTorch 블록 연산으로 구현한다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N05`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N05/`.

### 선행 입력과 의존성

- M10-N02 출력 포트: cpu_poly_backbone
- M10-N03 출력 포트: nvrtc_fused_residual, fp64_parity_gate
- M10-N04 판정 의존성: cowork_scheduler 승격/기권 정책
- 기존 윈도우 참조: src/weaveode/trajroot.py; VigilODE 명제 C2 및 식 (C5)

| producer | port | 진입 조건 |
|---|---|---|
| M10-N02 | `cpu_poly_backbone` | RODAS5P/BDF CPU 백본 검증 완료 |
| M10-N03 | `nvrtc_fused_residual` | NVRTC 융합 잔차 커널 검증 완료 |
| M10-N03 | `fp64_parity_gate` | CPU-GPU FP64 패리티 <= 4 ULP 검증 완료 |

**판정만 합류하는 노드(`decision_dependencies`):** M10-N04. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `multiscope_window_engine` | STEP/WINDOW(W=2,4,8)/FULL 단일 인자 공유 잔차/JVP 및 윈도우 승격·강등 엔진 |
| `causal_stage_cuda_kernels` | RODAS5P 8-스테이지 동시 인과 전파 커널 및 W-윈도우 블록-야코비/삼각/오버랩-슈바르츠 CUDA 전처리 |

### 가정·적용 범위

- W=1 윈도우 방정식은 순차 STEP 이산 방정식과 수학적으로 항등이며 FP64에서 동일 근을 복원한다.
- FULL 범위는 기본값이 아니며 명시적 opt-in 및 메모리/비용 게이트 통과 시(W <= 64)에만 활성화한다.
- 인과적 동시 스테이지 전파는 정확한 산술에서 최대 7회 갱신에 수렴하되, FP64 구현은 매 스윕 원 잔차 검사로 조기 종료한다.
- 같은 h·같은 시작 상태에서 순차, 인과 스윕, W=1/2/4/8을 비교한다. 정체 시 마지막 확정 상태에서 STEP으로 복귀하며 폐기한 스윕 비용도 집계한다.

### 범위 밖 목표

- 위상 기반 후보 클러스터링 또는 공유 선형화 Block-GMRES 통합(N06/N08 담당)
- 임의 대규모 시공간 전역 Parareal(W > 64) 기본 활성화
- 온라인 학습 기반 윈도우 폭 자동 튜닝(N09 담당)

### 현재 소스 접점

- src/weaveode/trajroot.py
- cpp/integrators/rodas5p_causal.cpp
- cuda/fused_rhs_residual.cu

### 신규 파일 위치 — proposed

- cpp/scopes/window_engine.cpp
- cuda/causal_stage_sweep.cu
- cuda/window_block_schwarz.cu
- tests/cuda/test_window_and_causal_kernels.cu
- research/mosaic_v10/N05/REPORT_KO.md

### 인터페이스·계산식 — proposed

- WindowEngine::solve_window(scope, W, y0, h, precond_kind) — BDF1/BDF2/RODAS5P 동일 인자 R_{a:b}(z)=0.
- causal_rosenbrock_stage_sweep_kernel: z^{(k+1)} = L^{-1}(g + h*gamma*N(z^{(k)})) 7-스테이지 병렬 NVRTC 평가.
- window_block_schwarz_kernel + LibTorch at::linalg::solve_triangular 블록-야코비/삼각/오버랩-슈바르츠 전처리.

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N05-A1 | W=1 윈도우 풀이와 순차 STEP 풀이가 선형·Robertson·Van der Pol에서 max\|y_win - y_step\| <= 1e-12로 일치한다. | W=1 순차 동치 회귀 테스트 |
| N05-A2 | GPU causal_rosenbrock_stage_sweep_kernel이 7회 이하 스윕에서 CPU 전진 대입 RODAS5P와 FP64 잔차 패리티를 달성한다. | CPU 대 GPU 8-스테이지 패리티 테스트 |
| N05-A3 | W=4, 8 윈도우에 대해 블록-삼각 및 오버랩-슈바르츠 전처리가 무전처리 대비 선형/비선형 반복 횟수를 유의미하게 감소시킨다. | Van der Pol·Brusselator-1D 전처리기 절제 테스트 |
| N05-A4 | 윈도우 정체 또는 메모리 한도 도달 시 거절 상태 오염 없이 즉시 W=1 순차 STEP으로 안전 강등된다. | 윈도우 실패 주입 및 강등 복구 테스트 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | 강한 비선형성에서 W=8 올앳원스 Newton이 수축하지 못한다. | 윈도우 폭을 W -> W/2 -> 1로 단계적 축소하고 수락 상태를 보존한다. |
| `gpu_runtime` | 다중 스테이지/윈도우 공유 메모리 사용량이 sm_86 블록당 상한을 초과한다. | 차원별 타일링과 LibTorch 디바이스 스크래치 슬랩으로 폴백한다. |
| `numerical` | 인과 동시 갱신이 반올림 오차로 7스윕 내 목표 잔차에 미달한다. | 최대 스윕 도달 시 CPU/GPU 전진 대입 보정 1회로 닫고 폴백을 계수한다. |
| `implementation` | WINDOW 인자가 STEP 인자와 다른 시간/스케일 공식을 사용한다. | 단일 인자 정의 헤더를 STEP/WINDOW/FULL이 공유하도록 강제하고 W=1 동치로 검증한다. |

**Fallback:** 윈도우 수렴 실패·비용 역전·메모리 초과 시 즉시 W=1 순차 STEP 및 전진 대입 RODAS5P로 강등한다.

### 유한 자원·종료 규약

```json
{
  "window_widths_default": [
    2,
    4,
    8
  ],
  "full_scope_max_steps": 64,
  "causal_sweeps_max": 7,
  "test_wall_seconds_max": 120,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N05
- `required_artifacts`: REPORT_KO.md, NODE_CLOSEOUT.json, WINDOW_PRECOND_BENCH.json
- `next_port_consumers`: M10-N08, M10-N11(decision)

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** STEP/WINDOW/FULL 공통 이산 인자 R_{a:b}(z)=0과 블록 하삼각 야코비안 구조를 정식화한다. 산출: `MULTISCOPE_THEORY.md: factors`
- [ ] **R2.** VigilODE 명제 C2 유한 전파(7스윕)와 식 (C5)의 GPU SM 병렬 교차 조건(p >> 7KW)을 유도한다. 산출: `MULTISCOPE_THEORY.md: gpu causal crossover`
- [ ] **R3.** W in {2,4,8} 블록-야코비, 블록-하삼각, 오버랩-슈바르츠 전처리기의 스펙트럼 수축률을 분석한다. 산출: `MULTISCOPE_THEORY.md: block preconditioners`
- [ ] **R4.** 거절 클러스터·강성 전환·위상 드리프트 기반 WINDOW 승격 및 W->1 강등 히스테리시스 규칙을 정식화한다. 산출: `WINDOW_PROMOTION_POLICY.md`
- [ ] **R5.** BDF1/BDF2/RODAS5P 윈도우 JVP의 행렬-자유(matrix-free) 블록 작용식을 유도한다. 산출: `MULTISCOPE_THEORY.md: window jvp`
- [ ] **R6.** W=1 순차 동치와 W>1 비선형 정체 시 강등 안전성을 반례 픽스처로 검증한다. 산출: `N05_COUNTEREXAMPLES.json`
- [ ] **R7.** LibTorch at::linalg::solve_triangular와 커스텀 CUDA 블록 스윕의 메모리·런치 비용을 분해한다. 산출: `WINDOW_COST_MODEL.md`
- [ ] **R8.** FULL 범위(W<=64)의 명시적 opt-in 및 메모리/작업량 게이트 조건을 확정한다. 산출: `FULL_SCOPE_CONTRACT.md`
- [ ] **R9.** N08(공유 선형화 Block-Krylov)이 소비할 윈도우 잔차/JVP/전처리 포트를 고정한다. 산출: `PORT_HANDOFF_N05.json`
- [ ] **R10.** 이론 검증을 동결하고 코딩 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** N02/N03 포트 및 N04 결정을 확인하고 W=1 동치 및 8-스테이지 패리티 RED 테스트를 작성한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** trajroot.py 참조 논리를 C++20/CUDA 윈도우 엔진으로 매핑한다. 산출: `SOURCE_MAP_N05.json`
- [ ] **C3.** Robertson, Van der Pol, Brusselator-1D 윈도우(W=1,2,4,8) 픽스처를 고정한다. 산출: `FIXTURES_N05.json`
- [ ] **C4.** 윈도우 폭·스윕·시간 상한을 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C5.** window_engine.cpp, causal_stage_sweep.cu, window_block_schwarz.cu를 구현한다. 산출: `cuda/causal_stage_sweep.cu`
- [ ] **C6.** test_window_and_causal_kernels.cu를 빌드·실행해 W=1 동치·패리티·전처리기 반복 감소를 검증한다. 산출: `ctest_cuda_n05.log`
- [ ] **C7.** 윈도우 정체·강등 및 compute-sanitizer 무결성을 확인한다. 산출: `sanitizer_n05.log`
- [ ] **C8.** CPU 순차 대비 GPU 인과 스테이지/W=4 윈도우의 전체 비용 포함 진단 프로파일을 기록한다. 산출: `window_profile_n05.json`
- [ ] **C9.** 단일 독립 수치·CUDA 리뷰 후 지적 결함만 수정·재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N05 출력 포트 2종을 EXECUTION_STATE.json에 기록하고 종결한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C6`. 기대 판정: W=1 동치, 인과 스테이지 패리티, 블록 전처리 통과

```bash
ctest --test-dir build-cuda-verify -R window_and_causal --output-on-failure
```

단계: `post_C7`. 기대 판정: compute-sanitizer 오류 0건

```bash
compute-sanitizer --tool memcheck ./build-cuda-verify/weaveode_window_causal_test
```

---

## M10-N06 — 축소 공간 위상 관측기(H0/H1) 및 영속적 디바이스 상주 EESS 커널

**목표:** LibTorch at::linalg::svd/qr 기반 2–4D 분기/소프트 축소 좌표 xi=(a,b,theta_H,m) 투영과 커스텀 GPU 위상 관측기(reduced_topology_h0_h1_kernel: Warp 병렬 Union-Find H0, 병합 프로파일, 소규모 비트셋 GF(2) H1) 및 영속 디바이스 상주 EESS 커널(eess_transport_stratified_select_kernel: 드리프트 수송, 거절 롤백, 성분 대표점 보존)을 구현한다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N06`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N06/`.

### 선행 입력과 의존성

- M10-N03 출력 포트: device_arena_runtime, nvrtc_fused_residual
- 기존 구현 참조: cuda/topology_h0.cu, src/weaveode/topology.py, src/weaveode/eess.py
- docs/architecture/TOPOLOGY_EESS_HOMOTOPY.md

| producer | port | 진입 조건 |
|---|---|---|
| M10-N03 | `device_arena_runtime` | LibTorch/CUDA DeviceArena 및 SoA 슬랩 검증 완료 |
| M10-N03 | `nvrtc_fused_residual` | 후보 점수 계산 커널 FP64 패리티 검증 완료 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `gpu_topology_observer` | 2–4D 축소 좌표 투영기 + GPU H0 연결성분/병합프로파일/소규모 H1 루프 관측기 |
| `device_eess_population` | 예측기 드리프트 수송·거절 스냅샷 롤백·성분별 대표점 보존 디바이스 EESS 런타임 |

### 가정·적용 범위

- EESS는 절대 비제약 전체 궤적을 샘플링하지 않으며 2–4D 분기/소프트 축소 좌표 xi=(a,b,theta_H,m)에서만 작동한다.
- 위상(H0/H1/병합 프로파일)은 관측·예산 배분·공유 선형화 그룹화에만 관여하며 스텝 수락을 인증하지 않는다.
- 지속 호몰로지는 호모토피 동치를 함의하지 않으며, 선언된 잔차 잡음 모형 없이는 일반화-베이즈/Gibbs 용어를 사용한다.
- 동일 후보와 난수 시드에서 위상 스케줄링 유무만 변경한다. 대표점 보존율과 경로 예산 변화를 기록하고 거절 주입 후 세대·라벨·난수 상태까지 복원한다.

### 범위 밖 목표

- 대규모 고차원 점군(K > 128 또는 d_red > 4) 전수 Vietoris-Rips 계산
- 위상 점수만으로 후보 스텝 수락 또는 호모토피 경로 생략
- 호모토피 경로 추적기 구현(N07 담당)

### 현재 소스 접점

- cuda/topology_h0.cu
- src/weaveode/topology.py
- src/weaveode/eess.py
- cpp/core.cpp

### 신규 파일 위치 — proposed

- cpp/topology/reduced_projection.cpp
- cuda/reduced_topology_h0_h1.cu
- cuda/eess_device_population.cu
- tests/cuda/test_gpu_topology_eess.cu
- research/mosaic_v10/N06/REPORT_KO.md

### 인터페이스·계산식 — proposed

- ReducedCoordinateProjector::update_basis_libtorch(trajectory_window, krylov_dirs) -> P_red [n, d_red<=4] (at::linalg::svd/qr).
- reduced_topology_h0_h1_kernel: 공유 메모리 거리 행렬 + Warp 병렬 Union-Find H0 + 64-점 비트셋 GF(2) 경계 감축 H1.
- eess_transport_stratified_select_kernel: 예측기 드리프트 이동, 거절 시 디바이스 스냅샷 원자적 복원, 성분별 최우량 대표점 보존.

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N06-A1 | GPU H0 연결 성분 분할이 CPU weaveode_radius_components와 100% 정규 라벨 동치이며, 원형 S^1 점군에서 GPU H1 지속 구간이 CPU GF(2) 참조와 일치한다. | CPU 대 GPU H0/H1 패리티 테스트 |
| N06-A2 | 스텝 거절 주입 시 EESS 디바이스 모집단·점수·세대·라벨이 트랜잭션 스냅샷으로 비트 동일하게 원복된다. | 거절 롤백 스트레스 테스트 |
| N06-A3 | 다중 성분(>= 2) 및 처프 진동자(H1 루프)에서 위상 이벤트가 EESS 대표점 및 경로/윈도우 배분 예산을 실제로 변경한다. | 위상 활성 배분 계약 테스트 |
| N06-A4 | 위상/EESS 점수가 낮아도 원 FP64 잔차 게이트를 우회할 수 없음을 확인하는 부정 테스트가 100% 차단된다. | 역할 분리 위반 부정 테스트 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `implementation` | GPU 병렬 Union-Find가 비결정론적 라벨 순서를 출력한다. | 성분 최소 인덱스 정규화 및 결정론적 정렬 패스를 커널 끝에 고정한다. |
| `numerical` | 위상 성분 수가 EESS 수용량 max_points를 초과한다. | 다중 반경 병합 프로파일에서 상위 대표 반경으로 안전 병합하거나 명시적 용량 경고를 반환한다. |
| `gpu_runtime` | H1 삼각형 심플렉스 수가 소규모 비트셋 상한을 초과한다. | point_limit <= 64 및 max_radius 절단 상한을 강제하고 초과 시 H0/병합 프로파일만으로 강등한다. |
| `theory` | 2–4D 축소 투영이 두 서로 다른 분기를 겹쳐 버린다. | 잔차 방향과 접선 차이를 투영 기저에 포함시키고 투영 분리도 지표를 로깅한다. |

**Fallback:** GPU 자원 경합 또는 점군 상한 초과 시 호스트 C++20 DisjointSet H0 관측기와 CPU EESS 상태로 폴백한다.

### 유한 자원·종료 규약

```json
{
  "reduced_dim_max": 4,
  "eess_max_points": 128,
  "h1_point_limit": 64,
  "test_wall_seconds_max": 60,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N06
- `required_artifacts`: REPORT_KO.md, NODE_CLOSEOUT.json, TOPOLOGY_EESS_PARITY.json
- `next_port_consumers`: M10-N07, M10-N08

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** 2–4D 분기/소프트 축소 좌표 xi=(a,b,theta_H,m)의 SVD/Krylov/접선 기저 구성과 분리도 조건을 정의한다. 산출: `TOPOLOGY_EESS_THEORY.md: projection`
- [ ] **R2.** GPU Warp 병렬 Union-Find의 수렴성 및 최소 인덱스 정규 라벨 결정론성을 증명한다. 산출: `TOPOLOGY_EESS_THEORY.md: gpu h0`
- [ ] **R3.** 소규모 점군(<=64) 비트셋 GF(2) 경계 행렬 감축을 통한 H1 지속 구간 계산 알고리즘을 정식화한다. 산출: `TOPOLOGY_EESS_THEORY.md: gpu h1`
- [ ] **R4.** EESS 일반화-베이즈/Gibbs 가중치, 예측기 드리프트 수송, 거절 롤백의 불변식을 정의한다. 산출: `TOPOLOGY_EESS_THEORY.md: eess transport`
- [ ] **R5.** 위상 관측량(성분 수, 병합 프로파일, H1 지속성)이 경로 수·윈도우·공유 선형화 그룹을 바꾸는 스케줄링 함수를 정의한다. 산출: `TOPOLOGY_SCHEDULING.md`
- [ ] **R6.** 지속 호몰로지가 호모토피 동치가 아닌 반례와 위상 인증 우회 금지 부정 사례를 기록한다. 산출: `N06_COUNTEREXAMPLES.json`
- [ ] **R7.** LibTorch at::linalg::svd/qr 투영과 커스텀 GPU H0/H1 커널 간 제로-카피 버퍼 계약을 확정한다. 산출: `TOPOLOGY_EESS_THEORY.md: libtorch bridge`
- [ ] **R8.** 처프 이중 모드 진동자에서 H1 루프가 위상/윈도우 배분을 트리거하는 정량 기준을 설계한다. 산출: `CHIRPED_H1_SPEC.md`
- [ ] **R9.** N07(호모토피 시드)와 N08(공유 선형화 그룹화)이 소비할 출력 포트를 고정한다. 산출: `PORT_HANDOFF_N06.json`
- [ ] **R10.** 이론 및 인터페이스를 동결하고 코딩 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** N03 포트를 확인하고 CPU H0/H1/EESS 대비 GPU 패리티 및 거절 롤백 RED 테스트를 작성한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** 기존 topology.py, eess.py, cuda/topology_h0.cu 계약을 신규 C++20/CUDA/LibTorch 구조로 매핑한다. 산출: `SOURCE_MAP_N06.json`
- [ ] **C3.** 다중 클러스터, 원형 S^1, 처프 진동자, 거절 롤백 테스트 픽스처를 고정한다. 산출: `FIXTURES_N06.json`
- [ ] **C4.** d_red<=4, K<=128, H1<=64점 상한과 compute-sanitizer 검증을 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C5.** reduced_projection.cpp, reduced_topology_h0_h1.cu, eess_device_population.cu를 구현한다. 산출: `cuda/reduced_topology_h0_h1.cu`
- [ ] **C6.** test_gpu_topology_eess.cu를 빌드·실행해 H0/H1 패리티, 성분 보존, 거절 롤백을 검증한다. 산출: `ctest_cuda_n06.log`
- [ ] **C7.** 역할 분리 위반 부정 테스트 및 compute-sanitizer memcheck/racecheck 오류 0건을 확인한다. 산출: `sanitizer_n06.log`
- [ ] **C8.** 처프 진동자 및 다중 분기 문제에서 위상 활성 배분 텔레메트리를 검증한다. 산출: `topology_telemetry_n06.json`
- [ ] **C9.** 단일 독립 코드·수치 리뷰 후 지적 결함만 수정·재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N06 출력 포트 2종을 EXECUTION_STATE.json에 기록하고 종결한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C6`. 기대 판정: GPU H0/H1 패리티 및 EESS 수송/롤백 100% 통과

```bash
ctest --test-dir build-cuda-verify -R gpu_topology_eess --output-on-failure
```

단계: `post_C7`. 기대 판정: compute-sanitizer 오류 0건

```bash
compute-sanitizer --tool racecheck ./build-cuda-verify/weaveode_gpu_topology_eess_test
```

---

## M10-N07 — 다중 레인 호모토피·접힘 추적 및 특이 끝점 엔진

**목표:** 3축 디스패치(scope x derivatives[EXPLICIT_J/MATRIX_FREE_JV/FUNCTION_ONLY] x geometry[REGULAR/SIMPLE_FOLD/SINGULAR_ENDPOINT])를 C++20/CUDA/LibTorch로 구현한다. 단순 접힘용 커스텀 batched_bordered_pseudo_arclength_kernel, LibTorch at::linalg 기반 특이 부분공간 추정→Lyapunov–Schmidt 축약→EESS 특이 끝점 파이프라인, 엄격 무도함수 FUNCTION_ONLY 축소 연속, 그리고 CPU 차수/분기 감사기를 구축한다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N07`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N07/`.

### 선행 입력과 의존성

- M10-N02 출력 포트: cpu_poly_backbone
- M10-N06 출력 포트: gpu_topology_observer, device_eess_population
- 기존 참조: src/weaveode/homotopy.py, docs/architecture/TOPOLOGY_EESS_HOMOTOPY.md, VigilODE 명제 C3

| producer | port | 진입 조건 |
|---|---|---|
| M10-N02 | `cpu_poly_backbone` | CPU 비선형/폴백 드라이버 검증 완료 |
| M10-N06 | `gpu_topology_observer` | 2–4D 축소 좌표 및 H0/H1 관측기 검증 완료 |
| M10-N06 | `device_eess_population` | 성분 대표점 시드 및 롤백 검증 완료 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `multilane_homotopy_engine` | 정칙·의사호장 단순접힘(GPU 배치 보더드)·Lyapunov-Schmidt 특이끝점·엄격 FUNCTION_ONLY 엔진 |
| `branch_endgame_auditor` | CPU 기반 접선 방향성·차수(degree)/인덱스·엔드게임 분기 감사 및 주 분기 연속성 검증기 |

### 가정·적용 범위

- 단순 접힘(특이 H_x, 정칙 [H_x, H_lambda])과 진성 특이 끝점(가역 좌표 변환으로 수리 불가)은 엄격히 분리 처리한다.
- FUNCTION_ONLY 레인은 축소 분기 민감 공간에 한정되며 J=0, JVP=0, FD_J=0 텔레메트리를 강제한다.
- 일반 고전 보정(damped Newton/JFNK/Broyden/Anderson)을 먼저 시도하고 정체/분기 애매성 시에만 호모토피로 에스컬레이션한다.
- 동일 시작점에서 정칙·단순 접힘·특이 끝점의 경로 수, 누락·중복 분기 및 방향 반전을 별도로 센다. 경로 성공만으로 ODE 스텝을 수락하지 않는다.

### 범위 밖 목표

- 다항식 호모토피 전체 복소 근 전수 탐색(수치 대수기하 전용 범용 패키지 대체)
- 공유 선형화 Block-GMRES 통합(N08 담당)
- 차수/위상 감사만으로 FP64 원 잔차 게이트 대체

### 현재 소스 접점

- src/weaveode/homotopy.py
- src/weaveode/nonlinear.py
- cuda/eess_device_population.cu

### 신규 파일 위치 — proposed

- cpp/homotopy/dispatch_and_endgame.cpp
- cpp/homotopy/lyapunov_schmidt.cpp
- cuda/batched_bordered_arclength.cu
- cuda/function_only_homotopy.cu
- tests/cuda/test_homotopy_lanes.cu
- research/mosaic_v10/N07/REPORT_KO.md

### 인터페이스·계산식 — proposed

- HomotopyDispatcher::select_lane(scope, deriv_mode, geom_class) -> { DIRECT_CAUSAL, REGULAR_CONT, PSEUDO_ARCLENGTH, LYAPUNOV_SCHMIDT, FUNCTION_ONLY }.
- batched_bordered_pseudo_arclength_kernel: 증강 [H_x, H_lambda; tau^T, tau_lambda] 공유 메모리 배치 QR/보더드 Schur 해법.
- LyapunovSchmidtReducer (LibTorch at::linalg::svd): 특이 부분공간 추정 -> 축소 분기 방정식 -> EESS 다중 시드 -> 디플레이션/엔드게임.
- BranchEndgameAuditor::audit_paths(paths, prev_tangent) -> BranchAuditReceipt (CPU 감사).

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N07-A1 | 단순 접힘(1D/다차원 fold) 테스트에서 batched_bordered_pseudo_arclength_kernel이 방향 역전 없이 접힘점을 통과한다. | 단순 접힘 연속 및 CPU 패리티 테스트 |
| N07-A2 | 특이 끝점(피치포크/분기점) 픽스처에서 Lyapunov–Schmidt + EESS + 디플레이션이 모든 물리 분기를 회수한다. | 특이 끝점 분기 회수율(branch recall) 테스트 |
| N07-A3 | FUNCTION_ONLY 레인 실행 시 WorkCounters의 jacobian_evals=0, jvp_evals=0, fd_rhs_evals=0이 100% 보장된다. | 엄격 무도함수 텔레메트리 감사 테스트 |
| N07-A4 | 호모토피 경로 예산 소진 또는 비물리 방향 역전 발생 시 CPU 폴백과 부분 상태 보존이 안전하게 동작한다. | 예산 소진·방향 역전 주입 테스트 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | 단순 접힘 근방에서 스텝이 너무 커서 보정기가 반대 방향(tangent dot <= 0)으로 역전한다. | 방향 역전을 즉시 검출·거절하고 호장 스텝 ds를 절반 축소해 재시도한다. |
| `theory` | 진성 특이 끝점을 단순 접힘 보더드 행렬로 풀려다 조건수가 발산한다. | LibTorch SVD 최소 특이값 감지로 특이 끝점으로 재분류하고 Lyapunov–Schmidt 경로로 전환한다. |
| `implementation` | FUNCTION_ONLY 레인 내부 헬퍼가 암묵적 유한차분을 호출한다. | 콜백 래퍼 수준에서 도함수 호출 시 즉시 오류를 발생시키는 텔레메트리 가드를 설치한다. |
| `gpu_runtime` | 다중 경로 중 일부가 조기 발산해 워프 비효율 또는 NaN을 전파한다. | active_mask 컴팩션으로 발산 경로를 격리하고 유효 경로만 FP64 게이트로 전달한다. |

**Fallback:** 호모토피 수렴 실패 또는 시간 상한 도달 시 축소된 시간 간격 h/2와 보호된 고전 RODAS5P/BDF로 안전 복귀한다.

### 유한 자원·종료 규약

```json
{
  "parallel_paths_max": 32,
  "homotopy_nodes_max": 64,
  "newton_iters_per_node_max": 25,
  "escalation_wall_seconds_max": 5,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N07
- `required_artifacts`: REPORT_KO.md, NODE_CLOSEOUT.json, HOMOTOPY_LANE_RESULTS.json
- `next_port_consumers`: M10-N08, M10-N10, M10-N11(decision)

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** 3축 디스패치(scope x derivatives x geometry)와 에스컬레이션 사다리(Newton->JFNK->Broyden->PTC->Arclength->LS->EESS)를 고정한다. 산출: `HOMOTOPY_TAXONOMY.md`
- [ ] **R2.** 하삼각 인과 목표에서의 명제 C3 정칙성 단축 조건과 양방향 결합 시 호모토피 필요 조건을 분리한다. 산출: `HOMOTOPY_TAXONOMY.md: causal shortcut`
- [ ] **R3.** 단순 접힘 보더드 시스템 [H_x, H_lambda; tau^T, tau_lambda]의 블록 Schur/QR 정칙성 및 방향 보존 조건을 유도한다. 산출: `ARCLENGTH_THEORY.md`
- [ ] **R4.** 진성 특이 끝점에 대한 특이 부분공간 추정 및 Lyapunov–Schmidt 분기 방정식 축약을 유도한다. 산출: `SINGULAR_ENDPOINT_THEORY.md`
- [ ] **R5.** 디플레이션(deflation) 연산자와 엔드게임(power-series/Cauchy) 분기 수렴 조건을 정리한다. 산출: `ENDGAME_THEORY.md`
- [ ] **R6.** 엄격 FUNCTION_ONLY 축소 공간 브래케팅/심플렉스 연속의 무도함수 텔레메트리 불변식을 증명한다. 산출: `FUNCTION_ONLY_SPEC.md`
- [ ] **R7.** 단순 접힘과 진성 특이 끝점을 혼동할 때 발생하는 발산 반례 및 가역 변환 불가 사례를 기록한다. 산출: `N07_COUNTEREXAMPLES.json`
- [ ] **R8.** CPU 차수/인덱스 감사 및 주 분기 연속성 판정 기준을 확정한다. 산출: `BRANCH_AUDIT_CONTRACT.md`
- [ ] **R9.** N08(공유 선형화 그룹)과 N10(CUDA Graph 레인)이 소비할 호모토피 경로 인터페이스를 고정한다. 산출: `PORT_HANDOFF_N07.json`
- [ ] **R10.** 이론 검증을 동결하고 코딩 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** N02/N06 포트를 확인하고 단순 접힘·피치포크 특이 끝점·FUNCTION_ONLY 0-도함수 RED 테스트를 작성한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** 기존 homotopy.py 계약을 C++20/CUDA/LibTorch 다중 레인 구조로 매핑한다. 산출: `SOURCE_MAP_N07.json`
- [ ] **C3.** 단순 접힘, 피치포크 특이점, 다중 분기 BDF1, 비미분 스칼라/축소 픽스처를 고정한다. 산출: `FIXTURES_N07.json`
- [ ] **C4.** 경로<=32, 노드<=64, 반복<=25, 벽시계<=5s 상한을 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C5.** dispatch_and_endgame.cpp, lyapunov_schmidt.cpp, batched_bordered_arclength.cu, function_only_homotopy.cu를 구현한다. 산출: `cuda/batched_bordered_arclength.cu`
- [ ] **C6.** test_homotopy_lanes.cu를 빌드·실행해 접힘 통과, 분기 회수, 0-도함수 감사를 검증한다. 산출: `ctest_cuda_n07.log`
- [ ] **C7.** 방향 역전·예산 소진·특이 조건수 발산 부정 테스트와 CPU 폴백을 검증한다. 산출: `negative_n07.log`
- [ ] **C8.** compute-sanitizer 무결성 및 기존 Python homotopy 회귀 통과를 확인한다. 산출: `sanitizer_n07.log`
- [ ] **C9.** 단일 독립 수치·코드 리뷰 후 지적 결함만 수정·재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N07 출력 포트 2종을 EXECUTION_STATE.json에 기록하고 종결한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C6`. 기대 판정: 접힘 통과·특이 분기 회수·FUNCTION_ONLY 0도함수 통과

```bash
ctest --test-dir build-cuda-verify -R homotopy_lanes --output-on-failure
```

단계: `post_C8`. 기대 판정: compute-sanitizer 오류 0건

```bash
compute-sanitizer --tool memcheck ./build-cuda-verify/weaveode_homotopy_lanes_test
```

---

## M10-N08 — 위상 유도 공유 선형화 그룹, 다항식 몫 전처리 및 Block/Multi-RHS Krylov 커널

**목표:** MOSAIC-ODE의 대표 상호작용(위상 클러스터링 -> 공유 선형화 그룹 -> 블록/다중-RHS Krylov)을 구현한다. 동일 위상 성분 후보/경로/윈도우 우변을 공유 선형화 W_g = I - h*gamma*J_g로 묶어 커스텀 shared_lin_multi_jvp_block_gmres_kernel + LibTorch at::matmul/at::linalg::solve_triangular Tall-Skinny 블록 연산 및 VigilODE 명제 C4/C5 다항식 몫 Horner 전처리 커널(poly_quotient_horner_kernel)로 중복 선형대수 비용을 상각한다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N08`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N08/`.

### 선행 입력과 의존성

- M10-N05 출력 포트: multiscope_window_engine
- M10-N06 출력 포트: gpu_topology_observer
- M10-N07 출력 포트: multilane_homotopy_engine
- 기존 CUDA 프리미티브: cuda/block_krylov.cu; VigilODE 명제 C4–C5 및 식 (C14)

| producer | port | 진입 조건 |
|---|---|---|
| M10-N05 | `multiscope_window_engine` | 윈도우 잔차/JVP/블록 전처리 검증 완료 |
| M10-N06 | `gpu_topology_observer` | GPU H0 클러스터링 라벨 검증 완료 |
| M10-N07 | `multilane_homotopy_engine` | 다중 호모토피 경로 우변 생성 검증 완료 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `shared_lin_block_krylov` | 위상 클러스터 기반 공유 선형화 그룹 + 다중-JVP + LibTorch/CUDA Block-GMRES & SharedBasis |
| `quotient_preconditioner_cuda` | 명제 C4/C5 다항식 몫 p(B)r Horner GPU 전처리 및 결함 수축 검증기 |

### 가정·적용 범위

- 공유 선형화 재사용은 VigilODE 식 (C14) 결함 ||I - M(theta)P_0|| < 1 조건이 만족되거나 잔차가 수축할 때만 허용되며, 현재 잔차 평가는 항상 현재 연산자 M(theta)로 수행한다.
- 다항식 몫 전처리는 선언되거나 검증된 저차 관계 q(B) 및 q(1) 분모 여유 검사를 통과해야만 활성화한다.
- 블록 Krylov는 K개 독립 Krylov 대비 동일 잔차 허용오차에서 실제 JVP 횟수 또는 벽시계 시간 비교를 의무화한다.
- 그룹별 동일 RHS 집합으로 독립 GMRES, 공유 기저, 블록, 몫 전처리를 비교한다. 실제 JVP 벡터 수와 배치 런치 수를 구분하고 선형화가 어긋나면 그룹을 분할한다.

### 범위 밖 목표

- 비호환/서로 다른 위상 성분의 후보들을 억지로 단일 선형화에 병합
- CUDA Graph 통합(N10 담당) 또는 온라인 저랭크 가중치 학습(N09 담당)
- 잔차 확인 없는 무검증 근사 선형해 수락

### 현재 소스 접점

- cuda/block_krylov.cu
- cuda/fused_rhs_residual.cu
- cuda/reduced_topology_h0_h1.cu

### 신규 파일 위치 — proposed

- cpp/linear/topology_grouping.cpp
- cuda/shared_lin_multi_jvp.cu
- cuda/block_gmres_mgs.cu
- cuda/poly_quotient_horner.cu
- tests/cuda/test_block_krylov_quotient.cu
- research/mosaic_v10/N08/REPORT_KO.md

### 인터페이스·계산식 — proposed

- TopologyLinearizationGrouper::partition(bundle, component_ids, lip_tol) -> vector<SharedLinGroup>.
- shared_lin_multi_jvp_kernel: 기준 상태 L2/레지스터 고정 K-열 동시 JVP (NVRTC 인라인).
- BlockGmresLibTorchCuda: 커스텀 Warp-Shuffle 블록 MGS + LibTorch at::matmul(V^T W)/at::linalg::solve_triangular + SharedBasis/GCRO-DR 재활용.
- poly_quotient_horner_kernel: p(B)r Horner 평가(d<=8) 및 원 연산자 잔차 수축 확인.

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N08-A1 | Block-GMRES 해가 원 연산자 잔차 기준 CPU/독립 GMRES 해와 일치하며, 결함 \|\|D\|\| >= 1인 몫 전처리는 즉시 기권한다. | 잔차 패리티 및 비수축 부정 테스트 |
| N08-A2 | 동일 위상 그룹 내 K >= 4 동류 우변에 대해 공유 선형화 Block-GMRES가 K개 독립 GMRES 대비 JVP 호출 수 또는 벽시계 시간을 단축한다. | Brusselator-1D/2D 및 다중 후보 강성 윈도우 대조 실험 |
| N08-A3 | 다항식 몫 Horner 전처리가 선언된 비정규/감쇠 연산자에서 무전처리 대비 Krylov 반복 수를 절감하고 원 공간 잔차를 통과한다. | 명제 C4/C5 수축률 검증 테스트 |
| N08-A4 | 그룹 내 선형화 불일치가 임계값을 넘으면 자동으로 그룹 분할 또는 CPU SparseLuSymReuse/대역 직접 풀이로 폴백한다. | 선형화 이탈 주입 및 폴백 테스트 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | 다중 우변 간 선형 종속(rank deficiency)으로 블록 Arnoldi가 breakdown한다. | LibTorch QR/SVD 기반 블록 디플레이션(deflation)으로 유효 열만 유지하고 잔차를 검증한다. |
| `numerical` | 공유 선형화 그룹 반경이 너무 커서 결함 노름이 1을 초과해 발산한다. | 그룹을 서브그룹으로 분할하거나 개별 선형화/CPU 직접 풀이로 즉시 폴백한다. |
| `gpu_runtime` | Tall-Skinny 직교화에서 소차원 n에 대한 LibTorch GEMM 런치 지연이 커진다. | n <= 128에서는 커스텀 단일 블록 Warp-Shuffle MGS 커널을 쓰고 n > 128에서 LibTorch at::matmul을 사용하는 임계값 분기를 적용한다. |
| `theory` | 몫 다항식 q(1) 분모가 너무 작아 반올림 민감도가 폭발한다. | q(1) 대 계수 L1 노름 여유를 사전 검사해 미달 시 몫 전처리를 거부한다. |

**Fallback:** 공유 선형화 불일치·블록 breakdown·몫 비수축 시 개별 선형화 JFNK 또는 CPU SparseLuSymReuse/대역 직접 풀이로 폴백한다.

### 유한 자원·종료 규약

```json
{
  "block_width_K_max": 32,
  "krylov_restart_m_max": 40,
  "quotient_degree_d_max": 8,
  "max_linear_iters_per_group": 80,
  "test_wall_seconds_max": 120,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N08
- `required_artifacts`: REPORT_KO.md, NODE_CLOSEOUT.json, BLOCK_KRYLOV_ABLATION.json
- `next_port_consumers`: M10-N09, M10-N10, M10-N11(decision)

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** 위상 클러스터링 -> 공유 선형화 그룹 반경과 VigilODE 식 (C14) 결함 수축 조건 ||I-M(theta)P_0|| < 1을 결합 유도한다. 산출: `SHARED_LIN_THEORY.md`
- [ ] **R2.** 기준 상태 공유 다중-JVP의 메모리 대역폭 절감 및 산술 강도(arithmetic intensity) 향상을 분석한다. 산출: `SHARED_LIN_THEORY.md: multi-jvp`
- [ ] **R3.** 2회 재직교화 블록 수정 Gram-Schmidt(Block-MGS)와 블록 디플레이션 안정성 조건을 정식화한다. 산출: `BLOCK_GMRES_THEORY.md`
- [ ] **R4.** GCRO-DR / SharedBasis 부분공간 재활용이 연속 스텝/호모토피 노드에서 직교화 비용을 줄이는 조건을 유도한다. 산출: `BLOCK_GMRES_THEORY.md: recycling`
- [ ] **R5.** VigilODE 명제 C4–C5 다항식 몫 resolvent p(z)=(q(1)-q(z))/(q(1)(1-z))의 비정규 행렬 수축 경계와 q(1) 여유 조건을 확인한다. 산출: `QUOTIENT_PRECOND_THEORY.md`
- [ ] **R6.** 선형 종속 우변 및 비수축 몫 다항식(||D|| >= 1) 반례를 구성해 기권/디플레이션 규칙을 검증한다. 산출: `N08_COUNTEREXAMPLES.json`
- [ ] **R7.** 차원 n 기준 커스텀 Warp-Shuffle MGS 대 LibTorch at::matmul/solve_triangular 교차 임계값을 모델링한다. 산출: `HYBRID_KRYLOV_COST.md`
- [ ] **R8.** 공유 선형화 실패 시 CPU SparseLuSymReuse / 대역 직접 풀이로의 무손실 폴백 규칙을 정의한다. 산출: `SHARED_LIN_FALLBACK.md`
- [ ] **R9.** N09(온라인 전처리기 결합)와 N10(CUDA Graph 레인)이 소비할 인터페이스를 고정한다. 산출: `PORT_HANDOFF_N08.json`
- [ ] **R10.** 이론 검증을 동결하고 코딩 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** N05/N06/N07 포트를 확인하고 독립 GMRES 대 Block-GMRES 패리티·몫 비수축 거절 RED 테스트를 작성한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** 기존 cuda/block_krylov.cu를 신규 공유 선형화·다중-JVP·LibTorch 블록 연산 구조로 확장 매핑한다. 산출: `SOURCE_MAP_N08.json`
- [ ] **C3.** Brusselator-1D/2D, Gray-Scott, 비정규 2D–64D, 선형 종속 우변 픽스처를 고정한다. 산출: `FIXTURES_N08.json`
- [ ] **C4.** K<=32, m<=40, d<=8, 120s 캡을 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C5.** topology_grouping.cpp, shared_lin_multi_jvp.cu, block_gmres_mgs.cu, poly_quotient_horner.cu를 구현한다. 산출: `cuda/block_gmres_mgs.cu`
- [ ] **C6.** test_block_krylov_quotient.cu를 빌드·실행해 원 잔차 패리티·디플레이션·몫 수축을 검증한다. 산출: `ctest_cuda_n08.log`
- [ ] **C7.** K=1,4,8,16에서 독립 GMRES 대 공유 선형화 Block-GMRES의 JVP 및 벽시계 비교를 실측한다. 산출: `block_krylov_bench_n08.json`
- [ ] **C8.** compute-sanitizer 무결성 및 그룹 이탈 폴백 테스트를 통과한다. 산출: `sanitizer_n08.log`
- [ ] **C9.** 단일 독립 수치·CUDA 리뷰 후 지적 결함만 수정·재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N08 출력 포트 2종을 EXECUTION_STATE.json에 기록하고 종결한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C6`. 기대 판정: Block-GMRES 패리티, 몫 수축, 디플레이션 통과

```bash
ctest --test-dir build-cuda-verify -R block_krylov_quotient --output-on-failure
```

단계: `post_C8`. 기대 판정: compute-sanitizer 오류 0건

```bash
compute-sanitizer --tool memcheck ./build-cuda-verify/weaveode_block_krylov_quotient_test
```

---

## M10-N09 — 비동기 혼합 정밀도(FP32/TF32) LibTorch C++ 현-IVP 온라인 학습 및 FP64 원 방정식 인증 게이트

**목표:** 프로덕션 핫루프에서 Python GIL 콜백을 완전 배제하고, LibTorch C++ Frontend(torch::nn::Module, torch::optim/C++ autograd) + 커스텀 CUDA C++ 융합 저랭크 커널이 learn_stream에서 비동기로 동작하는 콜드스타트 현-IVP 온라인 학습기(FP32/TF32)를 구현한다. 동시에 모든 제안·전처리·투기 후보를 통과시키는 단일 권위 FP64 원 방정식 잔차·국소 이산화 오차·제약·분기 연속성 인증 게이트를 잠근다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N09`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N09/`.

### 선행 입력과 의존성

- M10-N03 출력 포트: fp64_parity_gate
- M10-N04 출력 포트: cowork_scheduler
- M10-N08 출력 포트: shared_lin_block_krylov
- 기존 참조: cuda/online_low_rank.cu, src/weaveode/online.py, docs/architecture/ONLINE_LEARNING.md

| producer | port | 진입 조건 |
|---|---|---|
| M10-N03 | `fp64_parity_gate` | GPU FP64 잔차/WRMS 패리티 <= 4 ULP 검증 완료 |
| M10-N04 | `cowork_scheduler` | 3-스트림 CPU-GPU 스케줄러 검증 완료 |
| M10-N08 | `shared_lin_block_krylov` | Block-GMRES 전처리기 소비 지점 검증 완료 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `native_cuda_online_learner` | Python GIL 0회, LibTorch C++ torch::nn::Module + 커스텀 FP32/TF32 커널 기반 learn_stream 콜드스타트 온라인 학습기 |
| `fp64_certification_authority` | FP64 원 잔차·독립 국소 이산화 오차·양수성/보존 제약·분기 연속성 최종 인증 및 CPU 폴백 권위 |

### 가정·적용 범위

- 사전학습 가중치는 0바이트(필수 없음)이며, 새로운 IVP는 항상 중립/영(zero) 출력 상태로 콜드스타트한다.
- 온라인 학습 갱신은 트랜잭션으로 실행되며 비유한값 또는 국소 목적함수 악화 시 디바이스 스냅샷(Tensor::copy_)으로 원자적 롤백한다.
- FP32/TF32는 제안·전처리기·온라인 학습에만 허용되며, 단 한 번도 FP64 원 방정식 인증 게이트를 우회할 수 없다.
- 동일 IVP에서 학습 비활성·활성의 갱신 대기와 폐기 비용을 비교한다. 거절·NaN·오래된 세대 주입 후 파라미터와 옵티마이저 상태까지 복원한다.

### 범위 밖 목표

- 오프라인 대규모 사전학습(pretrained foundation ODE solver) 의존성 도입
- Python GIL 내부에서 torch.optim 실행
- 온라인 손실 감소를 스텝 수락 조건으로 사용

### 현재 소스 접점

- cuda/online_low_rank.cu
- src/weaveode/online.py
- tests/cpp/test_libtorch_bridge.cpp

### 신규 파일 위치 — proposed

- cpp/online/libtorch_online_adapter.cpp
- cuda/online_mixed_precision.cu
- cuda/fp64_certify_gate.cu
- tests/cuda/test_online_and_fp64_gate.cu
- research/mosaic_v10/N09/REPORT_KO.md

### 인터페이스·계산식 — proposed

- LibTorchOnlineAdapter (torch::nn::Module, C++20): FP32/TF32 저랭크 인코더/디코더 U,V, 차트(감쇠/진동) 헤드, 호모토피 변형 및 EESS/윈도우 예산 헤드.
- mixed_precision_low_rank_online_kernel: 초소형 지연 융합 Delta = b * s * tanh(U * tanh(V^T x)) 순전파/역전파.
- fp64_certify_gate_kernel: ||r_n||_WRMS <= tau_cert && e_loc <= 1.0 && hard_constraints && branch_continuity.

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N09-A1 | 사전학습 가중치 0바이트 콜드스타트에서 초기 제안이 정확히 0이며, 반복 강성 스텝에서 외삽/Broyden/Anderson 대비 적응 비용 포함 공정 비교가 기록된다. | 콜드스타트·고전 외삽/전처리기 대조 실험 |
| N09-A2 | 적대적 발산/NaN 온라인 제안 및 손실 악화 업데이트 주입 시 롤백 100% 및 FP64 게이트 차단(허위 수락 0건)이 입증된다. | 적대적 온라인 제안 및 롤백 부정 테스트 |
| N09-A3 | 프로덕션 핫루프에서 Python GIL 호출이 0회이며 LibTorch C++ learn_stream이 다음 스텝 예측기와 비동기 중첩 실행된다. | GIL-free C++ 테스트 및 CUDA 스트림 타임라인 확인 |
| N09-A4 | FP32 제안 → FP32/FP64 보정 → FP64 원 잔차 인증 파이프라인이 CPU 참조 게이트와 100% 동일한 수락/거절 결정을 내린다. | 혼합 정밀도 인증 일치성 테스트 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | 온라인 저랭크 학습률이 과도해 국소 손실이 진동하거나 제안을 악화시킨다. | 매 스텝 트랜잭션 롤백을 수행하고 연속 3회 롤백 시 해당 에폭 동안 어댑터를 중립 0으로 자동 일시 중지한다. |
| `numerical` | FP32/TF32 전처리/제안이 미세 허용오차(1e-8)에서 반올림 잡음을 주입한다. | 보정 및 최종 인증을 항상 FP64로 수행하고, 제안 유계 상수 b를 허용오차와 연동해 자동 축소한다. |
| `gpu_runtime` | learn_stream 가중치 갱신과 spec_stream 순전파가 동일 버퍼를 동시 접근한다. | 더블 버퍼 가중치 스왑과 cudaEvent 기반 원자적 공개로 데이터 레이스를 원천 차단한다. |
| `implementation` | LibTorch autograd가 예기치 않은 호스트 동기화나 임시 텐서 힙 할당을 유발한다. | 초저지연 핫경로는 커스텀 online_mixed_precision.cu를 쓰고, 다중 헤드 구조 갱신은 learn_stream 비동기 LibTorch C++ 모듈에서 실행하며 할당/동기화를 계측한다. |

**Fallback:** 연속 롤백 >= 3회 또는 비유한 발생 시 온라인 어댑터를 중립(0)으로 일시 정지하고 고전 외삽·재사용 야코비안·CPU FP64 게이트로 무손실 계속 진행한다.

### 유한 자원·종료 규약

```json
{
  "online_rank_max": 16,
  "online_state_mib_max": 16,
  "learn_updates_per_accepted_step_max": 1,
  "consecutive_rollback_pause_threshold": 3,
  "test_wall_seconds_max": 120,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N09
- `required_artifacts`: REPORT_KO.md, NODE_CLOSEOUT.json, ONLINE_ADAPTATION_COMPARISON.json
- `next_port_consumers`: M10-N10, M10-N11(decision)

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** FP32/TF32 유계 저랭크 제안 Delta = b*s*tanh(U*tanh(V^T x))가 FP64 보정 수렴 반경에 머무는 유계 조건을 유도한다. 산출: `ONLINE_MIXED_THEORY.md: bounds`
- [ ] **R2.** 현-IVP 수락 보정량 및 고전 폴백 해를 학습 신호로 소비하는 트랜잭션 손실 감소 및 롤백 불변식을 증명한다. 산출: `ONLINE_MIXED_THEORY.md: rollback`
- [ ] **R3.** 저랭크 전처리기 갱신(Sherman-Morrison-Woodbury 형태)과 Block-GMRES(N08) 결합 시 조건수 개선 조건을 분석한다. 산출: `ONLINE_PRECOND_THEORY.md`
- [ ] **R4.** 국소 감쇠/진동 차트 헤드 및 호모토피 끝점 보존 변형 파라미터의 허용 범위를 정식화한다. 산출: `ONLINE_HEADS_SPEC.md`
- [ ] **R5.** FP64 원 방정식 잔차·독립 국소 이산화 오차·하드 제약·분기 연속성의 4중 인증 게이트 논리식을 고정한다. 산출: `FP64_CERTIFICATION_SPEC.md`
- [ ] **R6.** 적대적 온라인 발산 제안 및 FP32 언더플로/반올림 함정이 FP64 게이트에 의해 100% 차단됨을 반례로 검증한다. 산출: `N09_COUNTEREXAMPLES.json`
- [ ] **R7.** LibTorch C++ torch::nn::Module 비동기 learn_stream과 더블 버퍼 가중치 스왑의 무레이스 동기화 규약을 설계한다. 산출: `LIBTORCH_ONLINE_STREAM.md`
- [ ] **R8.** 적응 비용(forward/backward/update/sync)을 포함한 공정 비교 대조군(외삽, Broyden, Anderson, 대각 스케일링, 재사용 J)을 확정한다. 산출: `ONLINE_BASELINES.md`
- [ ] **R9.** N10(CUDA Graph 에폭)이 캡처할 고정 주소 온라인 상태 및 FP64 인증 커널 포트를 고정한다. 산출: `PORT_HANDOFF_N09.json`
- [ ] **R10.** 이론 및 인터페이스를 동결하고 코딩 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** N03/N04/N08 포트를 확인하고 콜드스타트·적대적 발산 롤백·허위수락 0건 RED 테스트를 작성한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** 기존 src/weaveode/online.py 및 cuda/online_low_rank.cu를 LibTorch C++20/CUDA 네이티브 구조로 매핑한다. 산출: `SOURCE_MAP_N09.json`
- [ ] **C3.** Robertson, Van der Pol, 다차원 강성 벡터 반복 스텝 대조 픽스처를 고정한다. 산출: `FIXTURES_N09.json`
- [ ] **C4.** rank<=16, 메모리<=16MiB, 스텝당 1회 갱신 상한을 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C5.** libtorch_online_adapter.cpp, online_mixed_precision.cu, fp64_certify_gate.cu를 구현한다. 산출: `cpp/online/libtorch_online_adapter.cpp`
- [ ] **C6.** test_online_and_fp64_gate.cu를 빌드·실행해 콜드스타트·트랜잭션 롤백·허위수락 0건을 검증한다. 산출: `ctest_cuda_n09.log`
- [ ] **C7.** 외삽·Broyden·Anderson·재사용 J 대비 적응 비용 포함 반복 수 및 벽시계 대조를 실측한다. 산출: `online_ablation_n09.json`
- [ ] **C8.** compute-sanitizer racecheck 및 GIL-free C++ 실행을 검증한다. 산출: `sanitizer_n09.log`
- [ ] **C9.** 단일 독립 코드·수치 리뷰 후 지적 결함만 수정·재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N09 출력 포트 2종을 EXECUTION_STATE.json에 기록하고 종결한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C6`. 기대 판정: LibTorch C++ 온라인 어댑터·롤백·FP64 인증 게이트 통과

```bash
ctest --test-dir build-cuda-verify -R online_and_fp64_gate --output-on-failure
```

단계: `post_C8`. 기대 판정: compute-sanitizer racecheck 오류 0건

```bash
compute-sanitizer --tool racecheck ./build-cuda-verify/weaveode_online_fp64_gate_test
```

---

## M10-N10 — LibTorch at::cuda::CUDAGraph + 조건부 CUDA Graph 투기적 에폭 통합

**목표:** N03–N09에서 안정화된 커널 계약과 고정 DeviceArena 주소를 LibTorch at::cuda::CUDAGraph(at::cuda::graph_pool_handle()) 및 CUDA 13.5 조건부 Graph 노드(WHILE/SWITCH)로 통합하여, PREDICT -> FUSED_RESIDUAL -> TOPOLOGY_EESS -> DEVICE_LANE_SWITCH (DIRECT/BLOCK_KRYLOV/HOMOTOPY/WINDOW) -> FP64_CERTIFY -> ONLINE_UPDATE 전체 투기 에폭을 단일 호스트 런치로 실행한다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N10`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N10/`.

### 선행 입력과 의존성

- M10-N04 출력 포트: cowork_scheduler
- M10-N07 출력 포트: multilane_homotopy_engine, branch_endgame_auditor
- M10-N08 출력 포트: shared_lin_block_krylov, quotient_preconditioner_cuda
- M10-N09 출력 포트: native_cuda_online_learner, fp64_certification_authority
- 기존 제어 플레이스홀더: cuda/conditional_graph.cu

| producer | port | 진입 조건 |
|---|---|---|
| M10-N04 | `cowork_scheduler` | 비대칭 CPU-GPU 스케줄러 검증 완료 |
| M10-N07 | `multilane_homotopy_engine` | 다중 호모토피 레인 검증 완료 |
| M10-N07 | `branch_endgame_auditor` | 분기 감사기 검증 완료 |
| M10-N08 | `shared_lin_block_krylov` | 공유 선형화 Block-Krylov 검증 완료 |
| M10-N08 | `quotient_preconditioner_cuda` | 몫 다항식 전처리 검증 완료 |
| M10-N09 | `native_cuda_online_learner` | LibTorch C++ 온라인 학습기 검증 완료 |
| M10-N09 | `fp64_certification_authority` | FP64 원 잔차 인증 게이트 검증 완료 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `cuda_graph_epoch_runtime` | LibTorch 공유 풀 + CUDA 13.5 조건부 CUDA Graph 투기적 에폭 런타임 및 비그래프 폴백 |

### 가정·적용 범위

- 그래프 캡처는 고정 DeviceArena 주소 및 안정화된 커널 시그니처 위에서만 수행하며 그래프 내부 동적 할당은 0회다.
- 조건부 루프(WHILE)는 유한 상한(max_inner_epochs <= 16)으로 반드시 종료하며 호스트-디바이스 교착을 허용하지 않는다.
- 그래프 인스턴스화(capture/instantiate) 시간은 WorkCounters에 기록하고 총벽시계 비용에 포함한다.
- 동일 확정 상태에서 그래프와 비그래프 스트림을 대조한다. 최초 캡처·인스턴스화 시간, 재사용 시간, 런치 수를 분리하고 차원 변경 시 주소 재사용 오류를 검사한다.

### 범위 밖 목표

- 무제한 디바이스 반복 루프 또는 CPU 감사 우회
- 외부 솔버 전체 자격 캠페인(N11 담당)
- 동적 차원 변경마다 그래프 무제한 증식 캐싱(최대 8개 LRU 캐시)

### 현재 소스 접점

- cuda/conditional_graph.cu
- cuda/device_arena.cu
- cuda/fp64_certify_gate.cu

### 신규 파일 위치 — proposed

- cuda/speculative_epoch_graph.cu
- cpp/cowork/graph_epoch_manager.cpp
- tests/cuda/test_conditional_graph_epoch.cu
- research/mosaic_v10/N10/REPORT_KO.md

### 인터페이스·계산식 — proposed

- GraphEpochManager: at::cuda::graph_pool_handle() 공유 풀 + cudaGraphConditionalHandle(WHILE/SWITCH) 조건부 에폭 빌더.
- weaveode_select_device_lane: DIRECT / BLOCK_KRYLOV / EESS / HOMOTOPY / WINDOW / FP64_CERTIFY / UPDATE 유계 FSM.
- GraphEpochManager::launch_epoch(bundle_view, max_inner_epochs) -> EpochReceipt (단일 호스트 런치, 폴백 지원).

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N10-A1 | 조건부 CUDA Graph 에폭 실행이 비그래프 비동기 CUDA 스트림 실행과 최종 FP64 상태·수락 시퀀스에서 동치이다. | 그래프 대 스트림 FP64 패리티 테스트 |
| N10-A2 | 다중 스텝 투기 에폭에서 호스트 커널 런치 호출 수와 런치 오버헤드가 비그래프 실행 대비 유의미하게 감소한다. | 호스트 런치 카운터 및 지연 실측 테스트 |
| N10-A3 | compute-sanitizer --tool memcheck/racecheck/synccheck에서 오류 0건이며, 그래프 내부 조건부 루프가 max_inner_epochs 내 반드시 종료한다. | 새니타이저 및 강제 비수렴 종료 테스트 |
| N10-A4 | 그래프 캡처 불가 조건(불투명 CPU 콜백·신규 차원)에서 비그래프 스트림 또는 CPU 경로로 투명 폴백한다. | 캡처 불가 부정 테스트 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `gpu_runtime` | LibTorch ATen 연산 중 일부가 그래프 캡처 중 호스트 동기화를 유발해 캡처가 실패한다. | 캡처 호환 순수 디바이스 연산과 커스텀 커널로 대체하고 캡처 실패 시 비그래프 스트림 폴백을 보장한다. |
| `gpu_runtime` | CUDA 13.5 조건부 Graph 노드가 특정 드라이버/컨텍스트에서 미지원 오류를 반환한다. | 정적 스트림 캡처(at::cuda::CUDAGraph) 다중 레인 그래프로 자동 강등한다. |
| `implementation` | 고정 포인터 슬랩 외부 메모리를 참조해 stale pointer 오류가 발생한다. | DeviceArena 슬랩 주소 버전을 그래프 캐시 키에 결합해 변경 시 즉시 재캡처/무효화한다. |
| `numerical` | 에폭 내부에서 위상/분기 이벤트가 발생해 CPU 감사기가 필요하다. | 디바이스 레인 FSM이 즉시 에폭을 탈출(break)하여 CPU 분기 감사 및 결정론적 폴백으로 제어권을 반환한다. |

**Fallback:** 조건부 그래프 미지원·캡처 실패·CPU 분기 감사 요청 시 즉시 N04–N09 비동기 CUDA 스트림 또는 CPU 경로로 폴백한다.

### 유한 자원·종료 규약

```json
{
  "graph_cache_entries_max": 8,
  "max_inner_epochs_per_launch": 16,
  "test_wall_seconds_max": 120,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N10
- `required_artifacts`: REPORT_KO.md, NODE_CLOSEOUT.json, GRAPH_LATENCY_PROFILE.json
- `next_port_consumers`: M10-N11

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** 투기 에폭 유한 상태 기계(DIRECT/BLOCK_KRYLOV/EESS/HOMOTOPY/WINDOW/CERTIFY/UPDATE)의 무교착 및 유계 종료성을 증명한다. 산출: `GRAPH_FSM_THEORY.md`
- [ ] **R2.** LibTorch at::cuda::graph_pool_handle()과 DeviceArena 고정 슬랩 주소 불변식을 정식화한다. 산출: `GRAPH_POOL_CONTRACT.md`
- [ ] **R3.** CUDA 13.5 조건부 WHILE/SWITCH 그래프 대 정적 스트림 캡처 폴백의 제어 흐름 동등성을 검증한다. 산출: `CONDITIONAL_GRAPH_DESIGN.md`
- [ ] **R4.** 그래프 캡처/인스턴스화 상각 비용과 비그래프 스트림 대비 교차 에폭 수를 유도한다. 산출: `GRAPH_AMORTIZATION_MODEL.md`
- [ ] **R5.** CPU 감사 요청(분기 이벤트·폴백 트리거) 시 조건부 루프 즉시 탈출 조건을 정의한다. 산출: `CPU_AUDIT_BREAKOUT.md`
- [ ] **R6.** stale pointer·캡처 중 동기화·강제 비수렴 루프에 대한 부정 반례를 구성한다. 산출: `N10_COUNTEREXAMPLES.json`
- [ ] **R7.** 단일 호스트 런치 내부의 FP64 인증 및 트랜잭션 롤백 순서를 검증한다. 산출: `GRAPH_TRANSACTION_ORDER.md`
- [ ] **R8.** 그래프 캐시(최대 8개 LRU) 무효화 키(차원·후보수·NVRTC 해시·Arena 세대)를 확정한다. 산출: `GRAPH_CACHE_SPEC.json`
- [ ] **R9.** N11(전체 상호작용·자격 캠페인)이 소비할 통합 에폭 런타임 포트를 고정한다. 산출: `PORT_HANDOFF_N10.json`
- [ ] **R10.** 이론 검증을 동결하고 코딩 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** N04/N07/N08/N09 포트를 확인하고 그래프 대 스트림 FP64 동치 및 강제 종료 RED 테스트를 작성한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** 기존 cuda/conditional_graph.cu를 전체 투기 에폭 조건부 그래프로 매핑한다. 산출: `SOURCE_MAP_N10.json`
- [ ] **C3.** Robertson, Van der Pol, Brusselator-1D, 접힘 분기 에폭 픽스처를 고정한다. 산출: `FIXTURES_N10.json`
- [ ] **C4.** 캐시<=8, 내부 루프<=16, 120s 캡 및 compute-sanitizer 절차를 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C5.** speculative_epoch_graph.cu 및 graph_epoch_manager.cpp를 구현한다. 산출: `cuda/speculative_epoch_graph.cu`
- [ ] **C6.** test_conditional_graph_epoch.cu를 빌드·실행해 FP64 동치 및 런치 횟수 감소를 검증한다. 산출: `ctest_cuda_n10.log`
- [ ] **C7.** compute-sanitizer(memcheck, racecheck, synccheck) 오류 0건 및 캡처 폴백을 확인한다. 산출: `sanitizer_n10.log`
- [ ] **C8.** 인스턴스화 비용 포함 다중 스텝 에폭 지연 프로파일을 측정 기록한다. 산출: `graph_profile_n10.json`
- [ ] **C9.** 단일 독립 CUDA/LibTorch 리뷰 후 지적 결함만 수정·재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N10 출력 포트를 EXECUTION_STATE.json에 기록하고 종결한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C6`. 기대 판정: 조건부 CUDA Graph FP64 동치 및 런치 절감 통과

```bash
ctest --test-dir build-cuda-verify -R conditional_graph_epoch --output-on-failure
```

단계: `post_C7`. 기대 판정: compute-sanitizer memcheck/racecheck/synccheck 오류 0건

```bash
compute-sanitizer --tool synccheck ./build-cuda-verify/weaveode_conditional_graph_epoch_test
```

---

## M10-N11 — 다인자 상호작용 절제(B,W,E,T,H,M,G,A) 및 G0-MOSAIC 공정 벤치마크 자격 검증

**목표:** SCIENTIFIC_CONTRACT.md 필수 다인자 상호작용 절제(B, B+T+E, B+T+H, B+E+H, B+W+M, B+G+E+T+H, B+G+E+T+H+M+W, A)와 외부 생산급 솔버(SUNDIALS CVODE, SciPy/Hairer RADAU5/DOP853, Diffsol, VigilODE) 대비 동일 달성 오차(1e-4/1e-6/1e-8, 15 AB/BA 블록) 공정 자격 캠페인을 실행해 v1.0 기본 활성 정책을 과학적으로 확정한다. VALIDATION_PROTOCOL.md §4의 사전 지정 단일 IVP 12개 셀에서 첫 실행 순가속을 판정한다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N11`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N11/`.

### 선행 입력과 의존성

- M10-N10 출력 포트: cuda_graph_epoch_runtime
- 판정 합류 노드: M10-N05(윈도우), M10-N07(호모토피), M10-N08(Block-Krylov), M10-N09(온라인 학습/FP64 게이트)
- docs/ssot/mosaic-v1.0-prod-20261214/VALIDATION_PROTOCOL.md, src/weaveode/interaction.py

| producer | port | 진입 조건 |
|---|---|---|
| M10-N10 | `cuda_graph_epoch_runtime` | 통합 조건부 CUDA Graph 에폭 및 스트림 패리티 완료 |

**판정만 합류하는 노드(`decision_dependencies`):** M10-N05, M10-N07, M10-N08, M10-N09. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `interaction_ablation_ledger` | 모듈 B,W,E,T,H,M,G,A 팩토리얼 상호작용 로그-비용 및 전체 비용 분해 원장 |
| `g0_mosaic_qualification_report` | 첫 단일 IVP 12개 셀의 CPU 단독 대 협업 판정, 별도 warm·외부 솔버 대조 및 G0-MOSAIC 자격 보고서 |

### 가정·적용 범위

- 모든 비교는 동일 원-공간 전역 오차(max(E+d)/min(E-d) <= 1.25)에서 수행하며 cold(JIT/초기화 포함)와 warm을 분리 보고한다.
- 불리한 결과·미매칭·실패·자원소진 행은 절대 삭제하지 않고 원시 JSON과 FAILURE_LOG.md에 보존한다.
- 동일 물리 호스트(Ryzen 5900X + RTX 3070)에서 측정한 타이밍 권위(diagnostic_only 또는 dedicated_host)를 정직하게 라벨링한다.

### 범위 밖 목표

- 목표 미달 시 G0-MOSAIC 임계값 하향 또는 문제 선별(cherry-picking)
- 확인(confirmation) 코호트 결과를 보고 하이퍼파라미터 재조정(holdout 누수 금지)
- 새 솔버 알고리즘 발명 또는 자동 노드 증설

### 현재 소스 접점

- src/weaveode/interaction.py
- benchmarks/run_preproduct_benchmark.py
- benchmarks/run_integrated_benchmark.py
- harness/FAILURE_LOG.md

### 신규 파일 위치 — proposed

- benchmarks/run_v10_interaction_ablation.py
- benchmarks/run_v10_cross_solver_campaign.py
- research/mosaic_v10/N11/INTERACTION_LEDGER.json
- research/mosaic_v10/N11/QUALIFICATION_REPORT_KO.md

### 인터페이스·계산식 — proposed

- InteractionAblationRunner: B, B+T+E, B+T+H, B+E+H, B+W+M, B+G+E+T+H, B+G+E+T+H+M+W, B+A+G+... 조합 자동 계측.
- PairedABBABenchmark: cold는 워밍업 없이 새 프로세스, warm은 워밍업 3회 후 각각 15 AB/BA 쌍과 부트스트랩 10,000회(seed=20261214).
- G0MosaicEvaluator: 기존 수치·무할당·오라우팅 게이트와 cold_single_ivp 요건의 논리곱. warm·외부 비교·강건성은 별도 보고한다.

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N11-A1 | 필수 다인자 상호작용 조합 전수가 동일 원-공간 전역 오차에서 계측되고 pairwise_log_cost_interaction과 전체 오버헤드 분해가 기록된다. | INTERACTION_LEDGER.json 및 원시 로그 SHA-256 감사 |
| N11-A2 | 외부 솔버(CVODE/RADAU5/Diffsol/VigilODE 중 가용 비교군) 대비 1e-4/1e-6/1e-8 엄격 매칭 쌍 15 AB/BA 블록 결과가 cold/warm 분리 산출된다. | 교차 솔버 원시 JSON 및 부트스트랩 CI 검증 |
| N11-A3 | 전체 캠페인에서 허위 수락 0건, 소차원 비강성 퇴행 없음, 고속 진동 오라우팅 0건이 확인된다. | 전수 계약 감사 스크립트 통과 |
| N11-A4 | 불리한 결과·미매칭 케이스가 누락 없이 보존되고, 상호작용 증거에 기반한 v1.0 기본 활성/opt-in 모듈 정책이 확정된다. | 독립 리뷰 및 FAILURE_LOG 동기화 확인 |
| N11-A5 | cold_single_ivp 필수 12개 셀 모두 엄격 매칭, 전체 기하평균 속도비 95% 신뢰구간 하한 > 1, 세 문제군 각각 기하평균 >= 1. | 독립 프로세스, 초기화·JIT 포함 15쌍씩, 블록 부트스트랩 10,000회. 누락·미매칭·시간 초과는 정식 출시 불가. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | 특정 문제에서 엄격 매칭 오차 비(<= 1.25)를 달성하지 못한다. | 미매칭 행과 원자료를 보존한다. 주 평가 셀이면 G0 미달로 판정하고 남은 부분집합을 전체 속도비로 사용하지 않는다. |
| `environment` | 일부 외부 비교 솔버 바이너리(예: Diffsol/CVODE)가 호스트에 미설치되어 있다. | 가용 비교군(SciPy Radau/DOP853/BDF, VigilODE 등)을 실실행하고 미설치 팔은 Unavailable로 명시한다. |
| `numerical` | 특정 모듈(예: EESS/온라인)이 모든 상호작용 조합에서도 순비용을 악화시킨다. | 사전 제거 대신 상호작용 원장에 부정 결과를 기록하고 기본값에서 opt-in으로 격하한다. |
| `gpu_runtime` | 장시간 캠페인 중 GPU 열 스로틀링 또는 타이밍 편차가 발생한다. | 교대 AB/BA 블록과 부트스트랩 95% 신뢰구간 및 클럭/온도 메타데이터를 함께 보고한다. |

**Fallback:** G0-MOSAIC 전체 우위 기준이 일부 코호트에서 미달이면 임계값을 낮추지 않고 정직한 범위 한정(qualified_limited) 판정을 N12로 전달한다.

### 유한 자원·종료 규약

```json
{
  "campaign_total_wall_seconds_max": 7200,
  "per_solver_run_wall_seconds_max": 120,
  "per_run_memory_gib_max": 8,
  "per_run_attempts_max": 100000,
  "bootstrap_samples": 10000,
  "seed": 20261214,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N11
- `required_artifacts`: QUALIFICATION_REPORT_KO.md, INTERACTION_LEDGER.json, NODE_CLOSEOUT.json
- `next_port_consumers`: M10-N12

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** 모듈 B,W,E,T,H,M,G,A의 팩토리얼 상호작용 실험 설계 및 로그-비용 상호작용 지표 해석 규칙을 고정한다. 산출: `ABLATION_DESIGN.md`
- [ ] **R2.** 동일 달성 오차 매칭 조건(E+d<=tau, d<=tau/100, max(E+d)/min(E-d)<=1.25) 및 참조해 검증 규약을 확정한다. 산출: `MATCHED_ERROR_SPEC.md`
- [ ] **R3.** cold_single_ivp의 4개 문제·차원 조합과 정확도 3개를 확인용으로 잠근다. 교정용 입력·튜닝 이력과 분리하고 확인 결과를 재튜닝에 사용하지 않는다. 산출: `COHORT_SPLIT.json`
- [ ] **R4.** cold(JIT+초기화 포함) 대 warm 및 plain timing 대 계측 실행 분리 규약을 고정한다. 산출: `TIMING_PROTOCOL.md`
- [ ] **R5.** 셀별 15개 AB/BA 쌍의 로그 시간비와 동일 가중 기하평균을 계산한다. 셀 안에서 쌍 단위 복원추출 10,000회로 95% 구간을 계산한다. 산출: `STATS_PROTOCOL.md`
- [ ] **R6.** G0-MOSAIC 통과 / qualified_limited / refuted_within_scope 판정 결정 트리를 고정한다. 산출: `G0_DECISION_TREE.md`
- [ ] **R7.** 부정 결과 보존 및 약한 단독 모듈의 상호작용 기반 기본값/opt-in 승강 규칙을 정의한다. 산출: `MODULE_PRUNING_POLICY.md`
- [ ] **R8.** 외부 비교 솔버(CVODE, RADAU5, DOP853, Diffsol, VigilODE) 가용성 및 동일 조건 대조 계약을 정리한다. 산출: `EXTERNAL_COMPARATORS.json`
- [ ] **R9.** N12(지원표·출시 판정)가 소비할 원장 및 자격 보고서 스키마를 고정한다. 산출: `PORT_HANDOFF_N11.json`
- [ ] **R10.** 실험 프로토콜을 동결하고 코딩·실측 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** N10 포트 및 N05/N07/N08/N09 결정을 확인하고 참조해(rtol=1e-12) 배터리를 생성·해시 고정한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** benchmarks/run_v10_interaction_ablation.py 및 run_v10_cross_solver_campaign.py를 작성한다. 산출: `benchmarks/run_v10_interaction_ablation.py`
- [ ] **C3.** 호스트 툴체인·GPU 클럭·외부 비교 솔버 버전과 리소스 캡을 RUN.json에 고정한다. 산출: `RUN.json`
- [ ] **C4.** 훈련/교정 코호트에서 오차-전용 허용오차 교정을 수행하고 파라미터를 동결한다. 산출: `CALIBRATION_FREEZE.json`
- [ ] **C5.** 필수 상호작용 조합(B ~ B+G+E+T+H+M+W, A) 팩토리얼 실험을 실행하고 원시 로그를 저장한다. 산출: `INTERACTION_LEDGER.json`
- [ ] **C6.** 주 평가 CPU 단독과 협업 첫 실행을 독립 프로세스로 대조한다. warm과 외부 솔버 비교도 별도 실행하고 미완주 행까지 남긴다. 산출: `CROSS_SOLVER_RAW.json`
- [ ] **C7.** 필수 180쌍 완전성, 신뢰구간·문제군 경계값, warm 대체 금지, 허위 수락·할당·오라우팅 0건 및 부정 결과 보존을 감사한다. 산출: `AUDIT_N11.json`
- [ ] **C8.** 교정에서 동결한 기본·선택 정책의 상호작용을 판정하고 FAILURE_LOG를 갱신한다. 결과를 보고 정책을 변경하면 해당 변경판의 자격을 주장하지 않는다. 산출: `DEFAULT_POLICY_V1.json`
- [ ] **C9.** 단일 독립 벤치마크·통계·공정성 리뷰를 수행하고 지적 결함만 수정·재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** N11 출력 포트 2종을 EXECUTION_STATE.json에 기록하고 N12 종결 게이트로 인계한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C5`. 기대 판정: 팩토리얼 상호작용 원장 생성 및 스키마 유효

```bash
.venv/bin/python benchmarks/run_v10_interaction_ablation.py --out research/mosaic_v10/N11/INTERACTION_LEDGER.json
```

단계: `post_C6`. 기대 판정: AB/BA 교차 솔버 자격 보고서 생성 및 감사 통과

```bash
.venv/bin/python benchmarks/run_v10_cross_solver_campaign.py --out research/mosaic_v10/N11/CROSS_SOLVER_RAW.json
```

---

## M10-N12 — Production Release v1.0.0 패키징, 안정 ABI/Wheel 고정, 지원 매트릭스 및 종결 게이트

**목표:** 유한 DAG의 유일 싱크 노드로서 안정 C ABI v2·LibTorch 동적 링크 기반 프로덕션 Wheel/네이티브 빌드(CPU-only 우아한 폴백 + CUDA 12/13), ASan/UBSan/compute-sanitizer 전수 감사, 명시적 SUPPORT_MATRIX.json(ODE 주력 / 정칙 질량 실험적 / DAE 연구 전용)을 완결하고 최종 PRODUCTION_RELEASE 또는 SCOPED_RC/HOLD 판정과 함께 next_node=null로 DAG를 종결한다.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10-N12`. 이 문서는 `tools/render_mosaic_v10_plan.py`로 자동 생성된 뷰다. **실행 기록 경로(제안):** `research/mosaic_v10/N12/`.

### 선행 입력과 의존성

- M10-N11 출력 포트: interaction_ablation_ledger, g0_mosaic_qualification_report
- M10-N01~M10-N10 전 노드 종료 판정 및 근거 위치
- 패키징 기준선: setup.py, CMakeLists.txt, scripts/package_bootstrap.sh, scripts/verify_preproduct.sh

| producer | port | 진입 조건 |
|---|---|---|
| M10-N11 | `interaction_ablation_ledger` | 팩토리얼 상호작용 원장 감사 완료 |
| M10-N11 | `g0_mosaic_qualification_report` | G0-MOSAIC 자격 보고서 및 부정 결과 보존 완료 |

**판정만 합류하는 노드(`decision_dependencies`):** M10-N01, M10-N02, M10-N03, M10-N04, M10-N05, M10-N06, M10-N07, M10-N08, M10-N09, M10-N10. 선택적 모듈의 성공을 강요하지 않는다.

### 출력 계약

| port | 의미 |
|---|---|
| `support_matrix_v1` | 기능·범위·정밀도·하드웨어별 지원/실험/연구전용/보류 명시 매트릭스(SUPPORT_MATRIX.json) |
| `release_package_v1` | 클린 워크트리 재현 Wheel/소스 아카이브/Git 번들 및 SHA-256 무결성 영수증 |
| `dag_closeout_v1` | 최종 출시 판정(PRODUCTION_RELEASE 또는 SCOPED_RC/HOLD) 및 next_node=null 유한 DAG 종결 기록 |

### 가정·적용 범위

- LibTorch-First 정책에 따라 Python Wheel은 torch>=2.2의 번들 libtorch_*.so에 동적 링크하며 독립 C/C++ 빌드는 find_package(Torch)를 지원한다.
- ODE가 주력, 정칙 질량행렬이 실험적, DAE가 연구 전용이라는 범위 경계는 N12에서도 절대 암묵적으로 확대하지 않는다.
- N12 완료 후 자동 차기 버전(v1.1)이나 새 DAG 노드를 생성하지 않는다(automatic_next_versions = 0).

### 범위 밖 목표

- 사용자 명시 승인 없는 공식 공개 PyPI/GitHub Release 태그 강제 발행
- 미검증 GPU 속도 또는 DAE 생산 지원 주장 추가
- N11 미충족 기준을 숨기기 위한 사후 임계값 변경

### 현재 소스 접점

- setup.py
- CMakeLists.txt
- VERSION
- CHANGELOG.md
- scripts/package_bootstrap.sh
- scripts/verify_preproduct.sh

### 신규 파일 위치 — proposed

- pyproject.toml
- scripts/package_release_v1.sh
- research/mosaic_v10/N12/SUPPORT_MATRIX.json
- research/mosaic_v10/N12/DAG_CLOSEOUT.json
- research/mosaic_v10/N12/RELEASE_REPORT_KO.md

### 인터페이스·계산식 — proposed

- 안정 C ABI v2(include/mosaic_ode/c_api.h) + weaveode v1 호환 심볼 테이블 동결.
- pyproject.toml + CMakeLists.txt: CPU-only 폴백 빌드 및 CUDA 12/13 + LibTorch 빌드 동시 지원.
- SUPPORT_MATRIX.json: 각 기능의 scientific_status, runtime_scope, known_limits, evidence_refs 명시.

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| N12-A1 | ASan/UBSan(CPU) 및 compute-sanitizer(CUDA/LibTorch) 전체 회귀에서 오류 0건이며 핫루프 힙/디바이스 할당 0회가 재확인된다. | 전체 새니타이저 및 검증 스크립트 실행 |
| N12-A2 | 클린 워크트리에서 Wheel 빌드, 격리 가상환경 설치, 스모크 실행, 오프라인 소스 ZIP/Git 번들 SHA-256 무결성이 100% 통과한다. | 클린 환경 설치 및 아카이브/번들 verify 테스트 |
| N12-A3 | SUPPORT_MATRIX.json이 N01–N11 전 노드 증거와 1:1 연결되며 미검증/보류/DAE 연구전용 경계를 누락 없이 명시한다. | 주장-근거 추적성 감사 |
| N12-A4 | EXECUTION_STATE.json이 dag_status=DAG_CLOSED, next_node=null, ready_nodes=[]로 닫히며 자동 후속 노드가 0개다. | DAG 종결 검증 및 원격 push readback |
| N12-A5 | N11 cold_single_ivp 및 전체 과학·패키징 기준을 모두 통과해야 PRODUCTION_RELEASE가 가능하다. | 원시 시간 쌍에서 게이트 재계산. 미매칭, 하한 1, 개별 문제군 퇴행, warm 단독 우위로는 정식 출시 차단 |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `environment` | Wheel이 호스트 절대 경로 RPATH를 포함해 격리 환경에서 libtorch 링크가 실패한다. | 상대 $ORIGIN 및 torch/lib 런타임 로더 경로로 교정하고 클린 venv에서 재검증한다. |
| `implementation` | 클린 워크트리 검사에서 추적되지 않은 생성물이나 더티 상태가 감지된다. | package_release_v1.sh가 더티 상태를 거부하고 커밋된 클린 트리에서만 아카이브를 생성한다. |
| `numerical` | N11에서 G0-MOSAIC 일부 코호트가 미달 판정을 받았다. | 허위 PRODUCTION_RELEASE 대신 정직한 SCOPED_RC 또는 HOLD 판정으로 DAG를 종결한다. |
| `input_dependency` | N01–N10 중 미완료/차단된 결정 의존성이 존재한다. | 미완료 포트를 SUPPORT_MATRIX.json의 Excluded/Unavailable에 명시하고 해당 기능을 비활성화한다. |

**Fallback:** G0-MOSAIC 기준 미충족 시 v1.0.0 정식 출시 대신 SCOPED_RC / HOLD 및 재현 아카이브 보존으로 안전 종결한다.

### 유한 자원·종료 규약

```json
{
  "packaging_and_audit_wall_seconds_max": 1800,
  "independent_review_passes_max": 1,
  "automatic_next_nodes": 0,
  "unchanged_diagnostic_retries_max": 1
}
```

- `record_dir`: research/mosaic_v10/N12
- `required_artifacts`: RELEASE_REPORT_KO.md, SUPPORT_MATRIX.json, DAG_CLOSEOUT.json
- `next_port_consumers`: NONE (terminal sink; next_node=null)

### 이론 R1–R10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **R1.** N01–N11 전체 증거의 주장-근거 매핑 및 과장 주장(overclaiming) 금지 감사 기준을 고정한다. 산출: `CLAIM_EVIDENCE_AUDIT.md`
- [ ] **R2.** ODE 주력, 정칙 질량행렬 실험적, DAE 연구 전용의 3-티어 지원 경계와 비-주장 목록을 확정한다. 산출: `SUPPORT_SCOPE_CONTRACT.md`
- [ ] **R3.** C ABI v2 심볼 안정성·버전 호환성·weaveode v1 감가상각(deprecation) 정책을 정식화한다. 산출: `ABI_STABILITY_POLICY.md`
- [ ] **R4.** LibTorch 동적 링크(torch>=2.2) 및 CPU-only 폴백 배포 매트릭스를 확정한다. 산출: `DISTRIBUTION_MATRIX.md`
- [ ] **R5.** 허위 수락·검증 누락·복원 실패는 HOLD, 안전성 입증 후 성능 미달은 SCOPED_RC, 전수 통과는 PRODUCTION_RELEASE로 판정한다. 산출: `RELEASE_DECISION_TREE.md`
- [ ] **R6.** 오래된/변조된 아카이브 및 더티 워크트리 패키징을 차단하는 부정 픽스처 사양을 정의한다. 산출: `PACKAGING_NEGATIVE_SPEC.json`
- [ ] **R7.** ASan/UBSan/compute-sanitizer 및 재현성 시드 감사 체크리스트를 고정한다. 산출: `SANITIZER_AUDIT_SPEC.md`
- [ ] **R8.** 원래 V0 부정 결과와 N11 열세 케이스의 영구 보존 및 CHANGELOG 기재 규칙을 확인한다. 산출: `HONEST_DISCLOSURE_CHECK.md`
- [ ] **R9.** EXECUTION_STATE.json 및 SSOT.json의 유한 DAG 종결(next_node=null, automatic_next_versions=0) 상태를 확정한다. 산출: `CLOSEOUT_SCHEMA.json`
- [ ] **R10.** 최종 판정 계약과 출시 문서를 동결하고 패키징 실행 단계로 인계한다. 산출: `NODE_CLOSEOUT.json: theory_freeze`

### 코딩 C1–C10 소연구 스케치

각 항목은 향후 수행할 유한 과업이며 현재 완료 체크가 아니다.

- [ ] **C1.** N11 출력 포트와 N01–N10 전체 CLOSEOUT 기록의 존재·무결성을 확인한다. 산출: `EXECUTION_INPUTS.json`
- [ ] **C2.** pyproject.toml, setup.py, CMakeLists.txt, scripts/package_release_v1.sh를 LibTorch-First v1.0 계약으로 정리한다. 산출: `scripts/package_release_v1.sh`
- [ ] **C3.** ASan/UBSan CPU 빌드 및 compute-sanitizer CUDA/LibTorch 전수 회귀를 실행한다. 산출: `sanitizer_release_v1.log`
- [ ] **C4.** CPU-only 빌드 및 CUDA+NVRTC+LibTorch 빌드의 양쪽 전체 테스트 통과를 검증한다. 산출: `dual_build_v1.log`
- [ ] **C5.** 격리 클린 venv에서 Wheel 빌드·설치·import·스모크 테스트를 실행한다. 산출: `wheel_smoke_v1.log`
- [ ] **C6.** 클린 워크트리에서 소스 ZIP, Git 번들, SHA-256 매니페스트를 생성하고 git bundle verify 및 변조 부정 픽스처를 검증한다. 산출: `bundle_verify_v1.log`
- [ ] **C7.** SUPPORT_MATRIX.json 및 RELEASE_REPORT_KO.md를 작성하고 모든 증거 해시와 커밋을 연결한다. 산출: `SUPPORT_MATRIX.json`
- [ ] **C8.** DAG_CLOSEOUT.json을 작성하고 EXECUTION_STATE.json과 SSOT.json을 DAG_CLOSED / next_node=null로 갱신한다. 산출: `DAG_CLOSEOUT.json`
- [ ] **C9.** 단일 독립 출시 감사를 수행하고 지적된 패키징/문서 결함만 수정·재검증한다. 산출: `C9_REVIEW.md`
- [ ] **C10.** 최종 커밋·원격 push 및 원격 readback을 확인하고 유한 DAG를 공식 종결한다. 산출: `NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `post_C4`. 기대 판정: 전체 회귀 + CUDA/NVRTC/LibTorch + SSOT 검증 통과

```bash
./scripts/verify_preproduct.sh
```

단계: `post_C6`. 기대 판정: 클린 아카이브·번들·SHA-256 무결성 검증 통과

```bash
./scripts/package_release_v1.sh
```
