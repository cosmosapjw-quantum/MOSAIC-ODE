# MOSAIC-ODE v1.0 연구계획서 — Polyalgorithmic CPU–GPU Cowork와 LibTorch·Custom CUDA 통합 솔버

문서 버전 **1.0.0**, 기준일 **2026-12-14 Asia/Seoul**, 활성 계획 ID **`MOSAIC-V10-PROD-20261214`**.
기준선 커밋: `a799934c32cdb08d37eb2e335e98ce23f243b73e` (`0.2.0a0` integrated pre-product bootstrap).
계획 보강일 **2026-12-20** · 개발 기준 `e7ae318` · 다음 착수 [M10-N03](../../../research/mosaic_v10/N03/START_KO.md)

검증 워크스테이션: `AMD Ryzen 9 5900X` (12C/24T) + `NVIDIA GeForce RTX 3070` (`sm_86`, 8 GiB) + `CUDA 13.5` (`nvcc` V13.5.79, `NVRTC`) + `LibTorch 2.15.0+cu132`.

---

## 1. 동기·직관 및 목적

### 1.1 기존 ODE 솔버의 병목과 실패 양상
초기값 문제 $\dot{y} = f(t, y; \theta), \; y(t_0) = y_0 \in \mathbb{R}^n$의 프로덕션 수치 적분에서 기존 접근들은 다음 한계를 반복한다.

1. **단일-알고리즘 및 순차 CPU 솔버의 병목:**
   - 강성 한계주기에서는 반복 거절·스텝 축소와 선형계 풀이 비용을 함께 봐야 한다. Oregonator로 완주 여부와 실패 원인을 대조한다.
   - 고주파 진동의 많은 명시적 스텝을 강성의 증거로 간주하면 고비용 암시적 경로를 고를 수 있다. VigilODE의 `crates/vigilode/SWITCHING.md`는 동일 오차 상한에서 JVP 폴백이 DOPRI5보다 약 32배 느렸던 사례를 보고한다. 이 사례를 N04 회귀 입력으로 삼는다. MOSAIC-ODE에서의 비용은 다시 측정한다.
   - 암시적 단계의 $O(n^3)$ 밀집 LU 분해, 순차 `GMRES`의 반복 `JVP`·직교화 내적, 접힘 분기($H_x$ 특이) 및 특이 끝점에서의 국소 Newton 정체는 CPU 코어 수 증가만으로 해소되지 않는다.
2. **SciML 및 단순 외부-배치 GPU 솔버의 실패:**
   - 스칼라 손실이나 ML 신뢰도로 스텝을 수락하면 이산 원 방정식 잔차와 보존량·분기 연속성이 훼손된다.
   - 사전학습 데이터와 분포가 다른 IVP에서도 출발할 수 있도록 첫 제안을 0으로 둔다.
   - 단일 IVP에서는 내부 후보가 충분한 작업을 공유해야 GPU 시작·전송 비용을 회수할 수 있다. [V0 기록](../../../harness/FAILURE_LOG.md)의 쉬운 스칼라 BDF1은 통합 경로의 추상 작업량이 더 컸다. GPU 실행 시간은 N11에서 별도로 측정한다.

### 1.2 `MOSAIC-ODE`의 핵심 직관과 목표
`MOSAIC-ODE`의 목표는 "모든 모듈이 새 알고리즘"이라는 주장이 아니라, **성숙한 고전 다중 알고리즘(Polyalgorithmic Backbone)** 위에 **잔차 우선 다중 범위(`STEP/WINDOW/FULL`)**, **위상 인식 축소 `EESS`**, **다중 레인 호모토피**, **LibTorch C++ 현-IVP 콜드스타트 온라인 학습**, 그리고 **단일-IVP 내부 투기적 CPU–GPU Cowork**를 결합해 실제 상호작용 이득을 창출하는 것이다.

핵심 불변식 3줄 요약:
$$
\boxed{\text{이산 원 방정식 } r_n(u_n; h_n)=0 \;\succ\; \text{스케일된 잔차/국소오차 메트릭} \;\succ\; \text{솔버/최적화기/학습 제안}}
$$
$$
\boxed{\text{위상 클러스터링} \;\longrightarrow\; \text{공유 선형화 그룹} \;\longrightarrow\; \text{블록/다중-RHS Krylov} \;\longrightarrow\; \text{조건부 CUDA Graph 에폭}}
$$
$$
\boxed{\text{FP32/TF32 LibTorch·CUDA 제안/전처리} \;\longrightarrow\; \text{FP32/FP64 후보 보정} \;\longrightarrow\; \text{FP64 원 방정식 잔차 인증}}
$$

---

## 2. VigilODE에서 가져올 구조와 검증 경계

참조 원본은 VigilODE 커밋 `472004029d72fbf2b9d6fd2f0ff73c1b5ec2ea7a`의 Git 객체로 고정한다. 비교 바이너리는 실제 소스와 빌드 옵션을 별도 기록한다. 아래 경로는 VigilODE 루트 기준이다. A1–A3 정책은 연구 후보이며 MOSAIC-ODE의 기본 정책 채택에는 별도 실험이 필요하다.

| 참조 | MOSAIC-ODE에서 사용할 원리 | 독립 검증 |
|---|---|---|
| `crates/vigilode/src/{capabilities,registry,unified/router}.rs` | 실행 가능 경로와 문제 선언을 먼저 검사하고 실제 드라이버만 노출 | N01 사전 질의 콜백 0, N04 미구현 경로 거절 |
| `crates/vigilode/src/{session,switching}.rs` | 확정 상태에서만 전환하고 세션 세대·누적 시도 예산 유지 | 구간 분할·전환·롤백 비교, 늦은 결과 폐기 |
| `crates/vigilode/src/{work_model,routing_a1,routing_a2,routing_a3}.rs` | 정수 작업량과 연구용 비용 구간·기권 규칙을 분리 | N02 정수 일치, N04 시간 보정과 기권 비용 실측 |
| `crates/vigilode/src/lawson.rs` | 선언한 감쇠·회전 흐름과 나머지 RHS 분리 | 회전 연산자 이중 적용 거절, 위상 오차 및 무허가 미분 0 |
| `fixtures/rodas5p_coefficients_snapshot.json`, `crates/rodas5p-integrators/src/frg_guard.rs` | 고정 계수와 이동 스케일 판정 | N02 계수 출처와 N05 순차해 대조, 별도 국소오차 검사 |
| `crates/vigilode-bench/src/{model,pde_models/gray_scott,pde_models/allen_cahn}.rs` | 반응·확산 모델 및 초기값 | N11 경계·격자·RHS 대조 후 시간 측정 |

계수 JSON의 SHA-256은 `211255f6125b648c6955833c3da537d9c031ec78168b2918563c29fa88c8bce6`이다. VigilODE의 `research/adapter_switcher_economy_20261026/ANALYSIS_KO.md`에서 회전 문제의 폐기된 시험 시도는 169회에서 15회로 감소했다. 이 관찰을 바탕으로 N04에서는 채택·거절·폐기 작업을 분리하고 같은 오차에서 전체 비용이 감소하는지 시험한다.

### 2.1 수치 계약

`VigilODE`의 검증된 다중 알고리즘·대수 축약·오차 가드 체계를 C++20/CUDA/LibTorch 코어에 통합한다.

1. **사전 능력 질의 및 명시적 도함수 권한 (`Capabilities` + `DerivativePolicy`):**
   콜백 호출과 워크스페이스 할당 이전에 `Forbidden` / `ProvidedOnly` / `AllowFiniteDifference` + `replay_safe_callbacks` + `max_dense_dimension`을 검사해 허용 가능한 `MosaicRouteId`를 결정한다.
2. **4대 고전·구조적 솔버 군 + 영구 세션 (`PersistentSession`):**
   - **비강성 명시적:** `DOPRI5` / `TSIT5` 무할당 영구 세션(윈도우 경계에서 FSAL·PI 스텝 제어기·워크스페이스 보존 + $C^1$ 보간).
   - **고주파 진동·준선형 지수:** 선언된 감쇠-회전 블록 $A = -dI + \omega R$ ($R^2 = -I, d \ge 0$)의 정확 흐름 $e^{tA} = e^{-dt}\{\cos(\omega t)I + \sin(\omega t)R\}$을 $O(n)$에 적용하는 `LawsonDopri5` 및 Commutator-Free Magnus / Krylov-$\varphi$ (`Pexprb`).
   - **선형 암시적 강성 (`RODAS5P` / Rosenbrock-W):** 공유 직교 기저 $Q \in \mathbb{R}^{n \times m}$ 위의 인과적 축소 단계 방정식(`VigilODE` 명제 C1–C3)
     $$
     B = Q^T J_0 Q, \qquad W_m = I_m - h\gamma B, \qquad W_m z_i = h\gamma Q^T f\!\left(y_n + Q \sum_{j<i} a_{ij} z_j\right) + \gamma \sum_{j<i} c_{ij} z_j
     $$
     와 Dense, Banded, 기호 분석 재사용 희소 LU(`SparseLuSymReuse`), 검증된 주기 확산 분리형 FFT, Matrix-Free(`SharedBasis`/`GCRO-DR`).
   - **다단계·다중범위 암시적:** 가변 차수 `BDF1–BDF5`(Nordsieck) + `WINDOW`($W \in \{2,4,8\}$) 동시 잔차 + 다중 레인 `Homotopy`.
3. **대수적 다항식 몫 resolvent 전처리 (`VigilODE` 명제 C4–C5):**
   저차 근사 관계 $q(B) \approx 0$ ($q(1) \ne 0$)에 대해
   $$
   p(z) = \frac{q(1) - q(z)}{q(1)(1 - z)}, \qquad (I - B) p(B) = I - D, \qquad D = \frac{q(B)}{q(1)}, \qquad x_{k+1} = x_k + p(B) r_k
   $$
   를 적용하여 $\|D\| \le \eta < 1$ 구간에서 $O(\log(1/\varepsilon))$ 수축 전처리로 $O(n^3)$ 분해와 긴 Krylov 직교화를 줄일 수 있는지 측정한다.
4. **FRG 이동 WRMS 스케일 오염 가드 (`VigilODE` v0.3 N03–N04):**
   $$
   s_j = \mathrm{atol}_j + \mathrm{rtol}\max(|y_{0,j}|, |y_{1,j}|), \qquad \kappa_s = \max_j \frac{|s_{*,j} - \widehat{s}_j|}{\widehat{s}_j} < 1, \qquad B_{\mathrm{guard}} = \frac{\rho + \kappa_s \widehat{\epsilon}}{1 - \kappa_s}
   $$
   로 엔드포인트 이동에 따른 가드 판정 오염을 봉쇄한다.

---

## 3. 비대칭 3-스트림 CPU–GPU Cowork 병목 돌파 모델

CPU는 비강성에 DOPRI5·TSIT5, 선언된 진동 구조에 Lawson·Magnus, 강성에 RODAS5P·BDF를 검토한다. 구조·도함수 권한·드라이버 지원을 먼저 확인한다. GPU 사용 여부와 수치 적분기 선택은 각각 결정한다.

1. N02의 정수 작업량을 교정한 시간으로 변환한다. 같은 출력 구간에서 CPU 확정 경로와 협업 경로의 종료 시간 범위를 예측한다. 협업 경로에는 초기화·JIT·전송·큐 대기·실행·동기화·전환·실패 복귀를 넣고 중첩 구간은 한 번만 센다. 첫 IVP는 다음 호출의 캐시 이득을 선반영하지 않는다.
2. 소차원 저비용 문제는 GPU 초기화 전에 기권한다. 재생 가능성이 선언된 경우에만 `spec_stream`에서 최대 16번 대안을 시험한다. 명시적 스텝 수 증가만으로 강성을 판단하지 않는다. 겹치는 비용 구간이나 준비되지 않은 결과는 현 경로 유지로 처리한다.
3. 정상 전환은 대안 비용 상한이 현재 경로 하한의 80% 이하이고, 확정 윈도우 2개 이상 유지 및 전환 후 4개 유예를 만족할 때만 허용한다. 수치 실패 시 마지막 확정 상태에서 즉시 안전 경로로 복귀한다. 폴백에도 남은 시도·시간 예산을 적용한다.
4. N05는 8개 스테이지 중 첫 스테이지 이후의 인과 갱신을 여러 후보와 윈도우 슬롯에 펼친다. 최대 7회 스윕과 순차 대입의 FP64 결과를 대조하고, 늘어난 총 RHS 비용보다 줄어든 대기가 큰지 측정한다.

- **CPU 기호/분기 통제 + GPU 공유 선형화/다중 경로 + 비동기 `learn_stream` 온라인 적응:**
  CPU는 CPR 희소 색칠·기호 LU·분기 차수 감사·결정론적 폴백을 통제하고, GPU는 대량 후보 평가·위상 클러스터링·공유 선형화 Block-GMRES·병렬 의사 호장 호모토피·비동기 LibTorch C++ 온라인 학습을 수행한다.

---

[SUNDIALS의 GPU 실행 모델](https://sundials.readthedocs.io/en/latest/sundials/GPU_link.html)을 참고해 상태 소유자와 전송 경계를 명시한다. [CUDA Graph 조건부 노드](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)의 장치 측 반복은 N10에서 고정 주소와 반복 상한이 검증된 경로에만 적용한다.

## 4. LibTorch-First C++20/CUDA + 7대 Custom CUDA Kernel 설계

프로덕션 핫루프에서 Python GIL만 제거하고 **LibTorch C++20/CUDA**를 최대한 활용하여 7대 커스텀 CUDA 커널과 제로-카피(`data_ptr<T>()`, `torch::from_blob`) 및 동일 `at::cuda::CUDAStream` 위에서 협업한다.

| 구성 요소 | LibTorch C++20/CUDA 역할 | Custom CUDA / NVRTC 커널 역할 |
|---|---|---|
| **1. 아레나 및 융합 잔차 (`M10-N03`)** | `c10::cuda::CUDACachingAllocator` 기반 영구 `at::Tensor` 슬랩 + 3개 `at::cuda::CUDAStream` + Python/DLPack 제로-카피 브리지 | `nvrtc_fused_rhs_residual_wrms_kernel` (SHA-256 PTX 캐시, 레지스터 융합 RHS + 이산 잔차 + 이동 WRMS Warp-Shuffle 감축) |
| **2. 인과 스테이지 및 윈도우 (`M10-N05`)** | $W \in \{2,4,8\}$ 블록 텐서 뷰 및 `at::linalg::solve_triangular` 소규모 블록 해법 | `causal_rosenbrock_stage_sweep_kernel` (8-스테이지 동시 갱신) & `window_block_schwarz_kernel` (블록-야코비/오버랩-슈바르츠 전처리) |
| **3. 축소 위상 및 `EESS` (`M10-N06`)** | `at::linalg::svd` / `qr` 기반 $n \to d_{\mathrm{red}} \in [2,4]$ 지배 분기/소프트 부분공간 투영 | `reduced_topology_h0_h1_kernel` (Warp 병렬 Union-Find `H0`, 비트셋 `GF(2)` `H1`) & `eess_transport_stratified_select_kernel` |
| **4. 다중 레인 호모토피 (`M10-N07`)** | `at::linalg` 특이 부분공간 추정(Lyapunov–Schmidt 축약) 및 배치 상태 관리 | `batched_bordered_pseudo_arclength_kernel` (단순 접힘 $[H_x, H_\lambda; \tau^T, \tau_\lambda]$ 공유 메모리 배치 QR/Schur) |
| **5. 공유 선형화 Block-Krylov (`M10-N08`)** | `at::matmul` / `at::linalg::solve_triangular` (공유 기저 $Qz$, $Q^T r$, Tall-Skinny 블록 내적 및 `SharedBasis`/`GCRO-DR` 재활용) | `shared_lin_multi_jvp_block_gmres_kernel` (기준점 공유 다중-`JVP`, Warp-Shuffle 블록 MGS) & `poly_quotient_horner_kernel` ($p(B)r$) |
| **6. 현-IVP 온라인 학습 + `FP64` 게이트 (`M10-N09`)** | **LibTorch C++ Frontend (`torch::nn::Module`, `torch::optim`, C++ autograd)** `learn_stream` 비동기 `FP32/TF32` 저랭크/차트/예산 학습 + `Tensor::copy_` 트랜잭션 롤백 | `mixed_precision_low_rank_online_kernel` (초저지연 융합 순전파/갱신) + **강제 `FP64` 원 잔차·국소오차·제약 인증 커널** |
| **7. 조건부 CUDA Graph 에폭 (`M10-N10`)** | `at::cuda::CUDAGraph` 및 `at::cuda::graph_pool_handle()`로 LibTorch 연산과 공유 메모리 풀 통합 | CUDA 13.5 조건부 Graph 노드(`cudaGraphConditionalHandle`, `WHILE`/`SWITCH`) 단일 런치 투기 에폭 제어 |

---

## 5. 12-노드 연구 로드맵 및 `G0-MOSAIC` 자격 기준

고정 12개 노드(`M10-N01`–`M10-N12`, 이론 120 + 코딩 120 단계)의 전체 세부 계약은 [DAG.json](DAG.json)과 자동 생성된 [DEVELOPMENT_PLAN_KO.md](DEVELOPMENT_PLAN_KO.md)에 정의한다.

**`G0-MOSAIC` 자격 게이트 (`M10-N11` 평가, `M10-N12` 최종 판정):**
- 고차 레인(`DOPRI5`, `RODAS5P`) 관측 전역 시간 수렴 차수 $\ge 4.8$, `BDF2–5` 각 차수 일치.
- 허위 수락률(원 `FP64` 잔차·제약·분기 위반 수락) 정확히 **`0.0`**.
- 워밍업 후 CPU/GPU 핫루프 동적 메모리 할당 **`0`회**.
- 동일 달성 오차(`1e-4 / 1e-6 / 1e-8`, `max(E+d)/min(E-d) <= 1.25`) 15 AB/BA 교대 블록 기준:
  - 소차원 비강성 구간: CPU 패스트레인 기권으로 퇴행 없음(오버헤드 $\le 5\%$), 고속 진동 오라우팅 `0`건.
  - [첫 단일 IVP 순가속 판정](VALIDATION_PROTOCOL.md#cold-single-ivp)은 필수다. 반응·확산 3종 전체의 95% 신뢰구간 하한이 1을 넘고, 각 문제군 기하평균도 1 이상이어야 한다. 초기화와 JIT를 포함한다. 강건성 개선과 warm 성능은 별도로 보고한다.
