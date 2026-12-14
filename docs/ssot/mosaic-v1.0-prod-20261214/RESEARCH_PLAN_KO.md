# MOSAIC-ODE v1.0 연구계획서 — Polyalgorithmic CPU–GPU Cowork와 LibTorch·Custom CUDA 통합 솔버

문서 버전 **1.0.0**, 기준일 **2026-12-14 Asia/Seoul**, 활성 계획 ID **`MOSAIC-V10-PROD-20261214`**.
기준선 커밋: `a799934c32cdb08d37eb2e335e98ce23f243b73e` (`0.2.0a0` integrated pre-product bootstrap).
검증 워크스테이션: `AMD Ryzen 9 5900X` (12C/24T) + `NVIDIA GeForce RTX 3070` (`sm_86`, 8 GiB) + `CUDA 13.5` (`nvcc` V13.5.79, `NVRTC`) + `LibTorch 2.15.0+cu132`.

---

## 1. 동기·직관 및 목적

### 1.1 기존 ODE 솔버의 병목과 실패 양상
초기값 문제 $\dot{y} = f(t, y; \theta), \; y(t_0) = y_0 \in \mathbb{R}^n$의 프로덕션 수치 적분에서 기존 접근들은 다음 한계를 반복한다.

1. **단일-알고리즘 및 순차 CPU 솔버의 병목:**
   - 강성 한계주기(`oregonator`)에서 다단계 BDF 계열(`Netlib DVODE`)이 `ISTATE -1` 스텝 언더플로로 실패하거나 거친 허용오차(`CVODE_BDF`)에서 불안정 붕괴를 보인다(`VigilODE` 교차 벤치마크 실측).
   - 강성 전환과 고주파 진동을 구분하지 못한 단순 작업량 기반 전환은 `VigilODE` 초기 스위처에서 고속 진동 문제에 대해 `JVP` 암시적 경로로 오라우팅되어 최대 **32배 속도 저하**를 일으켰다.
   - 암시적 단계의 $O(n^3)$ 밀집 LU 분해, 순차 `GMRES`의 반복 `JVP`·직교화 내적, 접힘 분기($H_x$ 특이) 및 특이 끝점에서의 국소 Newton 정체는 CPU 코어 수 증가만으로 해소되지 않는다.
2. **SciML 및 단순 외부-배치 GPU 솔버의 실패:**
   - 스칼라 손실이나 ML 신뢰도로 스텝을 수락하면 이산 원 방정식 잔차와 보존량·분기 연속성이 훼손된다.
   - 사전학습(pretrained) 가중치에 의존하면 신규 IVP에서 일반화가 붕괴한다.
   - GPU를 외부 다중-IVP 배치에만 사용하면 **단일 IVP**에서는 커널 런치(~5–10 $\mu\text{s}$), 호스트-디바이스 메모리 핑퐁, Python 콜백 오버헤드 때문에 CPU 직접 풀이보다 훨씬 느려진다(`FAILURE_LOG.md`의 Integrated V0 스칼라 `y' = y^2` 부정 결과).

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

## 2. `VigilODE` 참조 Polyalgorithmic 수학 자산 이식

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
   를 적용하여 $\|D\| \le \eta < 1$ 구간에서 $O(\log(1/\varepsilon))$ 수축 전처리로 $O(n^3)$ 분해와 긴 Krylov 직교화를 절감한다.
4. **FRG 이동 WRMS 스케일 오염 가드 (`VigilODE` v0.3 N03–N04):**
   $$
   s_j = \mathrm{atol}_j + \mathrm{rtol}\max(|y_{0,j}|, |y_{1,j}|), \qquad \kappa_s = \max_j \frac{|s_{*,j} - \widehat{s}_j|}{\widehat{s}_j} < 1, \qquad B_{\mathrm{guard}} = \frac{\rho + \kappa_s \widehat{\epsilon}}{1 - \kappa_s}
   $$
   로 엔드포인트 이동에 따른 가드 판정 오염을 봉쇄한다.

---

## 3. 비대칭 3-스트림 CPU–GPU Cowork 병목 돌파 모델

`VigilODE`의 고정소수점($2^{16}$) `WorkModel v2` 차원 다항식 $P(n) = a_0 + a_1 n + a_2 n^2 + a_3 n^3$ (`Ir` 단위)을 GPU 지연·전송·상각 JIT 모델로 확장한 **`WorkModel-Cowork`** 교차 조건:
$$
T_{\mathrm{CPU}}(n, C_f, m) \;>\; T_{\mathrm{GPU}}(n, K, W, C_f) + T_{\mathrm{launch}} + T_{\mathrm{H2D/D2H}} + T_{\mathrm{sync}} + T_{\mathrm{JIT\_amort}}
$$

- **소규모 $n$·저비용 RHS 기권(Abstention):** 위 교차 부등식이 신뢰 구간 전체에서 성립하지 않으면(`Track A1–A3` interval-dominance abstention) GPU를 기권하고 CPU 무할당 패스트레인이 지연 0으로 전진한다.
- **무정지 섀도우 프로빙 (`spec_stream`):** CPU가 확정 세션을 전진시키는 동안 GPU `spec_stream`이 비동기로 강성 스펙트럼 비율·감쇠회전 적합 잔차·경쟁 `RouteId` 단기 시험을 수행하여 전환 정지와 진동 오라우팅을 제거한다.
- **인과적 동시 스테이지 전파의 GPU 역전 (`VigilODE` 명제 C2 / 식 C5):**
  CPU에서는 $b \lceil 7/p \rceil C_f + b C_{\mathrm{sync}} < 7 C_f$ 조건이 좁으나, GPU SM($p \gg 7KW$)에서는 7개 인과 스테이지 $\times$ $K$ 후보 $\times$ $W$ 윈도우 슬롯의 비선형 나머지를 단일 `NVRTC` 융합 커널로 병렬 평가해 벽시계 시간 역전을 실현한다.
- **CPU 기호/분기 통제 + GPU 공유 선형화/다중 경로 + 비동기 `learn_stream` 온라인 적응:**
  CPU는 CPR 희소 색칠·기호 LU·분기 차수 감사·결정론적 폴백을 통제하고, GPU는 대량 후보 평가·위상 클러스터링·공유 선형화 Block-GMRES·병렬 의사 호장 호모토피·비동기 LibTorch C++ 온라인 학습을 수행한다.

---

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
  - 중·고차원 강성·진동·분기 타깃 코호트: 전체 오버헤드(NVRTC JIT·H2D/D2H·런치·동기화·LibTorch·온라인 적응·폴백)를 포함해 단일 순차 CPU 기준선 대비 유의미한 벽시계 시간 단축 또는 강건성 우위 입증(미달 시 임계값 하향 없이 정직한 `SCOPED_RC / HOLD` 판정).
