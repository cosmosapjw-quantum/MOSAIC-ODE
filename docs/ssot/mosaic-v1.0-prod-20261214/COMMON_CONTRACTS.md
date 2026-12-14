# MOSAIC-ODE v1.0 공통 계약 및 유한 비증식 실행 규약

이 문서는 `MOSAIC-V10-PROD-20261214`의 고정 12-노드(`M10-N01`–`M10-N12`) 전체에 적용되는 최상위 규범 계약이다. 개별 노드의 범위가 더 좁으면 해당 노드의 계약을 따른다. 사용자 지시와 호스트 권한이 최상위이며, 사용자가 고정한 정확도·물리·도함수 권한 가정은 암묵적으로 변경할 수 없다.

## 1. 단일 정본(SSOT)과 비증식(Non-Proliferation)

1. 루트 [SSOT.json](../../../SSOT.json)은 활성 계획 경로·버전·브랜치·진입 노드를 가리킨다.
2. `docs/ssot/mosaic-v1.0-prod-20261214/DAG.json`은 12개 노드 집합, 포트, 의존성, R1–R10/C1–C10 스케치, 최초 계획 상태(`NOT_RUN`)의 기계 원천이다.
3. `TOPOLOGY_LOCK.json`, `DAG.mmd`, `DEVELOPMENT_PLAN_KO.md`, `nodes/M10-N01.md`–`M10-N12.md`, `PLAN_MANIFEST.json`은 `tools/render_mosaic_v10_plan.py`가 결정론적으로 생성하는 뷰 및 잠금 파일이다. 수동 편집으로 드리프트가 생기면 `--check` 및 `validate_mosaic_v10_plan.py`가 실패한다.
4. 허용 노드 ID 집합은 정확히 **`M10-N01`–`M10-N12` (12개)** 로 잠긴다(`topology_locked = true`, `new_nodes_permitted = false`, `automatic_next_versions = 0`). R/C 하위 단계, 픽스처, 버그 수리, 벤치마크 행, 독립 리뷰는 노드가 아니며 동일 노드 내부의 유한 수리 에피소드(bounded repair episode)로 처리한다.
5. 실행 중 도출된 후속 아이디어는 해당 노드 기록의 `deferred_ideas` 텍스트로만 보존하고 자동 노드 ID·의존성·실행 권한을 부여하지 않는다.
6. 실제 노드 진행·완료 판정·가용 포트는 `DAG.json`을 덮어쓰지 않고 `research/mosaic_v10/EXECUTION_STATE.json`과 `research/mosaic_v10/Nxx/`에 기록한다.

## 2. 잔차 우선·역할 분리·범위 경계 불변식

1. **주력 범위:** ODE 초기값 문제 $\dot{y} = f(t, y; \theta), \; y(t_0) = y_0 \in \mathbb{R}^n$(비강성, 강성, 고주파 진동 포함)가 주력(Mainline)이다. 정칙 질량행렬은 실험적(Experimental), **DAE는 연구 전용(Research-only)** 이며 암묵적 범위 확장을 금지한다.
2. **잔차 우선 위계:**
   $$
   \boxed{\text{이산 원 방정식 } r_n(u_n; h_n) = 0 \;\succ\; \text{스케일된 잔차/국소오차 메트릭} \;\succ\; \text{솔버/최적화기/학습 제안}}
   $$
   `STEP`, `WINDOW`($W \in \{2,4,8\}$), `FULL` 범위는 반드시 동일한 이산 인자 $R_{a:b}(z) = [r_a, \dots, r_{b-1}]^T = 0$를 공유한다.
3. **고정 5-역할 분리:**
   - **위상(`Topology`, $H_0/H_1$/Merge):** 관측기 및 예산 스케줄러(지속 호몰로지는 호모토피 동치를 함의하지 않으며 스텝 수락 불가).
   - **축소 공간 `EESS`:** 비제약 전체 궤적이 아닌 2–4D 분기/소프트 좌표 $\xi = (a, b, \theta_H, m)$ 위 가설 모집단(선언된 잔차 측도/잡음 모형이 없으면 일반화-베이즈/Gibbs 용어 사용).
   - **다중 레인 `Homotopy`:** 정칙, 단순 접힘(의사 호장), 특이 끝점(Lyapunov–Schmidt), 엄격 무도함수(`FUNCTION_ONLY`) 영점 경로 솔버.
   - **차수/엔드게임(`Degree/Endgame`):** 분기 방향성·고립성 감사기.
   - **`FP64` 원 방정식 잔차/오차 게이트:** 원래 스케일 잔차, 독립 국소 이산화 오차, 하드 제약(양수성/보존량), 분기 연속성을 검사하는 유일한 수락 권위.
4. **상호작용 평가 의무:** 단독 모듈의 한계 이득이 작더라도 필수 팩토리얼 상호작용 실험(`B+T+E`, `B+T+H`, `B+E+H`, `B+W+M`, `B+G+E+T+H`, `B+G+E+T+H+M+W` 등)을 동일 원-공간 전역 오차에서 측정하기 전에는 제거하지 않는다.

## 3. `VigilODE` 계승 Polyalgorithmic·표현·가드 규약

1. **0-콜백 사전 능력 질의 및 도함수 권한:**
   - `Capabilities` 질의는 사용자 콜백 호출 및 솔버 워크스페이스 할당 없이 실행 가능한 `MosaicRouteId`와 거부 사유를 반환한다.
   - 도함수 접근 권한은 `Forbidden`(기본, RHS 전용), `ProvidedOnly`(명시 제공 `J`/`JVP` 및 비자율 `df/dt` 또는 `autonomous()`), `AllowFiniteDifference`(FD 호출 전수 과금)로 구분하며, 경쟁적 섀도우 프로빙에는 `replay_safe_callbacks = true`를 요구한다.
   - `EXPLICIT_J`, `MATRIX_FREE_JV`, `FD_J`, `FUNCTION_ONLY`는 별도 텔레메트리로 감사되며, `FUNCTION_ONLY`에서는 모든 도함수/방향도함수 호출이 정확히 0이어야 한다.
2. **스테이지 단위·잔차 부호·이동 WRMS 가드:**
   - 전진 시도는 유한 표현 가능 $h > 0$이다. `K`-스테이지는 상태 단위, RHS는 상태/시간 단위, `U`-스테이지와 `K`-스테이지 간 변환은 명시적 연산자 $k = T_{\mathrm{stage}}(h) u$로 유지하며 추가 $h$ 누락/중복을 금지한다.
   - 투영 잔차와 원 물리 공간 잔차의 부호, main/embedded/dense 출력 행을 분리한다.
   - 엔드포인트 변화에 따른 스케일 변동률 $\kappa_s = \max_j |s_{*,j} - \widehat{s}_j| / \widehat{s}_j < 1$이 있을 때 이동 WRMS 가드 $B_{\mathrm{guard}} = (\rho + \kappa_s \widehat{\epsilon}) / (1 - \kappa_s)$를 적용하며 임계값 겹침(`Overlap`) 시 정밀화 예산 내 재계산 또는 보수적 폴백을 수행한다.
   - 각 결함(`defect_id`)은 유일 소유자를 가지며 이중 집계를 금지한다.

## 4. LibTorch C++20/CUDA + Custom CUDA Kernel + 3-스트림 CPU–GPU Cowork 규약

1. **프로덕션 핫루프 Python GIL 배제 & LibTorch 최대 활용:**
   - 프로덕션 수치 핫루프에 Python 콜백이나 GIL 획득을 허용하지 않는다.
   - **LibTorch C++20/CUDA(`at::Tensor`, `torch::nn::Module`, `at::linalg`, `at::cuda::CUDAStream`, `c10::cuda::CUDACachingAllocator`, `at::cuda::CUDAGraph`)**를 1급 핵심 런타임으로 사용하고, 커스텀 `.cu`/`NVRTC` 커널과 제로-카피 포인터(`tensor.data_ptr<T>()`, `torch::from_blob`) 및 동일 CUDA 스트림으로 협업한다.
2. **비대칭 3-스트림 아키텍처:**
   - `commit_stream`(확정 스텝·`FP64` 인증·CPU-GPU 동기화 경계), `spec_stream`(무정지 섀도우 프로빙·인과 스테이지/윈도우·위상/`EESS`/호모토피/Block-Krylov), `learn_stream`(비동기 `FP32/TF32` LibTorch C++ 현-IVP 온라인 어댑터 갱신 및 롤백).
   - 워밍업 이후 투기 에폭 내 동적 `cudaMalloc`/`cudaFree` 및 CPU 핫루프 힙 할당 0회를 목표로 하며, 실제 계측값을 보고한다.
3. **혼합 정밀도 및 패리티 계약:**
   - `FP32/TF32`는 후보 제안·전처리기·온라인 어댑터에만 허용한다. 최종 수락 판정은 반드시 `FP64` 원 방정식 잔차 커널/CPU 참조를 통과해야 하며, GPU-CPU `FP64` 잔차/WRMS 패리티는 $\le 4\text{ ULP}$(또는 명시적 결합 상계) 이내여야 한다.
   - GPU 속도 주장은 런치, H2D/D2H 전송, NVRTC JIT, LibTorch 텐서 오버헤드, 스트림 동기화, 온라인 적응, 폴백 비용을 **전액 포함**한 실실행 근거 없이는 금지한다.

## 5. 포트·의존성·상태·실패 분류 및 종료 규약

1. 모든 노드의 `outputs[].port`는 전역에서 유일하다.
2. `required_inputs`는 `(node, port, admission)`으로 데이터와 증거 진입 조건을 강제하며, `decision_dependencies`는 선택적 기능의 실패/보류 판정까지 합류시킨다.
3. 실행 상태는 `planned`, `ready`, `running`, `completed`, `blocked` 중 하나이며, 종료 결과(`outcome`)는 `achieved`, `qualified_limited`, `refuted_within_scope`, `inconclusive`, `not_selected`, 또는 `null`이다.
4. 모든 수치 계산은 실행 전 `resource_limits`(차원·후보 수·반복·어템프트·메모리·벽시계 시간)를 고정하며, 한도 초과 시 `ResourceExhausted`와 부분 수락 상태를 반환한다.
5. 동일 실패 입력의 무변경 진단 재시도는 최대 1회, 목적당 독립 리뷰는 최대 1회로 제한한다.
6. 실패는 6종으로 분류 기록한다:

| 분류 | 관측 근거 | 최소 조치 |
|---|---|---|
| `theory` | 가정 아래 반례·부호/차수/안정성 오류 | 해당 주장 한정·교정, 나머지 근거 보존 |
| `numerical` | 정확한 모델에서 수렴·조건수·반올림·가드 실패 | 허용오차·정밀도·조건수 분리, 원 기준 보존 |
| `implementation` | 계약과 C++/CUDA/LibTorch 코드·계수 불일치 | 최소 재현 픽스처(RED) 후 최소 수정 및 회귀 |
| `gpu_runtime` | CUDA/NVRTC/LibTorch 스트림·그래프·메모리 오류 | `compute-sanitizer` 진단 후 CPU 폴백 보존 및 수리 |
| `environment` | 컴파일러·드라이버·라이브러리·하드웨어 제약 | 툴체인/환경 기록, 동일 과학 기준 유지 |
| `input_dependency` | 선행 포트·참조해·도함수 권한 누락 | 누락 포트와 재개 조건을 명시하고 차단 |
