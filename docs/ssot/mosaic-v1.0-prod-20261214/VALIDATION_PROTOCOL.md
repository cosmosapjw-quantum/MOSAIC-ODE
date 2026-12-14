# MOSAIC-ODE v1.0 검증·상호작용 절제 및 `G0-MOSAIC` 자격 프로토콜

이 프로토콜은 `M10-N01`–`M10-N12` 전반의 단위·수치·패리티·상호작용·외부 솔버 비교 검증 기준을 고정한다.

## 1. 4계층 검증 피라미드

| 계층 | 대상 | 필수 통과 기준 | 비고 |
|---|---|---|---|
| **L1. 대수·계약·부정 픽스처** | `Capabilities`, `DerivativePolicy`, `K/U` 변환, 이동 WRMS $B_{\mathrm{guard}}$, `FUNCTION_ONLY`, DAG 비증식 | 무허가 도함수 호출 `0`; 부호/$h$/순환/포트누락/증식 부정 프로브 100% 차단 | 빌드 통과를 수치 승인으로 간주하지 않음 |
| **L2. 수치 수렴·패리티·무결성** | 12개 해석해/제조해 ODE, CPU 대 CUDA/LibTorch `FP64` 패리티, 메모리/스레드/GPU 새니타이저 | 고차 레인 관측 차수 $\ge 4.8$; CPU–GPU `FP64` $\le 4\text{ ULP}$; 핫루프 힙·디바이스 할당 `0`; `ASan/UBSan/compute-sanitizer` 오류 `0` | 로컬 RTX 3070 (`sm_86`) 실실행 |
| **L3. 다인자 상호작용 절제** | 모듈 `B, W, E, T, H, M, G, A` 조합 (`B`, `B+T+E`, `B+T+H`, `B+E+H`, `B+W+M`, `B+G+E+T+H`, `B+G+E+T+H+M+W`, `B+A+G+...`) | 동일 원-공간 전역 오차에서 `pairwise_log_cost_interaction` 및 전체 비용 분해 기록; 상호작용 측정 전 약한 단독 모듈 제거 금지 | `FAILURE_LOG.md`에 부정 결과 보존 |
| **L4. 외부 솔버 공정 자격 (`G0-MOSAIC`)** | `SUNDIALS CVODE`, `SciPy/Hairer RADAU5/DOP853`, `Diffsol`, `VigilODE` 대비 동일 호스트 AB/BA | 엄격 매칭 오차 쌍(`1e-4 / 1e-6 / 1e-8`)만 속도비 산입; 모든 GPU/JIT/LibTorch/적응/폴백 비용 전액 포함 | 공유 호스트 타이밍 권위 명시 |

## 2. 표준 문제 배터리 (12종 핵심 검증 + 확장 PDE 코호트)

1. **해석해/제조해 기본 6종 (`M10-N01`–`M10-N05`):** 선형 지수 감쇠, 선형 벡터 강성 대각/비정규 2×2–16×16, Prothero–Robinson 비자율 강성, 조화·감쇠 회전(Lawson 정확성 대조), 보존 해밀토니안 진동자, 제조해 비선형 다항식(`y' = y^2` 원 분기 대조 포함).
2. **강성 화학 동역학 (`M10-N02`, `M10-N11`):**
   - `robertson` ($n=3$, 양수성 및 질량 보존 $\sum y_i = 1$ 감사),
   - `hires` ($n=8$, 다중 스케일 강성).
3. **강성 완화·한계주기·고주파 진동 (`M10-N04`, `M10-N06`, `M10-N11`):**
   - `van_der_pol` ($\mu = 10^2, 10^3$, 비강성↔강성 전환 윈도우),
   - `oregonator` ($n=3$, 강성 한계주기 — `DVODE` 실패 회귀 대조),
   - `chirped_oscillator` (이중 모드 고주파 처프 — 고속 진동 32x 오라우팅 방지 및 위상 `H1` 루프 할당 검증).
4. **접힘 분기 및 특이 끝점 (`M10-N07`, `M10-N11`):**
   - 다차원 단순 접힘(simple fold) 연속 IVP,
   - 피치포크/특이 끝점(Lyapunov–Schmidt 축약 및 분기 회수율 감사),
   - 비미분/블랙박스 엄격 `FUNCTION_ONLY` 축소 연속 문제.
5. **반이산 강성 PDE 코호트 (`M10-N05`, `M10-N08`, `M10-N10`, `M10-N11`):**
   - `brusselator_1d` ($n \in \{100, 512, 2048\}$), `brusselator_2d`,
   - `gray_scott` 2D 반응-확산,
   - `allen_cahn` 주기 확산/반응(검증된 분리형 FFT 및 공유 선형화 Block-GMRES 대조).

## 3. 동일 달성 오차(Matched-Achieved-Error) 및 AB/BA 타이밍 규약 (`VigilODE` 계승)

1. **목표 정확도:** 3개 타깃 $\tau \in \{10^{-4}, 10^{-6}, 10^{-8}\}$, 공통 101-점 요청 그리드 기준 상대 $L_2$ 및 최대 WRMS 오차, 독립 고정밀 참조해($r_{\text{tol}} = 10^{-12}$, 참조 간 불일치 $d$ 산출).
2. **엄격 매칭 조건:** 두 비교 팔의 오차 $E_A, E_B$와 참조 불일치 $d$가
   $$
   E + d \le \tau, \qquad d \le \frac{\tau}{100}, \qquad \min(E - d) > 0, \qquad \frac{\max(E + d)}{\min(E - d)} \le 1.25
   $$
   를 만족하는 쌍만 속도비 계산에 산입한다. 교정(calibration)은 오차만 보고 동결하며 훈련/확인 코호트를 분리한다.
3. **교대 블록 측정 및 전체 비용 포함:**
   - 워밍업 3회 + 교대 15 AB/BA 블록 + 부트스트랩 10,000회(고정 시드 `20261214`) 95% 신뢰구간.
   - `cold`(NVRTC JIT + LibTorch/Arena 초기화 포함)와 `warm`(캐시 재사용)을 별도 표로 분리 보고하며 절대 혼합하지 않는다.
   - 콜백·할당 인터포지션 계측은 순수 벽시계 시간(plain timing) 실행과 분리하여 측정한다.
4. **불리한 결과 보존 의무:** 열세·미매칭·실패·자원소진(`ResourceExhausted`) 케이스를 필터링하거나 임계값을 완화해 녹색 처리하는 것을 금지하며, 모든 원시 JSON 로그와 SHA-256 매니페스트를 `research/mosaic_v10/N11/`에 보존한다.
