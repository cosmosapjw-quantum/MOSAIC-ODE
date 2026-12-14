# M10-N02 CPU Polyalgorithmic 백본 이론 계약 (`POLY_PORTFOLIO_THEORY`)

**노드:** `M10-N02` (`MOSAIC-V10-PROD-20261214`) · **기준 커밋:** `5aeb262fa491dafbc331aacc19ee5d524537f893`
**범위:** 이론 단계 `R1–R6` 및 `R8` 통합 정본.

---

## 1. 4대 CPU 적분기 군 분류·차수·안정성·단위 규약 (`R1`)

초기값 문제 $\dot{y} = f(t, y), \; y(t_0) = y_0 \in \mathbb{R}^n$의 유한 전진 구간 $t \in [t_0, t_f]$에서 CPU Polyalgorithmic 백본은 다음 4개 알고리즘 군을 단일 `GuardedSystemInvoker` / `AttemptWorkTransaction` 계약 아래 통합한다. 모든 핫루프 버퍼는 세션/워크스페이스 초기화 시 1회만 할당하며, 적분 스텝 루프 내 힙 할당(`operator new` / `malloc`)과 Python 콜백은 0회로 유지한다.

| 알고리즘 군 | Route ID | 차수 (주/매립) | 안정성 영역 | 필요한 도함수 권한 |
|---|---|---|---|---|
| **Explicit RK5(4) FSAL** (`DOPRI5`, `TSIT5`) | `DOPRI5_RHS`, `TSIT5_RHS` | 5(4), 7-stage FSAL (`b == A[6]`) | 유계 명시적 영역 (비강성 주력) | `FORBIDDEN` 이상 (RHS 전용) |
| **Exponential / Carrier** (`LawsonDopri5`, `Magnus`/`Krylov-phi`) | `LAWSON_DOPRI5`, `EXPM_MAGNUS` | Lawson 5(4); Gauss-Legendre Magnus 4(2) | 선형 반군 $e^{tA}$ 정확(감쇠-회전/허수축 무제한) | `FORBIDDEN`(선언 캐리어) 또는 행렬 생성기/JVP |
| **Causal & Structured `RODAS5P`** | `RODAS5P_DENSE`, `BANDED`, `SPARSE_SYM`, `SEPARABLE_FFT`, `CAUSAL_MF` | 5(4), 8-stage Stiffly Accurate Rosenbrock-W | L-안정 ($R(\infty) = 0$) | `PROVIDED_ONLY` 또는 `ALLOW_FD` (+ 비자율 `df/dt`) |
| **Variable-Order Nordsieck `BDF1–5`** | `BDF_VARIABLE_ORDER` | 가변 차수 $q \in \{1, 2, 3, 4, 5\}$ | A-안정 ($q=1,2$), $A(\alpha)$-안정 ($q=3,4,5$) | `PROVIDED_ONLY` 또는 `ALLOW_FD` |

단위 규약:
- Explicit RK / Lawson 스테이지 기울기 $k_i$: `[state / time]`, 증분 $h k_i$: `[state]`.
- `RODAS5P` 변환 스테이지 $u_i = \sum_j \Gamma_{ij} k_j$: `[state]`, $W = \frac{1}{h\gamma} I - J$: `[1 / time]`, $y_{\mathrm{new}} = y + \sum_{j=0}^{7} b_{\mathrm{code}, j} u_j$, 매립 오차 $e = u_7$.
- Nordsieck 이력 열 $Z_k = \frac{h^k}{k!} y^{(k)}$: 모든 열 $k = 0 \dots q$가 `[state]` 단위.

---

## 2. 인과적 공유 기저 `RODAS5P` 및 하삼각 정칙성 (`R2`, VigilODE 명제 C1·C3)

기준 상태 $y_n$에서 `JVP` 작용 $v \mapsto J_0 v$만으로 2회 재직교화된 Arnoldi 정규직교 기저 $Q \in \mathbb{R}^{n \times m}$ ($Q^T Q = I_m$)와 $J_0 Q \in \mathbb{R}^{n \times m}$을 사전 할당 슬랩에 구성한다. 축소 연산자는

$$
B = Q^T (J_0 Q) \in \mathbb{R}^{m \times m}, \qquad W_m = \frac{1}{h\gamma} I_m - B, \qquad u_i \approx Q z_i
$$

로 정의된다.

- **엄밀한 하삼각 검사 (`N02-A4`):** `RODAS5P` 계수 행렬 $A, C \in \mathbb{R}^{8 \times 8}$은 모든 $j \ge i$에 대해 정확히 $A_{ij} = 0, \; C_{ij} = 0$이어야 한다. 미세한 비영 항(예: $10^{-300}$)이라도 존재하면 인과적 제거를 즉시 거절(`MOSAIC_INVALID_ARGUMENT`)한다.
- **명제 C1 (공유 인자 인과 제거):** $W_m$ 가역 시 1회의 $m \times m$ LU 분해와 8회의 전진/후진 대입만으로 모든 축소 스테이지 $z_0, \dots, z_7 \in \mathbb{R}^m$이 유일 결정된다:
  $$
  W_m z_i = Q^T f\!\left(t_n + c_i h, \; y_n + Q \sum_{j<i} A_{ij} z_j\right) + \sum_{j<i} \frac{C_{ij}}{h} z_j + h \gamma_{\mathrm{row}, i} Q^T f_t(t_n, y_n).
  $$
- **명제 C3 및 원 공간 투영 누출 감시:** 승강된 $u_i = Q z_i$는 원 공간에서 $(I/(h\gamma) - J_0) u_7 - \mathrm{rhs}_7$ 잔차(단일 `JVP` 감사)로 투영 누출을 검사한다. 누출 상대 잔차가 임계값($10^{-3}$)을 초과하면 $m$을 $m_{\max}$까지 확장하거나, 보호된 원 공간 대역/조밀 `RODAS5P`로 결정론적 폴백(`counters.fallbacks += 1`)한다.

---

## 3. `LawsonDopri5` 감쇠-회전 캐리어 및 원 연산자 일치 검정 (`R3`)

선언된 반선형 분해 $y' = A y + N(t, y)$에서 $A = \mathrm{diag}(B_0, \dots, B_{p-1})$ ($n = 2p$), 각 $2 \times 2$ 블록은

$$
B_k = \begin{bmatrix} -d_k & -\omega_k \\ \omega_k & -d_k \end{bmatrix}, \qquad d_k \ge 0.
$$

- **행렬 없는 $O(n)$ 반군 작용:** $(B_k + d_k I)^2 = -\omega_k^2 I$로부터
  $$
  e^{\tau B_k} \begin{bmatrix} x \\ z \end{bmatrix} = e^{-d_k \tau} \begin{bmatrix} \cos(\omega_k \tau) x - \sin(\omega_k \tau) z \\ \sin(\omega_k \tau) x + \cos(\omega_k \tau) z \end{bmatrix}.
  $$
  지수 $-d_k \tau < -1500$이면 0으로 안전 절단하고, $-1500 \le -d_k \tau < -700$이면 `scale_half = exp(-0.5 * d_k * tau)` 2단 스케일링으로 비정규화(subnormal) 정밀도 손실을 방지한다. 동일 $(d_k, \omega_k)$ 블록은 그룹화하여 시도당 $28$개 스테이지 쌍 $(c_i - c_j)$의 삼각·지수 계수를 1회만 계산한다.
- **원 연산자 일치 검정 (`N02-A4`):** 홀수 차원, $d_k < 0$, 비유한 파라미터, 또는 전체 RHS 검증 콜백 $f_{\mathrm{full}}$ 대비 $\|f_{\mathrm{full}}(t, y) - (A y + N(t, y))\|_\infty > \tau_{\mathrm{cons}}(1 + \|f_{\mathrm{full}}\|_\infty)$이면 즉시 거절한다.
- **적용 범위 경계:** 고전 5차 수렴은 고정 $A$와 매끄러운 비강성 나머지 $N(t, y)$에 성립하며, $N$이 강성화되어 스텝 축소가 반복되면 `RODAS5P` 위임 진단을 기록한다.

---

## 4. 주기 확산 분리형 FFT Resolvent 및 검증 거절 경계 (`R4`)

균일 1D/2D 주기 격자($N = 2^p$)의 선언 야코비안 $J_{\mathrm{decl}} = D \Delta_h + c_{\mathrm{lin}} I$는 이산 푸리에 변환으로 대각화된다:

$$
\lambda_k = -\frac{4 D}{\Delta x^2} \sin^2\!\left(\frac{\pi k}{N}\right) + c_{\mathrm{lin}}, \qquad W(z) = z I - J_{\mathrm{decl}}, \quad z = \frac{1}{h \gamma}.
$$

- **사전 할당 Radix-2 FFT:** 회전 인자(twiddle)와 복소 작업 버퍼를 초기화 시 1회 할당해 핫루프 힙 할당 0회를 유지한다.
- **`Verified` 후방 오차 게이트 (`N02-A4`):** 매 스테이지 풀이(또는 시도 검증) 후 문제의 실제 `JVP`로 원 공간 잔차 $r = b - (z x - J_{\mathrm{actual}} x)$를 계산하고, 후방 오차
  $$
  \eta_{\mathrm{bwd}} = \frac{\|r\|_\infty}{z \|x\|_\infty + \|J_{\mathrm{actual}} x\|_\infty + \|b\|_\infty + 10^{-300}}
  $$
  가 허용치($10^{-10}$)를 초과하면 최대 `max_corrections = 4`회 결함 보정 $x \leftarrow x + W_{\mathrm{sep}}^{-1} r$을 수행한다. 보정 후에도 $\eta_{\mathrm{bwd}} > 10^{-10}$이면 불일치 선언(예: Dirichlet 경계, 공간 가변 확산계수 $D(x)$, 오기입 반응률 $c_{\mathrm{lin}}$)으로 판정하여 100% 거절(`MOSAIC_UNSUPPORTED_CAPABILITY`)하거나, 명시적 폴백 정책 시 보호된 원 공간 `RODAS5P`로 전환한다.

---

## 5. Nordsieck 가변 차수 `BDF1–BDF5` (`R5`)

이력 배열 $Z_n = \bigl[y_n, \; h y_n', \; \frac{h^2}{2!} y_n'', \; \dots, \; \frac{h^q}{q!} y_n^{(q)}\bigr] \in \mathbb{R}^{(q+1) \times n}$을 사용한다.

- **예측 및 스텝 스케일링:** 파스칼 상삼각 행렬 $P_{ij} = \binom{j}{i}$ ($j \ge i$)로 $Z_{n(0)} = P Z_{n-1}$을 계산하고, 스텝 비율 $r = h_{\mathrm{new}} / h_{\mathrm{old}}$ 변경 시 열 $k$에 $r^k$를 곱한다. $q=2$에서는 영안정성 상한 $r \le 1 + \sqrt{2}$ (`2.414213562373095`)을, 고차($q \ge 3$)에서는 보수적 비율 상한을 준수한다.
- **Gear 갱신 벡터 $\ell^{(q)}$ ($\ell_0^{(q)} = 1$):**
  - $q=1$: $[1, \; 1]$
  - $q=2$: $[1, \; 3/2, \; 1/2]$
  - $q=3$: $[1, \; 11/6, \; 1, \; 1/6]$
  - $q=4$: $[1, \; 25/12, \; 35/24, \; 5/12, \; 1/24]$
  - $q=5$: $[1, \; 137/60, \; 15/8, \; 17/24, \; 1/8, \; 1/120]$
- **수정/감쇠 Newton 및 원복:** 비선형 방정식 $R(\Delta) = \ell_1^{(q)} \Delta + Z_{n(0), 1} - h f(t_{n+1}, y_{n(0)} + \Delta) = 0$을 $W = \ell_1^{(q)} I - h J$의 LU 재사용으로 풀고, 수락 시 $Z_n = Z_{n(0)} + \Delta \otimes \ell^{(q)}$로 갱신하며 거절 시 $Z_{\mathrm{saved}}$로 원자적 롤백한다.

---

## 6. 관찰점 분할 영구 세션 비트 동치성 (`R6`)

`PersistentExplicitSession`은 초기 등록 스케줄 $\mathcal{T} = \{t_0 < t_1 < \dots < t_M\}$, `proposed_h_`, 제어기 상태 `(h_acc_, err_acc_, prev_rejected_)`, FSAL 미분 버퍼 `stages_[0..n]`, 누적 `attempts_`·`work_counters_`를 세션 내부에 보존한다.
- 임의의 등록 관찰점 $t_m \in \mathcal{T}$에서 정지·재개하거나 `attempt_quota`로 도중 양보(`Yield`)하더라도, 다음 스텝의 클리핑 목표는 항상 동일한 $\mathcal{T}$의 다음 원소이며 `proposed_h_`와 제어기 상태가 초기화되지 않으므로, 모든 부동소수점 연산 순서가 단독 실행과 동일해 IEEE-754 비트 동치가 성립한다.
- `SessionEpochs`가 하나라도 변경되면 RHS 진입 전 즉시 `MOSAIC_INVALID_ARGUMENT`를 반환한다.

---

## 7. 강성 한계주기(`Oregonator`) 및 비정규 선형 문제 안정성 대조 (`R8`)

- **Oregonator ($s = 77.27, q = 8.375 \times 10^{-6}, w = 0.161$, $t \in [0, 360]$):** 급격한 이완 진동 도약 구간에서 고차 `BDF4–5`는 $A(\alpha)$-안정 각도 축소($\alpha_5 \approx 51.8^\circ$)와 비선형 Newton 감쇠 한계로 스텝 언더플로 경향을 보인다. 본 구현은 반복 Newton/오차 거절 시 차수를 `BDF1–2`(A-안정)로 자동 강등하여 완주하고, L-안정 비반복 `RODAS5P`와 함께 이중 보호를 제공한다.
- **비정규 선형·회전 연산자:** 과도 증폭(transient growth)을 갖는 비정규 행렬에서는 축소 Krylov 잔차만으로 전역 오차를 보증할 수 없으므로, `RODAS5P_CAUSAL_MF`는 원 공간 잔차 감사를 거쳐 누출 시 전체 공간 `RODAS5P`로 폴백한다.
