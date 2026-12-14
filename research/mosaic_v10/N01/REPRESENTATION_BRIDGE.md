# M10-N01 표현·잔차·가드·C ABI v2 수학적 접합 계약 (`REPRESENTATION_BRIDGE`)

**노드:** `M10-N01` (`MOSAIC-V10-PROD-20261214`) · **기준선 커밋:** `4c3c969c9a00a9196c61ca1ef543f9ad62d1431f`
**범위:** 이론 단계 `R1`, `R3`, `R4`, `R5`, `R8` 통합 정본.

---

## 1. 4중 수락 계약 및 물리 단위 (`R1`)

초기값 문제 $\dot{y} = f(t, y; \theta), \; y(t_0) = y_0 \in \mathbb{R}^n$의 전진 시도($h > 0$, 유한 표현 가능)에서 수락되는 모든 수치 후보는 다음 4중 조건을 동시에 충족해야 한다.

1. **원 이산 방정식 `FP64` 잔차:** $\|r_n(u_n; h_n)\|_{\mathrm{WRMS}} \le \tau_{\mathrm{cert}}$ (`STEP`/`WINDOW`/`FULL` 동일 인자).
2. **독립 국소 이산화 오차 가드:** 이동 WRMS 가드 판정이 `MOSAIC_GUARD_CERTIFIED_ACCEPT` ($\epsilon_{\mathrm{upper}} \le 1.0$).
3. **하드 제약:** 양수성, 보존량, 선언된 물리 경계 충족.
4. **분기 연속성:** 직전 수락 접선·주 분기 연속성 유지(호모토피/다중 분기 시 차수 감사 통과).

물리 단위 규약:
- 상태 $y, y_0, y_1$: `[state]`
- 우변 $f(t, y)$ 및 시간 편미분 $f_t(t, y)$: 각각 `[state / time]`, `[state / time^2]`
- `K`-스테이지 $k_i$: **`[state]`** ($k_i \sim h f(t_i, Y_i)$)
- 선형 단계 연산자 $D = M - h\gamma L$: `[mass]` (항등 질량 $M = I$일 때 무차원)

---

## 2. `K`-스테이지 대 `U`-스테이지 변환 및 Readout 조립 (`R3`)

$S$개 스테이지와 상태 차원 $n$에 대해 `K`-스테이지 행렬 $K \in \mathbb{R}^{S \times n}$의 물리 출력(main, 이미 차분된 embedded, dense)은 **추가 $h$ 곱셈 없이** 무차원 행 가중치 $c \in \mathbb{R}^S$로 조립한다.

$$
y_{n+1} = y_n + \sum_{i=0}^{S-1} c_i^{\mathrm{main}} k_i, \qquad
e_{\mathrm{emb}} = \sum_{i=0}^{S-1} c_i^{\mathrm{emb}} k_i, \qquad
p(\theta) = y_n + \sum_{i=0}^{S-1} c_i^{\mathrm{dense}}(\theta) k_i.
$$

`U`-스테이지 표현에서 `K`-스테이지로의 변환 $K = T_{\mathrm{stage}}(h, \Gamma) U$는 3가지 명시적 열거형으로 고정한다.

1. **`MOSAIC_STAGE_IDENTITY_K`:** $U$가 이미 상태 단위 `K`-스테이지일 때 $K = U$.
2. **`MOSAIC_STAGE_SLOPE_SCALE_H`:** `DOPRI5`/`TSIT5` 등의 도함수 버퍼 $F \in \mathbb{R}^{S \times n}$ (`[state/time]`)일 때 $K = h F$ ($h > 0$).
3. **`MOSAIC_STAGE_LOWER_TRI_GAMMA_INV`:** `RODAS5P` 변환 좌표(`raw-U`) $U = \Gamma K$ ($\Gamma \in \mathbb{R}^{S \times S}$는 대각 원소가 0이 아닌 엄밀 하삼각 행렬, $\Gamma_{ij} = 0$ for $j > i$)일 때 전진 대입으로

$$
k_i = \frac{1}{\Gamma_{ii}} \left( u_i - \sum_{j < i} \Gamma_{ij} k_j \right), \qquad c_U^T = c_K^T \Gamma^{-1} \implies c_U^T U = c_K^T K.
$$

상삼각 원소가 0이 아니거나 $|\Gamma_{ii}| = 0$이면 변환은 즉시 `MOSAIC_INVALID_ARGUMENT`를 반환한다. 상태 단위 `K`-스테이지 출력에 $h$를 한 번 더 곱하는 이중-$h$ 오염은 $O(h^2)$ 스케일 오류를 발생시키며 부정 픽스처로 검출한다.

---

## 3. 잔차 부호 규약 및 유일 결함 소유권 (`R4`)

선형/비선형 이산 방정식 $D u = b$ (예: BDF1 $y - y_{\mathrm{prev}} = h f(t+h, y)$)에 대해 세 종류의 잔차를 타입 수준에서 분리한다.

| 열거형 (`mosaic_residual_sign_kind`) | 정의 | 주 소비자 | 수락 인증 권한 |
|---|---|---|---|
| `MOSAIC_RESIDUAL_ALGEBRAIC_LHS_MINUS_RHS` | $r_{\mathrm{alg}} = D\widehat{u} - b$ | `weaveode` BDF1, Newton $J_r \Delta = -r_{\mathrm{alg}}$ | **허용 (`1`)** |
| `MOSAIC_RESIDUAL_PHYSICAL_RHS_MINUS_LHS` | $r_{\mathrm{phys}} = b - D\widehat{u} = -r_{\mathrm{alg}}$ | `VigilODE` FRG 전진/수반 오차 전파 | **허용 (`1`)** |
| `MOSAIC_RESIDUAL_PROJECTED_SUBSPACE` | $r_{\mathrm{proj}} = Q^T r_{\mathrm{phys}} \in \mathbb{R}^m$ | 공유 기저 축소 단계 추정 | **금지 (`0`)** |

투영 잔차 $Q^T r_{\mathrm{phys}} = 0$은 직교 누출 $(I - Q Q^T) r_{\mathrm{phys}} \ne 0$을 감출 수 있으므로 `mosaic_residual_can_certify_acceptance_v2(MOSAIC_RESIDUAL_PROJECTED_SUBSPACE) == 0`을 불변식으로 잠근다. 또한 `UniqueDefectLedger`가 각 `(attempt_id, slot_index, port_tag)`의 유일 등록을 강제하여 동일 결함의 이중 집계를 차단한다.

---

## 4. FRG 이동 WRMS 스케일 오염 가드 유도 (`R5`)

기준 상태 $y_0 \in \mathbb{R}^n$, 명목 후보 끝점 $\widehat{y}_1 \in \mathbb{R}^n$, 끝점 반경 상계 $\delta y \in \mathbb{R}_{\ge 0}^n$ ($|y_{*,j} - \widehat{y}_{1,j}| \le \delta y_j$), 명목 내장 오차 $\widehat{e} \in \mathbb{R}^n$, 내장 오차 오염 반경 $\delta e \in \mathbb{R}_{\ge 0}^n$ ($|e_{*,j} - \widehat{e}_j| \le \delta e_j$)에 대해 명목 스케일을

$$
\widehat{s}_j = \mathrm{atol}_j + \mathrm{rtol} \cdot \max(|y_{0,j}|, |\widehat{y}_{1,j}|)
$$

로 둔다.

- **0-스케일 규칙:** 어떤 성분 $j$에서 $\widehat{s}_j = 0$이면, $\widehat{e}_j = 0 \land \delta e_j = 0 \land \delta y_j = 0$인 경우에만 해당 성분의 기여를 정확한 0으로 인정한다. 그 외에는 `MOSAIC_GUARD_REJECT_ZERO_SCALE` ($B_{\mathrm{guard}} = +\infty$)을 반환한다.
- **양의 스케일 이동 상계:** $\big|\max(|y_{0,j}|, |y_{*,j}|) - \max(|y_{0,j}|, |\widehat{y}_{1,j}|)\big| \le |y_{*,j} - \widehat{y}_{1,j}| \le \delta y_j$이므로
  $$
  \kappa_s = \max_{j : \widehat{s}_j > 0} \frac{\mathrm{rtol} \cdot \delta y_j}{\widehat{s}_j}, \qquad
  \widehat{\epsilon} = \sqrt{\frac{1}{n} \sum_{j:\widehat{s}_j>0} \left(\frac{\widehat{e}_j}{\widehat{s}_j}\right)^2}, \qquad
  \rho = \sqrt{\frac{1}{n} \sum_{j:\widehat{s}_j>0} \left(\frac{\delta e_j}{\widehat{s}_j}\right)^2}.
  $$
- $\kappa_s < 1$이면 모든 $j$에서 $s_{*,j} \ge (1 - \kappa_s)\widehat{s}_j > 0$이고 삼각부등식에 의해
  $$
  \epsilon_{\mathrm{lower}} = \max\!\left(0, \frac{\widehat{\epsilon} - \rho}{1 + \kappa_s}\right)
  \;\le\; \|e_*\|_{S_*,\mathrm{RMS}} \;\le\;
  \frac{\widehat{\epsilon} + \rho}{1 - \kappa_s}
  = \widehat{\epsilon} + \underbrace{\frac{\rho + \kappa_s \widehat{\epsilon}}{1 - \kappa_s}}_{B_{\mathrm{guard}}}
  = \epsilon_{\mathrm{upper}}.
  $$
- **3-상태 가드 판정 (임계값 `1.0`):**
  1. $\kappa_s \ge 1.0 \implies$ `MOSAIC_GUARD_OVERLAP_NEEDS_REFINE`
  2. $\epsilon_{\mathrm{upper}} \le 1.0 \implies$ `MOSAIC_GUARD_CERTIFIED_ACCEPT`
  3. $\epsilon_{\mathrm{lower}} > 1.0 \implies$ `MOSAIC_GUARD_CERTIFIED_REJECT`
  4. $\epsilon_{\mathrm{lower}} \le 1.0 < \epsilon_{\mathrm{upper}} \implies$ `MOSAIC_GUARD_OVERLAP_NEEDS_REFINE`
- 점 평가 극한($\delta y = 0, \delta e = 0$)에서는 $\kappa_s = 0, \rho = 0, B_{\mathrm{guard}} = 0$이 되어 기존 `weaveode_wrms_scores` 및 `weaveode.contracts.wrms_norm`과 정확히 일치한다.

---

## 5. C ABI v2 및 `weaveode` v1 공존 명세 (`R8`)

- `include/mosaic_ode/c_api.h` (`MOSAIC_ODE_ABI_VERSION = 2u`)는 순수 ISO C11과 C++20 양쪽에서 `-Wall -Wextra -Wpedantic` 경고 0건으로 컴파일된다.
- 상태 코드 `0..3`(`OK`, `INVALID_ARGUMENT`, `NUMERICAL_FAILURE`, `INTERNAL_ERROR`)은 `weaveode_status` v1과 수치 동일성을 유지하고, `4..8`(`UNSUPPORTED_CAPABILITY`, `PERMISSION_DENIED`, `CALLBACK_FAILURE`, `RESOURCE_EXHAUSTED`, `GUARD_OVERLAP`)을 추가 확장한다.
- 기존 `include/weaveode/c_api.h`의 모든 심볼은 수정·삭제 없이 그대로 보존하며, `mosaic_ode::bridge_from_weaveode_v1`이 v1 vtable을 RHS 전용 v2 vtable로 무손실 래핑한다.
