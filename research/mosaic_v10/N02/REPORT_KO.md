# M10-N02 실행 보고서 — CPU Polyalgorithmic 백본 포트폴리오 및 영구 세션 스위처

**노드 ID:** `M10-N02` · **계획:** `MOSAIC-V10-PROD-20261214` · **종료 판정:** **`achieved`**
**기준 커밋:** `5aeb262fa491dafbc331aacc19ee5d524537f893`
**출력 포트 확정:** `cpu_poly_backbone`, `persistent_session_api`, `work_model_cpu` (소비자: `M10-N04`, `M10-N05`, `M10-N07`)

## 1. 목표 및 이론 동결 요약 (`R1–R10`)

`M10-N01`의 C ABI v2·0-콜백 능력 질의·작업 보존 텔레메트리 위에서 `VigilODE` 계승 4대 무할당 C++20 CPU 적분기 포트폴리오, 관찰점 분할 비트 동치 영구 세션, 그리고 고정소수점(`2^16`) `WorkModelCpu` 비용 다항식을 구축했다. 상세 이론 계약은 [POLY_PORTFOLIO_THEORY.md](POLY_PORTFOLIO_THEORY.md)와 [WORK_MODEL_CPU_SPEC.json](WORK_MODEL_CPU_SPEC.json)에 동결했다.

- **Explicit RK5(4) FSAL 영구 세션 (`DOPRI5`, `TSIT5`):** Tsitouras (2011) `TSIT5`(모든 5차/4차 Butcher 트리 잔차 `< 9e-16`) 및 Dormand–Prince `DOPRI5`를 사전 할당 `PersistentExplicitSession`으로 구현하고, `SessionEpochs` 검증과 클리핑 복원(ALG05)을 통해 단독 실행과 분할/양보(`attempt_quota = 3`) 실행의 IEEE-754 비트 동치를 보장했다.
- **지수/감쇠-회전 캐리어 (`LawsonDopri5`, `Magnus`/`Krylov-phi`):** `DampedRotationFlow`의 비정규화 안전 $O(n)$ 반군 작용(`scale_half`), 원 연산자 일치 검정, 이중 재직교화 Arnoldi + Padé(6,6) $\exp(hA)v$ / $h\varphi_1(hA)w$, 및 4차 2-스테이지 Gauss-Legendre Magnus 적분기를 무할당으로 구축했다.
- **인과·구조화 `RODAS5P` (5종 백엔드):** `VigilODE` 동결 스냅샷(SHA-256 `211255f6...bce6`)과 엄밀한 하삼각 계수 검사(`validate_strictly_lower_triangular_tableau`) 위에서 `Dense`, `Banded`, `SparseSym`(검증된 CSC 심볼릭 패턴 재사용), `SeparableFft`(사전 할당 Radix-2 FFT + `Verified` 후방 오차 게이트 및 결정론적 폴백), `CausalMf`(명제 C1 공유 기저 인과 제거 + 무추가 콜백 원 공간 투영 누출 감사)를 구현했다.
- **가변 차수 Nordsieck `BDF1–BDF5`:** 정확한 Gear $\ell^{(q)}$ 벡터, Stirling 수 기반 고정 차수 RK5 부트스트랩, 그리고 Shampine–Reichelt 준상수 스텝(`steps_at_order < order + 1` 구간 고정) 제어기 및 자동 차수 강등을 구현했다.
- **고정소수점 `WorkModelCpu` (`2^16 = 65536`):** 오버플로 검사 `unsigned __int128` Horner 평가로 `VigilODE` `work_model.rs`와 정수 `Ir` 완전 일치성을 확보했다.

## 2. 구현 및 RED-GREEN 검증 (`C1–C8`)

- **사전 RED (`C1`/`C3`):** 구현 전 [tests/test_n02_cpu_backbone_parity.py](../../../tests/test_n02_cpu_backbone_parity.py) 실행 시 `4 failed` (`estimate_cpu_work_ir`, `solve_cpu_backbone` 부재) 확인.
- **신규 소스 파일 (`C5`):**
  - [include/mosaic_ode/work_model.hpp](../../../include/mosaic_ode/work_model.hpp), [cpp/routing/work_model.cpp](../../../cpp/routing/work_model.cpp)
  - [include/mosaic_ode/poly_backbone.hpp](../../../include/mosaic_ode/poly_backbone.hpp)
  - [cpp/integrators/dopri5_session.cpp](../../../cpp/integrators/dopri5_session.cpp)
  - [cpp/integrators/lawson_exp.cpp](../../../cpp/integrators/lawson_exp.cpp)
  - [cpp/integrators/rodas5p_causal.cpp](../../../cpp/integrators/rodas5p_causal.cpp)
  - [cpp/integrators/bdf_nordsieck.cpp](../../../cpp/integrators/bdf_nordsieck.cpp)
  - [tests/cpp/test_poly_cpu_backbone.cpp](../../../tests/cpp/test_poly_cpu_backbone.cpp)
  - 파사드/빌드 연동: [CMakeLists.txt](../../../CMakeLists.txt), [setup.py](../../../setup.py), [cpp/python_module.cpp](../../../cpp/python_module.cpp), [src/mosaic_ode/__init__.py](../../../src/mosaic_ode/__init__.py).

## 3. 수용 기준 및 수치 검증 결과 ([CPU_CONVERGENCE_RESULTS.json](CPU_CONVERGENCE_RESULTS.json))

| 기준 | 판정 | 핵심 계측 근거 |
|---|---|---|
| `N02-A1` | **PASS** | `DOPRI5=5.26`, `TSIT5=5.40`, `LawsonDopri5=5.29`, `Magnus4=4.00`, `RODAS5P(Dense/SparseSym/CausalMf/SeparableFft)=4.95..6.60`, `BDF2..5=1.96/2.95/3.97/4.98`. |
| `N02-A2` | **PASS** | `Robertson [0,1e3]` (질량 오차 `<= 1.33e-15`, 비음성, 61/215 스텝), `HIRES [0,321.8122]` (`diff=2.25e-7`), `Van der Pol mu=100,1000 [0,2]` (`SciPy Radau 1e-12` 대비 오차 `<= 2.18e-6`), `Oregonator [0,360]` (`rel_diff=2.45e-5`, BDF 자동 강등 12회), `Brusselator-1D n=64` (`Banded vs Dense diff=0.00e+00`). |
| `N02-A3` | **PASS** | 4대 적분기 군 핫루프 힙 할당 **0회**; `DOPRI5`/`TSIT5` 단독 대 체크포인트+`quota=3` 양보 비트 동치(`memcmp == 0`); `SessionEpochs` 변경 시 0-콜백 거절. |
| `N02-A4` | **PASS** | Dirichlet 불일치 `SeparableFFT`, 비하삼각 `RODAS5P` 계수(`1e-300`), 음수 감쇠/불일치 `Lawson` 캐리어, 무허가 도함수 정책 100% 거절. |

## 4. 독립 Diff 리뷰 (`C9`) 및 수정 내역

1. **`C9-N02-DEFECT-01` (`cpp/integrators/rodas5p_causal.cpp`):** `ALLOW_FD` 시간편미분·JVP 유한차분 프로브가 `rhs_evals`만 증가시키던 누락에 `fd_rhs_evals += 1` 과금을 추가했다.
2. **`C9-N02-DEFECT-02` (`cpp/integrators/rodas5p_causal.cpp`):** LU 분해를 수행하지 않는 `SeparableFft` 백엔드에서 `linear_factorizations`가 증가하지 않도록 가드했다.
3. **`C9-N02-DEFECT-03` (`cpp/integrators/lawson_exp.cpp`):** `MagnusKrylovExpSolver::expm_action` 내 빈 데드 분기를 제거했다.

## 5. 미검증 영역 및 다음 핸드오프 (`C10`)

- **명시적 비주장(Non-claims):** 본 노드는 CPU 백본 노드이며 솔버 수준 GPU 가속은 주장하지 않는다(`M10-N03` 디바이스 상주 런타임 및 `M10-N11` 동일 달성 오차 AB/BA 자격 검증 담당).
- **다음 진입 노드:** `M10-N03` ([M10-N03.md](../../../docs/ssot/mosaic-v1.0-prod-20261214/nodes/M10-N03.md)) — CUDA 13.5 + LibTorch `DeviceArena`, SoA `CandidateBundle` 및 `NVRTC` 융합 RHS/잔차 엔진 (`next_node = "M10-N03"`).
