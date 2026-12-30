# S08 이론 분석 (R1–R10) — 외부 솔버의 동일 오차 대조

- 계획 ID: `MOSAIC-SHARED-20261230`
- 노드: `S08` (`외부 솔버의 동일 오차 대조`)
- 선행 노드: `S04` (`NUMERICS.json`) — **`S06` 성패와 독립**

## R1. 질문과 주장
동일한 확인 격자 4개 PDE × 3개 목표 오차(`1e-4, 1e-6, 1e-8`) = 12개 셀과 비교군 6종(`scipy_radau`, `scipy_dop853`, `sundials_cvode`, `hairer_radau5`, `diffsol`, `vigilode`)으로 구성된 **총 72칸**에서, `S04`의 CPU 후보(`cohort_cowork_v10p --arm A`, 단일 스레드)를 동일 초기조건·경계조건·101시각·엄격 양 지표 오차 매칭(`max(E+d) <= τ`, `d <= τ/100`, `min(E-d) > 0`, `max(E+d)/min(E-d) <= 1.25`) 및 동일 호스트 `15` `AB`/`BA` 쌍 조건으로 공정 비교했을 때 실제로 매칭·속도비를 산출할 수 있는 범위와 이용 불가·미매칭 범위는 어디까지인가?

## R2. 초기 기준 누락표 (과거 `v1.0q N08`)
- `Q N08`: 72칸 중 `matched=2`, `unmatched=22`, `unavailable=48`, `failed=0`.
- 본 노드(`S08`)에서는 시스템에 설치된 **SUNDIALS CVODE 6.4.1**(`libsundials_cvode.so.6.4.1`, `sunlinsolband`, `sunlinsolspgmr`)에 대해 독립 C 드라이버([cvode_shared_driver.c](file:///home/cosmosapjw/MOSAIC-ODE/benchmarks/cvode_shared_driver.c))를 컴파일해(스텐실 스케일 상대 `RHS` 패리티 `<= 1.5e-16` 검증; raw `max_abs/max(1,|f|)`는 `coeff ≈ 2.1e4` 상쇄로 최대 `2.30e-12`) **기존 `unavailable`이던 `cvode` 12칸을 실제 측정으로 승격**한다.
- `hairer_radau5`, `diffsol`, `vigilode`(로컬 소스는 있으나 미빌드/미패키징, NVMe 200GB 예약 정책상 다GB Cargo 빌드 금지)는 솔직히 `unavailable`과 최소 설치 방법을 남기며 **포괄적 우월성 주장(`broad_superiority_claim_prohibited: true`)을 차단**한다.

## R3. 비교군·버전·라이선스·선형대수·권한
- `scipy_radau`: SciPy, BSD-3-Clause, 희소 `jac_sparsity` SuperLU FD Jacobian.
- `scipy_dop853`: SciPy, BSD-3-Clause, 명시적 8(5,3) 함수 전용.
- `sundials_cvode`: SUNDIALS 6.4.1 (C shared libs), BSD-3-Clause, Brusselator `CV_BDF + band(ml=2,mu=2)` 해석적 Jacobian, Gray–Scott/Allen–Cahn `CV_BDF + SPGMR` (무행렬, `CV_ADAMS` 옵션 보유).
- `hairer_radau5`: `unavailable` (미설치).
- `diffsol`: `unavailable` (미설치).
- `vigilode`: `unavailable` (로컬 소스 미빌드, 미패키징).

## R4. 경쟁 가설
- (H0) 동일 오차 조건(`15` `AB`/`BA` 쌍)에서 `CVODE 6.4.1` 및 `SciPy` 매칭 셀들이 유효하게 측정되며, CPU 결과를 GPU 우위로 전용하지 않는다.
- (H1) `CVODE`/`SciPy` 일부 셀에서 10배 축소 6회 탐색으로도 `1.25×` 엄격 양 지표 매칭이 성립하지 않거나(`unmatched`), 120초 제한 내 시간 초과(`failed`)가 발생한다.

## R5. 격리·누수 방지 규약
- `S04` CPU 후보의 허용오차(`rtol, atol`)는 `S04/NUMERICS.json`에서 고정해 읽는다.
- `scipy_radau:brusselator:{512,2048}:1e-04` 비교 시 MOSAIC `RODAS5P_BANDED`는 해석적 밴드 Jacobian + banded LU(`provided_band_jac`)를 쓰고, `scipy_radau`는 `jac_sparsity` 유한차분(`finite_diff_with_sparsity`) + SuperLU를 사용한다. `sundials_cvode:gray_scott:2048:1e-04` 비교는 양팔 모두 함수 전용이나, 명시적 `DOPRI5_DENSE` 대비 비예조건화 암시적 `CV_BDF+SPGMR` 조합이다(해당 비대칭을 각 matched 셀에 명시하며 포괄적 우월성 주장은 차단).
- 외부 비교군의 허용오차 탐색은 **달성 오차(`e_l2, e_wrms`)만 보고 최대 6회 `10x` 축소(초기 포함 최대 7회 평가)**하며 시간을 보지 않는다.
- 비교 결과는 `S07` 선택기·정책 교정에 절대 전달하지 않는다.
- **`speed_ratio`는 `matched`이고 동일 호스트 `15` `AB`/`BA` 쌍이 완전한 칸에서만 산출**하며(`PCG64(20261214)`, 10,000 draws), 그 외(`unmatched`, `unavailable`, `failed`)는 모두 `null`이다.

## R6. 독립 반증 경로
- `cvode_shared_driver --dump-rhs-stdin`의 출력을 4개 PDE `y0` 및 비대칭 난수 섭동 상태에서 `reaction_reference.py`와 대조(스텐실 스케일 상대 오차 `<= 1.5e-16`).
- `build-verify/references/{0..3}-{Radau,BDF}.npy` 두 참조로 `d <= τ/100` 재검증.

## R7. 판별 기준
- 72개 고유 키(`comparator:model:dim:tau`) 전수 분류(`matched + unmatched + unavailable + failed == 72`), 원시 JSON 로그 HDD 보존, `broad_superiority_claim_prohibited == true`.
- `CPU` 결과는 `GPU` 제품의 우월성 주장에 사용 금지(`scope: "cpu_only_external_comparison"`).

## R8. 구현 순서
1. `benchmarks/run_shared_external.py` + `tests/test_shared_external.py` 작성.
2. `ctxc resource run --cores 1 --ram-mib 2048`로 72칸 측정 및 `15` `AB`/`BA` 쌍 실행 (HDD `/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s08/` 저장).
3. 독립 `C9` 감사 -> `S08/EXTERNAL.json`, `S08/NODE_CLOSEOUT.json` 마감 및 push.

## R9. 민감도·교란
- 공유 호스트의 CPU 경합을 `AB`/`BA` 짝수/홀수 교대 블록으로 상쇄하며 집계 `load1` 분포, `AB`/`BA` 분리 기하평균, 쌍별 `(block, order, mosaic_s, comp_s, load1, strict_matched)`를 함께 기록한다.
- 타이밍 경계 미세 비대칭(모두 프로세스 시작 및 stdout/stderr I/O 제외): MOSAIC는 타이머 내부에서 `traj` 0-초기화(`dim=2048` 약 `1.65 MB`), CVODE는 `init_state`를 타이머 밖으로 분리, SciPy는 CSR `diffusion`/`jac_sparsity` 구성과 `np.vstack`을 타이머 밖에 둔다.

## R10. 구현 계약
- 출력: `research/mosaic_shared_20261230/S08/EXTERNAL.json` (기존 `research/mosaic_v10q_qualification/N08/` 읽기 전용 유지).
