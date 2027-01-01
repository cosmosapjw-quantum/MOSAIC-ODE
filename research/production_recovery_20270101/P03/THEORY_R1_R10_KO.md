# P03 · 강화된 CPU와 API의 수치 인증 (R1–R10 / C1–C10)

**상태:** `achieved` (독립 심사 및 커밋 SHA 결속 전 `NODE_CLOSEOUT.json` 미작성, 전체 릴리스 판정 `HOLD` 유지).

## R1–R10 · 이론 및 검증 설계

- **R1 (검증 질문과 범위):** `MOSAIC-RECOVERY-20270101`의 P03 목표는 P01에서 고정한 후보 A(`mosaic_cohort_cowork_v10p`, `f67d788c3a18d54eb2aa59678f5c2c8b293dca734dcbe24f7016aa534f42527e`)와 P02 독립 판정기(`tools/replay_recovery_evidence.py`, 영수증 `58eaaa6c8751acecb4f989349ddbe2292824dc752fed3aa7eb76883d48bcbc81`)를 결합해, CPU 수치 정확도·수렴 차수·시간 분해·경로 선택·오차 전용 허용오차 교정·거부/복구·분기 추적·음성 API 계약(6범주)을 원식 FP64 기준으로 인증하는 것이다.
- **R2 (기존 근거와 보강점):** 종전 `S04/NUMERICS.json`은 확인 격자 12셀(`build-verify/references/`)과 12개 CPU 문제, 21개 API 조합, 매끄러운 5차 수렴표를 통과했으나, (1) 선택기/적분기/콜백/선형계 시간 분리 원장, (2) 분리 교정 12셀(`cal-0..cal-3` × `tau ∈ {10⁻⁴, 10⁻⁶, 10⁻⁸}`)의 3회 경로 선택 + 오차 전용 교정, (3) P02의 엄격 옵션(`expected_source_tree`, `require_binary_bytes=True`, `expected_derivative_policy`, `MOSAIC-STEP-FP-V1` 지문), (4) 6범주 음성 API 계약 통합 검증, (5) 명시적 거부/복구 및 선언 영역 분기 추적 재생이 누락돼 있었다.
- **R3 (참조 격리와 해시 결속):**
  - 교정 참조 8개(`build-verify/references-v10r-cal/cal-{0..3}-{Radau,BDF}.npy`)를 `N06/COST_DIAGNOSTIC_CONTENDED.json`의 해시와 대조했다.
  - 확인 참조 8개(`build-verify/references/{0..3}-{Radau,BDF}.npy`)를 `S04/NUMERICS.json`의 해시와 대조했다.
  - 교정·확인 참조 간 SHA-256 중복은 `0`건이며, 확인 격자는 읽기 전용 수치 인증에만 사용했고(`confirmation_used_for_policy_tuning: false`, `selector_run: false`) 경로 선택이나 허용오차 정책 튜닝에 공급하지 않았다.
- **R4 (오차 전용 선택·교정 및 기준 E):**
  - `select_route_error_only`는 정확히 3회 호출 결과에서 시간 키를 일절 참조하지 않고(`success`, `e_l2`, `e_wrms`, `d_l2`, `d_wrms`만 검사) 초기 `tau` 적격 후보가 있으면 최소 오차 후보를, 없으면 실행 성공한 최선 후보(`best_feasible_for_calibration`)를 선택해 허용오차 교정으로 넘긴다.
  - `calibrate_tolerance_error_only`는 시간 정보를 받지 않고 초기 `(rtol, atol) = (tau, tau/100)`에서 시작해 최대 6회까지 10배씩 축소한다.
  - 기준 E: 전역 상대 L2와 성분별 `max(1, max_t |R_j|)` 정규화 시각별 RMS 최댓값 각각에서 `d <= tau/100`, `max(a,c)+d <= tau`, `min(a,c)-d > 0`, `(max(a,c)+d)/(min(a,c)-d) <= 1.25`를 요구한다.
- **R5 (시간 분해 정직성 원칙):**
  - 파이썬 계측 호출(`TimedCallbackGroup`)에서는 `selector_ns`, `integrator_ns`, `callback_ns`(의 부분집합)를 실측하고, 네이티브 C++ 내부에 퍼콜백/선형대수 타이머가 없는 `linear_algebra_ns`는 **가공 분할하지 않고 `null`**(`not_exposed_by_native_cpp`)로 남긴다.
  - 네이티브 `cohort_cowork_v10p` 실행은 `timing_source="native_aggregate_only"`, `callback_ns=null`, `linear_algebra_ns=null`로 기록하고, Brusselator의 독립 파이썬 오라클 `scipy.linalg.solve_banded` 시간은 `separate_python_replay_linear_algebra_ns`로 분리 보고한다.
- **R6 (시간 실행 스텝 지문과 원장 스키마 발견):**
  - 후보 A 네이티브 바이너리는 시간 측정 실행(plain)에 `MOSAIC-STEP-FP-V1` 지문을 아직 배출하지 않으므로 `timed_internal_step_count=null`, `timed_false_acceptances=null`로 정직하게 남긴다. 모든 shadow 감사 원장에는 `MOSAIC-STEP-FP-V1` 지문을 계산·결속했다. 특히 `cal_c0_1e-06.jsonl`(136스텝, 256차원)의 지문 `ba7dce1704cf13f169986947145da47d7fd85db0d2d69a96ff580ffd2dcf915f`는 P02가 보존 `cal0` 아카이브에서 재생한 값과 비트 단위로 일치했다.
  - **스키마 발견 사항:** `step_audit_jsonl.hpp`는 미클립 `DOPRI5_DENSE`/`TSIT5_DENSE` 경로에서 RK 스테이지를 `stages_sha256` 해시로만 저장하고 인라인 `stages`를 쓰지 않으므로, P02 판정기는 원시 `*_DENSE` 원장에 대해 정확히 `missing_dense_coefficients`로 내부 보간을 거부했다(교정 6셀 + 확인 6셀). 이를 숨기지 않고 `schema_findings`에 보존했으며, 동시에 (a) 원식 FP64로 재계산한 RK 스테이지의 4차 연속 밀집 다항식으로 101개 호스트 출력을 재구성해 최대 절대차 `1.11e-16 ~ 2.78e-15`를 확인하고, (b) 동일 셀·동일 허용오차의 클립 경로(`DOPRI5`/`TSIT5`)를 P02로 직접 통과(`101/101` 클립 끝점, 오류 0건)시켰다.
- **R7 (매끄러운 5차 수렴표와 강성 극한 분리):**
  - 제조 해석해 `y' = -y + sin(t) + cos(t)`, `y(0) = 0`, `y(t) = sin(t)` (`h ∈ {0.25, 0.125, 0.0625, 0.03125}`)에서 최종 차수는 파이썬 고정스텝 `DOPRI5=5.0033`, `TSIT5=4.9403`, `RODAS5P=5.0240`이며 모두 `>= 4.8`이다.
  - 네이티브 C++ `weaveode_poly_cpu_backbone_test`: `DOPRI5=5.2563`, `TSIT5=5.4021`, `LawsonDopri5=5.2926`, `Magnus4=4.0`, `RODAS5P(backend=0/2/4)=4.9509/4.9509/4.9513`, `RODAS5P(SeparableFft)=6.5979`, `BDF2..5=1.9649/2.9508/3.9742/4.9805`.
  - 강성 Prothero–Robinson(`λ ∈ {-10, -100, -1000, -10000}`) `h·λ` 차수 저하표는 매끄러운 5차 게이트와 명시적으로 분리했다(`λ=-10000` 관측 차수 `2.9542~3.1142`, `λ=-100` 초기 `0.3594`).
- **R8 (거부/복구 및 선언 영역 분기 추적):**
  - 과대 초기 스텝 `h=1.5`를 주입한 `DOPRI5` 지수 감쇠(`y'=-10y`, `[0,2]`)에서 `rejected_steps=4`, `accepted_steps=103`, 최대 오차 `5.774e-10`, 양 오라클 오수락 `0`건, P02 `MOSAIC-STEP-FP-V1` 일치(`65292b0a...`)를 확인했다.
  - `WeaveBDF1Solver` 2차 분기 문제에서 `component_count=2`, 주 분기 오차 `7.772e-16`을 확인했다. `RODAS5P` Robertson 비음수 선언 영역(`enforce_nonnegativity=True`, `nonneg_tol=1e-14`)에서 `min_y=0.0`, `accepted=377`, `rejected=6`, 오수락 `0`건을 확인했다. 단 `poly_session` 원장은 `branch_det_sign` 필드를 배출하지 않음을 명시한다.
- **R9 (음성 API 계약 6범주):**
  1. `unsupported_dae`: `query_capabilities_v2` DAE 기본 거절(`status=4, refusal=4`), mass-matrix 미옵트인 거절(`status=4, refusal=5`), 범위 초과 enum 거절(`status=1, refusal=1`), `solve_ivp(..., mass_matrix=...)` `TypeError` 차단.
  2. `wrong_state_length_or_shape`: 빈 `y0`, 2D `y0`, 오길이 벡터 `atol`, 오형상 `rhs`/`jac`/`jac_banded`, `case_id` 오길이 `y0` 전수 차단.
  3. `event_edge_and_dense_event_unsupported`: `case_id` 사건/밀집출력, `rhs_expr` 사건, 비선형 `LAWSON` 밀집출력, 잘못된 `direction`/`tol`, 비유한 사건 함수(`DOPRI5`/`JFNK`), `query_capabilities_v2` `has_events=True, request_dense_output=False`(`status=4, refusal=16`) 전수 차단.
  4. `nonfinite_rhs`: `DOPRI5`/`TSIT5`/`RODAS5P`/`BDF`/`JFNK` 전 메서드에서 `t=0` 및 적분 도중 `NaN`/`Inf` 전수 fail-closed, 오수락 `0`.
  5. `unauthorized_fd_jvp_permissions`: `FUNCTION_ONLY`(`MOSAIC_DERIV_FORBIDDEN`)에서 암시적/JFNK/콜백 도함수 거부(도함수 콜백 호출 `0`회), `PROVIDED_ONLY`에서 무-Jacobian 암시적/무-JVP JFNK/비자율 `time_derivative` 누락(`RODAS5P`/`BDF`) 차단 및 `query_capabilities_v2` `regime=2`에서 `status=5`, `refusal=6/7`, `fd_fallback_active=False` 확인(권한 위반 `0`).
  6. `online_learning_bounded_rollback`: 파이썬 `OnlineLowRankAdapter` 콜드스타트 `0`, 40회 유계 수락, 과대 학습률 발산 시 `accepted=False`/`"rolled back"` 및 가중치 비트 복원, `NaN` 타깃 거부 및 가중치 불변; 네이티브 `mosaic_native_factorial_driver --inject-fault stale_cache`에서 `aux_proposals_rejected>=1`, `adapter_rollbacks>=1`, `fallbacks>=1`, 정상 101출력 복구.
- **R10 (계약 동결 및 후속 연결):** `benchmarks/run_recovery_cpu.py`와 `tests/test_recovery_cpu.py`를 P03 산출물로 고정하고, 발견된 스키마/타이머 한계(인라인 `stages` 미배출 on `*_DENSE`, plain 시간 실행 지문 미배출, C++ 내부 `linear_algebra_ns` 미노출)를 후속 P04/P06/P08/P11/P12에 인계한다.

## C1–C10 · 구현·검증 기록

- **C1 (기준선 및 참조 해시):** `HEAD=3fa528d1475c8f7fc34b99a0a241290781089973`, `TREE=6f0f2e78582970474e073102b44ed4c5ca3db61c`. 교정/확인 참조 각 8개 SHA-256 일치 및 중복 `0`건 확인. NVMe 여유 ~215.9 GB(watch, 200 GB 기준 상회), HDD 여유 ~486.8 GB.
- **C2 (격차 진단):** 1차 실행에서 `select_route_error_only`가 미교정 Brusselator(`RODAS5P_BANDED` 초기 `e_wrms=1.59e-4 > 1e-4`)에 대해 `None`을 반환하던 설계 허점과, `step_audit_jsonl.hpp`의 `*_DENSE` 인라인 `stages` 부재로 P02가 `missing_dense_coefficients`를 보고하는 실제 스키마 차이를 포착했다.
- **C3 (계약 및 코드 수정):** `benchmarks/run_recovery_cpu.py`에서 (1) `best_feasible_for_calibration` 계층을 추가하고(여전히 시간 정보 0참조), (2) 원시 `*_DENSE` 원장의 P02 거부 결과를 `schema_findings`에 정직하게 보존하면서 동일 셀·허용오차의 클립 경로(`DOPRI5`/`TSIT5`)를 P02로 직접 재검증하도록 보강했다. 타 소유 경로(`cuda/`, `CMakeLists.txt`, `cpp/`, `include/`, `src/`, `build-verify/`, `EXECUTION_STATE.json`, `DAG.json`, `AGENTS.md`)는 미변경.
- **C4 (최종 산출물 SHA-256):**
  - `benchmarks/run_recovery_cpu.py`: `873387472df0a807f4085e8e9e540e4bed0ce1f6e154755c2ec5e77c39200371`
  - `tests/test_recovery_cpu.py`: `9ebe0924b1cd70d13ff7b0f67e145cbe7abb0f08d4bda94a7d0c96a738393e5d`
  - `research/production_recovery_20270101/P03/CPU.json`: `f5fd4ac0e71ee8bcdf671a6b45934fc872b9529f993882be38b74c09f5149ab9`
  - 바이너리: `mosaic_cohort_cowork_v10p` `f67d788c...`, `mosaic_native_factorial_driver` `7aff2cde...`, `weaveode_poly_cpu_backbone_test` `ac0dacc1...`, `_native.cpython-312-x86_64-linux-gnu.so` `f14a8a4d...`.
- **C5 (교정 12셀 결과):** 12/12 통과, 3회 경로 선택 전원 유효(`RODAS5P_BANDED` 6건, `TSIT5` 1건, `DOPRI5` 5건), 허용오차 축소 `0~1`회(`tau=1e-8` Brusselator 및 Allen–Cahn 3셀에서 1회 10배 축소), 기준 E 비율 `1.0000~1.0778 <= 1.25`, 101점 재구성 오차 `0.00 ~ 2.78e-15`, `schema_findings=6`건(비강성 `*_DENSE` 인라인 스테이지 미배출, 클립 직접 P02 6/6 통과).
- **C6 (S04 확인 격자 12셀 · 21 API · 12 문제 결과):**
  - S04 확인 격자 12셀(읽기 전용, 정책 튜닝 미사용): 12/12 통과, 기준 E 비율 `1.0000~1.0778 <= 1.25`, 101점 재구성 오차 `0.00 ~ 2.66e-15`, `schema_findings=6`건(클립 직접 P02 6/6 통과).
  - API 21조합(`7 메서드 × 3 입력 모드`): 21/21 통과.
  - S04 12 CPU 문제: 12/12 통과 (`LAWSON`은 원장 미연결로 `false_acceptances=null` 정직 유지).
- **C7 (회귀·독립 CLI 검증):**
  - `pytest -q -p no:cacheprovider tests/test_recovery_cpu.py tests/test_shared_numerics.py`: **10 passed in 15.81s** (`pytest_recovery_cpu.log`, SHA-256 `4e1d513d47af61c2fe87a6359aa426a8812cb65bd1f92d937f52fdca02fc9956`).
  - `tools/replay_recovery_evidence.py fingerprint --ledger .../cal_c0_1e-06.jsonl`: `step_count=136`, `ba7dce1704cf13f169986947145da47d7fd85db0d2d69a96ff580ffd2dcf915f` (`p02_cli_fingerprint_check.json`, SHA-256 `f556046a32531a8c3fc5b455dbe1eb396a41fa549609e1616f86a2fad4e506f8`).
  - 실행 로그 `run_recovery_cpu.log` SHA-256 `64b960aea8d13ffc433a212c6b586cfc56c5630c83b148af9ba315b2ffb79fcc`, 총 원장/출력 파일 **108개** HDD 보관(`/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P03/ledgers`).
  - 총 감사 스텝 `23,911`, 오수락 `0`, 도함수 권한 위반 `0`.
- **C8 (미검증·제한 사항):** 후보 A 시간 실행 `MOSAIC-STEP-FP-V1` 미배출(`timed_internal_step_count=null`), `*_DENSE` 원시 원장 인라인 `stages` 부재(`stages_sha256` 사이드카 미검증), C++ 내부 `linear_algebra_ns`/`callback_ns` 미노출(`null`), `LAWSON` 원장 미연결(`null`), `poly_session` `branch_det_sign` 미배출, GPU/CUDA/NVRTC 경로는 P05 범위.
- **C9 (재현 명령):**
  ```bash
  set -o pipefail
  export PATH="/usr/local/cuda-13.5/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  .venv/bin/python -B -m benchmarks.run_recovery_cpu \
    --out-dir /media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P03 \
    --summary research/production_recovery_20270101/P03/CPU.json
  .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_recovery_cpu.py tests/test_shared_numerics.py
  .venv/bin/python -B tools/replay_recovery_evidence.py fingerprint \
    --ledger /media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P03/ledgers/cal_c0_1e-06.jsonl
  ```
- **C10 (판정):** P03 기술 수락 기준 충족(`"status": "achieved"`), `NODE_CLOSEOUT.json`은 부모 독립 심사 및 커밋 SHA 확정 후 작성. 전체 릴리스 판정은 `HOLD` 유지.
