# P02 · 독립 판정기와 원장 결속 (R1–R10 / C1–C10)

**상태:** `achieved` (독립 심사·커밋 SHA 결속 전 `NODE_CLOSEOUT.json` 미작성, 배포 판정 `HOLD` 유지).

## R1–R10 · 이론 및 검증 설계

- **R1 (검증 대상과 범위):** `MOSAIC-RECOVERY-20270101`의 P02 목표는 요약 JSON 불리언이나 자기증명 영수증을 신뢰하지 않고, 원시 원장(`.jsonl`), 호스트 출력(`.bin`/`.npy`), 참조 궤적, 메타데이터, LOCO 설계, Section F 확인 통계, 패키지 영수증을 원본 바이트에서 독립 재계산하는 읽기 전용 판정기를 구현·검증하는 것이다.
- **R2 (기존 근거와 격차):** 기준 `877a16d7b2c4413a9e2263780d4467ab40c1ae61` (tree `df44627152d479e79826a863c1d51aa311dd9b7e`)의 `benchmarks/step_oracle.py`, `benchmarks/qualification.py`, `benchmarks/recovery_loco.py`, `tools/validate_mosaic_shared.py`, `tools/validate_production_recovery.py`는 개별 모듈로 분산돼 있었다. 특히 원 시간 측정(`cal0`의 `cpu-abstain.json`, `serial-gpu.json`, `probe.json`)은 내부 스텝 지문을 배출하지 않으므로 별도 shadow 원장의 408스텝·0 오수락만으로 원 시간 실행 내부의 모든 스텝 일치를 단정할 수 없고 `timed_internal_step_count=null`, `timed_false_acceptances=null`로 남겨야 한다. 과거 Q의 누락 29,900행도 `null`/`"unverified"`로 유지한다.
- **R3 (정의·형식·결속 규약):**
  - 엄격 JSON 파서: `object_pairs_hook`으로 모든 중첩 수준의 중복 키를 거절하고, `parse_constant`로 `NaN`/`Infinity`/`-Infinity`를, 재귀 `math.isfinite` 및 `json.dumps(..., allow_nan=False)`로 `1e500`형 부동소수 오버플로를 거절한다. `bool`이 `int`/`float`로 위장되는 것을 차단한다.
  - 경량 스텝 지문(`MOSAIC-STEP-FP-V1`):
    - 초기값: `h_0 = SHA256(b"MOSAIC-STEP-FP-V1\x00")` (32B).
    - 단계 프레임(`64 + 8*dim` B): `h_k (32B) || uint64_le(step_id) || float64_le(t0) || float64_le(t1) || uint64_le(dim) || float64_le[dim](y1)`.
    - 갱신: `h_{k+1} = SHA256(frame)`, 최종 64-hex 소문자 문자열. IEEE-754 비트(부호 있는 0 포함)를 보존하며 C++ `memcpy` + `detail_sha256`와 바이트 단위로 대응하도록 설계했다.
  - 출력 101점 재구성: `t0` 초기값, 클립된 오른 끝점(`|t1 - t_query| <= endpoint_tol`), 또는 미클립 구간의 `DOPRI5`/`TSIT5`/`RODAS5P`/`BDF`(Nordsieck `s = theta - 1`)/명시 `dense_coeffs` 다항식으로 재구성한다. 내부 구간에 dense 계수·스테이지가 없으면 선형보간으로 대체하지 않고 `missing_dense_coefficients`로 즉시 거절한다.
- **R4 (경쟁 가설과 독립성):** 기존 `step_oracle.py`나 `qualification.py`를 import해 래핑하면 공통 버그가 전파된다. 따라서 `tools/replay_recovery_evidence.py`는 `benchmarks.*`, `tools.validate_mosaic_shared`, `tools.validate_production_recovery`를 전혀 import하지 않으며(AST 시험으로 강제), 표준 라이브러리 + NumPy + SciPy만으로 모든 판정을 독립 구현한다.
- **R5 (유도 및 수락 등가성):**
  - 원장 결속: `accepted == audited == unique > 0`, 선언된 오프셋 기준 `offset..offset+N-1` 단조 순서, 시간·상태 연속성, 원식 RODAS5P 대역 재생(선택적 `rhs`/`rodas_W_banded`), 지문 일치 시에만 `timed_internal_step_count` 확정.
  - LOCO 설계: `x = log10(dim) + log10(t_span) - log10(tau)`의 인과 공변량만 허용(`accepted_steps` 사후 공변량 금지), `(cell_id)`, `(cell, route)`, 설계 튜플, `(kernel_family, route, x)` 복제 및 동일 목표 튜플 복제를 거절, `frozen_folds`의 SHA-256·자기 누수(`held in train`)·자유도·holdout 재적합을 차단한다.
  - Section F 확인 통계: 12셀 × 15쌍 = 180쌍(3시간대 × 5쌍/셀, 짝수 `AB`·홀수 `BA`), cold 시 360개 고유 PID 및 정규화(`resolve`)된 360개 고유 JIT 캐시 경로, S06/P08 `gate_passed is True` 사전 게이트, PCG64 seed `20261214` 10,000회 셀 내 복원추출 선형 보간 2.5%/97.5% CI(`ratio_lo > 1`, `log_lo > b`), 3개 모델 점추정 `>= 1`, `3^3 = 27` 시간대 동기화 재표본 로그 2.5% `> 0`, `AB`/`BA` 평균 로그 이득 `> 0`, 분할 항등식(`0.5*B + 0.25*G + 0.25*A = (8/15)*AB + (7/15)*BA`)을 반올림 전에 검산한다.
  - 패키지 영수증 분리: `issuer`(대소문자 무시 비교), `receipt_sha256`, 파일 SHA-256이 패키지 원본과 독립 재생 영수증 간에 모두 달라야 하며 `package_receipt_sha256`, `candidate_sha256`, `wheel_sha256`, `sdist_sha256`가 정확히 결속돼야 한다.
- **R6 (독립 반례군):** 미세 내부 스텝 `1e-12` 변조(`y1`/`t1`, 연속성 은폐 포함), 중복 `step_id`, 중복 JSON 키, `NaN`/`Infinity`/`-Infinity`/`1e500`, 잘못된 장치 ID/이름/UUID/SM, 복제 LOCO fold·자기 누수·사후 재적합, GPU 성공을 가장한 내부 CPU 폴백, 잘못된 분모, 패키지 자기증명, 실패한 S06/P08 게이트 뒤 확인 실행, Q 29,900행 위조, cold PID·JIT 캐시 경로 재사용(별칭 포함), 무권한 도함수 모드(`FUNCTION_ONLY`/`PROVIDED_ONLY`)의 13개 범주와 요약 불리언 거짓 진술을 반례군으로 동결했다.
- **R7 (판별 계산과 실측 오버헤드):** 실제 `cal0` `cpu-abstain-shadow.jsonl`(136스텝, `dim=256`, 총 287,232 B)에서 `MOSAIC-STEP-FP-V1` 파이썬 비용을 20회 반복 측정했다.
  - 사전 파싱된 float64 버퍼(C++ 핫루프 프록시): 전체 `199.00 us`, 스텝당 `1.46 us` (CPU 기준 실행 5.92 ms의 약 3.36%, 네이티브 C++ 구현 시 추가 축소 예상).
  - JSON dict 검증 포함 파이썬 전체 경로(오프라인 감사 측): 전체 `10,354.15 us`, 스텝당 `76.13 us`.
  - 실제 `cal0` 3개 shadow 원장(408스텝, 3×101=303출력)의 독립 RODAS5P 대역 방정식 재생까지 총 `2.07 s`(CPU 1스레드).
- **R8 (판정과 권한 분리):** 합성 양성 fixture는 `"synthetic": true`를 필수 표기하며 판정기는 항상 `synthetic_only=true`, `release_eligible=false`, `release_authority=false`를 반환한다. 본 판정기 자체는 어떤 경우에도 단독 출시·캠페인 실행 권한(`launch_authority=false`, `release_authority=false`)을 발급하지 않는다.
- **R9 (교란과 한계):**
  - `cfd84103` `cal0` 바이너리는 `step_fingerprint`를 배출하지 않으므로 시간 측정 실행의 내부 스텝 수와 오수락은 `null`로 남긴다.
  - `S06/COST.json`과 `S10/RELEASE_DECISION.json`은 요약 JSON과 상호 SHA-256만 Git에 보존돼 있어 본 재생에서는 `raw_step_ledgers_replayed=false`로 기록한다.
  - `cal0` 원장에는 `derivative_policy` 필드가 아직 기록되지 않아 해당 과거 파일 재생 시에는 정책 필드 부재 허용 모드로 검증했다(신규 P03/P06 원장에서는 명시 정책 검사 적용).
- **R10 (계약 동결):** `tools/replay_recovery_evidence.py`의 CLI(`verify-s10`, `verify-cal0`, `verify-ledger`, `verify-package`, `fingerprint`)와 import API(`verify_ledger_and_outputs`, `verify_loco_design`, `verify_confirmation_stats`, `verify_package_receipt`, `compute_step_fingerprint`) 및 `MOSAIC-STEP-FP-V1` 규약을 후속 P03/P05/P06/P08/P10/P11/P12의 입력 계약으로 고정한다.

## C1–C10 · 구현·검증 기록

- **C1 (기준선 확인):** `git status --short --branch` (`AGENTS.md`, `EXECUTION_STATE.json` 보존), `git research status` (NVMe 216.3 GB, HDD 491.0 GB), `DAG.json`, `THEORY_KO.md`, `S10/RELEASE_DECISION.json`, `S06/COST.json`, `cal0` 원시 파일 구조, `step_audit_jsonl.hpp` 및 `evaluate_dense` 수식 확인.
- **C2 (격차 최소화):** `cal0`의 `serial-gpu-shadow.jsonl`은 `stages_sha256`/`f0`/`err_or_delta` 없이 `y0`/`y1`/`h`/`t0`/`t1`만 보유함을 확인하고, 클립 끝점 재구성 + 독립 RODAS5P 대역 방정식 재생으로 모두 검산 가능하도록 설계.
- **C3 (계약 고정):** `MOSAIC-STEP-FP-V1` 프레임, 엄격 JSON 파싱(오버플로 `1e500` 포함), 4종 검증 API와 합성 격리 가드 정의.
- **C4 (최소 구현 및 독립 심사 보강):** 독립 단일 모듈 `tools/replay_recovery_evidence.py` 작성 (수정 후 SHA-256 `5f6b051b10e22b5ffa1312635d28a4de0cc0d6d3db063ecf8a61e74c11705181`). 기존 `cpp/`, `include/`, `cuda/`, `build-verify/`, `EXECUTION_STATE.json`, `DAG.json`, `P01/` 미변경.
- **C5 (독립 검토 5 MAJOR + 5 MINOR 전수 수정):**
  - MAJOR-1: `meta.step_fingerprint` 부재 시 `expected_step_fingerprint`만으로 `timed_internal_step_count`/`timed_false_acceptances`를 확정하던 우회 제거(`require_timed_fingerprint` 추가).
  - MAJOR-2: `binary_sha256`/`traj_sha256`/`reference_sha256` 64-hex 엄격 검증, `binary_path` 제공 시 `meta.binary_sha256` 필수 대조, `meta.reference_sha256`↔디스크 교차검산, 기본 `require_traj_sha256=True`, `require_binary_bytes`/`binary_bytes_hashed` 추가.
  - MAJOR-3: `time_band`를 `blk // 5` 또는 SHA-256 잠금 `preregistered_band_map`에 강제 결속해 셀 내부 재배치(`blk % 3`) 우회 차단.
  - MAJOR-4: NFKC·제어/제로폭 문자 제거·공백 정규화·`casefold` 및 중첩 `issuer/publisher/signer/author/org` 재귀 비교, `rep.receipt_sha256 == pkg_file_sha` 차단, 파일 경로 호출 시 `package_file_sha256` 결속 필수, `replay.outputs` 비공백 64-hex 맵 필수.
  - MAJOR-5: LOCO 근사 복제(공변량 상대오차 `<= 1e-6`, 목표 벡터 상대오차 `<= 1e-9`) 차단, `calibration_rows` 선택 인자와 `pi95_recomputed` 명시, `require_pi95_recomputation` 추가.
  - MINOR-1~5: 음수 카운터/비-bool 플래그 거절 및 `meta`/`counters`·`derivative_mode_used`/`deriv_mode` 독립 검사(선언된 `meta.derivative_policy`는 `expected_derivative_policy=None`이어도 적용); 혼합 궤적 포함 모든 클립 끝점 `uint64` 비트 동일성(`-0.0`/`+0.0`), `t_end` 초과 후행 스텝 거절, 기본 `continuity_tol=0.0`; `verify_cal0_archive`의 `plain_meta.step_fingerprint` 일치 검증; 확인 GPU 팔 필수 비폴백 필드(`companion_loaded`, `launch_count`, `fallback_count`, `cpu_fallback`), 엄격 `int` `outputs`/PID, `overall_ratio`/`ratio_ci95` 요약 대조; 부분 오라클(`rodas_W_banded=None`) `ode_equations_replayed=False`/`None`, `frozen_folds` 내 `NaN`의 구조화 오류 처리, `verify_loco_design` 반환값에 `synthetic_only`/`release_eligible=False` 추가.
- **C6 (실제 보존 증거 재생):**
  - `verify-s10`: `S10`/`S06` SHA-256 결속 일치, `HOLD` 유지, 승격 거절, Q 29,900행 `null`/`unverified` 확인 (`/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P02/s10_replay.json`).
  - `verify-cal0`: 3개 shadow 원장 408스텝·3×101=303출력 `uint64` 비트 동일·연속성 비트 동일·오수락 0, `max_replayed_bwd_err <= 2.50e-16`, `max_replayed_wrms <= 0.6515`, `probe` 인계 연속성 OK, 원시 디렉터리 mtime/크기 불변 확인 (`/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P02/cal0_replay.json`).
- **C7 (종합 시험·회귀):** `tests/test_recovery_attest.py` (수정 후 SHA-256 `42fe46ea2f56fa11c2167caf32ff33e4933c6471fae78f707a56e43ae73607eb`, 5 MAJOR + 5 MINOR 전 재현기 포함) **30 passed in 2.98s** (변조 검출 100%, 정상 fixture 오탐 0).
- **C8 (B-suite 회귀):** `tools/validate_production_recovery.py` PASS (`HOLD`, `launch_authority=false`, `release_authority=false`), `.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_recovery_*.py tests/test_shared_cost_runner.py tests/test_shared_release.py` **71 passed, 112 subtests passed in 4.27s**.
- **C9 (남은 과제):** C++/CUDA 측 `MOSAIC-STEP-FP-V1` 실제 배출 및 비용 청구는 P03/P05/P06 범위이며, 부모 에이전트가 독립 diff review 수행 후 정확한 commit SHA로 `NODE_CLOSEOUT.json`을 작성한다.
- **C10 (판정):** P02 기술 수락 기준 충족(`"status": "achieved"`), 전체 릴리스 판정은 계속 `HOLD`.
