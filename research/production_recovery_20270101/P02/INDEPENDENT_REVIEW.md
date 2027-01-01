# P02 독립 검토 및 재검토 기록 (`MOSAIC-RECOVERY-20270101`)

- **역할:** `mosaic-independent-review` (읽기 전용)
- **검토 대상:** `tools/replay_recovery_evidence.py` (`5f6b051b10e22b5ffa1312635d28a4de0cc0d6d3db063ecf8a61e74c11705181`), `tests/test_recovery_attest.py` (`42fe46ea2f56fa11c2167caf32ff33e4933c6471fae78f707a56e43ae73607eb`), `research/production_recovery_20270101/P02/ATTEST.json` (`e62b879c545177d0a21e903b1636f0ba3922e740c613ddedfdd7ce400ab5b143`), `research/production_recovery_20270101/P02/THEORY_R1_R10_KO.md` (`9d21dabc4cb23b25b4556f3fec93114d04e12367aa199832134f30a1fd25de9d`)
- **1차 판정:** **`FAIL`** (MAJOR 5건, MINOR 5건, INFO 1건 — `tools/replay_recovery_evidence.py` `908fbe06...` 변조 탐지 우회)
- **최종 재검토 판정:** **`PASS_WITH_NOTES`** (BLOCKER 0, MAJOR 0, 비차단 MINOR/INFO 4)

## 1차 지적 및 2차 재검증 요약
- **MAJOR-1 (해결 확인):** `meta["step_fingerprint"]` 부재 시 `timed_internal_step_count`/`timed_false_acceptances`를 `null`로 유지하고 `require_timed_fingerprint=True`에서 `missing_timed_fingerprint`로 거절(`P1d`, `P12`).
- **MAJOR-2 (해결 확인):** `binary_sha256`·`traj_sha256`·`reference_sha256` 64-hex 검사, `binary_path` 지정 시 `meta.binary_sha256` 필수, `meta.reference_sha256` 디스크 대조, `require_binary_bytes=True` 강제(`P1a–P1g`, `N11`).
- **MAJOR-3 (해결 확인):** `time_band`를 `blk // 5` 또는 해시 잠금 `preregistered_band_map`에 결속해 셀 내부 라벨 치환 차단(`P4b`, `N5a–N5d`).
- **MAJOR-4 (해결 확인):** NFKC + `Cf`/`Cc`/`Cs` 제거 + 공백 축소 + `casefold()` 발행자 정규화(중첩 리스트·`issuer`/`publisher`/`signer`/`author`/`org`/`organization`), `rep.receipt_sha256 == pkg_file_sha` 차단, `package_file_sha256` 결속 및 `replay.outputs` 필수 64-hex 검증(`P5a–P5f`, `N6a–N6b`, `N6d–N6i`, `N18`).
- **MAJOR-5 (해결 확인):** 근접 복제 공변량(`tau*(1+1e-11)`, `1+1e-5`)·타깃 벡터 차단, `calibration_frozen`의 `pi95_recomputed` 명시, `require_pi95_recomputation=True` 및 `calibration_rows` 공급 시 위조 PI95 12/12 검출(`P6b–P6c`, `N17`).
- **MINOR-1~5 (해결 확인):** 부호 있는 0 비트 동일성(`P2a`, `N16`), 혼합 dense 궤적에서도 클립 끝점 비트 동일성 유지(`P9`), `t_end` 초과 후행 스텝 차단(`P2f`), `continuity_tol=0.0` 연속성(`P3e`), 음수·문자열·bool 플래그 및 도함수 카운터 은폐 차단(`P2b–P2e`, `N10`), `verify_cal0_archive` 내 `plain_meta["step_fingerprint"]` 불일치 검출(`P8`, `N7`), 확인 통계 GPU 비폴백·정수 `outputs`/`pid`·`overall_ratio`/`ratio_ci95` 검산(`P4c`, `P4d`, `P4k`, `N15`), 부분 오라클(`P10`) 및 `frozen_folds` NaN 안전 처리(`P11`).

## 실행 결과
- AST 무결성 통과(`benchmarks.*`, `tools.validate_mosaic_shared`, `tools.validate_production_recovery` import 0).
- `pytest -q -p no:cacheprovider tests/test_recovery_attest.py`: **30 passed in 3.35s** (전체 Suite B: **71 passed, 112 subtests passed in 4.27s**).
- `verify-s10`: PASS(`HOLD`, `promotion_refused=true`, `raw_step_ledgers_replayed=false`, Q 누락 29,900행 `null`/`unverified`, `release_authority=false`).
- `verify-cal0` (`--cal0-dir`, `--refs-dir`): PASS(408스텝 RODAS5P 방정식 재생, 303/303 비트 일치 출력, 오수락 0, `plain_step_fingerprint_matches_shadow=null`, `timed_*=null`, `cal0` 디렉터리 변경 0).
- `P02/ATTEST.json`: 엄격 JSON 및 SHA-256 5종 디스크 일치(`HOLD`, `release_eligible=false`, `release_authority=false`, `launch_authority=false`).

## 비차단 잔여 메모 (후속 노드 호출 계약)
1. `verify_ledger_and_outputs#L1277`: `timed_false_acceptances`가 출력 재구성/`t_end`/`traj_sha256` 검사 이전에 계산되어 `passed=False`인 일부 케이스(`P2a`/`P2f`/`P9`)에서 `0`이 남을 수 있다(호출자는 반드시 `passed` 및 `errors`를 함께 판정).
2. `N9`: `expected_derivative_policy=None`이고 `meta.derivative_policy`가 비어 있을 때 레코드 수준 `FUNCTION_ONLY`만 선언되면 메타 `fd_rhs_evals=99`를 건너뛴다(하위 호출자는 `expected_derivative_policy`를 명시 전달).
3. `N6c`/`N3`: 이종 문자(키릴) 동형 문자는 NFKC 범위 밖이며(해시 분리로 보완), 단일 비-null 타깃만 존재하는 행의 스칼라 일치는 `seen_target_vecs` 대상에서 제외된다.
4. P03–P12 운영 게이트 호출 시 `require_timed_fingerprint=True`, `require_binary_bytes=True`, `require_pi95_recomputation=True`(+`calibration_rows`), `require_package_file_sha256=True`(dict 모드), `expected_source_tree`, `expected_device`, `expected_derivative_policy`를 명시 전달한다.
