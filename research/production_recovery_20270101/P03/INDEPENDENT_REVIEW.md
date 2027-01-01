# P03 독립 심사 보고서 (`mosaic-independent-review`)

- **판정:** **`PASS_WITH_NOTES`** (`BLOCKER 0`, `MAJOR 0`, `MINOR 4`, `INFO 2`)
- **심사 범위:** `MOSAIC-RECOVERY-20270101` P03 (`강화된 CPU와 API의 수치 인증`), 읽기 전용 감사 (저장소 무변경, Subagent D의 CUDA/CMake/P05 경로 미접촉).

## 독립 검증 결과

1. **엄격 JSON·무결성·해시 결속:** `P03/CPU.json` 중복 키·`NaN`/`Inf` 없음(`strict_json_ok=True`), `id="P03"`, `status="achieved"`, `HEAD=3fa528d1...`, `TREE=6f0f2e78...`, 부모 영수증(`P01: 958bba45...`, `P02: 58eaaa6c...`), 바이너리 4종(`f67d788c...`, `7aff2cde...`, `ac0dacc1...`, `f14a8a4d...`), 스크립트·문서 해시, 교정/확인 참조 각 8개(중복 0), HDD `ledgers/` 108개 및 로그 3종 SHA-256이 디스크와 전원 일치했다.
2. **참조 격리:** `s04_confirmation_grid_12cells`에서 `selector_run=false`, `used_for_policy_tuning=false`, `confirmation_used_for_policy_tuning=false`를 확인했고 확인 격자는 정책/선택기 튜닝에 사용되지 않았다.
3. **기준 E 및 수렴 차수 독립 재계산:** 원본 `.bin`/`.npy`에서 전역 상대 L2와 성분 정규화 최대 RMS를 독립 재계산해 교정 12/12(`max_ratio=1.077761`, `max_d/tau=8.991739e-03`, 2,103스텝), 확인 12/12(`max_ratio=1.077788`, `max_d/tau=8.990722e-03`, 2,169스텝) 통과 및 총 감사 스텝 `23,911`건 일치를 확인했다. 매끄러운 5차 수렴(파이썬 `DOPRI5=5.0033`, `TSIT5=4.9403`, `RODAS5P=5.0240`; C++ `5.2563/5.4021/4.9509`)이 강성 Prothero–Robinson(`λ=-10..-10000`, 최저 차수 `0.3594`)과 분리돼 `>=4.8`을 충족한다.
4. **P02 CLI 직접 재생 및 스텝 지문:** `cal_c0_1e-06.jsonl`의 `MOSAIC-STEP-FP-V1` 지문이 `ba7dce1704cf13f169986947145da47d7fd85db0d2d69a96ff580ffd2dcf915f`(136스텝)으로 일치했다. `cal-2`/`cal-3` 클립(`DOPRI5`/`TSIT5`) 및 `cal-0 1e-06` 원장에 대해 `verify-ledger` CLI가 전원 `rc=0, passed=True, acc=aud=uniq, fa=0, out=101, errs=[]`로 통과했고, 미클립 `*_DENSE` 6셀은 오직 `missing_dense_coefficients`로만 거부됨을 확인해 숨겨진 수락 결함이 없음을 입증했다.
5. **회귀 시험 및 코드 감사:** `pytest -q -p no:cacheprovider tests/test_recovery_cpu.py tests/test_shared_numerics.py` → `10 passed in 13.82s`. `benchmarks/run_recovery_cpu.py`에서 선택기 타이밍 엿보기, 네이티브 선형대수 시간 가공 분할, 무음 GPU/FD 폴백, 모의 음성 API 시험은 발견되지 않았다.

## MINOR / INFO 메모

- **[MINOR-1] 선택기→교정 경로 미연결:** `cal-2 tau=1e-04`(`TSIT5` vs `DOPRI5_DENSE`) 및 `cal-3` 3셀(`DOPRI5` vs `TSIT5_DENSE`)에서 `_run_3call_selector` 선택 결과와 실제 교정된 고정 `native_route`가 다르다. P06/P09 자동 선택 동결 시 연결이 필요하다.
- **[MINOR-2] 기준 E의 `a == c` 대조:** 현재 `criterion_e`는 동일 바이너리의 `plain`(`a`) 대 `shadow`(`c`)를 비교하므로 `ratio ≈ 1.0000`을 이종 후보 B 비교로 해석해서는 안 된다(P04/P05에서 B와 비교).
- **[MINOR-3] `rej_recovery_decay` P02 옵션 및 메타 보강:** `meta_for_p02`는 후보 A stderr에 없는 해시/정책 메타를 전달하고(P02는 디스크 파일 자체를 재해시), `rej_recovery_decay`는 `require_traj_sha256=False` 및 바이너리 경로 미지정으로 호출됐다(`step_oracle` 원식 재생은 별도 통과).
- **[MINOR-4] 부분 원장 미생성 경로:** `stale_cache` 오류 주입과 분리된 Prothero–Robinson 표는 스텝 원장을 재생하지 않았다.
- **[INFO-1] 정직한 공개 한계:** 후보 A 시간 실행 지문 미배출(`timed_internal_step_count=null`), 미클립 `*_DENSE` 인라인 `stages` 미배출(`stages_sha256` 미검증), C++ `callback_ns`/`linear_algebra_ns` 미노출(`null`), `LAWSON` 원장 미연결(`null`), `poly_session` `branch_det_sign` 미배출은 후속 노드에서 승계·해소해야 한다.
- **[INFO-2] 병행 작업트리 및 마감:** `NODE_CLOSEOUT.json`은 커밋 SHA 확정 후 작성 예정이며, 작업트리에는 Subagent D의 CUDA/CMake 변경분이 공존한다(P03 CPU 바이너리는 `HEAD` 기준 해시와 일치).
