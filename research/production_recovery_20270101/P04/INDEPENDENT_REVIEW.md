# P04 독립 검토 결과 (`mosaic-independent-review`)

- **판정:** **`PASS_WITH_NOTES`** (차단 결함 0건, 읽기 전용 독립 검산 완료)
- **검토 대상:** `MOSAIC-RECOVERY-20270101` / `P04` (`외부 솔버의 동일 오차 대조`)

## 검증 일치 항목
- **엄격 JSON 파싱:** `EXTERNAL.json`, HDD `external_raw_72.json`, 72개 `.jsonl` 원본 전수 통과(중복 키·`NaN`/`Inf` 0).
- **SHA-256 결속:** `EXTERNAL.json`(`2d94b3e7...`), `external_raw_72.json`(`9c154cd5...`), `cvode_shared_driver`(`dc166dbe...`, S08 동일), `build-verify/mosaic_cohort_cowork_v10p`(`2548abf5...`), `P03` 영수증(`6c6b68e1...`), 참조 `.npy` 8종, `radau_decsol.f`(`dfb5925c...`), `LICENSE_HAIRER`(`f46c4e2d...`) 전수 일치.
- **72키 분모·원시 로그:** 고유 72키(`matched=3, unmatched=33, unavailable=36, timeout=0, failed=0`), HDD JSONL 72건 해시 및 이벤트 전수 일치. `scipy_dop853:brusselator:2048:{1e-4,1e-6,1e-8}` 모두 `returncode=0`, `43.66–45.21s` 종료(`unmatched`, H1 지지).
- **비교군 분리·라이선스·거버넌스:** 6개 비교군 어댑터 vs 설치 vs 로컬 소스 분리 확인(`hairer_radau5` BSD-3-Clause, `diffsol` MIT, `vigilode` MIT; S08 `vigilode` 오표기 정정). `feeds_policy_learning=false`, `gpu_superiority_claim_allowed=false`, `broad_superiority_claim_prohibited=true`, `step_fingerprint_included_in_mosaic_time=true`.
- **기준 E·부트스트랩 독립 재계산:** `scipy_radau:brusselator:512:1e-04` **5.619×** `[5.496, 5.759]`, `2048:1e-04` **4.161×** `[4.090, 4.264]`, `sundials_cvode:gray_scott:2048:1e-04` **3.770×** `[3.666, 3.891]`. 나머지 69키는 모두 `speed_ratio=null`, `paired_timing=null`.
- **CVODE RHS 후방오차·P03 12/12 비트 동일성:** 4개 PDE `max_backward_error ≤ 1.215e-15`, 12셀 `output_bin_sha256`·`shadow_step_fingerprint`·`fp_steps==accepted_steps` 일치.
- **`unavailable` 36키 해시 보충 기입 감사:** 수정된 `run_recovery_external.py`(`4b8807f3...`)에서 `continue`-skip 버그 해소, 36개 해시 실제 원본 일치, 활성 36키 1차 실행(`9107d06d...`) 대비 무변조.
- **회귀 테스트:** `pytest -q -p no:cacheprovider tests/test_recovery_external.py tests/test_shared_external.py` → **17 passed in 2.59s**.

## 경미 불일치 및 비차단 참고 사항
1. `THEORY_R1_R10_KO.md` C7 표(67행): `sundials_cvode:gray_scott:2048:1e-04`의 S08 참고 부하 `load1≈28.5` → 동결 `S08/EXTERNAL.json` 실측 `load1≈24.5`(`24.00–24.96`)로 정정 완료.
2. `external_raw_72.json`은 보충 기입(`raw_log_sha256_backfill_note`)으로 제자리 갱신되었으며 활성 셀 무변조를 확인함.
3. 미가용 36키(`hairer_radau5`, `diffsol`, `vigilode`)는 라이선스 금지가 아닌 어댑터 미구현 및 NVMe 200 GB 경계 하 빌드 유예 때문이므로 `broad_superiority_claim_prohibited=true` 유지 필수.
4. 코드 위생 참고: `status` 분기의 명시적 `timeout==0 and failed==0` 검사, `run_cvode_adapter` `checkpoint_path` 연결, 단조성 가정 조기 중단, `cvode_shared_driver.c` 10행 주석(`--dump-rhs-y0` vs `--dump-rhs-stdin`), 도함수 권한·계측 경계 비대칭 지속 명시 권고.
