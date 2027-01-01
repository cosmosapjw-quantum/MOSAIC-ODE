# P12 독립 최종 감사 보고서 (`INDEPENDENT_REVIEW.md`)

- **판정:** **`PASS_WITH_NOTES`** (`BLOCKER 0`, `MAJOR 0`, `HOLD` 유지 · 자동 승격/출시/실행 권한 없음)
- **검토 모드:** 읽기 전용 독립 감사 (저장소 무변경: 기존 `AGENTS.md`, `EXECUTION_STATE.json` 외 clean; 산출물 `/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P12/`)

## 1. 핵심 독립 재현 결과

- **`P06` 이후 무효화 0건 & 불변성:** `git diff 72f6a08..e7cf913 -- cpp/ include/ cuda/ src/ setup.py pyproject.toml CMakeLists.txt` 공백(`HEAD`까지 동일). `DAG.json` SHA-256 `14dc8f8bfacca6c094bb556c08f2ab24f40b752226ed4654fae51d0d2a3096bc` 일치. `S01`–`S10`/`Q` 디렉터리 변경 0줄, `Q` 노드 체크섬 `105/105`·SSOT `11/11`·공유 SSOT `28/28` 통과, `validate_mosaic_shared.py --self-test` (`locked=28, negative_tests=7, HOLD`), `validate_mosaic_v10q.py` (`nodes=10`) 통과.
- **전체 빌드/테스트 재생:** `ctest --test-dir build-verify` **10/10** (`0.06s`), `ctest --test-dir build-cuda-verify` **25/25** (`22.94s`), `pytest -p no:cacheprovider -q` **439 passed, 125 subtests passed** (`192.21s`, P06 외과적 패치 후 미실행됐던 전체 pytest 마감 완료).
- **원시 증거 독립 재생 (`tools/replay_recovery_evidence.py`):**
  - `verify-s10`: `passed=true`, `HOLD`, `promotion_refused=true`, `s06_admissible_any_both=[]`, `cold_confirmation_processes_launched=0`, 구형 `Q` `29,900`행 `null`/`unverified` 보존.
  - `verify-cal0`: `passed=true`, `408` shadow 스텝(`136×3`), `303` 출력(`101×3`), 오수락 `0`, ODE 원식 재생 완료, `cfd84103` 시간 실행 지문 미배출(`timed_* = null`).
  - 스폿 검증: `P03` (`cal_c0_1e-06` `fp=ba7dce17...`, `s04_confirm_c0_1e-06` `dim=512` ODE 재생 `136/136`·오수락 `0`·`fp=ed0cbd30...`), `P06` (`ROUTING.json` `74c6ed55...`, `cal0_serial_gpu.jsonl` `fp=36126205...` 일치), `P07` (`result.json` `7e7a7181...`, `b_conservative_max=0.031891` 재계산 일치), `P04` (`external_raw_72.json` `9c154cd5...`, `72`키 `3/33/36/0/0`), `P08` (`run2/freeze_manifest.json` `f408cdc0...`, 동결→보류 시각 순서 일치, `cal`/`holdout` `0/12`, 확인 실행 `0`, `verify_loco_design(..., require_pi95_recomputation=True)` 양 블록 `1/11` 통과).
- **독립 트리 외 wheel 설치·`S01` 복귀 리허설:** `P11` `cp312`(`e2875a7e...`, `_native` `8b587e54...`) 및 `S01` 복귀 wheel(`66d35064...`, `_native` `73e1939a...`) 재해시·격리 설치(`PYTHONPATH=""`, `python -B -I`, HDD cwd) 완료. `DOPRI5`(`7.674e-11`), `RODAS5P`(`1.290e-12`), `case_id=0` `flags="B"`(`136`스텝, `y_sha256=4f397ace...`, `fp=fcbce0a6...`, `false_acceptances=0`) 전수 재현 및 `P11 ↔ S01` `max_abs_diff=0.0` 비트 동일 확인. `replay_receipt.json` 발행(`issuer="mosaic-p12-independent-auditor"`, 파일 SHA `00fc110f...`, `receipt_sha256=07cda288...`, `verify-package` `distinct_issuer=true`, `distinct_receipt_hash=true`). 임시 `target/`/`tmp/`/`p11_case0.npy` 정리 완료.
- **릴리스 평가기 (`evaluate_recovery_release.py`):** 기본 `HOLD` `rc=0, passed=true, package_replay_verified=true` (`full_production_single_ivp_cold_gpu=HOLD_NOT_QUALIFIED`, `cpu_scoped_rc_candidate=ELIGIBLE_FOR_HUMAN_SCOPED_RC_REVIEW_UNDER_HOLD [automatic_rc=false]`, `gpu_companion_device_numerics_only=NOT_PROMOTED_TO_GPU_RC`). 음성 테스트 `--requested-decision PRODUCTION_RELEASE` → **`rc=1`, `production_release_rejected_missing_prerequisites`** 거부 확인.

## 2. 발견 사항 및 기 공시 한계 (비차단)

- **신규(MINOR) `case0` 제어기 미세 차이:** `P11`/`S01`/`P06`의 `solve_ivp_mosaic(case_id=0, flags="B")`는 `integrated_driver.cpp:3130` 인라인 `RODAS5P` 루프(`4f397ace...`, `fp=fcbce0a6...`)를 타고, `P03` `s04_confirm_c0_1e-06.bin`(`87b01b49...`, `fp=ed0cbd30...`)은 `cohort_cowork_v10p` `Rodas5pWorkspace`를 타므로 최대 `3.23e-08`(`t=0.1`) / `4.74e-10`(`t=10.0`) 차이가 발생함(양쪽 모두 `0-Radau.npy` 대비 `2.12e-06` 이내, `136`스텝, 오수락 `0`; `replay_receipt.json`에 해시를 분리 기재함).
- **신규(INFO) `P07` 원시 경로:** 실제 파일은 `P07/result.json`(`raw/` 하위 폴더 없음).
- **기 확인(MINOR) `P11/PACKAGE.json`:** `cp311` `host_scipy.reason` 마지막 줄 절단(원인은 `P11/THEORY_R1_R10_KO.md` 명시).
- **기 공시 제한 보존:** `racecheck` 시간 초과(`P05` 300s / `P06` 120s), `ERK2D` `missing_dense_coefficients`, `P04` 외부 미가용 `36/72`(광범위 우월성 금지), Python `3.11`/`3.13` 오프라인 `_native` ABI 한정(`torch`/`scipy` 부재), `P07`/`P08` `short_window_*` 단기 공유 호스트 시간대, 구형 `Q` `29,900`행 `null`/`unverified`, 및 `P03`–`P08` 선행 경미 메모 일체 보존.
