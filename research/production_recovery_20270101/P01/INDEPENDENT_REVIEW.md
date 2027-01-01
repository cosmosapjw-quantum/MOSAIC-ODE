# P01 독립 검토 기록 (Independent Review)

- **노드:** `P01` (`후보의 출처와 지원 범위`) · `MOSAIC-RECOVERY-20270101`
- **판정:** **`PASS_WITH_NOTES`** → 3건 MINOR 정정 반영 완료 (`BLOCKER=0`, `MAJOR=0`, `MINOR=3 fixed`, `INFO=2`)
- **검토 범위:** 읽기 전용 독립 감사 (`877a16d7` / `db020119` / `fcb714a3` 계보·파일 매핑, `CANDIDATE.json`, `THEORY_R1_R10_KO.md`, 런타임 진입점/ABI/권한 계약, 바이너리·wheel·로그 SHA-256 재해싱, Q 105 및 기존 원장 불변성, dirty 파일 격리)

## 확인된 핵심 사실 (Verified)
- **계보 및 안전성:** `db020119`와 `fcb714a3`의 공통 조상은 `56c7211`이며 `877a16d7`은 `db020119`의 후손이다. diff 파일 수(`51/23/71/118/136`)와 3개 교집합, `s06_*` 36개 파일 수가 모두 일치한다. `fcb714a3`의 역행 삭제(`has_io_error()`, `audit_relay`, `bdf_nordsieck.cpp` 비유한 RHS 실패 반환, `step_audit_jsonl.hpp` `isfinite`/`io_error_`, `pyproject.toml` `cuda` 마커, `verify_preproduct.sh` 가드, S01–S10 원장 25개 경로)는 후보 A(`877a16d7`)에 병합되지 않았다. `cpp/ include/ src/ cuda/ CMakeLists.txt setup.py scripts/ pyproject.toml` diff는 0이다.
- **실사용 경로 및 P06 이관 항목:** `integrated_driver.cpp:1688-1689`의 capability 덮어쓰기와 `:1696`의 고정 `TimeRange{5.0e6,2.0e7}`/`{2.0e6,8.0e6}`, 전체 궤적 커널 미호출(`rodas5p_brusselator_trajectory_host`/`erk2d_trajectory_host` 부재) 대 `cohort_cowork_v10p.cpp:1698` 및 `--probe-prefix-budget`(`:1804`, `5*(paid+u+init)<=4*a`) 차이를 확인했다.
- **해시·불변성·로그 일치:** 입력 `19/19`, 산출물 `7/7`, S01 복귀 wheel `3/3`(`S01/BUILD.json` 일치, 동반물 `0`), HDD 로그 `4/4` SHA-256/크기 전부 일치. Q SSOT `11/11`, Q `N01..N10` `105/105`, Shared `28/28`, 기존 `EXECUTION_STATE.json` 5종 모두 불변. `cuobjdump` 결과(`sm_86` cubin 8, `sm_75` cubin 8, `sm_75` PTX 8 / `nvrtc` 0)와 `CMAKE_CUDA_ARCHITECTURES=75` 일치. `inherits_prior_companion_qualification: false` 및 사전 빌드 CUDA 라이브러리 3종 `inherits_qualification: false` 확인. `pytest_full.log`(`353 passed, 112 subtests`), `pytest_suite_b.log`(`41 passed, 112 subtests`), `suite_static_ctest.log`(CTest `10/10`, 정적 검증기 전체 PASS) 일치.
- **격리·스키마:** 엄격 JSON 파싱 통과(중복 키·NaN 없음). `HOLD` 유지, 출시/RC/GPU 가속 주장 없음. dirty 파일은 `AGENTS.md`(기존 200 GB 예비량 블록)와 `EXECUTION_STATE.json`(부모 `running` 표시)뿐이며, P02 병행 파일은 미간섭 상태.

## 지적 및 조치 내역 (Discrepancies & Resolution)
1. **MINOR — 증분 캐시 재사용 표기 정정 (반영 완료):** P01에서 실제 재컴파일·재링크된 바이너리는 `build-verify/mosaic_cohort_cowork_v10p`(`2027-01-01 18:17:37`, `5deee715` → `f67d788c`)뿐이었다. `libweaveode_core.a`·`mosaic_native_factorial_driver`·`_native.cpython-312-x86_64-linux-gnu.so`는 증분 캐시 재사용(`rebuilt_in_p01: false`, `build_action: "reused_up_to_date_incremental"`)으로 정정하고 `THEORY_R1_R10_KO.md` C8 문구를 수정했다. (소스 변경이 없으므로 clean rebuild 불필요.)
2. **MINOR — 줄 번호 정정 (반영 완료):** `cpp/python_module.cpp:1031-1310` → `1031-1347` (GIL 해제 `1293-1295`), `src/mosaic_ode/api.py:936-1025` → `936-1021` (1025줄은 직후 `module_flags` 가드).
3. **MINOR — 폴더 파일 수 정정 (반영 완료):** `research/mosaic_shared_20261230/` `25개`가 `db020119..fcb714a3` diff 대상 수이고, `db020119` 기준 전체 파일은 `35개`임을 명시했다.
4. **INFO — 병행 제외 시험 및 봉인:** `tests/test_recovery_attest.py`는 P02 완료 후 반드시 포함 실행하며, `NODE_CLOSEOUT.json` 봉인·`EXECUTION_STATE.json` 갱신·`validate_production_recovery.py` 재실행은 부모 에이전트가 수행한다.
