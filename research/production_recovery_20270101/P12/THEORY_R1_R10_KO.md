# P12 · 독립 재현과 최종 판정 (R1–R10 / C1–C10)

**계획:** `MOSAIC-RECOVERY-20270101` · **노드:** `P12` (`independent`) · **절차 상태:** `achieved` · **최종 배포 판정:** **`HOLD`** (자동 승격·병합·태그·외부 배포 금지)

## R1–R10 · 최종 판정 계약
- **R1 (질문):** `P01`–`P11`의 종결 증거·원시 데이터·패키지·복귀 리허설을 독립 감사자가 재현했을 때, (i) 단일 IVP cold GPU 가속을 포함한 전체 운영 출시(`full_production_single_ivp_cold_gpu`), (ii) 제한 범위 CPU 후보(`cpu_scoped_rc_candidate`), (iii) 장치 수치성 단독(`gpu_companion_device_numerics_only`) 각각의 자격은 무엇인가?
- **R2 (기존 기준 불변성):** `S01`–`S10`(`HOLD`, `CLOSED`), `Q` 체크섬 `105/105` + SSOT `11/11`, 공유 SSOT `28/28`, `DAG.json`(`14dc8f8b...`)을 100% 보존했다.
- **R3 (무효화 검사):** `P06` 이후(`72f6a08..e7cf913`) `cpp/`, `include/`, `cuda/`, `src/`, `setup.py`, `pyproject.toml`, `CMakeLists.txt` 변경은 **0건**이다.
- **R4 (프로필 분리):** 전체 출시와 제한 범위 CPU 후보·장치 수치성 단독을 혼합하지 않으며, 선언 JSON만으로 출시를 승인하지 않는다.
- **R5 (검증기 판정식):** `tools/evaluate_recovery_release.py`는 `DAG` 해시, 11개 선행 영수증(`blocked` 노드는 정규화된 행 JSON의 SHA-256), `P06→P07→P08` 실행 바이너리 일치, `P08` 미달 시 `P09`/`P10` 차단 및 확인 프로세스 `0`, 독립 패키지 재생 영수증 발행자·해시 분리를 모두 검사한다.
- **R6 (음성 반례):** `--requested-decision PRODUCTION_RELEASE` 및 5개 변조 단위 테스트(`tests/test_recovery_release_decision.py`)가 모두 차단됨을 확인했다.
- **R7 (판별 결과):** `P08`에서 교정 `0/12`, 시간 보류 `0/12`, `zero_init_headroom` 양수 `0/12`, 무강제 자연 GPU 선택 `0/12`로 `refuted_within_scope` 종결 → `P09`/`P10` `blocked`, 확인 프로세스 `0`.
- **R8 (최종 판정):**
  - 전체 제품(`full_production_single_ivp_cold_gpu`): **`HOLD_NOT_QUALIFIED`**
  - CPU 제한 RC 후보(`cpu_scoped_rc_candidate`): **`ELIGIBLE_FOR_HUMAN_SCOPED_RC_REVIEW_UNDER_HOLD`** (`automatic_rc=false`, 사람 검토 전 출시 불가)
  - CUDA 장치 수치성 단독(`gpu_companion_device_numerics_only`): **`NOT_PROMOTED_TO_GPU_RC`** (`P08` 가속 기각, `racecheck` 시간 초과, `ERK2D` dense 계수 생략)
- **R9 (거버넌스):** `release_authority=false`, `launch_authority=false`, `automatic_promotion=false`.
- **R10 (유한 종결):** 새 후속 노드를 증식시키지 않고 12/12 노드를 종결하며, 재개 조건은 `RELEASE_REVIEW_KO.md`에 명시한다.

## C1–C10 · 최종 감사 및 종결
- **C1–C3 (평가기 구현·단위 검증):** `tools/evaluate_recovery_release.py` 및 `tests/test_recovery_release_decision.py` (`6/6 passed`) 작성·커밋(`e7cf913f9e563d57f0f0de5151b5a05d33aeffcd`).
- **C4–C6 (독립 최종 재현):** `ctest` `build-verify` **10/10**, `build-cuda-verify` **25/25**, 전체 `pytest` **439 passed, 125 subtests passed**, 원시 증거(`S10`, `cal0`, `P03`, `P04`, `P06`, `P07`, `P08`) 재생 통과, 별도 HDD 경로의 `P11` `cp312` 설치 + `S01` 롤백(`max_abs_diff=0.0`) 독립 재현 및 `replay_receipt.json`(`issuer="mosaic-p12-independent-auditor"`, `receipt_sha256=07cda288...`) 검증 통과.
- **C7 (비용·자원):** 임시 언팩 디렉터리 정리 완료. NVMe 여유 `214.87 GB` (`≥200 GB` 워크스테이션 예약선 유지), HDD 여유 `477.31 GB`.
- **C8 (복구·백업):** 원격 push/SHA·tree 대조 및 `git research backup` + 임시 스테이징 복원 검사를 완료한다.
- **C9 (독립 검토):** `INDEPENDENT_REVIEW.md` **`PASS_WITH_NOTES`** (`BLOCKER 0`, `MAJOR 0`).
- **C10 (최종 상태):** `EXECUTION_STATE.json` `closed=true`, `decision="HOLD"`, `ready=[]`, `pending_with_failed_inputs={}`.
