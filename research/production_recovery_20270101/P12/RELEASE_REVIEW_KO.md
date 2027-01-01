# MOSAIC-ODE 운영 품질 회복 개발 최종 심사 (`MOSAIC-RECOVERY-20270101`)

**최종 판정: `HOLD`** · **DAG 종결: `12/12` (신규 노드 증식 0, 병합/태그/외부 배포 없음)**  
**인계 기준:** `877a16d7b2c4413a9e2263780d4467ab40c1ae61` (tree `df44627152d479e79826a863c1d51aa311dd9b7e`, 기존 `S01`–`S10` `CLOSED`/`HOLD` 보존)

---

## 1. 노드별 종결 상태

| 노드 | 제목 | 종결 상태 | 핵심 결과 |
|---|---|---|---|
| `P01` | 후보의 출처와 지원 범위 | `achieved` | 3-트리 매핑, 후보 A 고정, `fcb714a3` 역행 삭제 거부, Q `105/105`·Shared `28/28`·`S01` wheel `3/3` 불변 |
| `P02` | 독립 판정기와 원장 결속 | `achieved` | 무-공유임포트 `tools/replay_recovery_evidence.py`, 1차 review FAIL(5 MAJOR/5 MINOR) 전수 수정 후 재검토 `PASS_WITH_NOTES`, `30/30` 테스트 |
| `P03` | 강화된 CPU와 API의 수치 인증 | `achieved` | `23,911` 감사 스텝 오수락 `0`, 교정 `12/12`·S04 확인 `12/12`, API `21/21`, 5차 수렴 `≥4.94`, 음성 API `6/6` |
| `P04` | 외부 솔버의 동일 오차 대조 | `achieved` | 72키 전수(`matched=3, unmatched=33, unavailable=36, timeout=0, failed=0`), `feeds_policy_learning=false`, 포괄 우월성 금지 |
| `P05` | 장치 수치성과 분할 피벗 검증 | `achieved` | 순수 `sm_86` `libmosaic_cuda_fast.so`, 3후보 동일 `W` 비교(`baseline_pcr` 유지), `ctest` `25/25`, `compute-sanitizer` `11/11`, 교정 장치 `12/12` Criterion E |
| `P06` | 공개 경로의 선택·이력·초기화 비용 | `achieved` | `integrated_driver.cpp` capability 덮어쓰기/고정 구간 제거, `u128` R9 사전 기권, ABI 128B PI 이력 인계 & `MOSAIC-STEP-FP-V1`, 1차 review(선행 MAJOR 1+MINOR 4) 수정 후 재검토 `PASS`, `P03` `8/8`·`P05` `2/2` 비트 동일 |
| `P07` | 공유 호스트의 시계와 기권 대조 | `achieved` | `96` cold 팔, `A/A` `48/48` 완전 동일, `B_abstain` `24/24` 무-GPU, 4개 비율 95% CI 모두 `1.0` 포함, `b=0.031891` |
| `P08` | 교정과 시간 보류에서 비용 판정 | **`refuted_within_scope`** | 교정 `0/12`, 시간 보류 `0/12`, `zero_init_headroom` 양수 `0/12`, 무강제 자연 GPU 선택 `0/12`, `I_hi=146–272 ms`, `overlap` 인계 `0/72`, 확인 프로세스 `0` |
| `P09` | 모듈 상호작용과 자동 선택 동결 | **`blocked`** | `P08 refuted_within_scope`로 적격 GPU 경로 없음 |
| `P10` | 최초 단일 IVP 확인과 교란 검사 | **`blocked`** | `P08 refuted_within_scope` 및 `P09 blocked`; **확인 프로세스 `0`개 실행** |
| `P11` | 설치·호환성과 복구 리허설 | `achieved` | `MANIFEST.in` 추가, `cp311/312/313` wheel + `sdist`(`69`파일), `sdist` 재빌드 `max_abs_diff=0.0`, 동반 `.so` 결함 안전 폴백, `S01` 롤백 `max_abs_diff=0.0` |
| `P12` | 독립 재현과 최종 판정 | `achieved` | `ctest` `10/10`+`25/25`, 전체 `pytest` **`439 passed, 125 subtests`**, 원시 증거 재생·별도 HDD `S01` 롤백 독립 재현, `evaluate_recovery_release.py` **`HOLD`** |

---

## 2. 프로필별 자격 구분 (자동 승격 0)

1. **전체 운영 제품 (단일 IVP cold GPU 가속 포함) — `HOLD_NOT_QUALIFIED`**
   - 최초 실패 노드: `P08:refuted_within_scope` (`0/12` 교정·보류, `0/12` 양의 `zero_init_headroom`, `0` 확인 프로세스).
   - 단일 IVP RTX 3070 Ti cold 실행에서 CUDA 초기화(`146–272 ms`)와 일부 지문 포함 GPU 본체 비용(`cal-3:1e-08`: `6.16/6.53 ms > 0.8·A_lo 5.05/5.41 ms`)이 모두 `0.8` 예산을 초과한다.
2. **제한 범위 CPU 후보 (`cpu_scoped_rc_candidate`) — `ELIGIBLE_FOR_HUMAN_SCOPED_RC_REVIEW_UNDER_HOLD` (`automatic_rc=false`)**
   - 근거: `P01`, `P02`, `P03`, `P11` 전원 `achieved`, 오수락 `0`, 도함수 권한 위반 `0`, `P11`/`P12` 독립 `S01` 복귀 리허설 및 발행자/해시 분리 검증 완료.
   - 제외/제한: cold GPU 가속 주장 금지, DAE 본선 주장 금지(연구용), 외부 비교 포괄 우월성 주장 금지(`3/72` 일치, `33/72` 불일치, `36/72` 미가용), Python `3.11`/`3.13`은 오프라인 `_native` C-ABI 범위 한정(`torch`/`scipy` 미설치; 전체 스택은 Python `3.12.3`).
3. **CUDA 동반 라이브러리 수치성 단독 (`gpu_companion_device_numerics_only`) — `NOT_PROMOTED_TO_GPU_RC`**
   - `P05`+`P06`에서 순수 `sm_86` `baseline_pcr` 장치 수치성(`12/12` 교정 Criterion E, 오수락 `0`)은 확인됐으나, `P08` 가속 기각·`weaveode_device_trajectory_kernels` `racecheck` 타임아웃(`P05` 300s / `P06` 120s)·`ERK2D` 최소 원장 dense 계수 생략으로 GPU RC로 승격하지 않는다.

---

## 3. 재개 조건 및 미해결 위험

- **단일 IVP cold GPU 재개 조건:** (a) 프로세스 내 최초 CUDA 컨텍스트/라이브러리 초기화 비용을 목표 `0.8×CPU` 예산 이하로 근본 축소하거나, (b) CPU 기준 시간이 초기화 비용을 압도하는 더 큰 단일 공간격자(별도 사전등록 도메인)로 목표 범위를 재정의하고, (c) `racecheck` 완주 및 `ERK2D` dense 계수 감사 기록, (d) 다시간/고부하 시간대 `P07`/`P08` 재실행 후 통과할 때만 새 정책·확인 계획을 연다.
- **기 공시 잔여 위험:** `P04` 미가용 36키(`hairer_radau5`, `diffsol`, `vigilode` — 어댑터 미구현/NVMe 200 GB 경계), `P07`/`P08` 단기 공유 호스트 시간대(`15s`/`30s`), 구형 `Q` 누락 `29,900`행(`null`/`unverified`), `cfd84103` 시간 실행 지문 부재(`timed_* = null`), `case0` `integrated_driver.cpp` 인라인 루프 vs `Rodas5pWorkspace` 간 미세 차이(`3.23e-08` at `t=0.1`, 양쪽 모두 `0-Radau.npy` 대비 `2.12e-06` 이내 및 오수락 `0`).
