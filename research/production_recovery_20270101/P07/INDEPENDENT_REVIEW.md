# P07 독립 검토 기록 (`mosaic-independent-review`)

- **판정:** **`PASS_WITH_NOTES`** (**0 BLOCKER, 0 MAJOR, 3 MINOR, 1 INFO**)
- **독립 재계산 불일치:** **0건** (`CLOCK.json` ↔ 원본 `result.json` 완전 일치, `scipy.stats.t`/`numpy` 독립 재계산 `max_diff = 0.000e+00`)
- **권한/상태:** 읽기 전용 검토 완료, `HOLD` / `release_eligible: false` 유지, `pytest tests/test_recovery_clock.py tests/test_shared_probe.py` → `13 passed in 0.81s`

## 검증 요약

1. **해시·선행 영수증 결속:** `build-verify/mosaic_cohort_cowork_v10p`(`2548abf5...`), `P03`(`6c6b68e1...`), `P06`(`7e03d62d...`), `P07/CLOCK.json`(`5a1047c7...`), `raw/result.json`(`7e7a7181...`), `raw/schedule.json`(`7d3fb37a...`), `run_recovery_clock.py`(`abb26ede...`), `test_recovery_clock.py`(`3aea9231...`) 전원 일치. 엄격 JSON 파싱 통과(중복 키·NaN/Inf 0).
2. **PCG64 스케줄·비중첩·단기 시간대:** `PCG64(20270107)` 24블록 스케줄 일치, 모든 블록 `{AB, BA}` 균형, 총 `96` cold 팔, `OVERLAPS=0`(최소 간격 `0.000401 s`), 누락/폐기 `0`. `short_window_shared_host_strata` 정직 표기(15s 간격 단기 창 3개).
3. **동일성·무-GPU:** `A/A` `48/48` 완전 동일(`traj_sha256` `579097eb...`, raw `.f64` `773efe34...` ↔ `P06` CPU 일치, `136` steps, `step_fingerprint` `ba7dce17...`); `B_abstain` `24/24` 무-GPU(`companion_loaded=False`, `gpu=False`, `launch_count=0`, `h2d=0`, `d2h=0`, `cuda_kernel_launches=0`, `libtorch_op_launches=0`) 및 짝 `A` 일치.
4. **통계 독립 재계산:** 4개 주 대조(`AA/solver`: `b=0.031891`, `AA/process`: `b=0.021905`, `AB_abstain/solver`: `b=0.025278`, `AB_abstain/process`: `b=0.024308`), 부트스트랩, `AB`/`BA`, 시간대별, `LOSO`, 오버헤드 분해 전부 `max_diff=0.000e+00`. 4개 비율 CI 모두 `1.0` 포함, 단일 순서/시간대 의존 모두 `false`. `b_conservative_max = 0.03189073286633018`.

## 비차단 지적 사항 (MINOR 3 / INFO 1)
1. **MINOR-1 (`lag1_autocorr_within_strata`):** 시간대 내 `AA`/`AB_abstain` 교차 배치로 동일 대조 연속 쌍 중 엄밀 벽시계 인접 쌍은 `AA` 5/9, `AB_abstain` 4/9이며 길이 4 평균 제거는 유한표본 음의 편향(`≈-0.33`)을 수반한다(엄밀 인접 lag-1: `AA/solver +0.1102`, `AA/process -0.1877`, `AB_abstain/solver -0.7311`, `AB_abstain/process -0.5502`). 기술 진단치로 판정 불변.
2. **MINOR-2 (`verify_abstain_zero_gpu` 비대칭):** 짝 `A`의 `counters.{cuda_*,libtorch_op_launches} == 0` 검사를 생략함(독립 감사에서 96/96 전 팔 `0` 확인).
3. **MINOR-3 (`THEORY_R1_R10_KO.md` C8 크기 표기, 반영 완료):** `약 600 KB` → 실제 `868,470 B`로 정정.
4. **INFO-1:** 단기 저부하(`loadavg 0.352–0.413`, GPU `0%`) `cal-0` 결과이므로 다시간/고부하로 외삽 금지; `B`/바이너리/부하 변경 시 재대조 필수.
