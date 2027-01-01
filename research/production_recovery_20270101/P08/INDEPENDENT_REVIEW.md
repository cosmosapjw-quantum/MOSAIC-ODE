# P08 독립 검토 보고서 (`INDEPENDENT_REVIEW.md`)

- **판정:** **`PASS_WITH_NOTES`** (`BLOCKER 0`, `MAJOR 0`, `MINOR 4`, `INFO 3`)
- **검토 모드:** 읽기 전용 (저장소 파일 수정, 커밋/푸시, 확인 `P10` 프로세스 실행 없음)
- **대상:** `MOSAIC-RECOVERY-20270101` `P08` (`교정과 시간 보류에서 비용 판정`), `run2` 원본 (`/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P08/run2/`)

## 1. 독립 재검증 요약

- **엄격 JSON & 해시 결속:** `P08/COST.json` (`3634a8a1...`), `freeze_manifest.json` (`f408cdc0...`), `cal_block/block_raw.json`, `holdout_block/block_raw.json` 모두 중복 키·NaN/Inf 없음. 바이너리(`2548abf5...`), 동반 `.so`(`6f0cc086...`), 선행 `P02`·`P03`·`P05`·`P06`·`P07` 영수증, 설정(`04bfb251...`), 구형 `S06/COST.json`(`81d6f8de...`), 교정 참조 8종(확인 참조와 중복 0) 전부 일치.
- **동결·시간 순서:** `cal_end` `10:57:49.981Z` < `freeze` `10:57:50.045Z` < `hold_start` `10:58:20.057Z` (+30.012s, `short_window_temporal_holdout`). `calibration_folds_sha256` = `852e4aca...` 일치.
- **정확한 `0.8` 비용 판정 재계산:** 양 블록 12셀 전수에서 `5 * max(max T_serial, I_hi + G_hi + D_hi) <= 4 * min(A)` 및 `5 * max T_overlap <= 4 * min(A)` 직접 재계산 결과 `COST.json`과 일치(오차 `< 1e-12 ms`). `admissible_cal_block = []`, `admissible_holdout_block = []`, `admissible_any_both = []` (`0/12`). Criterion E 양 블록 `12/12` `True/True`.
- **진단 및 기권·무강제 검증:**
  - `zero_init_headroom_us`: `cal_block` `[-174495.5324, -9061.1176, -1708.7856]` (`0/12` 양수), `holdout_block` `[-174759.5284, -9066.6897, -1728.9668]` (`0/12` 양수).
  - `natural_selection_holdout`: `0/12` GPU(전 카운터 0), `12/12` `CausalGateCpuAbstain`, `natural_selection_eligible=true`, holdout `A`와 `12/12` 일치.
  - `v_abstain_block`: `36/36` 무-GPU 및 cal `A`와 `36/36` 일치.
- **하드웨어 카운터 & 원장 결속:** `serial-gpu` `72/72` 전수 `launch_count=1, h2d_count=1, d2h_count=3`(`cuda/device_trajectory_kernels.cu:3690-3700` 확인). 디스크 `cal-*` shadow `.jsonl` `76/76` 해시 일치, 총 `10,266` 스텝 감사, 오수락 `0`, `bound_exact=72/108`(각 블록), `bound_fp_and_traj=105/108`(각 블록; `cal-1:1e-08` overlap shadow 3+3회는 I/O 지연으로 인계 발생, timed overlap `72/72`는 `A` shadow 지문과 일치).
- **독립 LOCO & 회귀:** `p02.verify_loco_design(..., require_pi95_recomputation=True)` 및 별도 Student-$t$ PI95 재계산 일치(`1/11`, `observations_covered=2/3`, `cal-2:1e-08` `df=1`, 최대 차 `< 1e-11`). `pytest tests/test_recovery_cost.py tests/test_shared_cost_runner.py` → `22 passed, 19 subtests passed in 2.14s`, `git diff --check` 통과.
- **권한·차단 플래그:** `status="refuted_within_scope"`, `confirmation_processes_launched=0`, `blocks_p09_p10=true`, `release_eligible=false`.

## 2. 발견 사항 (`MINOR 4` / `INFO 3`)
1. **MINOR — `THEORY_R1_R10_KO.md` overlap 초기화 범위 표기 (반영 완료):** 본문 L125 `(145–231 ms)` → 실제 `run2` 72회 `init_thread_total_ns` 기준 **`140.72–208.65 ms`**로 정정 (`serial-gpu` `I_hi` 범위 `146.08–272.40 ms`는 정확). 또한 `RODAS5P_BANDED` overlap 36회(양 블록)는 워크스페이스 준비 중 `cuda_h2d_bytes=1344`(총 `48,384` B)를 기록하나 커널 실행·인계·D2H는 모두 `0`임.
2. **MINOR — `determine_p08_status` 경화 여지:** `benchmarks/run_recovery_cost.py:1479-1508`는 `refuted_within_scope` 판정 전 `all_accuracy_matched_*` 및 `A`/`serial-gpu` `timed_runs_bound_exact`를 검사하지 않음(`run2`는 전수 충족해 판정 영향 없음).
3. **MINOR — `run_natural_selection_holdout` `gpu_count` 경화 여지:** `meta["gpu"]` 외에 `launch_count`/`h2d_count`/`d2h_count` 병행 검사 권장(`run2`는 전수 `0`).
4. **MINOR — 단기 보류 및 공유 호스트 변동(기 공시):** 동결→보류 간격 `30.012s`(`short_window_temporal_holdout`), `loadavg 1m` `1.339→3.152`, `MemAvailable` `18.3→12.2 GB` (`compute_apps=[]`).
5. **INFO:** `cal-2`·`cal-3` 6셀은 `step_audit_jsonl.hpp`의 unclipped dense stage 미기록으로 P02 `missing_dense_coefficients`만 발생(기 공시). `run1_COST.json`(`8555546f...`) 보존 확인. `cal-2:1e-08` `cpu` 관측치(`2.196`/`2.183 ms`)는 `pi_cpu_lo`(`2.204 ms`) 소폭 하회(`cpu 0/1`).
