# P08 · 교정과 시간 보류에서 비용 판정 — R1–R10 및 C1–C10

**계획:** `MOSAIC-RECOVERY-20270101` · **노드:** `P08` (`calibration`) · **판정:** `refuted_within_scope` (**HOLD**, `release_eligible: false`, `blocks_p09_p10: true`, `confirmation_processes_launched: 0`).

본 노드는 고정된 P03/P05/P06 바이너리(`build-verify/mosaic_cohort_cowork_v10p`, `2548abf5...`)와 순수 `sm_86` 동반 라이브러리(`build-cuda-verify/libmosaic_cuda_fast.so`, `6f0cc086...`)로 교정 전용 12셀(`cal-0..cal-3 × {1e-4, 1e-6, 1e-8}`)에서 Block 1(교정) → `freeze_manifest.json` 디스크 해시 동결 → 30초 대기 → Block 2(단기 시간 보류 `short_window_temporal_holdout`)를 실행해 DAG P08의 정확한 `0.8` 비용 문턱을 판정했다. **확인 격자(`--case 0..3`) 및 확인 프로세스는 0회 실행했다.**

## R1 · 질문과 검증 대상

1. Block 1에서만 셀별 극값 LOCO 95% 예측구간을 학습해 해시로 동결한 뒤(`freeze_manifest.json` + `.sha256`), Block 2에서 변조 없는 동결 예측을 적용했을 때 `cal_block`과 `holdout_block` **양쪽 모두** 동일 셀·동일 경로에서 `0.8` 비용 문턱을 통과하는 `(cell, route)`가 `≥ 1`개 존재하는가?
2. `serial-gpu`에서 `cost_hi = max(max(T_serial), I_hi + G_hi + D_hi)` (`D_hi = max(teardown_ns + max(0, unattributed_ns))`)가 `0.8 * min(A)` 이하이며 동시에 동결 LOCO 95% 상한이 `0.8 * A_pred_lower` (`A_pred_lower > 0`) 이하인가?
3. `overlap-cowork`에서 `cost_hi = max(T_overlap)`가 `0.8 * min(A)` 및 동결 LOCO 상한 기준을 통과하며, 실제 GPU 작업과 **강제 플래그 없는 자연 인계(`natural_handoffs > 0`)**가 발생하는가?
4. `V` 기권(`--lib /nonexistent/mosaic-no-companion.so`, Block 1 별도 36회) 및 사전 등록된 무강제 자연 선택 보류(`causal-gate` + 실 동반물, Block 2 12회)가 GPU 호출 0 및 `A` 대비 비트 동일성으로 안전하게 작동하는가?

## R2 · 선행 영수증 및 고정 입력

- `P02`: `58eaaa6c8751acecb4f989349ddbe2292824dc752fed3aa7eb76883d48bcbc81` (`achieved`)
- `P03`: `6c6b68e1be0a2918f62d30abaef0a3e692139d45680264e9fd005d2084437c74` (`achieved`)
- `P05`: `bc31ab2c068e47ac53db0a1aaa8b14c4a476622e7ae978b34187c14446e8a8af` (`achieved`)
- `P06`: `7e03d62db04d53f1c05b05f458c48cc93745854ece025e2e264fd1844dbe6755` (`achieved`)
- `P07`: `2c9f447cdd45e613a4411a40a5def6fa429c5feca26abd9f33d10f137d7b60ee` (`achieved`)
- 바이너리: `build-verify/mosaic_cohort_cowork_v10p` = `2548abf526beaa00a97b79bb93e8028a8040209216be32c480e56f149bc57310`
- CUDA 동반 라이브러리: `build-cuda-verify/libmosaic_cuda_fast.so` = `6f0cc0865b636e1f795603e0e7c982bc5f8e75370d493345e5d1aa430f03a031`
- 교정 설정(`COST_DIAGNOSTIC_CONTENDED.json`): `04bfb251e8cf5884e01d06939fd747bf7aecb5f9a0954eab93ef80369679efae`
- 교정 참조(`build-verify/references-v10r-cal/*.npy` 8개): P03 해시 일치 및 확인 참조 8개와 SHA-256 중복 `0`개 검증.
- 구형 S06 `COST.json` 해시: `81d6f8de371fb586db1ee87cee35cb63ed520c88132aaed7ab16220600ed97ff`

## R3 · 실험 프로토콜 및 정의

- **단일 팔 비중첩 실행:** 한 번에 1개 서브프로세스만 실행, 팔마다 새 빈 `CUDA_CACHE_PATH`, `timeout=120s`, 모든 시간 팔에 `--emit-step-fp 1` 적용, 느리거나 잡음 큰 표본 무삭제.
- **시간 구간 라벨:** `short_window_temporal_holdout` — Block 1 `freeze_manifest.json` 디스크 저장·해시 기록 후 `30.0s` 대기 뒤 Block 2 실행(**다시간·다일 장기 시간 보류가 아님을 정직하게 명시**).
- **시행 수 (`run2` 최종 기준):**
  - Block 1 (`cal_block`): 12셀 × (`A`, `serial-gpu`, `overlap-cowork`) × 3회 = `108` 시간 실행 + `38` shadow 원장 실행(`5,133` 스텝 감사, 오수락 `0`).
  - `V` 기권(Block 1 별도): 12셀 × 3회 = `36`회 (`--cold-mode causal-gate --lib /nonexistent/mosaic-no-companion.so`).
  - Block 2 (`holdout_block`): 12셀 × (`A`, `serial-gpu`, `overlap-cowork`) × 3회 = `108` 시간 실행 + `38` shadow 원장 실행(`5,133` 스텝 감사, 오수락 `0`).
  - 무강제 자연 선택 보류(Block 2): 12셀 × 1회 = `12`회 (`--cold-mode causal-gate --lib <libmosaic_cuda_fast.so>`, 강제 플래그 없음).
- **`serial_comp` 정의:** `teardown_ns`에 미귀속 잔여 오버헤드 `max(0, total_ns - (init_ns + gpu_suffix_ns + teardown_ns))`까지 포함해 보수적으로 합산(`I_hi + G_hi + D_incl_hi`). 구형 S06의 `teardown` 단독 합산도 별도 기록.

## R4 · 경쟁 가설

- **H1 (초기화 병목 단독):** `zero_init_headroom_us > 0`인 셀이 존재하여 초기화 제거만으로 `0.8` 문턱 통과가 가능하다.
- **H2 (초기화 + 장치 본체/지문 D2H 이중 병목):** 초기화(`146–272 ms`)가 예산의 `3.65×–325.00×`일 뿐 아니라, 초기화 제외 잔여비(지문 2×D2H 포함)도 모든 12셀에서 `0.8 * A_lo`를 초과한다.
- **H3 (중첩 자연 인계 달성):** 비동기 장치 초기화가 CPU 풀이 종료 전에 완료되어 무강제 자연 인계로 `0.8 * A_lo`를 달성한다.

## R5 · 통계 및 판정식 유도

- 모든 직접 비용 비교는 정수 나노초 `5 * cost_hi <= 4 * min(A_ns)`로 반올림 없이 검산한다.
- `recovery_loco.py`의 인과 공변량 `x = log10(dim) + log10(t_span) - log10(tau)`와 `(kernel_family, route)` 비풀링 그룹으로 셀별 극값 1개씩만 사용해 Leave-One-Cell-Out 95% Student-$t$ 예측구간을 Block 1에서만 적합한다.
  - `("pcr_rodas5p_1d", "RODAS5P_BANDED")`: 6셀 → 학습 5셀(`df=3`).
  - `("erk2d_dense_halo", "DOPRI5_DENSE")`: 4셀(`cal-2:1e-04`, `cal-2:1e-08`, `cal-3:1e-06`, `cal-3:1e-08`) → 학습 3셀(`df=1`).
  - `("erk2d_dense_halo", "TSIT5_DENSE")`: 2셀(`cal-2:1e-06`, `cal-3:1e-04`) → 학습 1셀(`<3`, 기권).
- `pi_cpu_ms[0] <= 0`이면 양의 예측하한 조건 미충족으로 기권한다.
- `overlap_pass_08`는 직접 비용 통과, 동결 LOCO 상한 통과, 실제 GPU 작업, Criterion E, 원장 결속에 더해 **무강제 `natural_handoffs > 0`**를 필수로 요구한다.

## R6 · 반례, 결함 발견 및 단위 테스트 (`tests/test_recovery_cost.py`)

실제 `run1` 감사 중 핵심 사실 1건을 발견해 즉시 수정 후 클린 `run2`를 재실행했다:
- **발견:** `--emit-step-fp 1` 활성 시 `cuda/device_trajectory_kernels.cu:3698`의 `compute_gpu_step_fingerprint`가 `d_audit_meta`와 `d_audit_y1`을 추가 D2H 복사하며 `stats_out.d2h_count += 2u`를 수행한다. 따라서 실제 GPU `serial-gpu` 72/72회 모두 `(launch_count=1, h2d_count=1, d2h_count=3)`이다. 구형 S06의 `d2h_count == 1` 가정(`run1`, `COST_run1` 보존 해시 `8555546f...`)이 유효 GPU 실행을 오기각했으므로, `fp_steps > 0`일 때 정확히 `d2h_count == 3` (`fp_steps == 0`이면 `1`, 비-GPU이면 `0`)을 요구하도록 수정하고 단위 테스트(`0, 1, 2, 4` 거부, `3` 통과)를 추가했다.
- `run1`은 `/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P08/`(및 `run1_COST.json`)에 삭제 없이 보존했으며, 본 보고서와 최종 `COST.json`은 클린 재실행 `run2` 기준이다.

## R7 · 실측 결과 (`run2`)

- **원본 위치:** `/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P08/run2/` (`490.29 MiB`; `run1` 포함 `P08/` 전체 `986.87 MiB`)
- **핵심 해시:**
  - `freeze_manifest.json`: `f408cdc0c26ba5bd20710fba9930b7f43bf3296ca1193aff394d2f6edf617f69`
  - `calibration_folds_sha256`: `852e4aca54b8e88985973ae9b03db659e5c7432a284f4fbdfce7e09c02de05b5`
  - `COST.json`: `3634a8a177055d2642f25b43cf4f73cbdfab838ec7ec44331d31eed52b711861`

### 호스트 스냅샷 (공유 RTX 3070 Ti, 타 compute 앱 `0`개)

| 블록 | 시작–종료 (UTC) | loadavg 1m (시작→종료) | MemAvailable kB (시작→종료) | GPU 클럭 (시작→종료 MHz) |
|---|---|---|---|---|
| `cal_block` | `10:56:46.662`–`10:57:49.981` | `1.339` → `2.029` | `18,323,312` → `18,063,888` | `210/405` → `1770/9501` |
| `holdout_block` | `10:58:20.057`–`10:59:23.786` | `2.432` → `3.152` | `16,274,152` → `12,187,576` | `210/405` → `1770/9501` |

### 12셀 비용표 — Block 1 (`cal_block`, 전 셀 Criterion E 일치 `True/True`)

| 셀 | 경로 | `A_lo` (ms) | `0.8·A_lo` (ms) | `I_hi` (ms) | `G_hi` (ms) | `td_hi` | `un_hi` | `S_wall` (ms) | `S_comp` (ms) | `O_wall` (ms) | `I/bud` | `zero_init` (μs) | bind (A/S/O) | 강제 인계 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cal-0:1e-04` | `RODAS5P_BANDED` | 5.50 | 4.40 | 258.53 | 17.68 | 0.94 | 0.11 | 277.25 | 277.25 | 164.29 | 58.76 | -14,320.54 | 3/3/0 | 0 |
| `cal-0:1e-06` | `RODAS5P_BANDED` | 6.87 | 5.49 | 148.00 | 22.69 | 0.94 | 0.10 | 171.73 | 171.73 | 160.27 | 26.95 | -18,240.18 | 3/3/0 | 0 |
| `cal-0:1e-08` | `RODAS5P_BANDED` | 20.19 | 16.15 | 196.23 | 60.98 | 0.82 | 0.11 | 258.05 | 258.12 | 156.84 | 12.15 | -45,733.34 | 3/3/0 | 0 |
| `cal-1:1e-04` | `RODAS5P_BANDED` | 23.58 | 18.86 | 238.92 | 67.01 | 1.10 | 0.42 | 307.35 | 307.41 | 150.16 | 12.67 | -49,574.90 | 3/3/0 | 0 |
| `cal-1:1e-06` | `RODAS5P_BANDED` | 29.11 | 23.29 | 230.58 | 86.06 | 1.08 | 0.42 | 317.73 | 318.08 | 157.90 | 9.90 | -64,179.80 | 3/3/0 | 0 |
| `cal-1:1e-08` | `RODAS5P_BANDED` | 79.67 | 63.74 | 232.55 | 236.78 | 1.17 | 0.38 | 470.19 | 470.84 | 209.80 | 3.65 | -174,495.53 | 3/3/0 | 0 |
| `cal-2:1e-04` | `DOPRI5_DENSE` | 0.91 | 0.73 | 231.62 | 2.02 | 0.77 | 0.18 | 234.58 | 234.58 | 153.90 | 318.06 | -2,234.04 | 3/3/0 | 0 |
| `cal-2:1e-06` | `TSIT5_DENSE` | 1.66 | 1.32 | 147.35 | 3.48 | 0.76 | 0.18 | 151.72 | 151.77 | 148.46 | 111.23 | -3,093.35 | 3/3/0 | 0 |
| `cal-2:1e-08` | `DOPRI5_DENSE` | 2.20 | 1.76 | 146.27 | 4.58 | 0.77 | 0.22 | 151.71 | 151.83 | 144.73 | 83.25 | -3,801.70 | 3/3/0 | 0 |
| `cal-3:1e-04` | `TSIT5_DENSE` | 3.05 | 2.44 | 146.08 | 2.80 | 0.97 | 0.38 | 150.12 | 150.23 | 162.20 | 59.86 | -1,708.79 | 3/3/0 | 0 |
| `cal-3:1e-06` | `DOPRI5_DENSE` | 3.37 | 2.70 | 147.65 | 3.11 | 0.96 | 0.45 | 152.06 | 152.17 | 161.03 | 54.72 | -1,765.51 | 3/3/0 | 0 |
| `cal-3:1e-08` | `DOPRI5_DENSE` | 6.32 | 5.05 | 147.68 | 6.16 | 1.03 | 0.38 | 155.20 | 155.20 | 151.41 | 29.23 | -2,466.16 | 3/3/0 | 0 |

### 12셀 비용표 — Block 2 (`holdout_block`, 전 셀 Criterion E 일치 `True/True`)

| 셀 | 경로 | `A_lo` (ms) | `0.8·A_lo` (ms) | `I_hi` (ms) | `G_hi` (ms) | `td_hi` | `un_hi` | `S_wall` (ms) | `S_comp` (ms) | `O_wall` (ms) | `I/bud` | `zero_init` (μs) | bind (A/S/O) | 강제 인계 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cal-0:1e-04` | `RODAS5P_BANDED` | 5.51 | 4.40 | 272.40 | 17.67 | 0.83 | 0.09 | 290.98 | 290.98 | 152.64 | 61.85 | -14,176.40 | 3/3/0 | 0 |
| `cal-0:1e-06` | `RODAS5P_BANDED` | 7.29 | 5.83 | 157.29 | 22.38 | 0.80 | 0.11 | 180.58 | 180.58 | 189.98 | 26.98 | -17,466.14 | 3/3/0 | 0 |
| `cal-0:1e-08` | `RODAS5P_BANDED` | 19.34 | 15.47 | 198.99 | 61.01 | 0.78 | 0.10 | 260.86 | 260.88 | 182.98 | 12.86 | -46,405.58 | 3/3/0 | 0 |
| `cal-1:1e-04` | `RODAS5P_BANDED` | 24.92 | 19.94 | 243.64 | 67.04 | 1.39 | 0.51 | 312.30 | 312.44 | 152.89 | 12.22 | -48,727.27 | 3/3/0 | 0 |
| `cal-1:1e-06` | `RODAS5P_BANDED` | 29.19 | 23.35 | 239.39 | 86.34 | 1.16 | 0.38 | 326.95 | 327.24 | 161.22 | 10.25 | -64,470.23 | 3/3/0 | 0 |
| `cal-1:1e-08` | `RODAS5P_BANDED` | 79.71 | 63.77 | 237.88 | 236.93 | 1.19 | 0.41 | 476.41 | 476.41 | 190.48 | 3.73 | -174,759.53 | 3/3/0 | 0 |
| `cal-2:1e-04` | `DOPRI5_DENSE` | 0.92 | 0.73 | 238.12 | 2.08 | 0.87 | 0.22 | 241.16 | 241.24 | 167.95 | 325.00 | -2,330.43 | 3/3/0 | 0 |
| `cal-2:1e-06` | `TSIT5_DENSE` | 1.74 | 1.39 | 146.56 | 3.72 | 0.95 | 0.19 | 150.94 | 151.40 | 153.12 | 105.32 | -3,456.82 | 3/3/0 | 0 |
| `cal-2:1e-08` | `DOPRI5_DENSE` | 2.18 | 1.75 | 154.51 | 4.67 | 0.83 | 0.20 | 160.21 | 160.21 | 153.30 | 88.47 | -3,956.97 | 3/3/0 | 0 |
| `cal-3:1e-04` | `TSIT5_DENSE` | 3.08 | 2.46 | 157.04 | 2.95 | 1.04 | 0.43 | 161.38 | 161.44 | 149.22 | 63.75 | -1,870.30 | 3/3/0 | 0 |
| `cal-3:1e-06` | `DOPRI5_DENSE` | 3.49 | 2.79 | 152.69 | 3.17 | 1.00 | 0.36 | 157.21 | 157.21 | 157.06 | 54.68 | -1,728.97 | 3/3/0 | 0 |
| `cal-3:1e-08` | `DOPRI5_DENSE` | 6.76 | 5.41 | 154.76 | 6.53 | 1.19 | 0.49 | 162.28 | 162.86 | 153.74 | 28.60 | -2,691.31 | 3/3/0 | 0 |

### 핵심 집계

- **통과 셀:** `admissible_cal_block = []`, `admissible_holdout_block = []`, `admissible_any_both = []` (`0/12`). 강제 비용 단독 비교(`forced_cost_only_pass_summary`) 역시 양 블록 모두 `0/12`.
- **진단 `zero_init_headroom_us` (판정 제외):**
  - `cal_block`: min `-174,495.53`, median `-9,061.12`, max `-1,708.79` μs (`0/12` 양수).
  - `holdout_block`: min `-174,759.53`, median `-9,066.69`, max `-1,728.97` μs (`0/12` 양수).
  - 구형 S06(지문 비활성)에서 유일하게 `+780.77 μs`였던 `cal-3:1e-08`조차 본 측정에서는 `G_hi`(6.16/6.53 ms) 자체가 `0.8·A_lo`(5.05/5.41 ms)를 초과했다(`--emit-step-fp 1`의 추가 2×D2H 및 SHA-256 비용 포함).
- **`V` 기권(Block 1 별도 36회):** `36/36` 무-GPU (`zero_gpu_all=True`, `violations=[]`), `A`와 궤적·지문·스텝 수 `36/36` 일치. `V - A` 중앙값: `solver -0.063 ms` (`[-5.913, +2.139]`), `process -0.268 ms` (`[-6.375, +1.604]`). `cpu_prefix`: 중앙값 `0.375 ms` (`[0.191, 0.997]`).
- **무강제 자연 선택 보류(Block 2 12회):** `12/12` `natural_selection_eligible=True`, 전수 `CausalGateCpuAbstain`, `companion_loaded=0`, `gpu=0`, `natural_handoff=0`, `holdout A`와 `12/12` 비트 동일.
- **LOCO 95% 조건부 피복 및 기권 분모 (`cal_block` & `holdout_block` 동일):**
  - 평가 셀: `1/12` (`cal-2:1e-08`, `DOPRI5_DENSE`, `df=1`, `pi_cpu_ms=[2.204, 12.868]`, `pi_serial_wall_ms=[-696.360, 949.623]`, `pi_serial_comp_ms=[-694.602, 947.915]`, `serial_pi_pass_08=False`).
  - 기권 셀: `11/12` — `9`셀 `non_positive_or_degenerate_cpu_pi_lo`(강성/비강성 CPU 시간이 `x`에 비선형·지수적으로 증가해 선형 Student-$t$ 하한이 음수), `2`셀 `insufficient_or_degenerate_cell_model`(`TSIT5_DENSE` 학습 동료 1개 `<3`). `overlap`은 `12/12` 모두 `non_handoff_or_fallback_in_overlap_training`.
  - 조건부 피복(`observations_covered / total = 2/3`): `cpu 0/1`, `serial_wall 1/1`, `serial_comp 1/1`, `overlap 0/0`.
- **P02 독립 재생:**
  - `verify_loco_design(..., require_pi95_recomputation=True)`: `cal_block` `passed=True` (`1/11`, `pi95_recomputed=True`), `holdout_block` `passed=True` (`1/11`, `pi95_recomputed=True`, 별도 HDD 재검산도 일치).
  - 원장·출력 결속: `cal_block` `72/108` (`A` 36/36 + `serial-gpu` 36/36) 및 `holdout_block` `72/108` (`A` 36/36 + `serial-gpu` 36/36) 완전 결속, 총 `76` shadow 원장 `10,266` 스텝 감사 오수락 `0`.
  - `overlap-cowork` 36+36회는 모두 GPU 초기화 스레드(`140.72–208.65 ms`)보다 CPU 풀이가 먼저 끝나 `cpu_finished_before_gpu_ready`로 종료(`handoff=False`, `gpu=False`; 단 `RODAS5P_BANDED` overlap 36회는 워크스페이스 준비 중 `cuda_h2d_bytes=1344`를 기록하나 `launch_count=0`, `h2d_count=0`, `d2h_count=0`). 이 72회는 같은 셀 `A` shadow 원장 지문과 `72/72` 일치하며, 이 중 `cal-1:1e-08` 3+3회는 shadow 실행 시 JSONL I/O 지연 때문에 인계가 발생해 자체 shadow 원장과는 지문이 갈렸고(`bound_fp_and_traj=105/108`), 나머지 66회는 자체 overlap shadow 원장과도 일치한다.
  - **스키마 공시:** `cal-2`(`DOPRI5_DENSE`)·`cal-3`(`TSIT5_DENSE`) 6셀은 `step_audit_jsonl.hpp`가 unclipped dense 중간 stage를 인라인 기록하지 않아 P02가 `missing_dense_coefficients`만 보고했다(`step_fingerprint`, 순서, 연속성, 바이너리 해시, `false_acceptances=0` 및 `step_oracle` 전수 통과).

## R8 · 채택·기각 판정 및 한계 명시

- **기각(`refuted_within_scope`):** 현 단일 IVP 교정 12셀 범위에서 `H1`(초기화 제거만으로 통과)과 `H3`(중첩 자연 인계 통과)가 모두 기각되고 `H2`와 일관된다. `P09`·`P10`은 **차단(`blocks_p09_p10=true`)**되며 확인 프로세스는 `0`회다.
- **한계 및 교란:** (1) `30s` 간격의 `short_window_temporal_holdout`(다시간·다일 보류 아님); (2) 측정 중 CPU `loadavg 1m`가 `1.34→3.15`로 변동했으나 RTX 3070 Ti compute 앱은 0개; (3) `recovery_loco.py`의 아핀 모형은 CPU 비선형 스케일링에 과대 분산되어 `11/12` 기권했다(기존 고정 모형을 사후 변경하지 않음); (4) `P04`·`P11` 및 최종 검토 `P12`는 독립적으로 계속 진행된다.

## R9 · 소유권·계약 확인

- 수정/생성 파일: `benchmarks/run_recovery_cost.py`, `tests/test_recovery_cost.py`, `research/production_recovery_20270101/P08/{COST.json,THEORY_R1_R10_KO.md}`, `/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P08/`.
- `cpp/`, `include/`, `cuda/`, `src/`, `build-verify/`, `build-cuda-verify/`, `EXECUTION_STATE.json`, `DAG.json`, `AGENTS.md`, `research/mosaic_shared_20261230/`, `P01`–`P07/` 미수정. `git commit`/`git push` 및 `NODE_CLOSEOUT.json` 미작성.

## R10 · 검증 동결

`run2` 원본과 `freeze_manifest.json`(`f408cdc0...`), `COST.json`(`3634a8a1...`), 독립 `P02` 재검산 및 단위 테스트 `22 passed, 19 subtests passed`로 동결한다.

---

## C1–C10 · 구현 및 검증 결과

- **C1 (재현 기준):** 브랜치 `research/production-recovery-20270101`, `43bbd8b41e60d7ed86e8acb72a6f3dfee88b57ff` (tree `abffb1f6c346caed8bd6ea52482a03b8d2f01266`).
- **C2 (최소 실패/수정):** `run1`에서 `--emit-step-fp 1` 활성 시 `d2h_count == 3`(`cuda/device_trajectory_kernels.cu:3698`)이 구형 `d2h_count == 1` 검사에 막혀 `serial-gpu`가 오기각되는 결함을 포착·수정 후 `run2` 클린 재실행(`run1` 보존).
- **C3 (계약 확인):** 시작/종료 바이너리·라이브러리·8개 참조·5개 선행 영수증 해시 검산, `--cal-case` 전용, `freeze_manifest.sha256` Block 2 전 변조 거부, `zero_init_headroom` 및 강제 GPU 비통과 처리.
- **C4 (구현 파일 해시):** `benchmarks/run_recovery_cost.py` = `9e62bcc481d54532f7c764a9129f4d794b9f54f03ced8782ea2290c97252a6ba`, `tests/test_recovery_cost.py` = `6a07650e774bef8e91bed1f6482add6626e83efe00d4da3013f8fc62ffe272c6`.
- **C5 (회귀):** `AST_OK`; `.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_recovery_cost.py tests/test_shared_cost_runner.py` → `22 passed, 19 subtests passed in 1.19s`.
- **C6 (독립 재계산):** 디스크의 `freeze_manifest.json`과 `holdout_block/block_raw.json`으로 `p02.verify_loco_design(..., require_pi95_recomputation=True)` 재호출 일치(`INDEPENDENT_P02_LOCO_RECHECK_OK 1 11`).
- **C7 (비용 분해):** R7 표 참조(`I_hi` `146–272 ms`, `I/bud` `3.65×–325.00×`, `G_hi` `2.02–236.93 ms`, `O_wall` `144.73–209.80 ms`, 캠페인 약 `2m40s`).
- **C8 (저장/복구):** HDD `run2` `490.29 MiB` (`P08/` 전체 `986.87 MiB`), NVMe 가용 `215.78 GB` / HDD 가용 `486.57 GB`.
- **C9 (독립 심사 대기):** `NODE_CLOSEOUT.json` 미작성. 부모 검토자의 diff 및 원본 대조 대기.
- **C10 (판정):** `refuted_within_scope` (`0/12`, `blocks_p09_p10=true`, `confirmation_processes_launched=0`, `release_eligible=false`).
