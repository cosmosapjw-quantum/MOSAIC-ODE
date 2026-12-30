# S06 이론 분석 (R1–R10) — 첫 실행 비용 절감과 교정 검증

- 계획 ID: `MOSAIC-SHARED-20261230`
- 노드: `S06` (`첫 실행 비용 절감과 교정 검증`)
- 선행 노드: `S02` (`CLOCK.json`), `S04` (`NUMERICS.json`), `S05` (`DEVICE.json`)
- 주의: 본 문서는 `S04`·`S05`의 12/12 기준 결합 및 기존 동결 `Q-N06` 2개 교정 기록 재생(`benchmarks/replay_shared_cost.py`)에 기반하며, 신규 실측은 `S05` 종결 및 절제 실험 완료 후 `S06/COST.json`에 기록한다.

## R1. 질문과 주장
공유 워크스테이션 환경에서 첫 단일 전진 ODE IVP를 풀 때, CUDA 초기화(`companion_load`, 최초 primary context 접근, `workspace_create`)·커널 본체(`G`)·전송/동기화/정리(`D`)·미귀속 오버헤드까지 모두 포함하여 **고정된 0.8 비용 여유 기준**(`T <= 0.8 * C_lo`)과 **strict 두 지표 동일 달성오차**를 동시에 만족하는 `serial-gpu` 또는 자연 `overlap-cowork`(`delay=0`) 경로가 4×3 교정 격자(`cal-0..3 × {1e-4, 1e-6, 1e-8}`) 및 별도 보류 시간 블록에서 최소 1셀 이상 존재하는가? 또한 `S06`의 모든 진입 판단은 미래 수락 수(`accepted_steps`)나 확인 12셀 자료를 일절 사용하지 않는 인과적(causal) 사전 지표로만 수행한다.

## R2. 기존 증거 재생 (`benchmarks/replay_shared_cost.py`, `s06_replay_baseline.json`)
- `dedicated_host` (`Q-N06/COST.json`, sha256 `b38f89329a7aae6dbac61f0071e6edbc0fb078f967e7d268568e7a9354a21fda`):
  - `108`회 실행, `216/216` 교차 정확도 일치, `serial_gpu_runs=36`, `overlap_gpu_runs=0`, `natural_handoffs=0`.
  - `cold_wall_candidates=0/12`, `zero_init_serial_candidates=0/12`.
  - 최소 `init_to_budget = 2.613579` (`cal-1:1e-08`: `cpu_lo=70.730060 ms`, `budget=56.584048 ms`, `init_hi=147.886874 ms`, `gpu_hi=225.941390 ms`, `gpu_to_cpu=3.194418`).
  - `loco_95`: 관측치 `100/108`, 셀 중앙값 `33/36` (단, 기존 회귀 설명변수 `dim * accepted_steps`는 풀이 완료 후에만 알 수 있으므로 `S06`에서는 폐기).
- `shared_host` (`Q-N06/COST_DIAGNOSTIC_CONTENDED.json`, sha256 `04bfb251e8cf5884e01d06939fd747bf7aecb5f9a0954eab93ef80369679efae`):
  - `108`회 실행, `216/216` 교차 정확도 일치, `serial_gpu_runs=36`, `overlap_gpu_runs=0`, `natural_handoffs=0`.
  - `cold_wall_candidates=0/12`, `zero_init_serial_candidates=0/12`.
  - 최소 `init_to_budget = 2.379280` (`cal-1:1e-08`: `cpu_lo=84.931429 ms`, `budget=67.945143 ms`, `init_hi=161.660547 ms`, `gpu_hi=339.403320 ms`, `gpu_to_cpu=3.996204`).
  - `cal-3:1e-08`에서 `gpu_plus_teardown_hi=6.523008 ms <= budget=7.121424 ms`이나 `serial_minus_init_ms` 최댓값이 `7.175587 ms`로 **54.163 μs 초과**(`component_only_false_positive=true`). `gpu_to_cpu=0.593859`를 고정하고 `D=0`, `I_hi=183.597607 ms`일 때 이상적 중첩 문턱은 `361.725481 ms`(관측 `8.901780 ms`의 약 40.6배).
  - `loco_95`: 관측치 `90/108`, 셀 중앙값 `30/36`.
  - 두 호스트 간 경로 불일치 셀: `cal-2:1e-06` (`DOPRI5_DENSE` vs `TSIT5_DENSE`). 두 호스트 수치를 합쳐 인과 효과로 해석하지 않는다.
- `S05` Unit 4 사전 확인: `delay=0` 자연 `overlap-cowork`에서 `cal-1:1e-08`, `cal-3:1e-08` 모두 `0/4` 자연 인계(`cpu_completed_abstain=4/4`). 또한 `--audit-ledger` JSONL I/O가 CPU를 지연시켜 가짜 인계를 유발함을 실측으로 확인함.

## R3. 정의·단위·비용 분해
모든 시간 단위는 ms(`1e-6 * ns`)이며 단일 프로세스 벽시계(`steady_clock`)를 사용한다.
- `T_cpu`: `arm A` CPU 단독 풀이 총시간 (기권 시 `T_abstain` 추가 제어 비용 포함).
- `I = companion_load + workspace_create` (동반 `.so` `dlopen`, 최초 CUDA primary context 생성, `cudaMalloc`/`cudaMallocHost`, tableau 업로드 및 초기 동기화).
- `G = gpu_suffix`: H2D + 커널 런치/동기화 + D2H + GPU 완료 대기.
- `D = teardown`: 워크스페이스 해제 및 `dlclose`.
- `U = T_serial - (I + G + D)`: 미귀속 오버헤드(호스트 준비, 검증, 스케줄링 등).
- 엄격한 판정식(정수 ns 비교 동치):
  - `serial-gpu`: `max(max_j T_serial,j, I_hi + G_hi + D_hi) <= 0.8 * min_j T_cpu,j`
  - `overlap-cowork`: `max_j T_overlap,j <= 0.8 * min_j T_cpu,j` 및 **전 반복 자연 인계(`delay=0`, `handoff_count == n_reps`, `fallback_count == 0`)** 필수.

## R4. 경쟁 가설 및 절제(Ablation) 계획
1. **Ablation 1 (Zero-overhead CPU-abstain & 인과적 사전 게이트):** 비적격 CPU 분기(`cpu-abstain`)가 CUDA 컨텍스트 조회·`dlopen`·추가 버퍼 복사를 0회 수행하는지 검증하고, 초기 메타데이터(`dim`, `tspan`, `rtol`, `atol`, `route`) 및 선택적 소수 `k`-스텝 접두부 관측만 사용하는 인과적 비용 상계 게이트를 도입한다(미래 `accepted_steps` 사용 0).
2. **Ablation 2 (단일 슬랩 256B 정렬 디바이스/핀드 아레나):** `cuda/device_trajectory_kernels.cu`의 `TrajectoryDeviceWorkspace`가 수행하는 약 29회 개별 `cudaMalloc` 및 2회 `cudaMallocHost`를 단일 `d_arena_slab` + 단일 `h_pinned_slab`(오버플로 방지 256B 정렬 슬라이스)로 통합하여 `workspace_create` 및 `teardown` 내 드라이버 할당 오버헤드를 제거한다. 변경 후 `weaveode_device_trajectory_kernels`, `weaveode_full_dim_pde_kernels`, `compute-sanitizer` (`memcheck`, `initcheck`), GPU step-oracle 재생을 재검증한다.
3. **Ablation 3 (PCR / ERK2D 커널 본체 비용 점검):** Ablation 2 이후 `G_hi` 대 `0.8 * C_lo`를 비교한다. 역방향 오차 `<= 1e-11`, ULP `<= 4`, `0` FA를 유지하면서 `G_hi`가 임계 병목으로 남는 경우에만 추가 커널 융합/재사용을 시도한다.

## R5. 유도 및 반례
- 중첩 모델 $T(x) = \max(xC, I) + (1-x)G + D$에서 $0 < I < C$, $0 < G < C$, $\rho = G/C < 0.8$이면 최적점은 $x_* = I/C$이고 최소 시간은 $G + (1-\rho)I + D$다. 따라서 `0.8 * C` 이하 진입 조건은:
  $$C \ge \frac{(1 - \rho) I + D}{0.8 - \rho}.$$
- 반례 1: `cal-1:1e-08`(PCR 1D Brusselator `dim=1024`)에서 관측 `G/C ≈ 3.20–4.00 >= 0.8`이므로 **초기화 비용 $I=0$이어도** 단일 IVP GPU 계산이 CPU banded solve보다 느려 교차점이 존재하지 않는다.
- 반례 2: `cal-3:1e-08`(ERK2D Allen–Cahn `dim=1024`)에서 $I \approx 146\text{–}184$ ms, $C \approx 5.0\text{–}8.9$ ms이므로 $I > 20 C$여서 어떤 $x \in [0, 1]$에서도 $T(x) \ge I + D > 0.8 C$다.
- 반례 3: 기존 `Q-N06`에서 `dim * total_accepted_steps`를 회귀 설명변수로 쓰면 풀이 완료 후에만 아는 오라클 정보가 사전 의사결정에 누수된다.

## R6. 독립 반증 기준
- 교정 4×3 셀(모드당 `>= 3`회)과 **별도 보류 시간 블록**(모드당 `>= 3`회) 모두에서 `step_oracle.py` (`0` FA) 및 `S04` 참조 대비 strict 두 지표 12/12 일치 확인.
- LOCO(Leave-One-Cell-Out) 95% Student 예측구간은 **사전 알려진 공변량만**(예: `log10(dim * (t_end - t_start))`, `-log10(tau)` 등 — `total_accepted_steps` 금지) 사용하여 계산하고, `PI_hi <= 0.8 * PI_cpu_lo` (`PI_cpu_lo > 0`)을 검사한다.
- 학습군에 폴백·비적격 경로가 혼입되거나 예측구간 계산 불가 시 즉시 기권 처리한다.

## R7. 판별 분기 규칙 (무관용)
- 교정 블록과 별도 보류 블록 **양쪽**에서 `0.8` 여유와 자연 인계(중첩 시) 조건을 통과한 셀이 `>= 1`개면 `S06`을 `achieved`로 닫고 `S07`·`S09`를 실행한다.
- 통과 셀이 `0`개면:
  - 원인별 부족 ms(`companion_load`, `cuda_context_first_touch`, `workspace_alloc`, `gpu_body`, `sync_transfer`, `teardown`, `unassigned`)와 관측 일량 범위를 기록.
  - 필요 시 교정 격자 바깥의 **교정 밖 장시간 단일 IVP 탐색**(exploratory out-of-grid only)을 별도 표기해 기록.
  - `S06`을 `completed / refuted_within_scope`로 닫고 `S07`·`S09`를 `blocked` (`outcome: null`) 처리하며 **확인용 360개 cold 프로세스를 `0/360`개만 실행**한다.

## R8. 결론(실측 확정 — `refuted_within_scope`)
HDD 절제 빌드(`/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s06/build-cuda`)에서 Ablation 1(`causal-gate`, `k=4` 접두부, 기권 시 `load_ns=0, ws_create_ns=0`, `traj_sha_match=true`)과 Ablation 2(단일 슬랩 256B 정렬 아레나: `~29 cudaMalloc -> 1`, `2 cudaMallocHost -> 1`, `3 audit cudaMalloc -> 1`; `memcheck`/`initcheck`/`racecheck` 0 errors/0 hazards, `Allen-Cahn 65536` warm `24.21x`)를 적용한 뒤, 4×3 교정 격자 × 3모드 × 3반복을 교정 블록(`cal`)과 별도 보류 블록(`holdout`)으로 전수 측정·검산했다(`COST.json`, sha256 `81d6f8de...`).
- **과학적 정확도·무결성:** `cal` `4,371`스텝 / `holdout` `4,371`스텝 = 총 **`8,742`스텝 독립 `step_oracle` 재검산, `0` false acceptances**, 양 블록 `12/12` 셀 `18/18` 엄격 양 지표 일치, `Q` `105/105` 체크섬 불변.
- **0.8 비용 여유 판정:** `admissible_serial_both=[]`, `admissible_overlap_both=[]`, `admissible_any_both=[]` (**0/12**). 최소 `init_to_budget`는 `cal-1:1e-08`의 `3.80×`(`cal`, `init_hi=343.27 ms`, `ws=342.16 ms` vs `budget=90.25 ms`) 및 `3.92×`(`holdout`, `init_hi=351.46 ms`, `ws=350.56 ms` vs `budget=89.61 ms`)이고 최대는 `234.17×`(`cal-2:1e-04`). 자연 인계(`delay=0`)는 양 블록 **0/72**(`0/3 × 12 × 2`). 인과적 LOCO 95% 예측구간 통과 셀 역시 **0/12** (`10/12` 셀이 `pi_cpu_lo <= 0` 기권, 평가된 `2/12` 셀 피복률 `cal=14/18` (`cpu 2/6, serial 12/12`), `holdout=15/18` (`cpu 3/6, serial 12/12`)).
- **감사 실행 경로 분리 주석 (`plain_audit_same_path=false`):** `overlap-cowork` 감사 실행 3건(`cal/cal-1:1e-08`, `holdout/cal-1:1e-06`, `holdout/cal-1:1e-08`)은 타이밍 실행(plain)이 CPU 선완료(`gpu=false, handoff=false`)였으나 `--audit-ledger` JSONL I/O가 CPU를 지연시켜 감사 실행에서만 GPU 인계가 발생함(`audit_gpu=true, 0` FA).
- **교정 밖 장시간/대규모 탐색(`exploratory_out_of_grid_only: true`, 판정 제외):** warm 단일 슬랩 아레나 기준 `Brusselator-1D RODAS5P-PCR` `n=4096` `2.35×`, `n=8192` `4.00×`, `n=16384` `7.31×`(`1154.1 ms` vs `157.8 ms`, `bwd=4.20e-13`), `Allen-Cahn-2D s=64 n=4096 DOPRI5` `6.00×`(`41.5 ms` vs `6.9 ms`). (참고: `COST.json`의 인라인 stdout은 `8000`자에서 절단됨.)
- **분기 결정:** 본 `S06`을 **`refuted_within_scope`**로 종결하고 `S07`·`S09`를 **`blocked`** 처리하여 확인용 **360개 cold 프로세스를 `0/360`개만 실행**한다.

## R9. 민감도·교란
- 공유 호스트의 GPU/CPU 부하 변동을 반영해 모든 측정을 `ctxc resource run` 단일 팔 순차 예약으로 수행하고, 1분 loadavg 및 GPU 사용률/여유 VRAM 집계치만 기록한다.
- 측정 타이밍 실행과 JSONL `--audit-ledger` 검산 실행을 분리하여 JSONL I/O가 인계 타이밍을 오염시키지 않도록 하고, 별도 재생으로 궤적 해시 및 원장 일치를 확인한다.

## R10. 구현 계약
- 출력: `research/mosaic_shared_20261230/S06/COST.json` (`NODE_CLOSEOUT.json` 포함).
- 원시 JSON·원장·빌드 산출물: `/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s06/`.
- 동결 `Q-N06` 파일 및 105개 `Q` 체크섬 실행 전후 불변 검증 필수.
