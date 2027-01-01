# P07 · 공유 호스트의 시계와 기권 대조 — R1–R10 및 C1–C10

**계획:** `MOSAIC-RECOVERY-20270101` · **노드:** `P07` (`measurement`) · **판정:** `achieved` (단 **HOLD**, `release_eligible: false` — 본 노드는 단기 공유 호스트 시계 편향·잡음 하한 $b$와 `B_abstain` 무-GPU/동일성 대조만 측정하며, 속도 우월성·출시·캠페인 승인 권한 없음).

## R1 · 질문과 검증 대상

P03(CPU·API 수치 인증)과 P06(공개 경로 선택·이력·비용·지문 연결) 산출 바이너리(`build-verify/mosaic_cohort_cowork_v10p`, SHA-256 `2548abf526beaa00a97b79bb93e8028a8040209216be32c480e56f149bc57310`)를 고정한 상태에서 다음을 검증한다:
1. 동일 입력 `A/A` 대조에서 모든 48개 cold 팔이 100% 비트 동일한 궤적(`traj_sha256`), 수용 스텝 수, `MOSAIC-STEP-FP-V1` 스텝 지문(`step_fingerprint`)을 산출하는가?
2. `B_abstain`(`--arm B --cold-mode causal-gate --lib /nonexistent/mosaic-no-companion.so`) 24개 cold 팔이 모두 동적 로딩과 GPU 호출(`companion_loaded=false`, `gpu=false`, `launch_count=0`, `h2d_count=0`, `d2h_count=0`, `cuda_kernel_launches=0`, `cuda_h2d_bytes=0`, `cuda_d2h_bytes=0`, `libtorch_op_launches=0`) 없이 쌍을 이룬 `A`와 동일한 궤적·지문·스텝 수를 산출하는가?
3. 3개 단기 시간대(`short_window_shared_host_strata`)에서 `A/A`와 `A/B_abstain` 각각의 `solver`/`process` 시계 블록 평균 로그비 $\log(A/B)$의 95% Student-$t$ 구간 $[l, u]$가 $0$을(비율 구간 $[\exp(l), \exp(u)]$가 $1.0$을) 포함하며, 특정 순서(`AB`/`BA`)나 단일 시간대(LOSO)에 의존하지 않는가?
4. P08/P10에 전달할 정량 잡음 하한 $b = \max(|l|, |u|)$ 및 인과 게이트/지문/프로세스 오버헤드 분해는 얼마인가?

## R2 · 기존 근거와 선행 영수증

- `P03`: `6c6b68e1be0a2918f62d30abaef0a3e692139d45680264e9fd005d2084437c74` (`achieved`)
- `P06` (바이너리 출처): `7e03d62db04d53f1c05b05f458c48cc93745854ece025e2e264fd1844dbe6755` (`achieved`)
- 측정 바이너리: `build-verify/mosaic_cohort_cowork_v10p` (`2548abf526beaa00a97b79bb93e8028a8040209216be32c480e56f149bc57310`, 실행 전·후 해시 일치 검증)
- 기준 `cal-0` 지문(`P06`과 일치 확인): `ba7dce1704cf13f169986947145da47d7fd85db0d2d69a96ff580ffd2dcf915f` (`136` steps)

## R3 · 대상 케이스 및 측정 정의

- 교정 케이스: `cal-0:1e-06` (`brusselator`, `dim=256`, `RODAS5P_BANDED`, `rtol=1e-6`, `atol=1e-8`, `outputs=101`, `--emit-step-fp 1`).
- 두 시계:
  - `solver`: 네이티브 `meta["seconds"]` (공통 입력 준비 후 궤적 버퍼·세션 구성·(B의 경우) 권한 조회 및 인과 게이트 포함, stdout/stderr 직렬화·프로세스 기동 제외).
  - `process`: Python `time.perf_counter()`로 subprocess 기동부터 종료까지 측정한 벽시계 시간.
- 모든 cold 팔은 **새 프로세스 + 빈 임시 `CUDA_CACHE_PATH`**로 **단일 팔 비중첩(non-overlapping)** 실행한다. 혼잡·이상치 블록 삭제는 금지한다(`dropped_blocks=0`).
- 시간대 표기: `short_window_shared_host_strata` — 15.0초 간격으로 분리된 3개의 단기 벽시계 창(총 약 34초). **수 시간·수일 규모의 장기 시간대 층화가 아님을 명시한다.**

## R4 · 경쟁 가설

- **H0 (무편향 시계·무오버헤드 기권):** `A/A`와 `A/B_abstain` 모두 블록 평균 $\log(A/B)$의 95% Student-$t$ 구간이 $0$을 포함하며, `B_abstain`의 `k=4` prefix 계산은 전체 `136` 스텝의 일부를 재사용하므로 실질 오버헤드가 잡음 수준 이하이다.
- **H1 (슬롯 순서/드리프트 편향):** 공유 호스트 캐시·주파수 스케일링 때문에 `AB`와 `BA` 사이에 체계적 차이가 있거나, 한 시간대의 부하 급변이 전체 결과를 좌우한다.
- **H2 (기권 경로 제어비 편향):** `mosaic_query_capabilities_v2` 조회와 `k=4` prefix 루프 분리가 측정 가능한 순 오버헤드를 유발해 `A/B_abstain` 구간이 $1.0$을 벗어난다.

## R5 · 통계 모형과 판정식 유도

- 블록 설계: 각 시간대($s \in \{0,1,2\}$)마다 `AA` 4블록, `AB_abstain` 4블록을 `PCG64(20270107)`로 순열 배치(총 24블록 = 48쌍 = 96개 cold 프로세스).
- 각 블록 $i$는 인접한 두 쌍 `AB`, `BA`(첫 순서도 `PCG64(20270107)`로 고정)로 구성되며, 블록 로그비는
  $$z_i = \frac{1}{2}\Big(\log\frac{T_{A,i}^{\text{AB}}}{T_{B,i}^{\text{AB}}} + \log\frac{T_{A,i}^{\text{BA}}}{T_{B,i}^{\text{BA}}}\Big)$$
  이다. 동일 블록 내 공통 부하와 대칭 슬롯 순서 효과는 상쇄된다.
- $N=12$ 블록($\text{df}=11$, $t_{0.975,11} = 2.200985$)에 대해 95% Student-$t$ 구간 $[l, u] = \bar{z} \pm t_{0.975,11}\, s_z / \sqrt{12}$, 비율 구간 $[\exp(l), \exp(u)]$, 잡음 하한
  $$b = \max(|l|, |u|)$$
  을 산출한다. 보조 확인으로 `PCG64(20270107)` 10,000회 블록 부트스트랩 구간도 함께 기록한다.
- 자기상관: 전체 실행 순서 기준 lag-1 피어슨 자기상관과, 시간대 평균을 제거한 동일 시간대 인접(동일 대조 내) lag-1 자기상관을 분리 계산한다(시간대 간 15초 공백 혼입 방지).
- 민감도: `AB` vs `BA` 순서별 95% Student-$t$ 구간 및 시간대 하나 제외(LOSO, $N=8, \text{df}=7$) 3종 표를 산출해 단일 순서·단일 시간대 의존 여부를 판별한다.

## R6 · 반례 및 단위 검증 항목

`tests/test_recovery_clock.py`에서 다음 오류 주입·경계 조건을 단위 검증했다:
1. `PCG64` 스케줄 결정성, 시드 민감성, 시간대별 대조 수(4+4) 및 블록별 `AB`/`BA` 균형.
2. 대칭 슬롯 편향($\pm 0.2$)의 블록 내 완전 상쇄, 음수 편향 구간의 $b = \max(|l|,|u|) = |l|$ 검증, `NaN`/비양수 시간·불균형 순서 거절.
3. 단일 시간대 이상 이동에 의한 LOSO 민감성 탐지(12블록 CI는 0 배제, stratum 2 제외 시 0 포함).
4. 단조·교대·상수·짧은 시계열의 lag-1 자기상관 및 시간대 점프가 있을 때 평균 제거된 시간대 내 lag-1 자기상관(`-1.0` 복원).
5. `A/A` 궤적 해시·원본 stdout 해시·수용 스텝 수·스텝 지문 불일치 거절.
6. `B_abstain`에서 `companion_loaded=True`, `gpu=True`, `launch_count/h2d_count/d2h_count > 0`, `counters.cuda_* / libtorch_op_launches > 0`, 잘못된 `cold_mode`/`gate_decision`, 짝 `A` 대비 지문 불일치 거절.
7. 실행 시작 시 바이너리 SHA-256 불일치 거절.
8. `determine_status`의 `achieved` vs `qualified_limited` 정직 분기.

## R7 · 판별 계산 및 실측 결과 (HDD raw 보존)

- **원본 위치:** `/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P07/`
- **원본 `result.json` SHA-256:** `7e7a71815a404e03b5bd88e31be27cfa615059c7f0b9b2344adde9f1b4850c1b`
- **요약 `CLOCK.json` SHA-256:** `5a1047c740f007cde1cc55aac53cda38e2eb4d4b6268f05aa7833ada61299cfa`
- **고유 궤적 파일:** 1개(`579097eb376b09a4a56f4e64f84460de8c3ecca0e9588636c447211da4873ade.f64`, 206,848 B)

### 시간대 스냅샷 (`short_window_shared_host_strata`, 2027-01-01 UTC)

| 시간대 | 시작–종료 (UTC) | loadavg (1m) 시작→종료 | MemAvailable (kB) 시작→종료 | GPU (RTX 3070 Ti) |
|---|---|---|---|---|
| 0 | `10:23:26.126`–`10:23:27.451` | `0.413` → `0.413` | `19,141,848` → `18,986,788` | `0%`, free `7768 MiB`, `210/405 MHz` |
| 1 | `10:23:42.482`–`10:23:43.773` | `0.389` → `0.357` | `19,106,072` → `19,048,652` | `0%`, free `7768 MiB`, `210/405 MHz` |
| 2 | `10:23:58.801`–`10:24:00.113` | `0.352` → `0.352` | `19,140,096` → `18,994,584` | `0%`, free `7768 MiB`, `210/405 MHz` |

### 동일성 및 무-GPU 검증

- `A/A`: `48/48` arms 완전 일치 — `traj_sha256` = `579097eb376b09a4a56f4e64f84460de8c3ecca0e9588636c447211da4873ade` (raw stdout 재해시 동일), `accepted_steps` = `136`, `step_fingerprint` = `ba7dce1704cf13f169986947145da47d7fd85db0d2d69a96ff580ffd2dcf915f`, 불일치 `0`.
- `B_abstain`: `24/24` arms 무-GPU (`companion_loaded=false`, `gpu=false`, `launch_count=0`, `h2d_count=0`, `d2h_count=0`, `cuda_kernel_launches=0`, `cuda_h2d_bytes=0`, `cuda_d2h_bytes=0`, `libtorch_op_launches=0`, `gate_decision="CausalGateCpuAbstain"`), 짝 `A` 대비 `24/24` 궤적·지문·스텝 수 완전 일치, 위반 `0`.
- 관찰 노트: `max_backward_error`는 모든 `A` 팔에서 `1.7476227168760938e-16`, 모든 `B_abstain` 팔에서 `1.9435337809554968e-16`으로 보고된다. 이는 `run_cpu_solve`가 출력 그리드 지점(`advance_to(t[j])`)에서만 `last_backward_error()`의 최댓값을 취하는 반면 `causal-gate`는 모든 수락 스텝(`advance_one_step`)마다 최댓값을 누적하기 때문이며, 궤적과 스텝 지문은 비트 동일하다.

### 주 통계 요약 (블록 평균 $\log(A/B)$, $N=12$, Student-$t$ 95% CI)

| 대조 / 시계 | mean log | 95% log CI $[l, u]$ | ratio | 95% ratio CI | 1.0 포함 | $b = \max(\|l\|,\|u\|)$ | lag-1 (전체 / 시간대 내) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AA / solver` | `-0.009919` | `[-0.031891, +0.012052]` | `0.990130` | `[0.968612, 1.012125]` | 예 | `0.031891` | `-0.1706` / `-0.0059` |
| `AA / process` | `+0.000613` | `[-0.020678, +0.021905]` | `1.000614` | `[0.979534, 1.022147]` | 예 | `0.021905` | `+0.0847` / `-0.2139` |
| `AB_abstain / solver` | `+0.003457` | `[-0.018365, +0.025278]` | `1.003463` | `[0.981803, 1.025601]` | 예 | `0.025278` | `-0.4349` / `-0.4415` |
| `AB_abstain / process` | `+0.006661` | `[-0.010986, +0.024308]` | `1.006683` | `[0.989074, 1.024606]` | 예 | `0.024308` | `-0.2534` / `-0.2518` |

- 보수적 종합 잡음 하한: `b_conservative_max = 0.03189073286633018` (`AA / solver`), `b_ab_abstain_max = 0.02527835300781606`.
- 보조 `PCG64(20270107)` 10,000회 블록 부트스트랩 95% 비율 구간: `AA/solver` `[0.9725, 1.0096]`, `AA/process` `[0.9826, 1.0187]`, `AB_abstain/solver` `[0.9856, 1.0227]`, `AB_abstain/process` `[0.9920, 1.0225]` — 전부 `1.0` 포함.

### 순서별(`AB` vs `BA`, 각 $n=12$) 및 시간대 제외(LOSO, 각 $n=8$) 민감도

| 대조 / 시계 | `AB` 95% ratio CI | `BA` 95% ratio CI | 단일 순서 의존 | LOSO drop 0 | LOSO drop 1 | LOSO drop 2 | 단일 시간대 의존 |
|---|---|---|---|---|---|---|---|
| `AA / solver` | `[0.9678, 1.0327]` | `[0.9541, 1.0079]` | 아니오 | `[0.9553, 1.0264]` | `[0.9530, 1.0186]` | `[0.9812, 1.0089]` | 아니오 |
| `AA / process` | `[0.9620, 1.0260]` | `[0.9757, 1.0410]` | 아니오 | `[0.9623, 1.0198]` | `[0.9800, 1.0346]` | `[0.9769, 1.0326]` | 아니오 |
| `AB_abstain / solver` | `[0.9643, 1.0238]` | `[0.9857, 1.0419]` | 아니오 | `[0.9706, 1.0273]` | `[0.9783, 1.0324]` | `[0.9750, 1.0397]` | 아니오 |
| `AB_abstain / process` | `[0.9825, 1.0338]` | `[0.9799, 1.0319]` | 아니오 | `[0.9795, 1.0281]` | `[0.9867, 1.0308]` | `[0.9833, 1.0334]` | 아니오 |

### 오버헤드 분해 (`AB_abstain` 24쌍)

- `A solver`: 평균 `7.074 ms` (중앙값 `7.104 ms`, SD `0.253 ms`)
- `B_abstain solver`: 평균 `7.052 ms` (중앙값 `6.981 ms`, SD `0.314 ms`)
- `B_abstain - A` (`solver`): 평균 `-0.022 ms` (중앙값 `-0.043 ms`, 범위 `[-0.538, +0.605] ms`)
- `A process`: 평균 `9.470 ms` (중앙값 `9.453 ms`, SD `0.304 ms`)
- `B_abstain process`: 평균 `9.408 ms` (중앙값 `9.327 ms`, SD `0.322 ms`)
- `B_abstain - A` (`process`): 평균 `-0.062 ms` (중앙값 `-0.181 ms`, 범위 `[-0.649, +0.652] ms`)
- `B_abstain` `k=4` prefix 구간: 평균 `0.251 ms` (중앙값 `0.240 ms`, 범위 `[0.234, 0.306] ms` — 전체 `136` 스텝의 첫 `4` 스텝으로 재사용됨)
- `step_fingerprint` 오버헤드: `A` 평균 `0.829 ms`, `B_abstain` 평균 `0.827 ms` (대칭 과금)
- `process - solver` (기동·직렬화·종료): `A` 평균 `2.395 ms`, `B_abstain` 평균 `2.355 ms`

## R8 · 채택 및 교란/한계 명시

- **채택:** 본 단기 공유 호스트 창에서 `H0`과 일관된다. 4개 1차 비율 구간 전부 `1.0`을 포함하며, 단일 순서·단일 시간대 의존성 없음, 누락/폐기 블록 0, 동일성 및 무-GPU 100% 통과.
- **교란·한계 (정직 공개):**
  1. 3개 시간대가 15초 간격의 단기 저부하(`loadavg 0.35–0.41`, GPU `0%`) 창(`short_window_shared_host_strata`)이므로, 다시간·고부하 경합 시나리오로의 외삽 금지. P08/P10에서 동시 부하가 달라지면 `b`를 재평가해야 한다.
  2. `AB_abstain/solver`의 lag-1 블록 자기상관이 `-0.435`(시간대 내 `-0.442`)로 관찰되었다($N=12$ 표본의 표준오차 $\approx 1/\sqrt{12} \approx 0.29$ 및 유한표본 음의 편향 범위와 크게 벗어나지 않으나 기록을 보존한다).
  3. 본 대조는 `cal-0` (`RODAS5P_BANDED`, `dim=256`, CPU 기권)만 검증했으며, `B`가 향후 GPU 경로로 변경되면 대조를 갱신해야 한다.

## R9 · 구현 계약 확인

- 소유 파일만 생성: `benchmarks/run_recovery_clock.py`, `tests/test_recovery_clock.py`, `research/production_recovery_20270101/P07/{CLOCK.json,THEORY_R1_R10_KO.md}`, `/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P07/`.
- `cpp/`, `include/`, `cuda/`, `src/`, `build-verify/`, `build-cuda-verify/`, `EXECUTION_STATE.json`, `DAG.json`, `AGENTS.md`, `research/mosaic_shared_20261230/` 미수정.
- `git commit`/`git push` 미수행, `NODE_CLOSEOUT.json` 미작성.

## R10 · 검증 동결

`tests/test_recovery_clock.py` + `tests/test_shared_probe.py` 통과 및 `result.json` 원본 독립 재계산으로 동결한다.

---

## C1–C10 · 구현 및 검증 결과

- **C1 (재현 기준):** 브랜치 `research/production-recovery-20270101`, `72f6a08a07256874064355dca8c0f01c41e491bb` (tree `7070cc4c8a4a6a311e60cb3e388989591e3f2f65`). 바이너리 `2548abf526beaa00a97b79bb93e8028a8040209216be32c480e56f149bc57310`.
- **C2 (최소 실패/버그 포착):** 첫 단위 테스트 실행에서 2건 발견 및 즉시 수정 — (1) `lag1_autocorrelation_within_strata`가 시간대 평균을 빼지 않고 원시 값을 묶어 시간대 점프를 자기상관(`+0.976`)으로 오인하던 결함 → 시간대별 평균 제거 후 `-1.0` 정확 복원; (2) LOSO 테스트 fixture의 분산 0/부동소수 반올림(`1e-17`) 및 소표본($N=6$) 검정력 조정.
- **C3 (계약 확인):** 시작/종료 바이너리 SHA-256 검증, `raw_out_dir` 보호 경로 차단, 단일 팔 비중첩 실행, 빈 임시 `CUDA_CACHE_PATH`, 무삭제(`dropped_blocks=0`), `release_eligible: false`.
- **C4 (구현 파일):** `benchmarks/run_recovery_clock.py` (`abb26ede127e259f53bba418e6b7cb182556c3dc624646f0e07a71f2d84b71e4`), `tests/test_recovery_clock.py` (`3aea92316a38e074f97a28a7809e666dcff0943d90e2aa483fad8c4ae1248fa4`).
- **C5 (회귀):** `PYTHONDONTWRITEBYTECODE=1` AST 구문 검사 `AST_OK`; `.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_recovery_clock.py tests/test_shared_probe.py` → `13 passed in 0.82s`.
- **C6 (독립 재계산):** `result.json` 원본 24블록/96팔과 `trajectories/579097eb...f64`에서 `oracle.compute_traj_sha256`, 무-GPU 카운터, 4개 1차 Student-$t$ 구간 및 $b$를 별도 스크립트로 재계산하여 `<1e-12` 오차 내 일치 확인(`INDEPENDENT_RECHECK_OK`, `RAW_F64_ORACLE_HASH_OK 206848`).
- **C7 (비용 분해):** R7 참조(`solver` 7.05–7.07 ms, `process` 9.41–9.47 ms, `fp` 0.83 ms, `k=4 prefix` 0.25 ms, 캠페인 전체 36초 — 시간대 간 30초 대기 포함).
- **C8 (복구/저장):** HDD 원본 `868,470 B` (중복 제거된 궤적 1파일 `206,848 B` 포함), NVMe 가용 약 `215.9 GB` / HDD 가용 약 `487.6 GB` 유지.
- **C9 (독립 심사 준비):** `NODE_CLOSEOUT.json` 미작성. 부모 검토자의 diff 및 원본 대조 대기.
- **C10 (판정):** `achieved` (단 **HOLD**, `short_window_shared_host_strata` 범위 내 유효, 출시/캠페인 권한 없음).
