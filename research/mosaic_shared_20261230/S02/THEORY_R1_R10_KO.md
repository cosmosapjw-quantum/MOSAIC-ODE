# S02 이론 분석 (R1–R10) — 공유 환경의 시간 측정 신뢰도

- 계획 ID: `MOSAIC-SHARED-20261230`
- 노드: `S02` (`공유 환경의 시간 측정 신뢰도`)
- 측정 대상 바이너리: `build-verify/mosaic_cohort_cowork_v10p` (SHA-256 `e28687ab6b98a69a9ec080621d3ae44cfb0a92b3c23bb9fc47b5ce12f2912bfe`, `S01` 빌드 완료·측정 중 재링크 금지)

## R1. 질문과 주장
공유 워크스테이션 운용 분포에서 인접 교차 블록(`AB`/`BA` 무작위 배정) 측정기가 (a) 동일 입력 CPU A/A(`control`)의 수치·경로 동일성과 `95%` 블록 부트스트랩 구간의 `1` 포함 여부를 만족하고, (b) `CPU` vs `GPU 기권`(`cpu-abstain`) 경로의 추가 제어 비용과 순서·시간대 의존성, 프로세스 수명(`process_ns`) 대 솔버 내부 시계(`seconds`) 차이를 정량 분리하는가?

## R2. 기존 증거
- `research/mosaic_shared_20261230/CONTROL.json` (seed `20261230`, `load1 8.27–9.06`, 4블록=8쌍): `TA/TB = 1.1746 [0.6799, 1.8102]`, `AB=0.9755`, `BA=1.4142`, 수락 1,024건.
- `research/mosaic_shared_20261230/ABSTAIN.json` (seed `20261230`, 4블록=8쌍): `TA/TB = 0.7235 [0.6339, 0.8332]`, `AB=0.6854`, `BA=0.7637`, 수락 1,024건.
- 위 두 기록은 구 바이너리(`84ad7f27...`) 및 Python `3.12.16`에서 측정된 기준 진단이므로 새 바이너리(`e28687ab...`)·현재 워크스테이션 측정과 합산하지 않는다.

## R3. 정의·단위
- 블록 $b \in \{0,\dots,B-1\}$은 인접한 두 쌍(`AB` 1개, `BA` 1개)으로 구성하고, 선행 순서는 `PCG64(seed)`로 독립 무작위화한다.
- 쌍 로그비: $d_{b,o} = \log(T_A / T_B)$, 블록 로그비: $\bar d_b = \frac{1}{2}(d_{b,AB} + d_{b,BA})$.
- 노이즈 하한 경계(`S09` 공유 환경 추가 반증 입력): 동일 CPU A/A의 전체 블록 로그비 95% 구간을 $[\ell, u]$라 하면 $b_{\text{noise}} = \max(|\ell|, |u|)$.
- 시간 단위: 내부 솔버 시계 `seconds`(s, ms 환산 병기), 외부 프로세스 수명 `process_ns`(ns, ms 환산 병기).

## R4. 경쟁 가설
- (H0) 공유 부하의 공통 승법 인자는 인접 블록 `AB`/`BA` 균형으로 상쇄되어 A/A 블록 95% CI가 `1.0`을 포함한다.
- (H1) 강한 비정상 부하 드리프트, 캐시/발열 잔여효과 또는 `ABSTAIN` 분기의 `mosaic_query_capabilities_v2`·`WorkModelColdGate` 비용 때문에 순서 편향(`AB != BA`) 또는 체계적 `TA/TB < 1`이 발생한다.

## R5. 유도 및 반례
- 공통 승법 부하가 블록 내 일정하면 $d_{b,AB} = \log(\lambda T_A/(\lambda T_B)) = \log(T_A/T_B)$로 정확히 소거.
- 앞뒤 위치 로그부하 차 $\delta$가 있으면 $d_{b,AB} = \log(T_A/T_B) + \delta$, $d_{b,BA} = \log(T_A/T_B) - \delta$이므로 블록 평균 $\bar d_b$에서 $\delta$가 소거된다.
- 단, 실행 `A`가 `B`의 페이지 캐시/클럭 부스트를 바꾸는 비대칭 잔여효과 $\gamma$가 존재하면 `AB`와 `BA`의 기하평균 차가 관측된다.
- `cpu-abstain` 분기(`benchmarks/cohort_cowork_v10p.cpp`)는 `mosaic_default_solver_options_v2` + `mosaic_query_capabilities_v2` + `WorkModelColdGate::decide_cold_tier` + `std::string` 텔레메트리 할당을 추가 수행하므로 `TA/TB < 1`이 예상된다.

## R6. 사전 등록 실험 설계 (결과 열람 전 고정)
- 대상 셀: `cal-3:1e-08` (Allen–Cahn 주기 `32x32`, `DOPRI5_DENSE`, `rtol=1e-8`, `atol=1e-10`).
- **3개의 독립 운용 시간대**(`W1`, `W2`, `W3`): 세션 내 서로 다른 실제 작업 시점에 실행(저부하 선별·대기 금지).
  - `W1`: seed `2026123001`, `--blocks 4` (8쌍 `control` + 8쌍 `cpu-abstain`).
  - `W2`: seed `2026123002`, `--blocks 4` (8쌍 `control` + 8쌍 `cpu-abstain`).
  - `W3`: seed `2026123003`, `--blocks 4` (8쌍 `control` + 8쌍 `cpu-abstain`).
- 총합: 모드당 `12`블록(`24`쌍, `48`회 시간 측정 + `48`회 비계측 재생 = `96`회 실행/모드, 합계 `192`회 실행).
- 저장 경로: `/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s02/w{1,2,3}_{control,abstain}` (미사용 신규 디렉터리, `--keep-ledgers`).
- 자원 보호: CPU 1스레드(`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`), `ctxc resource run --cores 1 --ram-mib 1024`, 측정 중 재링크 금지, 타 작업 프로세스 이름·인자 미저장(집계 `load1`, GPU `util/mem_free`만 기록).

## R7. 산출 지표
- 시간대별 및 통합 `TA/TB` 기하평균, 10,000회 블록 부트스트랩 95% CI, `b_noise = max(|log lo|, |log hi|)`, `AB` 대 `BA` 순서별 로그비, 인접 블록 1차 자기상관(lag-1 autocorrelation), `process_ns` 대 `seconds` 비율 및 오버헤드(`process_ms - solver_ms`), 부하(`load1`) 및 GPU 사용률 층별 요약, 101시점·64스텝·궤적 해시·독립 원장 검산 일치율.

## R8. 판정 기준
- A/A `control` 모든 쌍에서 101시점·수락 수(64)·궤적 해시 일치 및 `false_acceptances == 0`(정수), 통합 95% 블록 CI가 `1.0` 포함.
- `cpu-abstain`의 `TA/TB` 불확실성·순서 효과를 정직하게 기록하고, `S09`에서 `log` 이득 하한이 `b_noise`를 초과해야만 실질 개선으로 인정한다.

## R9. 민감도·교란
- 시간대 `W1`–`W3`가 3개뿐이므로 모집단 추론 대신 관측된 공유 운용 분포의 민감도 검정으로 해석한다.
- 실행기/OS 스케줄러가 부과하는 잔여 변동은 선택적 삭제 없이 모든 사전 등록 표본을 그대로 보존한다.

## R10. 구현 계약
- `benchmarks/shared_probe.py`의 측정·비계측 사후 재생 분리를 유지하고, 측정 전후 바이너리 SHA-256을 대조해 불변(`e28687ab...`)을 확인한다.
- 모든 `W1`–`W3` 완료 후 `S02/CLOCK.json`과 `S02/NODE_CLOSEOUT.json`을 작성하고 독립 `C9` 감사를 거친다.

## 사후 정오(Errata, C9 감사 `a7399866` 반영)
- **R5 코드 경로 정정**: `benchmarks/cohort_cowork_v10p.cpp:1687–1693`에서 `cold_mode == "cpu-abstain"`일 때 삼항 연산자가 단락되어 `WorkModelColdGate::decide_cold_tier`는 호출되지 않는다(`gate` 모드 전용). 또한 `2042–2043`행의 `"CpuOnly"`·`"B"` 대입은 기본값과 동일한 SSO 크기 문자열이어서 힙 할당을 유발하지 않으며, 실제 추가 호출은 `mosaic_default_solver_options_v2` + `mosaic_query_capabilities_v2`뿐이다.
- **R7 지표 보강**: `S02/CLOCK.json`에 `process_over_solver_ratio_{A,B}_median`, `process_ns` 통합/창별 비율과 95% CI, 창 내부 9쌍만의 `lag1_block_autocorr_within_window`, `W1 cpu-abstain [1.0473, 1.1562]`·`W3 control process_ns [0.9588, 0.9980]` 설명, `cpu_abstain_noise_bound_sensitivity_b_log=0.074821`을 보강했다.
- **R6/R9 한계 메모**: `W1`–`W3`는 총 3분 5초(`04:09:55Z`–`04:13:00Z`) 구간에서 실행됐으며 `load1` 60초 이동평균보다 짧은 순간 경합·클럭 변동을 다 포착하지 못한다. `control`과 `cpu-abstain`은 창별로 동일 시드를 공유해 동일 배정 순서를 썼다. `outputs==101`은 `shared_probe.py` 실행 중 검증되며 `traj_sha256`에 간접 결합된다.
