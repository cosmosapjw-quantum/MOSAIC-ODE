# M10P-N04 완료 보고서 — 폐루프 GPU `Block-GMRES/JFNK` 다중 모듈 결합 및 80회 L3 팩토리얼

- **계획 / 노드:** `MOSAIC-V10P-PRODGRADE-20261226` / `M10P-N04`
- **기준 커밋:** `14d12d2d9e5bd547ed4524595d1a488254255b27`
- **판정:** `achieved` (독립 C9 감사 `868b60f8-62b7-4f3c-8554-13a305bf96bd`: **`PASS_WITH_MINOR_NOTES`**, `MEDIUM-1` `BAGETHMW` `racecheck` 보강 완료)
- **LLM 실행 정책:** 100% Gemini (`Model="inherit"`, 로컬 LLM/Bonsai 27B 0건)
- **호스트 부하:** `shared_host` (`/proc/loadavg` 시작 `[20.69, 23.60, 23.21]`, 종료 `[31.36, 29.38, 26.74]`)

## 1. 주요 구현 내용

1. **잠금 4심볼 ABI 유지 (`include/mosaic_ode/trajectory_cuda_kernels.hpp`, `cuda/fast_companion_api.cu`):**
   - `mosaic_fast_cuda_traj_api_v1`의 `void *reserved[8]`를 `jfnk_workspace_create`, `jfnk_workspace_destroy`, `jfnk_bdf_solve_host` + `void *reserved[5]`로 인플레이스 교체(`sizeof == 128` 불변, C11 엄격 검증 통과, `libmosaic_cuda_fast.so` 공개 심볼 정확히 **4개**, `libtorch`/`libnvrtc` `DT_NEEDED` 0건).
2. **폐루프 `CouplingMode::ClosedLoopSolverCoupled` (`cuda/closed_loop_jfnk.cu`, `cpp/cowork/integrated_driver.cpp`):**
   - `--fmad=false` 단일 블록(256 스레드) 행렬-비의존 Newton-FGMRES(m)/JFNK GPU 커널 및 CPU 대칭 미러(가변 스텝 BDF1/BDF2 + 3차 Hermite 밀집 출력). `ShadowSidecarVerified`는 기본값으로 100% 보존하여 `tests/test_v10r_factorial.py` 무수정 통과.
   - `W` 윈도우 웜스타트, `M` `FP32` rank-4 SPD BFGS SMW 우측 전처리(FP64 캐패시턴스·조건수·곡률 가드 + `D_0^{-1}` 롤백), `E+T+H` 구조/위상 가지치기 및 BDF Newton 호모토피(`s=0.5`), `A` `NdShadowProbe` 라우팅, `G` GPU JFNK 결합.
   - 모든 수락 스텝은 독립 FP64 원 이산 BDF 잔차(`<= 0.05`) + 가변 스텝 Milne LTE(`<= 1.0`) 게이트를 무조건 통과(**거짓 수락 0건**). GMRES 리스타트 시 `q_tmp` 전역 메모리 RAW 레이스(`__syncthreads()` 누락)를 검출·수정하여 `BG`=`B` 정합성 확보.

## 2. 80회 신규 미캐시 폐루프 L3 결과 (`Brusselator 1D n=512, tau=1e-4, rtol=1e-6, atol=1e-8`)

- `unavailable: {}`, `total_false_acceptances: 0`, `all_repeats_matched_tau: true`, 전 16개 팔 5회 반복 작업량 **100% 결정론적**.
- **`B` vs `BG`:** `N 1703 -> 1702`, `K 14017 -> 14016`, 동일 오차 `[3.94e-5, 8.81e-5]`.
- **`BW` vs `B`:** `W=859` 웜스타트로 `N 1703 -> 859 (-49.6%)`, `K/JVP 14017 -> 4320 (-69.2%)`.
- **`BGETHMW` / `BAGETHMW` vs `B`:** 전 8개 모듈 동시 작동하며 `K -68.0% / -68.7%`, `JVP -61.8% / -62.4%`, `N -41.2% / -23.5%`.
- **정직한 부정 결과 및 C9 공시 (`HIGH-1`, `MEDIUM-2`, `MEDIUM-3`):**
  - `HIGH-1`: `H` 구조 내부의 기존 정상상태 `homotopy_continue`(`f(y; B=lambda)=0`)가 **0% 수락률**(`homotopy_verified_bdf1 == 0`)로 실행되어 `BEH` 실행 시간의 `99.3%`(`90.167 s`, `N=55289`)를 차지함. 따라서 `BETH` vs `BEH`의 `5.17x`(`90.17s -> 17.46s`) 차이는 `T`가 낭비 호출을 `7695 -> 1710 (-77.8%)`로 가지치기한 효과이며 순수 BDF 구조 가속으로 과장하지 않음. 실제 수락된 `H` 구조(`854/855/10/31`)는 모두 후속 `s=0.5` BDF Newton 호모토피에서 나왔으며, `BGETHMW`/`BAGETHMW`에서 `eess_seeds_accepted == 0`(`W` 지배).
  - `BM`: 곡률 정렬 단위 테스트(`weaveode_closed_loop_jfnk`)에서는 `n=512: 43 -> 6 (-86.0%)`, `n=2048: 75 -> 1 (-98.7%)`로 대폭 절감했으나, 858스텝 1D Brusselator 밀집 확산 스펙트럼에서는 `K +4.8% (14017 -> 14690)` 증가.
  - `n=512` cold 단일 IVP에서는 CPU `B`(`0.195 s`)가 GPU 최고 팔 `BA`(`0.531 s` raw / `0.223 s` active)를 앞서므로 `FROZEN_PRODGRADE_POLICY.json`(`policy_sha256: 842dbd11...`, `M10P-N01` `84a2764e...` 체이닝)에서 CPU 기본값 유지(`pruned: []`).
  - `MEDIUM-2/3`: `bdf_rtol_scale=0.01`/`rescue_trigger_wrms=50.0`는 `cal-0`/`cal-1` 기준으로 설정(스크립트 상수화; 확인 격자 `n=2048/4096` 미접근)되었고 `decision_basis`는 `n=512` L3 원장을 요약함. `work.fallbacks` 실패 호모토피 2중 카운트, `BM`(M on/G off) 카운터 편차, `psi_hom` 임시 벡터 할당 및 `G_ETH`/`MW_BGETH`의 암달 희석 해석도 함께 공시.

## 3. 새니타이저 및 검증

- `build-verify`: `10/10` · `build-verify/asan`: `10/10` + 폐루프 `B` `RC=0` (`asan_ubsan.log`)
- `build-cuda-verify`: `24/24` · `pytest`: `7/7` (`test_v10p_factorial`, `test_v10r_factorial`, `test_v10p_calibration`, `test_v10p_plan`)
- `compute-sanitizer` (`compute_sanitizer.log`):
  - `weaveode_closed_loop_jfnk`: `memcheck`/`racecheck`/`synccheck` 전량 `0 errors/hazards, RC=0`.
  - `BAGETHMW` 전체 858스텝: `memcheck`/`synccheck` `0 errors, RC=0`.
  - `BAGETHMW --max-attempts 15` (`MEDIUM-1` 보강): **`racecheck` `0 hazards (0 errors, 0 warnings)`** (`RC=3` 예상 종료, 6개 공실행 커널 커버).
