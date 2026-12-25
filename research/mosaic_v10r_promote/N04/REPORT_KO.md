# M10R-N04 실행 보고서 — 전차원 벡터 축소 토폴로지/EESS, 다중 레인 호모토피, Rank-`r` SMW 온라인 어댑터 및 벡터 CUDA Graph 에폭

**계획:** `MOSAIC-V10R-PROMOTE-20261225` · **노드:** `M10R-N04` · **판정:** `completed / qualified_limited`
**정책:** Gemini 단독 수행(Bonsai 27B 및 로컬 LLM 미사용). 동결 `MOSAIC-V10-PROD-20261214` (`371bd47`, `HOLD`) 및 `N01`–`N03` 기록, 기존 마이크로 슬라이스(`reduced_topology.cu`, `homotopy.cu`, `online_adapter.cu`, `graph_epoch.cu`)는 일체 수정하지 않았다.

## 핵심 구현 및 이론 검증(`R1–R5`)

1. **`VectorReducedEess` (`cuda/vector_topology_homotopy.cu`, `--fmad=false`, `R1`):**
   - `n in [2, 4096]`, `d in [2, 4]`, `m <= 11`에 대해 장치 상주 이중 재직교화 MGS(`||Q^T Q - I_d||_max <= 1e-12`)와 예측자 중심 축소 좌표 리프트 `y_k = y_pred + Q xi_k`를 수행하고, Brusselator 1D `FP64` 이산 BDF1 잔차 `r_k = y_k - y_prev - h f(y_k)` WRMS를 GPU에서 직접 평가한다.
   - `GF(2)` Vietoris–Rips `H0/H1` 요약은 스케줄링 힌트 전용(`is_homotopy_equivalence_claim == 0`)이다.
   - **트랜잭션 격리:** `init_committed` 진입 즉시 `eess_has_staging = false`를 초기화하고, `project_and_score`는 스테이징 버퍼만 기록한다. `commit_or_rollback`은 `solver_accepted && isfinite(residual) && residual <= tol && summary.valid`일 때만 스크래치 `d_xi_work`를 거쳐 유한성 검증 후 `xi_k' = xi_k - Q^T (y_pred_new - y_pred_stage)` 수송을 커밋하며, 기각 시 **0바이트 누수**(`memcmp == 0`)를 보장한다.
2. **`VectorMultiLaneHomotopy` (`cuda/vector_topology_homotopy.cu`, `--fmad=false`, `R3`):**
   - `MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD`는 영-플럭스 1D **Neumann 라플라시안**(`y_{-1}=y_0, y_n=y_{n-1}`)을 사용한다. 비정규화 Dirichlet(`eps=0.05`)는 `n=512`에서 `O(eps^2/n^4) ~ -8.8e-13` 경계층 커스프를 형성하고 정규화 Dirichlet(`eps/dx^2`)는 `n=4096`에서 `3.32e-10` FP64 소거를 일으켜, 차원 독립 단순 폴드 `(y=0, lambda=0)`(`ker J_y(0,0) = span{1}`)를 유지하는 Neumann을 선택했다.
   - **Lane 0 (`REGULAR_NEWTON`):** `COUPLED_FOLD` (`n=512..4096`, `max_f=0.000e+00`, `4 steps`) 및 `BRUSSELATOR_1D` (`n=512`, `B: 2.0 -> 3.0`, `max_f=1.435e-12`).
   - **Lane 1 (`PSEUDO_ARCLENGTH_FOLD`):** RMS 계량 `(1/n) t_y^T (y - y_0) + t_lambda (lambda - lambda_0) - ds = 0`과 `dl_nonzero_prev` 전환점 부호 감지를 적용해 `COUPLED_FOLD` 단순 폴드를 매끄럽게 통과(`dl_init=-0.7071 -> dl_final=+0.7325`, `min_align=0.9873`, `y_mid=0.5380`, `max_f=1.351e-12`, 모든 성분 `> 0.2`)하고, 경계 `+coeff / A` 도함수를 수정한 `BRUSSELATOR_1D`에서도 `n=2` (`max_f=0.000e+00`) 및 `n=512` (`5 steps, 4 Newton iters, max_f=2.390e-12`) 수렴 및 중앙 유한차분 일치를 확인했다.
   - **Lane 2 (`FUNCTION_ONLY`):** `MOSAIC_DERIV_FORBIDDEN` 하에서 Lane 0/1은 `MOSAIC_PERMISSION_DENIED`로 차단하고, Lane 2는 감쇠 고정점 + Anderson(`m <= 3`)으로 **`jacobian_evals == 0`, `jvp_evals == 0`, `fd_rhs_evals == 0`, `linear_solves == 0`**을 엄격히 유지한다(음의 가지 `y < 0` 수축 가정 명시).
3. **`RankROnlineAdapter` (`cuda/vector_online_graph.cu`, `--fmad=false`, `R2`):**
   - 사전 학습 가중치 **0개**(콜드 스타트 `U=V=0, active_rank=0`)에서 `learn_stream` 상 `FP32` SMW rank-`r` (`r <= 4`) Broyden 할선 갱신을 수행하며 `evt_compute_to_learn` / `evt_learn_to_compute` 이벤트 순서로 보호한다.
   - **SMW 조건수 가드식:** `C = I_r + V^T D_0^{-1} U`를 FP64로 구성해 `eta in (0, 1]`, `s^T y_sec > 0`, `||u_j||_2, ||v_j||_2 <= factor_norm_cap`, `min_piv >= min_pivot_tol * max(1, ||C||_F)`, `|det(C)| >= min_pivot_tol^r`, `kappa_F(C) <= 1 / min_pivot_tol`, `kappa_F(C) * (1 + ||V^T D_0^{-1} U||_F) * 2^{-24} <= 1e-2`, 및 FP64 할선 잔차 엄격 감소를 모두 만족해야 채택한다. 실패 시 `rollbacks++`, `streak++`(`streak >= 3` 시 기권).
   - `propose_smw`는 무조건 FP64 원방정식 잔차를 재평가해 `NaN`/`Inf`/`1e6`/부호 반전/특이 입력 주입 하에서도 **위양성(false acceptance) 0건**을 달성했다. `adapter_write_factors_unchecked`는 공개 ABI v1에서 제거했다(`reserved[5]`).
4. **`VectorGraphEpoch` (`cuda/vector_online_graph.cu`, `--fmad=false`, `R4`):**
   - 고정 장치 포인터(`is_pointer_stable() == true`, `arena_fingerprint()` 불변)에 바인딩된 `cudaGraphCondTypeWhile` 조건 노드로 `MOSAIC_EPOCH_MODEL_DIAG_STIFF` (`limit <= 16`) 적응 BDF1 스텝 더블링을 **단 1회의 호스트 `cudaGraphLaunch`**(`host_launches=1`)로 실행한다. `n=512, 2048, 4096` 및 `max_attempts in {1, 5, 16}`에서 호스트 루프와 **비트 완전 일치(`max_diff=0.000e+00`)**.
   - 수정 라운드 1 중 `vec_block_max_finite`에 `all_ok` 대신 유한성 플래그 `all_fin`을 전달하도록 수정해, 유한 기각 잔차가 `NaN`으로 변환되는 결함을 제거했다.
5. **ABI 및 의존성 격리 (`cuda/fast_companion_api.cu`, `cuda/mosaic_cuda_fast.map`, `cpp/cowork/companion_loader.cpp`):**
   - `libmosaic_cuda_fast.so`: `libtorch` 의존성 **0개**, 공개 심볼 정확히 **3개**(`mosaic_get_fast_cuda_api_v1`, `mosaic_get_fast_cuda_pde_api_v1`, `mosaic_get_fast_cuda_vector_api_v1`).
   - `weaveode_vector_modules`: `libtorch` 및 `libcudart` `DT_NEEDED` **0개**.

## 검증 증거 및 `qualified_limited` 사유

- `build-verify` Release CTest: **`7/7` passed** (`0.02s`)
- ASan/UBSan CTest: **`7/7` passed** (`0.25s`, `asan_ubsan.log`)
- `build-cuda-verify` CUDA+LibTorch CTest (`-E cowork_switcher`): **`18/18` passed** (`8.86s`, `vector_modules` `3.47s`, `libtorch_bridge_smoke` `0.67s`)
- `weaveode_cowork_switcher skip_timing_assert`: **passed** (`dim16 fast_cuda` 검증; 기존 `mu=100` 지연 감도 플레이크는 `CompanionLoader` 무관)
- `compute-sanitizer` (`memcheck` / `racecheck` / `synccheck`): **3종 모두 0 errors / 0 hazards / 0 warnings** (`compute_sanitizer.log`)
- `pytest`: **`73 passed`** (`15.80s`)
- **`qualified_limited` 범위 제한:** `vec_homotopy_banded_solve_kernel<<<1, 1>>>` 순차 슬라이딩 LU, `RankROnlineAdapter` 동기 반환(무경합 우선, 실시간 스트림 중첩 없음), `VectorGraphEpoch`의 `MOSAIC_EPOCH_MODEL_DIAG_STIFF` 한정(비선형 Brusselator 그래프 에폭 제외), `COUPLED_FOLD` Neumann 경계 조건 및 Lane 2 음의 가지 수축 가정. 상세 내역은 `C9_REVIEW.md`에 기록했다.
- 다음 실행 노드: `M10R-N05` (통합 네이티브 다중 모듈 궤적 드라이버 `B,W,E,T,H,M,G,A` 및 8조합 L3 요인 실험 원장)