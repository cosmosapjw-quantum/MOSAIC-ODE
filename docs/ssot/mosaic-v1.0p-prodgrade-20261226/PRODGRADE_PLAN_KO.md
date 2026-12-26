# MOSAIC-ODE v1.0p 프로덕션 품질 업그레이드 계획 (`PRODGRADE_PLAN_KO`)

**Plan ID:** `MOSAIC-V10P-PRODGRADE-20261226` · **버전:** `1.0.0` · **동결 부모 계획:** `MOSAIC-V10-PROD-20261214, MOSAIC-V10R-PROMOTE-20261225` (`1fd33a4` `SCOPED_RC`).

**LLM 실행 정책:** `gemini_only_no_local_llm_no_bonsai_27b` — 모든 구현·리서치·독립 C9 리뷰는 Gemini(`Model="inherit"`) 단독으로 수행하며 Bonsai 27B 및 모든 로컬 LLM(`127.0.0.1`)을 배제한다.

## 전역 불변식

- 고정 **6개 노드**(`M10P-N01`–`M10P-N06`), 각 이론 R5 + 코딩 C5 = **총 60개 유한 스케치**; 최초 계획 스냅샷은 모두 `NOT_RUN`.
- 동결된 v1.0(`HOLD`) 및 v1.0r(`SCOPED_RC`) 원장 해시는 일체 변경하지 않는다(`tests/test_v10_closeout.py`, `tests/test_v10r_closeout.py`).
- 모든 스텝 수락 권한은 `FP64` 원 방정식 잔차·독립 오차·제약조건 게이트에 귀속된다.
- 모든 수치 `.cu` 커널은 `--fmad=false`로 컴파일하며 `libmosaic_cuda_fast.so`/`libmosaic_nvrtc_fast.so`는 zero-`libtorch`를 유지한다.

## 고정 6-노드 DAG

```mermaid
flowchart TD
  N01["M10P-N01 Dense/Events/Auto & Cal v2"]
  N02["M10P-N02 Device-Resident CUDA Traj"]
  N03["M10P-N03 AST-Validated NVRTC ODE"]
  N04["M10P-N04 Closed-Loop JFNK & L3 v2"]
  N05["M10P-N05 solve_ivp API & 12-Battery"]
  N06["M10P-N06 Final Qual, Wheel & C9 Gate"]
  N01 --> N02
  N02 --> N03
  N01 --> N04
  N02 --> N04
  N03 --> N05
  N04 --> N05
  N01 --> N06
  N02 --> N06
  N04 --> N06
  N05 --> N06
  N01 -.-> N06
  N02 -.-> N06
  N03 -.-> N06
  N04 -.-> N06
  N05 -.-> N06
```

## 노드 요약표

| ID | 목표 | 선행 노드 | 출력 포트 | 계획 상태 |
|---|---|---|---|---|
| [M10P-N01](nodes/M10P-N01.md) | Continuous Dense Output (DOPRI5/TSIT5/BDF), Event Engine, PolyAutoSession & 12/12 Strict-Ratio Calibration | 없음 | `continuous_dense_events_autoswitch`, `frozen_halfgrid_strict_calibration_v2` | `ready` |
| [M10P-N02](nodes/M10P-N02.md) | Fully Device-Resident Multi-Output Adaptive Custom CUDA Trajectory Kernels (RODAS5P Block-PCR & 2D Halo DOPRI5/TSIT5) | M10P-N01 | `device_resident_rodas5p_trajectory_cuda`, `device_resident_2d_erk54_trajectory_cuda` | `planned` |
| [M10P-N03](nodes/M10P-N03.md) | Zero-LibTorch AST-Validated NVRTC Runtime User-ODE/PDE Compiler & Disk PTX Cache | M10P-N02 | `safe_ast_nvrtc_ode_compiler`, `zero_gil_custom_rhs_gpu_trajectory` | `planned` |
| [M10P-N04](nodes/M10P-N04.md) | Closed-Loop GPU Block-GMRES/JFNK Multi-Module Solver Coupling (B,W,E,T,H,M,G,A) & Closed-Loop L3 Factorial Ledger | M10P-N01, M10P-N02 | `closed_loop_gpu_jfnk_driver`, `closed_loop_l3_interaction_ledger` | `planned` |
| [M10P-N05](nodes/M10P-N05.md) | Production-Quality Public mosaic_ode.solve_ivp Facade & 12-Problem Canonical Verification Battery | M10P-N03, M10P-N04 | `production_solve_ivp_facade`, `canonical_12problem_battery_verified` | `planned` |
| [M10P-N06](nodes/M10P-N06.md) | 180-Pair Device-Resident Cold/Warm Qualification (180/180 Strict matching), Hardened Relocatable Wheel & Whole-Branch C9 Final Gate | M10P-N01, M10P-N02, M10P-N03, M10P-N04, M10P-N05 | `v10p_qualification_report`, `v10p_release_closeout` | `planned` |

---

## M10P-N01 — Continuous Dense Output (DOPRI5/TSIT5/BDF), Event Engine, PolyAutoSession & 12/12 Strict-Ratio Calibration

**목표:** Add zero-alloc quartic continuous dense output for DOPRI5/TSIT5 and Nordsieck dense output for BDF1-5, populate RODAS5P backward error on Dense/Banded, build Brent-Dekker event engine and auto-switching PolyAutoSession, and achieve 12/12 strict matching()<=1.25 confirmation via disjoint half-grid calibration.

**계획 상태:** `ready` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10P-N01`. 이 문서는 `tools/render_mosaic_v10p_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10p_prodgrade/N01/`.

### 선행 입력과 의존성

- Closed SCOPED_RC baseline commit 1fd33a4 with immutable v1.0 and v1.0r ledgers
- Existing Rodas5pWorkspace, PersistentExplicitSession, BdfNordsieckWorkspace, and disjoint cal half-grids

| producer | port | 진입 조건 |
|---|---|---|
| 없음 | 없음 | 루트 기준 입력에서 시작 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음.

### 출력 계약

| port | 의미 |
|---|---|
| `continuous_dense_events_autoswitch` | Zero-alloc DOPRI5/TSIT5/BDF dense output, Brent-Dekker event root finder, RODAS5P Dense/Banded backward error, and PolyAutoSession. |
| `frozen_halfgrid_strict_calibration_v2` | Disjoint half-grid calibration policy v2 with deterministic policy_sha256 achieving 12/12 strict matching()<=1.25 confirmation. |

### 가정·적용 범위

- Identity-mass ODE mainline; existing clipped PersistentExplicitSession behavior remains 100% backward compatible
- Calibration grids stay strictly disjoint from confirmation grids with zero reference peeking

### 범위 밖 목표

- No modification of frozen v1.0, closed v1.0r, qualification.py, or reference NPY files
- No GPU cold speedup claim prior to M10P-N06

### 현재 소스 접점

- include/mosaic_ode/poly_backbone.hpp
- cpp/integrators/dopri5_session.cpp
- cpp/integrators/bdf_nordsieck.cpp
- cpp/integrators/rodas5p_causal.cpp

### 신규 파일 위치 — proposed

- include/mosaic_ode/poly_session.hpp
- cpp/integrators/poly_session.cpp
- tests/cpp/test_dense_events_autoswitch.cpp
- benchmarks/cohort_cpu_v10p.cpp
- benchmarks/calibrate_v10p_policy.py
- tests/test_v10p_calibration.py

### 인터페이스·계산식 — proposed

- PersistentExplicitSession::evaluate_dense(double theta, double *y_out) const noexcept
- BdfNordsieckWorkspace::configure_schedule/advance_to/evaluate_dense
- PolyAutoSession::configure/advance_to/evaluate_dense

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10P-N01-A1 | DOPRI5/TSIT5 quartic dense output and BDF1-5 Nordsieck dense output satisfy endpoint continuity (<1e-15), expected global order (>=4.0 for RK5(4), q for BDFq), and 0 heap allocations; RODAS5P Dense/Banded populate last_backward_error_. | tests/cpp/test_dense_events_autoswitch.cpp under Release and ASan/UBSan. |
| M10P-N01-A2 | Brent-Dekker event engine locates directional/non-directional/terminal roots to <=1e-13 chronologically within steps using dense output only. | tests/cpp/test_dense_events_autoswitch.cpp analytic event fixtures. |
| M10P-N01-A3 | PolyAutoSession detects stiffness (e.g. Van der Pol mu=100,1000) and switches between explicit RK and stiff implicit solvers while preserving events, dense output, and exact counters. | tests/cpp/test_dense_events_autoswitch.cpp regime-switch regression. |
| M10P-N01-A4 | Disjoint half-grid calibration v2 produces deterministic policy_sha256 and achieves 12/12 confirmation cells passing strict benchmarks.qualification.matching(tau, ...) (ratio <= 1.25 including all 3 Gray-Scott cells). | benchmarks/calibrate_v10p_policy.py and tests/test_v10p_calibration.py. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | Unclipped dense interpolation overshoots stiff transient or loses order below 4.0. | Verify Shampine/Tsitouras coefficients against exact degree-4 polynomials and invalidate has_last_step_ before trial writes. |
| `implementation` | Event root missed when two sign changes occur or terminal stop leaks past event time. | Sub-sample dense output bracket (e.g., 8 sub-intervals) and truncate committed checkpoint to t_event. |
| `numerical` | Gray-Scott half-grid calibration still fails strict 1.25 ratio on confirmation grid. | Document honestly and inspect step-size/error ratio physics without touching qualification.py or confirmation references. |
| `implementation` | Regression in legacy clipped PersistentExplicitSession tests. | Keep unclipped_dense_schedule=false default and verify test_poly_cpu_backbone passes bit-identically. |

**Fallback:** Retain opt-in legacy clipped mode and record any failing confirmation cell verbatim without relaxing thresholds.

### 유한 자원·종료 규약

```json
{
  "max_dim": 4096,
  "max_attempts_per_cell": 100000,
  "calibration_repeats": 3,
  "wall_seconds_per_run": 120
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: CALIBRATION_POLICY_V2.json, cpu_confirmation_12cells.jsonl, asan_ubsan.log, C9_REVIEW.md, REPORT_KO.md, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Verify DOPRI5 Shampine-Hairer and TSIT5 Tsitouras 2011 quartic dense-output coefficients on degree-4 polynomials. 산출: `research/mosaic_v10p_prodgrade/N01/REPORT_KO.md`
- [ ] **R2.** Derive Nordsieck backward-history dense polynomial mapping Z_k to arbitrary theta in [0,1] for orders q=1..5. 산출: `research/mosaic_v10p_prodgrade/N01/REPORT_KO.md`
- [ ] **R3.** Verify Brent-Dekker bracket preservation and terminal-event truncation error invariants. 산출: `research/mosaic_v10p_prodgrade/N01/REPORT_KO.md`
- [ ] **R4.** Analyze Lipschitz stiffness-switch hysteresis preventing chattering inside PolyAutoSession. 산출: `research/mosaic_v10p_prodgrade/N01/REPORT_KO.md`
- [ ] **R5.** Audit disjoint half-grid unclipped Gray-Scott error ratio against external Radau-BDF floor. 산출: `research/mosaic_v10p_prodgrade/N01/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Write RED tests in tests/cpp/test_dense_events_autoswitch.cpp for dense order, events, backward error, and auto-switch. 산출: `tests/cpp/test_dense_events_autoswitch.cpp`
- [ ] **C2.** Implement DOPRI5/TSIT5 quartic dense output, unclipped_dense_schedule, BDF dense sessions, and RODAS5P backward error. 산출: `cpp/integrators/dopri5_session.cpp`
- [ ] **C3.** Implement Brent-Dekker event engine and PolyAutoSession in include/mosaic_ode/poly_session.hpp and cpp/integrators/poly_session.cpp. 산출: `cpp/integrators/poly_session.cpp`
- [ ] **C4.** Implement benchmarks/cohort_cpu_v10p.cpp and benchmarks/calibrate_v10p_policy.py and run disjoint calibration + 12-cell confirmation. 산출: `research/mosaic_v10p_prodgrade/N01/CALIBRATION_POLICY_V2.json`
- [ ] **C5.** Run Release/ASan/CUDA CTest, pytest, isolated Gemini C9 audit, and write NODE_CLOSEOUT.json. 산출: `research/mosaic_v10p_prodgrade/N01/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `cpu_and_python`. 기대 판정: All CPU CTests pass and 12/12 confirmation cells pass strict matching()<=1.25.

```bash
cmake --build build-verify --parallel && ctest --test-dir build-verify --output-on-failure && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v10p_calibration.py
```

---

## M10P-N02 — Fully Device-Resident Multi-Output Adaptive Custom CUDA Trajectory Kernels (RODAS5P Block-PCR & 2D Halo DOPRI5/TSIT5)

**목표:** Eliminate per-step host-device ping-pong via 1-H2D/1-D2H cooperative/persistent custom CUDA (--fmad=false) adaptive multi-output trajectory kernels for Brusselator 1D RODAS5P block-PCR and 2D halo Gray-Scott/Allen-Cahn DOPRI5/TSIT5, plus native $ORIGIN/../mosaic_ode/ CompanionLoader discovery and real-LTE fallback.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10P-N02`. 이 문서는 `tools/render_mosaic_v10p_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10p_prodgrade/N02/`.

### 선행 입력과 의존성

- Continuous dense output coefficients from M10P-N01
- Existing zero-LibTorch libmosaic_cuda_fast.so ABI v1 (3 symbols)

| producer | port | 진입 조건 |
|---|---|---|
| M10P-N01 | `continuous_dense_events_autoswitch` | DOPRI5/TSIT5 dense output verified order >= 4.0 and RODAS5P backward error verified. |

**판정만 합류하는 노드(`decision_dependencies`):** 없음.

### 출력 계약

| port | 의미 |
|---|---|
| `device_resident_rodas5p_trajectory_cuda` | 1-H2D/1-D2H persistent/cooperative FP64 (--fmad=false) adaptive Brusselator 1D RODAS5P block-PCR multi-output trajectory kernel with real-LTE CPU fallback. |
| `device_resident_2d_erk54_trajectory_cuda` | 1-H2D/1-D2H persistent/cooperative FP64 (--fmad=false) adaptive 2D halo Gray-Scott and Allen-Cahn DOPRI5/TSIT5 multi-output trajectory kernels. |

### 가정·적용 범위

- libmosaic_cuda_fast.so links zero libtorch and zero libnvrtc, exporting strictly 4 version-scripted C11 symbols
- All kernels compile with --fmad=false and pass memcheck/racecheck/synccheck with zero errors

### 범위 밖 목표

- No conditional-graph launch inside the persistent trajectory kernel (keeps synccheck 100% clean)
- No silent step_fixed or hardcoded wrms fallback acceptance

### 현재 소스 접점

- cuda/block_banded_pcr.cu
- cuda/pde_workspace_internal.cuh
- cuda/fast_companion_api.cu
- cuda/mosaic_cuda_fast.map
- include/mosaic_ode/companion_loader.hpp
- cpp/cowork/companion_loader.cpp

### 신규 파일 위치 — proposed

- include/mosaic_ode/trajectory_cuda_kernels.hpp
- cuda/device_trajectory_kernels.cu
- tests/cuda/test_device_trajectory_kernels.cpp

### 인터페이스·계산식 — proposed

- mosaic_get_fast_cuda_traj_api_v1(mosaic_fast_cuda_traj_api_v1 *out)
- CompanionLoader::traj_api() const noexcept
- CompanionLoader native $ORIGIN/../mosaic_ode/libmosaic_cuda_fast.so discovery

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10P-N02-A1 | libmosaic_cuda_fast.so exports strictly 4 C11 symbols, carries zero libtorch/libnvrtc DT_NEEDED, compiles all kernels with --fmad=false, and resolves $ORIGIN/../mosaic_ode/ without os.environ mutation. | nm -D, readelf -d, flags.make audit, and companion_loader tests. |
| M10P-N02-A2 | Brusselator 1D RODAS5P PCR device-resident kernel executes full 101-point trajectory in 1 H2D + 1 D2H + 1 persistent/cooperative launch with parity <=1e-9 adaptive / <=1e-13 fixed-step and real-LTE fallback verified under injected PCR failure + wrms>1.0. | tests/cuda/test_device_trajectory_kernels.cpp across n=512..16384. |
| M10P-N02-A3 | Gray-Scott 2D zero-Neumann and Allen-Cahn 2D periodic DOPRI5/TSIT5 device-resident kernels execute full 101-point trajectories via on-device quartic dense output in 1 H2D + 1 D2H with parity <=1e-9 vs CPU. | tests/cuda/test_device_trajectory_kernels.cpp on side=16,32,64,128. |
| M10P-N02-A4 | compute-sanitizer memcheck, racecheck, and synccheck all report 0 errors, 0 hazards, 0 warnings, and warm single-IVP speedup profiles are recorded honestly. | research/mosaic_v10p_prodgrade/N02/compute_sanitizer.log. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `gpu_runtime` | Cooperative kernel grid exceeds hardware occupancy on RTX 3070 Ti. | Query cudaOccupancyMaxActiveBlocksPerMultiprocessor and bound cooperative grid strictly below device limit (or fallback to single-block). |
| `numerical` | Singular 2x2 PCR block or backward error >1e-11 mid-trajectory. | Halt cleanly at last committed device state and resume on CPU Rodas5pWorkspace::advance_to with full LTE check (0 false acceptances). |
| `gpu_runtime` | Race hazard on ping-pong stage or reduction shared memory across cooperative sync. | Enforce strict double-buffered phase barriers verified under compute-sanitizer racecheck and synccheck. |
| `implementation` | Fallback path accepts unverified step or skips billing transfer/sync counters. | Add fault-injection unit test with wrms>1.0 and assert every H2D/D2H/launch/sync byte is charged. |

**Fallback:** Resume cleanly on CPU persistent backbone from the last committed device checkpoint with zero false acceptances.

### 유한 자원·종료 규약

```json
{
  "max_dim_rodas5p": 16384,
  "max_dim_erk2d": 65536,
  "max_outputs": 1024,
  "wall_seconds_per_test": 120
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: parity.log, asan_ubsan.log, compute_sanitizer.log, C9_REVIEW.md, REPORT_KO.md, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Verify cooperative grid occupancy bounds and double-buffered barrier ordering on sm_86 RTX 3070 Ti. 산출: `research/mosaic_v10p_prodgrade/N02/REPORT_KO.md`
- [ ] **R2.** Verify on-device FSAL stage-index rotation eliminates stage copy while preserving exact bit semantics. 산출: `research/mosaic_v10p_prodgrade/N02/REPORT_KO.md`
- [ ] **R3.** Confirm exact device-to-host mid-trajectory checkpoint resume semantics preserve embedded LTE gating. 산출: `research/mosaic_v10p_prodgrade/N02/REPORT_KO.md`
- [ ] **R4.** Model H2D/D2H amortization and warm speedup crossover across Brusselator, Gray-Scott, and Allen-Cahn. 산출: `research/mosaic_v10p_prodgrade/N02/parity.log`
- [ ] **R5.** Audit 4-symbol C11 ABI hygiene and zero-env-mutation $ORIGIN/../mosaic_ode/ wheel discovery. 산출: `research/mosaic_v10p_prodgrade/N02/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Write RED tests in tests/cuda/test_device_trajectory_kernels.cpp including fault-injected PCR fallback wrms>1.0. 산출: `tests/cuda/test_device_trajectory_kernels.cpp`
- [ ] **C2.** Define C11 header include/mosaic_ode/trajectory_cuda_kernels.hpp and extend CompanionLoader with traj_api() and ../mosaic_ode/ lookup. 산출: `include/mosaic_ode/trajectory_cuda_kernels.hpp`
- [ ] **C3.** Implement cuda/device_trajectory_kernels.cu (--fmad=false) with persistent/cooperative RODAS5P PCR and 2D halo DOPRI5/TSIT5. 산출: `cuda/device_trajectory_kernels.cu`
- [ ] **C4.** Export mosaic_get_fast_cuda_traj_api_v1 as 4th symbol in cuda/mosaic_cuda_fast.map and wire CMakeLists.txt. 산출: `cuda/fast_companion_api.cu`
- [ ] **C5.** Run Release/ASan/CUDA CTest, compute-sanitizer 3/3, isolated Gemini C9 review, and write NODE_CLOSEOUT.json. 산출: `research/mosaic_v10p_prodgrade/N02/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `cuda`. 기대 판정: 1-H2D/1-D2H trajectory kernels match CPU parity and pass memcheck/racecheck/synccheck.

```bash
cmake --build build-cuda-verify --parallel && ctest --test-dir build-cuda-verify -R device_trajectory_kernels --output-on-failure
```

---

## M10P-N03 — Zero-LibTorch AST-Validated NVRTC Runtime User-ODE/PDE Compiler & Disk PTX Cache

**목표:** Compile arbitrary user mathematical ODE/PDE expressions into --fmad=false FP64 CUDA RHS, exact Dual64 analytical JVP, and device-resident trajectory kernels via a strict AST allowlist validator and SHA-256 disk PTX cache in a lazy zero-LibTorch libmosaic_nvrtc_fast.so companion.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10P-N03`. 이 문서는 `tools/render_mosaic_v10p_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10p_prodgrade/N03/`.

### 선행 입력과 의존성

- Device-resident trajectory contracts from M10P-N02
- Existing cuda/runtime_rhs_nvrtc.cpp and cuda/nvrtc_cache.cpp concepts

| producer | port | 진입 조건 |
|---|---|---|
| M10P-N02 | `device_resident_2d_erk54_trajectory_cuda` | Device-resident adaptive RK5(4) kernel interface verified and sanitizer-clean. |

**판정만 합류하는 노드(`decision_dependencies`):** 없음.

### 출력 계약

| port | 의미 |
|---|---|
| `safe_ast_nvrtc_ode_compiler` | Strict AST/DSL parser with Dual64 exact analytical JVP codegen rejecting unsafe C/C++ syntax fail-closed. |
| `zero_gil_custom_rhs_gpu_trajectory` | Zero-LibTorch 1-symbol libmosaic_nvrtc_fast.so compiling custom RHS/JVP to cached PTX and executing GPU trajectories without Python GIL. |

### 가정·적용 범위

- libmosaic_nvrtc_fast.so links zero libtorch and exports strictly 1 symbol (mosaic_get_fast_cuda_nvrtc_api_v1)
- libmosaic_cuda_fast.so remains completely free of libnvrtc.so

### 범위 밖 목표

- No raw arbitrary CUDA C string interpolation from callers
- No finite-difference truncation error inside Dual64 analytical JVP

### 현재 소스 접점

- cuda/runtime_rhs_nvrtc.cpp
- cuda/nvrtc_cache.cpp
- include/mosaic_ode/companion_loader.hpp

### 신규 파일 위치 — proposed

- include/mosaic_ode/rhs_ast.hpp
- cpp/cowork/rhs_ast.cpp
- include/mosaic_ode/nvrtc_fast_api.hpp
- cuda/nvrtc_fast_companion.cpp
- cuda/mosaic_nvrtc_fast.map
- tests/cuda/test_nvrtc_fast_ode.cpp

### 인터페이스·계산식 — proposed

- mosaic_ode::ast::parse_and_validate(const RhsAstSpec &, RhsAstProgram &, std::string &err)
- mosaic_get_fast_cuda_nvrtc_api_v1(mosaic_fast_cuda_nvrtc_api_v1 *out)
- CompanionLoader::nvrtc_api() const noexcept

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10P-N03-A1 | AST parser accepts ODE systems and 1D/2D stencil DSL expressions (u_i, lap1d, lap2d_neumann, lap2d_periodic, t, p[k]) and rejects 100% of unsafe C/C++ injections (;, #, {}, pointers, OOB indices, depth>64, tokens>4096). | tests/cuda/test_nvrtc_fast_ode.cpp and ASan/UBSan negative corpus. |
| M10P-N03-A2 | Generated Dual64 forward-mode JVP and --fmad=false FP64 RHS match CPU AST evaluator within <=4 ULP (or <=1e-13 on transcendentals) across Robertson, Van der Pol, Oregonator, Lorenz-96 (n=256), and custom 1D/2D PDEs. | tests/cuda/test_nvrtc_fast_ode.cpp parity assertions. |
| M10P-N03-A3 | SHA-256 atomic disk PTX cache hits on second compile (nvrtc_compile_ns == 0) and libmosaic_nvrtc_fast.so carries zero libtorch DT_NEEDED with strictly 1 exported symbol. | nm -D, readelf -d, and cache-hit assertions in test_nvrtc_fast_ode.cpp. |
| M10P-N03-A4 | ASan/UBSan and compute-sanitizer memcheck/racecheck/synccheck pass with 0 errors/0 hazards, and deterministic AST CPU fallback works when NVRTC is disabled. | research/mosaic_v10p_prodgrade/N03/asan_ubsan.log and compute_sanitizer.log. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `implementation` | Code-injection payload bypasses AST parser into NVRTC source string. | Emit CUDA exclusively from typed AST nodes (never echo caller text verbatim) and fuzz-test adversarial strings. |
| `gpu_runtime` | Corrupted/partial PTX cache entry or mismatched CUDA arch/NVRTC version. | Include arch, NVRTC version, ABI, options, and source in SHA-256 key; verify payload digest and atomic rename on write. |
| `numerical` | Dual64 derivative undefined at domain boundary (e.g. sqrt(0)) or NaN/Inf output. | Guard finiteness in FP64 residual check and return MOSAIC_NUMERICAL_FAILURE rather than accepting. |
| `environment` | NVRTC unavailable or CUDA compilation fails at runtime. | Bill nvrtc_compile_ns, increment fallbacks, and evaluate deterministically via compiled AST CPU backend. |

**Fallback:** Deterministic CPU AST interpreter/evaluator executes identically with zero GPU dependency.

### 유한 자원·종료 규약

```json
{
  "max_ast_depth": 64,
  "max_ast_tokens": 4096,
  "max_components": 256,
  "wall_seconds_per_test": 120
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: asan_ubsan.log, compute_sanitizer.log, C9_REVIEW.md, REPORT_KO.md, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Prove grammar closure and zero-pass-through safety of AST-to-CUDA emitter against code injection. 산출: `research/mosaic_v10p_prodgrade/N03/REPORT_KO.md`
- [ ] **R2.** Verify Dual64 forward-mode chain rules for elementary arithmetic, pow, exp, log, sin, cos, tanh, sqrt. 산출: `research/mosaic_v10p_prodgrade/N03/REPORT_KO.md`
- [ ] **R3.** Specify canonical SHA-256 disk PTX cache key binding arch, NVRTC version, ABI, flags, and AST hash. 산출: `research/mosaic_v10p_prodgrade/N03/REPORT_KO.md`
- [ ] **R4.** Analyze CPU AST fallback parity vs --fmad=false NVRTC FP64 execution. 산출: `research/mosaic_v10p_prodgrade/N03/REPORT_KO.md`
- [ ] **R5.** Audit libmosaic_nvrtc_fast.so symbol surface and zero-libtorch / zero-libnvrtc-in-fast-companion isolation. 산출: `research/mosaic_v10p_prodgrade/N03/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Write RED tests in tests/cuda/test_nvrtc_fast_ode.cpp covering AST rejection, Dual64 parity, and PTX cache hits. 산출: `tests/cuda/test_nvrtc_fast_ode.cpp`
- [ ] **C2.** Implement include/mosaic_ode/rhs_ast.hpp and cpp/cowork/rhs_ast.cpp in weaveode_core with CPU evaluator and CUDA/Dual64 emitters. 산출: `cpp/cowork/rhs_ast.cpp`
- [ ] **C3.** Implement include/mosaic_ode/nvrtc_fast_api.hpp, cuda/nvrtc_fast_companion.cpp, and cuda/mosaic_nvrtc_fast.map. 산출: `cuda/nvrtc_fast_companion.cpp`
- [ ] **C4.** Wire CompanionLoader::nvrtc_api() and CMakeLists.txt mosaic_nvrtc_fast SHARED target with zero libtorch. 산출: `CMakeLists.txt`
- [ ] **C5.** Run Release/ASan/CUDA CTest, compute-sanitizer 3/3, isolated Gemini C9 review, and write NODE_CLOSEOUT.json. 산출: `research/mosaic_v10p_prodgrade/N03/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `cuda`. 기대 판정: AST validator blocks all injections, Dual64 JVP matches CPU <=4 ULP, cache hits, sanitizers clean.

```bash
cmake --build build-cuda-verify --parallel && ctest --test-dir build-cuda-verify -R nvrtc_fast_ode --output-on-failure
```

---

## M10P-N04 — Closed-Loop GPU Block-GMRES/JFNK Multi-Module Solver Coupling (B,W,E,T,H,M,G,A) & Closed-Loop L3 Factorial Ledger

**목표:** Upgrade integrated_driver from v1.0r shadow_sidecar_verified to genuine ClosedLoopSolverCoupled execution where W warm-starts Newton-GMRES, M preconditions Krylov inner loops via SMW rank-r, E+T+H rescue rejected/fold steps, A drives MOSAIC_REGIME_AUTO routing, and G executes GPU JFNK reductions; measure 80-run closed-loop L3 factorial and freeze FROZEN_PRODGRADE_POLICY.json.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10P-N04`. 이 문서는 `tools/render_mosaic_v10p_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10p_prodgrade/N04/`.

### 선행 입력과 의존성

- Continuous dense/auto-switch port from M10P-N01
- Device-resident CUDA trajectory kernels from M10P-N02
- Closed v1.0r vector modules (E,T,H,M,A,W) in libmosaic_cuda_fast.so

| producer | port | 진입 조건 |
|---|---|---|
| M10P-N01 | `frozen_halfgrid_strict_calibration_v2` | Calibration policy v2 SHA-256 frozen and verified. |
| M10P-N02 | `device_resident_rodas5p_trajectory_cuda` | Device-resident RODAS5P PCR kernel verified and sanitizer-clean. |

**판정만 합류하는 노드(`decision_dependencies`):** 없음.

### 출력 계약

| port | 의미 |
|---|---|
| `closed_loop_gpu_jfnk_driver` | Custom CUDA (--fmad=false) preconditioned Newton-GMRES/JFNK driver coupling B,W,E,T,H,M,G,A in closed loop while keeping legacy ShadowSidecarVerified compatible. |
| `closed_loop_l3_interaction_ledger` | 80-run fresh uncached closed-loop L3 factorial ledger reporting both wall-clock interactions and algorithmic work reductions plus frozen FROZEN_PRODGRADE_POLICY.json. |

### 가정·적용 범위

- All auxiliary proposals unconditionally pass FP64 original discrete residual gate before acceptance (0 false acceptances)
- ShadowSidecarVerified remains selectable so closed tests/test_v10r_factorial.py keeps passing untouched

### 범위 밖 목표

- No deleting any module before closed-loop interaction evidence is recorded
- No peeking at confirmation grids when freezing FROZEN_PRODGRADE_POLICY.json

### 현재 소스 접점

- include/mosaic_ode/integrated_driver.hpp
- cpp/cowork/integrated_driver.cpp
- benchmarks/native_factorial_driver.cpp
- include/mosaic_ode/vector_modules_cuda.hpp

### 신규 파일 위치 — proposed

- cuda/closed_loop_jfnk.cu
- benchmarks/run_v10p_factorial.py
- tests/test_v10p_factorial.py

### 인터페이스·계산식 — proposed

- CouplingMode::ClosedLoopSolverCoupled
- mosaic_ode::gpu::jfnk_gmres_solve_fp64
- research/mosaic_v10p_prodgrade/N04/FROZEN_PRODGRADE_POLICY.json

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10P-N04-A1 | Closed-loop coupling measurably routes W->Newton warm-start, M->GMRES SMW preconditioner, E+T+H->rejection/fold seed rescue, A->regime switch, and G->GPU JFNK reductions with 0 false acceptances. | Telemetry assertions in tests/test_v10p_factorial.py comparing newton_iterations, krylov_iterations, jvp_evals, and accepted seeds. |
| M10P-N04-A2 | All 8 mandatory combinations (B,BTE,BTH,BEH,BWM,BGETH,BGETHMW,BAGETHMW) + 8 constituent arms execute >=5 fresh uncached OS procs (80 runs total) with unavailable=={} and matched errors. | research/mosaic_v10p_prodgrade/N04/INTERACTION_LEDGER_CLOSED_LOOP.json audit. |
| M10P-N04-A3 | Raw and cold-init-subtracted active interactions + algorithmic work-reduction contrasts are reported honestly without inflation, and legacy tests/test_v10r_factorial.py continues passing. | pytest tests/test_v10r_factorial.py tests/test_v10p_factorial.py. |
| M10P-N04-A4 | FROZEN_PRODGRADE_POLICY.json chains M10P-N01 policy_sha256 and calibrated WorkModelColdGate device-resident cost model strictly prior to M10P-N06, and compute-sanitizer passes 0 errors/0 hazards. | research/mosaic_v10p_prodgrade/N04/compute_sanitizer.log and canonical SHA-256 verification. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | SMW FP32 preconditioner degrades GMRES convergence or injects non-finite Krylov vector. | Detect non-finite/stagnating residual, roll back SMW factors, revert to base block-Jacobi preconditioner, and count rollback. |
| `numerical` | Homotopy rescued seed sits on wrong equilibrium branch. | Reject via FP64 BDF2/RODAS5P discrete residual + continuity gate (0 false acceptances). |
| `gpu_runtime` | Closed-loop GPU JFNK reduction causes race or illegal access. | Verify with compute-sanitizer memcheck/racecheck/synccheck before campaign execution. |
| `environment` | Shared host load widens wall-clock interaction CIs. | Preserve raw rows and also report deterministic hardware-independent work counts (newton_iters, krylov_iters, jvp_evals). |

**Fallback:** Keep classical CPU/PCR route default whenever closed-loop overhead exceeds net gain, preserving negative wall-clock findings verbatim.

### 유한 자원·종료 규약

```json
{
  "max_combinations": 16,
  "min_repeats": 5,
  "wall_seconds_per_run": 120,
  "total_campaign_seconds": 3600
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: raw_factorial_closed_loop.jsonl, INTERACTION_LEDGER_CLOSED_LOOP.json, FROZEN_PRODGRADE_POLICY.json, asan_ubsan.log, compute_sanitizer.log, C9_REVIEW.md, REPORT_KO.md, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Formulate closed-loop right-preconditioned GMRES(m) residual termination matching exact FP64 BDF2 step equation. 산출: `research/mosaic_v10p_prodgrade/N04/REPORT_KO.md`
- [ ] **R2.** Analyze SMW rank-r preconditioning condition bound and deterministic fallback to block-Jacobi D0^-1. 산출: `research/mosaic_v10p_prodgrade/N04/REPORT_KO.md`
- [ ] **R3.** Specify exact work-reduction metrics (newton_iters, krylov_iters, jvp_evals) invariant to shared-host jitter. 산출: `research/mosaic_v10p_prodgrade/N04/INTERACTION_LEDGER_CLOSED_LOOP.json`
- [ ] **R4.** Audit cold-init amortization separation alongside device-resident WorkModelColdGate calibration. 산출: `research/mosaic_v10p_prodgrade/N04/FROZEN_PRODGRADE_POLICY.json`
- [ ] **R5.** Verify ShadowSidecarVerified compatibility preserves v1.0r test_v10r_factorial invariants untouched. 산출: `research/mosaic_v10p_prodgrade/N04/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Write RED tests in tests/test_v10p_factorial.py enforcing closed-loop coupling telemetry and 0 false acceptances. 산출: `tests/test_v10p_factorial.py`
- [ ] **C2.** Implement cuda/closed_loop_jfnk.cu (--fmad=false) preconditioned GMRES/JFNK solver kernels in mosaic_cuda_fast. 산출: `cuda/closed_loop_jfnk.cu`
- [ ] **C3.** Add CouplingMode::ClosedLoopSolverCoupled to cpp/cowork/integrated_driver.cpp coupling W,M,E,T,H,G,A into the real step solver. 산출: `cpp/cowork/integrated_driver.cpp`
- [ ] **C4.** Implement benchmarks/run_v10p_factorial.py, execute 80 fresh runs, and freeze FROZEN_PRODGRADE_POLICY.json. 산출: `research/mosaic_v10p_prodgrade/N04/FROZEN_PRODGRADE_POLICY.json`
- [ ] **C5.** Run Release/ASan/CUDA CTest, compute-sanitizer, pytest, isolated Gemini C9 audit, and write NODE_CLOSEOUT.json. 산출: `research/mosaic_v10p_prodgrade/N04/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `python`. 기대 판정: Closed-loop L3 ledger and legacy v1.0r ledger both pass with 0 false acceptances.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v10p_factorial.py tests/test_v10r_factorial.py
```

---

## M10P-N05 — Production-Quality Public mosaic_ode.solve_ivp Facade & 12-Problem Canonical Verification Battery

**목표:** Ship ergonomic SciPy-compatible mosaic_ode.solve_ivp returning OdeResult and MosaicDenseOutput (removing os.environ mutation from __init__.py, releasing GIL on pure native and AST/NVRTC rhs_expr solves) and verify all 12 canonical ODE/stiff/oscillatory/bifurcation/PDE problem classes from VALIDATION_PROTOCOL §2.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10P-N05`. 이 문서는 `tools/render_mosaic_v10p_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10p_prodgrade/N05/`.

### 선행 입력과 의존성

- Dense output, events, and PolyAutoSession from M10P-N01
- AST-validated zero-LibTorch NVRTC compiler from M10P-N03
- Closed-loop JFNK driver from M10P-N04

| producer | port | 진입 조건 |
|---|---|---|
| M10P-N03 | `zero_gil_custom_rhs_gpu_trajectory` | NVRTC companion verified sanitizer-clean with zero libtorch. |
| M10P-N04 | `closed_loop_gpu_jfnk_driver` | Closed-loop coupling verified with zero false acceptances. |

**판정만 합류하는 노드(`decision_dependencies`):** 없음.

### 출력 계약

| port | 의미 |
|---|---|
| `production_solve_ivp_facade` | Public mosaic_ode.solve_ivp, OdeResult, MosaicDenseOutput, and zero-os.environ-mutation auto-discovery. |
| `canonical_12problem_battery_verified` | Verified 12-problem canonical stiff/oscillatory/conservation/event/fold/PDE battery including rhs_expr NVRTC GPU parity. |

### 가정·적용 범위

- Zero Python GIL callbacks inside pure native and rhs_expr (CPU AST / NVRTC GPU) hot loops
- FUNCTION_ONLY strictly enforces 0 derivative calls across both Python and native paths

### 범위 밖 목표

- No breaking removal of legacy solve_ivp_mosaic or companion_status APIs
- No mainline DAE claim (research-only)

### 현재 소스 접점

- src/mosaic_ode/__init__.py
- cpp/python_module.cpp
- setup.py
- docs/ssot/mosaic-v1.0-prod-20261214/VALIDATION_PROTOCOL.md

### 신규 파일 위치 — proposed

- src/mosaic_ode/api.py
- benchmarks/run_v10p_battery.py
- tests/test_solve_ivp_production.py
- tests/test_canonical_battery_v10p.py

### 인터페이스·계산식 — proposed

- mosaic_ode.solve_ivp(fun, t_span, y0, method='AUTO', t_eval=None, dense_output=False, events=None, ...)
- mosaic_ode.OdeResult
- mosaic_ode.MosaicDenseOutput

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10P-N05-A1 | src/mosaic_ode/__init__.py no longer mutates os.environ['MOSAIC_CUDA_FAST_LIB']; solve_ivp supports method in {'AUTO','DOPRI5','TSIT5','RODAS5P','BDF','LAWSON','JFNK'}, t_eval, dense_output, events, jac/jac_banded/jvp, derivative_policy, gpu, rhs_expr, and module_flags. | tests/test_solve_ivp_production.py. |
| M10P-N05-A2 | Pure native and rhs_expr (CPU AST & NVRTC GPU) solves release Python GIL throughout integration and reject unsafe rhs_expr injections fail-closed. | Concurrent heartbeat GIL test in tests/test_solve_ivp_production.py. |
| M10P-N05-A3 | All 12 canonical problem classes pass accuracy, Robertson mass conservation (<=1e-12) & nonnegativity, blow-up terminal event, Van der Pol AUTO switching, chirped oscillator, simple fold FUNCTION_ONLY (0 deriv calls), and 1D/2D rhs_expr NVRTC GPU parity. | benchmarks/run_v10p_battery.py and tests/test_canonical_battery_v10p.py. |
| M10P-N05-A4 | setup.py builds CPU-only cleanly and all existing tests pass without regression. | Full pytest + build-verify + build-cuda-verify CTest. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `implementation` | Python callback raises exception while GIL is released or leaves dangling error state. | Keep GIL strictly held in callback mode and propagate PyErr_Occurred() immediately. |
| `numerical` | Robertson negative concentration or mass drift >1e-12 under loose tolerance. | Use tight error tolerances with nonnegativity guard and report exact mass drift in battery JSON. |
| `implementation` | Dense output queried outside [t0, t_end] or before solve completion. | Raise explicit ValueError rather than extrapolating silently. |
| `environment` | Optional NVRTC library absent when rhs_expr is passed with gpu='auto'. | Fall back transparently to AST CPU evaluator and set gpu_used=False. |

**Fallback:** Deterministic CPU Python-callback or AST-CPU path guarantees correct OdeResult even without GPU/NVRTC.

### 유한 자원·종료 규약

```json
{
  "battery_problems": 12,
  "wall_seconds_per_problem": 60
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: CANONICAL_BATTERY.json, C9_REVIEW.md, REPORT_KO.md, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Verify OdeResult and MosaicDenseOutput API contract preserves exact residual-first provenance fields. 산출: `research/mosaic_v10p_prodgrade/N05/REPORT_KO.md`
- [ ] **R2.** Check Robertson mass conservation, HIRES stiffness ratios, and Oregonator limit-cycle tolerances. 산출: `research/mosaic_v10p_prodgrade/N05/CANONICAL_BATTERY.json`
- [ ] **R3.** Confirm chirped oscillator and damped-rotation Lawson routes avoid implicit over-damping. 산출: `research/mosaic_v10p_prodgrade/N05/CANONICAL_BATTERY.json`
- [ ] **R4.** Audit zero-derivative enforcement for FUNCTION_ONLY across Python wrapper and C++20 engine. 산출: `research/mosaic_v10p_prodgrade/N05/REPORT_KO.md`
- [ ] **R5.** Verify GIL-release boundary across pure native, AST CPU, NVRTC GPU, and callback modes. 산출: `research/mosaic_v10p_prodgrade/N05/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Write RED tests in tests/test_solve_ivp_production.py and tests/test_canonical_battery_v10p.py. 산출: `tests/test_solve_ivp_production.py`
- [ ] **C2.** Extend cpp/python_module.cpp with native AST/NVRTC, dense output, events, and PolyAutoSession bindings. 산출: `cpp/python_module.cpp`
- [ ] **C3.** Implement src/mosaic_ode/api.py and remove os.environ mutation from src/mosaic_ode/__init__.py. 산출: `src/mosaic_ode/api.py`
- [ ] **C4.** Implement benchmarks/run_v10p_battery.py and execute all 12 canonical problem verification suites. 산출: `research/mosaic_v10p_prodgrade/N05/CANONICAL_BATTERY.json`
- [ ] **C5.** Run build-verify, build-cuda-verify, full pytest, isolated Gemini C9 audit, and write NODE_CLOSEOUT.json. 산출: `research/mosaic_v10p_prodgrade/N05/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `python`. 기대 판정: Production solve_ivp facade and all 12 canonical problems pass.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_solve_ivp_production.py tests/test_canonical_battery_v10p.py
```

---

## M10P-N06 — 180-Pair Device-Resident Cold/Warm Qualification (180/180 Strict matching), Hardened Relocatable Wheel & Whole-Branch C9 Final Gate

**목표:** Execute 180 cold single-IVP AB/BA pairs (180/180 strict matching()<=1.25) and 180 warm device-resident GPU AB/BA pairs across all 3 PDE families plus SciPy comparison, hardened 3-library relocatable GPU wheel smoke, full ASan/UBSan + compute-sanitizer matrix, and whole-branch Gemini C9 final release gate.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10P-N06`. 이 문서는 `tools/render_mosaic_v10p_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10p_prodgrade/N06/`.

### 선행 입력과 의존성

- All verified ports from M10P-N01 through M10P-N05
- Frozen FROZEN_PRODGRADE_POLICY.json from M10P-N04

| producer | port | 진입 조건 |
|---|---|---|
| M10P-N01 | `frozen_halfgrid_strict_calibration_v2` | 12/12 strict matching()<=1.25 calibration verified. |
| M10P-N02 | `device_resident_2d_erk54_trajectory_cuda` | 1-H2D/1-D2H 2D ERK5(4) GPU kernels verified and sanitizer-clean. |
| M10P-N04 | `closed_loop_l3_interaction_ledger` | 80-run closed-loop L3 ledger audited and FROZEN_PRODGRADE_POLICY.json hashed. |
| M10P-N05 | `canonical_12problem_battery_verified` | All 12 canonical battery problems pass with zero regressions. |

**판정만 합류하는 노드(`decision_dependencies`):** M10P-N01, M10P-N02, M10P-N03, M10P-N04, M10P-N05.

### 출력 계약

| port | 의미 |
|---|---|
| `v10p_qualification_report` | Audited 180-pair cold + 180-pair device-resident warm AB/BA report, high-dim crossover, and SciPy comparison. |
| `v10p_release_closeout` | Terminal release decision (PRODUCTION_RELEASE / SCOPED_RC / HOLD), hardened wheel smoke, sanitizer matrix, SHA256SUMS, and DAG closeout. |

### 가정·적용 범위

- Every cold arm launches in a fresh process with empty per-arm temp CUDA_CACHE_PATH and zero context reuse
- host='dedicated_host' ONLY when measured /proc/loadavg 1m and 5m are both < 1.0; otherwise honest 'shared_host'

### 범위 밖 목표

- No altering frozen v1.0, closed v1.0r, qualification.py, or resampling/replacing pairs
- No claiming PRODUCTION_RELEASE unless cold_official['passed'] is strictly True

### 현재 소스 접점

- benchmarks/qualification.py
- scripts/package_release_v1.sh
- setup.py

### 신규 파일 위치 — proposed

- benchmarks/cohort_cowork_v10p.cpp
- benchmarks/run_v10p_qualification.py
- tests/test_v10p_closeout.py

### 인터페이스·계산식 — proposed

- benchmarks.qualification.assess(cold_rows)
- MOSAIC_PACKAGE_GPU=1 scripts/package_release_v1.sh <out>

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10P-N06-A1 | 180/180 cold pairs and 180/180 warm device-resident pairs satisfy strict benchmarks.qualification.matching(tau, ...) (0 gray_scott misses) under frozen M10P-N04 policy_sha256 with real-LTE fallbacks and 0 false acceptances. | QUALIFICATION.json and cold_pairs.jsonl / warm_pairs.jsonl audit. |
| M10P-N06-A2 | Hardened relocatable wheel bundles libmosaic_cuda_fast.so (4 symbols, 0 libtorch), libmosaic_nvrtc_fast.so (1 symbol, 0 libtorch), and libmosaic_gpu.so; isolated python -I smoke tests solve_ivp AUTO, dense output, events, rhs_expr NVRTC GPU, and BAGETHMW with zero os.environ mutation. | In-script readelf/nm gates and wheel_smoke.log. |
| M10P-N06-A3 | ASan/UBSan and compute-sanitizer (memcheck/racecheck/synccheck) report 0 errors/0 hazards across all active v1.0p binaries with UTC timestamps and binary SHA-256s. | research/mosaic_v10p_prodgrade/N06/asan_ubsan.log and device_suite.log. |
| M10P-N06-A4 | tests/test_v10_closeout.py (HOLD), tests/test_v10r_closeout.py (SCOPED_RC), and tests/test_v10p_closeout.py (DAG_CLOSED, automatic_next_nodes=0) all pass with independent Gemini C9 final sign-off. | pytest closeout verification and C9_REVIEW.md. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `environment` | External host processes keep /proc/loadavg >= 1.0. | Record host='shared_host' honestly and emit SCOPED_RC rather than spoofing dedicated_host. |
| `numerical` | Any cold or warm pair fails matching() or incurs false acceptance. | Preserve row verbatim, refuse PRODUCTION_RELEASE, and report root cause. |
| `gpu_runtime` | Any sanitizer failure or isolated wheel smoke crash. | Mandatory HOLD pending repair episode. |
| `input_dependency` | Missing upstream port, altered policy_sha256, or symbol-count mismatch in wheel. | Abort gate fail-closed and report offending checksum/symbol. |

**Fallback:** Issue SCOPED_RC or HOLD with fully verified artifacts rather than fabricating promotion eligibility.

### 유한 자원·종료 규약

```json
{
  "required_cold_pairs": 180,
  "required_warm_pairs": 180,
  "arm_timeout_seconds": 120,
  "campaign_timeout_seconds": 7200
}
```

- `review`: Whole-branch isolated Gemini C9 promotion review recorded in C9_REVIEW.md
- `artifacts`: cold_pairs.jsonl, warm_pairs.jsonl, high_dim_crossover.json, external_scipy.json, QUALIFICATION.json, SUPPORT_MATRIX.json, RELEASE_REPORT_KO.md, asan_ubsan.log, device_suite.log, wheel_smoke.log, SOURCE_COMMIT, SHA256SUMS, NODE_CLOSEOUT.json, DAG_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Verify paired log-ratio PCG64 bootstrap (seed 20261214, 10000 draws) on both cold and warm 180-pair cohorts. 산출: `research/mosaic_v10p_prodgrade/N06/QUALIFICATION.json`
- [ ] **R2.** Audit strict separation between cold, device-resident warm, high-dim crossover, and external SciPy tables. 산출: `research/mosaic_v10p_prodgrade/N06/RELEASE_REPORT_KO.md`
- [ ] **R3.** Confirm real-LTE fallback semantics across all GPU kernel error exits (0 step_fixed/hardcoded wrms). 산출: `research/mosaic_v10p_prodgrade/N06/C9_REVIEW.md`
- [ ] **R4.** Verify support matrix scopes identity-mass ODE, experimental regular mass, and research-only DAE. 산출: `research/mosaic_v10p_prodgrade/N06/SUPPORT_MATRIX.json`
- [ ] **R5.** Execute whole-branch independent C9 release ruling (PRODUCTION_RELEASE / SCOPED_RC / HOLD). 산출: `research/mosaic_v10p_prodgrade/N06/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Implement benchmarks/cohort_cowork_v10p.cpp (zero-LibTorch, device-resident warm + cold gate + real-LTE fallback). 산출: `benchmarks/cohort_cowork_v10p.cpp`
- [ ] **C2.** Implement benchmarks/run_v10p_qualification.py and run 180 cold + 180 warm + high-dim + SciPy campaigns. 산출: `research/mosaic_v10p_prodgrade/N06/QUALIFICATION.json`
- [ ] **C3.** Harden scripts/package_release_v1.sh and setup.py for 3-library GPU wheel with readelf and nm -D gates. 산출: `scripts/package_release_v1.sh`
- [ ] **C4.** Run full ASan/UBSan + compute-sanitizer matrix and clean-commit isolated python -I wheel smoke. 산출: `research/mosaic_v10p_prodgrade/N06/wheel_smoke.log`
- [ ] **C5.** Run whole-branch Gemini C9 audit, add tests/test_v10p_closeout.py, and close MOSAIC-V10P-PRODGRADE-20261226. 산출: `research/mosaic_v10p_prodgrade/N06/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `closeout`. 기대 판정: All three DAG ledgers (v1.0 HOLD, v1.0r SCOPED_RC, v1.0p DAG_CLOSED) verify cleanly.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v10_closeout.py tests/test_v10r_closeout.py tests/test_v10p_closeout.py
```
