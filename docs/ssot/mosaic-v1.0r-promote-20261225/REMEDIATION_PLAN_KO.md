# MOSAIC-ODE v1.0r HOLD 해소 및 승격 계획 (`REMEDIATION_PLAN_KO`)

**Plan ID:** `MOSAIC-V10R-PROMOTE-20261225` · **버전:** `1.0.0` · **동결 부모 계획:** `MOSAIC-V10-PROD-20261214` (`371bd47` `HOLD`).

**LLM 실행 정책:** `gemini_only_no_local_llm_no_bonsai_27b` — 모든 구현·리서치·독립 C9 리뷰는 Gemini(`Model="inherit"`) 단독으로 수행하며 Bonsai 27B 및 모든 로컬 LLM(`127.0.0.1`)을 배제한다.

## 전역 불변식

- 고정 **6개 노드**(`M10R-N01`–`M10R-N06`), 각 이론 R5 + 코딩 C5 = **총 60개 유한 스케치**; 최초 계획 스냅샷은 모두 `NOT_RUN`.
- 동결된 `SSOT.json`, `SSOT.md`, `docs/ssot/mosaic-v1.0-prod-20261214/*`, `research/mosaic_v10/*` 해시는 일체 변경하지 않는다(`tests/test_v10_closeout.py`).
- 모든 스텝 수락 권한은 `FP64` 원 방정식 잔차·독립 오차·제약조건 게이트에 귀속된다.
- cold 180쌍 자격 판정 완료 전 GPU 속도 향상을 주장하지 않는다.

## 고정 6-노드 DAG

```mermaid
flowchart TD
  N01["M10R-N01 Persistent RODAS5P & Cal"]
  N02["M10R-N02 Cold Dispatch & ND Probe"]
  N03["M10R-N03 Full-Dim CUDA PDE Kernels"]
  N04["M10R-N04 Vector T/E/H/M/G Engine"]
  N05["M10R-N05 Unified Factorial Driver"]
  N06["M10R-N06 180-Pair Gate & Promotion"]
  N01 --> N02
  N01 --> N03
  N02 --> N03
  N02 --> N04
  N03 --> N04
  N03 --> N05
  N04 --> N05
  N01 --> N06
  N02 --> N06
  N03 --> N06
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
| [M10R-N01](nodes/M10R-N01.md) | Persistent Multi-Output Stiff CPU Sessions & Frozen Half-Grid Calibration | 없음 | `persistent_rodas5p_session`, `frozen_halfgrid_calibration_v1` | `ready` |
| [M10R-N02](nodes/M10R-N02.md) | Zero-Tax Cold Dispatch, Lazy Companion Loader & Arbitrary-Dimension GPU Shadow Probe | M10R-N01 | `zero_tax_cold_dispatcher`, `nd_gpu_shadow_probe` | `planned` |
| [M10R-N03](nodes/M10R-N03.md) | Full-Dimension (512-4096+) Custom CUDA Stiff PDE Kernels & Window Preconditioner | M10R-N01, M10R-N02 | `full_dim_cuda_rodas5p_pcr`, `full_dim_window_preconditioner` | `planned` |
| [M10R-N04](nodes/M10R-N04.md) | Full-Vector Reduced Topology/EESS, Multi-Lane Homotopy, Rank-r Online Adapter & Vector Graph Epoch | M10R-N02, M10R-N03 | `vector_reduced_topology_homotopy`, `vector_online_adapter_graph_epoch` | `planned` |
| [M10R-N05](nodes/M10R-N05.md) | Unified Native Multi-Module Trajectory Driver (B,W,E,T,H,M,G,A) & Complete L3 Factorial Ledger | M10R-N03, M10R-N04 | `unified_native_factorial_driver`, `complete_l3_interaction_ledger` | `planned` |
| [M10R-N06](nodes/M10R-N06.md) | 180-Pair Cold/Warm AB/BA Qualification, Full Sanitizer Matrix & Gemini Independent C9 Promotion Gate | M10R-N01, M10R-N02, M10R-N03, M10R-N04, M10R-N05 | `v10r_qualification_report`, `v10r_promotion_closeout` | `planned` |

---

## M10R-N01 — Persistent Multi-Output Stiff CPU Sessions & Frozen Half-Grid Calibration

**목표:** Eliminate 100x per-output Rodas5pWorkspace::configure reallocations and step resets via zero-alloc schedule sessions with dense output, and freeze disjoint half-axis calibration achieving 12/12 confirmation-cell error compliance.

**계획 상태:** `ready` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10R-N01`. 이 문서는 `tools/render_mosaic_v10r_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10r_promote/N01/`.

### 선행 입력과 의존성

- Frozen v1.0 baseline commit bdea217 and untouched research/mosaic_v10/ records
- Existing Rodas5pWorkspace and PersistentExplicitSession implementations in cpp/integrators/

| producer | port | 진입 조건 |
|---|---|---|
| 없음 | 없음 | 루트 기준 입력에서 시작 |

**판정만 합류하는 노드(`decision_dependencies`):** 없음.

### 출력 계약

| port | 의미 |
|---|---|
| `persistent_rodas5p_session` | Zero-alloc multi-checkpoint Rodas5pWorkspace::configure_schedule, advance_to, checkpoint, and order-4 dense output. |
| `frozen_halfgrid_calibration_v1` | Disjoint half-axis calibration policy with deterministic policy_sha256 and 12/12 confirmation-cell error audit. |

### 가정·적용 범위

- Identity-mass ODE mainline with explicit provided Jacobian for banded Brusselator
- Half-axis calibration grids (Brusselator 256/1024, Gray-Scott 16x16, Allen-Cahn 32x32) remain strictly disjoint from confirmation grids

### 범위 밖 목표

- No modification of frozen MOSAIC-V10-PROD-20261214 or research/mosaic_v10/ files
- No cold GPU speedup claim prior to M10R-N06

### 현재 소스 접점

- include/mosaic_ode/poly_backbone.hpp
- cpp/integrators/rodas5p_causal.cpp
- benchmarks/reaction_reference.py
- benchmarks/qualification.py

### 신규 파일 위치 — proposed

- tests/cpp/test_rodas5p_persistent_session.cpp
- benchmarks/cohort_cpu_v10r.cpp
- benchmarks/calibrate_v10r_policy.py
- benchmarks/run_v10r_cpu_confirmation.py
- tests/test_v10r_calibration.py

### 인터페이스·계산식 — proposed

- Rodas5pWorkspace::configure_schedule(..., const double *schedule, std::size_t schedule_len, ...)
- Rodas5pWorkspace::advance_to(double target_time, std::uint64_t attempt_quota, SessionEpochs epochs, SessionAdvance *out_advance) noexcept
- Rodas5pWorkspace::evaluate_dense(double theta, double *y_out) const noexcept

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10R-N01-A1 | Single configure_schedule + 100 advance_to calls incur 0 heap allocations, preserve proposed_h_ across clipped landings, and reduce factorizations/RHS evals vs 100x configure(). | tests/cpp/test_rodas5p_persistent_session.cpp under Release and ASan/UBSan. |
| M10R-N01-A2 | Negative guards reject MOSAIC_DERIV_FORBIDDEN, non-monotonic schedules, epoch mismatch, and unregistered targets with 0 user callback invocations. | tests/cpp/test_rodas5p_persistent_session.cpp callback counters. |
| M10R-N01-A3 | Calibration follows VALIDATION_PROTOCOL §4.2 strictly on half-grids without reading confirmation-grid references and produces deterministic policy_sha256. | tests/test_v10r_calibration.py synthetic and policy-hash audit. |
| M10R-N01-A4 | 12/12 confirmation cells pass outputs==101, E+d<=tau, and d<=tau/100 on both L2 and WRMS using the frozen policy without retuning. | benchmarks/run_v10r_cpu_confirmation.py and tests/test_v10r_calibration.py. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `implementation` | Unintended heap allocation or lost base state y_step_base_ during advance_to or evaluate_dense. | Guard with global operator new counter and copy y_ into y_step_base_ before commit. |
| `numerical` | Rounded timestamp landing skips checkpoint or collapses step size proposed_h_. | Mirror PersistentExplicitSession landing rule (h >= rem \|\| t_ + h >= next_obs) and preserve h * factor when h >= 0.5 * proposed_h_. |
| `numerical` | Half-grid calibration fails to transfer to confirmation grid at tau=1e-8. | Stop and re-plan without peeking at confirmation errors to tune tolerances. |
| `input_dependency` | Confirmation reference NPY files missing or hash-mismatched. | Generate fresh independent Radau/BDF references and record SHA-256 checksums before evaluation. |

**Fallback:** Retain existing Rodas5pWorkspace::configure/solve_to_end API untouched and record any failing confirmation cells honestly without promotion.

### 유한 자원·종료 규약

```json
{
  "max_dim": 4096,
  "max_attempts_per_cell": 100000,
  "calibration_repeats": 3,
  "max_rtol_shrink_steps": 6,
  "wall_seconds_per_run": 120
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: CALIBRATION_POLICY.json, calibration_runs.jsonl, cpu_confirmation_12cells.jsonl, asan_ubsan.log, REPORT_KO.md, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Verify dense_D polynomial coefficients map u_stages_ to [y_step_base_, y_new_] consistently with K/U scaling. 산출: `research/mosaic_v10r_promote/N01/REPORT_KO.md`
- [ ] **R2.** Analyze clipped-landing step-size retention rule (h >= 0.5 * proposed_h_) for RODAS5P stiffness stability. 산출: `research/mosaic_v10r_promote/N01/REPORT_KO.md`
- [ ] **R3.** Confirm half-axis spatial scaling preserves dominant Brusselator/Gray-Scott/Allen-Cahn error behavior for tolerance transfer. 산출: `research/mosaic_v10r_promote/N01/CALIBRATION_POLICY.json`
- [ ] **R4.** Verify disjointness of calibration and confirmation reference SHA-256 sets and tolerance selection tie-breaking. 산출: `research/mosaic_v10r_promote/N01/CALIBRATION_POLICY.json`
- [ ] **R5.** Document residual order-reduction and error-matching limits before authorizing M10R-N02/N03. 산출: `research/mosaic_v10r_promote/N01/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Author RED tests in tests/cpp/test_rodas5p_persistent_session.cpp and tests/test_v10r_calibration.py. 산출: `tests/cpp/test_rodas5p_persistent_session.cpp`
- [ ] **C2.** Implement configure_schedule, advance_to, evaluate_dense, and checkpoint on Rodas5pWorkspace with zero hot-loop allocations. 산출: `cpp/integrators/rodas5p_causal.cpp`
- [ ] **C3.** Add benchmarks/cohort_cpu_v10r.cpp supporting cal and confirm grids with single-configure persistent sessions. 산출: `benchmarks/cohort_cpu_v10r.cpp`
- [ ] **C4.** Implement calibrate_v10r_policy.py and run_v10r_cpu_confirmation.py and run disjoint calibration plus 12-cell confirmation. 산출: `research/mosaic_v10r_promote/N01/cpu_confirmation_12cells.jsonl`
- [ ] **C5.** Run CPU CTest, ASan/UBSan, CUDA+LibTorch regression, pytest, Gemini C9 review, and record NODE_CLOSEOUT.json. 산출: `research/mosaic_v10r_promote/N01/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `native`. 기대 판정: All CPU tests including rodas5p_persistent_session pass.

```bash
cmake --build build-verify --parallel && cmake --build build-verify --target mosaic_cohort_cpu_v10r && ctest --test-dir build-verify --output-on-failure
```

단계: `python`. 기대 판정: All tests pass including test_v10_closeout, test_v10r_plan, and test_v10r_calibration.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python -B -m pytest -p no:cacheprovider -q
```

---

## M10R-N02 — Zero-Tax Cold Dispatch, Lazy Companion Loader & Arbitrary-Dimension GPU Shadow Probe

**목표:** Eliminate the 1.50 s libtorch_cuda.so DT_NEEDED cold static-init tax via pre-CUDA WorkModel abstention and dlopen companion isolation, and lift N04's 2-state probe to arbitrary-dimension matrix-free Gershgorin/JVP probing.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10R-N02`. 이 문서는 `tools/render_mosaic_v10r_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10r_promote/N02/`.

### 선행 입력과 의존성

- Persistent CPU sessions and frozen half-grid calibration baseline from M10R-N01

| producer | port | 진입 조건 |
|---|---|---|
| M10R-N01 | `persistent_rodas5p_session` | M10R-N01 closeout recorded with passing zero-alloc and permission tests. |

**판정만 합류하는 노드(`decision_dependencies`):** 없음.

### 출력 계약

| port | 의미 |
|---|---|
| `zero_tax_cold_dispatcher` | Pre-CUDA WorkModel cold abstention dispatcher and dlopen isolation for lightweight CUDA vs LibTorch companions. |
| `nd_gpu_shadow_probe` | Arbitrary-dimension (512-65536) matrix-free directional-JVP / Gershgorin shadow probe on spec_stream. |

### 가정·적용 범위

- Pre-CUDA dispatch avoids loading libtorch_cuda.so when explicit CPU dominates cold single-IVP cost
- Derivative access permissions remain strictly enforced on all shadow probe callbacks

### 범위 밖 목표

- No hidden pre-warmed background daemon processes during cold evaluation
- No unbilled dynamic-linker or dlopen latency

### 현재 소스 접점

- include/mosaic_ode/cowork.hpp
- cpp/cowork/cowork_scheduler.cpp
- cuda/shadow_regime_probe.cu
- CMakeLists.txt

### 신규 파일 위치 — proposed

- include/mosaic_ode/companion_loader.hpp
- cpp/cowork/companion_loader.cpp
- cuda/nd_shadow_probe.cu
- tests/cuda/test_nd_shadow_probe.cpp

### 인터페이스·계산식 — proposed

- CompanionLoader::load_if_beneficial(const WorkModelDecision &decision, mosaic_work_counters &work)
- NdShadowProbe::submit_jvp_sample(std::size_t dim, const double *y, const double *jv, ...)

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10R-N02-A1 | Cold CPU-abstained binary has zero DT_NEEDED libtorch_cuda.so dependency and <5 ms startup overhead. | readelf -d check and /usr/bin/time measurement. |
| M10R-N02-A2 | dlopen companion loads CUDA/LibTorch cleanly only when WorkModel predicts net positive cowork value. | Companion loader unit test verifying lazy load and fallback on missing library. |
| M10R-N02-A3 | Arbitrary-dimension shadow probe handles n in [512, 65536] without 2-state assumption and respects replay_safe_callbacks and attempt budgets. | tests/cuda/test_nd_shadow_probe.cpp with compute-sanitizer. |
| M10R-N02-A4 | All dlopen, JIT, and probe overhead bytes/ns are charged to mosaic_work_counters. | Telemetry accounting check in cowork tests. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `gpu_runtime` | dlopen symbol mismatch or unclean teardown under LibTorch CUDA allocator. | Keep companion C ABI narrow and fall back to CPU cleanly. |
| `environment` | Missing CUDA shared libraries on target host. | Abstain silently to CPU while incrementing work.fallbacks. |
| `numerical` | Directional JVP underestimates stiff eigenvalues on non-normal operators. | Combine multiple deterministic probe vectors and require conservative hysteresis. |
| `implementation` | Race between spec_stream probe slot reuse and host poll. | Retain double-buffered generation-tagged slots with CUDA event completion guards. |

**Fallback:** Force pure CPU route with zero GPU shared-library loading when companion is absent or unprofitable.

### 유한 자원·종료 규약

```json
{
  "max_dim": 65536,
  "max_probe_slots": 2,
  "max_probe_launches": 16,
  "wall_seconds_per_test": 60
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: readelf_check.log, compute_sanitizer.log, REPORT_KO.md, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Quantify cold process dynamic-linker and CUDA context break-even boundary against confirmation IVP CPU costs. 산출: `research/mosaic_v10r_promote/N02/REPORT_KO.md`
- [ ] **R2.** Formulate matrix-free Gershgorin/Arnoldi lower-bound stiffness estimator compatible with ProvidedOnly JVP. 산출: `research/mosaic_v10r_promote/N02/REPORT_KO.md`
- [ ] **R3.** Separate lightweight fatbin CUDA runtime initialization cost from LibTorch C++ initialization cost. 산출: `research/mosaic_v10r_promote/N02/readelf_check.log`
- [ ] **R4.** Establish generation-fenced asynchronous discard semantics ensuring zero false step acceptance. 산출: `research/mosaic_v10r_promote/N02/REPORT_KO.md`
- [ ] **R5.** Document cold crossover abstention thresholds frozen before M10R-N06 evaluation. 산출: `research/mosaic_v10r_promote/N02/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Write RED tests for zero DT_NEEDED CPU dispatcher and arbitrary-dimension shadow probe. 산출: `tests/cuda/test_nd_shadow_probe.cpp`
- [ ] **C2.** Implement narrow C ABI dlopen companion loader separating CPU core, lightweight CUDA, and LibTorch tiers. 산출: `cpp/cowork/companion_loader.cpp`
- [ ] **C3.** Implement cuda/nd_shadow_probe.cu supporting dimensions 512 through 65536 with double-buffered events. 산출: `cuda/nd_shadow_probe.cu`
- [ ] **C4.** Wire pre-CUDA WorkModel abstention into cowork dispatch and charge all loader/probe overhead. 산출: `cpp/cowork/cowork_scheduler.cpp`
- [ ] **C5.** Run readelf, CPU/CUDA CTest, compute-sanitizer, Gemini C9 review, and write NODE_CLOSEOUT.json. 산출: `research/mosaic_v10r_promote/N02/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `cuda`. 기대 판정: All CUDA tests including nd_shadow_probe pass.

```bash
cmake --build build-cuda-verify --parallel && ctest --test-dir build-cuda-verify --output-on-failure
```

단계: `abi`. 기대 판정: Prints OK (zero libtorch DT_NEEDED in CPU path).

```bash
readelf -d build-verify/weaveode_poly_cpu_backbone_test | grep -i libtorch && exit 1 || echo OK
```

---

## M10R-N03 — Full-Dimension (512-4096+) Custom CUDA Stiff PDE Kernels & Window Preconditioner

**목표:** Lift N05/N08 micro-slice caps (dim<=3, n<=16) with custom FP64 (--fmad=false) CUDA block-banded PCR and FFT/polynomial-preconditioned block-Krylov RODAS5P sweeps plus W in {2,4} window preconditioning for n=512..4096+.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10R-N03`. 이 문서는 `tools/render_mosaic_v10r_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10r_promote/N03/`.

### 선행 입력과 의존성

- Persistent RODAS5P CPU reference sessions from M10R-N01
- Zero-tax dispatcher and ND shadow probe from M10R-N02

| producer | port | 진입 조건 |
|---|---|---|
| M10R-N01 | `persistent_rodas5p_session` | Reference CPU trajectories verified across n=512..4096. |
| M10R-N02 | `nd_gpu_shadow_probe` | ND shadow probe sanitizer-clean and verified. |

**판정만 합류하는 노드(`decision_dependencies`):** 없음.

### 출력 계약

| port | 의미 |
|---|---|
| `full_dim_cuda_rodas5p_pcr` | FP64 (--fmad=false) CUDA block-tridiagonal/pentadiagonal PCR and causal 8-stage RODAS5P kernel for n=512..4096+. |
| `full_dim_window_preconditioner` | Full-dimension overlapping W in {2,4} window preconditioner sharing discrete residual factors with CPU. |

### 가정·적용 범위

- All accepted steps remain validated by FP64 original discrete residual and <=4 ULP CPU-GPU parity
- No NVRTC runtime string interpolation from untrusted inputs

### 범위 밖 목표

- No claiming wall-clock speedup on shared hosts outside M10R-N06
- No replacing FP64 certification with FP32 kernel outputs

### 현재 소스 접점

- cuda/causal_stage_sweep.cu
- cuda/shared_krylov.cu
- include/mosaic_ode/window.hpp
- include/mosaic_ode/shared_krylov.hpp

### 신규 파일 위치 — proposed

- cuda/block_banded_pcr.cu
- cuda/pde_window_precond.cu
- tests/cuda/test_full_dim_pde_kernels.cpp

### 인터페이스·계산식 — proposed

- mosaic_ode::gpu::rodas5p_banded_pcr_sweep(int n, int bw, ...)
- mosaic_ode::gpu::window_pde_precond(int n, int width, ...)

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10R-N03-A1 | FP64 CUDA PCR and 8-stage RODAS5P sweep match CPU banded reference within <=4 ULP residual/WRMS parity for n in {512, 2048, 4096}. | tests/cuda/test_full_dim_pde_kernels.cpp parity checks. |
| M10R-N03-A2 | Overlapping window preconditioner (W in {2,4}) converges and shares identical residual factors with sequential BDF/RODAS5P. | Window equivalence test on 1D Brusselator and 2D Allen-Cahn. |
| M10R-N03-A3 | 0 dynamic cudaMalloc/cudaFree calls inside warmed kernel epoch. | Arena residency and CUPTI/allocation counter check. |
| M10R-N03-A4 | memcheck, racecheck, and synccheck report 0 errors on full-dim PDE kernels. | compute-sanitizer suite log. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `gpu_runtime` | Shared-memory bank overflow or warp synchronization deadlock in PCR stages. | Bound block size dynamically and verify with synccheck/racecheck. |
| `numerical` | Cyclic reduction instability without diagonal dominance or pivoting. | Monitor residual defect and fall back deterministically to CPU banded LU. |
| `implementation` | FMA contraction breaks <=4 ULP parity. | Compile FP64 certification and PCR kernels strictly with --fmad=false. |
| `gpu_runtime` | Host-device buffer overrun on non-power-of-two n. | Pad cleanly or guard boundary threads with explicit predicates. |

**Fallback:** Preserve CPU banded LU and separable FFT routes on any PCR defect or resource exhaustion.

### 유한 자원·종료 규약

```json
{
  "max_dim": 16384,
  "max_window_width": 4,
  "max_krylov_dim": 32,
  "wall_seconds_per_test": 120
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: parity.log, compute_sanitizer.log, REPORT_KO.md, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Analyze stability condition for 2x2 block-tridiagonal PCR on Brusselator Jacobian across dt ranges. 산출: `research/mosaic_v10r_promote/N03/REPORT_KO.md`
- [ ] **R2.** Derive polynomial/FFT preconditioner spectral bounds for periodic Allen-Cahn and Neumann Gray-Scott. 산출: `research/mosaic_v10r_promote/N03/REPORT_KO.md`
- [ ] **R3.** Confirm shared-factor discrete equivalence for W in {2,4} overlapping window residual sweeps. 산출: `research/mosaic_v10r_promote/N03/REPORT_KO.md`
- [ ] **R4.** Define GPU-CPU fallback criteria using exact backward error bounds. 산출: `research/mosaic_v10r_promote/N03/parity.log`
- [ ] **R5.** Assess memory-bandwidth arithmetic intensity for single-IVP RTX 3070 Ti execution. 산출: `research/mosaic_v10r_promote/N03/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Write RED parity tests in tests/cuda/test_full_dim_pde_kernels.cpp covering n=512, 2048, 4096. 산출: `tests/cuda/test_full_dim_pde_kernels.cpp`
- [ ] **C2.** Implement cuda/block_banded_pcr.cu with --fmad=false and strict residual verification. 산출: `cuda/block_banded_pcr.cu`
- [ ] **C3.** Implement cuda/pde_window_precond.cu supporting W in {2,4} overlapping window solves. 산출: `cuda/pde_window_precond.cu`
- [ ] **C4.** Wire targets into CMakeLists.txt and verify zero hot-loop device allocations. 산출: `CMakeLists.txt`
- [ ] **C5.** Run CUDA CTest, compute-sanitizer (memcheck/racecheck/synccheck), Gemini C9 review, and write NODE_CLOSEOUT.json. 산출: `research/mosaic_v10r_promote/N03/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `cuda`. 기대 판정: Full-dim PCR/window parity tests pass within <=4 ULP.

```bash
cmake --build build-cuda-verify --parallel && ctest --test-dir build-cuda-verify -R full_dim_pde_kernels --output-on-failure
```

---

## M10R-N04 — Full-Vector Reduced Topology/EESS, Multi-Lane Homotopy, Rank-r Online Adapter & Vector Graph Epoch

**목표:** Lift N06/N07/N09/N10 scalar/micro-slice limits to full R^n vectors projected onto 2-4D device bases, vector continuation, FP32 SMW rank-r (r<=4) online preconditioning gated by FP64 residuals, and vector CUDA Graph epochs.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10R-N04`. 이 문서는 `tools/render_mosaic_v10r_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10r_promote/N04/`.

### 선행 입력과 의존성

- ND shadow probe from M10R-N02
- Full-dim CUDA PDE kernels and window preconditioner from M10R-N03

| producer | port | 진입 조건 |
|---|---|---|
| M10R-N02 | `nd_gpu_shadow_probe` | ND probe verified and sanitizer-clean. |
| M10R-N03 | `full_dim_cuda_rodas5p_pcr` | Full-dim PDE kernels verified <=4 ULP parity. |

**판정만 합류하는 노드(`decision_dependencies`):** 없음.

### 출력 계약

| port | 의미 |
|---|---|
| `vector_reduced_topology_homotopy` | Full-vector R^n projection to 2-4D EESS/H0/H1 topology and vector predictor-corrector homotopy continuation. |
| `vector_online_adapter_graph_epoch` | FP32 learn_stream SMW rank-r (r<=4) preconditioner adapter gated by FP64 residual check plus vector CUDA Graph epoch. |

### 가정·적용 범위

- Topology observes and schedules; only FP64 original residual accepts steps
- Online learning requires zero pretrained weights and rolls back deterministically on step rejection

### 범위 밖 목표

- No claiming persistent homology implies homotopy equivalence
- No unconstrained full-trajectory EESS sampling

### 현재 소스 접점

- cuda/reduced_topology.cu
- cuda/homotopy.cu
- cuda/online_adapter.cu
- cuda/graph_epoch.cu

### 신규 파일 위치 — proposed

- cuda/vector_topology_homotopy.cu
- cuda/vector_online_graph.cu
- tests/cuda/test_vector_modules.cpp

### 인터페이스·계산식 — proposed

- mosaic_ode::gpu::VectorReducedEess::project_and_score(int n, int basis_dim, ...)
- mosaic_ode::gpu::RankROnlineAdapter::propose_smw(int n, int rank, ...)
- mosaic_ode::gpu::VectorGraphEpoch::launch(int n, ...)

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10R-N04-A1 | Full-vector R^n EESS/topology preserves components, transports with predictor drift, and rolls back cleanly on rejected steps. | tests/cuda/test_vector_modules.cpp on n=512..2048 vectors. |
| M10R-N04-A2 | Multi-lane vector continuation recovers regular and simple-fold paths while keeping derivative call counts strictly 0 in FUNCTION_ONLY mode. | tests/cuda/test_vector_modules.cpp continuation telemetry checks. |
| M10R-N04-A3 | FP32 SMW rank-r (r<=4) adapter starts cold, never causes false acceptance under injected bad proposals, and improves or safely abstains on FP64 residual. | Adversarial corrupted-proposal injection test. |
| M10R-N04-A4 | Vector CUDA Graph epoch executes multi-step kernels without per-step host launch overhead and passes compute-sanitizer. | compute-sanitizer memcheck/racecheck/synccheck log. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | SMW rank-r denominator approaches zero or ill-conditioned update. | Reject update, trigger rollback counter, keep base preconditioner. |
| `implementation` | Rejected-step EESS state leaks into accepted-step population. | Isolate staging buffer and commit only after FP64 acceptance. |
| `gpu_runtime` | CUDA Graph captures stale device pointer across reallocation. | Bind exclusively to fixed DeviceArena pointers verified via aliases_tensors(). |
| `theory` | H0/H1 persistence summary misclassified as homotopy equivalence. | Restrict topology outputs strictly to scheduling/budget hints. |

**Fallback:** Disable individual optional vector module cleanly and preserve classical CPU/GPU residual acceptance.

### 유한 자원·종료 규약

```json
{
  "max_dim": 4096,
  "max_basis_dim": 4,
  "max_adapter_rank": 4,
  "wall_seconds_per_test": 120
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: compute_sanitizer.log, REPORT_KO.md, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Verify predictor-centered 2-4D reduced coordinate transport preserves invariance under accepted/rejected steps. 산출: `research/mosaic_v10r_promote/N04/REPORT_KO.md`
- [ ] **R2.** Derive guarded SMW rank-r conditioning threshold preventing unstable FP32 updates. 산출: `research/mosaic_v10r_promote/N04/REPORT_KO.md`
- [ ] **R3.** Check vector pseudo-arclength continuation stopping criteria vs Lyapunov-Schmidt fold markers. 산출: `research/mosaic_v10r_promote/N04/REPORT_KO.md`
- [ ] **R4.** Verify CUDA Graph conditional-node termination invariants match host loop attempt limits. 산출: `research/mosaic_v10r_promote/N04/REPORT_KO.md`
- [ ] **R5.** Record explicit scope limits and role-separation audit before M10R-N05 integration. 산출: `research/mosaic_v10r_promote/N04/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Write RED tests in tests/cuda/test_vector_modules.cpp covering transport, rollback, adversarial FP32 proposals, and graph bounds. 산출: `tests/cuda/test_vector_modules.cpp`
- [ ] **C2.** Implement cuda/vector_topology_homotopy.cu lifting reduced EESS/H0/H1 and continuation to R^n. 산출: `cuda/vector_topology_homotopy.cu`
- [ ] **C3.** Implement cuda/vector_online_graph.cu with LibTorch C++/SMW rank-r adapter and vector CUDA Graph epoch. 산출: `cuda/vector_online_graph.cu`
- [ ] **C4.** Enforce FP64 residual gate and zero false acceptances across all vector module pathways. 산출: `tests/cuda/test_vector_modules.cpp`
- [ ] **C5.** Run CUDA CTest, compute-sanitizer, Gemini C9 review, and write NODE_CLOSEOUT.json. 산출: `research/mosaic_v10r_promote/N04/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `cuda`. 기대 판정: Full-vector T/E/H/M/G tests pass with 0 false acceptances.

```bash
cmake --build build-cuda-verify --parallel && ctest --test-dir build-cuda-verify -R vector_modules --output-on-failure
```

---

## M10R-N05 — Unified Native Multi-Module Trajectory Driver (B,W,E,T,H,M,G,A) & Complete L3 Factorial Ledger

**목표:** Replace the 4 unavailable N11 combinations (BWM, BGETH, BGETHMW, BAGETHMW) with a single C++20/CUDA trajectory driver sharing identical discrete residual factors and measuring multi-repeat pairwise_log_cost_interaction at matched achieved global error.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10R-N05`. 이 문서는 `tools/render_mosaic_v10r_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10r_promote/N05/`.

### 선행 입력과 의존성

- Full-dim CUDA PDE kernels and window preconditioner from M10R-N03
- Full-vector T/E/H/M/G modules from M10R-N04

| producer | port | 진입 조건 |
|---|---|---|
| M10R-N03 | `full_dim_window_preconditioner` | Window preconditioner parity and sanitizer checks passed. |
| M10R-N04 | `vector_online_adapter_graph_epoch` | Vector modules verified with zero false acceptances. |

**판정만 합류하는 노드(`decision_dependencies`):** 없음.

### 출력 계약

| port | 의미 |
|---|---|
| `unified_native_factorial_driver` | Single native C++20/CUDA driver toggleable across B, W, E, T, H, M, G, A sharing discrete residual factors. |
| `complete_l3_interaction_ledger` | Multi-repeat matched-error L3 interaction ledger covering all 8 mandatory combinations including BWM, BGETH, BGETHMW, BAGETHMW. |

### 가정·적용 범위

- No diagnostic cache reuse enters measured interaction timings
- All 4 inputs to pairwise_log_cost_interaction satisfy matched global error bounds

### 범위 밖 목표

- No deleting a weak isolated module before interaction evidence is recorded
- No mixing Python proxy timings with native trajectory timings

### 현재 소스 접점

- benchmarks/run_v10_interaction_ablation.py
- benchmarks/audit_v10.py
- src/weaveode/interaction.py

### 신규 파일 위치 — proposed

- benchmarks/native_factorial_driver.cpp
- benchmarks/run_v10r_factorial.py
- tests/test_v10r_factorial.py

### 인터페이스·계산식 — proposed

- native_factorial_driver --flags <B|BTE|BTH|BEH|BWM|BGETH|BGETHMW|BAGETHMW> --case <id> --tau <tol>

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10R-N05-A1 | All 8 mandatory combinations (B, BTE, BTH, BEH, BWM, BGETH, BGETHMW, BAGETHMW) execute through one native driver with 0 unavailable entries. | research/mosaic_v10r_promote/N05/INTERACTION_LEDGER.json audit. |
| M10R-N05-A2 | Each pairwise_log_cost_interaction quadruple satisfies matched global error bounds across >=5 fresh repeats with CI bounds recorded. | tests/test_v10r_factorial.py recomputing interactions from raw JSONL. |
| M10R-N05-A3 | Zero false acceptances across all factorial runs and negative results preserved. | Residual audit across all generated trajectories. |
| M10R-N05-A4 | Default module selection policy is frozen strictly prior to M10R-N06 confirmation runs. | policy_sha256 recorded in NODE_CLOSEOUT.json. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `numerical` | One combination fails matched error against base B. | Mark interaction unmatched rather than relaxing tolerance. |
| `implementation` | Different discrete residual definitions leak across module flags. | Invoke single shared residual verification function unconditionally. |
| `environment` | Shared host noise widens interaction CI. | Report raw repeats and CI transparently without cherry-picking. |
| `gpu_runtime` | Multi-module CUDA stream synchronization deadlocks under G+W+M+H. | Audit event DAG ordering with compute-sanitizer and enforce bounded timeouts. |

**Fallback:** Keep classical CPU baseline default if multi-module interactions show net overhead, documenting negative findings verbatim.

### 유한 자원·종료 규약

```json
{
  "max_combinations": 8,
  "min_repeats": 5,
  "wall_seconds_per_run": 120,
  "total_campaign_seconds": 3600
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: INTERACTION_LEDGER.json, raw_factorial.jsonl, REPORT_KO.md, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Define exact orthogonal contrast matrix for all required pairwise/higher-order interactions. 산출: `research/mosaic_v10r_promote/N05/REPORT_KO.md`
- [ ] **R2.** Confirm identical discrete factor sharing across B, W, E, T, H, M, G, A. 산출: `research/mosaic_v10r_promote/N05/REPORT_KO.md`
- [ ] **R3.** Formalize module keep/prune/default criteria requiring interaction evidence before pruning. 산출: `research/mosaic_v10r_promote/N05/INTERACTION_LEDGER.json`
- [ ] **R4.** Verify full overhead accounting (JIT, H2D/D2H, launch, sync, adaptation, fallback) in every arm. 산출: `research/mosaic_v10r_promote/N05/raw_factorial.jsonl`
- [ ] **R5.** Freeze module policy SHA-256 prior to M10R-N06. 산출: `research/mosaic_v10r_promote/N05/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Write RED audit tests in tests/test_v10r_factorial.py enforcing 0 unavailable entries and matched errors. 산출: `tests/test_v10r_factorial.py`
- [ ] **C2.** Implement benchmarks/native_factorial_driver.cpp uniting all 8 module combinations. 산출: `benchmarks/native_factorial_driver.cpp`
- [ ] **C3.** Implement benchmarks/run_v10r_factorial.py executing fresh uncached repeats. 산출: `benchmarks/run_v10r_factorial.py`
- [ ] **C4.** Run L3 factorial campaign, preserve all raw rows, and compute interaction ledger. 산출: `research/mosaic_v10r_promote/N05/INTERACTION_LEDGER.json`
- [ ] **C5.** Run pytest, Gemini C9 review, and write NODE_CLOSEOUT.json. 산출: `research/mosaic_v10r_promote/N05/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `python`. 기대 판정: All 8 native combinations verified with 0 unavailable entries.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v10r_factorial.py
```

---

## M10R-N06 — 180-Pair Cold/Warm AB/BA Qualification, Full Sanitizer Matrix & Gemini Independent C9 Promotion Gate

**목표:** Execute fresh-process empty-cache cold 180-pair AB/BA campaign plus warm and external comparisons under frozen policy_sha256, full sanitizer matrix, isolated wheel smoke, and independent Gemini C9 sign-off deciding PRODUCTION_RELEASE / SCOPED_RC / HOLD.

**계획 상태:** `planned` · 실행/수치 결과: `NOT_RUN` · 결과 판정: 미정.

**원천:** `DAG.json`의 `M10R-N06`. 이 문서는 `tools/render_mosaic_v10r_plan.py`로 자동 생성된 뷰다. **실행 기록 경로:** `research/mosaic_v10r_promote/N06/`.

### 선행 입력과 의존성

- Frozen half-grid calibration from M10R-N01
- Zero-tax dispatcher and ND probe from M10R-N02
- Full-dim CUDA PDE kernels from M10R-N03
- Full-vector T/E/H/M/G modules from M10R-N04
- Complete L3 factorial ledger from M10R-N05

| producer | port | 진입 조건 |
|---|---|---|
| M10R-N01 | `frozen_halfgrid_calibration_v1` | 12/12 confirmation cells pass error targets. |
| M10R-N02 | `zero_tax_cold_dispatcher` | Zero LibTorch DT_NEEDED tax in CPU path. |
| M10R-N03 | `full_dim_cuda_rodas5p_pcr` | Sanitizer-clean <=4 ULP PDE parity. |
| M10R-N04 | `vector_reduced_topology_homotopy` | Vector module safety tests passed. |
| M10R-N05 | `complete_l3_interaction_ledger` | All 8 factorial combinations audited. |

**판정만 합류하는 노드(`decision_dependencies`):** M10R-N01, M10R-N02, M10R-N03, M10R-N04, M10R-N05.

### 출력 계약

| port | 의미 |
|---|---|
| `v10r_qualification_report` | Audited 180-pair cold single-IVP AB/BA report, warm profile, and external solver comparison. |
| `v10r_promotion_closeout` | Terminal release decision (PRODUCTION_RELEASE / SCOPED_RC / HOLD), support matrix, checksums, and Gemini C9 closeout. |

### 가정·적용 범위

- Every cold arm launches in a fresh process with empty dedicated PTX/driver JIT cache and zero prior context reuse
- Unfavorable, unmatched, or regressed outcomes remain preserved verbatim

### 범위 밖 목표

- No resampling, pair replacement, or post-hoc threshold relaxation
- No altering frozen MOSAIC-V10-PROD-20261214 records

### 현재 소스 접점

- benchmarks/qualification.py
- scripts/package_release_v1.sh
- docs/ssot/mosaic-v1.0-prod-20261214/VALIDATION_PROTOCOL.md

### 신규 파일 위치 — proposed

- benchmarks/run_v10r_cold_ab_ba.py
- tests/test_v10r_closeout.py

### 인터페이스·계산식 — proposed

- benchmarks.qualification.assess(cold_rows) -> passed iff ci95_low > 1 and min(family_ratios) >= 1 and valid == 180 and gpu_pairs > 0

### 수용 기준

| ID | 통과 또는 명시 판정 기준 | 실제 확인 방법 |
|---|---|---|
| M10R-N06-A1 | All 180 cold single-IVP AB/BA pairs are freshly measured, process-isolated, error-matched, and audited with exact policy_sha256. | benchmarks/qualification.py::assess on cold_pairs.jsonl. |
| M10R-N06-A2 | ASan/UBSan and compute-sanitizer (memcheck/racecheck/synccheck) report 0 errors across all active binaries. | Saved sanitizer logs and SHA-256 receipts. |
| M10R-N06-A3 | PRODUCTION_RELEASE granted only if ci95_low > 1, all 3 family geomeans >= 1, gpu_pairs > 0, and safety/packaging pass; otherwise SCOPED_RC or HOLD. | Independent Gemini C9 promotion review. |
| M10R-N06-A4 | Both tests/test_v10_closeout.py (frozen v1.0 HOLD) and tests/test_v10r_closeout.py pass with zero automatic successor nodes. | pytest closeout verification. |

### 실패·복구

| 분류 | 조건 | 반환/수정 |
|---|---|---|
| `environment` | Shared host interference invalidates dedicated-host requirement. | Keep release_decision as SCOPED_RC or HOLD and mark host provenance explicitly. |
| `numerical` | CI lower bound <= 1 or one PDE family regresses < 1. | Do not promote to PRODUCTION_RELEASE; record SCOPED_RC or HOLD honestly. |
| `gpu_runtime` | Any sanitizer failure or isolated wheel smoke crash. | Mandatory HOLD pending repair episode. |
| `input_dependency` | Missing upstream port or altered frozen policy_sha256. | Abort gate and report blocking port explicitly. |

**Fallback:** Issue SCOPED_RC or HOLD with verified artifacts rather than fabricating promotion eligibility.

### 유한 자원·종료 규약

```json
{
  "required_cold_pairs": 180,
  "required_warm_pairs": 180,
  "arm_timeout_seconds": 120,
  "campaign_timeout_seconds": 7200
}
```

- `review`: Independent isolated Gemini C9 subagent review recorded in C9_REVIEW.md
- `artifacts`: cold_pairs.jsonl, warm_pairs.jsonl, QUALIFICATION.json, SUPPORT_MATRIX.json, RELEASE_REPORT_KO.md, SHA256SUMS, NODE_CLOSEOUT.json

### 이론 R1–R5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **R1.** Verify paired log-ratio bootstrap (seed 20261214, PCG64, 10000 draws) matches VALIDATION_PROTOCOL §4.3. 산출: `research/mosaic_v10r_promote/N06/QUALIFICATION.json`
- [ ] **R2.** Audit strict separation between cold, warm, diagnostic, and external comparison tables. 산출: `research/mosaic_v10r_promote/N06/RELEASE_REPORT_KO.md`
- [ ] **R3.** Check actual GPU execution/abstention/discard ratios so zero-GPU runs cannot claim GPU speedup. 산출: `research/mosaic_v10r_promote/N06/QUALIFICATION.json`
- [ ] **R4.** Verify support matrix scopes identity-mass ODE, experimental regular mass-matrix, and research-only DAE. 산출: `research/mosaic_v10r_promote/N06/SUPPORT_MATRIX.json`
- [ ] **R5.** Perform final uncompromised release-gate verdict (PRODUCTION_RELEASE / SCOPED_RC / HOLD). 산출: `research/mosaic_v10r_promote/N06/C9_REVIEW.md`

### 코딩 C1–C5 스케치

각 항목은 최초 계획 스냅샷이며 실행 상태는 `research/mosaic_v10r_promote/EXECUTION_STATE.json`에 기록한다.

- [ ] **C1.** Implement benchmarks/run_v10r_cold_ab_ba.py enforcing fresh process, empty PTX/JIT cache, and policy_sha256. 산출: `benchmarks/run_v10r_cold_ab_ba.py`
- [ ] **C2.** Execute 180 cold AB/BA pairs, warm profiling, and external comparisons without caching. 산출: `research/mosaic_v10r_promote/N06/cold_pairs.jsonl`
- [ ] **C3.** Run ASan/UBSan and compute-sanitizer across all native/CUDA binaries. 산출: `research/mosaic_v10r_promote/N06/asan_ubsan.log`
- [ ] **C4.** Verify wheel build/smoke in isolated env and generate SHA256SUMS + SUPPORT_MATRIX.json. 산출: `research/mosaic_v10r_promote/N06/SHA256SUMS`
- [ ] **C5.** Run Gemini C9 promotion review, add tests/test_v10r_closeout.py, and close MOSAIC-V10R-PROMOTE-20261225. 산출: `research/mosaic_v10r_promote/N06/NODE_CLOSEOUT.json`

### 실행·검증 명령

단계: `closeout`. 기대 판정: Both frozen v1.0 ledger and v1.0r promotion closeout pass.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v10_closeout.py tests/test_v10r_closeout.py
```
