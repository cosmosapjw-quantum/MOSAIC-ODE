# DECISION_LOG

- 2026-08-17: project-facing name set to MOSAIC-ODE; `weaveode` retained as legacy implementation namespace during bootstrap.
- 2026-08-17: ODE mainline, DAE research-only.
- 2026-08-17: topology, EESS/homotopy, current-IVP online learning, and GPU internal speculation remain core architecture.
- 2026-08-17: C/C++/CUDA C++/Python are the implementation languages for this bootstrap.
- 2026-08-17: device residency, topology-guided shared-linearization groups, block Krylov, runtime RHS specialization, and CUDA Graph control are promoted to explicit GPU research targets.
- 2026-08-17: device/CUDA source plane is included as bootstrap code, but CUDA execution remains an explicit proof gap until nvcc/device validation exists.
- 2026-08-17: packaging requires a clean committed worktree so the source ZIP cannot silently omit uncommitted bootstrap files.
- 2026-08-17: vector EESS transport is predictor-centered across accepted steps and is rolled back on rejected steps.
- 2026-12-14: locked 12-node finite non-proliferating v1.0 production R&D DAG `MOSAIC-V10-PROD-20261214` (`M10-N01`–`M10-N12`, `topology_locked=true`, `new_nodes_permitted=false`, `automatic_next_versions=0`) on `main` via `SSOT.json`/`SSOT.md`.
- 2026-12-14: adopted `VigilODE`-derived polyalgorithmic capability pre-checks, explicit `DerivativePolicy`, persistent FSAL sessions, Lawson damped-rotation flows, causal shared-basis `RODAS5P` (Propositions C1–C3), polynomial quotient resolvents (Propositions C4–C5), FRG moving WRMS guard, and `WorkModel` interval-dominance abstention.
- 2026-12-14: adopted asymmetric 3-stream (`commit_stream`, `spec_stream`, `learn_stream`) CPU–GPU cowork with zero-stall shadow probing and 7 custom CUDA/NVRTC kernel suites to overcome classical single-IVP solver bottlenecks.
- 2026-12-14: adopted **LibTorch-first C++20/CUDA co-execution** (`at::Tensor`, `torch::nn::Module` C++ online adapter, `at::linalg`, `at::cuda::CUDAStream`, `c10::cuda::CUDACachingAllocator`, `at::cuda::CUDAGraph`) sharing zero-copy device buffers with custom `.cu`/NVRTC kernels and eliminating Python GIL from production hot loops.
- 2026-12-14: wired CUDA 13.5 (`sm_86`) + `NVRTC` + `LibTorch` CMake bridge smoke verification (`weaveode_libtorch_bridge_smoke`); solver-level GPU speedup remains explicitly unclaimed until `M10-N11` matched-error AB/BA qualification.
- 2026-12-14: completed `M10-N01` (`achieved`) — froze `mosaic_ode` C ABI v2 (`MOSAIC_ODE_ABI_VERSION=2`), 0-callback/0-alloc `Capabilities` + `DerivativePolicy` + `GuardedSystemInvoker`, `K/U` stage transforms & residual sign separation, `long double` FRG moving WRMS guard (`< 1e-15` Python FP64 parity), and work-conserving `AttemptWorkTransaction`; unlocked `M10-N02` and `M10-N03` (`next_node = M10-N02`).
- 2026-12-14: completed `M10-N02` (`achieved`) — implemented allocation-free C++20 polyalgorithmic CPU backbone (`DOPRI5`/`TSIT5` bit-identical persistent FSAL sessions, `LawsonDopri5` + `Magnus4`/`Krylov-phi`, `RODAS5P` Dense/Banded/`SparseSym`/verified `SeparableFft`/`CausalMf` Proposition C1, quasi-constant-step Nordsieck `BDF1–BDF5`) and checked `u128` fixed-point (`2^16`) `WorkModelCpu`; verified `N02-A1..A4`, `44` pytest, `5/5` CPU & ASan/UBSan ctest, `6/6` CUDA 13.5+NVRTC+LibTorch ctest; advanced `next_node = M10-N03`.
