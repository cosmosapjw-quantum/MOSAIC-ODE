# AGENTS.md — MOSAIC-ODE Integrated Pre-Product

## Mission

MOSAIC-ODE is an integrated ODE solver product-in-development. It combines mature classical numerical methods with topology-aware EESS/homotopy, current-IVP online learning, and GPU internal speculation. The primary goal is integration quality and interaction gain, not novelty inflation in every module.

## Read first

1. `SSOT.json` and `SSOT.md` (locked 12-node finite non-proliferating R&D DAG `M10-N01`–`M10-N12`)
2. `harness/SCIENTIFIC_CONTRACT.md`
3. `harness/VALIDATION_MATRIX.md`
4. `docs/design/MOSAIC_ODE_INTEGRATED_PREPRODUCT_DESIGN.md`
5. `docs/ssot/mosaic-v1.0-prod-20261214/COMMON_CONTRACTS.md`
6. `bootstrap/manifest.json`
7. the skill matching the current task under `.agents/skills/`

## Finite non-proliferating DAG discipline

- Active v1.0 production R&D plan: `MOSAIC-V10-PROD-20261214` (`M10-N01` through `M10-N12`, `topology_locked=true`, `new_nodes_permitted=false`).
- Execute only the explicitly requested node or R/C stage; never create implicit sub-nodes, audit subgraphs, or automatic v1.1 nodes.
- Record runtime progress only in `research/mosaic_v10/EXECUTION_STATE.json` and `research/mosaic_v10/Nxx/`, never by overwriting frozen `NOT_RUN` plan snapshots in `DAG.json`.

## Mainline scope

- Mainline: ODEs, including stiff and highly oscillatory/high-frequency systems, routed via a `VigilODE`-derived polyalgorithmic capability/permission registry and asymmetric 3-stream CPU–GPU cowork.
- Experimental: regular mass-matrix systems.
- Research-only: DAEs.
- Implementation stack: C ABI, C++20, CUDA C++ (custom kernels + NVRTC), **LibTorch C++20/CUDA** (`at::Tensor`, `torch::nn::Module`, `at::linalg`, `at::cuda::CUDAStream`, `at::cuda::CUDAGraph`) co-executing zero-copy with custom kernels, and Python facade (zero Python GIL callbacks in production hot loops).

## Core architectural invariants

- The discrete/original residual precedes scalar loss or ML score.
- STEP/WINDOW/FULL share factor definitions.
- topology observes/schedules; homotopy solves paths; degree/endgames audit branches; original residual/error gates accept steps.
- EESS samples reduced branch/soft coordinates, not an unconstrained full trajectory.
- online learning is current-IVP capable and must not require pretrained solver weights.
- GPU value comes from single-IVP internal speculation and shared work, not only external batching.
- low precision may propose or precondition but never bypass FP64/original-equation validation.
- interaction experiments are required before removing a weak isolated module.

## Change policy

Before editing executable behavior:

1. lock the observable outcome;
2. establish a failing test or characterization check;
3. implement the smallest coherent slice;
4. run targeted and regression checks;
5. run scientific/numerical validation where relevant;
6. perform an independent diff review;
7. record unverified GPU/backend areas explicitly.

Do not silently broaden DAE scope, replace original residual validation with ML confidence, or introduce Python callbacks into production hot loops.
