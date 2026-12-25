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


<!-- BEGIN LOCAL RESEARCH STORAGE 20261214 -->
## Local development and storage defaults
Apply these user defaults to all projects, including CTXC, Foundry, AutoSim and subagents. They supersede earlier routine full-copy, per-step ZIP and automatic worktree instructions. Keep evidence and provenance.
- Before and after large jobs, record df -B1 / and estimated peak writes. Aim for 300 GB free. Below 150 GB, check projected space, reuse caches, reduce concurrency or stream outputs. Never start a write that would exhaust available space. Keep ALL local LLMs, weights, adapters and model caches on the NVMe. Check existing model digests before downloading.
- Reuse the current checkout and compatible builds. Only for actual isolation or conflicting tasks run ~/.local/bin/research-storage sparse DEST REF PATH... with explicit source, manifests, lockfiles, fixtures and test dependencies. It creates a detached sparse checkout. Create a branch before edits, preserve commits before removal, and check locks, live processes, status, ignored files and submodules. No forced removal. Do not keep per-round clones.
- Use latest stable Rust via rustup, update stable before a new release cycle, record rustc -vV. Prefer ~/.local/bin/research-storage cargo build --release --locked (omit --locked if no lockfile), test with the appropriate profile. This shares targets by common Git directory and toolchain. Respect explicit isolated targets, incompatible flags/ABIs or concurrent conflicting runs. Reuse compatible CMake, Python and compiler caches. Never copy targets or venvs into backups.
- Keep one verified latest.zip per independent project/backup scope. From the project root use ~/.local/bin/research-storage zip DEST/latest.zip FILE... with an explicit list of newest sources, manifests, seeds, commands, checksums, unique evidence and only necessary historical files. Never include old ZIPs or archive chains. Review omissions against the previous digest. Test restore and reproducibility with a staged candidate before replacing the last good copy. Retire superseded versions only after verifying coverage. Preserve unique inputs and published artifacts. Never delete cloud-synced data implicitly.
- At job end remove only owned, inactive regenerable temporary outputs, stale targets and redundant worktrees after verifying recovery. Keep shared caches for reuse. Record before/after free bytes and exceptions. No model relocation, no private data in logs.
<!-- LOCAL STORAGE RUNTIME 20261215 -->
- On this host run git research status before/after work. For a new discretionary large batch run git research admit ESTIMATED_PEAK_BYTES. Exit 75 means reuse, stream, shrink or defer until projected free space is at least 150 decimal GB. Aim for 300 GB before new copies. Keep ongoing science running. Do not evict models, external data, provenance or running environments.
- Run git research cargo check --locked, or replace check with test/build/run. This selects hash-verified exact REC/REI sources and shared targets. For a changed pin verify source and inputs first. Do not rewrite locks to work around missing inputs. Do not remove Cargo Git databases used as alternates.
- Claude Science and all other agents should reuse mounted sources. When isolation is needed use git research checkout LOCAL_REPO DEST REF PATH... . Inside the read-only Claude Science mount run python3 project/tools/research_checkout.py SOURCE DEST COMMIT PATH... from the writable work directory. Supply a local source or a GitHub HTTPS URL and full SHA. Reuse the same destination. Preserve edits, branch before modifying detached worktrees and avoid independent full clones.
- Use registered persistent MCP entry points. Let research-storage.timer handle idle uv maintenance. Never force a locked cache or stop a client for cleanup.
<!-- END LOCAL RESEARCH STORAGE 20261214 -->

## Solver result storage (local CPU diagnostics)

- Use `make benchmark` or `make preproduct-benchmark`. Set RESULTS to a local scope, SEED, RTOL, ATOL and STEPS as applicable. The two named JSON files are reference indexes. Use `python -m harness.tools.solver_views INDEX` for both plots and reports. Never copy the solver table into harness, scripts or report folders.
- Keep one immutable table and success receipt per identity in RESULTS/runs. Include the source tree and local changes, native executable, version, dependency manifests/locks, tools, inputs, method, tolerances, seed and options. Publish only after locked validation and atomic rename. Keep rejected, interrupted and damaged evidence under failures. Never count a reused timing as a fresh observation. Use INDEPENDENT=1 for independent numerical reproductions.
- Preserve existing raw outputs and release archives. Use `make package` for the local verified latest.zip. Additional inputs must be explicit project-relative files. Keep missing historical inputs until reviewed and retain the last good archive if validation fails. Before reclamation show owner, inactivity, regeneration evidence and estimated bytes. Never bulk clean, delete synced files, or retire active locks.
- Run `scripts/verify_preproduct.sh` with `PYTHONDONTWRITEBYTECODE=1` and AST syntax validation (never `compileall`, and never retain multi-GB `build-verify/wheel-test` virtualenvs duplicating `.venv`); respect `git research admit` deferral (`exit 75`) before discretionary CMake/CUDA verification rebuilds.
