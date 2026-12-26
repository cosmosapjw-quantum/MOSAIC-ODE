# MOSAIC-ODE Integrated pre-Product

MOSAIC-ODE is a **GPU-assisted, topology-aware, online-adaptive integrated ODE solver** in pre-product bootstrap form.

**Production review · HOLD.** The later [v1.0p closeout](research/mosaic_v10p_prodgrade/N06/RELEASE_REPORT_KO.md)
recorded a scoped release candidate. The [independent review](research/mosaic_v10q_qualification/RELEASE_REVIEW_KO.md)
found that the frozen cost model admits no cold GPU cell and the historical step-audit coverage is unknown.
See the [ten-node qualification plan](docs/ssot/mosaic-v1.0q-qualification-20261226/DEVELOPMENT_PLAN_KO.md),
[machine pointer](SSOT_QUALIFICATION.json) and [local handoff](docs/ssot/mosaic-v1.0q-qualification-20261226/HANDOFF_KO.md).
Run `python3 -B -m benchmarks.review_cold_policy` for a read-only replay.
The public `solve_ivp` returns `false_acceptances=None` without an independent audit.
Set `MOSAIC_REQUIRE_CUDA=1` when device coverage is mandatory.

The [12-node v1.0 evaluation](SSOT.md) closed with a **HOLD** decision. [N03–N10](research/mosaic_v10/N12/SUPPORT_MATRIX.json) cover bounded CUDA and CPU experiments. [N11](research/mosaic_v10/N11/QUALIFICATION_REPORT_KO.md) recorded 12 CPU trajectories and no eligible cold pairs. The [N12 package](research/mosaic_v10/N12/RELEASE_REPORT_KO.md) remains a local 0.2.0a0 research build.

Production qualification requires a [cold single-IVP comparison](docs/ssot/mosaic-v1.0-prod-20261214/VALIDATION_PROTOCOL.md#cold-single-ivp) against a CPU-only baseline on Brusselator, Gray–Scott and Allen–Cahn. Initialization and JIT are included. No release speedup has been established.

The project is deliberately integration-first: it combines mature classical numerical methods with a residual-first multi-scope formulation, topology-aware EESS, homotopy/branch tracking, current-IVP online learning, and single-IVP GPU internal speculation. The experimental modules are not allowed to bypass the original numerical residual/error gate.

This repository descends from the verified WeaveODE Integrated V0 coding loop. The implementation namespace `weaveode` remains temporarily available for compatibility, while new Python code should import `mosaic_ode`.

## What is already executable

- C ABI v2 capability and derivative permission queries, guarded residuals and work counters, with legacy v1 compatibility.
- Native CPU portfolio with persistent DOPRI5/TSIT5 sessions, Lawson, Magnus, RODAS5P and variable-order BDF1–5. The Python callback path remains available for research.
- CPython/NumPy native extension.
- Adaptive Dormand–Prince 5(4), BDF1, Rosenbrock–Euler, exponential midpoint.
- Explicit-J, finite-difference, and matrix-free JVP Newton paths.
- Short all-at-once BDF1 window solve.
- Persistent finite EESS state.
- H0/H1 small-cloud topology and merge profiles.
- Regular continuation, pseudo-arclength fold traversal, strict function-only scalar continuation.
- Cold-start current-IVP low-rank online adapter.
- Scalar integrated BDF1 vertical slice.
- Vector-native BDF1 candidate scoring and vector integrated candidate/homotopy pipeline.
- CUDA C++ source plane for device-resident candidate bundles, fused vector scoring, H0 label propagation, low-rank proposals, multi-vector primitives, runtime NVRTC hooks, and future graph control.

## What is not claimed yet

- The LibTorch/CUDA bridge smoke test covers interoperability. End-to-end speedup awaits qualification.
- No production-grade universal variable-order BDF implementation.
- No calibrated Bayesian uncertainty claim.
- No broad DAE production support; DAE work is research-only.
- No claim that persistent homology implies homotopy equivalence.

## Quick start

```bash
./scripts/bootstrap.sh
./scripts/verify_preproduct.sh
```

or manually:

```bash
python3 setup.py build_ext --inplace
PYTHONPATH=src:. pytest -q
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Minimal canonical import:

```python
import mosaic_ode
print(mosaic_ode.__project_name__)
```

## Repository map

- `src/weaveode/`: validated implementation lineage.
- `src/mosaic_ode/`: canonical pre-product Python facade.
- `include/weaveode/`, `cpp/`: C ABI and C++ numerical core.
- `cuda/`: optional CUDA C++ device plane.
- `harness/`: integrated research/coding workflow and state.
- `.agents/skills/`: repository-local agent skills.
- `docs/design/`: canonical product/numerical design.
- `docs/architecture/`: focused subsystem contracts.
- `bootstrap/`: GitHub/bootstrap metadata.

## Development principles

1. Residual equations precede scalar losses.
2. ODE is mainline; DAE is research scope.
3. Topology is core but does not accept steps.
4. Online learning must work from current-IVP evidence without requiring pretrained solver weights.
5. GPU value is sought through internal single-IVP candidate/path parallelism and shared work.
6. Weak isolated modules are not removed before selected interaction experiments are completed.
7. Performance claims include training/adaptation, JIT, launch, transfer, synchronization, and fallback cost.

Read `AGENTS.md` and `docs/design/MOSAIC_ODE_INTEGRATED_PREPRODUCT_DESIGN.md` before substantial development.
