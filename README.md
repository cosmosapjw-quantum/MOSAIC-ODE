# MOSAIC-ODE Integrated pre-Product

MOSAIC-ODE is a **GPU-assisted, topology-aware, online-adaptive integrated ODE solver** in pre-product bootstrap form.

**Current review · HOLD (2026-12-30).** Both archived calibrations admitted 0/12 cells. The new CPU probes are controls only. GPU verification for the revised code is outstanding. Start [S01 and S02](docs/ssot/mosaic-shared-20261230/DEVELOPMENT_PLAN_KO.md) on a shared host. Concurrent research may continue. No exclusive machine or fresh checkout is required. See the [audit](research/mosaic_shared_20261230/RELEASE_REVIEW_KO.md), [machine pointer](SSOT_SHARED.json), and [local handoff](docs/ssot/mosaic-shared-20261230/HANDOFF_KO.md). Run `python3 -B tools/validate_mosaic_shared.py --self-test` to check the new plan.

**Historical Q review · HOLD (`MOSAIC-V10Q-QUALIFICATION-20261226`).** Nodes `M10Q-N01`–`M10Q-N05` are `completed`/`achieved` (`build_identity`, `api_contract`, `step_oracle`, `numerical_battery`, `device_evidence`); **`M10Q-N06` is `completed`/`refuted_within_scope`** on the **dedicated host** (`N06/COST.json`, `loadavg 0.48/0.54 → 0.71/0.59`, `0` competing GPU apps, `108/108` accuracy-verified runs, `0/12` admissible under the frozen `0.8` margin, `12/12` `both` barrier). Per the `M10Q-N06` stop rule, `M10Q-N07`–`M10Q-N09` remain `blocked` by upstream scientific refutation (`0/360` cold confirmation processes executed; zero `POLICY.json`/`EXTERNAL.json`/`CAMPAIGN.json` issued), and `M10Q-N10` closes the finite DAG at **`HOLD` (`qualified_limited`)**. Historical [v1.0p](research/mosaic_v10p_prodgrade/N06/RELEASE_REPORT_KO.md) `SCOPED_RC` records are preserved unchanged and are **not** inherited as a production release certification.
See the [ten-node qualification plan](docs/ssot/mosaic-v1.0q-qualification-20261226/DEVELOPMENT_PLAN_KO.md),
[machine pointer](SSOT_QUALIFICATION.json), [historical handoff](docs/ssot/mosaic-v1.0q-qualification-20261226/HANDOFF_KO.md), and [N10 release decision](research/mosaic_v10q_qualification/N10/RELEASE_DECISION.json).

### Verified in `MOSAIC-V10Q-QUALIFICATION-20261226`

- **Build & multi-Python (`M10Q-N01`):** Clean Python `3.11`/`3.12`/`3.13` wheels and out-of-source imports, explicit `EXCLUDE_FROM_ALL` target `mosaic_cohort_cowork_v10p`, CPU CTest `10/10`, CUDA CTest `24/24`, `MOSAIC_REQUIRE_CUDA=1` fail-closed negative checks.
- **Public IVP API & events (`M10Q-N02`):** 21-cell support matrix (`7` methods × `3` routes) with zero silent ignores; strict `t_eval` boundaries, `t0` event ownership, clamped default `event.tol`, and `FUNCTION_ONLY` enforcement ([API_MATRIX.json](research/mosaic_v10q_qualification/N02/API_MATRIX.json)).
- **Independent FP64 step oracle (`M10Q-N03`):** Standalone `benchmarks.step_oracle` (`false_acceptances=None` when unaudited; `0` false acceptances across `2,529` `N03`, `24,636` `N04`, `1,402` `N05` GPU, and `1,337` `N06` overlap-stitched steps; `20/20` corruptions caught + `2/2` sub-threshold passing controls).
- **Numerical battery (`M10Q-N04`):** `12/12` live battery passing with dyadic fixed-`h` order `>= 4.8` (`DOPRI5 5.0033`, `TSIT5 4.9403`, `RODAS5P 5.0240`), Robertson conservation/positivity, Riccati events, and `12/12` PDE cells `d_ref <= tau/100` ([BATTERY.json](research/mosaic_v10q_qualification/N04/BATTERY.json)).
- **CUDA `sm_86` device & sanitizers (`M10Q-N05`):** Opt-in dynamic shared-memory PCR kernel (`n=1024, 2048` single-CTA), `<= 4 ULP` identical-input parity, `18/18` sequential `compute-sanitizer` runs (`memcheck` 6/6, `initcheck` 3/3, `racecheck` 4/4, `synccheck` 5/5 with `MOSAIC_DISABLE_CUDA_GRAPH=1` 0-bit parity), post-edit CPU `ASan+UBSan+LSan` `10/10` (`0` errors/`0` leaks), and 3 relocatable companion `.so` ELF/RPATH/reload/recovery checks ([DEVICE.json](research/mosaic_v10q_qualification/N05/DEVICE.json)).
- **Disjoint cost envelope, interaction/fault diagnostics & campaign runner (`M10Q-N06`–`N09`):** Complete `M10Q-N06` Branch B handler (LOCO 95% Student-`t` PI, `0.8` margin, bottleneck attribution), `LOW-D` CLI restriction, and `serial-gpu` `G_hi` timing fix; `4/4` mid-trajectory handoffs (`splice_gap = (0.0, 0.0)`, `1,337` stitched steps, `0` false acceptances), `M1` 0-bit symmetry (`136` steps), `2/2` GPU suffix failure -> real-LTE CPU resume fallbacks (`754` stitched steps, `0` false acceptances), and idle-GPU `COLD_INIT_PROFILE.json` (`99.9%` primary context + `cuInit`). Official **dedicated-host** `N06/COST.json` (`loadavg 0.48/0.54 → 0.71/0.59`, `0` competing GPU apps, `108/108` accuracy-verified runs, LOCO 95% Student-`t` PI primary 3-mode coverage **`100/108 = 92.59%` obs / `33/36 = 91.67%` cell medians**): **`0/12` admissible (`refuted_within_scope`)**, `12/12` `dominant_barrier = "both"` (`I_hi = 141.34–149.01 ms`, and `G_hi` alone `> 0.8 × C_lo` on every cell including `cal-3:1e-08` `4.22 vs 4.04 ms`). `pcr_rodas5p_1d` GPU slope is `3.08×` slower than CPU (`5.77e-4` vs `1.87e-4 ms/DOF-step`, `R²=0.99994`/`0.9979`); `erk2d_dense_halo` GPU slope is `0.50×` CPU (`3.76e-5` vs `7.45e-5`, `1.71 ms` intercept). Historical `COST_DIAGNOSTIC_CONTENDED.json` is preserved untouched. `M10Q-N07` diagnostic: `16×5` (`80/80`) runs, `16/16` exact bit-identical audit replays (`13,703` steps, `0` false acceptances, `0` unauthorized derivatives), `4/4` fault injections (`3,424` steps, `0` false acceptances), and `2/2` `MOSAIC_DERIV_FORBIDDEN` checks. `M10Q-N08` diagnostic & dedicated confirmation 15 AB/BA pair runner: `72/72` denominator (`matched=2`, `unmatched=22`, `failed=0`, `unavailable=48`, `0` speed ratios published). `M10Q-N09` dedicated campaign runner, live launcher & evidence join verified (`0/360` cold confirmation processes executed per `M10Q-N06` stop rule; zero `POLICY.json`/`EXTERNAL.json`/`CAMPAIGN.json` issued).

Run `python3 -B -m benchmarks.review_cold_policy` for a read-only replay of the frozen baseline review.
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
