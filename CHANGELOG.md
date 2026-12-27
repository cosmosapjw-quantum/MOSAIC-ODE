# Changelog

## 0.2.0a0 — 2026-12-27 — Qualification follow-up (`MOSAIC-V10Q-QUALIFICATION-20261226`, `HOLD`)

- **Independent FP64 step oracle (`M10Q-N03`):** Added `benchmarks/step_oracle.py`, `include/mosaic_ode/step_audit_jsonl.hpp`, `MOSAIC_TRAJ_FLAG_AUDIT_STEPS`, and `copy_audit_steps_host`; unaudited paths emit `false_acceptances: null`. Caught and fixed stale-Jacobian Newton early stopping in `BdfNordsieckWorkspace` (20-step refresh + residual/step stopping check).
- **API & event hardening (`M10Q-N02`):** Enforced zero silent ignores across 7 methods × 3 routes (`21`-cell `API_MATRIX.json`), single `t0` event ownership, halving outgoing-sign probe, strict step boundary checks, clamped default `event.tol`, and early `require_gpu` abort.
- **Numerical battery & exact-`h` fixes (`M10Q-N04`):** Added `benchmarks/run_v10q_battery.py` (`12/12` passed, `24,636` audited steps, `0` false acceptances, dyadic fixed-`h` orders `DOPRI5 5.0033`, `TSIT5 4.9403`, `RODAS5P 5.0240`); fixed exact-`h` audit logging in `rodas5p_causal.cpp` and `bdf_nordsieck.cpp`.
- **CUDA `sm_86` device & sanitizers (`M10Q-N05`):** Added opt-in single-CTA dynamic shared-memory PCR kernel `rodas5p_brusselator_traj_dyn_smem_kernel` (`n=1024, 2048`) with monotonic per-device `cudaFuncSetAttribute`; fixed `PdeStepStats` `0x20` tail padding (`reserved_pad{0}` + `cudaMemsetAsync`, `initcheck: 0 errors`), `s_ctrl.accepted_steps` WAR race in single-CTA PCR kernels (`racecheck: 0 hazards`), exact stage `h` in CUDA `audit_meta`, and `MOSAIC_DISABLE_CUDA_GRAPH=1` parity guards (`18/18` sequential `compute-sanitizer` passed, `9/9` GPU `step_oracle` replays / `1,402` steps / `0` false acceptances, 3-companion runtime reload `2/2` each).
- **Disjoint cost envelope, pre-Branch-B hardening & cold-init profile (`M10Q-N06`–`N09`):** Added `--cal-case 0..3` and `--cold-mode overlap-cowork` concurrent CPU-prefix + async-GPU-init handoff in `benchmarks/cohort_cowork_v10p.cpp` (`4/4` mid-trajectory handoffs, `splice_gap = (0.0, 0.0)`, `1,337` stitched steps, `0` false acceptances). Resolved all `N06` C9 pre-Branch-B items (`M1` route-symmetric `RODAS5P_BANDED` clipped stepping with 0-bit parity, `L1` `ThreadJoinGuard`, `L2` telemetry flags, `L3` `total_st` truncation guard, `L4` delta-accounted GPU suffix failure -> real-LTE CPU resume fallback across `2/2` routes / `754` stitched steps / `0` false acceptances, `L5` mutually-exclusive CLI rejection, `L6` non-mutating host dicts). Added `benchmarks/profile_v10q_cold_cuda_init.py` -> `COLD_INIT_PROFILE.json` (`first_workspace_create` `160.6–164.4 ms` vs same-PID `second` `0.09–0.20 ms`, `99.9%` CUDA primary context + `cuInit`) and set `fetch-depth: 0` in `.github/workflows/ci.yml`. Kept `M10Q-N06`–`N09` `blocked` under `shared_host` (`loadavg` `7.03 / 10.01 >= 1.0`, `0/360` cold confirmation processes run, no `POLICY.json` frozen).
- **Release decision (`M10Q-N10`):** Final qualification verdict remains **`HOLD`** (no merge to `main`, no git tag, no package publication; historical `SCOPED_RC` records preserved untouched).

## 0.2.0a0 — 2026-08-17 — Integrated pre-product bootstrap

- Adopted the MOSAIC-ODE project identity while preserving the validated `weaveode` implementation namespace during bootstrap.
- Added canonical `mosaic_ode` Python facade.
- Added vector BDF1 native residual scoring through C ABI/C++/NumPy extension.
- Added a vector integrated candidate pipeline combining native scoring, EESS/topology, homotopy, online adaptation, and original residual validation.
- Added CPU CandidateBundle reference structure.
- Expanded CUDA source plane for device-resident speculation, topology H0 primitives, low-rank online proposals, multi-vector operations, NVRTC compilation hooks, and graph-control preparation.
- Added integrated harness, repository-local skills, bootstrap manifest, validation scripts, and CI skeleton.
- Kept DAE support research-only and retained all GPU performance claims as unverified until executed on CUDA hardware.
