# MOSAIC-ODE Validation Matrix

| Layer | Required checks | Bootstrap status target |
|---|---|---|
| C ABI | build, smoke, invalid input | pass |
| Python facade | import, legacy identity | pass |
| Classical ODE | DOPRI5/BDF1/Rosenbrock analytic checks | pass |
| Vector native | vector BDF1 residual scoring parity | pass |
| Window solve | sequential discrete-root equivalence | pass where implemented |
| Homotopy | regular path, simple fold, function-only telemetry | pass |
| Topology | H0 components, H1 circle regression | pass |
| EESS | component preservation, bounded state transport | pass |
| Online learning | cold start, bounded update, rollback | pass |
| Integrated vector slice | certified vector BDF1 root | pass |
| CUDA source | contract/source presence and CPU parity design | source-only unless CUDA available |
| CUDA execution | build + GPU parity + timing | pass for build/LibTorch-CUDA bridge on sm_86; solver kernels in M10-N03..N10 |
| LibTorch + CUDA 13.5 bridge | `weaveode_cuda` + `weaveode_nvrtc` + `libtorch_bridge_smoke` | pass when CUDA + LibTorch available |
| V1.0 finite DAG SSOT | `render_mosaic_v10_plan.py --check` + `validate_mosaic_v10_plan.py --require-repo` | pass (`HOLD` immutable) |
| V1.0r remediation DAG SSOT | `validate_mosaic_v10r_plan.py --require-repo` + `test_v10r_closeout.py` | pass (`DAG_CLOSED`, `SCOPED_RC` immutable) |
| V1.0p prodgrade DAG SSOT | `validate_mosaic_v10p_plan.py --require-repo` + `test_v10p_closeout.py` | pass (`DAG_CLOSED`, `SCOPED_RC`, `automatic_next_versions=0`) |
| GPU performance | single-IVP crossover including overhead | cold `180/180` strict `matching()` (`shared_host`, `gpu_pairs=0`, `0.9764x`); warm device-resident `180/180` (`1.0902x [1.0804, 1.1013]`: `allen_cahn 3.8411x`, `gray_scott 1.3183x`, `brusselator` clipped `0.5282x`); high-dim crossover up to `4.30x` PCR / `5.83x` Bruss / `5.03x` GS / `9.89x` AC |
| Full sanitizer & wheel smoke | `ASan/UBSan` + `compute-sanitizer` + isolated `python -I` 3-lib GPU wheel | pass (`10/10` ASan, `21/21` `memcheck`/`racecheck`/`synccheck` `0` errors/hazards, `WHEEL_SMOKE=PASS` at `cbee565`, `ENV_MUTATION_CHECK=ZERO`) |
| DAE | no mainline claim | research-only |
| Packaging | harness validator, `latest.zip` SHA-256 manifest & staged restore verify | pass |
