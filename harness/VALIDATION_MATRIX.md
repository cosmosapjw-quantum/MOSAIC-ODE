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
| V1.0r remediation DAG SSOT | `validate_mosaic_v10r_plan.py --require-repo` + `test_v10r_closeout.py` | pass (`DAG_CLOSED`, `SCOPED_RC`) |
| GPU performance | single-IVP crossover including overhead | cold `gpu_pairs=0` (`cold_gpu_speedup_claim=false`); warm Brusselator GPU PCR crossover at `n=4096` (`1.077x` 1-step) / `n=8192` (`1.988x` 10-step) / `n=16384` (`3.136x`, `diagnostic_only`, `shared_host`) |
| Full sanitizer & wheel smoke | `ASan/UBSan` + `compute-sanitizer` + isolated `python -I` GPU wheel | pass (`5/5` ASan, `16/16` `compute-sanitizer`, `WHEEL_SMOKE=PASS` at `6a55530`) |
| DAE | no mainline claim | research-only |
| Packaging | harness validator, `latest.zip` SHA-256 manifest & staged restore verify | pass |
