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
| V1.0 finite DAG SSOT | `render_mosaic_v10_plan.py --check` + `validate_mosaic_v10_plan.py --require-repo` | pass |
| GPU performance | single-IVP crossover including overhead | not claimed until M10-N11 |
| DAE | no mainline claim | research-only |
| Packaging | harness validator, `latest.zip` SHA-256 manifest & staged restore verify | pass |
