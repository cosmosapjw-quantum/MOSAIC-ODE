# FAILURE_LOG

Known negative result inherited from Integrated V0:

- On the easy scalar BDF1 `y'=y^2` benchmark, the fully integrated path was correct but consumed much more abstract work than the direct backbone.
- This does not invalidate integration; it motivates vector/repeated-step benchmarks, state transport, shared linearization, fused kernels, and device residency.

Known unverified area:

- CUDA execution is not validated in the current environment unless an NVIDIA toolchain/device is later detected.

Resolved bootstrap defects found during independent review:

- wheel metadata initially omitted runtime NumPy/SciPy/PyTorch dependencies; fixed and wheel-smoke verified;
- `git archive` packaging initially allowed a dirty worktree and silently omitted uncommitted source; replaced on 2026-12-24 for local backups by `scripts/backup.py` (`latest.zip`, manifest-verified, staged restore check, preserving previous evidence hashes; versioned releases remain separate via `scripts/package_release_v1.sh`);
- vector EESS population initially persisted rejected-step candidate state and did not transport with predictor drift; transport and rollback semantics are now tested.

Audited `M10-N11` / `M10-N12` `HOLD` findings (`371bd47`, 2026-12-21):

- `0/180` eligible cold single-IVP AB/BA pairs were recorded (`cold_pairs.jsonl` intentionally empty; no dedicated-host calibrated comparison policy or `512–4096`-dim automatic GPU route existed).
- Two uncalibrated `Brusselator` confirmation cells at `tau = 1e-8` missed max WRMS (`1.1208e-8` at `n=512`, `1.1195e-8` at `n=2048`) while `benchmarks/cohort_cpu.cpp` reset `Rodas5pWorkspace::configure()` 100 times per trajectory (dropping step-size history and reallocating workspaces).
- `N04`–`N10` CUDA prototypes carried micro-slice scope limits (`N04` 2-state Jacobian probe, `N05` BDF1 `dim <= 3` / scalar Riccati sweep, `N06` preprojected 2–4D clouds, `N07` analytical fold/pitchfork normal forms, `N08` dense `n <= 16, K <= 4`, `N09` scalar backward Euler FP32 proposals, `N10` scalar step-doubling CUDA graph).
- Four mandatory native factorial interaction combinations (`BWM`, `BGETH`, `BGETHMW`, `BAGETHMW`) lacked a shared native trajectory driver (`unavailable` in `INTERACTION_LEDGER.json`).

Additional post-closeout diagnostic observation (2026-12-25, separate from audited `371bd47` record):

- `/usr/bin/time -f "elapsed=%e" ./build-cuda-verify/weaveode_graph_epoch` (with `libtorch_cuda.so` `DT_NEEDED`, NVIDIA GeForce RTX 3070 Ti) measured `1.50 s` wall elapsed vs `10.8–245 ms` confirmation IVP CPU runtimes in `research/mosaic_v10/N11/cpu_diagnostic.jsonl`, motivating pre-CUDA abstention / lazy companion isolation for cold single-IVP competitiveness.
