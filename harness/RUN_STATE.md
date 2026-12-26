# RUN_STATE

Current stage: `v1.0p-M10P-N02-completed-ready-for-M10P-N03`

Frozen v1.0 SSOT: `MOSAIC-V10-PROD-20261214` (`SSOT.json`, `docs/ssot/mosaic-v1.0-prod-20261214/DAG.json`) — **`DAG_CLOSED` / `release_decision: HOLD`** at commit `371bd47` (2026-12-21, integrity verified by `tests/test_v10_closeout.py`; do not modify).
Local diagnostics & storage: provenance-keyed diagnostic result store (`benchmarks/result_store.py`), read-only report/SVG renderer (`harness/tools/solver_views.py`), non-recursive verified `latest.zip` backup (`scripts/backup.py`), and `git research admit` + `PYTHONDONTWRITEBYTECODE=1` verification guard (`scripts/verify_preproduct.sh`).
Harness model policy (2026-12-25): **100% Gemini execution** (`Model="inherit"` subagents + host Gemini), replacing `Bonsai 2.5 27B` and all `127.0.0.1` local LLMs while preserving identical MOSAIC-ODE harness contracts and independent C9 review separation.
Active HOLD-remediation track: `MOSAIC-V10R-PROMOTE-20261225` (`SSOT_REMEDIATION.json`, `docs/ssot/mosaic-v1.0r-promote-20261225/`, execution ledger `research/mosaic_v10r_promote/EXECUTION_STATE.json`) — **`DAG_CLOSED` / `release_decision: SCOPED_RC`** (`automatic_next_versions = 0`, `next_node = null`, immutable; verified by `tests/test_v10r_closeout.py`).
Active production-grade upgrade track: `MOSAIC-V10P-PRODGRADE-20261226` (`SSOT_PRODGRADE.json`, `docs/ssot/mosaic-v1.0p-prodgrade-20261226/`, execution ledger `research/mosaic_v10p_prodgrade/EXECUTION_STATE.json`) — `M10P-N01`–`M10P-N06` (`topology_locked=true`, `new_nodes_permitted=false`, `automatic_next_versions=0`); `M10P-N01`, `M10P-N02` `achieved`, **`next_node = M10P-N03`** (`M10P-N04` also dependency-ready).

Current goals:

- keep frozen `MOSAIC-V10-PROD-20261214` ledger and `research/mosaic_v10/` SHA-256 hashes completely immutable;
- keep diagnostic result storage isolated from qualification timings and obey `git research admit` (`>= 150 GB` free floor);
- execute `MOSAIC-V10R-PROMOTE-20261225` (`M10R-N01`–`M10R-N06`) to resolve every audited `HOLD` blocker without weakening scientific residual/parity/matching contracts;
- preserve `VigilODE` polyalgorithmic capability/permission/routing/FRG guard/`WorkModel` architecture and LibTorch C++20/CUDA + custom CUDA/NVRTC co-execution;
- never claim unmeasured GPU speedups prior to matched-error cold single-IVP `180`-pair AB/BA qualification.
