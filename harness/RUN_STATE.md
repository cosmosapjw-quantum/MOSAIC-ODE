# RUN_STATE

Current stage: `v1.0r-M10R-N05-qualified_limited-ready-for-M10R-N06`

Frozen v1.0 SSOT: `MOSAIC-V10-PROD-20261214` (`SSOT.json`, `docs/ssot/mosaic-v1.0-prod-20261214/DAG.json`) — **`DAG_CLOSED` / `release_decision: HOLD`** at commit `371bd47` (2026-12-21, integrity verified by `tests/test_v10_closeout.py`; do not modify).
Local diagnostics & storage: provenance-keyed diagnostic result store (`benchmarks/result_store.py`), read-only report/SVG renderer (`harness/tools/solver_views.py`), non-recursive verified `latest.zip` backup (`scripts/backup.py`), and `git research admit` + `PYTHONDONTWRITEBYTECODE=1` verification guard (`scripts/verify_preproduct.sh`).
Harness model policy (2026-12-25): **100% Gemini execution** (`Model="inherit"` subagents + host Gemini), replacing `Bonsai 2.5 27B` and all `127.0.0.1` local LLMs while preserving identical MOSAIC-ODE harness contracts and independent C9 review separation.
Active HOLD-remediation track: `MOSAIC-V10R-PROMOTE-20261225` (`SSOT_REMEDIATION.json`, `docs/ssot/mosaic-v1.0r-promote-20261225/`, execution ledger `research/mosaic_v10r_promote/EXECUTION_STATE.json`); completed `M10R-N01` (`achieved`), `M10R-N02` (`qualified_limited`), `M10R-N03` (`qualified_limited`, ports: `full_dim_cuda_rodas5p_pcr`, `full_dim_window_preconditioner`, `--fmad=false`, `n=2..16384`), `M10R-N04` (`qualified_limited`, ports: `vector_reduced_topology_homotopy`, `vector_online_adapter_graph_epoch`, `--fmad=false`, `n=2..4096`), `M10R-N05` (`qualified_limited`, ports: `unified_native_factorial_driver`, `complete_l3_interaction_ledger`, `coupling_mode: shadow_sidecar_verified`, `unavailable: {}`, `policy_sha256: 7fd5d6f3246ce37a33a3b77acca34e6c8f85b74b402610075a4c3e1213a2a757`); **`next_node = M10R-N06`**.

Current goals:

- keep frozen `MOSAIC-V10-PROD-20261214` ledger and `research/mosaic_v10/` SHA-256 hashes completely immutable;
- keep diagnostic result storage isolated from qualification timings and obey `git research admit` (`>= 150 GB` free floor);
- execute `MOSAIC-V10R-PROMOTE-20261225` (`M10R-N01`–`M10R-N06`) to resolve every audited `HOLD` blocker without weakening scientific residual/parity/matching contracts;
- preserve `VigilODE` polyalgorithmic capability/permission/routing/FRG guard/`WorkModel` architecture and LibTorch C++20/CUDA + custom CUDA/NVRTC co-execution;
- never claim unmeasured GPU speedups prior to matched-error cold single-IVP `180`-pair AB/BA qualification.
