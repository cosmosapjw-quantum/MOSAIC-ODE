# C9 Independent Adversarial Review — `M10Q-N05` (`device_evidence`)

- **Auditor Subagent:** `76ce2d54-52d8-4be7-9d8d-2c6e0194b977` (Gemini, `TypeName="research"`, `Model="inherit"`)
- **Initial Verdict:** `BLOCK` (`1 High`, `4 Medium`, `1 Low` — all resolved prior to closeout)
- **Targeted Re-Audit Verdict:** **`PASS_WITH_MINOR_NOTES`** (`0 Critical`, `0 High`, `0 Medium`, `3 Low` non-blocking notes)
- **Base Commit:** `e534045621216f129c29b3445e5f3c9d15329441`

## Findings Closed During Remediation

1. **`[HIGH-1]` Companion reload/recovery evidence & hardcoded literal:** Added `logs/companion_runtime_reload.log` exercising live `dlopen -> probe/ABI -> dlclose -> reload` (`2/2` each) for `libmosaic_gpu.so`, `libmosaic_cuda_fast.so`, and `libmosaic_nvrtc_fast.so`, missing/corrupt ELF rejection (`2/2`), and `tests/test_v10q_build_identity.py` (`5/5`). Parsed live in `benchmarks/run_v10q_device_evidence.py`. Documented `libmosaic_gpu.so` (`154` symbols, `required_symbol=mosaic_gpu_arena_probe`) in `logs/companion_elf_abi.log`.
2. **`[MEDIUM-1]` Weak live CUDA-graph parity test:** Split `tests/test_v10q_device_evidence.py` into `test_n05_cuda_fast_elf_symbols_and_no_leak` and a real live `test_n05_cuda_graph_disable_env_parity_live` (2 subprocesses, `MOSAIC_DISABLE_CUDA_GRAPH=0` vs `1`, `ctypes` `epoch_run`, asserting `graph_used=1/host_launches=1` vs `0/16` and 0-bit identical outputs). Passed `5/5`.
3. **`[MEDIUM-2]` Undisclosed sanitizer gaps, mixed `.so` provenance, CUPTI scope:** Added `logs/gpu_identity.log` (parsed live), `library_provenance_note`, per-run `cuda_fast_sha_note` (`final:de6e9349...` on the 7 rerun targets vs 11 unchanged-TU runs), explicit `unmeasured_sanitizer_cells` (5 categories), scoped `cupti_scope_note` (`arena_nvrtc_parity --profile` only), `pointer_stability_verified_paths` (noting `closed_loop_jfnk` lacks a counter), and `cpu_asan_ubsan_lsan.scope` (CPU-only build).
4. **`[MEDIUM-3]` Global `cudaFuncSetAttribute` lowering bug:** Fixed `cuda/device_trajectory_kernels.cu` (`TrajectoryDeviceWorkspace` ctor) with per-device monotonic `std::atomic<std::size_t>` tracking always requesting `min(avail, kTrajDynSmemPcrMaxBlocks * 3 * sizeof(Mat2))` and calling `(void)cudaGetLastError()` on failure. Verified `DESCENDING_WS_OK` (`create(2048)->create(1024)->launch(2048) coop=0 blocks=1`) and re-ran all 7 affected sequential `compute-sanitizer` targets (`0 errors / 0 hazards`).
5. **`[MEDIUM-4]` & `[LOW-1]` Oracle SHA provenance & aggregator hardening:** Recorded persistent `ledger_sha256`/`ledger_bytes`/`replay_api` in `logs/step_oracle_gpu.json` (`9/9`, `1,402` steps, `0` false acceptances); asserted `pcr_on == pcr_off`; strengthened `--verify` to validate raw sanitizer summary lines, reload log, and `build-cuda-verify` SHA256s; removed dead ternary; added `nvrtc_fast_ode.trajectory_lines` to `PARITY_ULP.json`.

## Remaining Non-Blocking Minor Notes (`Low`)

1. `g_dyn_smem_cap_per_dev` resets on `dlclose`+reload, but an in-process `cudaDeviceReset()` without `dlclose` would clear driver attributes while leaving the cached atomic stale.
2. `logs/sanitizer_*_graph_stream_check*.log` omit `# loaded_cuda_fast_sha256=...` headers (file mtimes confirm post-rebuild execution against `de6e9349...`).
3. `verify_artifacts()` checks `len(ledger_sha256) == 64` rather than cross-checking `DEVICE.json` oracle entries against `logs/step_oracle_gpu.json`.
