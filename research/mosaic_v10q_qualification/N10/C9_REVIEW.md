# Whole-Branch Independent C9 Final Release Audit — `MOSAIC-V10Q-QUALIFICATION-20261226`

- **Branch / Range:** `review/production-qualification-20261226`, `eb55e391c6925fb2b515cce11d4f7c93c8ab27e3..5dabb1d1f3d5544b1a93eb349749578e46044a69` + `M10Q-N10` closeout (`EXECUTION_STATE.json`, `N10/`, `tests/test_v10q_release_decision.py`)
- **Auditor Subagent:** `602ca416-84b6-49ea-8bc8-89b6aee9d187` (Gemini, `TypeName="research"`, `Model="inherit"`, strictly read-only)
- **Overall Verdict:** **`PASS_WITH_MINOR_NOTES`**
- **Severity Counts:** **`CRITICAL`: 0 | `HIGH`: 0 | `MEDIUM`: 2 (both resolved) | `LOW`: 4 (3 resolved/clarified, 1 deferred to preserve empty diff vs packaged `5dabb1d`)**

## Findings & Resolutions

1. **`MEDIUM-1` — Shallow-clone CI break in `tests/test_v10q_release_decision.py` + `.github/workflows/ci.yml` (`fetch-depth: 1`):**
   - **Resolved without editing `.github/`:** Updated `tests/test_v10q_release_decision.py` to check `git cat-file -e <src_commit>^{commit}` and `git rev-parse --is-shallow-repository`, skipping only the `git diff <src_commit>` / tree-lookup assertions on shallow checkouts where the commit object is absent, and failing closed on full checkouts. In the next packaging round, set `fetch-depth: 0` in `.github/workflows/ci.yml`.
2. **`MEDIUM-2` — Truncated 63-char SHA-256 typo in `N10/PACKAGE_VERIFICATION.json:10` (`source_commit_file_sha256`):**
   - **Resolved:** Corrected to the exact 64-char SHA-256 of `N10/SOURCE_COMMIT` (`8fcc2c793c6608f61c2a1b5e6fb31d0f3c41c5e86a40b476039eabd9a919edbc`). Added recursive `[0-9a-f]{64}` validation and `logs/*.sha256` equality checks in `tests/test_v10q_release_decision.py`.
3. **`LOW-1` — Inverted `dlopen` search-order description in `N10/PACKAGE_VERIFICATION.json`:**
   - **Resolved:** Verified `cpp/cowork/companion_loader.cpp:180-192` (`try_load_nvrtc_candidate` checks `weaveode/libmosaic_nvrtc_fast.so` first and `mosaic_ode/libmosaic_nvrtc_fast.so` second, keeping only the first error in `err_buf`) and updated the note verbatim.
4. **`LOW-2` — `README.md:13` phrasing (`22/22` negative controls caught vs `20` corruptions caught + `2` sub-threshold passing controls):**
   - **Deferred intentionally** to the next doc-updating commit so `git diff 5dabb1d1f3d5544b1a93eb349749578e46044a69 -- README.md` stays empty for the packaged candidate. `RELEASE_DECISION.json` and `N03/NODE_CLOSEOUT.json` already report the exact `20/20 + 2/2` split.
5. **`LOW-3` — Minor log/metadata provenance notes in `N10/`:**
   - **Partially resolved now, remainder noted for future `N10` runs:** Persisted `N10/HOST_CHECK.json` (`loadavg` `9.78/14.04/14.41`, `0` competing GPU apps), clarified serial-arm (`158.791-193.186 ms`) vs overlap-arm (`155.889-186.426 ms`) `workspace_create` ranges in `RELEASE_DECISION.json`. Noted verbatim that `lifecycle_cp311.log` / `lifecycle_cp313.log` omit env-mutation and post-reinstall solve printouts, `build_cp311.log` / `build_cp313.log` omit `HEAD` headers (both postdate `5dabb1d` with 0 warnings/errors), `lifecycle_cp312_cpu.log` executed overflow/uninstall assertions silently without printing them, and `lifecycle_cp312_gpu.log` printed `nvrtc_backend=None` because `MosaicIvpResult` exposes `gpu_used` rather than `backend`.
6. **`LOW-4` — Assertion blind spots in `tests/test_v10q_release_decision.py`:**
   - **Resolved:** Added cross-checks against `N03/ORACLE_SUMMARY.json`, `N04/BATTERY.json`, `N05/DEVICE.json`, `N06/OVERLAP_CONTINUITY.json`, `N10/SOURCE_COMMIT`, `N10/logs/*.sha256`, `packaged_source_tree`, 100% `N10/SHA256SUMS` file coverage, and `validate_mosaic_v10q.main()` lock checksums.

## Verified-Clean Highlights
- Frozen `SSOT_QUALIFICATION.json`, `benchmarks/qualification.py`, `research/mosaic_v10{,r_promote,p_prodgrade}/`, and `docs/ssot/mosaic-v1.0q-qualification-20261226/` unchanged (`11/11` and `14/14` SHA256SUMS OK); `AGENTS.md` unstaged block preserved.
- `v10q` `N01..N10` `SHA256SUMS` verified with 100% file coverage; `0` binary files committed in `eb55e39..5dabb1d`.
- Consistent **`HOLD`** decision (`production_eligible: false`, no tag/main-merge/publish, historical `SCOPED_RC` preserved without inheritance, `false_acceptances=None` preserved, `0/360` cold confirmation processes run, `29,901/29,901` audited steps with `0` false acceptances).
- `git diff 5dabb1d1f3d5544b1a93eb349749578e46044a69` across all packaged code/doc/CI directories is empty.
