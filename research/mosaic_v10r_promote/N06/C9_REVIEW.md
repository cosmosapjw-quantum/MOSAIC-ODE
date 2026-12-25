# M10R-N06 Whole-Branch Adversarial C9 Promotion Review

**Auditor:** Isolated Gemini subagent (`b343e698-8a57-49d0-8e8a-88a99afe9a64`, `TypeName="research"`, `Model="inherit"`).
**Model Policy:** 100% Gemini execution — zero local LLMs, zero Bonsai 27B.
**Audited Snapshot Commit:** `6a5553099e1420e7209605aa391127348148b395` (`N06/SOURCE_COMMIT` matches identically).
**Audit Verdict:** **`PASS_WITH_MINOR_NOTES`** (zero blockers).
**Terminal `release_decision`:** **`SCOPED_RC`** (`PRODUCTION_RELEASE` ineligible because `cold_official["passed"] == false`).

## Gate Verification Summary

- **Frozen immutability (`DEFENDED`):** Zero edits to `SSOT.json`, `SSOT.md`, `docs/ssot/mosaic-v1.0-prod-20261214/*`, `research/mosaic_v10/*`, `benchmarks/cohort_cpu.cpp`, `benchmarks/qualification.py`, `docs/ssot/mosaic-v1.0r-promote-20261225/*`, or closed `N01..N05` evidence.
- **Hash & policy chain (`DEFENDED`):** `N01` (`fb8d4da7...`) -> `N05` (`7fd5d6f3...`) -> `N06` (`QUALIFICATION.json`, `SUPPORT_MATRIX.json` 19/19 evidence hashes, `N01..N05/NODE_CLOSEOUT.json` `artifacts_sha256`) all recompute exactly with zero mismatches.
- **Cold qualification (`DEFENDED`):** `benchmarks.qualification.assess(cold_rows) == QUALIFICATION.json["cold_official"]` (`passed=False`, `valid=0/180`, `host="shared_host"`, `360` unique OS procs, `abstentions_cpu_only=180/180`, `gpu_pairs=0`, `fallbacks=0`, `false_acceptances=0`). Accuracy bounds (`E+d<=tau, d<=tau/100, E-d>0`) pass `180/180`; all `45/180` `matching()` misses are `gray_scott 2048` where `|A-B|_max=0.0` and external `Radau`-vs-`BDF` disagreement (`d_l2=1.491e-11`, `d_wrms=1.726e-11`) is ~12% of `DOPRI5`'s ultra-small error (`E_l2=1.233–1.272e-10`), producing `(E+d)/(E-d)=1.2513..1.2750 > 1.25`. Non-`gray_scott` 9-cell diagnostic bootstrap: `0.9973`, CI95 `[0.9485, 1.0483]`.
- **Warm qualification & crossover (`DEFENDED`):** `90/90` warm Brusselator pairs execute closed-loop GPU PCR (`18,870` steps, `0` fallbacks, `0` false acceptances, `A/B=0.3592x`, CI95 `[0.3560, 0.3626]`). High-dim crossover confirmed (`n=4096` 1-step `1.077x`, `n=8192` 10-step `1.988x`, `n=16384` `3.102x` / `3.136x`, `pcr_fallback=0`, `pointer_stable=true`). External SciPy (`scipy 1.18.1`): `30/30` meet `tau`; `2/30` strictly matched (`brusselator 512/2048 tau=1e-4 Radau`: `3.958x` / `11.109x`).
- **ELF, sanitizers & relocatable wheel (`DEFENDED`):** `mosaic_cohort_cowork_v10r` has zero `libtorch`/`libcudart` `DT_NEEDED`; `libmosaic_cuda_fast.so` has zero `libtorch` and strictly 3 exported symbols; `asan_ubsan.log` `5/5 RC=0` (`8/8` CTest + `4/4` smokes); `device_suite.log` `16/16 RC=0`, `0` errors/hazards/warnings; `wheel_smoke.log` `WHEEL_SMOKE=PASS` (`SOURCE_COMMIT=6a5553099e1420e7209605aa391127348148b395`, auto-loaded without `MOSAIC_CUDA_FAST_LIB`, `CPU/GPU max_diff=4.130e-14`).

## Findings & Disposition

- **F1 (`MEDIUM`, `FIXED` in closeout):** Updated `RELEASE_REPORT_KO.md` per-cell warm ranges from `medA/medB` to exact `QUALIFICATION.json` `geomean_speedup` (`0.222–0.230x`, `0.566–0.575x`, `0.933–1.092x`).
- **F2 (`MEDIUM`, post-RC hardening backlog):** `benchmarks/cohort_cowork_v10r.cpp` secondary fallback uses `step_fixed` + hard-coded `wrms=0.9` if `rodas5p_brusselator_pcr_step_host` ever fails without completing internal CPU fallback (zero impact on N06 evidence since `pcr_fallbacks_total == 0`). Replace with real LTE norm check in post-RC hardening.
- **F3–F6 (`LOW`, non-blocking residuals):** `src/mosaic_ode/__init__.py` sets `os.environ["MOSAIC_CUDA_FAST_LIB"]` when bundled `.so` is present; wheel smoke reused `.venv` site on a host with system CUDA toolkit in `ldconfig` (fixed `wheel_smoke.log` permissions to `0644`); `scripts/package_release_v1.sh` doesn't yet assert `nm -D` 3-symbol export list in-script; `Rodas5pWorkspace::factor_banded_lu` leaves `cpu_bwd=0.0` (already disclosed).
- **Justification for `SCOPED_RC`:** Zero safety, accuracy, permission, sanitizer, wheel, ELF, or provenance defects exist across `M10R-N01`–`M10R-N06`. `PRODUCTION_RELEASE` awaits a dedicated-host 180-pair cold campaign passing `assess(cold_rows)` with `gpu_pairs > 0`, while all scope limits (`shared_host`, `gpu_pairs=0` cold gate, `45/180` `gray_scott` external-reference ratio, `shadow_sidecar_verified` in N05, `cold_gpu_speedup_claim=false`, `regular_mass=experimental`, `dae=research_only`) remain explicitly disclosed.
