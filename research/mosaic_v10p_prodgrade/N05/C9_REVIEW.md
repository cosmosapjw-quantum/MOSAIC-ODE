# M10P-N05 Independent Adversarial C9 Review

- **Reviewer:** `46626bd2-1121-4a97-8e24-70a80b2b4854` (isolated `research` subagent, Gemini `Model="inherit"`, zero local LLMs)
- **Plan / Node:** `MOSAIC-V10P-PRODGRADE-20261226` / `M10P-N05`
- **Base Commit:** `709a1eb263f170944b98124e9d9b3ec18a97d84a`
- **Final Verdict:** **`APPROVED`** (after Fix Round 1 resolving `HIGH-1..3`, `MEDIUM-4..8`, and 4 `LOW` findings)

## Verified Artifact
- `research/mosaic_v10p_prodgrade/N05/CANONICAL_BATTERY.json`: `257981b496337ad6b3d73ddb812b1cd14c2522dff7ef8b4ac3c14090bf1c6534` (exact match, with `git_commit`, `timestamp_utc`, `seed`, `binary_sha256`, and `chirped_auto_allow_fd`)

## Fix Round 1 Verification Matrix

| ID | Sev. | Final Status | Tag | Summary |
|---|---|---|---|---|
| **HIGH-1** | `HIGH` | **FIXED** | `DEFENDED` | Added explicit `subtract_generator` bool kwarg on `_native.solve_lawson` (`False` when `lawson_residual` given); default-omitted `residual_rhs=0` gives `err=1.78e-15`. |
| **HIGH-2** | `HIGH` | **FIXED** | `DEFENDED` | `py_solve_rhs_expr` derives `rows = traj_out.size() / dim` and matching truncated `t_ret` on mid-run failure (zero OOB / container-overflow read). |
| **HIGH-3** | `HIGH` | **FIXED** | `DEFENDED` | `full_verified` flag enforces N02-A4 `full_rhs` consistency check on the first active interval even when `t_eval[0] == t0` (length-1 `[t0]` safe). |
| **MEDIUM-4** | `MEDIUM` | **FIXED** | `DEFENDED` | Unmeasured `OdeResult` provenance fields (`max_backward_error`, `max_residual_wrms`, `false_acceptances`) emit `None` instead of hardcoded `0.0`/`0`. |
| **MEDIUM-5** | `MEDIUM` | **FIXED** | `DEFENDED` | `ev_seq` retained across `run_poly_session_core` and freed on all early-error/exit paths (generator `events` safe). |
| **MEDIUM-6** | `MEDIUM` | **FIXED** | `DEFENDED` | Rejects non-1D / empty `t_eval` with `ValueError` in `py_solve_lawson`. |
| **MEDIUM-7** | `MEDIUM` | **FIXED** | `DEFENDED` | Fail-closed `ValueError` for non-uniform `case_id` `t_eval`, `dense_output=True` with nonlinear `LAWSON`, and explicit `module_flags` on non-`case_id` routes. |
| **MEDIUM-8** | `MEDIUM` | **FIXED** | `DEFENDED` | `_solve_jfnk_python` event scan peeks `vals[k+2]` when `vb==0.0` (bounds-safe, rejects tangential zeros, locates exact interior node roots). |
| **LOW** | `LOW` | **FIXED** | `DEFENDED` | `py_solve_ivp_mosaic` copies `y0` before `Py_BEGIN_ALLOW_THREADS`; `try/catch(...)` wraps GIL-released blocks; `t_schedule` finiteness/bounds/monotonicity validated; unused `fake_pkg` removed; `chirped_auto_allow_fd` verified (`switches=0`). |

## Core Invariants Verified
- Zero `os.environ` mutation anywhere under `src/`.
- Pure native, CPU AST, and NVRTC GPU hot loops release the Python GIL (`53 / 10 / 164` 1 ms heartbeat ticks); callback mode keeps GIL held and propagates `PyErr_Occurred()`.
- Strict `FUNCTION_ONLY` enforcement (`0` derivative calls across Python & native paths).
- `setup.py` links `cpp/integrators/poly_session.cpp` and `cpp/cowork/rhs_ast.cpp` with zero required `libtorch` or CUDA for CPU-only wheels.
- Zero edits to frozen `v1.0`, closed `v1.0r`, closed `M10P-N01..N04`, or `docs/ssot/*`.

## Non-Blocking Notes
- Direct `_native.solve_rhs_expr` with a strict sub-interval `t_schedule=[0.1, 0.9]` starts from `t_sched.front()` (`mosaic_ode.solve_ivp` always brackets with `[t0, ..., t_end]`).
- Direct `_native.solve_lawson` with `residual_rhs=None, full_rhs=fn` fails safely with `TypeError`.
