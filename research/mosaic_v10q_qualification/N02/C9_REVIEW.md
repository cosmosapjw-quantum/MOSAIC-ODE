# M10Q-N02 Independent C9 Adversarial Review & Resolution Record

- **Plan:** `MOSAIC-V10Q-QUALIFICATION-20261226`
- **Node:** `M10Q-N02` (`api_contract`)
- **Base SHA:** `79b621cd7d29e03590dc8c2daa7d356f7f09806e`
- **Independent Reviewer:** `5c179e90-cf2e-4202-a212-41961ffba349` (`research`, Gemini `Model="inherit"`)
- **Initial Verdict:** `NEEDS_MORE_EVIDENCE` (0 Critical, 3 High, 3 Medium, 5 Low)
- **Post-Fix Status:** All 3 High findings + Medium #4 + actionable parts of #5/#6/#7 resolved and regression-tested in `tests/test_v10q_api_contract.py`.

## Finding-by-Finding Resolution

### High Findings
1. **Default `event.tol=1e-13` aborted refined events when `t > 112.59`:**
   - Fixed in `cpp/integrators/poly_session.cpp` (`brent_dekker_refine`): clamp `eff_t_tol = max(req_tol, min_fp64_tol)` for resolvable intervals while returning `MOSAIC_NUMERICAL_FAILURE` when `min_fp64_tol >= 0.01 * max(1.0, span)` (e.g. `t ~ 1e15`).
   - Added explicit diagnostic message for `status == 2` with events in `src/mosaic_ode/api.py`.
   - Regression test: `t=150.0` succeeds (`|t_ev - 150.0| <= 1e-11`), `t=1e15` fails diagnostically.
2. **Duplicate `t0` in `res.t`/`res.y` on `t0` terminal event with `t_eval=None`:**
   - Fixed in `cpp/python_module.cpp` (`run_poly_session_core`) by guarding the terminal-event push with `else if (t_term > prev_t)`.
   - Residual note: `PolyAutoSession` evaluates the first step before running `initial_events_checked_`, so an RHS that returns `NaN` for `t > t0` fails before `t0` event check.
3. **Cross-route silent ignores of unsupported kwargs:**
   - Rejected `case_id` combined with `fun` or `rhs_expr`, `lib_path` outside `case_id`, `nvrtc_lib_path`/`cache_dir` outside `rhs_expr`, `params`/`stencil` outside `rhs_expr`, `lawson_blocks`/`lawson_residual` outside `LAWSON`, `coupling_mode` non-default outside `case_id`, `prefer_bdf_for_stiff=True` outside callback polyalgorithm, `jvp` on PolySession routes (`AUTO`/`DOPRI5`/`TSIT5`/`RODAS5P`/`BDF`), `time_derivative` on `JFNK`, vector `atol` and derivative callbacks on `rhs_expr` and `LAWSON`.
   - Forwarded `is_autonomous` to `py_solve_rhs_expr` (`cpp/python_module.cpp`).
   - Tightened `case_id` uniform `t_eval` check to `atol=1e-14 * max(1, span)`.
   - Documented pure-linear `LAWSON` step-control kwargs honestly in `API_MATRIX.json`.

### Medium Findings
4. **Fuzzy `t_sched` boundary in `solve_ast_jfnk_cpu`:**
   - Removed `+ 1.0e-15 * max(1, |t_end|)` at `cpp/python_module.cpp:2691` for strict `(t_prev, t_curr]` ownership matching `PolySession`. Regression-tested with `nextafter(0.25, +-inf)`.
5. **Event edge-case details:**
   - Fixed `t0` outgoing-sign probe in `cpp/integrators/poly_session.cpp` to halve `th_p` up to 16 times while `outgoing == 0.0` (instead of jumping past a root at `1/8`).
   - Added `min_fp64_tol >= 0.01 * max(1, h)` check in `_solve_jfnk_python` so dyadic `1e15` roots also raise `ValueError`.
   - Documented step-edge `gb == 0` tangential classification caveat in `API_MATRIX.json`.
6. **Build freshness & artifact completeness:**
   - Python `3.12` `_native`, `build-verify`, and `build-cuda-verify` rebuilt from current source; `cpython-311` and `cpython-313` wheels will be freshly built from `HEAD` in `M10Q-N10`.

### Low Findings
7. `max_steps` exhaustion with `dense_output=True` now returns `sol=None` (instead of uncallable `MosaicDenseOutput(completed=False)`).
8. `py_bridge_event` rejects non-scalar arrays (incl. length-1) and non-finite values; `raw _native_core.solve_ivp_mosaic` literal `false_acceptances=0` is never propagated through `solve_ivp` (`false_acceptances=None` across all 4 public paths).
