# M10Q-N03 Independent C9 Adversarial Review & Resolution Record

- **Plan:** `MOSAIC-V10Q-QUALIFICATION-20261226`
- **Node:** `M10Q-N03` (`step_oracle`)
- **Base SHA:** `9d3a3a3c69cb945810fde498d69948294dafcb86`
- **Independent Reviewer:** `bb24dd4c-ffc1-447c-9e94-66326f1bd57c` (`research`, Gemini `Model="inherit"`)
- **Initial Verdict:** `NEEDS_MORE_EVIDENCE` (0 Critical, 6 High, 4 Medium, 3 Low)
- **Post-Fix Verdict:** All 6 High + 4 Medium findings resolved + genuine `BdfNordsieckWorkspace` stale-Jacobian Newton stopping defect caught and fixed in C++20; **100% pass across 10 normal controls (`0` false acceptances) and all 14 negative controls**.

## Finding-by-Finding Resolution

### High Findings
1. **`native_factorial_driver.cpp` hardcoded `false_acceptances: 0` and omitted `traj_sha256`:**
   - Fixed in `benchmarks/native_factorial_driver.cpp` to emit `"false_acceptances": null`, `"audited_accept_count": 0`, `"audit_kind": "not_run"`, and FIPS 180-4 `"traj_sha256"`.
   - Updated `tests/test_v10p_factorial.py` and `tests/test_v10q_step_oracle.py` to assert `is None`, `audit_kind == "not_run"`, and plain-vs-audited `traj_sha256` equality for `native_closed_loop_jfnk_BAGETHMW`.
2. **`step_oracle.py` trusted solver-supplied `BDF` history/tolerance fields:**
   - Hardened `benchmarks/step_oracle.py` to require `y_pred`, `z1_post`, `err_or_delta`, reject forged `newton_tol > max_bdf_newton_tol_factor / (q + 1)`, verify `Z_post[1] == z1_post` and `Z_pred[0] == y_pred`, and chain `y_pred` across steps from the previous committed `Z_post` (Pascal prediction + step-ratio rescale).
   - **Real solver bug uncovered by this hardening:** On stiff Robertson (`test_oracle_bdf_variable_order_normal`), 9/180 steps had true fresh-Jacobian Newton defect `0.041..0.145` (vs `newton_tol = 0.01667`, up to `66%` of `wrms_lte`). Root cause: `BdfNordsieckWorkspace` never expired `jac_valid_` (`3` Jacobian evals across `180` steps; frozen for `78` steps), and `solve_newton_corrector` allowed early exit with `step_norm = 0.152 > newton_tol` via transient `est_err`. Fixed in `include/mosaic_ode/poly_backbone.hpp` and `cpp/integrators/bdf_nordsieck.cpp`: expire `jac_valid_` after `20` accepted steps, require `step_norm <= 0.5 * newton_tol` on `iter == 0` when stale, and require `step_norm <= newton_tol && est_err <= newton_tol` on `iter > 0`.
3. **`step_oracle.py` trusted solver-supplied `JFNK` `newton_tol`, `h_prev`, `y_prev`, `use_bdf2`:**
   - Hardened with `max_jfnk_newton_tol`, guarded parsing, rejection of `use_bdf2=True` on step 0, and cross-step `h_prev`/`y_prev` chaining.
4. **Missing `step_id` ordering, continuity checks, and silent skips in `step_oracle.py`:**
   - Enforced strict `sid == idx` order (`step_id_order_exact_match`), `t0 == prev_t1`, `t1 == t0 + h`, `y0 == prev_y1`, fail-closed missing `wrms_reported`, missing `branch_det_sign` (when expected), and inflated `nonneg_tol`.
5. **GPU audit cap truncation, stale counts, and unchecked copy hook:**
   - Reset `last_audit_total_steps = 0` and `last_audit_dim = 0` at entry in `cuda/device_trajectory_kernels.cu`.
   - Made `benchmarks/cohort_cowork_v10p.cpp` fail closed when `--audit-ledger` is set and `copy_audit_steps_host == nullptr`, fails, or returns `copied_st != st.accepted_steps`.
   - Residual risk carried explicitly to `M10Q-N05`: GPU step buffers cap at `2048` steps (`dim <= 4096`) / `512` steps (`dim > 4096`) and do not yet emit GPU dense interior samples or full GPU stage tensors (only endpoints + recomputed `wrms_ref` + plain-vs-audit `traj_sha256`).
6. **Incomplete adversarial negative controls:**
   - Expanded `tests/test_v10q_step_oracle.py` and `NEGATIVE_CONTROLS.json` to cover swapped `step_id` order, time gap, state jump, `t1 != t0 + h`, recomputed `wrms_ref` straddling `1.0 +/- 1e-4` while `wrms_reported = 0.5`, forged `newton_tol`, bad JFNK BDF2 step-0 history, omitted `branch_det_sign`, omitted `wrms_reported`, and inflated `nonneg_tol`.

### Medium Findings
7. **Cold Arm B fallbacks dropped `audit_ptr`; warm error indentation:** Forwarded `audit_ptr` in cold Arm B fallback paths and cleaned warm error branches in `benchmarks/cohort_cowork_v10p.cpp`.
8. **Python `audit_ledger` opened in `"a"` mode per step:** Changed `_solve_jfnk_python` in `src/mosaic_ode/api.py` to open once with `"w"` before the loop and close cleanly via `try/except BaseException`. (Exposing `audit_ledger` on public `solve_ivp` is left explicit / tested in `M10Q-N02`/`N04`.)
9. **`integrated_driver.cpp` shadow mode ignored `audit_ledger_path` and `eval_bdf_wrms` used `t`:** Shadow mode now rejects `audit_ledger_path` with `MOSAIC_UNSUPPORTED_CAPABILITY`, and `eval_bdf_wrms` takes `t_eval_next = std::min(t_end, t + h)`.
10. **Loose GPU `state_atol`/`state_rtol`:** Tightened to `1e-11` (Brusselator 1D PCR) and `1e-12` (Gray-Scott 2D DOPRI5, Allen-Cahn 2D TSIT5).

### Low Findings (Recorded as Residual Risks for `M10Q-N04`/`N05`)
11. Fixed-step integrators (`step_fixed` / `step_fixed_order`) omit `audit_cb` (to be addressed if `N04` audits fixed-`h` convergence steps).
12. `StepAuditJsonlWriter` hygiene (`write_minimal_step` order field, non-finite JSON encoding, `ferror`).
13. `RODAS5P` `time_deriv=None` assumes autonomous unless explicit `is_autonomous` is checked; Python `JFNK` terminal event `t_stop` is recorded separately from full step endpoint `t1`.
