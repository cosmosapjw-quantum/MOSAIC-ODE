#ifndef MOSAIC_ODE_C_API_H
#define MOSAIC_ODE_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef MOSAIC_ODE_BUILD_SHARED
#    define MOSAIC_ODE_API __declspec(dllexport)
#  else
#    define MOSAIC_ODE_API __declspec(dllimport)
#  endif
#else
#  define MOSAIC_ODE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MOSAIC_ODE_ABI_VERSION 2u

typedef enum mosaic_status {
    MOSAIC_OK = 0,
    MOSAIC_INVALID_ARGUMENT = 1,
    MOSAIC_NUMERICAL_FAILURE = 2,
    MOSAIC_INTERNAL_ERROR = 3,
    MOSAIC_UNSUPPORTED_CAPABILITY = 4,
    MOSAIC_PERMISSION_DENIED = 5,
    MOSAIC_CALLBACK_FAILURE = 6,
    MOSAIC_RESOURCE_EXHAUSTED = 7,
    MOSAIC_GUARD_OVERLAP = 8
} mosaic_status;

typedef enum mosaic_system_scope {
    MOSAIC_SYSTEM_ODE_IDENTITY_MASS = 0,
    MOSAIC_SYSTEM_REGULAR_MASS_MATRIX = 1,
    MOSAIC_SYSTEM_DAE = 2
} mosaic_system_scope;

typedef enum mosaic_problem_regime {
    MOSAIC_REGIME_UNKNOWN = 0,
    MOSAIC_REGIME_NONSTIFF = 1,
    MOSAIC_REGIME_STIFF = 2,
    MOSAIC_REGIME_OSCILLATORY = 3,
    MOSAIC_REGIME_BRANCH_CRITICAL = 4
} mosaic_problem_regime;

typedef enum mosaic_derivative_policy {
    MOSAIC_DERIV_FORBIDDEN = 0,
    MOSAIC_DERIV_PROVIDED_ONLY = 1,
    MOSAIC_DERIV_ALLOW_FD = 2
} mosaic_derivative_policy;

typedef enum mosaic_derivative_mode {
    MOSAIC_DERIV_MODE_NONE = 0,
    MOSAIC_DERIV_MODE_EXPLICIT_J = 1,
    MOSAIC_DERIV_MODE_MATRIX_FREE_JV = 2,
    MOSAIC_DERIV_MODE_FD_J = 3,
    MOSAIC_DERIV_MODE_FUNCTION_ONLY = 4
} mosaic_derivative_mode;

typedef enum mosaic_route_id {
    MOSAIC_ROUTE_DOPRI5_RHS = 0,
    MOSAIC_ROUTE_TSIT5_RHS = 1,
    MOSAIC_ROUTE_LAWSON_DOPRI5 = 2,
    MOSAIC_ROUTE_EXPM_MAGNUS = 3,
    MOSAIC_ROUTE_RODAS5P_DENSE = 4,
    MOSAIC_ROUTE_RODAS5P_BANDED = 5,
    MOSAIC_ROUTE_RODAS5P_SPARSE_SYM = 6,
    MOSAIC_ROUTE_RODAS5P_SEPARABLE_FFT = 7,
    MOSAIC_ROUTE_RODAS5P_CAUSAL_MF = 8,
    MOSAIC_ROUTE_BDF_VARIABLE_ORDER = 9,
    MOSAIC_ROUTE_WINDOW_ALL_AT_ONCE = 10,
    MOSAIC_ROUTE_HOMOTOPY_ESCALATION = 11
} mosaic_route_id;

typedef enum mosaic_refusal_code {
    MOSAIC_REFUSAL_NONE = 0,
    MOSAIC_REFUSAL_ABI_MISMATCH = 1,
    MOSAIC_REFUSAL_ZERO_DIMENSION = 2,
    MOSAIC_REFUSAL_MISSING_RHS = 3,
    MOSAIC_REFUSAL_DAE_RESEARCH_ONLY = 4,
    MOSAIC_REFUSAL_MASS_EXPERIMENTAL_NOT_ENABLED = 5,
    MOSAIC_REFUSAL_STIFF_REQUIRES_DERIVATIVE_PERMISSION = 6,
    MOSAIC_REFUSAL_MISSING_PROVIDED_DERIVATIVE = 7,
    MOSAIC_REFUSAL_MISSING_TIME_DERIVATIVE = 8,
    MOSAIC_REFUSAL_DENSE_DIMENSION_LIMIT = 9,
    MOSAIC_REFUSAL_MATRIX_FREE_NOT_ENABLED = 10,
    MOSAIC_REFUSAL_BANDED_REQUIRES_BAND_PROVIDER = 11,
    MOSAIC_REFUSAL_SPARSE_REQUIRES_PATTERN = 12,
    MOSAIC_REFUSAL_SEPARABLE_REQUIRES_DECLARATION = 13,
    MOSAIC_REFUSAL_LAWSON_REQUIRES_CARRIER = 14,
    MOSAIC_REFUSAL_VECTOR_ATOL_UNSUPPORTED_ON_ROUTE = 15,
    MOSAIC_REFUSAL_EVENTS_REQUIRE_DENSE_OUTPUT = 16
} mosaic_refusal_code;

typedef enum mosaic_guard_verdict {
    MOSAIC_GUARD_CERTIFIED_ACCEPT = 0,
    MOSAIC_GUARD_CERTIFIED_REJECT = 1,
    MOSAIC_GUARD_OVERLAP_NEEDS_REFINE = 2,
    MOSAIC_GUARD_REJECT_ZERO_SCALE = 3,
    MOSAIC_GUARD_INVALID_INPUT = 4
} mosaic_guard_verdict;

typedef enum mosaic_stage_transform_kind {
    MOSAIC_STAGE_IDENTITY_K = 0,
    MOSAIC_STAGE_SLOPE_SCALE_H = 1,
    MOSAIC_STAGE_LOWER_TRI_GAMMA_INV = 2
} mosaic_stage_transform_kind;

typedef enum mosaic_residual_sign_kind {
    MOSAIC_RESIDUAL_ALGEBRAIC_LHS_MINUS_RHS = 0,
    MOSAIC_RESIDUAL_PHYSICAL_RHS_MINUS_LHS = 1,
    MOSAIC_RESIDUAL_PROJECTED_SUBSPACE = 2
} mosaic_residual_sign_kind;

typedef mosaic_status (*mosaic_rhs_fn)(
    void *ctx, double t, const double *y, size_t dimension, double *out);

typedef mosaic_status (*mosaic_dense_jac_fn)(
    void *ctx, double t, const double *y, size_t dimension, double *jac_row_major);

typedef mosaic_status (*mosaic_banded_jac_fn)(
    void *ctx, double t, const double *y, size_t dimension,
    size_t lower_bw, size_t upper_bw, double *band_storage);

typedef mosaic_status (*mosaic_jvp_fn)(
    void *ctx, double t, const double *y, const double *v, size_t dimension, double *out);

typedef mosaic_status (*mosaic_time_deriv_fn)(
    void *ctx, double t, const double *y, size_t dimension, double *df_dt_out);

typedef void (*mosaic_destroy_fn)(void *ctx);

typedef struct mosaic_system_vtable_v2 {
    uint32_t abi_version;
    uint32_t reserved_u32;
    size_t dimension;
    mosaic_system_scope system_scope;
    uint8_t is_autonomous;
    uint8_t has_banded_structure;
    uint8_t has_sparse_pattern;
    uint8_t has_separable_fft_declaration;
    uint8_t has_damped_rotation_carrier;
    uint8_t has_events;
    uint8_t reserved_flags[2];
    size_t lower_bandwidth;
    size_t upper_bandwidth;
    mosaic_rhs_fn rhs;
    mosaic_dense_jac_fn jacobian_dense;
    mosaic_banded_jac_fn jacobian_banded;
    mosaic_jvp_fn jvp;
    mosaic_time_deriv_fn time_derivative;
    mosaic_destroy_fn destroy;
} mosaic_system_vtable_v2;

typedef struct mosaic_solver_options_v2 {
    uint32_t abi_version;
    uint32_t reserved_u32;
    mosaic_problem_regime regime;
    mosaic_derivative_policy derivative_policy;
    size_t max_dense_dimension;
    uint8_t allow_matrix_free;
    uint8_t replay_safe_callbacks;
    uint8_t allow_gpu_cowork;
    uint8_t request_dense_output;
    uint8_t has_vector_atol;
    uint8_t allow_window_escalation;
    uint8_t allow_homotopy_escalation;
    uint8_t allow_experimental_mass_matrix;
    uint8_t allow_research_dae;
    uint8_t reserved_opts[7];
} mosaic_solver_options_v2;

typedef struct mosaic_capabilities_result_v2 {
    mosaic_status status;
    mosaic_refusal_code refusal;
    mosaic_route_id primary_route;
    uint32_t eligible_route_mask;
    uint8_t gpu_cowork_eligible;
    uint8_t shadow_probe_eligible;
    uint8_t fd_fallback_active;
    uint8_t reserved_out[5];
    const char *reason;
} mosaic_capabilities_result_v2;

typedef struct mosaic_wrms_guard_result_v2 {
    mosaic_status status;
    mosaic_guard_verdict verdict;
    double eps_hat;
    double rho;
    double kappa_s;
    double b_guard;
    double eps_lower;
    double eps_upper;
} mosaic_wrms_guard_result_v2;

typedef struct mosaic_work_counters {
    uint64_t rhs_evals;
    uint64_t jvp_evals;
    uint64_t jacobian_evals;
    uint64_t time_deriv_evals;
    uint64_t fd_rhs_evals;
    uint64_t residual_evals;
    uint64_t linear_factorizations;
    uint64_t linear_solves;
    uint64_t krylov_iterations;
    uint64_t newton_iterations;
    uint64_t accepted_steps;
    uint64_t rejected_steps;
    uint64_t shadow_probes_discarded;
    uint64_t topology_evals;
    uint64_t eess_candidate_evals;
    uint64_t homotopy_step_evals;
    uint64_t cuda_kernel_launches;
    uint64_t libtorch_op_launches;
    uint64_t cuda_h2d_bytes;
    uint64_t cuda_d2h_bytes;
    uint64_t nvrtc_compile_ns;
    uint64_t cuda_sync_ns;
    uint64_t online_update_accepted;
    uint64_t online_update_rolled_back;
    uint64_t fallbacks;
    uint64_t hot_loop_heap_allocs;
} mosaic_work_counters;

MOSAIC_ODE_API void mosaic_default_solver_options_v2(mosaic_solver_options_v2 *out);

MOSAIC_ODE_API mosaic_status mosaic_query_capabilities_v2(
    const mosaic_system_vtable_v2 *system,
    const mosaic_solver_options_v2 *options,
    mosaic_capabilities_result_v2 *out);

MOSAIC_ODE_API mosaic_status mosaic_wrms_guard_v2(
    const double *y0,
    const double *y1_hat,
    const double *dy_bound,
    const double *e_hat,
    const double *de_bound,
    size_t dimension,
    const double *atol,
    double rtol,
    mosaic_wrms_guard_result_v2 *out);

MOSAIC_ODE_API mosaic_status mosaic_transform_to_k_stages_v2(
    mosaic_stage_transform_kind kind,
    const double *u_stages,
    size_t n_stages,
    size_t dimension,
    double h,
    const double *gamma_lower_tri,
    double *k_stages_out);

MOSAIC_ODE_API mosaic_status mosaic_assemble_k_readout_v2(
    const double *y_base,
    const double *k_stages,
    const double *row_weights,
    size_t n_stages,
    size_t dimension,
    int add_base,
    double *out);

MOSAIC_ODE_API mosaic_status mosaic_convert_residual_sign_v2(
    mosaic_residual_sign_kind from_kind,
    mosaic_residual_sign_kind to_kind,
    const double *residual_in,
    size_t dimension,
    double *residual_out);

MOSAIC_ODE_API int mosaic_residual_can_certify_acceptance_v2(
    mosaic_residual_sign_kind kind);

MOSAIC_ODE_API void mosaic_work_counters_reset(mosaic_work_counters *counters);

MOSAIC_ODE_API void mosaic_work_counters_accumulate(
    mosaic_work_counters *dst,
    const mosaic_work_counters *src);

MOSAIC_ODE_API mosaic_status mosaic_audit_derivative_mode_telemetry_v2(
    mosaic_derivative_mode mode,
    const mosaic_work_counters *counters);

#ifdef __cplusplus
}
#endif

#endif
