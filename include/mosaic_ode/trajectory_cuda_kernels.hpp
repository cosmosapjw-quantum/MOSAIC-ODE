#ifndef MOSAIC_ODE_TRAJECTORY_CUDA_KERNELS_HPP
#define MOSAIC_ODE_TRAJECTORY_CUDA_KERNELS_HPP

#include "mosaic_ode/c_api.h"

#include <stddef.h>
#include <stdint.h>

#define MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION 1u
#define MOSAIC_TRAJ_MAX_DIM_RODAS5P 16384u
#define MOSAIC_TRAJ_MAX_DIM_ERK2D 65536u
#define MOSAIC_TRAJ_MAX_OUTPUTS 1024u

#define MOSAIC_TRAJ_MODEL_BRUSSELATOR_1D 0
#define MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D 1
#define MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D 2

#define MOSAIC_TRAJ_METHOD_DOPRI5 0
#define MOSAIC_TRAJ_METHOD_TSIT5 1

#define MOSAIC_TRAJ_CTRL_INTEGRAL 0
/* On GPU, PI uses (safety * err^-0.14 * prev_err^0.08). On CPU Rodas5pWorkspace fallback,
 * controller_kind=1 falls back to Integral step control with full embedded WRMS <= 1.0 gating. */
#define MOSAIC_TRAJ_CTRL_PI 1
#define MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED 2

#define MOSAIC_TRAJ_FLAG_NONE 0u
#define MOSAIC_TRAJ_FLAG_INJECT_PCR_FAILURE 1u
#define MOSAIC_TRAJ_FLAG_FIXED_STEP 2u
#define MOSAIC_TRAJ_FLAG_CLIP_OUTPUTS 4u
#define MOSAIC_TRAJ_FLAG_AUDIT_STEPS 8u
#define MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS 16u

#define MOSAIC_TRAJ_HANDOFF_BASE_SIZE 88u
#define MOSAIC_TRAJ_HANDOFF_FLAG_HAS_ACC_HISTORY 1u

#define MOSAIC_TRAJ_FALLBACK_NONE 0
#define MOSAIC_TRAJ_FALLBACK_SINGULAR_BLOCK 1
#define MOSAIC_TRAJ_FALLBACK_BWD_ERR 2
#define MOSAIC_TRAJ_FALLBACK_NONFINITE 3
#define MOSAIC_TRAJ_FALLBACK_INJECTED 4
#define MOSAIC_TRAJ_FALLBACK_MAX_ATTEMPTS 5
#define MOSAIC_TRAJ_FALLBACK_MIN_STEP 6

#define MOSAIC_JFNK_MAX_DIM 16384u
#define MOSAIC_JFNK_MAX_RANK 4u
#define MOSAIC_JFNK_MAX_KRYLOV 32u
#define MOSAIC_JFNK_MODEL_BRUSSELATOR_1D 0

#define MOSAIC_JFNK_PRECOND_DIAG 0
#define MOSAIC_JFNK_PRECOND_SMW_RANKR 1

#define MOSAIC_JFNK_FLAG_NONE 0u
#define MOSAIC_JFNK_FLAG_RESET_SMW 1u
#define MOSAIC_JFNK_FLAG_UPDATE_SMW 2u
#define MOSAIC_JFNK_FLAG_ALLOW_SMW 4u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mosaic_traj_rodas5p_config {
    size_t dim;
    size_t n_outputs;
    double alpha;
    double A;
    double B;
    double rtol;
    double atol;
    double initial_step;
    double min_step;
    double max_step;
    double safety;
    double min_factor;
    double max_factor;
    double reject_max_factor;
    uint64_t max_attempts;
    uint32_t flags;
    uint32_t fault_inject_step;
    double fault_inject_resume_h;
    int32_t controller_kind;
    int32_t reserved;
} mosaic_traj_rodas5p_config;

typedef struct mosaic_traj_erk2d_config {
    int32_t model_id;
    int32_t method_id;
    int32_t side;
    int32_t controller_kind;
    size_t dim;
    size_t n_outputs;
    double rtol;
    double atol;
    double initial_step;
    double min_step;
    double max_step;
    double safety;
    double min_factor;
    double max_factor;
    double reject_max_factor;
    uint64_t max_attempts;
    uint32_t flags;
    uint32_t reserved;
} mosaic_traj_erk2d_config;

typedef struct mosaic_traj_stats {
    double last_t;
    double last_h;
    double last_backward_error;
    double max_backward_error;
    double last_wrms;
    uint64_t h2d_count;
    uint64_t d2h_count;
    uint64_t launch_count;
    uint64_t accepted_steps;
    uint64_t rejected_steps;
    uint64_t rhs_evals;
    uint64_t linear_factorizations;
    uint64_t linear_solves;
    uint64_t cpu_fallback_steps;
    uint64_t cpu_fallback_rejected_steps;
    uint64_t next_output_idx;
    int32_t fallback_triggered;
    int32_t fallback_reason;
    int32_t cooperative_launch;
    int32_t grid_blocks;
    mosaic_status status;
    int32_t reserved;
} mosaic_traj_stats;

typedef struct mosaic_jfnk_bdf_config {
    size_t dim;
    int32_t model_id;
    int32_t max_newton_iters;
    int32_t gmres_m;
    int32_t max_gmres_restarts;
    int32_t smw_max_rank;
    int32_t precond_kind;
    uint32_t flags;
    uint32_t reserved;
    double gamma_s;
    double lambda_scale;
    double rtol;
    double atol;
    double newton_tol_wrms;
    double gmres_forcing_min;
    double gmres_forcing_max;
    double smw_eta;
    double smw_factor_norm_cap;
    double smw_min_pivot_tol;
    double alpha;
    double A;
    double B;
} mosaic_jfnk_bdf_config;

typedef struct mosaic_jfnk_bdf_stats {
    double initial_res_wrms;
    double final_res_wrms;
    double max_abs_residual;
    double last_cond_proxy;
    double last_cap_det;
    double last_cap_min_pivot;
    uint64_t newton_iters;
    uint64_t krylov_iters;
    uint64_t jvp_evals;
    uint64_t rhs_evals;
    uint64_t line_search_evals;
    uint64_t adapter_precond_applies;
    uint64_t adapter_updates;
    uint64_t adapter_rollbacks;
    uint64_t adapter_abstains;
    uint64_t smw_fallbacks;
    uint64_t smw_active_rank;
    int32_t converged;
    int32_t stagnated;
    mosaic_status status;
    int32_t reserved;
} mosaic_jfnk_bdf_stats;

typedef struct mosaic_traj_step_meta {
    uint64_t step_id;
    double t0;
    double t1;
    double h;
    double wrms;
    double bwd;
} mosaic_traj_step_meta;

/* ABI-compatible CPU->GPU controller & rolling MOSAIC-STEP-FP-V1 handoff state.
 * Callers must set struct_size = sizeof(mosaic_traj_handoff_state) (or 88 for base fields).
 * When handoff_active == 0, default cold trajectory behavior is 100% bit-identical to P05. */
typedef struct mosaic_traj_handoff_state {
    uint32_t struct_size;
    uint32_t handoff_active;
    double t_start;
    uint64_t next_output_idx;
    uint64_t step_id_offset;
    double proposed_h;
    double pi_prev_err;
    uint32_t rejected_streak;
    uint32_t reserved; /* bit 0: MOSAIC_TRAJ_HANDOFF_FLAG_HAS_ACC_HISTORY */
    uint8_t rolling_fp_state[32];
    double h_acc;      /* optional PredictiveCapped history (read when struct_size >= 96) */
} mosaic_traj_handoff_state;

typedef struct mosaic_fast_cuda_traj_api_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t (*library_abi_version)(void);
    mosaic_status (*workspace_create)(
        size_t max_dim_rodas5p,
        size_t max_dim_erk2d,
        size_t max_outputs,
        mosaic_work_counters *work,
        void **out_handle);
    void (*workspace_destroy)(
        void *handle,
        mosaic_work_counters *work);
    uint64_t (*workspace_arena_fingerprint)(void *handle);
    int (*workspace_is_pointer_stable)(void *handle);
    mosaic_status (*rodas5p_brusselator_trajectory_host)(
        void *handle,
        const mosaic_traj_rodas5p_config *cfg,
        const double *y0_in,
        const double *t_schedule_in,
        double *traj_out,
        mosaic_traj_stats *stats_out,
        mosaic_work_counters *work);
    mosaic_status (*erk2d_trajectory_host)(
        void *handle,
        const mosaic_traj_erk2d_config *cfg,
        const double *y0_in,
        const double *t_schedule_in,
        double *traj_out,
        mosaic_traj_stats *stats_out,
        mosaic_work_counters *work);
    mosaic_status (*jfnk_workspace_create)(
        size_t max_dim,
        size_t max_krylov,
        size_t max_rank,
        mosaic_work_counters *work,
        void **out_handle);
    void (*jfnk_workspace_destroy)(
        void *handle,
        mosaic_work_counters *work);
    mosaic_status (*jfnk_bdf_solve_host)(
        void *handle,
        const mosaic_jfnk_bdf_config *cfg,
        const double *psi_in,
        const double *y_init_in,
        const double *d0_in,
        const double *secant_s_in_opt,
        const double *secant_y_in_opt,
        double *y_out,
        double *f_out_opt,
        mosaic_jfnk_bdf_stats *stats_out,
        mosaic_work_counters *work);
    mosaic_status (*copy_audit_steps_host)(
        void *handle,
        uint64_t *out_total_steps,
        uint64_t *out_copied_steps,
        size_t *out_dim,
        mosaic_traj_step_meta *meta_out,
        double *y0_out,
        double *y1_out,
        uint64_t max_steps);
    /* One-shot CPU->GPU PI history + rolling step-fingerprint handoff state.
     * Consumed and cleared on the next trajectory call (or when handoff_active == 0). */
    mosaic_status (*set_handoff_state_host)(
        void *handle,
        const mosaic_traj_handoff_state *state);
    /* Returns lowercase 64-hex MOSAIC-STEP-FP-V1 digest and total chain step count
     * (step_id_offset + accepted_steps) for the most recent fingerprinted trajectory. */
    mosaic_status (*get_step_fingerprint_host)(
        void *handle,
        char out_hex65[65],
        uint64_t *out_fp_steps);
    void *reserved[2];
} mosaic_fast_cuda_traj_api_v1;

#if defined(__cplusplus)
static_assert(
    sizeof(mosaic_fast_cuda_traj_api_v1) == sizeof(uint32_t) * 2u + sizeof(void *) * 15u,
    "mosaic_fast_cuda_traj_api_v1 ABI size must remain locked");
#else
_Static_assert(
    sizeof(mosaic_fast_cuda_traj_api_v1) == sizeof(uint32_t) * 2u + sizeof(void *) * 15u,
    "mosaic_fast_cuda_traj_api_v1 ABI size must remain locked");
#endif

typedef mosaic_status (*mosaic_get_fast_cuda_traj_api_v1_fn)(mosaic_fast_cuda_traj_api_v1 *out);

/* Caller must initialize out->abi_version = MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION
 * and out->struct_size = sizeof(mosaic_fast_cuda_traj_api_v1). */
MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_traj_api_v1(mosaic_fast_cuda_traj_api_v1 *out);

#ifdef __cplusplus
}
#endif

#endif /* MOSAIC_ODE_TRAJECTORY_CUDA_KERNELS_HPP */
