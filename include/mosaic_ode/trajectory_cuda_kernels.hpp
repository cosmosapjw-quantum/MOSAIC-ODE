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

#define MOSAIC_TRAJ_FALLBACK_NONE 0
#define MOSAIC_TRAJ_FALLBACK_SINGULAR_BLOCK 1
#define MOSAIC_TRAJ_FALLBACK_BWD_ERR 2
#define MOSAIC_TRAJ_FALLBACK_NONFINITE 3
#define MOSAIC_TRAJ_FALLBACK_INJECTED 4
#define MOSAIC_TRAJ_FALLBACK_MAX_ATTEMPTS 5
#define MOSAIC_TRAJ_FALLBACK_MIN_STEP 6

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
    void *reserved[8];
} mosaic_fast_cuda_traj_api_v1;

typedef mosaic_status (*mosaic_get_fast_cuda_traj_api_v1_fn)(mosaic_fast_cuda_traj_api_v1 *out);

/* Caller must initialize out->abi_version = MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION
 * and out->struct_size = sizeof(mosaic_fast_cuda_traj_api_v1). */
MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_traj_api_v1(mosaic_fast_cuda_traj_api_v1 *out);

#ifdef __cplusplus
}
#endif

#endif /* MOSAIC_ODE_TRAJECTORY_CUDA_KERNELS_HPP */
