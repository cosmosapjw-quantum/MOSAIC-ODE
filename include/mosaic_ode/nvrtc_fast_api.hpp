#ifndef MOSAIC_ODE_NVRTC_FAST_API_HPP
#define MOSAIC_ODE_NVRTC_FAST_API_HPP

#include "mosaic_ode/c_api.h"

#include <stddef.h>
#include <stdint.h>

#define MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION 1u
#define MOSAIC_NVRTC_MAX_COMPONENTS 256u
#define MOSAIC_NVRTC_MAX_PARAMS 256u
#define MOSAIC_NVRTC_MAX_OUTPUTS 1024u
#define MOSAIC_NVRTC_MAX_DIM 65536u
#define MOSAIC_NVRTC_MAX_AST_DEPTH 64u
#define MOSAIC_NVRTC_MAX_AST_TOKENS 4096u

#define MOSAIC_NVRTC_DOMAIN_ODE 0
#define MOSAIC_NVRTC_DOMAIN_STENCIL_1D 1
#define MOSAIC_NVRTC_DOMAIN_STENCIL_2D 2

#define MOSAIC_NVRTC_BC_ZERO_NEUMANN 0
#define MOSAIC_NVRTC_BC_PERIODIC 1

#define MOSAIC_NVRTC_METHOD_DOPRI5 0
#define MOSAIC_NVRTC_METHOD_TSIT5 1

#define MOSAIC_NVRTC_CTRL_INTEGRAL 0
#define MOSAIC_NVRTC_CTRL_PI 1
#define MOSAIC_NVRTC_CTRL_PREDICTIVE_CAPPED 2

#define MOSAIC_NVRTC_FLAG_NONE 0u
#define MOSAIC_NVRTC_FLAG_FIXED_STEP 1u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mosaic_nvrtc_ast_spec {
    int32_t domain_mode;
    int32_t lap1d_boundary;
    size_t num_components;
    size_t num_params;
    size_t grid_nx;
    size_t grid_ny;
    const char *const *expressions;
    const char *cache_dir;
} mosaic_nvrtc_ast_spec;

typedef struct mosaic_nvrtc_compile_info {
    uint64_t canonical_digest64;
    uint64_t nvrtc_compile_ns;
    int32_t cache_hit;
    int32_t reserved;
    char ptx_sha256_hex[65];
    char key_sha256_hex[65];
} mosaic_nvrtc_compile_info;

typedef struct mosaic_nvrtc_traj_config {
    int32_t method_id;
    int32_t controller_kind;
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
} mosaic_nvrtc_traj_config;

typedef struct mosaic_nvrtc_traj_stats {
    double last_t;
    double last_h;
    double last_wrms;
    uint64_t h2d_count;
    uint64_t d2h_count;
    uint64_t launch_count;
    uint64_t accepted_steps;
    uint64_t rejected_steps;
    uint64_t rhs_evals;
    uint64_t next_output_idx;
    int32_t cooperative_launch;
    int32_t grid_blocks;
    mosaic_status status;
    int32_t reserved;
} mosaic_nvrtc_traj_stats;

typedef struct mosaic_fast_cuda_nvrtc_api_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t (*library_abi_version)(void);
    mosaic_status (*program_compile)(
        const mosaic_nvrtc_ast_spec *spec,
        mosaic_nvrtc_compile_info *info_out,
        mosaic_work_counters *work,
        char *err_buf,
        size_t err_buf_len,
        void **out_handle);
    void (*program_destroy)(
        void *handle,
        mosaic_work_counters *work);
    mosaic_status (*eval_rhs_host)(
        void *handle,
        double t,
        const double *y_in,
        size_t y_len,
        const double *params_in,
        size_t params_len,
        double *f_out,
        mosaic_work_counters *work);
    mosaic_status (*eval_jvp_host)(
        void *handle,
        double t,
        const double *y_in,
        const double *v_in,
        size_t y_len,
        const double *params_in,
        size_t params_len,
        double *f_out_opt,
        double *jv_out,
        mosaic_work_counters *work);
    mosaic_status (*trajectory_host)(
        void *handle,
        const mosaic_nvrtc_traj_config *cfg,
        const double *y0_in,
        size_t y_len,
        const double *params_in,
        size_t params_len,
        const double *t_schedule_in,
        double *traj_out,
        mosaic_nvrtc_traj_stats *stats_out,
        mosaic_work_counters *work);
    void *reserved[8];
} mosaic_fast_cuda_nvrtc_api_v1;

typedef mosaic_status (*mosaic_get_fast_cuda_nvrtc_api_v1_fn)(mosaic_fast_cuda_nvrtc_api_v1 *out);

/* Caller must initialize out->abi_version = MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION
 * and out->struct_size = sizeof(mosaic_fast_cuda_nvrtc_api_v1). */
MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_nvrtc_api_v1(mosaic_fast_cuda_nvrtc_api_v1 *out);

#ifdef __cplusplus
}
#endif

#endif /* MOSAIC_ODE_NVRTC_FAST_API_HPP */
