#ifndef MOSAIC_ODE_PDE_CUDA_KERNELS_HPP
#define MOSAIC_ODE_PDE_CUDA_KERNELS_HPP

#include "mosaic_ode/c_api.h"

#include <stddef.h>
#include <stdint.h>

#define MOSAIC_FAST_CUDA_PDE_ABI_VERSION 1u
#define MOSAIC_PDE_MAX_DIM 16384u
#define MOSAIC_PDE_MAX_WINDOW_WIDTH 4u
#define MOSAIC_PDE_MAX_WINDOW_ITERS 256

#define MOSAIC_PDE_MODEL_BRUSSELATOR_1D 0
#define MOSAIC_PDE_MODEL_GRAY_SCOTT_2D 1
#define MOSAIC_PDE_MODEL_ALLEN_CAHN_2D 2

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mosaic_brusselator_params {
    double alpha;
    double A;
    double B;
} mosaic_brusselator_params;

typedef struct mosaic_pde_window_config {
    int32_t model_id;
    int32_t dim;
    int32_t side;
    int32_t width;
    int32_t max_iters;
    int32_t reserved;
    double h;
    double tol;
} mosaic_pde_window_config;

typedef struct mosaic_pde_step_stats {
    double wrms_error;
    double max_residual;
    double linear_backward_error;
    int32_t pcr_fallback;
    int32_t window_iters;
    mosaic_status status;
    int32_t reserved;
} mosaic_pde_step_stats;

typedef struct mosaic_fast_cuda_pde_api_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t (*library_abi_version)(void);
    mosaic_status (*workspace_create)(
        size_t max_dim,
        mosaic_work_counters *work,
        void **out_handle);
    void (*workspace_destroy)(
        void *handle,
        mosaic_work_counters *work);
    uint64_t (*workspace_arena_fingerprint)(void *handle);
    int (*workspace_is_pointer_stable)(void *handle);
    mosaic_status (*brusselator_rhs_host)(
        void *handle,
        size_t n,
        const double *y_in,
        const mosaic_brusselator_params *params,
        double *f_out,
        mosaic_work_counters *work);
    mosaic_status (*rodas5p_brusselator_pcr_step_host)(
        void *handle,
        size_t n,
        const double *y_in,
        double h,
        double rtol,
        const double *atol_vec,
        double atol_scalar,
        const mosaic_brusselator_params *params,
        double *y_new_out,
        mosaic_pde_step_stats *stats_out,
        mosaic_work_counters *work);
    mosaic_status (*rodas5p_wrms_host)(
        void *handle,
        size_t n,
        const double *y_in,
        const double *y_new_in,
        const double *err_in,
        double rtol,
        const double *atol_vec,
        double atol_scalar,
        double *wrms_out,
        mosaic_work_counters *work);
    mosaic_status (*window_bdf1_solve_host)(
        void *handle,
        const mosaic_pde_window_config *cfg,
        const double *y0_in,
        double *z_out,
        mosaic_pde_step_stats *stats_out,
        mosaic_work_counters *work);
    void *reserved[5];
} mosaic_fast_cuda_pde_api_v1;

typedef mosaic_status (*mosaic_get_fast_cuda_pde_api_v1_fn)(mosaic_fast_cuda_pde_api_v1 *out);

/* Caller must initialize out->abi_version = MOSAIC_FAST_CUDA_PDE_ABI_VERSION
 * and out->struct_size = sizeof(mosaic_fast_cuda_pde_api_v1). */
MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_pde_api_v1(mosaic_fast_cuda_pde_api_v1 *out);

#ifdef __cplusplus
}

#include <cstddef>
#include <cstdint>
#include <memory>

#if defined(__CUDACC__) || defined(MOSAIC_PDE_INCLUDE_CUDA_HEADERS)
#include <cuda_runtime_api.h>
#endif

namespace mosaic_ode::gpu {

struct BrusselatorParams {
    double alpha{0.02};
    double A{1.0};
    double B{3.0};
};

struct PdeWindowConfig {
    int model_id{MOSAIC_PDE_MODEL_BRUSSELATOR_1D};
    int dim{0};
    int side{0};
    int width{1};
    int max_iters{64};
    double h{0.0};
    double tol{1.0e-11};
};

struct PdeStepStats {
    double wrms_error{0.0};
    double max_residual{0.0};
    double linear_backward_error{0.0};
    int pcr_fallback{0};
    int window_iters{0};
    mosaic_status status{MOSAIC_OK};
    int reserved_pad{0};
};
static_assert(sizeof(PdeStepStats) == 40, "PdeStepStats must have zero trailing padding");

#if defined(__CUDACC__) || defined(MOSAIC_PDE_INCLUDE_CUDA_HEADERS)

// Pre-allocated single-IVP full-dimension PDE CUDA workspace (dim <= 16384).
// Zero dynamic cudaMalloc/cudaFree/host heap allocation inside warmed calls.
// Zero LibTorch / DeviceArena dependency.
class PdeDeviceWorkspace {
public:
    static std::unique_ptr<PdeDeviceWorkspace> create(
        std::size_t max_dim,
        mosaic_work_counters *work = nullptr,
        cudaStream_t external_stream = nullptr);

    explicit PdeDeviceWorkspace(
        std::size_t max_dim,
        mosaic_work_counters *work = nullptr,
        cudaStream_t external_stream = nullptr);
    ~PdeDeviceWorkspace();

    PdeDeviceWorkspace(const PdeDeviceWorkspace &) = delete;
    PdeDeviceWorkspace &operator=(const PdeDeviceWorkspace &) = delete;

    [[nodiscard]] std::size_t max_dim() const noexcept;
    [[nodiscard]] cudaStream_t stream() const noexcept;
    [[nodiscard]] std::uint64_t arena_fingerprint() const noexcept;
    [[nodiscard]] bool is_pointer_stable() const noexcept;

    // Device-resident Brusselator RHS (+ optional shifted 2x2 block-tridiagonal assembly).
    // If d_L/d_D/d_U/d_Dinv are non-null, writes shifted W = inv_h_gamma * I - J(d_y)
    // and sets *d_fallback = 1 on singular/non-finite 2x2 diagonal blocks.
    mosaic_status brusselator_rhs_device(
        std::size_t n,
        const double *d_y,
        const BrusselatorParams &params,
        double *d_f_out,
        double *d_L_out,
        double *d_D_out,
        double *d_U_out,
        double *d_Dinv_out,
        double inv_h_gamma,
        int *d_fallback,
        mosaic_work_counters &work) noexcept;

    // Internal device-resident 2x2 block-tridiagonal PCR factor + cached RHS-only solve.
    mosaic_status pcr_factor_device(
        std::size_t n_blocks,
        mosaic_work_counters &work) noexcept;

    mosaic_status pcr_solve_device(
        std::size_t n_blocks,
        const double *d_rhs,
        double *d_x_out,
        mosaic_work_counters &work) noexcept;

    // Device-resident 8-stage causal RODAS5P step using 1 PCR factorization + 8 cached solves,
    // backward-error audit on stage 0, and double-double compensated FP64 WRMS norm.
    // Caller reads d_stats->pcr_fallback (and falls back deterministically to CPU banded LU).
    mosaic_status rodas5p_brusselator_pcr_step(
        std::size_t n,
        const double *d_y,
        double h,
        double rtol,
        const double *d_atol_vec,
        double atol_scalar,
        const BrusselatorParams &params,
        double *d_y_new_out,
        PdeStepStats *d_stats_out,
        mosaic_work_counters &work) noexcept;

    // Device-resident overlapping W in {1, 2, 4} BDF1 window preconditioner/solver
    // for Brusselator 1D (0), Gray-Scott 2D zero-Neumann (1), and Allen-Cahn 2D periodic (2).
    // Uses exact discrete residual r_k = z_k - z_{k-1} - h * f(z_k) and sync-checks max ||r_k||_inf.
    mosaic_status window_bdf1_precond_solve(
        const PdeWindowConfig &cfg,
        const double *d_y0,
        double *d_z_out,
        PdeStepStats &stats_out,
        mosaic_work_counters &work) noexcept;

    // Host-callable staging helpers using pre-allocated pinned host buffers (zero hot-loop alloc).
    mosaic_status brusselator_rhs_host(
        std::size_t n,
        const double *y_in,
        const BrusselatorParams &params,
        double *f_out,
        mosaic_work_counters &work) noexcept;

    mosaic_status rodas5p_brusselator_pcr_step_host(
        std::size_t n,
        const double *y_in,
        double h,
        double rtol,
        const double *atol_vec,
        double atol_scalar,
        const BrusselatorParams &params,
        double *y_new_out,
        PdeStepStats &stats_out,
        mosaic_work_counters &work) noexcept;

    mosaic_status rodas5p_wrms_host(
        std::size_t n,
        const double *y_in,
        const double *y_new_in,
        const double *err_in,
        double rtol,
        const double *atol_vec,
        double atol_scalar,
        double &wrms_out,
        mosaic_work_counters &work) noexcept;

    mosaic_status window_bdf1_solve_host(
        const PdeWindowConfig &cfg,
        const double *y0_in,
        double *z_out,
        PdeStepStats &stats_out,
        mosaic_work_counters &work) noexcept;

private:
    mosaic_status brusselator_bdf1_window_sweep(
        const PdeWindowConfig &cfg,
        const double *d_y0,
        double *d_z_all,
        mosaic_work_counters &work) noexcept;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // defined(__CUDACC__) || defined(MOSAIC_PDE_INCLUDE_CUDA_HEADERS)

}  // namespace mosaic_ode::gpu

#endif  // __cplusplus

#endif  // MOSAIC_ODE_PDE_CUDA_KERNELS_HPP
