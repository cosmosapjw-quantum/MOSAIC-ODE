#pragma once

#include "mosaic_ode/pde_cuda_kernels.hpp"
#include "mosaic_ode/poly_backbone.hpp"

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mosaic_ode::gpu {

constexpr int kPdeBlockSize = 256;
constexpr int kPdeMaxBlocks = 64;
constexpr int kPdeTileSize = 16;
constexpr int kPdeHaloTile = 18;
constexpr int kPdeSmemPcrMaxBlocks = 256;

struct Mat2 {
    double a00;
    double a01;
    double a10;
    double a11;
};

struct alignas(8) DeviceWindowStatus {
    double max_residual;
    int failed;
    int reserved;
};

struct alignas(8) DeviceTableau {
    double gamma;
    double b_code[8];
    double A[64];
    double C[64];
};

__device__ __host__ __forceinline__ Mat2 mat2_add(Mat2 x, Mat2 y) {
    return {x.a00 + y.a00, x.a01 + y.a01, x.a10 + y.a10, x.a11 + y.a11};
}

__device__ __host__ __forceinline__ Mat2 mat2_neg(Mat2 x) {
    return {-x.a00, -x.a01, -x.a10, -x.a11};
}

__device__ __host__ __forceinline__ Mat2 mat2_mul(Mat2 x, Mat2 y) {
    return {
        x.a00 * y.a00 + x.a01 * y.a10,
        x.a00 * y.a01 + x.a01 * y.a11,
        x.a10 * y.a00 + x.a11 * y.a10,
        x.a10 * y.a01 + x.a11 * y.a11,
    };
}

__device__ __host__ __forceinline__ bool mat2_invert(Mat2 m, Mat2 &inv) {
    const double det = m.a00 * m.a11 - m.a01 * m.a10;
    const double frob2 = m.a00 * m.a00 + m.a01 * m.a01 + m.a10 * m.a10 + m.a11 * m.a11;
    if (!isfinite(det) || !isfinite(frob2) || !(frob2 > 0.0) || fabs(det) <= 1.0e-14 * frob2) {
        return false;
    }
    const double inv_det = 1.0 / det;
    inv = {m.a11 * inv_det, -m.a01 * inv_det, -m.a10 * inv_det, m.a00 * inv_det};
    return isfinite(inv.a00) && isfinite(inv.a01) && isfinite(inv.a10) && isfinite(inv.a11);
}

__device__ __forceinline__ double pde_warp_reduce_max(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmax(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ int pde_warp_reduce_or(int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val |= __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

struct Dd {
    double hi;
    double lo;
};

__device__ __forceinline__ Dd dd_two_sum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    const double e = (a - (s - bb)) + (b - bb);
    return {s, e};
}

__device__ __forceinline__ Dd dd_add(Dd a, Dd b) {
    Dd s = dd_two_sum(a.hi, b.hi);
    s.lo += a.lo + b.lo;
    return dd_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ Dd dd_two_prod(double a, double b) {
    const double p = a * b;
    const double e = fma(a, b, -p);
    return {p, e};
}

__device__ __forceinline__ Dd dd_div_scalar(double a, double b) {
    const double q1 = a / b;
    const Dd p = dd_two_prod(q1, b);
    const double r = (a - p.hi) - p.lo;
    const double q2 = r / b;
    return dd_two_sum(q1, q2);
}

__device__ __forceinline__ Dd dd_sqr(Dd x) {
    Dd p = dd_two_prod(x.hi, x.hi);
    p.lo += 2.0 * x.hi * x.lo;
    return dd_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ Dd pde_warp_reduce_dd(Dd val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double ohi = __shfl_down_sync(0xffffffffu, val.hi, offset);
        const double olo = __shfl_down_sync(0xffffffffu, val.lo, offset);
        val = dd_add(val, {ohi, olo});
    }
    return val;
}

inline void add_sync_ns(
    std::chrono::steady_clock::time_point start,
    mosaic_work_counters *work) noexcept {
    if (work == nullptr) return;
    const auto end = std::chrono::steady_clock::now();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    if (ns > 0) {
        work->cuda_sync_ns += static_cast<std::uint64_t>(ns);
    }
}

inline void drain_stream_on_error(cudaStream_t stream, mosaic_work_counters *work) noexcept {
    if (stream == nullptr) return;
    const auto start = std::chrono::steady_clock::now();
    (void)cudaStreamSynchronize(stream);
    add_sync_ns(start, work);
}

struct PdeWorkspaceState {
    std::size_t max_dim{};
    std::size_t max_blocks{};
    int max_levels{};
    int max_red_blocks{};
    cudaStream_t stream{};
    bool owns_stream{};

    // Host tableau snapshot (validated once during creation).
    Rodas5pTableau tableau{};
    DeviceTableau *d_tableau{};

    // Device PCR buffers (for up to max_blocks 2x2 blocks).
    Mat2 *d_L[2]{};
    Mat2 *d_D[2]{};
    Mat2 *d_U[2]{};
    Mat2 *d_Dinv[2]{};
    Mat2 *d_alpha_lvl{};
    Mat2 *d_beta_lvl{};
    Mat2 *d_final_dinv{};
    double *d_pcr_rhs[2]{};
    int *d_fallback{};

    // Device RODAS5P staging buffers.
    double *d_y{};
    double *d_y_new{};
    double *d_atol{};
    double *d_f0{};
    double *d_stage_state{};
    double *d_stage_rhs{};
    double *d_u_stages{};  // 8 * max_dim
    double *d_err_in{};    // max_dim (for standalone WRMS verification)

    // Device reductions & summaries.
    double *d_bwd_partials{};   // 4 * max_red_blocks (res, w, u, f)
    double *d_wrms_max_part{};  // max_red_blocks (dnrm2-style max |ratio|)
    double *d_wrms_hi{};        // max_red_blocks
    double *d_wrms_lo{};        // max_red_blocks
    int *d_wrms_flags{};        // [nonfinite, has_inf] (aliases d_fallback)
    PdeStepStats *d_step_stats{};

    // Device window buffers (W <= 4, max_dim <= 16384).
    double *d_win_y0{};         // max_dim
    double *d_win_z{};          // 4 * max_dim
    double *d_win_z_scratch{};  // max_dim (for odd-periodic Jacobi & Brusselator delta)
    double *d_win_res{};        // max_dim
    double *d_win_max_part{};   // max_red_blocks
    DeviceWindowStatus *d_win_status{};

    // Pinned host staging buffers (zero hot-loop allocation).
    double *h_y{};
    double *h_y_new{};
    double *h_atol{};
    double *h_err{};
    double *h_win_z{};  // 4 * max_dim
    PdeStepStats *h_step_stats{};
    DeviceWindowStatus *h_win_status{};

    // Pre-allocated CPU fallback buffers (zero hot-loop allocation on PCR defect).
    std::vector<double> cpu_f0;
    std::vector<double> cpu_stage_state;
    std::vector<double> cpu_stage_rhs;
    std::vector<double> cpu_u_stages;
    std::vector<double> cpu_y_new;
    std::vector<double> cpu_jac_band;
    std::vector<double> cpu_lu_band;
    std::vector<std::size_t> cpu_pivots;

    // Initial base-pointer snapshot for stability proofs.
    std::uint64_t arena_fp{};
    std::vector<std::uintptr_t> initial_ptrs;
    std::uint64_t realloc_count{};

    [[nodiscard]] std::vector<std::uintptr_t> current_ptrs() const noexcept;
    void release_all() noexcept;
    ~PdeWorkspaceState();
};

struct PdeDeviceWorkspace::Impl : PdeWorkspaceState {};

}  // namespace mosaic_ode::gpu
