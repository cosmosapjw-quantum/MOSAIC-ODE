#include "pde_workspace_internal.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace mosaic_ode::gpu {
namespace {

__global__ void window_init_slices_kernel(
    std::size_t n,
    int width,
    const double *__restrict__ y0,
    double *__restrict__ z_all) {
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const double v = y0[k];
    for (int s = 0; s < width; ++s) {
        z_all[static_cast<std::size_t>(s) * n + k] = v;
    }
}

__global__ void window_residual_brusselator_kernel(
    std::size_t n_blocks,
    int width,
    double h,
    const double *__restrict__ y0,
    const double *__restrict__ z_all,
    int blocks,
    double *__restrict__ max_part,
    int *__restrict__ failed_flag) {
    const std::size_t n = 2u * n_blocks;
    const double dx = 1.0 / static_cast<double>(n_blocks + 1u);
    const double coeff = 0.02 / (dx * dx);
    double local_max = 0.0;
    int local_bad = 0;

    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_blocks;
         i += stride) {
        for (int s = 0; s < width; ++s) {
            const double *z_cur = z_all + static_cast<std::size_t>(s) * n;
            const double *z_prev = (s == 0) ? y0 : (z_all + static_cast<std::size_t>(s - 1) * n);
            const double u = z_cur[2u * i];
            const double v = z_cur[2u * i + 1u];
            const double ul = (i == 0u) ? 1.0 : z_cur[2u * (i - 1u)];
            const double ur = (i + 1u == n_blocks) ? 1.0 : z_cur[2u * (i + 1u)];
            const double vl = (i == 0u) ? 3.0 : z_cur[2u * (i - 1u) + 1u];
            const double vr = (i + 1u == n_blocks) ? 3.0 : z_cur[2u * (i + 1u) + 1u];
            const double fu = 1.0 + u * u * v - 4.0 * u + coeff * (ul - 2.0 * u + ur);
            const double fv = 3.0 * u - u * u * v + coeff * (vl - 2.0 * v + vr);
            const double r0 = u - z_prev[2u * i] - h * fu;
            const double r1 = v - z_prev[2u * i + 1u] - h * fv;
            if (!isfinite(r0) || !isfinite(r1)) {
                local_bad = 1;
            } else {
                local_max = fmax(local_max, fmax(fabs(r0), fabs(r1)));
            }
        }
    }

    local_max = pde_warp_reduce_max(local_max);
    local_bad = pde_warp_reduce_or(local_bad);
    __shared__ double smem_max[kPdeBlockSize / 32];
    __shared__ int smem_bad[kPdeBlockSize / 32];
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    if (lane == 0) {
        smem_max[warp] = local_max;
        smem_bad[warp] = local_bad;
    }
    __syncthreads();
    if (warp == 0) {
        constexpr int kNumWarps = kPdeBlockSize / 32;
        double m = (lane < kNumWarps) ? smem_max[lane] : 0.0;
        int b = (lane < kNumWarps) ? smem_bad[lane] : 0;
        m = pde_warp_reduce_max(m);
        b = pde_warp_reduce_or(b);
        if (lane == 0) {
            max_part[blockIdx.x] = m;
            if (b != 0) atomicExch(failed_flag, 1);
        }
    }
}

__device__ __forceinline__ int clamp_idx(int x, int side) {
    return min(max(x, 0), side - 1);
}

__device__ __forceinline__ int wrap_idx(int x, int side) {
    const int r = x % side;
    return (r < 0) ? (r + side) : r;
}

__global__ void window_residual_gray_scott_kernel(
    int side,
    int width,
    double h,
    const double *__restrict__ y0,
    const double *__restrict__ z_all,
    int slice,
    double *__restrict__ max_part,
    int *__restrict__ failed_flag) {
    __shared__ double tile_u[kPdeHaloTile][kPdeHaloTile];
    __shared__ double tile_v[kPdeHaloTile][kPdeHaloTile];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * kPdeTileSize + tx;
    const int gx0 = static_cast<int>(blockIdx.x) * kPdeTileSize;
    const int gy0 = static_cast<int>(blockIdx.y) * kPdeTileSize;
    const int i = gx0 + tx;
    const int j = gy0 + ty;
    const std::size_t n = static_cast<std::size_t>(2 * side * side);
    const double h2 = static_cast<double>((side + 1) * (side + 1));

    const double *z_cur = z_all + static_cast<std::size_t>(slice) * n;
    const double *z_prev = (slice == 0) ? y0 : (z_all + static_cast<std::size_t>(slice - 1) * n);

    for (int idx = tid; idx < kPdeHaloTile * kPdeHaloTile; idx += kPdeTileSize * kPdeTileSize) {
        const int sy = idx / kPdeHaloTile;
        const int sx = idx % kPdeHaloTile;
        const int gx = clamp_idx(gx0 + sx - 1, side);
        const int gy = clamp_idx(gy0 + sy - 1, side);
        const std::size_t pos = static_cast<std::size_t>(2 * (gy * side + gx));
        tile_u[sy][sx] = z_cur[pos];
        tile_v[sy][sx] = z_cur[pos + 1u];
    }
    __syncthreads();

    double local_max = 0.0;
    int local_bad = 0;
    if (i < side && j < side) {
        const double u = tile_u[ty + 1][tx + 1];
        const double v = tile_v[ty + 1][tx + 1];
        const double lap_u = tile_u[ty + 1][tx] + tile_u[ty + 1][tx + 2] +
                             tile_u[ty][tx + 1] + tile_u[ty + 2][tx + 1] - 4.0 * u;
        const double lap_v = tile_v[ty + 1][tx] + tile_v[ty + 1][tx + 2] +
                             tile_v[ty][tx + 1] + tile_v[ty + 2][tx + 1] - 4.0 * v;
        const double fu = 2.0e-5 * h2 * lap_u - u * v * v + 0.03 * (1.0 - u);
        const double fv = 1.0e-5 * h2 * lap_v + u * v * v - 0.092 * v;
        const std::size_t pos = static_cast<std::size_t>(2 * (j * side + i));
        const double r0 = u - z_prev[pos] - h * fu;
        const double r1 = v - z_prev[pos + 1u] - h * fv;
        if (!isfinite(r0) || !isfinite(r1)) {
            local_bad = 1;
        } else {
            local_max = fmax(fabs(r0), fabs(r1));
        }
    }

    local_max = pde_warp_reduce_max(local_max);
    local_bad = pde_warp_reduce_or(local_bad);
    __shared__ double smem_max[(kPdeTileSize * kPdeTileSize) / 32];
    __shared__ int smem_bad[(kPdeTileSize * kPdeTileSize) / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        smem_max[warp] = local_max;
        smem_bad[warp] = local_bad;
    }
    __syncthreads();
    if (warp == 0) {
        constexpr int kNumWarps = (kPdeTileSize * kPdeTileSize) / 32;
        double m = (lane < kNumWarps) ? smem_max[lane] : 0.0;
        int b = (lane < kNumWarps) ? smem_bad[lane] : 0;
        m = pde_warp_reduce_max(m);
        b = pde_warp_reduce_or(b);
        if (lane == 0) {
            const int bid = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
            if (slice == 0) {
                max_part[bid] = m;
            } else {
                max_part[bid] = fmax(max_part[bid], m);
            }
            if (b != 0) atomicExch(failed_flag, 1);
        }
    }
}

__global__ void window_rb_gray_scott_kernel(
    int side,
    int color,
    double h,
    const double *__restrict__ z_prev,
    double *__restrict__ z_cur,
    int *__restrict__ failed_flag) {
    // Only opposite-color cells are loaded from global memory into the halo tile;
    // same-color cells read their own disjoint index directly (race-free under racecheck).
    __shared__ double tile_u[kPdeHaloTile][kPdeHaloTile];
    __shared__ double tile_v[kPdeHaloTile][kPdeHaloTile];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * kPdeTileSize + tx;
    const int gx0 = static_cast<int>(blockIdx.x) * kPdeTileSize;
    const int gy0 = static_cast<int>(blockIdx.y) * kPdeTileSize;
    const int i = gx0 + tx;
    const int j = gy0 + ty;
    const double h2 = static_cast<double>((side + 1) * (side + 1));

    for (int idx = tid; idx < kPdeHaloTile * kPdeHaloTile; idx += kPdeTileSize * kPdeTileSize) {
        const int sy = idx / kPdeHaloTile;
        const int sx = idx % kPdeHaloTile;
        const int gx = gx0 + sx - 1;
        const int gy = gy0 + sy - 1;
        const int cgx = clamp_idx(gx, side);
        const int cgy = clamp_idx(gy, side);
        // If clamped neighbor stays in-bounds, check its true color; if clamped back to
        // a boundary cell of the active color, we handle that via exact Neumann degree below.
        if (gx >= 0 && gx < side && gy >= 0 && gy < side && (((gx + gy) & 1) != color)) {
            const std::size_t pos = static_cast<std::size_t>(2 * (cgy * side + cgx));
            tile_u[sy][sx] = z_cur[pos];
            tile_v[sy][sx] = z_cur[pos + 1u];
        } else {
            tile_u[sy][sx] = 0.0;
            tile_v[sy][sx] = 0.0;
        }
    }
    __syncthreads();

    if (i >= side || j >= side || (((i + j) & 1) != color)) return;

    const std::size_t pos = static_cast<std::size_t>(2 * (j * side + i));
    const double u = z_cur[pos];
    const double v = z_cur[pos + 1u];
    const double ul = (i > 0) ? tile_u[ty + 1][tx] : u;
    const double ur = (i + 1 < side) ? tile_u[ty + 1][tx + 2] : u;
    const double ud = (j > 0) ? tile_u[ty][tx + 1] : u;
    const double uu = (j + 1 < side) ? tile_u[ty + 2][tx + 1] : u;
    const double vl = (i > 0) ? tile_v[ty + 1][tx] : v;
    const double vr = (i + 1 < side) ? tile_v[ty + 1][tx + 2] : v;
    const double vd = (j > 0) ? tile_v[ty][tx + 1] : v;
    const double vu = (j + 1 < side) ? tile_v[ty + 2][tx + 1] : v;

    const double deg = static_cast<double>((i > 0) + (i + 1 < side) + (j > 0) + (j + 1 < side));
    const double lap_u = ul + ur + ud + uu - 4.0 * u;
    const double lap_v = vl + vr + vd + vu - 4.0 * v;
    const double fu = 2.0e-5 * h2 * lap_u - u * v * v + 0.03 * (1.0 - u);
    const double fv = 1.0e-5 * h2 * lap_v + u * v * v - 0.092 * v;
    const double r0 = u - z_prev[pos] - h * fu;
    const double r1 = v - z_prev[pos + 1u] - h * fv;

    const Mat2 m = {
        1.0 - h * (-2.0e-5 * h2 * deg - v * v - 0.03),
        -h * (-2.0 * u * v),
        -h * (v * v),
        1.0 - h * (-1.0e-5 * h2 * deg + 2.0 * u * v - 0.092),
    };
    Mat2 inv{};
    if (!mat2_invert(m, inv)) {
        atomicExch(failed_flag, 1);
        return;
    }
    const double nu = u - (inv.a00 * r0 + inv.a01 * r1);
    const double nv = v - (inv.a10 * r0 + inv.a11 * r1);
    if (!isfinite(nu) || !isfinite(nv)) {
        atomicExch(failed_flag, 1);
        return;
    }
    z_cur[pos] = nu;
    z_cur[pos + 1u] = nv;
}

__global__ void window_residual_allen_cahn_kernel(
    int side,
    double h,
    const double *__restrict__ y0,
    const double *__restrict__ z_all,
    int slice,
    double *__restrict__ max_part,
    int *__restrict__ failed_flag) {
    __shared__ double tile[kPdeHaloTile][kPdeHaloTile];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * kPdeTileSize + tx;
    const int gx0 = static_cast<int>(blockIdx.x) * kPdeTileSize;
    const int gy0 = static_cast<int>(blockIdx.y) * kPdeTileSize;
    const int i = gx0 + tx;
    const int j = gy0 + ty;
    const std::size_t n = static_cast<std::size_t>(side * side);
    const double D = 0.0025 * static_cast<double>(side * side) * 0.25;

    const double *z_cur = z_all + static_cast<std::size_t>(slice) * n;
    const double *z_prev = (slice == 0) ? y0 : (z_all + static_cast<std::size_t>(slice - 1) * n);

    for (int idx = tid; idx < kPdeHaloTile * kPdeHaloTile; idx += kPdeTileSize * kPdeTileSize) {
        const int sy = idx / kPdeHaloTile;
        const int sx = idx % kPdeHaloTile;
        const int gx = wrap_idx(gx0 + sx - 1, side);
        const int gy = wrap_idx(gy0 + sy - 1, side);
        tile[sy][sx] = z_cur[static_cast<std::size_t>(gy * side + gx)];
    }
    __syncthreads();

    double local_max = 0.0;
    int local_bad = 0;
    if (i < side && j < side) {
        const double u = tile[ty + 1][tx + 1];
        const double lap = tile[ty + 1][tx] + tile[ty + 1][tx + 2] +
                           tile[ty][tx + 1] + tile[ty + 2][tx + 1] - 4.0 * u;
        const double fu = D * lap + u - u * u * u;
        const std::size_t pos = static_cast<std::size_t>(j * side + i);
        const double r = u - z_prev[pos] - h * fu;
        if (!isfinite(r)) {
            local_bad = 1;
        } else {
            local_max = fabs(r);
        }
    }

    local_max = pde_warp_reduce_max(local_max);
    local_bad = pde_warp_reduce_or(local_bad);
    __shared__ double smem_max[(kPdeTileSize * kPdeTileSize) / 32];
    __shared__ int smem_bad[(kPdeTileSize * kPdeTileSize) / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        smem_max[warp] = local_max;
        smem_bad[warp] = local_bad;
    }
    __syncthreads();
    if (warp == 0) {
        constexpr int kNumWarps = (kPdeTileSize * kPdeTileSize) / 32;
        double m = (lane < kNumWarps) ? smem_max[lane] : 0.0;
        int b = (lane < kNumWarps) ? smem_bad[lane] : 0;
        m = pde_warp_reduce_max(m);
        b = pde_warp_reduce_or(b);
        if (lane == 0) {
            const int bid = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
            if (slice == 0) {
                max_part[bid] = m;
            } else {
                max_part[bid] = fmax(max_part[bid], m);
            }
            if (b != 0) atomicExch(failed_flag, 1);
        }
    }
}

__global__ void window_rb_allen_cahn_kernel(
    int side,
    int color,
    double h,
    const double *__restrict__ z_prev,
    double *__restrict__ z_cur,
    int *__restrict__ failed_flag) {
    // Strictly bipartite when side is even: only opposite-color cells are loaded from global memory.
    __shared__ double tile[kPdeHaloTile][kPdeHaloTile];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * kPdeTileSize + tx;
    const int gx0 = static_cast<int>(blockIdx.x) * kPdeTileSize;
    const int gy0 = static_cast<int>(blockIdx.y) * kPdeTileSize;
    const int i = gx0 + tx;
    const int j = gy0 + ty;
    const double D = 0.0025 * static_cast<double>(side * side) * 0.25;

    for (int idx = tid; idx < kPdeHaloTile * kPdeHaloTile; idx += kPdeTileSize * kPdeTileSize) {
        const int sy = idx / kPdeHaloTile;
        const int sx = idx % kPdeHaloTile;
        const int gx = wrap_idx(gx0 + sx - 1, side);
        const int gy = wrap_idx(gy0 + sy - 1, side);
        if (((gx + gy) & 1) != color) {
            tile[sy][sx] = z_cur[static_cast<std::size_t>(gy * side + gx)];
        } else {
            tile[sy][sx] = 0.0;
        }
    }
    __syncthreads();

    if (i >= side || j >= side || (((i + j) & 1) != color)) return;

    const std::size_t pos = static_cast<std::size_t>(j * side + i);
    const double u = z_cur[pos];
    const double lap = tile[ty + 1][tx] + tile[ty + 1][tx + 2] +
                       tile[ty][tx + 1] + tile[ty + 2][tx + 1] - 4.0 * u;
    const double fu = D * lap + u - u * u * u;
    const double r = u - z_prev[pos] - h * fu;
    const double denom = 1.0 - h * (1.0 - 3.0 * u * u - 4.0 * D);
    if (!isfinite(denom) || fabs(denom) < 1.0e-12) {
        atomicExch(failed_flag, 1);
        return;
    }
    const double nu = u - r / denom;
    if (!isfinite(nu)) {
        atomicExch(failed_flag, 1);
        return;
    }
    z_cur[pos] = nu;
}

__global__ void window_jacobi_allen_cahn_odd_kernel(
    int side,
    double h,
    const double *__restrict__ z_prev,
    const double *__restrict__ z_in,
    double *__restrict__ z_out,
    int *__restrict__ failed_flag) {
    // Fallback for odd periodic side where 2-color RB coloring is not bipartite.
    __shared__ double tile[kPdeHaloTile][kPdeHaloTile];
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * kPdeTileSize + tx;
    const int gx0 = static_cast<int>(blockIdx.x) * kPdeTileSize;
    const int gy0 = static_cast<int>(blockIdx.y) * kPdeTileSize;
    const int i = gx0 + tx;
    const int j = gy0 + ty;
    const double D = 0.0025 * static_cast<double>(side * side) * 0.25;

    for (int idx = tid; idx < kPdeHaloTile * kPdeHaloTile; idx += kPdeTileSize * kPdeTileSize) {
        const int sy = idx / kPdeHaloTile;
        const int sx = idx % kPdeHaloTile;
        const int gx = wrap_idx(gx0 + sx - 1, side);
        const int gy = wrap_idx(gy0 + sy - 1, side);
        tile[sy][sx] = z_in[static_cast<std::size_t>(gy * side + gx)];
    }
    __syncthreads();

    if (i >= side || j >= side) return;
    const std::size_t pos = static_cast<std::size_t>(j * side + i);
    const double u = tile[ty + 1][tx + 1];
    const double lap = tile[ty + 1][tx] + tile[ty + 1][tx + 2] +
                       tile[ty][tx + 1] + tile[ty + 2][tx + 1] - 4.0 * u;
    const double fu = D * lap + u - u * u * u;
    const double r = u - z_prev[pos] - h * fu;
    const double denom = 1.0 - h * (1.0 - 3.0 * u * u - 4.0 * D);
    if (!isfinite(denom) || fabs(denom) < 1.0e-12) {
        atomicExch(failed_flag, 1);
        return;
    }
    const double nu = u - r / denom;
    if (!isfinite(nu)) {
        atomicExch(failed_flag, 1);
        return;
    }
    z_out[pos] = nu;
}

__global__ void window_copy_if_ok_kernel(
    std::size_t n,
    const double *__restrict__ src,
    double *__restrict__ dst,
    int *__restrict__ failed_flag) {
    if (atomicAdd(failed_flag, 0) != 0) return;
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    dst[k] = src[k];
}

__global__ void window_reduce_status_kernel(
    int blocks,
    const double *__restrict__ max_part,
    int *__restrict__ failed_flag,
    DeviceWindowStatus *__restrict__ status_out) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    double m = 0.0;
    for (int b = lane; b < blocks; b += 32) {
        m = fmax(m, max_part[b]);
    }
    m = pde_warp_reduce_max(m);
    if (lane == 0) {
        status_out->max_residual = m;
        status_out->failed = atomicAdd(failed_flag, 0);
        status_out->reserved = 0;
    }
}

bool validate_window_cfg(const PdeWindowConfig &cfg, std::size_t max_dim) noexcept {
    if (cfg.width != 1 && cfg.width != 2 && cfg.width != 4) return false;
    if (cfg.max_iters < 0 || cfg.max_iters > MOSAIC_PDE_MAX_WINDOW_ITERS) return false;
    if (!std::isfinite(cfg.h) || !(cfg.h > 0.0)) return false;
    if (!std::isfinite(cfg.tol) || !(cfg.tol > 0.0)) return false;
    if (cfg.dim < 2 || static_cast<std::size_t>(cfg.dim) > max_dim) return false;

    if (cfg.model_id == MOSAIC_PDE_MODEL_BRUSSELATOR_1D) {
        return cfg.side == 0 && (cfg.dim & 1) == 0;
    }
    if (cfg.model_id == MOSAIC_PDE_MODEL_GRAY_SCOTT_2D) {
        return cfg.side >= 2 && cfg.side <= 90 && (2 * cfg.side * cfg.side == cfg.dim);
    }
    if (cfg.model_id == MOSAIC_PDE_MODEL_ALLEN_CAHN_2D) {
        return cfg.side >= 2 && cfg.side <= 128 && (cfg.side * cfg.side == cfg.dim);
    }
    return false;
}

}  // namespace

mosaic_status PdeDeviceWorkspace::window_bdf1_precond_solve(
    const PdeWindowConfig &cfg,
    const double *d_y0,
    double *d_z_out,
    PdeStepStats &stats_out,
    mosaic_work_counters &work) noexcept {
    stats_out = {};
    stats_out.status = MOSAIC_NUMERICAL_FAILURE;
    if (d_y0 == nullptr || d_z_out == nullptr || d_y0 == d_z_out ||
        !validate_window_cfg(cfg, impl_->max_dim)) {
        return MOSAIC_INVALID_ARGUMENT;
    }

    const std::size_t n = static_cast<std::size_t>(cfg.dim);
    const int n_grid = static_cast<int>((n + kPdeBlockSize - 1u) / kPdeBlockSize);
    const int b_grid = static_cast<int>((n / 2u + kPdeBlockSize - 1u) / kPdeBlockSize);
    const dim3 tile_block(kPdeTileSize, kPdeTileSize, 1);
    const dim3 tile_grid =
        (cfg.model_id == MOSAIC_PDE_MODEL_BRUSSELATOR_1D)
            ? dim3(1u, 1u, 1u)
            : dim3(static_cast<unsigned int>((cfg.side + kPdeTileSize - 1) / kPdeTileSize),
                   static_cast<unsigned int>((cfg.side + kPdeTileSize - 1) / kPdeTileSize),
                   1u);
    const int tile_blocks = static_cast<int>(tile_grid.x * tile_grid.y);

    if (cudaMemsetAsync(impl_->d_fallback, 0, 2u * sizeof(int), impl_->stream) != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    window_init_slices_kernel<<<n_grid, kPdeBlockSize, 0, impl_->stream>>>(
        n, cfg.width, d_y0, d_z_out);
    work.cuda_kernel_launches += 1u;
    if (cudaGetLastError() != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }

    int res_blocks = 1;
    for (int iter = 0; iter <= cfg.max_iters; ++iter) {
        if (cfg.model_id == MOSAIC_PDE_MODEL_BRUSSELATOR_1D) {
            res_blocks = std::min(impl_->max_red_blocks, b_grid);
            window_residual_brusselator_kernel<<<res_blocks, kPdeBlockSize, 0, impl_->stream>>>(
                n / 2u, cfg.width, cfg.h, d_y0, d_z_out, res_blocks,
                impl_->d_win_max_part, impl_->d_fallback);
            work.cuda_kernel_launches += 1u;
        } else if (cfg.model_id == MOSAIC_PDE_MODEL_GRAY_SCOTT_2D) {
            res_blocks = tile_blocks;
            for (int s = 0; s < cfg.width; ++s) {
                window_residual_gray_scott_kernel<<<tile_grid, tile_block, 0, impl_->stream>>>(
                    cfg.side, cfg.width, cfg.h, d_y0, d_z_out, s,
                    impl_->d_win_max_part, impl_->d_fallback);
                work.cuda_kernel_launches += 1u;
                if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;
            }
        } else {
            res_blocks = tile_blocks;
            for (int s = 0; s < cfg.width; ++s) {
                window_residual_allen_cahn_kernel<<<tile_grid, tile_block, 0, impl_->stream>>>(
                    cfg.side, cfg.h, d_y0, d_z_out, s,
                    impl_->d_win_max_part, impl_->d_fallback);
                work.cuda_kernel_launches += 1u;
                if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;
            }
        }
        if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

        window_reduce_status_kernel<<<1, 32, 0, impl_->stream>>>(
            res_blocks, impl_->d_win_max_part, impl_->d_fallback, impl_->d_win_status);
        work.cuda_kernel_launches += 1u;
        if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

        if (cudaMemcpyAsync(impl_->h_win_status, impl_->d_win_status, sizeof(DeviceWindowStatus),
                            cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess) {
            drain_stream_on_error(impl_->stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_d2h_bytes += static_cast<std::uint64_t>(sizeof(DeviceWindowStatus));

        const auto sync_start = std::chrono::steady_clock::now();
        const cudaError_t rc = cudaStreamSynchronize(impl_->stream);
        add_sync_ns(sync_start, &work);
        if (rc != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

        stats_out.window_iters = iter;
        stats_out.max_residual = impl_->h_win_status->max_residual;
        stats_out.pcr_fallback = impl_->h_win_status->failed;

        if (impl_->h_win_status->failed != 0 || !std::isfinite(stats_out.max_residual)) {
            work.fallbacks += 1u;
            stats_out.status = MOSAIC_NUMERICAL_FAILURE;
            return MOSAIC_NUMERICAL_FAILURE;
        }
        if (stats_out.max_residual <= cfg.tol) {
            stats_out.status = MOSAIC_OK;
            return MOSAIC_OK;
        }
        if (iter == cfg.max_iters) {
            stats_out.status = MOSAIC_NUMERICAL_FAILURE;
            return MOSAIC_NUMERICAL_FAILURE;
        }

        // One overlapping causal Gauss-Seidel sweep across k = 0..W-1.
        if (cfg.model_id == MOSAIC_PDE_MODEL_BRUSSELATOR_1D) {
            const mosaic_status st = brusselator_bdf1_window_sweep(
                cfg, d_y0, d_z_out, work);
            if (st != MOSAIC_OK) return st;
        } else if (cfg.model_id == MOSAIC_PDE_MODEL_GRAY_SCOTT_2D) {
            for (int s = 0; s < cfg.width; ++s) {
                const double *z_prev = (s == 0) ? d_y0 : (d_z_out + static_cast<std::size_t>(s - 1) * n);
                double *z_cur = d_z_out + static_cast<std::size_t>(s) * n;
                for (int color = 0; color < 2; ++color) {
                    window_rb_gray_scott_kernel<<<tile_grid, tile_block, 0, impl_->stream>>>(
                        cfg.side, color, cfg.h, z_prev, z_cur, impl_->d_fallback);
                    work.cuda_kernel_launches += 1u;
                    if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;
                }
            }
        } else {
            for (int s = 0; s < cfg.width; ++s) {
                const double *z_prev = (s == 0) ? d_y0 : (d_z_out + static_cast<std::size_t>(s - 1) * n);
                double *z_cur = d_z_out + static_cast<std::size_t>(s) * n;
                if ((cfg.side & 1) == 0) {
                    for (int color = 0; color < 2; ++color) {
                        window_rb_allen_cahn_kernel<<<tile_grid, tile_block, 0, impl_->stream>>>(
                            cfg.side, color, cfg.h, z_prev, z_cur, impl_->d_fallback);
                        work.cuda_kernel_launches += 1u;
                        if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;
                    }
                } else {
                    window_jacobi_allen_cahn_odd_kernel<<<tile_grid, tile_block, 0, impl_->stream>>>(
                        cfg.side, cfg.h, z_prev, z_cur, impl_->d_win_z_scratch, impl_->d_fallback);
                    work.cuda_kernel_launches += 1u;
                    if (cudaGetLastError() != cudaSuccess) {
                        drain_stream_on_error(impl_->stream, &work);
                        return MOSAIC_INTERNAL_ERROR;
                    }
                    window_copy_if_ok_kernel<<<n_grid, kPdeBlockSize, 0, impl_->stream>>>(
                        n, impl_->d_win_z_scratch, z_cur, impl_->d_fallback);
                    work.cuda_kernel_launches += 1u;
                    if (cudaGetLastError() != cudaSuccess) {
                        drain_stream_on_error(impl_->stream, &work);
                        return MOSAIC_INTERNAL_ERROR;
                    }
                }
            }
        }
    }
    stats_out.status = MOSAIC_NUMERICAL_FAILURE;
    return MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status PdeDeviceWorkspace::window_bdf1_solve_host(
    const PdeWindowConfig &cfg,
    const double *y0_in,
    double *z_out,
    PdeStepStats &stats_out,
    mosaic_work_counters &work) noexcept {
    stats_out = {};
    if (y0_in == nullptr || z_out == nullptr || !validate_window_cfg(cfg, impl_->max_dim)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t n = static_cast<std::size_t>(cfg.dim);
    for (std::size_t k = 0; k < n; ++k) {
        if (!std::isfinite(y0_in[k])) return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t in_bytes = n * sizeof(double);
    std::memcpy(impl_->h_y, y0_in, in_bytes);
    if (cudaMemcpyAsync(impl_->d_win_y0, impl_->h_y, in_bytes,
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<std::uint64_t>(in_bytes);

    const mosaic_status st = window_bdf1_precond_solve(
        cfg, impl_->d_win_y0, impl_->d_win_z, stats_out, work);
    if (st != MOSAIC_OK) {
        return st;
    }

    const std::size_t out_bytes = static_cast<std::size_t>(cfg.width) * in_bytes;
    if (cudaMemcpyAsync(impl_->h_win_z, impl_->d_win_z, out_bytes,
                        cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<std::uint64_t>(out_bytes);

    const auto sync_start = std::chrono::steady_clock::now();
    const cudaError_t rc = cudaStreamSynchronize(impl_->stream);
    add_sync_ns(sync_start, &work);
    if (rc != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

    std::memcpy(z_out, impl_->h_win_z, out_bytes);
    return MOSAIC_OK;
}

}  // namespace mosaic_ode::gpu
