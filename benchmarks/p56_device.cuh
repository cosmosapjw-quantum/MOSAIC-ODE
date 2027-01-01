#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cooperative_groups.h>
#include "p56_common.hpp"
#include "p56_schur.cuh"

// One cooperative grid advances ONE IVP. The whole grid must be resident.
// The PI update is shared with the CPU. This file owns neither host policy
// nor the checkpoint used to recover from an incomplete device transaction.
namespace p56 {
namespace trajectory {
static_assert(TILE == 128, "four full warps per CTA required");

// CUDA constant memory needs a compile-time initializer. The scalar indices
// are constant even with NVCC's host-only constexpr arrays.
#define P56_ROW(m, i) {m[i][0], m[i][1], m[i][2], m[i][3], m[i][4], m[i][5], m[i][6], m[i][7]}
#define P56_TABLE(m) {P56_ROW(m,0), P56_ROW(m,1), P56_ROW(m,2), P56_ROW(m,3), \
                      P56_ROW(m,4), P56_ROW(m,5), P56_ROW(m,6), P56_ROW(m,7)}
static __device__ __constant__ double stage_a[8][8] = P56_TABLE(A);
static __device__ __constant__ double stage_c[8][8] = P56_TABLE(C);
static __device__ __constant__ double weight[8] =
    {B[0], B[1], B[2], B[3], B[4], B[5], B[6], B[7]};
#undef P56_TABLE
#undef P56_ROW

__device__ __forceinline__ double warp_sum(double v) {
    for (int d = 16; d; d >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ double warp_max(double v) {
    for (int d = 16; d; d >>= 1)
        v = fmax(v, __shfl_down_sync(0xffffffffu, v, d));
    return v;
}

// Use the original rows, never the condensed or pivoted matrix. Store four
// infinity norms for every stage. Tail lanes contribute exact zeros.
__device__ __forceinline__ void residual(
    const double* y, const double* rhs, const double* x, int i, int n,
    double q, double shift, double* stats, double (*partial)[4]) {
    const int k = 2*i;
    double wmax = 0., xmax = 0., bmax = 0., rmax = 0.;
    if (i < n) {
        const double u = y[k], v = y[k+1];
        const double a = shift - (2.*u*v - 4. - 2.*q), b = -u*u;
        const double c = 2.*u*v - 3., d = shift - (-u*u - 2.*q);
        const double s = x[k], z = x[k+1];
        const double r0 = (rhs[k] - a*s - b*z)
            + q*((i ? x[k-2] : 0.) + (i+1<n ? x[k+2] : 0.));
        const double r1 = (rhs[k+1] - c*s - d*z)
            + q*((i ? x[k-1] : 0.) + (i+1<n ? x[k+3] : 0.));
        wmax = fmax(fabs(a)+fabs(b), fabs(c)+fabs(d)) + q*((i>0) + (i+1<n));
        xmax = fmax(fabs(s), fabs(z));
        bmax = fmax(fabs(rhs[k]), fabs(rhs[k+1]));
        rmax = isfinite(r0) && isfinite(r1) ? fmax(fabs(r0),fabs(r1)) : CUDART_INF;
    }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    wmax = warp_max(wmax);
    xmax = warp_max(xmax);
    bmax = warp_max(bmax);
    rmax = warp_max(rmax);
    if (!lane) {
        partial[warp][0] = wmax;
        partial[warp][1] = xmax;
        partial[warp][2] = bmax;
        partial[warp][3] = rmax;
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        const int j = threadIdx.x;
        stats[j*gridDim.x+blockIdx.x] = fmax(fmax(partial[0][j],partial[1][j]),
                                             fmax(partial[2][j],partial[3][j]));
    }
    // The next RHS barrier precedes any reuse of partial.
}

__device__ __forceinline__ double norm_max(const double* a) {
    double x = 0.;
    for (int j = threadIdx.x % 32; j < int(gridDim.x); j += 32) x = fmax(x, a[j]);
    return warp_max(x);
}

// Invoked by CTA 0 only. No grid state is committed until all eight original
// residuals, the trial vector and the error estimate are known to be finite.
__device__ inline void decide(State* s, Trace* trace, double h, double target,
                              bool clipped, const double* stats, int dim) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ double eta[8];
    const int g = gridDim.x;
    for (int stage = warp; stage < 8; stage += 4) {
        const double* r = stats + 4*stage*g;
        const double w = norm_max(r), x = norm_max(r+g);
        const double b = norm_max(r+2*g), res = norm_max(r+3*g);
        if (!lane) {
            const double den = w*x + b;
            eta[stage] = !isfinite(den) || !isfinite(res) ? CUDART_INF :
                         den > 0. ? res/den : (x == 0. && b == 0. ? 0. : CUDART_INF);
        }
    }
    double sum = 0.;
    if (!warp) {
        for (int j = lane; j < g; j += 32) sum += stats[32*g+j];
        sum = warp_sum(sum);
    }
    __syncthreads();
    if (!threadIdx.x) {
        double worst = 0.;
        for (int j=0; j<8; ++j) worst = fmax(worst, eta[j]);
        const double err = sqrt(sum / dim);
        if (!(worst <= 1.e-11) || !isfinite(err)) {
            s->status = 4;
            return;
        }
        if (trace) trace[s->attempts] = {s->t, h, err, worst, s->prev, int(err <= 1.)};
        advance(*s, h, target, clipped, err, worst);
    }
}
} // namespace trajectory

// scratch: 12*dim + 4*gridDim.x doubles, dim=2*cells. trace and audit_ys,
// if provided, hold max_attempts records and max_attempts*dim doubles,
// respectively. Indexing includes prefix attempts. Outputs before s->next
// belong to the caller. The ledger records the committed state after each
// trial, including unchanged y on rejection.
__global__ void integrate(State* s, int cells, double* y, const double* schedule,
                          double* outputs, double* scratch, Trace* trace,
                          double* audit_ys, int max_attempts, void* schur_mem, unsigned long long* echo) {
    const auto grid = cooperative_groups::this_grid();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool invalid = cells < 16 || cells > TILE*TILE || blockDim.x != TILE ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        int(gridDim.x) != (cells+TILE-1)/TILE || s->fail || s->status ||
        s->next < 1 || s->next > 101 || s->attempts < 0 ||
        s->accepted < 0 || s->rejected < 0 || s->attempts-s->accepted != s->rejected ||
        !isfinite(s->prev) || (s->prev < 0. && s->prev != -1.) || s->prev > 1. ||
        (s->prev_rejected != 0 && s->prev_rejected != 1) || !isfinite(s->t) ||
        !isfinite(s->h) || !(s->h > 0.) ||
        !(s->rtol > 0.) || !(s->atol > 0.) || !isfinite(s->rtol) || !isfinite(s->atol);
    grid.sync();
    if (invalid) {
        if (grid.thread_rank() == 0) s->status = 1;
        return;
    }
    if (!i) *echo = packet(*s);
    const int dim = 2*cells, k = 2*i;
    const bool live = i < cells;
    const double dx = 1./(cells + 1.);
    const double q = .02/(dx*dx);
    auto* work = static_cast<Node*>(schur_mem);
    double* stages = scratch;
    double* rhs = stages + 8*dim;
    double* tmp = rhs + dim;
    double* stats = tmp + dim; // 33 doubles per CTA
    __shared__ double partial[4][4], wrms[4];
    if (live && s->attempts == 0) {
        outputs[k] = y[k];
        outputs[k+1] = y[k+1];
    }
    grid.sync();
    while (s->next < 101) {
        const int attempt = s->attempts, next = s->next, accepted = s->accepted;
        if (attempt >= max_attempts) {
            if (!i) s->status = 5;
            return;
        }
        const double t = s->t, target = schedule[next], proposed = s->h;
        const bool clipped = proposed >= target-t || t+proposed >= target;
        const double h = clipped ? target-t : proposed;
        if (!(h >= 1.e-15 && t+h > t) || !isfinite(proposed) || !isfinite(target)) {
            if (!i) s->status = 2;
            return;
        }
        const double shift = 1./(gamma_r*h);
        factor(cells, y, shift, q, work, &s->fail);
        if (s->fail) {
            if (!i) s->status = 3;
            return;
        }
        for (int stage = 0; stage < 8; ++stage) {
            double b0 = 0., b1 = 0.;
            if (live) {
                double u = 0., v = 0.;
                for (int j=0; j<stage; ++j) {
                    const double a = trajectory::stage_a[stage][j];
                    const double c = trajectory::stage_c[stage][j] / h;
                    const double x0 = stages[j*dim+k], x1 = stages[j*dim+k+1];
                    u += a*x0;
                    v += a*x1;
                    b0 += c*x0;
                    b1 += c*x1;
                }
                tmp[k] = y[k]+u;
                tmp[k+1] = y[k+1]+v;
            }
            grid.sync();
            if (live) {
                const double u = tmp[k], v = tmp[k+1];
                const double ul = i ? tmp[k-2] : 1., ur = i+1<cells ? tmp[k+2] : 1.;
                const double vl = i ? tmp[k-1] : 3., vr = i+1<cells ? tmp[k+3] : 3.;
                rhs[k] = (1. + u*u*v - 4.*u + q*(ul-2.*u+ur)) + b0;
                rhs[k+1] = (3.*u - u*u*v + q*(vl-2.*v+vr)) + b1;
            }
            // The first solve read is lane-local. Its own collective orders later reuse.
            double* x = stages + stage*dim;
            solve(cells, rhs, x, work, &s->fail);
            if (s->fail) {
                if (!i) s->status = 3;
                return;
            }
            trajectory::residual(y, rhs, x, i, cells, q, shift,
                                 stats + 4*stage*gridDim.x, partial);
        }
        double sum = 0.;
        if (live) {
            for (int j=k; j<=k+1; ++j) {
                double change = 0.;
                for (int m=0; m<8; ++m) change += trajectory::weight[m]*stages[m*dim+j];
                tmp[j] = y[j]+change;
                const double scale = s->atol + s->rtol*fmax(fabs(y[j]), fabs(tmp[j]));
                const double ratio = stages[7*dim+j] / scale;
                sum += isfinite(scale) && isfinite(tmp[j]) && isfinite(ratio) ?
                       ratio*ratio : CUDART_INF;
            }
        }
        sum = trajectory::warp_sum(sum);
        if (threadIdx.x % 32 == 0) wrms[threadIdx.x / 32] = sum;
        __syncthreads();
        if (!threadIdx.x)
            stats[32*gridDim.x + blockIdx.x] = (wrms[0]+wrms[1]) + (wrms[2]+wrms[3]);
        grid.sync();
        if (!blockIdx.x) trajectory::decide(s, trace, h, target, clipped, stats, dim);
        grid.sync();
        if (s->status) return;
        if (live) {
            const bool commit = s->accepted > accepted;
            for (int j=k; j<=k+1; ++j) {
                if (commit) {
                    y[j] = tmp[j];
                    if (clipped) outputs[next*dim+j] = tmp[j];
                }
                if (audit_ys) audit_ys[static_cast<size_t>(attempt)*dim+j] = y[j];
            }
        }
        grid.sync();
    }
}
} // namespace p56
