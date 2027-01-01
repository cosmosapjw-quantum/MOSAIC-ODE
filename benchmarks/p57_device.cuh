#pragma once
#include "p56_device.cuh"
#include "p57_schur.cuh"

// P56's controller, residual and full-trajectory contract, using the
// small-grid factor cache. Larger grids still run the P56 kernel.
namespace p56 {
// scratch: 12*dim + 4*gridDim.x doubles, dim=2*cells. trace and audit_ys,
// if provided, hold max_attempts records and max_attempts*dim doubles,
// respectively. Indexing includes prefix attempts. Outputs before s->next
// belong to the caller. The ledger records the committed state after each
// trial, including unchanged y on rejection.
__global__ void integrate_cached(State* s, int cells, double* y, const double* schedule,
                          double* outputs, double* scratch, Trace* trace,
                          double* audit_ys, int max_attempts, void* schur_mem, unsigned long long* echo) {
    const auto grid = cooperative_groups::this_grid();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool invalid = cells < 16 || cells > TILE*cached::limit_tiles || blockDim.x != TILE ||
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
    __shared__ cached::Cache cache;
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
        cached::gather(cells, work, cache);
        for (int stage = 0; stage < 8; ++stage) {
            double b0 = 0., b1 = 0.;
            if (stage && live) {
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
            // Stage zero uses the already synchronized initial state.
            if (stage) grid.sync();
            if (live) {
                const double* z = stage ? tmp : y;
                const double u = z[k], v = z[k+1];
                const double ul = i ? z[k-2] : 1., ur = i+1<cells ? z[k+2] : 1.;
                const double vl = i ? z[k-1] : 3., vr = i+1<cells ? z[k+3] : 3.;
                rhs[k] = (1. + u*u*v - 4.*u + q*(ul-2.*u+ur)) + b0;
                rhs[k+1] = (3.*u - u*u*v + q*(vl-2.*v+vr)) + b1;
            }
            // The first solve read is lane-local. Its own collective orders later reuse.
            double* x = stages + stage*dim;
            cached::solve(cells, rhs, x, work, &s->fail, cache);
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
