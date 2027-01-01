#pragma once
#include "p57_device.cuh"
#include "p58_small_schur.cuh"

// P56's controller, residual and full-trajectory contract, using the
// replicated warp Schur and tile-local stage halo reconstruction.
namespace p56 {
// scratch: 12*dim + 4*gridDim.x + 128 doubles, dim=2*cells. trace and audit_ys,
// if provided, hold max_attempts records and max_attempts*dim doubles,
// respectively. Indexing includes prefix attempts. Outputs before s->next
// belong to the caller. The ledger records the committed state after each
// trial, including unchanged y on rejection.
__global__ void integrate_small(State* s, int cells, double* y, const double* schedule,
                          double* outputs, double* scratch, Trace* trace,
                          double* audit_ys, int max_attempts, void* schur_mem, unsigned long long* echo) {
    const auto grid = cooperative_groups::this_grid();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool invalid = cells < 16 || cells > TILE*small::limit_tiles || blockDim.x != TILE ||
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
#ifdef MOSAIC_P58_REGISTER
    small::Cache cache;
#else
    __shared__ small::Cache cache;
#endif
    __shared__ schur::Vec z[TILE+2];
    __shared__ double c_by_h[8][8];
    const int lane=threadIdx.x;
    const int base=blockIdx.x*TILE;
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
        // The factor call has a block barrier before any c_by_h read.
        if (lane<64 && (lane%8)<(lane/8))
            c_by_h[lane/8][lane%8]=trajectory::stage_c[lane/8][lane%8]/h;
        factor(cells, y, shift, q, work, &s->fail);
        if (s->fail) {
            if (!i) s->status = 3;
            return;
        }
        small::gather(cells, work, cache);
        for (int stage = 0; stage < 8; ++stage) {
            // Previous-stage vectors were published by solve's last
            // grid barrier. Reconstruct two halos on this CTA in exactly
            // the same summation order as their owners.
            double u=0., v=0., b0=0., b1=0., hu=0., hv=0.;
            const int halo = lane==0 ? base-1 : base+TILE;
            const bool halo_live = lane<2 && halo>=0 && halo<cells;
            for (int j=0; j<stage; ++j) {
                const double a=trajectory::stage_a[stage][j];
                const double* prior=stages+j*dim;
                if (live) {
                    const double c=c_by_h[stage][j];
                    const double x0=prior[k], x1=prior[k+1];
                    u+=a*x0; v+=a*x1;
                    b0+=c*x0; b1+=c*x1;
                }
                if (halo_live) { hu+=a*prior[2*halo]; hv+=a*prior[2*halo+1]; }
            }
            if (live) z[lane+1]={y[k]+u,y[k+1]+v};
            if (halo_live) z[lane ? TILE+1 : 0]={y[2*halo]+hu,y[2*halo+1]+hv};
            __syncthreads();
            if (live) {
                const auto w=z[lane+1];
                const auto l=i ? z[lane] : schur::Vec{1.,3.};
                const auto r=i+1<cells ? z[lane+2] : schur::Vec{1.,3.};
                rhs[k]=(1.+w.x*w.x*w.y-4.*w.x+q*(l.x-2.*w.x+r.x))+b0;
                rhs[k+1]=(3.*w.x-w.x*w.x*w.y+q*(l.y-2.*w.y+r.y))+b1;
            }
            double* x=stages+stage*dim;
            // stats occupies 33*m doubles. The reserved scratch tail
            // contains 2*dim+4*m slots beyond stats' start. Use a
            // dedicated extra 128 doubles beyond the latter capacity.
            small::solve(cells,rhs,x,stats+2*dim+4*gridDim.x,&s->fail,cache);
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
