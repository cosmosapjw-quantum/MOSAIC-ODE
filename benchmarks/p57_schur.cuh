#pragma once
#include "p56_schur.cuh"

// Keep P56's guarded FP64 factorization and RHS order. A separate
// resident specialization for <=64 CTAs caches all elimination factors
// for the current attempt. The global tree still carries the Schur
// endpoints linking CTAs. All eight dependent RHS reuse the same cache.
namespace p56::cached {
using namespace schur;
#define P57_DEV __device__ __forceinline__
constexpr int limit_tiles = TILE/2;
struct Entry {
    LU lu;
    Mat tl, tr, to_l, to_r;
};
struct Cache {
    Entry local[TILE];
    Entry upper[limit_tiles];
};
static_assert(sizeof(Cache)==32256 && 2*TILE*sizeof(Vec)==4096, "SM86 layout");

P57_DEV void gather(int n, const Node* work, Cache& cache) {
    const int i = threadIdx.x, j = blockIdx.x*TILE + i;
    if (i && j<n) {
        const Node& z = work[j];
        cache.local[i] = {z.lu,z.tl,z.tr,z.to_l,z.to_r};
    }
    if (!blockIdx.x && i<int(gridDim.x)) {
        const Node& z = work[i*TILE];
        if (i) cache.upper[i] = {z.lu,z.tl,z.tr,z.to_l,z.to_r};
        else cache.upper[0].lu = z.lu;
    }
    // Root 0 has no reconstruction couplings. Partial tiles must never
    // prefetch inactive nodes, whose global memory is uninitialized.
    __syncthreads();
}

// Each eliminated node publishes its two outgoing RHS contributions
// once. Its own normalized RHS remains in its thread until reconstruction.
template<bool Local>
P57_DEV Vec forward(int n, Entry* tree, Vec g, Vec* sends, Vec& edge) {
    const int i = threadIdx.x;
    const int end = Local && n == TILE+1 ? TILE : n;
    edge = {};
    #pragma unroll 1
    for (int s=1; s<end; s*=2) {
        if (i<end && (i & (2*s-1)) == s) {
            const Entry& z = tree[i];
            g = apply(z.lu,g);
            sends[2*i] = mul(z.to_l,g);
            sends[2*i+1] = mul(z.to_r,g);
        }
        __syncthreads();
        if (i<end && (i & (2*s-1)) == 0) {
            if (i>=s) g = sub(g,sends[2*(i-s)+1]);
            if (i+s<end) g = sub(g,sends[2*(i+s)]);
            if (Local && i==0 && n==TILE+1) edge = sub(edge,sends[2*(TILE-s)+1]);
        }
    }
    return g;
}

template<bool Local>
P57_DEV void backward(int n, const Entry* tree, Vec g, Vec* values, int* fail) {
    const int i = threadIdx.x;
    const int end = Local && n == TILE+1 ? TILE : n;
    // x_i = D_i^{-1}g_i - T_L x_{i-s} - T_R x_{i+s}.
    __syncthreads();
    #pragma unroll 1
    for (int s=TILE/2; s>0; s/=2) {
        if (s>=end) continue;
        if (i<end && (i & (2*s-1)) == s) {
            const Entry& z = tree[i];
            g = sub(g,mul(z.tl,values[i-s]));
            if (i+s<n) g = sub(g,mul(z.tr,values[i+s]));
            values[i] = g;
            if (!finite_vec(g)) atomicOr(fail,1);
        }
        __syncthreads();
    }
}

P57_DEV void solve(int n, const double* b, double* x, Node* work, int* fail, Cache& cache) {
    using namespace schur;
    const auto grid = cooperative_groups::this_grid();
    if (!valid_launch(n) || int(gridDim.x) > limit_tiles) {
        atomicOr(fail,1);
        grid.sync();
        return;
    }
    // The two passes have disjoint lifetimes. At the local-to-interface
    // and interface-to-local transitions grid.sync() protects reuse.
    // The interface's own transition has an explicit CTA barrier below.
    // Forward uses a left/right pair per eliminated node. Backward
    // reuses the same Vec array for reconstructed nodal values.
    __shared__ Vec exchange[2*TILE];
    Vec* const sends = exchange;
    Vec* const values = exchange;
    const int i=threadIdx.x, base=blockIdx.x*TILE, j=base+i;
    const int count = n-base>TILE ? TILE+1 : n-base;
    Vec edge{}, g = j<n ? Vec{b[2*j], b[2*j+1]} : Vec{};
    g = forward<true>(count,cache.local,g,sends,edge);
    if (!i) {
        work[base].g0 = g;
        work[base].g1 = edge;
    }
    grid.sync();
    if (blockIdx.x==0) {
        Vec v{}, unused{};
        const int m = gridDim.x;
        if (i<m) {
            v = work[i*TILE].g0;
            if (i) v = add_rhs(v, work[(i-1)*TILE].g1);
        }
        v = forward<false>(m,cache.upper,v,sends,unused);
        __syncthreads();
        if (i==0) values[0] = apply(cache.upper[0].lu,v);
        backward<false>(m,cache.upper,v,values,fail);
        if (i<m) {
            work[i*TILE].g0 = values[i];
            if (!finite_vec(values[i])) atomicOr(fail,1);
        }
    }
    grid.sync();
    if (i==0) {
        values[0] = work[base].g0;
        if (count>TILE) values[TILE] = work[base+TILE].g0;
    }
    backward<true>(count,cache.local,g,values,fail);
    if (j<n) {
        x[2*j] = values[i].x;
        x[2*j+1] = values[i].y;
    }
    grid.sync();
}
#undef P57_DEV
} // namespace p56::cached
