#pragma once
#include "p57_schur.cuh"

// FP64 nested Schur for <=32 separators. Every tile's first warp
// independently reconstructs both separator values needed by that tile.
// Local pivoting, factor order and original-row checks remain unchanged.
namespace p56::small {
using namespace schur;
using cached::Entry;
constexpr int limit_tiles = 32;
struct Cache {
#ifdef MOSAIC_P58_REGISTER
    // Must have per-thread automatic storage in the calling kernel.
    Entry local, upper;
#else
    Entry local[TILE];
    Entry upper[limit_tiles];
#endif
};
#define P58_DEV __device__ __forceinline__

P58_DEV void gather(int n, const Node* work, Cache& cache) {
    const int i=threadIdx.x, j=blockIdx.x*TILE+i;
#ifdef MOSAIC_P58_REGISTER
    // Never read coupling fields for the root, nor inactive factor slots.
    cache={};
    if (i && j<n) {
        const Node& z=work[j];
        cache.local={z.lu,z.tl,z.tr,z.to_l,z.to_r};
    }
    if (i<int(gridDim.x) && i<limit_tiles) {
        const Node& z=work[i*TILE];
        if (i) cache.upper={z.lu,z.tl,z.tr,z.to_l,z.to_r};
        else cache.upper.lu=z.lu;
    }
#else
    if (i && j<n) {
        const Node& z=work[j];
        cache.local[i]={z.lu,z.tl,z.tr,z.to_l,z.to_r};
    }
    if (i<int(gridDim.x) && i<limit_tiles) {
        const Node& z=work[i*TILE];
        if (i) cache.upper[i]={z.lu,z.tl,z.tr,z.to_l,z.to_r};
        else cache.upper[0].lu=z.lu;
    }
    __syncthreads();
#endif
}

#ifdef MOSAIC_P58_REGISTER
// At stride s only lanes with low bit s send. Each lane publishes
// exactly once, so later levels never overwrite an earlier message.
static_assert(TILE==128, "seven local levels");
P58_DEV Vec forward_lane(int n, const Entry& e, Vec g, Vec* sends, Vec& edge) {
    const int i=threadIdx.x, end=n>TILE ? TILE : n;
    edge={};
    #pragma unroll
    for (int s=1; s<TILE; s*=2) {
        if (s>=end) continue;
        if (i<end && (i&(2*s-1))==s) {
            g=apply(e.lu,g);
            sends[2*i]=mul(e.to_l,g);
            sends[2*i+1]=mul(e.to_r,g);
        }
        __syncthreads();
        if (i<end && !(i&(2*s-1))) {
            if (i>=s) g=sub(g,sends[2*(i-s)+1]);
            if (i+s<end) g=sub(g,sends[2*(i+s)]);
            if (!i && n>TILE) edge=sub(edge,sends[2*(TILE-s)+1]);
        }
    }
    return g;
}

P58_DEV void backward_lane(int n, const Entry& e, Vec g, Vec* values, int* fail) {
    const int i=threadIdx.x, end=n>TILE ? TILE : n;
    __syncthreads();
    #pragma unroll
    for (int s=TILE/2; s; s/=2) {
        if (s>=end) continue;
        if (i<end && (i&(2*s-1))==s) {
            g=sub(g,mul(e.tl,values[i-s]));
            if (i+s<n) g=sub(g,mul(e.tr,values[i+s]));
            values[i]=g;
            if (!finite_vec(g)) atomicOr(fail,1);
        }
        __syncthreads();
    }
}
#endif

P58_DEV Vec from_left(Vec v, int s) {
    return {__shfl_up_sync(0xffffffffu,v.x,s), __shfl_up_sync(0xffffffffu,v.y,s)};
}

P58_DEV Vec from_right(Vec v, int s) {
    return {__shfl_down_sync(0xffffffffu,v.x,s), __shfl_down_sync(0xffffffffu,v.y,s)};
}

// A single full warp participates even for a non-power-of-two problem.
// Slots m..31 transfer defined zeros. Missing neighbors are never applied.
#ifdef MOSAIC_P58_REGISTER
P58_DEV Vec separators(int m, const Entry& e, const double* mail) {
    const int i=threadIdx.x;
#else
P58_DEV Vec separators(int m, const Entry* upper, const double* mail) {
    const int i=threadIdx.x;
    const Entry& e=upper[i];
#endif
    Vec v{};
    if (i<m) {
        v={mail[i],mail[32+i]};
        if (i) v=add_rhs(v,{mail[64+i-1],mail[96+i-1]});
    }
    #pragma unroll
    for (int s=1;s<32;s*=2) {
        if (s>=m) break;
        Vec l{},r{};
        if (i<m && (i&(2*s-1))==s) {
            v=apply(e.lu,v);
            l=mul(e.to_l,v);
            r=mul(e.to_r,v);
        }
        const Vec left=from_left(r,s), right=from_right(l,s);
        if (i<m && !(i&(2*s-1))) {
            if (i>=s) v=sub(v,left);
            if (i+s<m) v=sub(v,right);
        }
    }
    if (!i) v=apply(e.lu,v);
    #pragma unroll
    for (int s=16;s;s/=2) {
        if (s>=m) continue;
        const Vec left=from_left(v,s), right=from_right(v,s);
        if (i<m && (i&(2*s-1))==s) {
            v=sub(v,mul(e.tl,left));
            if (i+s<m) v=sub(v,mul(e.tr,right));
        }
    }
    return v;
}

// mail has four 32-double channels. First grid barrier publishes all
// reduced RHS. Second publishes x and ends the lifetime of all mail reads.
P58_DEV void solve(int n, const double* b, double* x, double* mail,
                   int* fail, Cache& cache) {
    const auto grid=cooperative_groups::this_grid();
    const int i=threadIdx.x, tile=blockIdx.x, base=tile*TILE, j=base+i;
    const int m=gridDim.x, count=n-base>TILE ? TILE+1 : n-base;
    if (!valid_launch(n) || m>limit_tiles) {
        atomicOr(fail,1);
        grid.sync();
        return;
    }
    __shared__ Vec exchange[2*TILE];
    Vec edge{},g=j<n ? Vec{b[2*j],b[2*j+1]} : Vec{};
#ifdef MOSAIC_P58_REGISTER
    g=forward_lane(count,cache.local,g,exchange,edge);
#else
    g=cached::forward<true>(count,cache.local,g,exchange,edge);
#endif
    if (!i) {
        mail[tile]=g.x;
        mail[32+tile]=g.y;
        mail[64+tile]=edge.x;
        mail[96+tile]=edge.y;
    }
    grid.sync();
    if (i<32) {
        const Vec z=separators(m,cache.upper,mail);
        if (i==tile) {
            exchange[0]=z;
            if (!finite_vec(z)) atomicOr(fail,1);
        }
        if (count>TILE && i==tile+1) exchange[TILE]=z;
    }
    // The initial block barrier in backward publishes both endpoints.
#ifdef MOSAIC_P58_REGISTER
    backward_lane(count,cache.local,g,exchange,fail);
#else
    cached::backward<true>(count,cache.local,g,exchange,fail);
#endif
    if (j<n) {
        x[2*j]=exchange[i].x;
        x[2*j+1]=exchange[i].y;
    }
    grid.sync();
}
#undef P58_DEV
} // namespace p56::small
