#pragma once

// FP64 nested Schur for a single interleaved two-species Brusselator IVP.
// One point per thread. CTA k retains point k*TILE. Its interior contributes
// to both adjacent separators, including the first point of the next CTA.
// A second, block-tridiagonal Schur solve runs on CTA 0. At every level
// pivoting is scalar partial row pivoting WITHIN the active 2x2 block.
// If that pivot is unsafe we must reject the partition, even for invertible
// W. The caller checks the original residual and owns CPU checkpoint recovery.

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

namespace p56 {
constexpr int TILE = 128;

namespace schur {
struct Vec { double x, y; };
struct Mat { double a, b, c, d; };
struct Row { Mat l, d, r; };
struct LU {
    double inv_a, b, ell, inv_d;
    int flip;
};
struct Send { Vec left, right; };
} // namespace schur

// Call factor once per frozen (J,h), then solve once per dependent RHS.
// Allocate ceil(n/TILE)*TILE Nodes and one zero-initialized global status
// word. All threads must participate, including partial tiles. All routines
// return grid-synchronized. Nonzero status invalidates the whole attempt.
struct Node {
    schur::LU lu;
    schur::Mat tl, tr;        // D^{-1} [L R] for reconstruction
    schur::Mat to_l, to_r;    // neighbor weights in RHS elimination
    schur::Vec g0, g1;        // CTA boundary contributions / solution
};

namespace schur {
#define P56_DEV __device__ __forceinline__
P56_DEV Vec mul(Mat a, Vec v) {
    return {a.a*v.x+a.b*v.y, a.c*v.x+a.d*v.y};
}
P56_DEV Mat minus_product(Mat a, Mat b) {
    return {-(a.a*b.a+a.b*b.c), -(a.a*b.b+a.b*b.d),
            -(a.c*b.a+a.d*b.c), -(a.c*b.b+a.d*b.d)};
}
P56_DEV Mat add(Mat a, Mat b) {
    return {a.a+b.a, a.b+b.b, a.c+b.c, a.d+b.d};
}
P56_DEV Vec add_rhs(Vec a, Vec b) {
    return {a.x+b.x, a.y+b.y};
}
P56_DEV Vec sub(Vec a, Vec b) {
    return {a.x-b.x, a.y-b.y};
}
P56_DEV double magnitude(Mat m) {
    return fmax(fmax(fabs(m.a),fabs(m.b)),fmax(fabs(m.c),fabs(m.d)));
}
P56_DEV bool finite_mat(Mat m) {
    return isfinite(m.a) && isfinite(m.b) && isfinite(m.c) && isfinite(m.d);
}
P56_DEV bool finite_vec(Vec v) {
    return isfinite(v.x) && isfinite(v.y);
}
P56_DEV LU pivot(Row m, double original, int* fail) {
    // sqrt(eps) limits relative pivot loss to about half the FP64 bits.
    // This is a veto, not a condition certificate. Check growth against
    // the original row as well as the current condensed row.
    constexpr double tol = 1.490116119384765625e-8;
    const double size = fmax(magnitude(m.d), fmax(magnitude(m.l),magnitude(m.r)));
    const double floor = fmax(DBL_MIN, tol*fmax(size,original));
    const bool flip = fabs(m.d.c)>fabs(m.d.a);
    const double a = flip ? m.d.c : m.d.a;
    const double b = flip ? m.d.d : m.d.b;
    if (finite_mat(m.l) && finite_mat(m.d) && finite_mat(m.r) &&
        original > 0. && size*tol <= original && fabs(a)>floor) {
        const double inv_a = 1./a;
        const double ell = (flip ? m.d.a : m.d.c)*inv_a;
        const double d = (flip ? m.d.b : m.d.d) - ell*b;
        if (isfinite(d) && fabs(d)>floor)
            return {inv_a,b,ell,1./d,static_cast<int>(flip)};
    }
    atomicOr(fail,1);
    // Keep all barriers reachable. No output from this attempt is usable.
    return {1.,0.,0.,1.,0};
}
P56_DEV Vec apply(LU f, Vec v) {
    const double r0 = f.flip ? v.y : v.x;
    const double r1 = f.flip ? v.x : v.y;
    const double t = (r1 - f.ell*r0)*f.inv_d;
    return {(r0-f.b*t)*f.inv_a,t};
}
P56_DEV Mat columns(LU f, Mat m) {
    const Vec u = apply(f,{m.a,m.c}), v = apply(f,{m.b,m.d});
    return {u.x,v.x,u.y,v.y};
}
P56_DEV void absorb_left(Row& a, const Row& normalized) {
    a.d = add(a.d, minus_product(a.l, normalized.r));
    a.l = minus_product(a.l, normalized.l);
}
P56_DEV void absorb_right(Row& a, const Row& normalized) {
    a.d = add(a.d, minus_product(a.r, normalized.l));
    a.r = minus_product(a.r, normalized.r);
}

// At stride s eliminate indices s,3s,... independently and retain
// 0,2s,4s,... . Each interior updates only its own row. For local
// condensation row TILE is a virtual right endpoint carrying only the
// contribution to the next tile. Its physical diagonal belongs there.
template<bool Local>
P56_DEV void condense(int n, Row* a, double scale, Node* dst, int* fail) {
    const int i = threadIdx.x;
    const int end = Local && n == TILE+1 ? TILE : n;
    __syncthreads();
    #pragma unroll 1
    for (int s=1; s<end; s*=2) {
        if (i<end && (i & (2*s-1)) == s) {
            const Row z = a[i];
            const LU f = pivot(z,scale,fail);
            const Mat tl = columns(f,z.l), tr = columns(f,z.r);
            if (!finite_mat(tl) || !finite_mat(tr)) atomicOr(fail,1);
            Node& node = dst[Local ? i : i*TILE];
            node.lu = f;
            node.tl = tl;
            node.tr = tr;
            node.to_l = a[i-s].r;
            node.to_r = i+s<n ? a[i+s].l : Mat{};
            a[i].l = tl;
            a[i].r = tr;
        }
        __syncthreads();
        if (i<end && (i & (2*s-1)) == 0) {
            if (i>=s) absorb_left(a[i], a[i-s]);
            if (i+s<end) absorb_right(a[i], a[i+s]);
            if (Local && i==0 && n==TILE+1) absorb_left(a[TILE],a[TILE-s]);
        }
        __syncthreads();
    }
    if (i==0) {
        if (Local) {
            dst[0].lu = {scale,0.,0.,0.,0};
            dst[0].tl = a[0].d;
            dst[0].tr = a[0].r;
            dst[0].to_l = n==TILE+1 ? a[TILE].l : Mat{};
            dst[0].to_r = n==TILE+1 ? a[TILE].d : Mat{};
        } else {
            dst[0].lu = pivot(a[0],scale,fail);
        }
    }
}

// Each eliminated node publishes its two outgoing RHS contributions
// once. Its own normalized RHS remains in its thread until reconstruction.
template<bool Local>
P56_DEV Vec forward(int n, Node* tree, Vec g, Send* sends, Vec& edge) {
    const int i = threadIdx.x;
    const int end = Local && n == TILE+1 ? TILE : n;
    edge = {};
    #pragma unroll 1
    for (int s=1; s<end; s*=2) {
        if (i<end && (i & (2*s-1)) == s) {
            const Node& z = tree[Local ? i : i*TILE];
            g = apply(z.lu,g);
            sends[i] = {mul(z.to_l,g), mul(z.to_r,g)};
        }
        __syncthreads();
        if (i<end && (i & (2*s-1)) == 0) {
            if (i>=s) g = sub(g,sends[i-s].right);
            if (i+s<end) g = sub(g,sends[i+s].left);
            if (Local && i==0 && n==TILE+1) edge = sub(edge,sends[TILE-s].right);
        }
    }
    return g;
}

template<bool Local>
P56_DEV void backward(int n, const Node* tree, Vec g, Vec* values, int* fail) {
    const int i = threadIdx.x;
    const int end = Local && n == TILE+1 ? TILE : n;
    // x_i = D_i^{-1}g_i - T_L x_{i-s} - T_R x_{i+s}.
    __syncthreads();
    #pragma unroll 1
    for (int s=TILE/2; s>0; s/=2) {
        if (s>=end) continue;
        if (i<end && (i & (2*s-1)) == s) {
            const Node& z = tree[Local ? i : i*TILE];
            g = sub(g,mul(z.tl,values[i-s]));
            if (i+s<n) g = sub(g,mul(z.tr,values[i+s]));
            values[i] = g;
            if (!finite_vec(g)) atomicOr(fail,1);
        }
        __syncthreads();
    }
}

P56_DEV bool valid_launch(int n) {
    return n>0 && n<=TILE*TILE && blockDim.x==TILE && blockDim.y==1 &&
           blockDim.z==1 && gridDim.x==static_cast<unsigned>((n+TILE-1)/TILE) &&
           gridDim.y==1 && gridDim.z==1;
}
} // namespace schur

P56_DEV void factor(int n, const double* y, double shift, double q, Node* work, int* fail) {
    using namespace schur;
    const auto grid = cooperative_groups::this_grid();
    if (!valid_launch(n) || !isfinite(q) || q<0. || !isfinite(shift) || shift<=0.) {
        atomicOr(fail,1);
        grid.sync();
        return;
    }
    __shared__ Row a[TILE+1];
    const int i = threadIdx.x, base = blockIdx.x*TILE;
    const int count = n-base>TILE ? TILE+1 : n-base;
    const int j = base+i;
    const Mat off = {-q,0.,0.,-q};
    double scale = 0.;
    if (j<n) {
        const double u=y[2*j], v=y[2*j+1];
        const Mat diag = {shift-(2.*u*v-4.-2.*q), -u*u,
                          2.*u*v-3., shift-(-u*u-2.*q)};
        a[i] = {i ? off : Mat{}, diag, j+1<n ? off : Mat{}};
        scale = fmax(magnitude(diag),q);
    }
    if (i==0 && count>TILE) a[TILE] = {off,Mat{},Mat{}};
    condense<true>(count,a,scale,work+base,fail);
    grid.sync();
    if (blockIdx.x==0) {
        if (i<static_cast<int>(gridDim.x)) {
            const Node& cur = work[i*TILE];
            const Node& prev = work[i ? (i-1)*TILE : 0];
            scale = cur.lu.inv_a;
            a[i] = {i ? prev.to_l : Mat{}, i ? add(cur.tl,prev.to_r) : cur.tl, cur.tr};
        }
        condense<false>(gridDim.x,a,scale,work,fail);
    }
    grid.sync();
}

P56_DEV void solve(int n, const double* b, double* x, Node* work, int* fail) {
    using namespace schur;
    const auto grid = cooperative_groups::this_grid();
    if (!valid_launch(n)) {
        atomicOr(fail,1);
        grid.sync();
        return;
    }
    __shared__ Send sends[TILE];
    __shared__ Vec values[TILE+1];
    const int i=threadIdx.x, base=blockIdx.x*TILE, j=base+i;
    const int count = n-base>TILE ? TILE+1 : n-base;
    Vec edge{}, g = j<n ? Vec{b[2*j], b[2*j+1]} : Vec{};
    g = forward<true>(count,work+base,g,sends,edge);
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
        v = forward<false>(m,work,v,sends,unused);
        if (i==0) values[0] = apply(work[0].lu,v);
        backward<false>(m,work,v,values,fail);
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
    backward<true>(count,work+base,g,values,fail);
    if (j<n) {
        x[2*j] = values[i].x;
        x[2*j+1] = values[i].y;
    }
    grid.sync();
}
#undef P56_DEV
} // namespace p56
