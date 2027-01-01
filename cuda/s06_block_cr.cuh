#pragma once

// Included within the trajectory implementation's private namespace. The
// two single-CTA kernels have one thread per row on the selected shapes.
// No extra launch, allocation, or installed API. Inactive threads participate
// in every CTA barrier. Only warp zero uses shuffle operations.
namespace s06_cr {

__device__ __forceinline__ bool selected(int nb) {
#if defined(MOSAIC_S06_HYBRID) && MOSAIC_S06_HYBRID
    return (nb == 128 || nb == 512) && blockDim.x >= nb;
#else
    (void)nb;
    return false;
#endif
}

constexpr int kDeviceTag = 6032;

__device__ __forceinline__ double norm_inf(Mat2 x) {
    return fmax(fabs(x.a00) + fabs(x.a01), fabs(x.a10) + fabs(x.a11));
}

__device__ __forceinline__ Mat2 from_lane(Mat2 a, int src) {
    return {__shfl_sync(0xffffffffu, a.a00, src), __shfl_sync(0xffffffffu, a.a01, src),
            __shfl_sync(0xffffffffu, a.a10, src), __shfl_sync(0xffffffffu, a.a11, src)};
}

// Eliminate both neighbors. The products are ordered for noncommuting blocks.
// A tiny multiple of I after Schur cancellation can have condition number 1.
// Bound the pre-cancellation scale using submultiplicative infinity norms.
__device__ __forceinline__ bool reduce(
    Mat2 &l, Mat2 &d, Mat2 &u, Mat2 &di,
    Mat2 ll, Mat2 li, Mat2 lu, Mat2 rl, Mat2 ri, Mat2 ru,
    Mat2 &a, Mat2 &b) {
    a = mat2_neg(mat2_mul(l, li));
    b = mat2_neg(mat2_mul(u, ri));
    const double scale = norm_inf(d) + norm_inf(a)*norm_inf(lu) + norm_inf(b)*norm_inf(rl);
    d = mat2_add(mat2_add(d, mat2_mul(a, lu)), mat2_mul(b, rl));
    l = mat2_mul(a, ll);
    u = mat2_mul(b, ru);
    if (!(isfinite(scale) && mat2_invert(d, di) &&
          (scale * 0x1p-52) * norm_inf(di) < 1.0)) {
        // Keep all lanes participating until the next uniform failure vote.
        di = Mat2{};
        return false;
    }
    return true;
}

// Every eliminated row owns the original physical index throughout the solve.
// At each CR level the even slots of A,B hold forward multipliers and the
// odd slots hold the couplings for back substitution. inv stores one inverse
// per physical row. PCR uses 5 more levels, with only 32 slots in each.
__device__ __forceinline__ int factor(
    int i, int nb, Mat2 l, Mat2 d, Mat2 u, Mat2 di,
    Mat2 *left, Mat2 *right, Mat2 *inv, Mat2 *A, Mat2 *B) {
    const int core_stride = nb / 32;
    int level = 0;
    int bad = 0;
    for (int s = 1; s < core_stride; s *= 2, ++level) {
        int slot = level*nb + i;
        const int parity = i & (2*s-1);
        if (i < nb && parity == s) {
            // Each physical row is dropped once. Later levels publish into
            // disjoint addresses, so no additional post-read fence is needed.
            left[i] = l;
            right[i] = u;
            inv[i] = di;
            A[slot] = l;
            B[slot] = u;
        }
        __syncthreads();
        if (i < nb && parity == 0) {
            const Mat2 ll = i >= s ? left[i-s] : Mat2{};
            const Mat2 li = i >= s ? inv[i-s] : Mat2{};
            const Mat2 lu = i >= s ? right[i-s] : Mat2{};
            // The last retained row has a right neighbor at every CR level.
            Mat2 a, b;
            if (!reduce(l, d, u, di, ll, li, lu, left[i+s], inv[i+s], right[i+s], a, b))
                bad = 1;
            A[slot] = a;
            B[slot] = b;
        }
    }
    if (i < nb && (i & (core_stride-1)) == 0) {
        left[i] = l;
        right[i] = u;
        inv[i] = d;  // temporary exchange of the 32 surviving diagonal blocks
    }
    if (__syncthreads_or(bad)) return 1;
    if (i < 32) {
        const int row = i * core_stride;
        l = left[row];
        u = right[row];
        d = inv[row];
        if (!mat2_invert(d, di)) {
            bad = 1;
            di = Mat2{};
        }
        for (int s = 1; s < 32; s *= 2, ++level) {
            // All 32 lanes execute all shuffles. Boundary couplings vanish.
            const int il = i >= s ? i-s : i;
            const int ir = i+s < 32 ? i+s : i;
            const Mat2 ll = from_lane(l, il), li = from_lane(di, il), lu = from_lane(u, il);
            const Mat2 rl = from_lane(l, ir), ri = from_lane(di, ir), ru = from_lane(u, ir);
            Mat2 a, b;
            if (!reduce(l, d, u, di, ll, li, lu, rl, ri, ru, a, b)) bad = 1;
            A[level*nb+i] = a;
            B[level*nb+i] = b;
        }
        inv[row] = di;
    }
    // Publishes both the global multipliers and shared inverses. After this
    // vote it is safe to alias left/right as RHS arrays in the dynamic kernel.
    return __syncthreads_or(bad);
}

struct Pair {
    double x, y;
};

__device__ __forceinline__ Pair apply(Mat2 a, Pair v) {
    return {a.a00*v.x + a.a01*v.y, a.a10*v.x + a.a11*v.y};
}

__device__ __forceinline__ Pair from_lane(Pair v, int src) {
    return {__shfl_sync(0xffffffffu, v.x, src), __shfl_sync(0xffffffffu, v.y, src)};
}

__device__ __forceinline__ Pair add(Pair v, Pair a, Pair b) {
    return {v.x + a.x + b.x, v.y + a.y + b.y};
}

__device__ __forceinline__ Pair solve(
    int i, int nb, Pair v, double *x, double *y,
    const Mat2 *inv, const Mat2 *A, const Mat2 *B) {
    const int core_stride = nb / 32;
    int level = 0;
    if (i < nb) {
        x[i] = v.x;
        y[i] = v.y;
    }
    for (int s = 1; s < core_stride; s *= 2, ++level) {
        __syncthreads();
        if (i < nb && (i & (2*s-1)) == 0) {
            // Read only dropped neighbors. Preserve the odd transformed RHS.
            const Pair prev = i >= s ? Pair{x[i-s], y[i-s]} : Pair{};
            const Pair next{x[i+s], y[i+s]};
            const int slot = level*nb + i;
            v = add(v, apply(A[slot], prev), apply(B[slot], next));
            x[i] = v.x;
            y[i] = v.y;
        }
    }
    __syncthreads();
    if (i < 32) {
        const int row = i * core_stride;
        Pair core{x[row], y[row]};
        int off = level*nb+i;
        for (int s = 1; s < 32; s *= 2, off += nb) {
            const Pair prev = from_lane(core, i >= s ? i-s : i);
            const Pair next = from_lane(core, i+s < 32 ? i+s : i);
            core = add(core, apply(A[off], prev), apply(B[off], next));
        }
        const Pair sol = apply(inv[row], core);
        x[row] = sol.x;
        y[row] = sol.y;
    }
    for (int s = core_stride/2; s; s /= 2) {
        __syncthreads();
        --level;
        if (i < nb && (i & (2*s-1)) == s) {
            const Pair prev{x[i-s], y[i-s]};
            const Pair next = i+s < nb ? Pair{x[i+s], y[i+s]} : Pair{};
            const int slot = level*nb + i;
            const Pair a = apply(A[slot], prev);
            const Pair b = apply(B[slot], next);
            const Pair sol = apply(inv[i], {v.x-a.x-b.x, v.y-a.y-b.y});
            x[i] = sol.x;
            y[i] = sol.y;
        }
    }
    // The caller publishes its stage output with a CTA barrier before reuse.
    __syncthreads();
    return i < nb ? Pair{x[i], y[i]} : Pair{};
}

}  // namespace s06_cr
