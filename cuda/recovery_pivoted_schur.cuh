#pragma once

// Multi-CTA partially pivoted interior banded LU + exact 4-column interface Schur
// complement for kl=2, ku=2 banded systems of dimension dim = 2*nb (nb >= 1).
// Implements R5-R7 / R9 of MOSAIC-RECOVERY-20270101 matching benchmarks/recovery_schur.py:
//   - Partition interior segments across P CTAs (cooperative single launch per phase).
//   - Interior H_p (kl=2, ku=2, ldab=7) factored with partial pivoting + condition proxy.
//   - Up to 4 interface coupling columns T_p = H_p^{-1} E_p solved in parallel (4 lanes).
//   - Direct couplings between adjacent separators preserved in K; S (kl=3, ku=3, ldab=10)
//     factored with partial pivoting + condition proxy.
//   - Single-step factor reuse strictly across 8 RODAS5P RHS solves; refactor whenever h/J changes.
//   - Overflow/underflow-safe infinity-norm backward error eta_inf <= 1e-11 checked on original W.
//   - Fail-closed sticky status code triggers CPU global pivoted banded LU fallback from original
//     checkpoint; fallback steps are never counted as GPU successes.
//   - D4 symmetry reduction is NOT enabled here (requires formal BC/IC invariance proof).

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace mosaic_ode::recovery_schur {

namespace cg = cooperative_groups;

constexpr int kMaxPartitions = 64;
constexpr int kMaxSmemInteriorDim = 256;   // 7 * 256 * 8 = 14336 B (+ 256 * 4 = 1024 B piv)
constexpr int kMaxSmemSchurDim = 128;      // 10 * 128 * 8 = 10240 B (+ 128 * 4 = 512 B piv)
constexpr int kThreadsPerCta = 32;         // 1 warp per CTA for minimal barrier cost & high occupancy
constexpr double kBwdErrTol = 1.0e-11;
constexpr double kFp64Eps = 0x1p-52;       // 2^-52 = 2.220446049250313e-16
constexpr double kSqrtFp64Eps = 1.4901161193847656e-8;

enum Status : int {
    kOk = 0,
    kFallbackSingularPivot = 1,
    kFallbackIllConditioned = 2,
    kFallbackNonFinite = 3,
    kFallbackBwdErr = 4,
    kInvalidConfig = 5,
};

struct alignas(16) PartBwd {
    double res_max;
    double w_max;
    double x_max;
    double b_max;
    int bad;
    int pad;
};

struct SchurPlan {
    int nb{0};
    int dim{0};
    int num_parts{0};
    int num_cuts{0};
    int ns{0};
    int max_mp{0};
    int cuts[kMaxPartitions]{};
    int part_lo[kMaxPartitions]{};
    int part_hi[kMaxPartitions]{};
    int part_gstart[kMaxPartitions]{};
    int part_nc[kMaxPartitions]{};
    int part_lu_off[kMaxPartitions]{};
    int part_t_off[kMaxPartitions]{};
    int part_piv_off[kMaxPartitions]{};
};

inline bool build_plan(int nb, const int *cuts_in, int num_cuts, SchurPlan &plan) {
    if (nb < 1 || num_cuts < 0 || num_cuts >= kMaxPartitions) return false;
    plan = SchurPlan{};
    plan.nb = nb;
    plan.dim = 2 * nb;
    plan.num_cuts = num_cuts;
    plan.num_parts = num_cuts + 1;
    plan.ns = 2 * num_cuts;
    for (int i = 0; i < num_cuts; ++i) {
        if (cuts_in[i] < 0 || cuts_in[i] >= nb) return false;
        if (i > 0 && cuts_in[i] <= cuts_in[i - 1]) return false;
        plan.cuts[i] = cuts_in[i];
    }
    int lu_cursor = 0;
    int t_cursor = 0;
    int piv_cursor = 0;
    for (int p = 0; p < plan.num_parts; ++p) {
        const int left = (p == 0) ? -1 : plan.cuts[p - 1];
        const int right = (p == num_cuts) ? nb : plan.cuts[p];
        const int lo = 2 * (left + 1);
        const int hi = 2 * right;
        const int mp = hi - lo;
        const int gstart = (p > 0) ? 2 * (p - 1) : 0;
        const int gend = (p < num_cuts) ? (2 * p + 2) : plan.ns;
        const int nc = (gend > gstart) ? (gend - gstart) : 0;
        plan.part_lo[p] = lo;
        plan.part_hi[p] = hi;
        plan.part_gstart[p] = gstart;
        plan.part_nc[p] = nc;
        plan.part_lu_off[p] = lu_cursor;
        plan.part_t_off[p] = t_cursor;
        plan.part_piv_off[p] = piv_cursor;
        if (mp > plan.max_mp) plan.max_mp = mp;
        lu_cursor += 7 * mp;
        t_cursor += nc * mp;
        piv_cursor += mp;
    }
    return true;
}

inline bool build_default_cuts(int nb, int num_parts, std::vector<int> &cuts) {
    cuts.clear();
    if (nb < 1 || num_parts < 1 || num_parts > kMaxPartitions) return false;
    if (num_parts == 1 || nb <= 2) return true;
    const int eff_cuts = std::min(num_parts - 1, nb - 1);
    cuts.reserve(static_cast<std::size_t>(eff_cuts));
    for (int c = 1; c <= eff_cuts; ++c) {
        // Place separator nodes evenly across [0, nb-1], keeping strictly increasing indices.
        const int idx = (c * nb) / (eff_cuts + 1);
        const int clamped = std::max(cuts.empty() ? 0 : (cuts.back() + 1),
                                     std::min(nb - (eff_cuts - c + 1), idx));
        cuts.push_back(clamped);
    }
    return true;
}

struct DeviceWorkspace {
    SchurPlan plan{};
    // Host-side accounting (exact allocated device bytes for this workspace).
    std::size_t workspace_bytes{0};
    int smem_bytes_per_cta{0};
    int syncthreads_per_factor{0};
    int syncthreads_per_rhs{0};

    // Device pointers
    int *d_part_lo{nullptr};
    int *d_part_hi{nullptr};
    int *d_part_gstart{nullptr};
    int *d_part_nc{nullptr};
    int *d_part_lu_off{nullptr};
    int *d_part_t_off{nullptr};
    int *d_part_piv_off{nullptr};
    int *d_cuts{nullptr};
    int *d_gamma{nullptr};

    double *d_lu_pool{nullptr};
    int *d_piv_pool{nullptr};
    double *d_t_pool{nullptr};
    double *d_c_pool{nullptr};   // 16 * P

    double *d_s_lu{nullptr};     // 10 * ns
    int *d_s_piv{nullptr};       // ns
    double *d_s_rhs{nullptr};    // ns

    double *d_z_buf{nullptr};    // dim
    double *d_fz_pool{nullptr};  // 4 * P

    double *d_part_norm{nullptr};
    double *d_part_size{nullptr};
    double *d_part_rcond{nullptr};
    int *d_part_status{nullptr};
    int *d_part_bad{nullptr};
    PartBwd *d_part_bwd{nullptr};

    double *d_ref_norm{nullptr};
    double *d_s_size{nullptr};
    double *d_s_rcond{nullptr};
    double *d_last_eta{nullptr};
    double *d_max_eta{nullptr};
    int *d_status{nullptr};
    int *d_solve_bad{nullptr};
    // Optional scratch for condition-proxy and overflow-safe eta (size >= max(max_mp, ns, dim)).
    double *d_aux{nullptr};
    std::size_t aux_cap{0};
};

// Free helper for band read from row-major (5, dim) storage matching recovery_schur.py.
__device__ __host__ __forceinline__ double band_entry_2(
    const double *__restrict__ ab, int dim, int r, int c) {
    const int d = r - c;
    if (d < -2 || d > 2 || r < 0 || r >= dim || c < 0 || c >= dim) return 0.0;
    return ab[static_cast<std::size_t>(2 + d) * static_cast<std::size_t>(dim) +
              static_cast<std::size_t>(c)];
}

// Compute exact infinity-norm of a row range [r0, r1) from (5, dim) band storage.
__device__ __forceinline__ bool band_rows_norm_inf(
    const double *__restrict__ ab, int dim, int r0, int r1, double &out_norm) {
    double m = 0.0;
    for (int r = r0; r < r1; ++r) {
        double s = 0.0;
        const int c0 = max(0, r - 2);
        const int c1 = min(dim, r + 3);
        for (int c = c0; c < c1; ++c) {
            const double v = band_entry_2(ab, dim, r, c);
            if (!isfinite(v)) return false;
            s += fabs(v);
        }
        if (!isfinite(s)) return false;
        m = fmax(m, s);
    }
    out_norm = m;
    return true;
}

// Partially pivoted banded LU factorization in column-major lu[r + LDAB * c], LDAB = 2*KL + KU + 1.
// Initially entry (i, c) is at row r = KL + KU + i - c.
// Returns Status (kOk, kFallbackNonFinite, kFallbackSingularPivot).
template <int KL, int KU>
__device__ __forceinline__ int band_lu_factor(
    int m, double *__restrict__ lu, int *__restrict__ piv, double band_norm) {
    constexpr int LDAB = 2 * KL + KU + 1;
    constexpr int kDiag = KL + KU;
    if (m <= 0) return kOk;
    if (!isfinite(band_norm) || band_norm == 0.0) return kFallbackSingularPivot;

    for (int j = 0; j < m; ++j) {
        const int i_max = min(m - 1, j + KL);
        int p = j;
        double best = fabs(lu[kDiag + j * LDAB]);
        if (!isfinite(best)) return kFallbackNonFinite;
        for (int i = j + 1; i <= i_max; ++i) {
            const double v = fabs(lu[(kDiag + i - j) + j * LDAB]);
            if (!isfinite(v)) return kFallbackNonFinite;
            if (v > best) {
                best = v;
                p = i;
            }
        }
        piv[j] = p;
        if (best == 0.0 || best <= kFp64Eps * band_norm) {
            return kFallbackSingularPivot;
        }
        const int c_max = min(m - 1, j + KL + KU);
        if (p != j) {
            for (int c = j; c <= c_max; ++c) {
                double &a = lu[(kDiag + j - c) + c * LDAB];
                double &b = lu[(kDiag + p - c) + c * LDAB];
                const double tmp = a;
                a = b;
                b = tmp;
            }
        }
        const double diag = lu[kDiag + j * LDAB];
        if (!isfinite(diag) || diag == 0.0) return kFallbackSingularPivot;
        for (int i = j + 1; i <= i_max; ++i) {
            double &lij = lu[(kDiag + i - j) + j * LDAB];
            const double mult = lij / diag;
            if (!isfinite(mult)) return kFallbackNonFinite;
            lij = mult;
            for (int c = j + 1; c <= c_max; ++c) {
                const double ujc = lu[(kDiag + j - c) + c * LDAB];
                double &uic = lu[(kDiag + i - c) + c * LDAB];
                const double nv = uic - mult * ujc;
                if (!isfinite(nv)) return kFallbackNonFinite;
                uic = nv;
            }
        }
    }
    return kOk;
}

template <int KL, int KU>
__device__ __forceinline__ int band_lu_solve(
    int m, const double *__restrict__ lu, const int *__restrict__ piv, double *__restrict__ x) {
    constexpr int LDAB = 2 * KL + KU + 1;
    constexpr int kDiag = KL + KU;
    for (int j = 0; j < m; ++j) {
        const int p = piv[j];
        if (p != j) {
            const double tmp = x[j];
            x[j] = x[p];
            x[p] = tmp;
        }
        const double xj = x[j];
        if (!isfinite(xj)) return kFallbackNonFinite;
        const int i_max = min(m - 1, j + KL);
        for (int i = j + 1; i <= i_max; ++i) {
            x[i] -= lu[(kDiag + i - j) + j * LDAB] * xj;
        }
    }
    for (int j = m - 1; j >= 0; --j) {
        const double diag = lu[kDiag + j * LDAB];
        if (!isfinite(diag) || diag == 0.0) return kFallbackSingularPivot;
        const double xj = x[j] / diag;
        if (!isfinite(xj)) return kFallbackNonFinite;
        x[j] = xj;
        const int i_min = max(0, j - KL - KU);
        for (int i = i_min; i < j; ++i) {
            x[i] -= lu[(kDiag + i - j) + j * LDAB] * xj;
        }
    }
    return kOk;
}

// Higham/Cline-Moler-Stewart style condition-number proxy matching rcond ~ 1/(||A||_inf ||A^{-1}||_inf).
// Solves U^T y = +/-e (greedy sign choice), L^T w = y, applies P^T, normalizes r, solves A z = r.
template <int KL, int KU>
__device__ __forceinline__ int band_lu_rcond_inf(
    int m,
    const double *__restrict__ lu,
    const int *__restrict__ piv,
    double band_norm,
    double *__restrict__ tmp,
    double &rcond_out) {
    constexpr int LDAB = 2 * KL + KU + 1;
    constexpr int kDiag = KL + KU;
    if (m <= 0) {
        rcond_out = 1.0;
        return kOk;
    }
    if (!isfinite(band_norm) || band_norm == 0.0) {
        rcond_out = 0.0;
        return kFallbackSingularPivot;
    }
    // Step 1: Forward solve U^T y = s, choosing s_j in {+1, -1} to maximize |y_j|.
    double y_max = 0.0;
    for (int j = 0; j < m; ++j) {
        double sum = 0.0;
        const int i_min = max(0, j - KL - KU);
        for (int i = i_min; i < j; ++i) {
            sum += lu[(kDiag + i - j) + j * LDAB] * tmp[i];
        }
        const double diag = lu[kDiag + j * LDAB];
        if (!isfinite(diag) || diag == 0.0 || !isfinite(sum)) return kFallbackSingularPivot;
        const double s = (sum >= 0.0) ? -1.0 : 1.0;
        const double yj = (s - sum) / diag;
        if (!isfinite(yj)) {
            rcond_out = 0.0;
            return kFallbackIllConditioned;
        }
        tmp[j] = yj;
        y_max = fmax(y_max, fabs(yj));
    }
    if (y_max > 0.0) {
        const double inv = 1.0 / y_max;
        for (int j = 0; j < m; ++j) tmp[j] *= inv;
    }
    // Step 2: Back solve L^T w = y.
    double w_max = 0.0;
    for (int j = m - 1; j >= 0; --j) {
        double sum = 0.0;
        const int i_max = min(m - 1, j + KL);
        for (int i = j + 1; i <= i_max; ++i) {
            sum += lu[(kDiag + i - j) + j * LDAB] * tmp[i];
        }
        const double wj = tmp[j] - sum;
        if (!isfinite(wj)) {
            rcond_out = 0.0;
            return kFallbackIllConditioned;
        }
        tmp[j] = wj;
        w_max = fmax(w_max, fabs(wj));
    }
    // Step 3: Apply P^T (reverse row permutations).
    for (int j = m - 1; j >= 0; --j) {
        const int p = piv[j];
        if (p != j) {
            const double t = tmp[j];
            tmp[j] = tmp[p];
            tmp[p] = t;
        }
    }
    if (!(w_max > 0.0) || !isfinite(w_max)) {
        rcond_out = 0.0;
        return kFallbackIllConditioned;
    }
    const double inv_w = 1.0 / w_max;
    for (int j = 0; j < m; ++j) tmp[j] *= inv_w;

    // Step 4: Solve A z = r where ||r||_inf = 1 => ||A^{-1}||_inf >= ||z||_inf.
    const int s_rc = band_lu_solve<KL, KU>(m, lu, piv, tmp);
    if (s_rc != kOk) {
        rcond_out = 0.0;
        return s_rc;
    }
    double z_max = 0.0;
    for (int j = 0; j < m; ++j) {
        const double az = fabs(tmp[j]);
        if (!isfinite(az)) {
            rcond_out = 0.0;
            return kFallbackIllConditioned;
        }
        z_max = fmax(z_max, az);
    }
    if (!(z_max > 0.0) || !isfinite(z_max)) {
        rcond_out = 0.0;
        return kFallbackIllConditioned;
    }
    const double denom = band_norm * z_max;
    rcond_out = (isfinite(denom) && denom > 0.0) ? (1.0 / denom) : 0.0;
    if (!isfinite(rcond_out) || rcond_out <= kFp64Eps) {
        return kFallbackIllConditioned;
    }
    return kOk;
}

// Overflow/underflow-safe infinity-norm backward error matching benchmarks/recovery_schur.py _eta.
__device__ __forceinline__ double exact_eta_scaled(
    const double *__restrict__ ab,
    const double *__restrict__ b,
    const double *__restrict__ x,
    int dim) {
    double max_a = 0.0, max_x = 0.0, max_b = 0.0;
    for (int i = 0; i < dim; ++i) {
        if (!isfinite(x[i]) || !isfinite(b[i])) {
            return __longlong_as_double(0x7ff0000000000000LL);
        }
        max_x = fmax(max_x, fabs(x[i]));
        max_b = fmax(max_b, fabs(b[i]));
    }
    if (max_x == 0.0) return (max_b == 0.0) ? 0.0 : 1.0;
    for (int r = 0; r < dim; ++r) {
        const int c0 = max(0, r - 2);
        const int c1 = min(dim, r + 3);
        for (int c = c0; c < c1; ++c) {
            const double v = fabs(band_entry_2(ab, dim, r, c));
            if (!isfinite(v)) return __longlong_as_double(0x7ff0000000000000LL);
            max_a = fmax(max_a, v);
        }
    }
    if (max_a == 0.0) return (max_b == 0.0) ? __longlong_as_double(0x7ff0000000000000LL) : 1.0;

    int wa = 0, wx = 0, wb = 0;
    (void)frexp(max_a, &wa);
    (void)frexp(max_x, &wx);
    const int joint = wa + wx;
    int scale = joint;
    if (max_b > 0.0) {
        (void)frexp(max_b, &wb);
        scale = max(joint, wb);
    }
    double norm_mat = 0.0;
    double norm_sol = 0.0;
    double b_scaled_max = 0.0;
    double res_max = 0.0;
    for (int i = 0; i < dim; ++i) {
        norm_sol = fmax(norm_sol, fabs(ldexp(x[i], -wx)));
        b_scaled_max = fmax(b_scaled_max, fabs(ldexp(b[i], -scale)));
    }
    for (int r = 0; r < dim; ++r) {
        double row_a = 0.0;
        double res = ldexp(b[r], -scale);
        const int c0 = max(0, r - 2);
        const int c1 = min(dim, r + 3);
        for (int c = c0; c < c1; ++c) {
            const double ma = ldexp(band_entry_2(ab, dim, r, c), -wa);
            const double sx = ldexp(x[c], -wx);
            row_a += fabs(ma);
            res -= ldexp(ma * sx, joint - scale);
        }
        norm_mat = fmax(norm_mat, row_a);
        res_max = fmax(res_max, fabs(res));
    }
    const double den = b_scaled_max + ldexp(norm_mat * norm_sol, joint - scale);
    return (den > 0.0 && isfinite(den)) ? (res_max / den)
                                         : __longlong_as_double(0x7ff0000000000000LL);
}

// Phase 1+2 Cooperative Factorization Kernel.
// Grid: P CTAs, Block: 32 threads.
__global__ void schur_factor_coop_kernel(
    int dim,
    int num_parts,
    int num_cuts,
    int ns,
    const double *__restrict__ ab,
    const int *__restrict__ part_lo,
    const int *__restrict__ part_hi,
    const int *__restrict__ part_gstart,
    const int *__restrict__ part_nc,
    const int *__restrict__ part_lu_off,
    const int *__restrict__ part_t_off,
    const int *__restrict__ part_piv_off,
    const int *__restrict__ cuts,
    const int *__restrict__ gamma,
    double *__restrict__ lu_pool,
    int *__restrict__ piv_pool,
    double *__restrict__ t_pool,
    double *__restrict__ c_pool,
    double *__restrict__ s_lu,
    int *__restrict__ s_piv,
    double *__restrict__ part_norm,
    double *__restrict__ part_size,
    double *__restrict__ part_rcond,
    int *__restrict__ part_status,
    double *__restrict__ ref_norm_out,
    double *__restrict__ s_size_out,
    double *__restrict__ s_rcond_out,
    double *__restrict__ max_eta_out,
    int *__restrict__ status_out,
    double *__restrict__ aux) {
    extern __shared__ unsigned char smem_raw[];
    const int p = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lo = part_lo[p];
    const int hi = part_hi[p];
    const int mp = hi - lo;
    const int gstart = part_gstart[p];
    const int nc = part_nc[p];
    const bool use_smem = (mp > 0 && mp <= kMaxSmemInteriorDim);

    double *s_lu_loc = reinterpret_cast<double *>(smem_raw);
    int *s_piv_loc = reinterpret_cast<int *>(s_lu_loc + 7 * kMaxSmemInteriorDim);
    double *s_tmp_loc = reinterpret_cast<double *>(s_piv_loc + kMaxSmemInteriorDim);
    // Keep 8-byte alignment for s_tmp_loc.
    // Note: kMaxSmemInteriorDim = 256, so 256 * sizeof(int) = 1024 (multiple of 8).

    double *g_lu = lu_pool + static_cast<std::size_t>(part_lu_off[p]);
    int *g_piv = piv_pool + static_cast<std::size_t>(part_piv_off[p]);
    double *g_t = t_pool + static_cast<std::size_t>(part_t_off[p]);
    double *g_c = c_pool + static_cast<std::size_t>(p) * 16u;

    __shared__ int s_st;
    __shared__ double s_pnorm;
    __shared__ double s_hnorm;
    __shared__ double s_rcond;

    if (tid == 0) {
        s_st = kOk;
        s_pnorm = 0.0;
        s_hnorm = 0.0;
        s_rcond = 1.0;

        double owned_norm = 0.0;
        bool norm_ok = true;
        if (mp > 0) {
            norm_ok = band_rows_norm_inf(ab, dim, lo, hi, owned_norm);
        }
        if (norm_ok && p > 0) {
            double sep_norm = 0.0;
            const int sr = 2 * cuts[p - 1];
            norm_ok = band_rows_norm_inf(ab, dim, sr, sr + 2, sep_norm);
            owned_norm = fmax(owned_norm, sep_norm);
        }
        if (!norm_ok || !isfinite(owned_norm)) {
            s_st = kFallbackNonFinite;
        }
        s_pnorm = owned_norm;
    }
    __syncthreads();  // #1

    if (mp > 0 && s_st == kOk) {
        double *lu_w = use_smem ? s_lu_loc : g_lu;
        int *piv_w = use_smem ? s_piv_loc : g_piv;
        double *tmp_w = use_smem ? s_tmp_loc : (aux + static_cast<std::size_t>(lo));

        // Load interior band (kl=2, ku=2, ldab=7) in parallel across the warp.
        for (int c = tid; c < mp; c += kThreadsPerCta) {
            for (int r = 0; r < 7; ++r) {
                const int i = r - 4 + c;
                double val = 0.0;
                if (i >= 0 && i < mp && abs(i - c) <= 2) {
                    val = band_entry_2(ab, dim, lo + i, lo + c);
                }
                lu_w[r + 7 * c] = val;
            }
        }
        __syncthreads();  // #2

        if (tid == 0) {
            double h_norm = 0.0;
            for (int i = 0; i < mp; ++i) {
                double rs = 0.0;
                const int c0 = max(0, i - 2);
                const int c1 = min(mp, i + 3);
                for (int c = c0; c < c1; ++c) {
                    const double v = fabs(band_entry_2(ab, dim, lo + i, lo + c));
                    if (!isfinite(v)) {
                        s_st = kFallbackNonFinite;
                        break;
                    }
                    rs += v;
                }
                if (s_st != kOk) break;
                h_norm = fmax(h_norm, rs);
            }
            s_hnorm = h_norm;
            if (s_st == kOk) {
                s_st = band_lu_factor<2, 2>(mp, lu_w, piv_w, h_norm);
            }
            if (s_st == kOk) {
                double rc = 1.0;
                s_st = band_lu_rcond_inf<2, 2>(mp, lu_w, piv_w, h_norm, tmp_w, rc);
                s_rcond = rc;
            }
        }
        __syncthreads();  // #3

        // Solve up to 4 interface coupling columns T_p = H_p^{-1} E_p simultaneously in lanes 0..nc-1.
        if (s_st == kOk && nc > 0) {
            int col_st = kOk;
            if (tid < nc) {
                double *tcol = g_t + static_cast<std::size_t>(tid) * static_cast<std::size_t>(mp);
                const int gcol = gamma[gstart + tid];
                for (int i = 0; i < mp; ++i) {
                    tcol[i] = (i < 2 || i >= mp - 2) ? band_entry_2(ab, dim, lo + i, gcol) : 0.0;
                }
                col_st = band_lu_solve<2, 2>(mp, lu_w, piv_w, tcol);
            }
            if (__syncthreads_or(col_st != kOk)) {
                if (tid == 0) s_st = kFallbackNonFinite;
            }
        }
        __syncthreads();  // #4

        // Store lu_p/piv_p from smem to global workspace (for 8-RHS reuse) and build C_p = F_p T_p[edge].
        if (use_smem && s_st == kOk) {
            const int total_lu = 7 * mp;
            for (int idx = tid; idx < total_lu; idx += kThreadsPerCta) {
                g_lu[idx] = s_lu_loc[idx];
            }
            for (int idx = tid; idx < mp; idx += kThreadsPerCta) {
                g_piv[idx] = s_piv_loc[idx];
            }
        }
        if (s_st == kOk && nc > 0) {
            const int n_edge = (mp == 2) ? 2 : 4;
            int edge[4];
            edge[0] = 0;
            edge[1] = 1;
            edge[2] = mp - 2;
            edge[3] = mp - 1;
            if (tid < nc * nc) {
                const int r = tid / nc;
                const int c = tid % nc;
                const int gr = gamma[gstart + r];
                const double *tcol = g_t + static_cast<std::size_t>(c) * static_cast<std::size_t>(mp);
                double sum = 0.0;
                for (int ei = 0; ei < n_edge; ++ei) {
                    const int e = edge[ei];
                    sum += band_entry_2(ab, dim, gr, lo + e) * tcol[e];
                }
                g_c[r * 4 + c] = sum;
            }
        }
    }

    if (tid == 0) {
        part_norm[p] = s_pnorm;
        part_size[p] = s_hnorm;
        part_rcond[p] = s_rcond;
        part_status[p] = s_st;
    }

    cg::this_grid().sync();

    // Phase 2: CTA 0 reduces global ||W||_inf, validates split conditioning, assembles & factors S.
    if (p == 0 && tid == 0) {
        double ref_norm = 0.0;
        int g_st = kOk;
        for (int q = 0; q < num_parts; ++q) {
            const double qn = part_norm[q];
            if (!isfinite(qn)) {
                g_st = kFallbackNonFinite;
                break;
            }
            ref_norm = fmax(ref_norm, qn);
            if (part_status[q] != kOk && g_st == kOk) {
                g_st = part_status[q];
            }
        }
        if (g_st == kOk && (!isfinite(ref_norm) || ref_norm == 0.0)) {
            g_st = kFallbackSingularPivot;
        }
        // Check recovery_schur.py relative cancellation heuristic against global ref_norm.
        if (g_st == kOk) {
            for (int q = 0; q < num_parts; ++q) {
                if (part_hi[q] > part_lo[q]) {
                    const double qsz = part_size[q];
                    const double qrc = part_rcond[q];
                    if (!isfinite(qrc) || qrc <= kFp64Eps ||
                        qrc * fmin(qsz, ref_norm) <= kSqrtFp64Eps * ref_norm) {
                        g_st = kFallbackIllConditioned;
                        break;
                    }
                }
            }
        }
        double s_sz = 0.0;
        double s_rc = 1.0;
        if (g_st == kOk && num_cuts > 0) {
            const bool s_use_smem = (ns <= kMaxSmemSchurDim);
            double *slu = s_use_smem ? reinterpret_cast<double *>(smem_raw) : s_lu;
            int *spiv = s_use_smem
                            ? reinterpret_cast<int *>(slu + 10 * kMaxSmemSchurDim)
                            : s_piv;
            double *stmp = s_use_smem
                               ? reinterpret_cast<double *>(spiv + kMaxSmemSchurDim)
                               : aux;

            // Zero S band (kl=3, ku=3, ldab=10). Initial (i, c) at row r = 6 + i - c.
            for (int idx = 0; idx < 10 * ns; ++idx) slu[idx] = 0.0;

            // Assemble K = W[gamma, gamma] for |i - c| <= 3.
            for (int c = 0; c < ns; ++c) {
                const int i0 = max(0, c - 3);
                const int i1 = min(ns, c + 4);
                const int gc = gamma[c];
                for (int i = i0; i < i1; ++i) {
                    slu[(6 + i - c) + 10 * c] = band_entry_2(ab, dim, gamma[i], gc);
                }
            }
            // Subtract C_q = F_q T_q[edge] for each non-empty interior segment q.
            for (int q = 0; q < num_parts; ++q) {
                const int qnc = part_nc[q];
                if (part_hi[q] <= part_lo[q] || qnc == 0) continue;
                const int gs = part_gstart[q];
                const double *cq = c_pool + static_cast<std::size_t>(q) * 16u;
                for (int r = 0; r < qnc; ++r) {
                    const int i = gs + r;
                    for (int cc = 0; cc < qnc; ++cc) {
                        const int c = gs + cc;
                        slu[(6 + i - c) + 10 * c] -= cq[r * 4 + cc];
                    }
                }
            }
            // Compute ||S||_inf.
            for (int i = 0; i < ns; ++i) {
                double rs = 0.0;
                const int c0 = max(0, i - 3);
                const int c1 = min(ns, i + 4);
                for (int c = c0; c < c1; ++c) {
                    const double v = fabs(slu[(6 + i - c) + 10 * c]);
                    if (!isfinite(v)) {
                        g_st = kFallbackNonFinite;
                        break;
                    }
                    rs += v;
                }
                if (g_st != kOk) break;
                s_sz = fmax(s_sz, rs);
            }
            if (g_st == kOk) {
                g_st = band_lu_factor<3, 3>(ns, slu, spiv, s_sz);
            }
            if (g_st == kOk) {
                g_st = band_lu_rcond_inf<3, 3>(ns, slu, spiv, s_sz, stmp, s_rc);
            }
            if (g_st == kOk &&
                (!isfinite(s_rc) || s_rc <= kFp64Eps ||
                 s_rc * fmin(s_sz, ref_norm) <= kSqrtFp64Eps * ref_norm)) {
                g_st = kFallbackIllConditioned;
            }
            if (s_use_smem && g_st == kOk) {
                for (int idx = 0; idx < 10 * ns; ++idx) s_lu[idx] = slu[idx];
                for (int idx = 0; idx < ns; ++idx) s_piv[idx] = spiv[idx];
            }
        }
        *ref_norm_out = ref_norm;
        *s_size_out = s_sz;
        *s_rcond_out = s_rc;
        *max_eta_out = 0.0;
        *status_out = g_st;
    }
}

// Phase 3-5 Cooperative Single-RHS Solve + Exact Original-System eta_inf Gate.
// Note: Called once per causal RODAS5P stage RHS (8 times per step attempt).
// Grid: P CTAs, Block: 32 threads.
__global__ void schur_solve_rhs_coop_kernel(
    int dim,
    int num_parts,
    int num_cuts,
    int ns,
    const double *__restrict__ ab,
    const double *__restrict__ b,
    double *__restrict__ x,
    const int *__restrict__ part_lo,
    const int *__restrict__ part_hi,
    const int *__restrict__ part_gstart,
    const int *__restrict__ part_nc,
    const int *__restrict__ part_lu_off,
    const int *__restrict__ part_t_off,
    const int *__restrict__ part_piv_off,
    const int *__restrict__ cuts,
    const int *__restrict__ gamma,
    const double *__restrict__ lu_pool,
    const int *__restrict__ piv_pool,
    const double *__restrict__ t_pool,
    const double *__restrict__ s_lu,
    const int *__restrict__ s_piv,
    double *__restrict__ s_rhs,
    double *__restrict__ z_buf,
    double *__restrict__ fz_pool,
    int *__restrict__ part_bad,
    PartBwd *__restrict__ part_bwd,
    double *__restrict__ last_eta_out,
    double *__restrict__ max_eta_out,
    int *__restrict__ status_io,
    int *__restrict__ solve_bad_io) {
    const int p = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lo = part_lo[p];
    const int hi = part_hi[p];
    const int mp = hi - lo;
    const int gstart = part_gstart[p];
    const int nc = part_nc[p];

    const int init_status = *status_io;

    // Phase 3a: Parallel interior forward/back solve z_p = H_p^{-1} b_p and F_p z_p[edge].
    if (init_status == kOk) {
        int bad = 0;
        if (mp > 0) {
            for (int i = tid; i < mp; i += kThreadsPerCta) {
                const double bv = b[lo + i];
                if (!isfinite(bv)) bad = 1;
                z_buf[lo + i] = bv;
            }
            __syncthreads();  // #1 (uniform inside init_status == kOk && mp > 0)
            if (tid == 0) {
                const double *glu = lu_pool + static_cast<std::size_t>(part_lu_off[p]);
                const int *gpiv = piv_pool + static_cast<std::size_t>(part_piv_off[p]);
                if (band_lu_solve<2, 2>(mp, glu, gpiv, z_buf + lo) != kOk) {
                    bad = 1;
                }
            }
            __syncthreads();  // #2
            if (nc > 0 && tid < nc) {
                const int n_edge = (mp == 2) ? 2 : 4;
                int edge[4];
                edge[0] = 0;
                edge[1] = 1;
                edge[2] = mp - 2;
                edge[3] = mp - 1;
                const int gr = gamma[gstart + tid];
                double sum = 0.0;
                for (int ei = 0; ei < n_edge; ++ei) {
                    const int e = edge[ei];
                    sum += band_entry_2(ab, dim, gr, lo + e) * z_buf[lo + e];
                }
                if (!isfinite(sum)) bad = 1;
                fz_pool[p * 4 + tid] = sum;
            }
        }
        const int any_bad = __syncthreads_or(bad);
        if (tid == 0) part_bad[p] = any_bad;
    }

    cg::this_grid().sync();

    // Phase 3b: CTA 0 solves S v = b_Gamma - sum_p F_p z_p[edge].
    if (p == 0 && tid == 0) {
        int sbad = 0;
        if (init_status == kOk) {
            for (int q = 0; q < num_parts; ++q) {
                if (part_bad[q] != 0) sbad = 1;
            }
            if (sbad == 0 && num_cuts > 0) {
                for (int k = 0; k < ns; ++k) {
                    const double gv = b[gamma[k]];
                    if (!isfinite(gv)) sbad = 1;
                    s_rhs[k] = gv;
                }
                for (int q = 0; q < num_parts; ++q) {
                    const int qnc = part_nc[q];
                    if (part_hi[q] <= part_lo[q] || qnc == 0) continue;
                    const int gs = part_gstart[q];
                    for (int r = 0; r < qnc; ++r) {
                        s_rhs[gs + r] -= fz_pool[q * 4 + r];
                    }
                }
                if (sbad == 0 && band_lu_solve<3, 3>(ns, s_lu, s_piv, s_rhs) != kOk) {
                    sbad = 1;
                }
                if (sbad == 0) {
                    for (int k = 0; k < ns; ++k) {
                        if (!isfinite(s_rhs[k])) sbad = 1;
                        x[gamma[k]] = s_rhs[k];
                    }
                }
            }
        }
        *solve_bad_io = sbad;
    }

    cg::this_grid().sync();

    // Phase 3c: Parallel back-update x_p = z_p - T_p v[interface].
    const int sbad_glob = *solve_bad_io;
    if (init_status == kOk && sbad_glob == 0 && mp > 0) {
        const double *gt = t_pool + static_cast<std::size_t>(part_t_off[p]);
        for (int i = tid; i < mp; i += kThreadsPerCta) {
            double val = z_buf[lo + i];
            for (int c = 0; c < nc; ++c) {
                val -= gt[static_cast<std::size_t>(c) * static_cast<std::size_t>(mp) + i] *
                       x[gamma[gstart + c]];
            }
            x[lo + i] = val;
        }
    }

    cg::this_grid().sync();

    // Phase 4: Exact original-system residual check W x - b over owned rows of every CTA.
    if (init_status == kOk && sbad_glob == 0) {
        double res_m = 0.0, w_m = 0.0, x_m = 0.0, b_m = 0.0;
        int bad = 0;
        auto scan_row = [&](int r) {
            const double xr = x[r];
            const double br = b[r];
            if (!isfinite(xr) || !isfinite(br)) {
                bad = 1;
                return;
            }
            double wx = 0.0;
            double rs = 0.0;
            const int c0 = max(0, r - 2);
            const int c1 = min(dim, r + 3);
            for (int c = c0; c < c1; ++c) {
                const double a = band_entry_2(ab, dim, r, c);
                const double xc = x[c];
                if (!isfinite(a) || !isfinite(xc)) {
                    bad = 1;
                    return;
                }
                wx += a * xc;
                rs += fabs(a);
            }
            const double rr = fabs(wx - br);
            if (!isfinite(wx) || !isfinite(rs) || !isfinite(rr)) {
                bad = 1;
                return;
            }
            res_m = fmax(res_m, rr);
            w_m = fmax(w_m, rs);
            x_m = fmax(x_m, fabs(xr));
            b_m = fmax(b_m, fabs(br));
        };
        for (int r = lo + tid; r < hi; r += kThreadsPerCta) scan_row(r);
        if (p > 0) {
            const int sr = 2 * cuts[p - 1];
            if (tid < 2) scan_row(sr + tid);
        }
        for (int off = 16; off > 0; off >>= 1) {
            res_m = fmax(res_m, __shfl_down_sync(0xffffffffu, res_m, off));
            w_m = fmax(w_m, __shfl_down_sync(0xffffffffu, w_m, off));
            x_m = fmax(x_m, __shfl_down_sync(0xffffffffu, x_m, off));
            b_m = fmax(b_m, __shfl_down_sync(0xffffffffu, b_m, off));
            bad |= __shfl_down_sync(0xffffffffu, bad, off);
        }
        if (tid == 0) {
            part_bwd[p] = PartBwd{res_m, w_m, x_m, b_m, bad, 0};
        }
    }

    cg::this_grid().sync();

    // Phase 5: CTA 0 combines eta_inf and enforces fail-closed sticky status.
    if (p == 0 && tid == 0) {
        if (init_status != kOk) {
            *last_eta_out = __longlong_as_double(0x7ff0000000000000LL);
            return;
        }
        if (sbad_glob != 0) {
            *last_eta_out = __longlong_as_double(0x7ff0000000000000LL);
            *max_eta_out = __longlong_as_double(0x7ff0000000000000LL);
            *status_io = kFallbackNonFinite;
            return;
        }
        double res_m = 0.0, w_m = 0.0, x_m = 0.0, b_m = 0.0;
        int any_bad = 0;
        for (int q = 0; q < num_parts; ++q) {
            const PartBwd pb = part_bwd[q];
            res_m = fmax(res_m, pb.res_max);
            w_m = fmax(w_m, pb.w_max);
            x_m = fmax(x_m, pb.x_max);
            b_m = fmax(b_m, pb.b_max);
            any_bad |= pb.bad;
        }
        double eta = 0.0;
        if (any_bad != 0) {
            eta = __longlong_as_double(0x7ff0000000000000LL);
            *status_io = kFallbackNonFinite;
        } else if (x_m == 0.0) {
            eta = (b_m == 0.0) ? 0.0 : 1.0;
        } else if (w_m == 0.0) {
            eta = (b_m == 0.0) ? __longlong_as_double(0x7ff0000000000000LL) : 1.0;
        } else if (w_m > 1.0e140 || x_m > 1.0e140 || w_m < 1.0e-140 || x_m < 1.0e-140 ||
                   !isfinite(w_m * x_m + b_m) || (w_m * x_m + b_m) == 0.0) {
            eta = exact_eta_scaled(ab, b, x, dim);
        } else {
            eta = res_m / (w_m * x_m + b_m);
        }
        *last_eta_out = eta;
        *max_eta_out = fmax(*max_eta_out, eta);
        if (any_bad == 0 && (!isfinite(eta) || eta > kBwdErrTol)) {
            *status_io = !isfinite(eta) ? kFallbackNonFinite : kFallbackBwdErr;
        }
    }
}

// Standalone original-system backward-error verifier (used for corruption-injection testing
// and post-hoc validation without altering solver hot path).
__global__ void verify_eta_only_kernel(
    int dim,
    const double *__restrict__ ab,
    const double *__restrict__ b,
    const double *__restrict__ x,
    double *__restrict__ eta_out,
    int *__restrict__ status_io) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const double eta = exact_eta_scaled(ab, b, x, dim);
        *eta_out = eta;
        if (!isfinite(eta)) {
            *status_io = kFallbackNonFinite;
        } else if (eta > kBwdErrTol) {
            *status_io = kFallbackBwdErr;
        }
    }
}

inline cudaError_t alloc_workspace(DeviceWorkspace &ws, const SchurPlan &plan) {
    ws.plan = plan;
    ws.workspace_bytes = 0;
    const int P = plan.num_parts;
    const int M = plan.num_cuts;
    const int ns = plan.ns;
    const int dim = plan.dim;
    const std::size_t aux_n = static_cast<std::size_t>(
        std::max({1, plan.max_mp, ns, dim}));
    ws.aux_cap = aux_n;

    auto dalloc = [&](auto **ptr, std::size_t count) -> cudaError_t {
        if (count == 0) count = 1;
        const std::size_t bytes = count * sizeof(**ptr);
        const cudaError_t rc = cudaMalloc(reinterpret_cast<void **>(ptr), bytes);
        if (rc == cudaSuccess) ws.workspace_bytes += bytes;
        return rc;
    };
    cudaError_t rc = cudaSuccess;
    if ((rc = dalloc(&ws.d_part_lo, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_hi, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_gstart, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_nc, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_lu_off, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_t_off, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_piv_off, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_cuts, static_cast<std::size_t>(std::max(1, M)))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_gamma, static_cast<std::size_t>(std::max(1, ns)))) != cudaSuccess) return rc;

    if ((rc = dalloc(&ws.d_lu_pool, static_cast<std::size_t>(7 * dim))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_piv_pool, static_cast<std::size_t>(dim))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_t_pool, static_cast<std::size_t>(4 * dim))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_c_pool, static_cast<std::size_t>(16 * P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_s_lu, static_cast<std::size_t>(10 * std::max(1, ns)))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_s_piv, static_cast<std::size_t>(std::max(1, ns)))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_s_rhs, static_cast<std::size_t>(std::max(1, ns)))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_z_buf, static_cast<std::size_t>(dim))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_fz_pool, static_cast<std::size_t>(4 * P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_norm, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_size, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_rcond, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_status, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_bad, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_part_bwd, static_cast<std::size_t>(P))) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_ref_norm, 1)) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_s_size, 1)) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_s_rcond, 1)) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_last_eta, 1)) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_max_eta, 1)) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_status, 1)) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_solve_bad, 1)) != cudaSuccess) return rc;
    if ((rc = dalloc(&ws.d_aux, aux_n)) != cudaSuccess) return rc;

    std::vector<int> gamma(static_cast<std::size_t>(std::max(1, ns)), 0);
    for (int i = 0; i < M; ++i) {
        gamma[2 * i] = 2 * plan.cuts[i];
        gamma[2 * i + 1] = 2 * plan.cuts[i] + 1;
    }
    if ((rc = cudaMemcpy(ws.d_part_lo, plan.part_lo, P * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
    if ((rc = cudaMemcpy(ws.d_part_hi, plan.part_hi, P * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
    if ((rc = cudaMemcpy(ws.d_part_gstart, plan.part_gstart, P * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
    if ((rc = cudaMemcpy(ws.d_part_nc, plan.part_nc, P * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
    if ((rc = cudaMemcpy(ws.d_part_lu_off, plan.part_lu_off, P * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
    if ((rc = cudaMemcpy(ws.d_part_t_off, plan.part_t_off, P * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
    if ((rc = cudaMemcpy(ws.d_part_piv_off, plan.part_piv_off, P * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
    if (M > 0) {
        if ((rc = cudaMemcpy(ws.d_cuts, plan.cuts, M * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
        if ((rc = cudaMemcpy(ws.d_gamma, gamma.data(), ns * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
    } else {
        int z = 0;
        if ((rc = cudaMemcpy(ws.d_cuts, &z, sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
        if ((rc = cudaMemcpy(ws.d_gamma, &z, sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) return rc;
    }
    // Dynamic smem covers max(interior smem, Schur smem) with 8-byte alignment.
    const std::size_t interior_smem =
        (7u * kMaxSmemInteriorDim + kMaxSmemInteriorDim) * sizeof(double) +
        kMaxSmemInteriorDim * sizeof(int);
    const std::size_t schur_smem =
        (10u * kMaxSmemSchurDim + kMaxSmemSchurDim) * sizeof(double) +
        kMaxSmemSchurDim * sizeof(int);
    ws.smem_bytes_per_cta = static_cast<int>(std::max(interior_smem, schur_smem));
    ws.syncthreads_per_factor = 4;  // #1..#4 + 1 cooperative grid barrier
    ws.syncthreads_per_rhs = 3;     // #1,#2,vote + 4 cooperative grid barriers
    return cudaSuccess;
}

inline void free_workspace(DeviceWorkspace &ws) noexcept {
    auto df = [](auto *&p) {
        if (p != nullptr) {
            cudaFree(p);
            p = nullptr;
        }
    };
    df(ws.d_part_lo);
    df(ws.d_part_hi);
    df(ws.d_part_gstart);
    df(ws.d_part_nc);
    df(ws.d_part_lu_off);
    df(ws.d_part_t_off);
    df(ws.d_part_piv_off);
    df(ws.d_cuts);
    df(ws.d_gamma);
    df(ws.d_lu_pool);
    df(ws.d_piv_pool);
    df(ws.d_t_pool);
    df(ws.d_c_pool);
    df(ws.d_s_lu);
    df(ws.d_s_piv);
    df(ws.d_s_rhs);
    df(ws.d_z_buf);
    df(ws.d_fz_pool);
    df(ws.d_part_norm);
    df(ws.d_part_size);
    df(ws.d_part_rcond);
    df(ws.d_part_status);
    df(ws.d_part_bad);
    df(ws.d_part_bwd);
    df(ws.d_ref_norm);
    df(ws.d_s_size);
    df(ws.d_s_rcond);
    df(ws.d_last_eta);
    df(ws.d_max_eta);
    df(ws.d_status);
    df(ws.d_solve_bad);
    df(ws.d_aux);
    ws.workspace_bytes = 0;
}

inline cudaError_t launch_factor(
    DeviceWorkspace &ws, const double *d_ab, cudaStream_t stream = nullptr) {
    int dim = ws.plan.dim;
    int P = ws.plan.num_parts;
    int M = ws.plan.num_cuts;
    int ns = ws.plan.ns;
    void *args[] = {
        &dim, &P, &M, &ns,
        const_cast<double **>(&d_ab),
        &ws.d_part_lo, &ws.d_part_hi, &ws.d_part_gstart, &ws.d_part_nc,
        &ws.d_part_lu_off, &ws.d_part_t_off, &ws.d_part_piv_off,
        &ws.d_cuts, &ws.d_gamma,
        &ws.d_lu_pool, &ws.d_piv_pool, &ws.d_t_pool, &ws.d_c_pool,
        &ws.d_s_lu, &ws.d_s_piv,
        &ws.d_part_norm, &ws.d_part_size, &ws.d_part_rcond, &ws.d_part_status,
        &ws.d_ref_norm, &ws.d_s_size, &ws.d_s_rcond, &ws.d_max_eta,
        &ws.d_status, &ws.d_aux,
    };
    return cudaLaunchCooperativeKernel(
        reinterpret_cast<void *>(schur_factor_coop_kernel),
        dim3(static_cast<unsigned>(P)),
        dim3(static_cast<unsigned>(kThreadsPerCta)),
        args,
        static_cast<std::size_t>(ws.smem_bytes_per_cta),
        stream);
}

inline cudaError_t launch_solve_rhs(
    DeviceWorkspace &ws,
    const double *d_ab,
    const double *d_b,
    double *d_x,
    cudaStream_t stream = nullptr) {
    int dim = ws.plan.dim;
    int P = ws.plan.num_parts;
    int M = ws.plan.num_cuts;
    int ns = ws.plan.ns;
    void *args[] = {
        &dim, &P, &M, &ns,
        const_cast<double **>(&d_ab),
        const_cast<double **>(&d_b),
        &d_x,
        &ws.d_part_lo, &ws.d_part_hi, &ws.d_part_gstart, &ws.d_part_nc,
        &ws.d_part_lu_off, &ws.d_part_t_off, &ws.d_part_piv_off,
        &ws.d_cuts, &ws.d_gamma,
        &ws.d_lu_pool, &ws.d_piv_pool, &ws.d_t_pool,
        &ws.d_s_lu, &ws.d_s_piv, &ws.d_s_rhs,
        &ws.d_z_buf, &ws.d_fz_pool,
        &ws.d_part_bad, &ws.d_part_bwd,
        &ws.d_last_eta, &ws.d_max_eta,
        &ws.d_status, &ws.d_solve_bad,
    };
    return cudaLaunchCooperativeKernel(
        reinterpret_cast<void *>(schur_solve_rhs_coop_kernel),
        dim3(static_cast<unsigned>(P)),
        dim3(static_cast<unsigned>(kThreadsPerCta)),
        args,
        0,
        stream);
}

}  // namespace mosaic_ode::recovery_schur
