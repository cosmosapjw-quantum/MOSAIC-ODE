#include "mosaic_ode/trajectory_cuda_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

namespace mosaic_ode::gpu {
namespace {

constexpr int kJfnkBlockSize = 256;
constexpr int kJfnkNumWarps = kJfnkBlockSize / 32;
constexpr double kEpsF32 = 5.9604644775390625e-8;

inline void jfnk_add_sync_ns(
    std::chrono::steady_clock::time_point start,
    mosaic_work_counters *work) noexcept {
    if (work == nullptr) return;
    const auto end = std::chrono::steady_clock::now();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    if (ns > 0) {
        work->cuda_sync_ns += static_cast<std::uint64_t>(ns);
    }
}

struct alignas(8) DeviceJfnkCtrl {
    double gamma_s;
    double lambda_scale;
    double eff_gamma;
    double rtol;
    double atol;
    double newton_tol_wrms;
    double gmres_forcing_min;
    double gmres_forcing_max;
    double smw_eta;
    double smw_factor_norm_cap;
    double smw_min_pivot_tol;
    double alpha;
    double A;
    double B;
    double initial_res_wrms;
    double final_res_wrms;
    double max_abs_residual;
    double last_cond_proxy;
    double last_cap_det;
    double last_cap_min_pivot;
    uint64_t newton_iters;
    uint64_t krylov_iters;
    uint64_t jvp_evals;
    uint64_t rhs_evals;
    uint64_t line_search_evals;
    uint64_t adapter_precond_applies;
    uint64_t adapter_updates;
    uint64_t adapter_rollbacks;
    uint64_t adapter_abstains;
    uint64_t smw_fallbacks;
    int32_t dim;
    int32_t max_newton_iters;
    int32_t gmres_m;
    int32_t max_gmres_restarts;
    int32_t max_rank;
    int32_t active_rank;
    int32_t allow_smw;
    int32_t has_ext_secant;
    int32_t update_slot_cursor;
    int32_t converged;
    int32_t stagnated;
    int32_t status_code;
};

__device__ __forceinline__ double jfnk_warp_sum(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double jfnk_warp_max(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmax(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ int jfnk_warp_and(int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val &= __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Race-free cooperative single-block reductions: trailing __syncthreads() guards reuse of smem/iflag.
__device__ __forceinline__ double jfnk_block_sum(double val, double *smem) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    val = jfnk_warp_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < kJfnkNumWarps) ? smem[lane] : 0.0;
        v = jfnk_warp_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const double res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ double jfnk_block_max_finite(
    double val,
    int fin_flag,
    double *smem,
    int *iflag,
    int &all_fin_out) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    int f = jfnk_warp_and(fin_flag);
    double m = jfnk_warp_max(fin_flag ? val : 0.0);
    if (lane == 0) {
        smem[warp] = m;
        iflag[warp] = f;
    }
    __syncthreads();
    if (warp == 0) {
        double v = (lane < kJfnkNumWarps) ? smem[lane] : 0.0;
        int fv = (lane < kJfnkNumWarps) ? iflag[lane] : 1;
        v = jfnk_warp_max(v);
        fv = jfnk_warp_and(fv);
        if (lane == 0) {
            smem[0] = fv ? v : __longlong_as_double(0x7ff8000000000000LL);
            iflag[0] = fv;
        }
    }
    __syncthreads();
    const double res = smem[0];
    all_fin_out = iflag[0];
    __syncthreads();
    return res;
}

__device__ void jfnk_brusselator_rhs(
    int n_blocks,
    double alpha,
    double A,
    double B,
    const double *__restrict__ y,
    double *__restrict__ f) {
    const double dx = 1.0 / static_cast<double>(n_blocks + 1);
    const double coeff = alpha / (dx * dx);
    const double u_bc = A;
    const double v_bc = B / A;
    for (int cell = static_cast<int>(threadIdx.x); cell < n_blocks; cell += blockDim.x) {
        const double u = y[2 * cell];
        const double v = y[2 * cell + 1];
        const double ul = (cell == 0) ? u_bc : y[2 * (cell - 1)];
        const double ur = (cell + 1 == n_blocks) ? u_bc : y[2 * (cell + 1)];
        const double vl = (cell == 0) ? v_bc : y[2 * (cell - 1) + 1];
        const double vr = (cell + 1 == n_blocks) ? v_bc : y[2 * (cell + 1) + 1];
        f[2 * cell] = A + u * u * v - (B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
        f[2 * cell + 1] = B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
    }
}

__device__ void jfnk_brusselator_jvp_w(
    int n_blocks,
    double alpha,
    double A,
    double B,
    double eff_gamma,
    const double *__restrict__ y,
    const double *__restrict__ w,
    double *__restrict__ q) {
    (void)A;
    const double dx = 1.0 / static_cast<double>(n_blocks + 1);
    const double coeff = alpha / (dx * dx);
    for (int cell = static_cast<int>(threadIdx.x); cell < n_blocks; cell += blockDim.x) {
        const double u = y[2 * cell];
        const double v = y[2 * cell + 1];
        const double wu = w[2 * cell];
        const double wv = w[2 * cell + 1];
        const double wul = (cell == 0) ? 0.0 : w[2 * (cell - 1)];
        const double wur = (cell + 1 == n_blocks) ? 0.0 : w[2 * (cell + 1)];
        const double wvl = (cell == 0) ? 0.0 : w[2 * (cell - 1) + 1];
        const double wvr = (cell + 1 == n_blocks) ? 0.0 : w[2 * (cell + 1) + 1];
        const double ju = (2.0 * u * v - (B + 1.0)) * wu + (u * u) * wv +
                          coeff * (wul - 2.0 * wu + wur);
        const double jv = (B - 2.0 * u * v) * wu - (u * u) * wv +
                          coeff * (wvl - 2.0 * wv + wvr);
        q[2 * cell] = wu - eff_gamma * ju;
        q[2 * cell + 1] = wv - eff_gamma * jv;
    }
}

__device__ void jfnk_compute_res_metrics(
    int n,
    double eff_gamma,
    double rtol,
    double atol,
    const double *__restrict__ y,
    const double *__restrict__ psi,
    const double *__restrict__ f,
    double *__restrict__ res,
    double *smem,
    int *iflag,
    double &out_wrms,
    double &out_max_abs,
    double &out_l2,
    int &out_ok) {
    double sq_wrms = 0.0;
    double sq_l2 = 0.0;
    double loc_max = 0.0;
    int fin = 1;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        const double yi = y[i];
        const double pi = psi[i];
        const double fi = f[i];
        const double ri = (yi - pi) - eff_gamma * fi;
        res[i] = ri;
        const double scale = atol + rtol * fmax(fabs(pi), fabs(yi));
        if (!isfinite(yi) || !isfinite(fi) || !isfinite(ri) || !isfinite(scale) || !(scale > 0.0)) {
            fin = 0;
        } else {
            const double q = ri / scale;
            sq_wrms += q * q;
            sq_l2 += ri * ri;
            loc_max = fmax(loc_max, fabs(ri));
        }
    }
    const double max_abs = jfnk_block_max_finite(loc_max, fin, smem, iflag, out_ok);
    const double tot_wrms = jfnk_block_sum(sq_wrms, smem);
    const double tot_l2 = jfnk_block_sum(sq_l2, smem);
    if (!out_ok || !isfinite(max_abs) || !isfinite(tot_wrms) || !isfinite(tot_l2)) {
        out_ok = 0;
        out_wrms = __longlong_as_double(0x7ff8000000000000LL);
        out_max_abs = __longlong_as_double(0x7ff8000000000000LL);
        out_l2 = __longlong_as_double(0x7ff8000000000000LL);
        return;
    }
    out_max_abs = max_abs;
    out_wrms = sqrt(tot_wrms / static_cast<double>(n));
    out_l2 = sqrt(tot_l2);
    if (!isfinite(out_wrms) || !isfinite(out_l2)) out_ok = 0;
}

__device__ bool jfnk_invert_cap(
    int r,
    const double C_in[4][4],
    double C_inv[4][4],
    double &out_det,
    double &out_min_piv,
    double &out_frob_c,
    double &out_kappa_f) {
    double A[4][8];
    double frob2 = 0.0;
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            const double val = C_in[i][j];
            if (!isfinite(val)) return false;
            A[i][j] = val;
            A[i][r + j] = (i == j) ? 1.0 : 0.0;
            frob2 += val * val;
        }
    }
    out_frob_c = sqrt(frob2);
    double det = 1.0;
    double min_piv = 1.0e300;
    for (int i = 0; i < r; ++i) {
        int piv = i;
        double pabs = fabs(A[i][i]);
        for (int k = i + 1; k < r; ++k) {
            if (fabs(A[k][i]) > pabs) {
                pabs = fabs(A[k][i]);
                piv = k;
            }
        }
        if (!isfinite(pabs) || pabs <= 0.0) {
            out_det = 0.0;
            out_min_piv = 0.0;
            out_kappa_f = __longlong_as_double(0x7ff0000000000000LL);
            return false;
        }
        min_piv = fmin(min_piv, pabs);
        if (piv != i) {
            det = -det;
            for (int j = 0; j < 2 * r; ++j) {
                const double tmp = A[i][j];
                A[i][j] = A[piv][j];
                A[piv][j] = tmp;
            }
        }
        det *= A[i][i];
        const double inv_p = 1.0 / A[i][i];
        for (int j = 0; j < 2 * r; ++j) A[i][j] *= inv_p;
        for (int k = 0; k < r; ++k) {
            if (k == i) continue;
            const double f = A[k][i];
            for (int j = 0; j < 2 * r; ++j) A[k][j] -= f * A[i][j];
        }
    }
    double inv_frob2 = 0.0;
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            const double v = A[i][r + j];
            if (!isfinite(v)) return false;
            C_inv[i][j] = v;
            inv_frob2 += v * v;
        }
    }
    out_det = det;
    out_min_piv = min_piv;
    out_kappa_f = out_frob_c * sqrt(inv_frob2);
    return isfinite(out_det) && isfinite(out_kappa_f);
}

// Validate live FP32 (U, V) factors and build FP64 capacitance inverse C_inv = (I + V^T D0^-1 U)^-1.
__device__ bool jfnk_validate_and_factor_smw(
    int n,
    int r,
    double factor_norm_cap,
    double min_pivot_tol,
    const double *__restrict__ d0,
    const float *__restrict__ u_mat,
    const float *__restrict__ v_mat,
    double *smem,
    int *iflag,
    double s_C[4][4],
    double s_C_inv[4][4],
    double &out_det,
    double &out_min_piv,
    double &out_kappa_f,
    int &s_flag) {
    if (r <= 0) {
        out_det = 1.0;
        out_min_piv = 1.0;
        out_kappa_f = 1.0;
        return false;
    }
    int fac_ok = 1;
    for (int j = 0; j < r; ++j) {
        const float *uj = u_mat + static_cast<std::size_t>(j) * n;
        const float *vj = v_mat + static_cast<std::size_t>(j) * n;
        double u2 = 0.0;
        double v2 = 0.0;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            const double uf = static_cast<double>(uj[i]);
            const double vf = static_cast<double>(vj[i]);
            if (!isfinite(uf) || !isfinite(vf)) {
                fac_ok = 0;
            } else {
                u2 += uf * uf;
                v2 += vf * vf;
            }
        }
        int fin_col = 1;
        (void)jfnk_block_max_finite(0.0, fac_ok, smem, iflag, fin_col);
        const double un2 = jfnk_block_sum(u2, smem);
        const double vn2 = jfnk_block_sum(v2, smem);
        if (!fin_col || !isfinite(un2) || !isfinite(vn2) ||
            sqrt(un2) > factor_norm_cap || sqrt(vn2) > factor_norm_cap) {
            fac_ok = 0;
        }
    }
    int all_fac_ok = 1;
    (void)jfnk_block_max_finite(0.0, fac_ok, smem, iflag, all_fac_ok);
    if (!all_fac_ok) return false;

    double vu_frob2 = 0.0;
    for (int p = 0; p < r; ++p) {
        const float *vp = v_mat + static_cast<std::size_t>(p) * n;
        for (int q = 0; q < r; ++q) {
            const float *uq = u_mat + static_cast<std::size_t>(q) * n;
            double part = 0.0;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                part += (static_cast<double>(vp[i]) * static_cast<double>(uq[i])) / d0[i];
            }
            const double dot = jfnk_block_sum(part, smem);
            if (threadIdx.x == 0) {
                s_C[p][q] = ((p == q) ? 1.0 : 0.0) + dot;
            }
            vu_frob2 += dot * dot;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double det = 0.0, min_piv = 0.0, frob_c = 0.0, kappa_f = 0.0;
        const bool ok_inv = jfnk_invert_cap(r, s_C, s_C_inv, det, min_piv, frob_c, kappa_f);
        const double min_det = pow(min_pivot_tol, static_cast<double>(r));
        const double fp32_amp = kappa_f * (1.0 + sqrt(vu_frob2)) * kEpsF32;
        s_flag = (ok_inv &&
                  min_piv >= min_pivot_tol * fmax(1.0, frob_c) &&
                  fabs(det) >= min_det &&
                  kappa_f <= (1.0 / min_pivot_tol) &&
                  isfinite(fp32_amp) && fp32_amp <= 1.0e-2)
                     ? 1
                     : 0;
        out_det = det;
        out_min_piv = min_piv;
        out_kappa_f = kappa_f;
    }
    __syncthreads();
    const int ok = s_flag;
    __syncthreads();
    return ok != 0;
}

// Attempt FP64-guarded Broyden rank-1 update into FP32 (U_cand, V_cand), committing iff all guards pass.
__device__ bool jfnk_try_smw_update(
    int n,
    int max_rank,
    int &cur_rank,
    int &slot_cursor,
    double factor_norm_cap,
    double min_pivot_tol,
    double eta,
    const double *__restrict__ d0,
    const double *__restrict__ s_vec,
    const double *__restrict__ y_sec,
    float *__restrict__ u_comm,
    float *__restrict__ v_comm,
    float *__restrict__ u_cand,
    float *__restrict__ v_cand,
    double *smem,
    int *iflag,
    double s_vt_s[4],
    double s_C_old[4][4],
    double s_C_new[4][4],
    double s_C_old_inv[4][4],
    double s_C_new_inv[4][4],
    double s_vy[4],
    double s_alpha[4],
    int &s_flag,
    DeviceJfnkCtrl *ctrl) {
    if (max_rank <= 0 || max_rank > static_cast<int>(MOSAIC_JFNK_MAX_RANK)) return false;

    double ssq_p = 0.0, sy_p = 0.0, ysq_p = 0.0;
    int fin = (isfinite(eta) && eta > 0.0 && eta <= 1.0) ? 1 : 0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        const double si = s_vec[i];
        const double yi = y_sec[i];
        const double di = d0[i];
        if (!isfinite(si) || !isfinite(yi) || !isfinite(di) || !(di > 0.0)) {
            fin = 0;
        } else {
            ssq_p += si * si;
            sy_p += si * yi;
            ysq_p += yi * yi;
        }
    }
    int all_fin = 1;
    (void)jfnk_block_max_finite(0.0, fin, smem, iflag, all_fin);
    if (!all_fin) return false;

    const double s_norm2 = jfnk_block_sum(ssq_p, smem);
    const double sy = jfnk_block_sum(sy_p, smem);
    const double y_norm2 = jfnk_block_sum(ysq_p, smem);
    const double s_norm = sqrt(s_norm2);
    if (!isfinite(s_norm) || s_norm <= 1.0e-12 || !isfinite(sy) || !(sy > 0.0) || !isfinite(y_norm2)) {
        return false;
    }

    const int tot = n * max_rank;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += blockDim.x) {
        u_cand[idx] = u_comm[idx];
        v_cand[idx] = v_comm[idx];
    }
    __syncthreads();

    // Attempt FP64-guarded symmetric rank-2 BFGS update inside M = D0 + U V^T (r <= 4, FP32 factors).
    // Strictly SPD whenever s^T y_sec > 0; preserves orthogonal modes and clusters W M^-1 eigenvalues near 1.
    const int pair_slot = (cur_rank + 2 <= max_rank) ? cur_rank : ((slot_cursor % (max_rank / 2)) * 2);
    const int new_rank = (cur_rank + 2 <= max_rank) ? (cur_rank + 2) : max_rank;
    const bool replacing = (cur_rank + 2 > max_rank);
    if (max_rank < 2 || (new_rank > static_cast<int>(MOSAIC_JFNK_MAX_RANK))) return false;

    for (int j = 0; j < cur_rank; ++j) {
        const float *vj = v_comm + static_cast<std::size_t>(j) * n;
        double part = 0.0;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            part += static_cast<double>(vj[i]) * s_vec[i];
        }
        const double dp = jfnk_block_sum(part, smem);
        if (threadIdx.x == 0) s_vt_s[j] = dp;
        __syncthreads();
    }

    // Compute ms = M_base * s (excluding replaced pair if replacing) and curvature s^T ms.
    double sms_p = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        const double si = s_vec[i];
        double ms = d0[i] * si;
        for (int j = 0; j < cur_rank; ++j) {
            if (replacing && (j == pair_slot || j == pair_slot + 1)) continue;
            ms += static_cast<double>(u_comm[static_cast<std::size_t>(j) * n + i]) * s_vt_s[j];
        }
        sms_p += si * ms;
    }
    const double sms = jfnk_block_sum(sms_p, smem);
    // Require strict positive curvature and non-degenerate cosine alignment.
    if (!isfinite(sms) || !(sms > 1.0e-12) ||
        !(sy > 1.0e-12) || sy < 1.0e-4 * s_norm * sqrt(y_norm2)) {
        return false;
    }

    // Skip update if secant residual is already tiny (M already exact along s).
    const double inv_sqrt_sy = 1.0 / sqrt(sy);
    const double inv_sqrt_sms = 1.0 / sqrt(sms);
    float *u_p0 = u_cand + static_cast<std::size_t>(pair_slot) * n;
    float *v_p0 = v_cand + static_cast<std::size_t>(pair_slot) * n;
    float *u_p1 = u_cand + static_cast<std::size_t>(pair_slot + 1) * n;
    float *v_p1 = v_cand + static_cast<std::size_t>(pair_slot + 1) * n;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        const double si = s_vec[i];
        double ms = d0[i] * si;
        for (int j = 0; j < cur_rank; ++j) {
            if (replacing && (j == pair_slot || j == pair_slot + 1)) continue;
            ms += static_cast<double>(u_comm[static_cast<std::size_t>(j) * n + i]) * s_vt_s[j];
        }
        const double a = y_sec[i] * inv_sqrt_sy;
        const double b = ms * inv_sqrt_sms;
        u_p0[i] = static_cast<float>(a);
        v_p0[i] = static_cast<float>(a);
        u_p1[i] = static_cast<float>(-b);
        v_p1[i] = static_cast<float>(b);
    }
    __syncthreads();

    double new_det = 0.0, new_piv = 0.0, new_kappa = 0.0;
    const bool new_ok = jfnk_validate_and_factor_smw(
        n, new_rank, factor_norm_cap, min_pivot_tol, d0, u_cand, v_cand,
        smem, iflag, s_C_new, s_C_new_inv, new_det, new_piv, new_kappa, s_flag);
    if (!new_ok) {
        if (threadIdx.x == 0) {
            ctrl->last_cap_det = new_det;
            ctrl->last_cap_min_pivot = new_piv;
            ctrl->last_cond_proxy = new_kappa;
        }
        __syncthreads();
        return false;
    }

    double old_det = 1.0, old_piv = 1.0, old_kappa = 1.0;
    if (cur_rank > 0) {
        const bool old_ok = jfnk_validate_and_factor_smw(
            n, cur_rank, factor_norm_cap, min_pivot_tol, d0, u_comm, v_comm,
            smem, iflag, s_C_old, s_C_old_inv, old_det, old_piv, old_kappa, s_flag);
        if (!old_ok) {
            return false;
        }
    }

    // Verify FP64 preconditioned secant residual ||M^-1 y_sec - s||_2 strictly improves.
    for (int p = 0; p < cur_rank; ++p) {
        const float *vp = v_comm + static_cast<std::size_t>(p) * n;
        double part = 0.0;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            part += (static_cast<double>(vp[i]) * y_sec[i]) / d0[i];
        }
        const double dp = jfnk_block_sum(part, smem);
        if (threadIdx.x == 0) s_vy[p] = dp;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int p = 0; p < cur_rank; ++p) {
            double a = 0.0;
            for (int q = 0; q < cur_rank; ++q) a += s_C_old_inv[p][q] * s_vy[q];
            s_alpha[p] = a;
        }
    }
    __syncthreads();
    double r_old_p = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        double ua = 0.0;
        for (int p = 0; p < cur_rank; ++p) {
            ua += static_cast<double>(u_comm[static_cast<std::size_t>(p) * n + i]) * s_alpha[p];
        }
        const double diff = (y_sec[i] - ua) / d0[i] - s_vec[i];
        r_old_p += diff * diff;
    }
    const double r_old = sqrt(jfnk_block_sum(r_old_p, smem));

    for (int p = 0; p < new_rank; ++p) {
        const float *vp = v_cand + static_cast<std::size_t>(p) * n;
        double part = 0.0;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            part += (static_cast<double>(vp[i]) * y_sec[i]) / d0[i];
        }
        const double dp = jfnk_block_sum(part, smem);
        if (threadIdx.x == 0) s_vy[p] = dp;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int p = 0; p < new_rank; ++p) {
            double a = 0.0;
            for (int q = 0; q < new_rank; ++q) a += s_C_new_inv[p][q] * s_vy[q];
            s_alpha[p] = a;
        }
    }
    __syncthreads();
    double r_new_p = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        double ua = 0.0;
        for (int p = 0; p < new_rank; ++p) {
            ua += static_cast<double>(u_cand[static_cast<std::size_t>(p) * n + i]) * s_alpha[p];
        }
        const double diff = (y_sec[i] - ua) / d0[i] - s_vec[i];
        r_new_p += diff * diff;
    }
    const double r_new = sqrt(jfnk_block_sum(r_new_p, smem));

    const bool accept = isfinite(r_old) && isfinite(r_new) && (r_new < r_old || r_new <= 1.0e-14 * s_norm);
    if (!accept) {
        return false;
    }

    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += blockDim.x) {
        u_comm[idx] = u_cand[idx];
        v_comm[idx] = v_cand[idx];
    }
    __syncthreads();
    cur_rank = new_rank;
    slot_cursor = (max_rank >= 2) ? ((pair_slot / 2) + 1) % (max_rank / 2) : 0;
    if (threadIdx.x == 0) {
        ctrl->last_cap_det = new_det;
        ctrl->last_cap_min_pivot = new_piv;
        ctrl->last_cond_proxy = new_kappa;
    }
    __syncthreads();
    return true;
}

__global__ void jfnk_bdf_brusselator_kernel(
    DeviceJfnkCtrl *__restrict__ ctrl,
    const double *__restrict__ psi,
    const double *__restrict__ y_init,
    const double *__restrict__ d0,
    const double *__restrict__ ext_s,
    const double *__restrict__ ext_y,
    double *__restrict__ y_cur,
    double *__restrict__ y_trial,
    double *__restrict__ f_cur,
    double *__restrict__ res_cur,
    double *__restrict__ res_trial,
    double *__restrict__ s_sec,
    double *__restrict__ y_sec,
    double *__restrict__ z_vec,
    double *__restrict__ w_tmp,
    double *__restrict__ q_tmp,
    double *__restrict__ v_basis,
    double *__restrict__ w_basis,
    float *__restrict__ u_comm,
    float *__restrict__ v_comm,
    float *__restrict__ u_cand,
    float *__restrict__ v_cand) {
    __shared__ double smem[kJfnkNumWarps];
    __shared__ int iflag[kJfnkNumWarps];
    __shared__ double s_H[MOSAIC_JFNK_MAX_KRYLOV + 1u][MOSAIC_JFNK_MAX_KRYLOV];
    __shared__ double s_cs[MOSAIC_JFNK_MAX_KRYLOV];
    __shared__ double s_sn[MOSAIC_JFNK_MAX_KRYLOV];
    __shared__ double s_g[MOSAIC_JFNK_MAX_KRYLOV + 1u];
    __shared__ double s_csol[MOSAIC_JFNK_MAX_KRYLOV];
    __shared__ double s_C_old[4][4];
    __shared__ double s_C_new[4][4];
    __shared__ double s_C_old_inv[4][4];
    __shared__ double s_C_new_inv[4][4];
    __shared__ double s_vt_s[4];
    __shared__ double s_vy[4];
    __shared__ double s_alpha[4];
    __shared__ int s_flag;

    const int n = ctrl->dim;
    const int n_blocks = n / 2;
    const double eff_gamma = ctrl->eff_gamma;
    const int gmres_m = ctrl->gmres_m;
    const int max_restarts = ctrl->max_gmres_restarts;
    const int max_rank = ctrl->max_rank;
    int active_rank = ctrl->active_rank;
    int slot_cursor = ctrl->update_slot_cursor;
    int allow_smw = ctrl->allow_smw;
    bool smw_disabled_this_solve = false;

    uint64_t newton_iters = 0u;
    uint64_t krylov_iters = 0u;
    uint64_t jvp_evals = 0u;
    uint64_t rhs_evals = 0u;
    uint64_t ls_evals = 0u;
    uint64_t precond_applies = 0u;
    uint64_t updates = 0u;
    uint64_t rollbacks = 0u;
    uint64_t abstains = 0u;
    uint64_t smw_fallbacks = 0u;
    int converged = 0;
    int stagnated = 0;
    int status_code = static_cast<int>(MOSAIC_OK);

    // Optional external secant update (used for adversarial rollback checks / explicit warm updates).
    if (ctrl->has_ext_secant != 0 && allow_smw != 0 && max_rank > 0) {
        const bool ok_u = jfnk_try_smw_update(
            n, max_rank, active_rank, slot_cursor,
            ctrl->smw_factor_norm_cap, ctrl->smw_min_pivot_tol, ctrl->smw_eta,
            d0, ext_s, ext_y, u_comm, v_comm, u_cand, v_cand,
            smem, iflag, s_vt_s, s_C_old, s_C_new, s_C_old_inv, s_C_new_inv,
            s_vy, s_alpha, s_flag, ctrl);
        if (ok_u) {
            updates += 1u;
        } else {
            rollbacks += 1u;
        }
    }

    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        y_cur[i] = y_init[i];
    }
    __syncthreads();

    jfnk_brusselator_rhs(n_blocks, ctrl->alpha, ctrl->A, ctrl->B, y_cur, f_cur);
    rhs_evals += 1u;
    __syncthreads();

    double r_wrms = 0.0, r_max = 0.0, r_l2 = 0.0;
    int r_ok = 1;
    jfnk_compute_res_metrics(
        n, eff_gamma, ctrl->rtol, ctrl->atol, y_cur, psi, f_cur, res_cur,
        smem, iflag, r_wrms, r_max, r_l2, r_ok);
    const double init_wrms = r_wrms;

    if (!r_ok) {
        status_code = static_cast<int>(MOSAIC_NUMERICAL_FAILURE);
    } else if (r_wrms <= ctrl->newton_tol_wrms) {
        converged = 1;
    } else {
        for (int niter = 0; niter < ctrl->max_newton_iters; ++niter) {
            newton_iters += 1u;
            bool smw_used_this_newton = false;
            bool retry_without_smw = false;

            do {
                retry_without_smw = false;
                smw_used_this_newton = false;

                // Validate live SMW factors once per Newton iteration.
                bool use_smw = (allow_smw != 0 && !smw_disabled_this_solve && active_rank > 0);
                if (use_smw) {
                    double det = 0.0, min_piv = 0.0, kappa = 0.0;
                    if (!jfnk_validate_and_factor_smw(
                            n, active_rank, ctrl->smw_factor_norm_cap, ctrl->smw_min_pivot_tol,
                            d0, u_comm, v_comm, smem, iflag, s_C_new, s_C_new_inv,
                            det, min_piv, kappa, s_flag)) {
                        use_smw = false;
                        smw_disabled_this_solve = true;
                        active_rank = 0;
                        rollbacks += 1u;
                        smw_fallbacks += 1u;
                        abstains += 1u;
                    } else if (threadIdx.x == 0) {
                        ctrl->last_cap_det = det;
                        ctrl->last_cap_min_pivot = min_piv;
                        ctrl->last_cond_proxy = kappa;
                    }
                    __syncthreads();
                }

                // Right-preconditioned FGMRES(m) with restarts solving W z = -res_cur.
                const double eta_ew = fmax(
                    ctrl->gmres_forcing_min,
                    fmin(ctrl->gmres_forcing_max, 0.25 * ctrl->newton_tol_wrms / fmax(r_wrms, 1.0e-15)));
                const double lin_tol = eta_ew * r_l2;

                for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                    z_vec[i] = 0.0;
                }
                __syncthreads();

                double lin_res_norm = r_l2;
                bool smw_runtime_fault = false;

                for (int restart = 0; restart <= max_restarts && lin_res_norm > lin_tol; ++restart) {
                    double beta = 0.0;
                    if (restart == 0) {
                        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                            v_basis[i] = -res_cur[i] / r_l2;
                        }
                        beta = r_l2;
                    } else {
                        jfnk_brusselator_jvp_w(
                            n_blocks, ctrl->alpha, ctrl->A, ctrl->B, eff_gamma, y_cur, z_vec, q_tmp);
                        jvp_evals += 1u;
                        __syncthreads();
                        double rsq_p = 0.0;
                        int rfin = 1;
                        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                            const double rv = -res_cur[i] - q_tmp[i];
                            w_tmp[i] = rv;
                            if (!isfinite(rv)) rfin = 0;
                            else rsq_p += rv * rv;
                        }
                        int rok = 1;
                        (void)jfnk_block_max_finite(0.0, rfin, smem, iflag, rok);
                        beta = sqrt(jfnk_block_sum(rsq_p, smem));
                        if (!rok || !isfinite(beta)) {
                            lin_res_norm = __longlong_as_double(0x7ff8000000000000LL);
                            break;
                        }
                        if (beta <= lin_tol) {
                            lin_res_norm = beta;
                            break;
                        }
                        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                            v_basis[i] = w_tmp[i] / beta;
                        }
                    }
                    __syncthreads();

                    if (threadIdx.x == 0) {
                        s_g[0] = beta;
                        for (int k = 1; k <= gmres_m; ++k) s_g[k] = 0.0;
                    }
                    __syncthreads();

                    int k_done = 0;
                    for (int j = 0; j < gmres_m; ++j) {
                        krylov_iters += 1u;
                        const double *vj = v_basis + static_cast<std::size_t>(j) * n;
                        double *wj = w_basis + static_cast<std::size_t>(j) * n;

                        // Apply right preconditioner M^-1 v_j.
                        if (use_smw) {
                            for (int p = 0; p < active_rank; ++p) {
                                const float *vp = v_comm + static_cast<std::size_t>(p) * n;
                                double part = 0.0;
                                for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                                    part += (static_cast<double>(vp[i]) * vj[i]) / d0[i];
                                }
                                const double dp = jfnk_block_sum(part, smem);
                                if (threadIdx.x == 0) s_vy[p] = dp;
                                __syncthreads();
                            }
                            if (threadIdx.x == 0) {
                                for (int p = 0; p < active_rank; ++p) {
                                    double a = 0.0;
                                    for (int q = 0; q < active_rank; ++q) {
                                        a += s_C_new_inv[p][q] * s_vy[q];
                                    }
                                    s_alpha[p] = a;
                                }
                            }
                            __syncthreads();
                            int wfin = 1;
                            for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                                double ua = 0.0;
                                for (int p = 0; p < active_rank; ++p) {
                                    ua += static_cast<double>(u_comm[static_cast<std::size_t>(p) * n + i]) * s_alpha[p];
                                }
                                const double wi = (vj[i] - ua) / d0[i];
                                wj[i] = wi;
                                if (!isfinite(wi)) wfin = 0;
                            }
                            int wok = 1;
                            (void)jfnk_block_max_finite(0.0, wfin, smem, iflag, wok);
                            if (!wok) {
                                smw_runtime_fault = true;
                                break;
                            }
                            precond_applies += 1u;
                            smw_used_this_newton = true;
                        } else {
                            for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                                wj[i] = vj[i] / d0[i];
                            }
                        }
                        __syncthreads();

                        // Matrix-free JVP: q = W * w_j = w_j - eff_gamma * J(y_cur) * w_j.
                        jfnk_brusselator_jvp_w(
                            n_blocks, ctrl->alpha, ctrl->A, ctrl->B, eff_gamma, y_cur, wj, q_tmp);
                        jvp_evals += 1u;
                        __syncthreads();

                        if (threadIdx.x == 0) {
                            for (int r_i = 0; r_i <= gmres_m; ++r_i) s_H[r_i][j] = 0.0;
                        }
                        __syncthreads();

                        // Double-reorthogonalized MGS2 Arnoldi.
                        for (int pass = 0; pass < 2; ++pass) {
                            for (int i_b = 0; i_b <= j; ++i_b) {
                                const double *vi = v_basis + static_cast<std::size_t>(i_b) * n;
                                double dp_p = 0.0;
                                for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                                    dp_p += vi[i] * q_tmp[i];
                                }
                                const double h_add = jfnk_block_sum(dp_p, smem);
                                if (threadIdx.x == 0) s_H[i_b][j] += h_add;
                                for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                                    q_tmp[i] -= h_add * vi[i];
                                }
                                __syncthreads();
                            }
                        }

                        double nsq_p = 0.0;
                        int qfin = 1;
                        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                            const double qv = q_tmp[i];
                            if (!isfinite(qv)) qfin = 0;
                            else nsq_p += qv * qv;
                        }
                        int qok = 1;
                        (void)jfnk_block_max_finite(0.0, qfin, smem, iflag, qok);
                        const double h_next = sqrt(jfnk_block_sum(nsq_p, smem));
                        if (!qok || !isfinite(h_next)) {
                            if (use_smw) smw_runtime_fault = true;
                            break;
                        }
                        if (threadIdx.x == 0) s_H[j + 1][j] = h_next;
                        if (h_next > 1.0e-15) {
                            double *vnext = v_basis + static_cast<std::size_t>(j + 1) * n;
                            const double inv_h = 1.0 / h_next;
                            for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                                vnext[i] = q_tmp[i] * inv_h;
                            }
                        }
                        __syncthreads();

                        if (threadIdx.x == 0) {
                            for (int i_b = 0; i_b < j; ++i_b) {
                                const double h0 = s_H[i_b][j];
                                const double h1 = s_H[i_b + 1][j];
                                s_H[i_b][j] = s_cs[i_b] * h0 + s_sn[i_b] * h1;
                                s_H[i_b + 1][j] = -s_sn[i_b] * h0 + s_cs[i_b] * h1;
                            }
                            const double a = s_H[j][j];
                            const double b = s_H[j + 1][j];
                            const double denom = hypot(a, b);
                            if (denom > 0.0 && isfinite(denom)) {
                                s_cs[j] = a / denom;
                                s_sn[j] = b / denom;
                            } else {
                                s_cs[j] = 1.0;
                                s_sn[j] = 0.0;
                            }
                            s_H[j][j] = s_cs[j] * a + s_sn[j] * b;
                            s_H[j + 1][j] = 0.0;
                            const double g0 = s_g[j];
                            s_g[j] = s_cs[j] * g0;
                            s_g[j + 1] = -s_sn[j] * g0;
                        }
                        __syncthreads();

                        k_done = j + 1;
                        lin_res_norm = fabs(s_g[j + 1]);
                        if (lin_res_norm <= lin_tol || h_next <= 1.0e-15) {
                            break;
                        }
                    }

                    if (smw_runtime_fault) break;

                    // Back-solve upper-triangular Hessenberg system R c = g.
                    if (k_done > 0) {
                        if (threadIdx.x == 0) {
                            for (int i_b = k_done - 1; i_b >= 0; --i_b) {
                                double s = s_g[i_b];
                                for (int c_b = i_b + 1; c_b < k_done; ++c_b) {
                                    s -= s_H[i_b][c_b] * s_csol[c_b];
                                }
                                const double diag = s_H[i_b][i_b];
                                s_csol[i_b] = (fabs(diag) > 1.0e-24 && isfinite(diag)) ? (s / diag) : 0.0;
                            }
                        }
                        __syncthreads();
                        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                            double dz = 0.0;
                            for (int j = 0; j < k_done; ++j) {
                                dz += w_basis[static_cast<std::size_t>(j) * n + i] * s_csol[j];
                            }
                            z_vec[i] += dz;
                        }
                        __syncthreads();
                    }
                    if (lin_res_norm <= lin_tol) break;
                }

                if (smw_runtime_fault) {
                    smw_disabled_this_solve = true;
                    active_rank = 0;
                    rollbacks += 1u;
                    smw_fallbacks += 1u;
                    abstains += 1u;
                    retry_without_smw = true;
                    continue;
                }

                // Backtracking line search checking strict decrease of FP64 ||R(y)||_wrms.
                bool ls_ok = false;
                double accepted_lambda = 0.0;
                double t_wrms = r_wrms, t_max = r_max, t_l2 = r_l2;
                double lam = 1.0;
                for (int ls = 0; ls < 4; ++ls) {
                    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                        y_trial[i] = y_cur[i] + lam * z_vec[i];
                    }
                    __syncthreads();
                    jfnk_brusselator_rhs(n_blocks, ctrl->alpha, ctrl->A, ctrl->B, y_trial, f_cur);
                    rhs_evals += 1u;
                    ls_evals += 1u;
                    __syncthreads();

                    int tr_ok = 1;
                    jfnk_compute_res_metrics(
                        n, eff_gamma, ctrl->rtol, ctrl->atol, y_trial, psi, f_cur, res_trial,
                        smem, iflag, t_wrms, t_max, t_l2, tr_ok);
                    if (tr_ok && (t_wrms <= ctrl->newton_tol_wrms || t_wrms < 0.999 * r_wrms)) {
                        ls_ok = true;
                        accepted_lambda = lam;
                        break;
                    }
                    lam *= 0.5;
                }

                if (!ls_ok) {
                    if (smw_used_this_newton) {
                        // Roll back SMW factors and retry this Newton step cleanly with D0^-1.
                        smw_disabled_this_solve = true;
                        active_rank = 0;
                        rollbacks += 1u;
                        smw_fallbacks += 1u;
                        abstains += 1u;
                        retry_without_smw = true;
                        continue;
                    }
                    stagnated = 1;
                    break;
                }

                // Compute s_sec before overwriting y_cur.
                for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                    s_sec[i] = y_trial[i] - y_cur[i];
                }
                __syncthreads();
                    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                        y_cur[i] = y_trial[i];
                        res_cur[i] = res_trial[i];
                    }
                    __syncthreads();
                    // Update BFGS SMW only on the dominant outer Newton correction (niter == 0)
                    // using exact matrix-free secant y_sec = W s (avoids evicting low modes with high-freq noise).
                    const bool do_smw_upd =
                        (allow_smw != 0 && !smw_disabled_this_solve && max_rank >= 2 &&
                         accepted_lambda >= 0.5 && niter == 0);
                    if (do_smw_upd) {
                        jfnk_brusselator_jvp_w(
                            n_blocks, ctrl->alpha, ctrl->A, ctrl->B, eff_gamma, y_cur, s_sec, y_sec);
                        jvp_evals += 1u;
                        __syncthreads();
                    }

                    r_wrms = t_wrms;
                    r_max = t_max;
                    r_l2 = t_l2;

                    if (do_smw_upd) {
                        const bool ok_u = jfnk_try_smw_update(
                            n, max_rank, active_rank, slot_cursor,
                            ctrl->smw_factor_norm_cap, ctrl->smw_min_pivot_tol, ctrl->smw_eta,
                            d0, s_sec, y_sec, u_comm, v_comm, u_cand, v_cand,
                            smem, iflag, s_vt_s, s_C_old, s_C_new, s_C_old_inv, s_C_new_inv,
                            s_vy, s_alpha, s_flag, ctrl);
                        if (ok_u) {
                            updates += 1u;
                        } else {
                            rollbacks += 1u;
                        }
                    }
            } while (retry_without_smw);

            if (stagnated != 0) break;
            if (r_wrms <= ctrl->newton_tol_wrms) {
                converged = 1;
                break;
            }
        }
    }

    if (converged == 0 && status_code == static_cast<int>(MOSAIC_OK)) {
        stagnated = 1;
        status_code = static_cast<int>(MOSAIC_NUMERICAL_FAILURE);
    }

    if (threadIdx.x == 0) {
        ctrl->initial_res_wrms = init_wrms;
        ctrl->final_res_wrms = r_wrms;
        ctrl->max_abs_residual = r_max;
        ctrl->newton_iters = newton_iters;
        ctrl->krylov_iters = krylov_iters;
        ctrl->jvp_evals = jvp_evals;
        ctrl->rhs_evals = rhs_evals;
        ctrl->line_search_evals = ls_evals;
        ctrl->adapter_precond_applies = precond_applies;
        ctrl->adapter_updates = updates;
        ctrl->adapter_rollbacks = rollbacks;
        ctrl->adapter_abstains = abstains;
        ctrl->smw_fallbacks = smw_fallbacks;
        ctrl->active_rank = active_rank;
        ctrl->update_slot_cursor = slot_cursor;
        ctrl->converged = converged;
        ctrl->stagnated = stagnated;
        ctrl->status_code = status_code;
    }
}

struct JfnkWorkspace {
    std::size_t max_dim{0};
    std::size_t max_krylov{0};
    std::size_t max_rank{0};
    cudaStream_t stream{nullptr};

    int active_rank{0};
    int slot_cursor{0};
    std::size_t last_dim{0};
    double last_gamma_ref{0.0};
    double last_cond_proxy{1.0};
    double last_cap_det{1.0};
    double last_cap_min_pivot{1.0};

    DeviceJfnkCtrl *d_ctrl{nullptr};
    double *d_psi{nullptr};
    double *d_y_init{nullptr};
    double *d_d0{nullptr};
    double *d_ext_s{nullptr};
    double *d_ext_y{nullptr};
    double *d_y_cur{nullptr};
    double *d_y_trial{nullptr};
    double *d_f_cur{nullptr};
    double *d_res_cur{nullptr};
    double *d_res_trial{nullptr};
    double *d_s_sec{nullptr};
    double *d_y_sec{nullptr};
    double *d_z_vec{nullptr};
    double *d_w_tmp{nullptr};
    double *d_q_tmp{nullptr};
    double *d_v_basis{nullptr};
    double *d_w_basis{nullptr};
    float *d_u_comm{nullptr};
    float *d_v_comm{nullptr};
    float *d_u_cand{nullptr};
    float *d_v_cand{nullptr};

    DeviceJfnkCtrl *h_ctrl{nullptr};

    ~JfnkWorkspace() noexcept {
        if (stream != nullptr) (void)cudaStreamSynchronize(stream);
        auto free_dev = [](auto *&p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        free_dev(d_ctrl);
        free_dev(d_psi);
        free_dev(d_y_init);
        free_dev(d_d0);
        free_dev(d_ext_s);
        free_dev(d_ext_y);
        free_dev(d_y_cur);
        free_dev(d_y_trial);
        free_dev(d_f_cur);
        free_dev(d_res_cur);
        free_dev(d_res_trial);
        free_dev(d_s_sec);
        free_dev(d_y_sec);
        free_dev(d_z_vec);
        free_dev(d_w_tmp);
        free_dev(d_q_tmp);
        free_dev(d_v_basis);
        free_dev(d_w_basis);
        free_dev(d_u_comm);
        free_dev(d_v_comm);
        free_dev(d_u_cand);
        free_dev(d_v_cand);
        if (h_ctrl != nullptr) {
            (void)cudaFreeHost(h_ctrl);
            h_ctrl = nullptr;
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

}  // namespace

mosaic_status jfnk_workspace_create_impl(
    std::size_t max_dim,
    std::size_t max_krylov,
    std::size_t max_rank,
    mosaic_work_counters *work,
    void **out_handle) noexcept {
    if (out_handle == nullptr) return MOSAIC_INVALID_ARGUMENT;
    *out_handle = nullptr;
    if (max_dim < 2u || max_dim > MOSAIC_JFNK_MAX_DIM || (max_dim & 1u) != 0u ||
        max_krylov < 2u || max_krylov > MOSAIC_JFNK_MAX_KRYLOV ||
        max_rank > MOSAIC_JFNK_MAX_RANK) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const auto t0 = std::chrono::steady_clock::now();
    JfnkWorkspace *ws = new (std::nothrow) JfnkWorkspace();
    if (ws == nullptr) {
        jfnk_add_sync_ns(t0, work);
        return MOSAIC_RESOURCE_EXHAUSTED;
    }
    ws->max_dim = max_dim;
    ws->max_krylov = max_krylov;
    ws->max_rank = (max_rank > 0u) ? max_rank : 1u;

    auto alloc_d = [](auto **ptr, std::size_t count) -> bool {
        return cudaMalloc(reinterpret_cast<void **>(ptr), count * sizeof(**ptr)) == cudaSuccess;
    };
    const bool ok =
        cudaStreamCreateWithFlags(&ws->stream, cudaStreamNonBlocking) == cudaSuccess &&
        cudaHostAlloc(reinterpret_cast<void **>(&ws->h_ctrl), sizeof(DeviceJfnkCtrl), cudaHostAllocDefault) == cudaSuccess &&
        alloc_d(&ws->d_ctrl, 1u) &&
        alloc_d(&ws->d_psi, max_dim) &&
        alloc_d(&ws->d_y_init, max_dim) &&
        alloc_d(&ws->d_d0, max_dim) &&
        alloc_d(&ws->d_ext_s, max_dim) &&
        alloc_d(&ws->d_ext_y, max_dim) &&
        alloc_d(&ws->d_y_cur, max_dim) &&
        alloc_d(&ws->d_y_trial, max_dim) &&
        alloc_d(&ws->d_f_cur, max_dim) &&
        alloc_d(&ws->d_res_cur, max_dim) &&
        alloc_d(&ws->d_res_trial, max_dim) &&
        alloc_d(&ws->d_s_sec, max_dim) &&
        alloc_d(&ws->d_y_sec, max_dim) &&
        alloc_d(&ws->d_z_vec, max_dim) &&
        alloc_d(&ws->d_w_tmp, max_dim) &&
        alloc_d(&ws->d_q_tmp, max_dim) &&
        alloc_d(&ws->d_v_basis, (max_krylov + 1u) * max_dim) &&
        alloc_d(&ws->d_w_basis, max_krylov * max_dim) &&
        alloc_d(&ws->d_u_comm, ws->max_rank * max_dim) &&
        alloc_d(&ws->d_v_comm, ws->max_rank * max_dim) &&
        alloc_d(&ws->d_u_cand, ws->max_rank * max_dim) &&
        alloc_d(&ws->d_v_cand, ws->max_rank * max_dim) &&
        cudaMemsetAsync(ws->d_u_comm, 0, ws->max_rank * max_dim * sizeof(float), ws->stream) == cudaSuccess &&
        cudaMemsetAsync(ws->d_v_comm, 0, ws->max_rank * max_dim * sizeof(float), ws->stream) == cudaSuccess &&
        cudaStreamSynchronize(ws->stream) == cudaSuccess;

    if (!ok) {
        delete ws;
        jfnk_add_sync_ns(t0, work);
        return MOSAIC_RESOURCE_EXHAUSTED;
    }
    *out_handle = ws;
    jfnk_add_sync_ns(t0, work);
    return MOSAIC_OK;
}

void jfnk_workspace_destroy_impl(void *handle, mosaic_work_counters *work) noexcept {
    if (handle == nullptr) return;
    const auto t0 = std::chrono::steady_clock::now();
    delete static_cast<JfnkWorkspace *>(handle);
    jfnk_add_sync_ns(t0, work);
}

mosaic_status jfnk_bdf_solve_host_impl(
    void *handle,
    const mosaic_jfnk_bdf_config *cfg,
    const double *psi_in,
    const double *y_init_in,
    const double *d0_in,
    const double *secant_s_in_opt,
    const double *secant_y_in_opt,
    double *y_out,
    double *f_out_opt,
    mosaic_jfnk_bdf_stats *stats_out,
    mosaic_work_counters *work) noexcept {
    if (stats_out != nullptr) {
        *stats_out = mosaic_jfnk_bdf_stats{};
        stats_out->status = MOSAIC_INVALID_ARGUMENT;
    }
    if (handle == nullptr || cfg == nullptr || psi_in == nullptr || y_init_in == nullptr ||
        d0_in == nullptr || y_out == nullptr || stats_out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    auto *ws = static_cast<JfnkWorkspace *>(handle);
    const std::size_t n = cfg->dim;
    if (cfg->model_id != MOSAIC_JFNK_MODEL_BRUSSELATOR_1D ||
        n < 2u || (n & 1u) != 0u || n > ws->max_dim ||
        cfg->max_newton_iters < 1 || cfg->max_newton_iters > 64 ||
        cfg->gmres_m < 1 || static_cast<std::size_t>(cfg->gmres_m) > ws->max_krylov ||
        cfg->max_gmres_restarts < 0 || cfg->max_gmres_restarts > 8 ||
        cfg->smw_max_rank < 0 || static_cast<std::size_t>(cfg->smw_max_rank) > ws->max_rank ||
        !(cfg->gamma_s > 0.0) || !std::isfinite(cfg->gamma_s) ||
        !(cfg->lambda_scale > 0.0) || cfg->lambda_scale > 1.0 || !std::isfinite(cfg->lambda_scale) ||
        !(cfg->rtol >= 0.0) || !std::isfinite(cfg->rtol) ||
        !(cfg->atol > 0.0) || !std::isfinite(cfg->atol) ||
        !(cfg->newton_tol_wrms > 0.0) || !std::isfinite(cfg->newton_tol_wrms) ||
        !(cfg->gmres_forcing_min > 0.0) || !(cfg->gmres_forcing_max >= cfg->gmres_forcing_min) ||
        !(cfg->alpha > 0.0) || !(cfg->A > 0.0) || !(cfg->B > 0.0)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if ((cfg->flags & MOSAIC_JFNK_FLAG_UPDATE_SMW) != 0u &&
        (secant_s_in_opt == nullptr || secant_y_in_opt == nullptr)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(psi_in[i]) || !std::isfinite(y_init_in[i]) ||
            !std::isfinite(d0_in[i]) || !(d0_in[i] > 0.0)) {
            return MOSAIC_INVALID_ARGUMENT;
        }
    }

    const double eff_gamma = cfg->gamma_s * cfg->lambda_scale;
    const bool reset_req =
        (cfg->flags & MOSAIC_JFNK_FLAG_RESET_SMW) != 0u ||
        ws->last_dim != n ||
        (ws->last_gamma_ref > 0.0 &&
         std::fabs(eff_gamma - ws->last_gamma_ref) > 0.35 * ws->last_gamma_ref);
    if (reset_req) {
        ws->active_rank = 0;
        ws->slot_cursor = 0;
        ws->last_dim = n;
        ws->last_gamma_ref = eff_gamma;
        ws->last_cond_proxy = 1.0;
        ws->last_cap_det = 1.0;
        ws->last_cap_min_pivot = 1.0;
    } else if (ws->last_gamma_ref <= 0.0) {
        ws->last_gamma_ref = eff_gamma;
    }

    const bool allow_smw =
        cfg->precond_kind == MOSAIC_JFNK_PRECOND_SMW_RANKR &&
        (cfg->flags & MOSAIC_JFNK_FLAG_ALLOW_SMW) != 0u &&
        cfg->smw_max_rank > 0;
    const bool has_ext_secant =
        allow_smw &&
        (cfg->flags & MOSAIC_JFNK_FLAG_UPDATE_SMW) != 0u &&
        secant_s_in_opt != nullptr && secant_y_in_opt != nullptr;

    DeviceJfnkCtrl ctrl{};
    ctrl.gamma_s = cfg->gamma_s;
    ctrl.lambda_scale = cfg->lambda_scale;
    ctrl.eff_gamma = eff_gamma;
    ctrl.rtol = cfg->rtol;
    ctrl.atol = cfg->atol;
    ctrl.newton_tol_wrms = cfg->newton_tol_wrms;
    ctrl.gmres_forcing_min = cfg->gmres_forcing_min;
    ctrl.gmres_forcing_max = cfg->gmres_forcing_max;
    ctrl.smw_eta = (cfg->smw_eta > 0.0 && cfg->smw_eta <= 1.0) ? cfg->smw_eta : 0.85;
    ctrl.smw_factor_norm_cap = (cfg->smw_factor_norm_cap > 0.0) ? cfg->smw_factor_norm_cap : 256.0;
    ctrl.smw_min_pivot_tol = (cfg->smw_min_pivot_tol > 0.0 && cfg->smw_min_pivot_tol < 1.0)
                                 ? cfg->smw_min_pivot_tol
                                 : 1.0e-3;
    ctrl.alpha = cfg->alpha;
    ctrl.A = cfg->A;
    ctrl.B = cfg->B;
    ctrl.last_cond_proxy = ws->last_cond_proxy;
    ctrl.last_cap_det = ws->last_cap_det;
    ctrl.last_cap_min_pivot = ws->last_cap_min_pivot;
    ctrl.dim = static_cast<int32_t>(n);
    ctrl.max_newton_iters = cfg->max_newton_iters;
    ctrl.gmres_m = cfg->gmres_m;
    ctrl.max_gmres_restarts = cfg->max_gmres_restarts;
    ctrl.max_rank = allow_smw ? cfg->smw_max_rank : 0;
    ctrl.active_rank = allow_smw ? ws->active_rank : 0;
    ctrl.allow_smw = allow_smw ? 1 : 0;
    ctrl.has_ext_secant = has_ext_secant ? 1 : 0;
    ctrl.update_slot_cursor = ws->slot_cursor;
    ctrl.status_code = static_cast<int32_t>(MOSAIC_OK);

    const std::size_t vec_bytes = n * sizeof(double);
    std::uint64_t h2d_bytes = static_cast<std::uint64_t>(sizeof(ctrl) + 3u * vec_bytes);
    cudaError_t rc = cudaMemcpyAsync(ws->d_ctrl, &ctrl, sizeof(ctrl), cudaMemcpyHostToDevice, ws->stream);
    if (rc == cudaSuccess) rc = cudaMemcpyAsync(ws->d_psi, psi_in, vec_bytes, cudaMemcpyHostToDevice, ws->stream);
    if (rc == cudaSuccess) rc = cudaMemcpyAsync(ws->d_y_init, y_init_in, vec_bytes, cudaMemcpyHostToDevice, ws->stream);
    if (rc == cudaSuccess) rc = cudaMemcpyAsync(ws->d_d0, d0_in, vec_bytes, cudaMemcpyHostToDevice, ws->stream);
    if (rc == cudaSuccess && has_ext_secant) {
        rc = cudaMemcpyAsync(ws->d_ext_s, secant_s_in_opt, vec_bytes, cudaMemcpyHostToDevice, ws->stream);
        if (rc == cudaSuccess) {
            rc = cudaMemcpyAsync(ws->d_ext_y, secant_y_in_opt, vec_bytes, cudaMemcpyHostToDevice, ws->stream);
        }
        h2d_bytes += static_cast<std::uint64_t>(2u * vec_bytes);
    }
    if (rc != cudaSuccess) {
        (void)cudaStreamSynchronize(ws->stream);
        stats_out->status = MOSAIC_INTERNAL_ERROR;
        return MOSAIC_INTERNAL_ERROR;
    }

    jfnk_bdf_brusselator_kernel<<<1, kJfnkBlockSize, 0, ws->stream>>>(
        ws->d_ctrl, ws->d_psi, ws->d_y_init, ws->d_d0, ws->d_ext_s, ws->d_ext_y,
        ws->d_y_cur, ws->d_y_trial, ws->d_f_cur, ws->d_res_cur, ws->d_res_trial,
        ws->d_s_sec, ws->d_y_sec, ws->d_z_vec, ws->d_w_tmp, ws->d_q_tmp,
        ws->d_v_basis, ws->d_w_basis, ws->d_u_comm, ws->d_v_comm, ws->d_u_cand, ws->d_v_cand);
    rc = cudaGetLastError();
    std::uint64_t d2h_bytes = static_cast<std::uint64_t>(sizeof(ctrl) + vec_bytes);
    if (rc == cudaSuccess) rc = cudaMemcpyAsync(ws->h_ctrl, ws->d_ctrl, sizeof(DeviceJfnkCtrl), cudaMemcpyDeviceToHost, ws->stream);
    if (rc == cudaSuccess) rc = cudaMemcpyAsync(y_out, ws->d_y_cur, vec_bytes, cudaMemcpyDeviceToHost, ws->stream);
    if (rc == cudaSuccess && f_out_opt != nullptr) {
        rc = cudaMemcpyAsync(f_out_opt, ws->d_f_cur, vec_bytes, cudaMemcpyDeviceToHost, ws->stream);
        d2h_bytes += static_cast<std::uint64_t>(vec_bytes);
    }

    const auto sync_t0 = std::chrono::steady_clock::now();
    if (rc == cudaSuccess) {
        rc = cudaStreamSynchronize(ws->stream);
    } else {
        (void)cudaStreamSynchronize(ws->stream);
    }
    if (work != nullptr) {
        work->cuda_h2d_bytes += h2d_bytes;
        work->cuda_d2h_bytes += d2h_bytes;
        work->cuda_kernel_launches += 1u;
        jfnk_add_sync_ns(sync_t0, work);
    }
    if (rc != cudaSuccess) {
        stats_out->status = MOSAIC_INTERNAL_ERROR;
        return MOSAIC_INTERNAL_ERROR;
    }

    const DeviceJfnkCtrl &hc = *ws->h_ctrl;
    if (allow_smw) {
        ws->active_rank = hc.active_rank;
        ws->slot_cursor = hc.update_slot_cursor;
        ws->last_cond_proxy = hc.last_cond_proxy;
        ws->last_cap_det = hc.last_cap_det;
        ws->last_cap_min_pivot = hc.last_cap_min_pivot;
    }

    stats_out->initial_res_wrms = hc.initial_res_wrms;
    stats_out->final_res_wrms = hc.final_res_wrms;
    stats_out->max_abs_residual = hc.max_abs_residual;
    stats_out->last_cond_proxy = hc.last_cond_proxy;
    stats_out->last_cap_det = hc.last_cap_det;
    stats_out->last_cap_min_pivot = hc.last_cap_min_pivot;
    stats_out->newton_iters = hc.newton_iters;
    stats_out->krylov_iters = hc.krylov_iters;
    stats_out->jvp_evals = hc.jvp_evals;
    stats_out->rhs_evals = hc.rhs_evals;
    stats_out->line_search_evals = hc.line_search_evals;
    stats_out->adapter_precond_applies = hc.adapter_precond_applies;
    stats_out->adapter_updates = hc.adapter_updates;
    stats_out->adapter_rollbacks = hc.adapter_rollbacks;
    stats_out->adapter_abstains = hc.adapter_abstains;
    stats_out->smw_fallbacks = hc.smw_fallbacks;
    stats_out->smw_active_rank = static_cast<uint64_t>(hc.active_rank);
    stats_out->converged = hc.converged;
    stats_out->stagnated = hc.stagnated;
    stats_out->status = static_cast<mosaic_status>(hc.status_code);

    if (work != nullptr) {
        work->rhs_evals += hc.rhs_evals;
        work->jvp_evals += hc.jvp_evals;
        work->krylov_iterations += hc.krylov_iters;
        work->newton_iterations += hc.newton_iters;
        work->online_update_accepted += hc.adapter_updates;
        work->online_update_rolled_back += hc.adapter_rollbacks;
        work->fallbacks += hc.smw_fallbacks;
    }
    return stats_out->status;
}

}  // namespace mosaic_ode::gpu
