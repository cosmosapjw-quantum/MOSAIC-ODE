#include "vector_workspace_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace mosaic_ode::gpu {
namespace {

bool vec_cuda_graph_env_disabled() noexcept {
    const char *v = std::getenv("MOSAIC_DISABLE_CUDA_GRAPH");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

constexpr double kEpsF32 = 5.9604644775390625e-8;  // 2^-24

bool host_all_finite_d(const double *p, std::size_t n) noexcept {
    if (p == nullptr) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

bool host_all_pos_finite_d(const double *p, std::size_t n) noexcept {
    if (p == nullptr) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(p[i] > 0.0) || !std::isfinite(p[i])) return false;
    }
    return true;
}

bool host_all_nonneg_finite_d(const double *p, std::size_t n) noexcept {
    if (p == nullptr) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(p[i] >= 0.0) || !std::isfinite(p[i])) return false;
    }
    return true;
}

bool validate_adapter_cfg(const mosaic_adapter_config &cfg, std::size_t max_dim) noexcept {
    if (cfg.dim < 2 || static_cast<std::size_t>(cfg.dim) > max_dim) return false;
    if (cfg.max_rank < 1 || cfg.max_rank > static_cast<int32_t>(MOSAIC_VECTOR_MAX_RANK)) {
        return false;
    }
    if (cfg.model_id != MOSAIC_ADAPTER_MODEL_DIAG_STIFF &&
        cfg.model_id != MOSAIC_ADAPTER_MODEL_BRUSSELATOR_1D) {
        return false;
    }
    if (cfg.model_id == MOSAIC_ADAPTER_MODEL_BRUSSELATOR_1D &&
        ((cfg.dim % 2) != 0 || !std::isfinite(cfg.bparams.alpha) || cfg.bparams.alpha <= 0.0 ||
         !std::isfinite(cfg.bparams.A) || cfg.bparams.A <= 0.0 ||
         !std::isfinite(cfg.bparams.B) || cfg.bparams.B <= 0.0)) {
        return false;
    }
    return std::isfinite(cfg.factor_norm_cap) && cfg.factor_norm_cap > 0.0 &&
           std::isfinite(cfg.min_pivot_tol) && cfg.min_pivot_tol > 0.0 && cfg.min_pivot_tol < 1.0 &&
           std::isfinite(cfg.h) && cfg.h > 0.0 &&
           std::isfinite(cfg.tol) && cfg.tol > 0.0;
}

// Invert tiny r x r (r <= 4) matrix in FP64 with partial pivoting.
// Outputs det(C), min_pivot, and kappa_F(C) = ||C||_F * ||C^-1||_F.
__device__ bool smw_invert_cap(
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

// Single cooperative block (256 threads) on learn_stream:
// Build FP32 candidate factors (U_cand, V_cand) from accepted FP64 secant pair (s, y_sec),
// then verify in FP64: factor norm caps, curvature positivity s^T y_sec > 0,
// capacitance C = I + V^T D0^-1 U conditioning/determinant/pivot, and secant residual improvement!
__global__ void vec_adapter_update_guard_kernel(
    int n,
    int max_rank,
    int cur_active_rank,
    int slot,
    double factor_norm_cap,
    double min_pivot_tol,
    float eta,
    const double *__restrict__ d0,
    const double *__restrict__ s_fp64,
    const double *__restrict__ ysec_fp64,
    const float *__restrict__ u_comm,
    const float *__restrict__ v_comm,
    float *__restrict__ u_cand,
    float *__restrict__ v_cand,
    DeviceAdapterCtrl *__restrict__ ctrl) {
    __shared__ double smem[8];
    __shared__ int iflag[8];
    __shared__ double s_vt_s[4];
    __shared__ double s_C_old[4][4];
    __shared__ double s_C_new[4][4];
    __shared__ double s_C_old_inv[4][4];
    __shared__ double s_C_new_inv[4][4];
    __shared__ double s_v_dinv_y[4];
    __shared__ double s_alpha[4];
    __shared__ int s_ok;

    if (threadIdx.x == 0) {
        ctrl->guard_ok = 0;
        ctrl->cap_det = 0.0;
        ctrl->cap_min_pivot = 0.0;
        ctrl->cond_proxy = __longlong_as_double(0x7ff0000000000000LL);
        s_ok = 1;
    }
    __syncthreads();

    // 1. Copy committed factors to candidate buffers and compute ||s||^2, s^T y_sec, finiteness.
    const int tot_f = n * max_rank;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot_f; idx += blockDim.x) {
        u_cand[idx] = u_comm[idx];
        v_cand[idx] = v_comm[idx];
    }
    double ssq_part = 0.0;
    double sy_part = 0.0;
    double ysq_part = 0.0;
    int fin = isfinite(static_cast<double>(eta)) && (eta > 0.0f) && (eta <= 1.0f) ? 1 : 0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        const double si = s_fp64[i];
        const double yi = ysec_fp64[i];
        const double di = d0[i];
        if (!isfinite(si) || !isfinite(yi) || !isfinite(di) || !(di > 0.0)) {
            fin = 0;
        } else {
            ssq_part += si * si;
            sy_part += si * yi;
            ysq_part += yi * yi;
        }
    }
    (void)vec_block_max_finite(0.0, fin, smem, iflag);
    if (iflag[0] == 0) return;

    const double s_norm2 = vec_block_sum(ssq_part, smem);
    const double sy = vec_block_sum(sy_part, smem);
    const double y_norm2 = vec_block_sum(ysq_part, smem);
    const double s_norm = sqrt(s_norm2);
    // Guard against zero secant vector, non-finite norm, or sign-flipped non-positive curvature.
    if (!isfinite(s_norm) || s_norm <= 1.0e-12 || !isfinite(sy) || !(sy > 0.0) ||
        !isfinite(y_norm2)) {
        return;
    }

    // 2. Compute v_j^T s for existing active columns (excluding `slot` when replacing).
    for (int j = 0; j < cur_active_rank; ++j) {
        const float *vj = v_comm + static_cast<std::size_t>(j) * n;
        double part = 0.0;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            part += static_cast<double>(vj[i]) * s_fp64[i];
        }
        const double dp = vec_block_sum(part, smem);
        if (threadIdx.x == 0) s_vt_s[j] = dp;
        __syncthreads();
    }

    // 3. Build rank-1 Broyden update in FP32 (slot = cur_active_rank if growing, else circular slot).
    const int new_rank = (cur_active_rank < max_rank) ? (cur_active_rank + 1) : max_rank;
    const double eta_d = static_cast<double>(eta);
    const double inv_sn = 1.0 / s_norm;
    float *u_slot = u_cand + static_cast<std::size_t>(slot) * n;
    float *v_slot = v_cand + static_cast<std::size_t>(slot) * n;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        const double si = s_fp64[i];
        double ms = d0[i] * si;
        for (int j = 0; j < cur_active_rank; ++j) {
            if (j == slot && cur_active_rank == max_rank) continue;
            ms += static_cast<double>(u_comm[static_cast<std::size_t>(j) * n + i]) * s_vt_s[j];
        }
        const double un = eta_d * (ysec_fp64[i] - ms) * inv_sn;
        const double vn = si * inv_sn;
        u_slot[i] = static_cast<float>(un);
        v_slot[i] = static_cast<float>(vn);
    }
    __syncthreads();

    // 4. Verify all candidate factor entries are finite and column norms <= factor_norm_cap.
    int fac_ok = 1;
    for (int j = 0; j < new_rank; ++j) {
        const float *uj = u_cand + static_cast<std::size_t>(j) * n;
        const float *vj = v_cand + static_cast<std::size_t>(j) * n;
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
        const double un2 = vec_block_sum(u2, smem);
        const double vn2 = vec_block_sum(v2, smem);
        if (!isfinite(un2) || !isfinite(vn2) ||
            sqrt(un2) > factor_norm_cap || sqrt(vn2) > factor_norm_cap) {
            fac_ok = 0;
        }
    }
    (void)vec_block_max_finite(0.0, fac_ok, smem, iflag);
    if (iflag[0] == 0) return;

    // 5. Form C_old and C_new = I + V^T D0^-1 U strictly in FP64 (reading FP32-rounded factors!).
    double vu_frob2 = 0.0;
    for (int p = 0; p < new_rank; ++p) {
        const float *vp = v_cand + static_cast<std::size_t>(p) * n;
        for (int q = 0; q < new_rank; ++q) {
            const float *uq = u_cand + static_cast<std::size_t>(q) * n;
            double part = 0.0;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                part += (static_cast<double>(vp[i]) * static_cast<double>(uq[i])) / d0[i];
            }
            const double dot = vec_block_sum(part, smem);
            if (threadIdx.x == 0) {
                s_C_new[p][q] = ((p == q) ? 1.0 : 0.0) + dot;
                vu_frob2 += dot * dot;
            }
            __syncthreads();
        }
    }
    for (int p = 0; p < cur_active_rank; ++p) {
        const float *vp = v_comm + static_cast<std::size_t>(p) * n;
        for (int q = 0; q < cur_active_rank; ++q) {
            const float *uq = u_comm + static_cast<std::size_t>(q) * n;
            double part = 0.0;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                part += (static_cast<double>(vp[i]) * static_cast<double>(uq[i])) / d0[i];
            }
            const double dot = vec_block_sum(part, smem);
            if (threadIdx.x == 0) {
                s_C_old[p][q] = ((p == q) ? 1.0 : 0.0) + dot;
            }
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        double det = 0.0, min_piv = 0.0, frob_c = 0.0, kappa_f = 0.0;
        const bool inv_ok = smw_invert_cap(new_rank, s_C_new, s_C_new_inv, det, min_piv, frob_c, kappa_f);
        ctrl->cap_det = det;
        ctrl->cap_min_pivot = min_piv;
        ctrl->cond_proxy = kappa_f;
        const double vu_frob = sqrt(vu_frob2);
        const double min_det = pow(min_pivot_tol, static_cast<double>(new_rank));
        const double fp32_amp = kappa_f * (1.0 + vu_frob) * kEpsF32;
        if (!inv_ok ||
            min_piv < min_pivot_tol * fmax(1.0, frob_c) ||
            fabs(det) < min_det ||
            kappa_f > (1.0 / min_pivot_tol) ||
            !isfinite(fp32_amp) || fp32_amp > 1.0e-2) {
            s_ok = 0;
        }
        if (s_ok && cur_active_rank > 0) {
            double od = 0.0, op = 0.0, of = 0.0, ok = 0.0;
            if (!smw_invert_cap(cur_active_rank, s_C_old, s_C_old_inv, od, op, of, ok)) {
                s_ok = 0;
            }
        }
    }
    __syncthreads();
    if (!s_ok) return;

    // 6. Verify FP64 preconditioned secant residual r(M) = ||M^-1 y_sec - s||_2 improves!
    // Compute r_old:
    for (int p = 0; p < cur_active_rank; ++p) {
        const float *vp = v_comm + static_cast<std::size_t>(p) * n;
        double part = 0.0;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            part += (static_cast<double>(vp[i]) * ysec_fp64[i]) / d0[i];
        }
        const double dp = vec_block_sum(part, smem);
        if (threadIdx.x == 0) s_v_dinv_y[p] = dp;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int p = 0; p < cur_active_rank; ++p) {
            double a = 0.0;
            for (int q = 0; q < cur_active_rank; ++q) a += s_C_old_inv[p][q] * s_v_dinv_y[q];
            s_alpha[p] = a;
        }
    }
    __syncthreads();
    double r_old_part = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        double u_a = 0.0;
        for (int p = 0; p < cur_active_rank; ++p) {
            u_a += static_cast<double>(u_comm[static_cast<std::size_t>(p) * n + i]) * s_alpha[p];
        }
        const double x_old = (ysec_fp64[i] - u_a) / d0[i];
        const double diff = x_old - s_fp64[i];
        r_old_part += diff * diff;
    }
    const double r_old = sqrt(vec_block_sum(r_old_part, smem));

    // Compute r_new:
    for (int p = 0; p < new_rank; ++p) {
        const float *vp = v_cand + static_cast<std::size_t>(p) * n;
        double part = 0.0;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            part += (static_cast<double>(vp[i]) * ysec_fp64[i]) / d0[i];
        }
        const double dp = vec_block_sum(part, smem);
        if (threadIdx.x == 0) s_v_dinv_y[p] = dp;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int p = 0; p < new_rank; ++p) {
            double a = 0.0;
            for (int q = 0; q < new_rank; ++q) a += s_C_new_inv[p][q] * s_v_dinv_y[q];
            s_alpha[p] = a;
        }
    }
    __syncthreads();
    double r_new_part = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        double u_a = 0.0;
        for (int p = 0; p < new_rank; ++p) {
            u_a += static_cast<double>(u_cand[static_cast<std::size_t>(p) * n + i]) * s_alpha[p];
        }
        const double x_new = (ysec_fp64[i] - u_a) / d0[i];
        const double diff = x_new - s_fp64[i];
        r_new_part += diff * diff;
    }
    const double r_new = sqrt(vec_block_sum(r_new_part, smem));

    if (threadIdx.x == 0) {
        ctrl->r_old = r_old;
        ctrl->r_new = r_new;
        const double tie_tol = 1.0e-14 * s_norm;
        if (isfinite(r_old) && isfinite(r_new) && (r_new < r_old || r_new <= tie_tol)) {
            ctrl->guard_ok = 1;
            ctrl->active_rank = new_rank;
        }
    }
}

// Single cooperative block (256 threads) on compute_stream:
// 1. Compute FP32 SMW-preconditioned proposal (or accept adversarial override_opt).
// 2. ALWAYS compute exact FP64 original discrete residual r(y_new) and certify acceptance.
__global__ void vec_adapter_propose_certify_kernel(
    int n,
    int active_rank,
    int model_id,
    int has_override,
    double factor_norm_cap,
    double min_pivot_tol,
    double h,
    double tol,
    double alpha,
    double A,
    double B,
    const double *__restrict__ d0,
    const float *__restrict__ u_comm,
    const float *__restrict__ v_comm,
    const double *__restrict__ y_prev,
    const double *__restrict__ k_diag,
    const double *__restrict__ override_prop,
    float *__restrict__ rhs32,
    float *__restrict__ prop32,
    double *__restrict__ y_new_out,
    double *__restrict__ r_out,
    DeviceAdapterCtrl *__restrict__ ctrl) {
    __shared__ double smem[8];
    __shared__ int iflag[8];
    __shared__ double s_C[4][4];
    __shared__ double s_C_inv[4][4];
    __shared__ double s_vy[4];
    __shared__ double s_alpha[4];
    __shared__ int s_use_smw;
    __shared__ int s_abstain;

    if (threadIdx.x == 0) {
        s_use_smw = (active_rank > 0) ? 1 : 0;
        s_abstain = 0;
        ctrl->accepted = 0;
        ctrl->wrms_res = __longlong_as_double(0x7ff8000000000000LL);
        ctrl->max_res = __longlong_as_double(0x7ff8000000000000LL);
    }
    __syncthreads();

    if (has_override) {
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            y_new_out[i] = y_prev[i] + override_prop[i];
        }
    } else {
        // Compute RHS r0 = h * f(y_prev) in FP64 -> cast to FP32 strictly for proposal.
        if (model_id == MOSAIC_ADAPTER_MODEL_DIAG_STIFF) {
            for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                rhs32[i] = static_cast<float>(-h * k_diag[i] * y_prev[i]);
            }
        } else {
            const int n_blocks = n / 2;
            for (int cell = static_cast<int>(threadIdx.x); cell < n_blocks; cell += blockDim.x) {
                double fu = 0.0, fv = 0.0;
                vec_brusselator_cell(cell, n_blocks, y_prev, alpha, A, B, fu, fv);
                rhs32[2 * cell] = static_cast<float>(h * fu);
                rhs32[2 * cell + 1] = static_cast<float>(h * fv);
            }
        }
        __syncthreads();

        // Guard live FP32 factors before applying SMW (catches adversarial raw corruption!).
        if (active_rank > 0) {
            int fac_ok = 1;
            for (int j = 0; j < active_rank; ++j) {
                const float *uj = u_comm + static_cast<std::size_t>(j) * n;
                const float *vj = v_comm + static_cast<std::size_t>(j) * n;
                double u2 = 0.0, v2 = 0.0;
                for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                    const double uf = static_cast<double>(uj[i]);
                    const double vf = static_cast<double>(vj[i]);
                    if (!isfinite(uf) || !isfinite(vf)) fac_ok = 0;
                    else { u2 += uf * uf; v2 += vf * vf; }
                }
                const double un2 = vec_block_sum(u2, smem);
                const double vn2 = vec_block_sum(v2, smem);
                if (!isfinite(un2) || !isfinite(vn2) ||
                    sqrt(un2) > factor_norm_cap || sqrt(vn2) > factor_norm_cap) {
                    fac_ok = 0;
                }
            }
            (void)vec_block_max_finite(0.0, fac_ok, smem, iflag);
            if (iflag[0] == 0) {
                if (threadIdx.x == 0) { s_use_smw = 0; s_abstain = 1; }
            }
        }
        __syncthreads();

        if (s_use_smw) {
            double vu_frob2 = 0.0;
            for (int p = 0; p < active_rank; ++p) {
                const float *vp = v_comm + static_cast<std::size_t>(p) * n;
                for (int q = 0; q < active_rank; ++q) {
                    const float *uq = u_comm + static_cast<std::size_t>(q) * n;
                    double part = 0.0;
                    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                        part += (static_cast<double>(vp[i]) * static_cast<double>(uq[i])) / d0[i];
                    }
                    const double dp = vec_block_sum(part, smem);
                    if (threadIdx.x == 0) {
                        s_C[p][q] = ((p == q) ? 1.0 : 0.0) + dp;
                        vu_frob2 += dp * dp;
                    }
                    __syncthreads();
                }
            }
            if (threadIdx.x == 0) {
                double det = 0.0, min_piv = 0.0, frob_c = 0.0, kappa_f = 0.0;
                const bool inv_ok = smw_invert_cap(active_rank, s_C, s_C_inv, det, min_piv, frob_c, kappa_f);
                const double min_det = pow(min_pivot_tol, static_cast<double>(active_rank));
                const double fp32_amp = kappa_f * (1.0 + sqrt(vu_frob2)) * kEpsF32;
                if (!inv_ok || min_piv < min_pivot_tol * fmax(1.0, frob_c) ||
                    fabs(det) < min_det || kappa_f > (1.0 / min_pivot_tol) ||
                    !isfinite(fp32_amp) || fp32_amp > 1.0e-2) {
                    s_use_smw = 0;
                    s_abstain = 1;
                }
            }
            __syncthreads();
        }

        if (s_use_smw) {
            for (int p = 0; p < active_rank; ++p) {
                const float *vp = v_comm + static_cast<std::size_t>(p) * n;
                double part = 0.0;
                for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                    part += (static_cast<double>(vp[i]) * static_cast<double>(rhs32[i])) / d0[i];
                }
                const double dp = vec_block_sum(part, smem);
                if (threadIdx.x == 0) s_vy[p] = dp;
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                for (int p = 0; p < active_rank; ++p) {
                    double a = 0.0;
                    for (int q = 0; q < active_rank; ++q) a += s_C_inv[p][q] * s_vy[q];
                    s_alpha[p] = a;
                }
            }
            __syncthreads();
        }

        // Compute FP32 SMW proposal (or safe base D0^-1 fallback on abstain) -> y_new in FP64.
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            const float d0_f = static_cast<float>(d0[i]);
            float ua_f = 0.0f;
            if (s_use_smw) {
                for (int p = 0; p < active_rank; ++p) {
                    ua_f += u_comm[static_cast<std::size_t>(p) * n + i] * static_cast<float>(s_alpha[p]);
                }
            }
            const float delta_f = (rhs32[i] - ua_f) / d0_f;
            prop32[i] = delta_f;
            y_new_out[i] = y_prev[i] + static_cast<double>(delta_f);
        }
    }
    __syncthreads();

    // ALWAYS evaluate exact FP64 original discrete residual r(y_new)!
    double sum_sq = 0.0;
    double local_max = 0.0;
    int all_fin = 1;
    if (model_id == MOSAIC_ADAPTER_MODEL_DIAG_STIFF) {
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            const double yn = y_new_out[i];
            const double yp = y_prev[i];
            const double ki = k_diag[i];
            const double ri = (yn - yp) + h * ki * yn;
            r_out[i] = ri;
            if (!isfinite(yn) || !isfinite(ri) || !isfinite(ki) || ki < 0.0) {
                all_fin = 0;
            } else {
                const double ar = fabs(ri);
                local_max = fmax(local_max, ar);
                sum_sq += ri * ri;
            }
        }
    } else {
        const int n_blocks = n / 2;
        for (int cell = static_cast<int>(threadIdx.x); cell < n_blocks; cell += blockDim.x) {
            double fu = 0.0, fv = 0.0;
            vec_brusselator_cell(cell, n_blocks, y_new_out, alpha, A, B, fu, fv);
            const int iu = 2 * cell;
            const int iv = 2 * cell + 1;
            const double ru = (y_new_out[iu] - y_prev[iu]) - h * fu;
            const double rv = (y_new_out[iv] - y_prev[iv]) - h * fv;
            r_out[iu] = ru;
            r_out[iv] = rv;
            if (!isfinite(y_new_out[iu]) || !isfinite(y_new_out[iv]) ||
                !isfinite(ru) || !isfinite(rv)) {
                all_fin = 0;
            } else {
                local_max = fmax(local_max, fmax(fabs(ru), fabs(rv)));
                sum_sq += ru * ru + rv * rv;
            }
        }
    }

    const double max_r = vec_block_max_finite(local_max, all_fin, smem, iflag);
    const int fin_ok = iflag[0];
    const double total_sq = vec_block_sum(sum_sq, smem);
    if (threadIdx.x == 0) {
        ctrl->guard_ok = s_abstain ? 0 : 1;
        if (fin_ok && isfinite(max_r) && isfinite(total_sq)) {
            const double wrms = sqrt(total_sq / static_cast<double>(n));
            ctrl->wrms_res = wrms;
            ctrl->max_res = max_r;
            ctrl->accepted = (max_r <= tol && wrms <= tol) ? 1 : 0;
        } else {
            ctrl->accepted = 0;
        }
    }
}

// =============================================================================
// Device kernel: Vector CUDA Graph Epoch (exact FP64 componentwise gate!)
// =============================================================================

#if CUDART_VERSION >= 12040
using VecEpochHandle = cudaGraphConditionalHandle;
#else
using VecEpochHandle = unsigned long long;
#endif

__global__ void vec_epoch_step_kernel(
    DeviceEpochCtrl *__restrict__ ctrl,
    double *__restrict__ y,
    const double *__restrict__ k_diag,
    double *__restrict__ full_buf,
    double *__restrict__ mid_buf,
    double *__restrict__ end_buf,
    VecEpochHandle handle,
    int use_graph) {
    __shared__ double smem[8];
    __shared__ int iflag[8];
    __shared__ int s_run;
    __shared__ int s_accept;
    __shared__ int s_n;
    __shared__ double s_h;
    __shared__ double s_t;
    __shared__ double s_atol;
    __shared__ unsigned int s_attempts;
    __shared__ unsigned int s_limit;

    if (threadIdx.x == 0) {
        s_attempts = ctrl->attempts;
        s_limit = ctrl->limit;
        s_n = ctrl->dim;
        s_h = ctrl->h;
        s_t = ctrl->t;
        s_atol = ctrl->atol;
        s_run = (s_attempts < s_limit) ? 1 : 0;
    }
    __syncthreads();

    if (s_run) {
        const int header_ok = (s_h > 0.0 && isfinite(s_h) && isfinite(s_atol) && s_atol > 0.0 &&
                               isfinite(s_t + s_h) && (s_t + s_h) > s_t)
                                  ? 1
                                  : 0;
        int all_fin = 1;
        double local_max = 0.0;
        for (int i = static_cast<int>(threadIdx.x); i < s_n; i += blockDim.x) {
            const double yi = y[i];
            const double ki = k_diag[i];
            const double z = s_h * ki;
            const double full = yi / (1.0 + z);
            const double mid = yi / (1.0 + 0.5 * z);
            const double end = mid / (1.0 + 0.5 * z);
            const double r1 = (mid - yi) + 0.5 * z * mid;
            const double r2 = (end - mid) + 0.5 * z * end;
            full_buf[i] = full;
            mid_buf[i] = mid;
            end_buf[i] = end;
            if (!(ki >= 0.0) || !isfinite(ki) || !isfinite(full) || !isfinite(mid) ||
                !isfinite(end) || !isfinite(r1) || !isfinite(r2)) {
                all_fin = 0;
            } else {
                const double e_err = fabs(full - end);
                const double e_r1 = fabs(r1);
                const double e_r2 = fabs(r2);
                const double em = fmax(e_err, fmax(e_r1, e_r2));
                local_max = fmax(local_max, em);
            }
        }
        const double max_r = vec_block_max_finite(local_max, all_fin, smem, iflag);
        if (threadIdx.x == 0) {
            s_accept = (header_ok != 0 && iflag[0] != 0 && isfinite(max_r) && max_r <= s_atol) ? 1 : 0;
            if (s_accept) {
                ctrl->max_residual =
                    (ctrl->accepted == 0u) ? max_r : fmax(ctrl->max_residual, max_r);
                ctrl->t = s_t + s_h;
                ctrl->accepted += 1u;
                ctrl->mask |= (1u << s_attempts);
            } else {
                if (ctrl->accepted == 0u) {
                    ctrl->max_residual = max_r;
                }
                ctrl->h = s_h * 0.5;
            }
            ctrl->attempts = s_attempts + 1u;
        }
        __syncthreads();

        if (s_accept) {
            for (int i = static_cast<int>(threadIdx.x); i < s_n; i += blockDim.x) {
                y[i] = end_buf[i];
            }
        }
        __syncthreads();
    }

#if CUDART_VERSION >= 12040
    if (use_graph != 0 && threadIdx.x == 0) {
        cudaGraphSetConditional(handle, (ctrl->attempts < ctrl->limit) ? 1u : 0u);
    }
#else
    (void)handle;
    (void)use_graph;
#endif
}

}  // namespace

// =============================================================================
// Graph build/destroy helpers invoked by VectorDeviceWorkspace
// =============================================================================

bool vec_epoch_build_graph(VectorDeviceWorkspace::Impl &im) noexcept {
    if (vec_cuda_graph_env_disabled()) return false;
#if CUDART_VERSION >= 12040
    cudaGraph_t graph{};
    if (cudaGraphCreate(&graph, 0) != cudaSuccess) return false;

    cudaGraphConditionalHandle cond_h{};
    bool ok = false;
    if (cudaGraphConditionalHandleCreate(&cond_h, graph, 1, cudaGraphCondAssignDefault) ==
        cudaSuccess) {
        cudaGraphNode_t loop_node{};
        cudaGraphNode_t step_node{};
        cudaGraphNodeParams cp{};
        cp.type = cudaGraphNodeTypeConditional;
        cp.conditional.type = cudaGraphCondTypeWhile;
        cp.conditional.size = 1;
        cp.conditional.handle = cond_h;

        int use_graph = 1;
        void *args[] = {
            &im.d_ep_ctrl, &im.d_ep_y, &im.d_ep_k, &im.d_ep_full,
            &im.d_ep_mid, &im.d_ep_end, &cond_h, &use_graph};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void *>(vec_epoch_step_kernel);
        kp.gridDim = dim3(1u);
        kp.blockDim = dim3(kVecBlockSize);
        kp.sharedMemBytes = 0;
        kp.kernelParams = args;
        kp.extra = nullptr;

        if (cudaGraphAddNode(&loop_node, graph, nullptr, nullptr, 0, &cp) == cudaSuccess &&
            cudaGraphAddKernelNode(&step_node, cp.conditional.phGraph_out[0], nullptr, 0, &kp) ==
                cudaSuccess &&
            cudaGraphInstantiate(&im.epoch_exec, graph, 0) == cudaSuccess) {
            ok = true;
        } else {
            im.epoch_exec = nullptr;
        }
    }
    (void)cudaGraphDestroy(graph);
    return ok;
#else
    (void)im;
    return false;
#endif
}

void vec_epoch_destroy_graph(VectorDeviceWorkspace::Impl &im) noexcept {
    if (im.epoch_exec != nullptr) {
        (void)cudaGraphExecDestroy(im.epoch_exec);
        im.epoch_exec = nullptr;
    }
    im.epoch_graph_ready = false;
}

// =============================================================================
// RankROnlineAdapter
// =============================================================================

mosaic_status RankROnlineAdapter::reset(
    const mosaic_adapter_config &cfg,
    const double *d0_vec,
    mosaic_work_counters &work) noexcept {
    auto &im = ws_.impl();
    if (!validate_adapter_cfg(cfg, im.max_dim) || !host_all_pos_finite_d(d0_vec, static_cast<std::size_t>(cfg.dim))) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t n = static_cast<std::size_t>(cfg.dim);
    const std::size_t r = static_cast<std::size_t>(cfg.max_rank);
    const auto t0 = std::chrono::steady_clock::now();
    if (cudaStreamSynchronize(im.compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.learn_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_a_d0, d0_vec, n * sizeof(double), cudaMemcpyHostToDevice,
                        im.learn_stream) != cudaSuccess ||
        cudaMemsetAsync(im.d_a_u_comm, 0, n * r * sizeof(float), im.learn_stream) != cudaSuccess ||
        cudaMemsetAsync(im.d_a_v_comm, 0, n * r * sizeof(float), im.learn_stream) != cudaSuccess ||
        cudaMemsetAsync(im.d_a_u_cand, 0, n * r * sizeof(float), im.learn_stream) != cudaSuccess ||
        cudaMemsetAsync(im.d_a_v_cand, 0, n * r * sizeof(float), im.learn_stream) != cudaSuccess ||
        cudaEventRecord(im.evt_learn_to_compute, im.learn_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.learn_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.learn_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<uint64_t>(n * sizeof(double));
    im.has_learn_to_compute = true;
    im.has_compute_to_learn = false;
    im.adapter_initialized = true;
    im.adapter_cfg = cfg;
    im.adapter_updates = 0u;
    im.adapter_rollbacks = 0u;
    im.adapter_abstains = 0u;
    im.adapter_last_step = 0u;
    im.adapter_streak = 0u;
    im.adapter_active_rank = 0u;
    im.adapter_last_cap_det = 1.0;
    im.adapter_last_cap_min_pivot = 1.0;
    im.adapter_last_cond_proxy = 1.0;
    vec_add_elapsed_ns(t0, &work);
    return MOSAIC_OK;
}

mosaic_status RankROnlineAdapter::update_secant(
    uint64_t accepted_step,
    const double *s_fp64,
    const double *y_sec_fp64,
    float eta,
    mosaic_adapter_stats &stats_out,
    mosaic_work_counters &work) noexcept {
    stats_out = mosaic_adapter_stats{};
    auto &im = ws_.impl();
    if (!im.adapter_initialized || s_fp64 == nullptr || y_sec_fp64 == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    auto fill_stats = [&](int32_t abstained) {
        stats_out.updates = im.adapter_updates;
        stats_out.rollbacks = im.adapter_rollbacks;
        stats_out.abstains = im.adapter_abstains;
        stats_out.last_step = im.adapter_last_step;
        stats_out.streak = im.adapter_streak;
        stats_out.active_rank = im.adapter_active_rank;
        stats_out.last_cap_det = im.adapter_last_cap_det;
        stats_out.last_cap_min_pivot = im.adapter_last_cap_min_pivot;
        stats_out.last_cond_proxy = im.adapter_last_cond_proxy;
        stats_out.abstained = abstained;
    };

    if (accepted_step <= im.adapter_last_step) {
        fill_stats(0);
        return MOSAIC_OK;
    }
    if (im.adapter_streak >= 3u) {
        ++im.adapter_abstains;
        im.adapter_last_step = accepted_step;
        fill_stats(1);
        return MOSAIC_OK;
    }
    im.adapter_last_step = accepted_step;

    const std::size_t n = static_cast<std::size_t>(im.adapter_cfg.dim);
    const std::size_t r = static_cast<std::size_t>(im.adapter_cfg.max_rank);
    const auto t0 = std::chrono::steady_clock::now();

    // Order learn_stream after any pending compute_stream reader of (U_comm, V_comm).
    if (im.has_compute_to_learn &&
        cudaStreamWaitEvent(im.learn_stream, im.evt_compute_to_learn, 0) != cudaSuccess) {
        im.drain_stream_on_error(im.learn_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    if (cudaMemcpyAsync(im.d_a_s, s_fp64, n * sizeof(double), cudaMemcpyHostToDevice,
                        im.learn_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_a_ysec, y_sec_fp64, n * sizeof(double), cudaMemcpyHostToDevice,
                        im.learn_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.learn_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<uint64_t>(2u * n * sizeof(double));

    const int cur_rank = static_cast<int>(im.adapter_active_rank);
    const int slot = (cur_rank < im.adapter_cfg.max_rank)
                         ? cur_rank
                         : static_cast<int>(im.adapter_updates % static_cast<uint64_t>(im.adapter_cfg.max_rank));

    vec_adapter_update_guard_kernel<<<1, kVecBlockSize, 0, im.learn_stream>>>(
        im.adapter_cfg.dim, im.adapter_cfg.max_rank, cur_rank, slot,
        im.adapter_cfg.factor_norm_cap, im.adapter_cfg.min_pivot_tol, eta,
        im.d_a_d0, im.d_a_s, im.d_a_ysec, im.d_a_u_comm, im.d_a_v_comm,
        im.d_a_u_cand, im.d_a_v_cand, im.d_a_ctrl);
    work.cuda_kernel_launches += 1u;
    work.residual_evals += 1u;

    DeviceAdapterCtrl host_ctrl{};
    if (cudaMemcpyAsync(&host_ctrl, im.d_a_ctrl, sizeof(host_ctrl), cudaMemcpyDeviceToHost,
                        im.learn_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.learn_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.learn_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<uint64_t>(sizeof(host_ctrl));

    if (host_ctrl.guard_ok == 0) {
        // Reject update: preserve committed (U_comm, V_comm, active_rank) untouched!
        ++im.adapter_rollbacks;
        ++im.adapter_streak;
        ++work.online_update_rolled_back;
        im.adapter_last_cap_det = host_ctrl.cap_det;
        im.adapter_last_cap_min_pivot = host_ctrl.cap_min_pivot;
        im.adapter_last_cond_proxy = host_ctrl.cond_proxy;
        if (cudaEventRecord(im.evt_learn_to_compute, im.learn_stream) == cudaSuccess) {
            im.has_learn_to_compute = true;
        }
        fill_stats(0);
        vec_add_elapsed_ns(t0, &work);
        return MOSAIC_OK;
    }

    if (cudaMemcpyAsync(im.d_a_u_comm, im.d_a_u_cand, n * r * sizeof(float),
                        cudaMemcpyDeviceToDevice, im.learn_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_a_v_comm, im.d_a_v_cand, n * r * sizeof(float),
                        cudaMemcpyDeviceToDevice, im.learn_stream) != cudaSuccess ||
        cudaEventRecord(im.evt_learn_to_compute, im.learn_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.learn_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.learn_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    im.has_learn_to_compute = true;
    ++im.adapter_updates;
    ++work.online_update_accepted;
    im.adapter_streak = 0u;
    im.adapter_active_rank = static_cast<uint32_t>(host_ctrl.active_rank);
    im.adapter_last_cap_det = host_ctrl.cap_det;
    im.adapter_last_cap_min_pivot = host_ctrl.cap_min_pivot;
    im.adapter_last_cond_proxy = host_ctrl.cond_proxy;
    fill_stats(0);
    vec_add_elapsed_ns(t0, &work);
    return MOSAIC_OK;
}

mosaic_status RankROnlineAdapter::propose_smw(
    int n_in,
    int rank_in,
    const double *y_prev,
    const double *k_diag_opt,
    const double *proposal_override_opt,
    double *y_new_out,
    mosaic_adapter_stats &stats_out,
    mosaic_work_counters &work) noexcept {
    stats_out = mosaic_adapter_stats{};
    auto &im = ws_.impl();
    if (!im.adapter_initialized || y_prev == nullptr || y_new_out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (n_in != im.adapter_cfg.dim || rank_in < 0 || rank_in > im.adapter_cfg.max_rank) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t n = static_cast<std::size_t>(im.adapter_cfg.dim);
    if (!host_all_finite_d(y_prev, n)) return MOSAIC_INVALID_ARGUMENT;
    if (im.adapter_cfg.model_id == MOSAIC_ADAPTER_MODEL_DIAG_STIFF &&
        !host_all_nonneg_finite_d(k_diag_opt, n)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const auto t0 = std::chrono::steady_clock::now();

    // Order compute_stream after any pending learn_stream update!
    if (im.has_learn_to_compute &&
        cudaStreamWaitEvent(im.compute_stream, im.evt_learn_to_compute, 0) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    uint64_t h2d = static_cast<uint64_t>(n * sizeof(double));
    if (cudaMemcpyAsync(im.d_a_yprev, y_prev, n * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    if (im.adapter_cfg.model_id == MOSAIC_ADAPTER_MODEL_DIAG_STIFF) {
        if (cudaMemcpyAsync(im.d_a_k, k_diag_opt, n * sizeof(double), cudaMemcpyHostToDevice,
                            im.compute_stream) != cudaSuccess) {
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        h2d += static_cast<uint64_t>(n * sizeof(double));
    }
    const int has_override = (proposal_override_opt != nullptr) ? 1 : 0;
    if (has_override) {
        if (cudaMemcpyAsync(im.d_a_override, proposal_override_opt, n * sizeof(double),
                            cudaMemcpyHostToDevice, im.compute_stream) != cudaSuccess) {
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        h2d += static_cast<uint64_t>(n * sizeof(double));
    }
    work.cuda_h2d_bytes += h2d;

    vec_adapter_propose_certify_kernel<<<1, kVecBlockSize, 0, im.compute_stream>>>(
        im.adapter_cfg.dim, static_cast<int>(im.adapter_active_rank), im.adapter_cfg.model_id,
        has_override, im.adapter_cfg.factor_norm_cap, im.adapter_cfg.min_pivot_tol,
        im.adapter_cfg.h, im.adapter_cfg.tol, im.adapter_cfg.bparams.alpha,
        im.adapter_cfg.bparams.A, im.adapter_cfg.bparams.B, im.d_a_d0, im.d_a_u_comm,
        im.d_a_v_comm, im.d_a_yprev, im.d_a_k, im.d_a_override, im.d_a_rhs32, im.d_a_prop32,
        im.d_a_ynew, im.d_a_r, im.d_a_ctrl);
    work.cuda_kernel_launches += 1u;
    work.residual_evals += 1u;
    work.rhs_evals += 1u;

    if (cudaEventRecord(im.evt_compute_to_learn, im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    im.has_compute_to_learn = true;

    DeviceAdapterCtrl host_ctrl{};
    if (cudaMemcpyAsync(y_new_out, im.d_a_ynew, n * sizeof(double), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(&host_ctrl, im.d_a_ctrl, sizeof(host_ctrl), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<uint64_t>(n * sizeof(double) + sizeof(host_ctrl));
    if (host_ctrl.guard_ok == 0) {
        ++im.adapter_abstains;
        ++work.fallbacks;
    }

    stats_out.updates = im.adapter_updates;
    stats_out.rollbacks = im.adapter_rollbacks;
    stats_out.abstains = im.adapter_abstains;
    stats_out.last_step = im.adapter_last_step;
    stats_out.streak = im.adapter_streak;
    stats_out.active_rank = im.adapter_active_rank;
    stats_out.last_cap_det = im.adapter_last_cap_det;
    stats_out.last_cap_min_pivot = im.adapter_last_cap_min_pivot;
    stats_out.last_cond_proxy = im.adapter_last_cond_proxy;
    stats_out.wrms_residual = host_ctrl.wrms_res;
    stats_out.max_residual = host_ctrl.max_res;
    stats_out.accepted = host_ctrl.accepted;
    stats_out.abstained = (host_ctrl.guard_ok == 0) ? 1 : 0;
    vec_add_elapsed_ns(t0, &work);
    return MOSAIC_OK;
}

// =============================================================================
// VectorGraphEpoch
// =============================================================================

mosaic_status VectorGraphEpoch::launch(
    int n_in,
    const mosaic_epoch_config &cfg,
    const double *y0_in,
    const double *k_diag_opt,
    double *y_final_out,
    mosaic_epoch_stats &stats_out,
    mosaic_work_counters &work) noexcept {
    stats_out = mosaic_epoch_stats{};
    auto &im = ws_.impl();
    if (n_in != cfg.dim || y0_in == nullptr || y_final_out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (cfg.dim < 2 || static_cast<std::size_t>(cfg.dim) > im.max_dim ||
        cfg.max_attempts < 1 || cfg.max_attempts > static_cast<int32_t>(MOSAIC_VECTOR_MAX_EPOCH_ATTEMPTS) ||
        cfg.model_id != MOSAIC_EPOCH_MODEL_DIAG_STIFF) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!std::isfinite(cfg.t0) || !std::isfinite(cfg.h0) || cfg.h0 <= 0.0 ||
        !std::isfinite(cfg.atol) || cfg.atol <= 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t n = static_cast<std::size_t>(cfg.dim);
    if (!host_all_finite_d(y0_in, n) || !host_all_nonneg_finite_d(k_diag_opt, n)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!ws_.is_pointer_stable()) {
        return MOSAIC_INTERNAL_ERROR;
    }

    const auto t0 = std::chrono::steady_clock::now();
    DeviceEpochCtrl init_ctrl{};
    init_ctrl.t = cfg.t0;
    init_ctrl.h = cfg.h0;
    init_ctrl.atol = cfg.atol;
    init_ctrl.max_residual = 0.0;
    init_ctrl.attempts = 0u;
    init_ctrl.accepted = 0u;
    init_ctrl.mask = 0u;
    init_ctrl.limit = static_cast<unsigned int>(cfg.max_attempts);
    init_ctrl.dim = cfg.dim;
    init_ctrl.model_id = cfg.model_id;
    init_ctrl.failed = 0;

    if (cudaMemcpyAsync(im.d_ep_ctrl, &init_ctrl, sizeof(init_ctrl), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_ep_y, y0_in, n * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_ep_k, k_diag_opt, n * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<uint64_t>(sizeof(init_ctrl) + 2u * n * sizeof(double));

    unsigned int host_launches = 0u;
    int graph_used = 0;
    if (cfg.allow_graph != 0 && !vec_cuda_graph_env_disabled() &&
        im.epoch_graph_ready && im.epoch_exec != nullptr) {
        if (cudaGraphLaunch(im.epoch_exec, im.compute_stream) != cudaSuccess) {
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        host_launches = 1u;
        graph_used = 1;
        work.cuda_kernel_launches += 1u;
    } else {
        for (int i = 0; i < cfg.max_attempts; ++i) {
            vec_epoch_step_kernel<<<1, kVecBlockSize, 0, im.compute_stream>>>(
                im.d_ep_ctrl, im.d_ep_y, im.d_ep_k, im.d_ep_full, im.d_ep_mid, im.d_ep_end, 0, 0);
            ++host_launches;
            work.cuda_kernel_launches += 1u;
            if (cudaGetLastError() != cudaSuccess) {
                im.drain_stream_on_error(im.compute_stream, &work);
                return MOSAIC_INTERNAL_ERROR;
            }
        }
    }

    DeviceEpochCtrl out_ctrl{};
    if (cudaMemcpyAsync(&out_ctrl, im.d_ep_ctrl, sizeof(out_ctrl), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(y_final_out, im.d_ep_y, n * sizeof(double), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<uint64_t>(sizeof(out_ctrl) + n * sizeof(double));
    work.residual_evals += static_cast<uint64_t>(out_ctrl.attempts);
    work.accepted_steps += static_cast<uint64_t>(out_ctrl.accepted);
    work.rejected_steps += static_cast<uint64_t>(out_ctrl.attempts - out_ctrl.accepted);

    stats_out.t_final = out_ctrl.t;
    stats_out.h_final = out_ctrl.h;
    stats_out.max_residual = out_ctrl.max_residual;
    stats_out.attempts = out_ctrl.attempts;
    stats_out.accepted = out_ctrl.accepted;
    stats_out.accept_mask = out_ctrl.mask;
    stats_out.host_launches = host_launches;
    stats_out.graph_used = graph_used;
    vec_add_elapsed_ns(t0, &work);
    return MOSAIC_OK;
}

}  // namespace mosaic_ode::gpu
