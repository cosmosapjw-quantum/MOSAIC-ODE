#include "vector_workspace_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace mosaic_ode::gpu {
namespace {

uint64_t fnv1a_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

bool host_all_finite_d(const double *p, std::size_t n) noexcept {
    if (p == nullptr) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

bool host_all_positive_finite_d(const double *p, std::size_t n) noexcept {
    if (p == nullptr) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(p[i] > 0.0) || !std::isfinite(p[i])) return false;
    }
    return true;
}

bool validate_brusselator_params(const mosaic_brusselator_params &p) noexcept {
    return std::isfinite(p.alpha) && p.alpha > 0.0 &&
           std::isfinite(p.A) && p.A > 0.0 &&
           std::isfinite(p.B) && p.B > 0.0;
}

bool validate_eess_cfg(const mosaic_eess_config &cfg, std::size_t max_dim) noexcept {
    if (cfg.dim < 2 || static_cast<std::size_t>(cfg.dim) > max_dim) return false;
    if (cfg.basis_dim < 2 || cfg.basis_dim > static_cast<int32_t>(MOSAIC_VECTOR_MAX_BASIS_DIM)) {
        return false;
    }
    if (cfg.n_samples < 1 || cfg.n_samples > static_cast<int32_t>(MOSAIC_VECTOR_MAX_SAMPLES)) {
        return false;
    }
    if (cfg.capacity < 1 || cfg.capacity > 32) return false;
    if (cfg.model_id != MOSAIC_EESS_MODEL_BRUSSELATOR_1D) return false;
    if ((cfg.dim % 2) != 0) return false;
    if (!std::isfinite(cfg.radius) || cfg.radius < 0.0) return false;
    if (!std::isfinite(cfg.h) || cfg.h <= 0.0) return false;
    if (!std::isfinite(cfg.tol) || cfg.tol <= 0.0) return false;
    return validate_brusselator_params(cfg.bparams);
}

// =============================================================================
// Device kernels: Reduced EESS (double-reorg MGS, lift, Brusselator residual, VR H0/H1)
// =============================================================================

// Single cooperative block (256 threads): double-reorthogonalized MGS on col-major Q in R^{n x d}.
// Writes orthonormal Q to d_q_out and ||Q^T Q - I_d||_max to *d_ortho_err.
// Sets *d_status = 0 on success, 1 on rank deficiency / non-finite input.
__global__ void vec_mgs_orthonormalize_kernel(
    int n,
    int d,
    const double *__restrict__ q_in,
    double *__restrict__ q_out,
    double *__restrict__ ortho_err_out,
    int *__restrict__ status_out) {
    __shared__ double smem[8];
    __shared__ int iflag[8];
    __shared__ int s_fail;

    if (threadIdx.x == 0) {
        s_fail = 0;
        *status_out = 0;
        *ortho_err_out = 0.0;
    }
    __syncthreads();

    // Copy input to output and check finiteness.
    const int total = n * d;
    int local_ok = 1;
    for (int idx = static_cast<int>(threadIdx.x); idx < total; idx += blockDim.x) {
        const double v = q_in[idx];
        if (!isfinite(v)) local_ok = 0;
        q_out[idx] = v;
    }
    (void)vec_block_max_finite(0.0, local_ok, smem, iflag);
    if (iflag[0] == 0) {
        if (threadIdx.x == 0) {
            *status_out = 1;
            *ortho_err_out = __longlong_as_double(0x7ff8000000000000LL);
        }
        return;
    }

    for (int j = 0; j < d; ++j) {
        double *qj = q_out + static_cast<std::size_t>(j) * n;
        // Double-reorthogonalization against previous orthonormal columns.
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < j; ++p) {
                const double *qp = q_out + static_cast<std::size_t>(p) * n;
                double part = 0.0;
                for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                    part += qp[i] * qj[i];
                }
                const double proj = vec_block_sum(part, smem);
                if (!isfinite(proj)) {
                    if (threadIdx.x == 0) s_fail = 1;
                } else {
                    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                        qj[i] -= proj * qp[i];
                    }
                }
                __syncthreads();
                if (s_fail != 0) break;
            }
            if (s_fail != 0) break;
        }
        if (s_fail != 0) break;

        double nsq_part = 0.0;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            nsq_part += qj[i] * qj[i];
        }
        const double nsq = vec_block_sum(nsq_part, smem);
        const double norm = sqrt(nsq);
        if (!isfinite(norm) || norm <= 1.0e-12) {
            if (threadIdx.x == 0) s_fail = 1;
            __syncthreads();
            break;
        }
        const double inv_norm = 1.0 / norm;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            qj[i] *= inv_norm;
        }
        __syncthreads();
    }

    if (s_fail != 0) {
        if (threadIdx.x == 0) {
            *status_out = 1;
            *ortho_err_out = __longlong_as_double(0x7ff8000000000000LL);
        }
        return;
    }

    // Measure ||Q^T Q - I_d||_max in FP64.
    double max_err = 0.0;
    for (int p = 0; p < d; ++p) {
        const double *qp = q_out + static_cast<std::size_t>(p) * n;
        for (int q = p; q < d; ++q) {
            const double *qq = q_out + static_cast<std::size_t>(q) * n;
            double part = 0.0;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                part += qp[i] * qq[i];
            }
            const double dot = vec_block_sum(part, smem);
            const double target = (p == q) ? 1.0 : 0.0;
            if (!isfinite(dot)) {
                max_err = __longlong_as_double(0x7ff8000000000000LL);
            } else {
                const double e = fabs(dot - target);
                if (e > max_err) max_err = e;
            }
        }
    }
    if (threadIdx.x == 0) {
        *ortho_err_out = max_err;
        *status_out = (!isfinite(max_err) || max_err > 1.0e-12) ? 1 : 0;
    }
}

// Lift reduced coordinates y_k = y_pred + Q xi_k (k = 0..m-1).
__global__ void vec_eess_lift_kernel(
    int n,
    int d,
    int m,
    const double *__restrict__ y_pred,
    const double *__restrict__ q_basis,
    const double *__restrict__ xi_samples,
    double *__restrict__ y_cands) {
    const int k = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (k >= m || i >= n) return;
    double val = y_pred[i];
    const double *xi_k = xi_samples + static_cast<std::size_t>(k) * d;
    for (int j = 0; j < d; ++j) {
        val += q_basis[static_cast<std::size_t>(j) * n + i] * xi_k[j];
    }
    y_cands[static_cast<std::size_t>(k) * n + i] = val;
}

// Exact FP64 Brusselator 1D BDF1 discrete residual + WRMS score per sample k (1 block per sample).
__global__ void vec_eess_brusselator_score_kernel(
    int n,
    int m,
    double h,
    double alpha,
    double A,
    double B,
    double rtol,
    const double *__restrict__ atol_vec,
    double atol_scalar,
    const double *__restrict__ y_prev,
    const double *__restrict__ y_cands,
    double *__restrict__ r_cands,
    double *__restrict__ scores_out) {
    __shared__ double smem[8];
    __shared__ int iflag[8];

    const int k = static_cast<int>(blockIdx.x);
    if (k >= m) return;
    const int n_blocks = n / 2;
    const double *yk = y_cands + static_cast<std::size_t>(k) * n;
    double *rk = r_cands + static_cast<std::size_t>(k) * n;

    double sum_sq = 0.0;
    int all_fin = 1;
    for (int cell = static_cast<int>(threadIdx.x); cell < n_blocks; cell += blockDim.x) {
        double fu = 0.0;
        double fv = 0.0;
        vec_brusselator_cell(cell, n_blocks, yk, alpha, A, B, fu, fv);
        const int iu = 2 * cell;
        const int iv = 2 * cell + 1;
        const double ru = (yk[iu] - y_prev[iu]) - h * fu;
        const double rv = (yk[iv] - y_prev[iv]) - h * fv;
        rk[iu] = ru;
        rk[iv] = rv;
        const double atu = (atol_vec != nullptr) ? atol_vec[iu] : atol_scalar;
        const double atv = (atol_vec != nullptr) ? atol_vec[iv] : atol_scalar;
        const double scu = atu + rtol * fmax(fabs(y_prev[iu]), fabs(yk[iu]));
        const double scv = atv + rtol * fmax(fabs(y_prev[iv]), fabs(yk[iv]));
        if (!isfinite(yk[iu]) || !isfinite(yk[iv]) || !isfinite(fu) || !isfinite(fv) ||
            !isfinite(ru) || !isfinite(rv) || !isfinite(scu) || !isfinite(scv) ||
            !(scu > 0.0) || !(scv > 0.0)) {
            all_fin = 0;
        } else {
            const double tu = ru / scu;
            const double tv = rv / scv;
            sum_sq += tu * tu + tv * tv;
        }
    }
    (void)vec_block_max_finite(0.0, all_fin, smem, iflag);
    if (iflag[0] == 0) {
        if (threadIdx.x == 0) {
            scores_out[k] = __longlong_as_double(0x7ff8000000000000LL);
        }
        return;
    }
    const double total_sq = vec_block_sum(sum_sq, smem);
    if (threadIdx.x == 0) {
        scores_out[k] = isfinite(total_sq) ? sqrt(total_sq / static_cast<double>(n))
                                           : __longlong_as_double(0x7ff8000000000000LL);
    }
}

struct VecVrEdge {
    double length;
    int a;
    int b;
};

// GF(2) Vietoris-Rips H0/H1 persistence summary on reduced cloud {xi_k} (scheduling hint ONLY).
__global__ void vec_vr_persistence_kernel(
    int m,
    int d,
    double radius,
    int capacity,
    const double *__restrict__ xi_samples,
    const double *__restrict__ scores,
    const double *__restrict__ ortho_err_ptr,
    int32_t *__restrict__ labels_out,
    mosaic_eess_schedule_summary *__restrict__ summary_out) {
    __shared__ VecVrEdge edges[55];
    const int tid = static_cast<int>(threadIdx.x);

    if (tid == 0) {
        *summary_out = mosaic_eess_schedule_summary{};
        summary_out->is_homotopy_equivalence_claim = 0;
        summary_out->valid = 0;
    }
    if (m < 1 || m > 11 || d < 2 || d > 4) return;

    if (tid < m) {
        for (int j = 0; j < tid; ++j) {
            double len = 0.0;
            for (int k = 0; k < d; ++k) {
                const double diff = xi_samples[tid * d + k] - xi_samples[j * d + k];
                len = hypot(len, diff);
            }
            edges[tid * (tid - 1) / 2 + j] = {len, tid, j};
        }
    }
    __syncthreads();
    if (tid != 0) return;

    mosaic_eess_schedule_summary s{};
    s.is_homotopy_equivalence_claim = 0;
    const double ortho_err = (ortho_err_ptr != nullptr) ? *ortho_err_ptr : 0.0;
    s.ortho_error_max = ortho_err;

    int label[11];
    double min_sc = 0.0;
    for (int j = 0; j < m; ++j) {
        const double sc = scores[j];
        if (!isfinite(sc)) {
            s.min_wrms_residual = __longlong_as_double(0x7ff8000000000000LL);
            s.best_score = s.min_wrms_residual;
            *summary_out = s;
            return;
        }
        for (int k = 0; k < d; ++k) {
            if (!isfinite(xi_samples[j * d + k])) {
                *summary_out = s;
                return;
            }
        }
        if (j == 0 || sc < min_sc) min_sc = sc;
        label[j] = j;
    }
    s.min_wrms_residual = min_sc;
    s.best_score = min_sc;

    const int ecount = m * (m - 1) / 2;
    for (int e = 0; e < ecount; ++e) {
        VecVrEdge p = edges[e];
        if (!isfinite(p.length)) {
            *summary_out = s;
            return;
        }
        int k = e;
        while (k > 0 && edges[k - 1].length > p.length) {
            edges[k] = edges[k - 1];
            --k;
        }
        edges[k] = p;
    }

    int order[11][11] = {};
    unsigned long long pivots[55] = {};
    for (int e = 0; e < ecount; ++e) {
        const double len = edges[e].length;
        const int a = edges[e].a;
        const int b = edges[e].b;
        order[a][b] = order[b][a] = e + 1;
        if (len <= radius) {
            const int from = label[b];
            const int to = label[a];
            for (int j = 0; j < m; ++j) {
                if (label[j] == from) label[j] = to;
            }
        }
        for (int j = 0; j < m; ++j) {
            if (order[a][j] && order[b][j]) {
                unsigned long long mask =
                    (1ULL << e) | (1ULL << (order[a][j] - 1)) | (1ULL << (order[b][j] - 1));
                while (mask != 0ULL) {
                    const int piv = 63 - __clzll(mask);
                    if (pivots[piv] == 0ULL) {
                        pivots[piv] = mask;
                        if (len - edges[piv].length > s.death - s.birth) {
                            s.birth = edges[piv].length;
                            s.death = len;
                        }
                        break;
                    }
                    mask ^= pivots[piv];
                }
            }
        }
    }

    int comp_map[11] = {};
    for (int j = 0; j < m; ++j) {
        int &id = comp_map[label[j]];
        if (id == 0) {
            id = ++s.components;
            s.representatives[id - 1] = j;
        }
        int &rep = s.representatives[id - 1];
        if (scores[j] < scores[rep]) rep = j;
        labels_out[j] = id - 1;
    }
    s.paths = s.components + ((s.birth <= radius && radius < s.death) ? 1 : 0);
    s.valid = (s.paths <= capacity && isfinite(ortho_err) && ortho_err <= 1.0e-12) ? 1 : 0;
    s.is_homotopy_equivalence_claim = 0;
    *summary_out = s;
}

// Predictor-centered coordinate transport: xi_k' = xi_k - Q^T (y_pred_new - y_pred_stage).
// Writes to scratch xi_out and sets *status_out = 0 iff all shifts and outputs are finite.
// Preserves all pairwise Euclidean distances ||xi_i' - xi_j'|| == ||xi_i - xi_j|| exactly.
__global__ void vec_eess_transport_xi_kernel(
    int n,
    int d,
    int m,
    const double *__restrict__ q_basis,
    const double *__restrict__ y_pred_stage,
    const double *__restrict__ y_pred_new,
    const double *__restrict__ xi_stage,
    double *__restrict__ xi_out,
    int *__restrict__ status_out) {
    __shared__ double smem[8];
    __shared__ int iflag[8];
    __shared__ double shift[4];
    __shared__ int s_fail;

    if (threadIdx.x == 0) {
        s_fail = 0;
        *status_out = 0;
    }
    __syncthreads();

    for (int j = 0; j < d; ++j) {
        const double *qj = q_basis + static_cast<std::size_t>(j) * n;
        double part = 0.0;
        int fin = 1;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            const double diff = y_pred_new[i] - y_pred_stage[i];
            if (!isfinite(diff)) {
                fin = 0;
            } else {
                part += qj[i] * diff;
            }
        }
        (void)vec_block_max_finite(0.0, fin, smem, iflag);
        if (iflag[0] == 0) {
            if (threadIdx.x == 0) s_fail = 1;
            __syncthreads();
            break;
        }
        const double cj = vec_block_sum(part, smem);
        if (!isfinite(cj)) {
            if (threadIdx.x == 0) s_fail = 1;
            __syncthreads();
            break;
        }
        if (threadIdx.x == 0) shift[j] = cj;
        __syncthreads();
    }
    if (s_fail != 0) {
        if (threadIdx.x == 0) *status_out = 1;
        return;
    }
    const int total = m * d;
    int out_fin = 1;
    for (int idx = static_cast<int>(threadIdx.x); idx < total; idx += blockDim.x) {
        const int j = idx % d;
        const double v = xi_stage[idx] - shift[j];
        if (!isfinite(v)) out_fin = 0;
        xi_out[idx] = v;
    }
    (void)vec_block_max_finite(0.0, out_fin, smem, iflag);
    if (threadIdx.x == 0 && iflag[0] == 0) *status_out = 1;
}

// Project full vectors onto committed basis Q: xi_k = Q^T (y_k - y_pred) and check ||Q^T Q - I||.
__global__ void vec_eess_project_kernel(
    int n,
    int d,
    int m,
    const double *__restrict__ q_basis,
    const double *__restrict__ y_pred,
    const double *__restrict__ y_samples,
    double *__restrict__ xi_out,
    double *__restrict__ ortho_err_out) {
    __shared__ double smem[8];
    for (int k = 0; k < m; ++k) {
        const double *yk = y_samples + static_cast<std::size_t>(k) * n;
        for (int j = 0; j < d; ++j) {
            const double *qj = q_basis + static_cast<std::size_t>(j) * n;
            double part = 0.0;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                part += qj[i] * (yk[i] - y_pred[i]);
            }
            const double c = vec_block_sum(part, smem);
            if (threadIdx.x == 0) xi_out[static_cast<std::size_t>(k) * d + j] = c;
            __syncthreads();
        }
    }
    double max_err = 0.0;
    for (int p = 0; p < d; ++p) {
        const double *qp = q_basis + static_cast<std::size_t>(p) * n;
        for (int q = p; q < d; ++q) {
            const double *qq = q_basis + static_cast<std::size_t>(q) * n;
            double part = 0.0;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
                part += qp[i] * qq[i];
            }
            const double dot = vec_block_sum(part, smem);
            const double target = (p == q) ? 1.0 : 0.0;
            const double e = fabs(dot - target);
            if (!isfinite(dot)) max_err = __longlong_as_double(0x7ff8000000000000LL);
            else if (e > max_err) max_err = e;
        }
    }
    if (threadIdx.x == 0) *ortho_err_out = max_err;
}

// =============================================================================
// Device kernels: Multi-lane Homotopy (Brusselator 1D & Coupled Fold)
// =============================================================================

__global__ void vec_homotopy_eval_f_kernel(
    int n,
    int model_id,
    double lambda,
    double eps,
    double alpha,
    double A,
    const double *__restrict__ y,
    double *__restrict__ f_out) {
    if (model_id == MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD) {
        const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
        if (i >= n) return;
        // Zero-flux (Neumann) 1D Laplacian so L*1 = 0 yields an exact n-independent simple fold
        // at (y = 0, lambda = 0) without the O(eps/n^2) Dirichlet boundary-layer cusp.
        const double yl = (i == 0) ? y[0] : y[i - 1];
        const double yr = (i + 1 == n) ? y[n - 1] : y[i + 1];
        f_out[i] = (y[i] * y[i] - lambda) + eps * (yl - 2.0 * y[i] + yr);
    } else {
        const int cell = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
        const int n_blocks = n / 2;
        if (cell >= n_blocks) return;
        double fu = 0.0;
        double fv = 0.0;
        vec_brusselator_cell(cell, n_blocks, y, alpha, A, lambda, fu, fv);
        f_out[2 * cell] = fu;
        f_out[2 * cell + 1] = fv;
    }
}

__global__ void vec_homotopy_inf_norm_kernel(
    int n,
    const double *__restrict__ v,
    double *__restrict__ out_max) {
    __shared__ double smem[8];
    __shared__ int iflag[8];
    double local_max = 0.0;
    int fin = 1;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        const double x = v[i];
        if (!isfinite(x)) fin = 0;
        else local_max = fmax(local_max, fabs(x));
    }
    const double m = vec_block_max_finite(local_max, fin, smem, iflag);
    if (threadIdx.x == 0) *out_max = m;
}

__global__ void vec_homotopy_axpy_kernel(
    int n,
    double scale,
    const double *__restrict__ x,
    const double *__restrict__ y,
    double *__restrict__ out) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i >= n) return;
    out[i] = y[i] + scale * x[i];
}

__global__ void vec_homotopy_rms_dot_kernel(
    int n,
    const double *__restrict__ a,
    const double *__restrict__ b,
    double *__restrict__ out_val) {
    __shared__ double smem[8];
    double part = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        part += a[i] * b[i];
    }
    const double sum = vec_block_sum(part, smem);
    if (threadIdx.x == 0) *out_val = sum / static_cast<double>(n);
}

__global__ void vec_homotopy_normalize_tangent_kernel(
    int n,
    double *__restrict__ ty,
    double tlam_in,
    const double *__restrict__ ty_prev,
    double tlam_prev,
    int has_prev,
    double *__restrict__ tlam_out,
    double *__restrict__ align_out) {
    __shared__ double smem[8];
    double part = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        part += ty[i] * ty[i];
    }
    const double ty_rms_sq = vec_block_sum(part, smem) / static_cast<double>(n);
    const double norm = sqrt(ty_rms_sq + tlam_in * tlam_in);
    double inv_n = (isfinite(norm) && norm > 0.0) ? (1.0 / norm) : 0.0;
    double align_val = 1.0;
    if (has_prev && inv_n > 0.0) {
        double p2 = 0.0;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
            p2 += ty[i] * ty_prev[i];
        }
        const double raw_align =
            ((vec_block_sum(p2, smem) / static_cast<double>(n)) + tlam_in * tlam_prev) * inv_n;
        if (raw_align < 0.0) {
            inv_n = -inv_n;
            align_val = -raw_align;
        } else {
            align_val = raw_align;
        }
    }
    for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
        ty[i] *= inv_n;
    }
    if (threadIdx.x == 0) {
        *tlam_out = tlam_in * inv_n;
        *align_out = align_val;
    }
}

__device__ __forceinline__ double load_jacobian_entry(
    int row,
    int col,
    int n,
    int model_id,
    double eps,
    double alpha,
    double lambda,
    const double *__restrict__ y) {
    if (col < 0 || col >= n) return 0.0;
    if (model_id == MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD) {
        if (col == row) {
            const double diag_l = (row == 0 || row == n - 1) ? -1.0 : -2.0;
            return 2.0 * y[row] + eps * diag_l;
        }
        if (col == row - 1 || col == row + 1) return eps;
        return 0.0;
    }
    const int n_blocks = n / 2;
    const double dx = 1.0 / static_cast<double>(n_blocks + 1);
    const double coeff = alpha / (dx * dx);
    const int cell = row / 2;
    const int is_v = row & 1;
    const double u = y[2 * cell];
    const double v = y[2 * cell + 1];
    if (is_v == 0) {
        if (col == row) return 2.0 * u * v - (lambda + 1.0) - 2.0 * coeff;
        if (col == row + 1) return u * u;
        if (col == row - 2 || col == row + 2) return coeff;
    } else {
        if (col == row - 1) return lambda - 2.0 * u * v;
        if (col == row) return -u * u - 2.0 * coeff;
        if (col == row - 2 || col == row + 2) return coeff;
    }
    return 0.0;
}

__device__ __forceinline__ double load_flambda_entry(
    int row,
    int n,
    int model_id,
    double alpha,
    double A,
    const double *__restrict__ y) {
    if (model_id == MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD) return -1.0;
    const int n_blocks = n / 2;
    const int cell = row / 2;
    const double u = y[2 * cell];
    if ((row & 1) == 0) return -u;
    double df_db = u;
    if (A > 0.0) {
        const double dx = 1.0 / static_cast<double>(n_blocks + 1);
        const double coeff = alpha / (dx * dx);
        if (cell == 0) df_db += coeff / A;
        if (cell + 1 == n_blocks) df_db += coeff / A;
    }
    return df_db;
}

// Exact O(n) banded (bw_l <= 2, bw_u <= 2) LU with partial pivoting, optionally bordered
// by 1 column (f_lambda) and 1 row (RMS pseudo-arclength tangent).
// Handles singular J_y cleanly at simple-fold turning points via the exact final 2x2 block.
__global__ void vec_homotopy_banded_solve_kernel(
    int n,
    int model_id,
    int bordered,
    double eps,
    double lambda,
    double alpha,
    double A,
    double tlam,
    double beta_in,
    int rhs_is_neg_f,
    int rhs_is_zero,
    const double *__restrict__ y,
    const double *__restrict__ f_vec,
    const double *__restrict__ ty_row,
    double *__restrict__ band_u,   // n * 5
    double *__restrict__ c_work,   // n
    double *__restrict__ r_work,   // n
    double *__restrict__ b_work,   // n
    double *__restrict__ dx_out,   // n
    double *__restrict__ dlam_out, // 1
    int *__restrict__ fail_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    *fail_out = 0;
    *dlam_out = 0.0;

    const int bw = (model_id == MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD) ? 1 : 2;
    const int win_rows = bw + 1;
    const int win_cols = 2 * bw + 1;  // <= 5

    // Initialize border column, border row, and RHS.
    const double inv_n = 1.0 / static_cast<double>(n);
    for (int i = 0; i < n; ++i) {
        c_work[i] = bordered ? load_flambda_entry(i, n, model_id, alpha, A, y) : 0.0;
        r_work[i] = bordered ? (ty_row[i] * inv_n) : 0.0;
        if (rhs_is_zero) {
            b_work[i] = 0.0;
        } else if (rhs_is_neg_f) {
            b_work[i] = -f_vec[i];
        } else {
            b_work[i] = f_vec[i];
        }
    }
    double d_scalar = bordered ? tlam : 1.0;
    double beta = beta_in;

    // Sliding window W[row_offset][col_offset] for active rows i .. i + bw.
    double W[3][5];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 5; ++c) W[r][c] = 0.0;
    }
    for (int r = 0; r < win_rows && r < n; ++r) {
        for (int c = 0; c < win_cols && c < n; ++c) {
            W[r][c] = load_jacobian_entry(r, c, n, model_id, eps, alpha, lambda, y);
        }
    }

    for (int i = 0; i < n - 1; ++i) {
        const int max_p = (i + bw < n) ? bw : (n - 1 - i);
        int piv = 0;
        double piv_abs = fabs(W[0][0]);
        for (int p = 1; p <= max_p; ++p) {
            const double cand = fabs(W[p][0]);
            if (cand > piv_abs) {
                piv_abs = cand;
                piv = p;
            }
        }
        double row_scale = piv_abs;
        for (int c = 1; c < win_cols; ++c) row_scale = fmax(row_scale, fabs(W[piv][c]));
        if (!isfinite(piv_abs) || piv_abs <= 1.0e-14 * fmax(1.0, row_scale)) {
            *fail_out = 1;
            return;
        }
        if (piv != 0) {
            for (int c = 0; c < win_cols; ++c) {
                const double tmp = W[0][c];
                W[0][c] = W[piv][c];
                W[piv][c] = tmp;
            }
            const double tc = c_work[i];
            c_work[i] = c_work[i + piv];
            c_work[i + piv] = tc;
            const double tb = b_work[i];
            b_work[i] = b_work[i + piv];
            b_work[i + piv] = tb;
        }
        double *u_row = band_u + static_cast<std::size_t>(i) * kVecUpperWidth;
        for (int c = 0; c < kVecUpperWidth; ++c) u_row[c] = (c < win_cols) ? W[0][c] : 0.0;
        const double inv_piv = 1.0 / W[0][0];

        for (int q = 1; q <= max_p; ++q) {
            const double mult = W[q][0] * inv_piv;
            W[q][0] = 0.0;
            for (int c = 1; c < win_cols; ++c) {
                W[q][c] -= mult * W[0][c];
            }
            if (bordered) c_work[i + q] -= mult * c_work[i];
            b_work[i + q] -= mult * b_work[i];
        }
        if (bordered) {
            const double mn = r_work[i] * inv_piv;
            r_work[i] = 0.0;
            for (int c = 1; c < win_cols && i + c < n; ++c) {
                r_work[i + c] -= mn * W[0][c];
            }
            d_scalar -= mn * c_work[i];
            beta -= mn * b_work[i];
        }

        // Slide window down by 1 row and left by 1 column.
        for (int r = 0; r < win_rows - 1; ++r) {
            for (int c = 0; c < win_cols - 1; ++c) W[r][c] = W[r + 1][c + 1];
            W[r][win_cols - 1] = 0.0;
        }
        const int next_row = i + win_rows;
        for (int c = 0; c < win_cols; ++c) {
            if (next_row < n && (i + 1 + c) < n) {
                W[win_rows - 1][c] =
                    load_jacobian_entry(next_row, i + 1 + c, n, model_id, eps, alpha, lambda, y);
            } else {
                W[win_rows - 1][c] = 0.0;
            }
        }
    }

    // Final 1x1 (unbordered) or 2x2 (bordered) solve.
    const double last_diag = W[0][0];
    double x_last = 0.0;
    double x_lam = 0.0;
    if (bordered) {
        const double a00 = last_diag;
        const double a01 = c_work[n - 1];
        const double a10 = r_work[n - 1];
        const double a11 = d_scalar;
        const double det = a00 * a11 - a01 * a10;
        const double frob2 = a00 * a00 + a01 * a01 + a10 * a10 + a11 * a11;
        if (!isfinite(det) || !isfinite(frob2) || !(frob2 > 0.0) ||
            fabs(det) <= 1.0e-14 * frob2) {
            *fail_out = 1;
            return;
        }
        const double inv_det = 1.0 / det;
        x_last = (a11 * b_work[n - 1] - a01 * beta) * inv_det;
        x_lam = (-a10 * b_work[n - 1] + a00 * beta) * inv_det;
    } else {
        if (!isfinite(last_diag) || fabs(last_diag) <= 1.0e-14) {
            *fail_out = 1;
            return;
        }
        x_last = b_work[n - 1] / last_diag;
    }
    if (!isfinite(x_last) || !isfinite(x_lam)) {
        *fail_out = 1;
        return;
    }
    dx_out[n - 1] = x_last;
    *dlam_out = x_lam;

    // Back-substitution.
    for (int i = n - 2; i >= 0; --i) {
        const double *u_row = band_u + static_cast<std::size_t>(i) * kVecUpperWidth;
        double acc = b_work[i] - (bordered ? c_work[i] * x_lam : 0.0);
        for (int c = 1; c < win_cols && (i + c) < n; ++c) {
            acc -= u_row[c] * dx_out[i + c];
        }
        const double xi = acc / u_row[0];
        if (!isfinite(xi)) {
            *fail_out = 1;
            return;
        }
        dx_out[i] = xi;
    }
}

// Lane 2 FUNCTION_ONLY fixed-point helper: g(y) = y + omega * f(y).
__global__ void vec_homotopy_fp_update_kernel(
    int n,
    double omega,
    const double *__restrict__ y,
    const double *__restrict__ f,
    double *__restrict__ g_out) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i >= n) return;
    g_out[i] = y[i] + omega * f[i];
}

// Combine Anderson(m) history vectors: y_next = sum_j c_j g_hist[j].
__global__ void vec_homotopy_anderson_combine_kernel(
    int n,
    int m,
    double c0,
    double c1,
    double c2,
    double c3,
    const double *__restrict__ g_hist,
    double *__restrict__ y_out) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i >= n) return;
    const double cs[4] = {c0, c1, c2, c3};
    double acc = 0.0;
    for (int j = 0; j < m; ++j) {
        acc += cs[j] * g_hist[static_cast<std::size_t>(j) * n + i];
    }
    y_out[i] = acc;
}

bool solve_small_gram(int m, const double G_in[4][4], const double rhs_in[4], double x_out[4]) noexcept {
    // Gaussian elimination with partial pivoting + tiny diagonal ridge check for Anderson (m<=3).
    double A[4][4];
    double b[4];
    for (int i = 0; i < m; ++i) {
        b[i] = rhs_in[i];
        for (int j = 0; j < m; ++j) A[i][j] = G_in[i][j];
    }
    for (int i = 0; i < m; ++i) {
        int piv = i;
        double pabs = std::fabs(A[i][i]);
        for (int r = i + 1; r < m; ++r) {
            if (std::fabs(A[r][i]) > pabs) {
                pabs = std::fabs(A[r][i]);
                piv = r;
            }
        }
        if (!std::isfinite(pabs) || pabs <= 1.0e-28) return false;
        if (piv != i) {
            for (int c = i; c < m; ++c) std::swap(A[i][c], A[piv][c]);
            std::swap(b[i], b[piv]);
        }
        for (int r = i + 1; r < m; ++r) {
            const double mult = A[r][i] / A[i][i];
            for (int c = i + 1; c < m; ++c) A[r][c] -= mult * A[i][c];
            b[r] -= mult * b[i];
        }
    }
    for (int i = m - 1; i >= 0; --i) {
        double acc = b[i];
        for (int c = i + 1; c < m; ++c) acc -= A[i][c] * x_out[c];
        const double v = acc / A[i][i];
        if (!std::isfinite(v)) return false;
        x_out[i] = v;
    }
    return true;
}

}  // namespace

// =============================================================================
// VectorDeviceWorkspace lifecycle
// =============================================================================

std::uint64_t VectorDeviceWorkspace::Impl::compute_fingerprint() const noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix_ptr = [&](const void *p) {
        h = fnv1a_mix(h, static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(p)));
    };
    h = fnv1a_mix(h, static_cast<uint64_t>(max_dim));
    mix_ptr(d_q_comm);
    mix_ptr(d_ypred_comm);
    mix_ptr(d_xi_comm);
    mix_ptr(d_scores_comm);
    mix_ptr(d_labels_comm);
    mix_ptr(d_q_stage);
    mix_ptr(d_ypred_stage);
    mix_ptr(d_ypred_new);
    mix_ptr(d_yprev);
    mix_ptr(d_xi_stage);
    mix_ptr(d_xi_work);
    mix_ptr(d_y_cands);
    mix_ptr(d_r_cands);
    mix_ptr(d_scores_stage);
    mix_ptr(d_labels_stage);
    mix_ptr(d_atol_vec);
    mix_ptr(d_ortho_err);
    mix_ptr(d_eess_status);
    mix_ptr(d_summary_stage);
    mix_ptr(d_h_y);
    mix_ptr(d_h_y_trial);
    mix_ptr(d_h_y_base);
    mix_ptr(d_h_r);
    mix_ptr(d_h_ty);
    mix_ptr(d_h_ty_prev);
    mix_ptr(d_h_rhs);
    mix_ptr(d_h_dx);
    mix_ptr(d_h_band_u);
    mix_ptr(d_h_c);
    mix_ptr(d_h_rb);
    mix_ptr(d_h_g_hist);
    mix_ptr(d_h_f_hist);
    mix_ptr(d_h_tmp);
    mix_ptr(d_h_ctrl);
    mix_ptr(d_a_d0);
    mix_ptr(d_a_s);
    mix_ptr(d_a_ysec);
    mix_ptr(d_a_yprev);
    mix_ptr(d_a_ynew);
    mix_ptr(d_a_k);
    mix_ptr(d_a_r);
    mix_ptr(d_a_override);
    mix_ptr(d_a_u_comm);
    mix_ptr(d_a_v_comm);
    mix_ptr(d_a_u_cand);
    mix_ptr(d_a_v_cand);
    mix_ptr(d_a_rhs32);
    mix_ptr(d_a_prop32);
    mix_ptr(d_a_ctrl);
    mix_ptr(d_ep_y);
    mix_ptr(d_ep_k);
    mix_ptr(d_ep_full);
    mix_ptr(d_ep_mid);
    mix_ptr(d_ep_end);
    mix_ptr(d_ep_ctrl);
    return h;
}

void VectorDeviceWorkspace::Impl::drain_stream_on_error(
    cudaStream_t s, mosaic_work_counters *work) noexcept {
    if (s == nullptr) return;
    const auto t0 = std::chrono::steady_clock::now();
    (void)cudaStreamSynchronize(s);
    vec_add_elapsed_ns(t0, work);
}

void VectorDeviceWorkspace::Impl::destroy_all() noexcept {
    if (compute_stream != nullptr) (void)cudaStreamSynchronize(compute_stream);
    if (learn_stream != nullptr) (void)cudaStreamSynchronize(learn_stream);
    vec_epoch_destroy_graph(*this);
    if (evt_compute_to_learn != nullptr) {
        (void)cudaEventDestroy(evt_compute_to_learn);
        evt_compute_to_learn = nullptr;
    }
    if (evt_learn_to_compute != nullptr) {
        (void)cudaEventDestroy(evt_learn_to_compute);
        evt_learn_to_compute = nullptr;
    }
    if (compute_stream != nullptr) {
        (void)cudaStreamDestroy(compute_stream);
        compute_stream = nullptr;
    }
    if (learn_stream != nullptr) {
        (void)cudaStreamDestroy(learn_stream);
        learn_stream = nullptr;
    }
    auto free_ptr = [](auto *&p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    free_ptr(d_q_comm);
    free_ptr(d_ypred_comm);
    free_ptr(d_xi_comm);
    free_ptr(d_scores_comm);
    free_ptr(d_labels_comm);
    free_ptr(d_q_stage);
    free_ptr(d_ypred_stage);
    free_ptr(d_ypred_new);
    free_ptr(d_yprev);
    free_ptr(d_xi_stage);
    free_ptr(d_xi_work);
    free_ptr(d_y_cands);
    free_ptr(d_r_cands);
    free_ptr(d_scores_stage);
    free_ptr(d_labels_stage);
    free_ptr(d_atol_vec);
    free_ptr(d_ortho_err);
    free_ptr(d_eess_status);
    free_ptr(d_summary_stage);
    free_ptr(d_h_y);
    free_ptr(d_h_y_trial);
    free_ptr(d_h_y_base);
    free_ptr(d_h_r);
    free_ptr(d_h_ty);
    free_ptr(d_h_ty_prev);
    free_ptr(d_h_rhs);
    free_ptr(d_h_dx);
    free_ptr(d_h_band_u);
    free_ptr(d_h_c);
    free_ptr(d_h_rb);
    free_ptr(d_h_g_hist);
    free_ptr(d_h_f_hist);
    free_ptr(d_h_tmp);
    free_ptr(d_h_ctrl);
    free_ptr(d_a_d0);
    free_ptr(d_a_s);
    free_ptr(d_a_ysec);
    free_ptr(d_a_yprev);
    free_ptr(d_a_ynew);
    free_ptr(d_a_k);
    free_ptr(d_a_r);
    free_ptr(d_a_override);
    free_ptr(d_a_u_comm);
    free_ptr(d_a_v_comm);
    free_ptr(d_a_u_cand);
    free_ptr(d_a_v_cand);
    free_ptr(d_a_rhs32);
    free_ptr(d_a_prop32);
    free_ptr(d_a_ctrl);
    free_ptr(d_ep_y);
    free_ptr(d_ep_k);
    free_ptr(d_ep_full);
    free_ptr(d_ep_mid);
    free_ptr(d_ep_end);
    free_ptr(d_ep_ctrl);
}

std::unique_ptr<VectorDeviceWorkspace> VectorDeviceWorkspace::create(
    std::size_t max_dim, mosaic_work_counters *work) {
    return std::make_unique<VectorDeviceWorkspace>(max_dim, work);
}

VectorDeviceWorkspace::VectorDeviceWorkspace(std::size_t max_dim, mosaic_work_counters *work)
    : impl_(std::make_unique<Impl>()) {
    if (max_dim < 2u || max_dim > MOSAIC_VECTOR_MAX_DIM) {
        throw std::invalid_argument("max_dim out of range [2, 4096]");
    }
    const auto t0 = std::chrono::steady_clock::now();
    impl_->max_dim = max_dim;
    try {
        vec_check_cuda(
            cudaStreamCreateWithFlags(&impl_->compute_stream, cudaStreamNonBlocking),
            "cudaStreamCreate(compute)");
        vec_check_cuda(
            cudaStreamCreateWithFlags(&impl_->learn_stream, cudaStreamNonBlocking),
            "cudaStreamCreate(learn)");
        vec_check_cuda(
            cudaEventCreateWithFlags(&impl_->evt_compute_to_learn, cudaEventDisableTiming),
            "cudaEventCreate(c2l)");
        vec_check_cuda(
            cudaEventCreateWithFlags(&impl_->evt_learn_to_compute, cudaEventDisableTiming),
            "cudaEventCreate(l2c)");

        auto alloc = [](auto *&p, std::size_t count) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(p)>>;
            vec_check_cuda(cudaMalloc(reinterpret_cast<void **>(&p), count * sizeof(T)), "cudaMalloc");
            vec_check_cuda(cudaMemset(p, 0, count * sizeof(T)), "cudaMemset");
        };
        const std::size_t n = max_dim;
        const std::size_t d = MOSAIC_VECTOR_MAX_BASIS_DIM;
        const std::size_t m = MOSAIC_VECTOR_MAX_SAMPLES;
        const std::size_t r = MOSAIC_VECTOR_MAX_RANK;

        alloc(impl_->d_q_comm, n * d);
        alloc(impl_->d_ypred_comm, n);
        alloc(impl_->d_xi_comm, m * d);
        alloc(impl_->d_scores_comm, m);
        alloc(impl_->d_labels_comm, m);
        alloc(impl_->d_q_stage, n * d);
        alloc(impl_->d_ypred_stage, n);
        alloc(impl_->d_ypred_new, n);
        alloc(impl_->d_yprev, n);
        alloc(impl_->d_xi_stage, m * d);
        alloc(impl_->d_xi_work, m * d);
        alloc(impl_->d_y_cands, m * n);
        alloc(impl_->d_r_cands, m * n);
        alloc(impl_->d_scores_stage, m);
        alloc(impl_->d_labels_stage, m);
        alloc(impl_->d_atol_vec, n);
        alloc(impl_->d_ortho_err, 1);
        alloc(impl_->d_eess_status, 1);
        alloc(impl_->d_summary_stage, 1);

        alloc(impl_->d_h_y, n);
        alloc(impl_->d_h_y_trial, n);
        alloc(impl_->d_h_y_base, n);
        alloc(impl_->d_h_r, n);
        alloc(impl_->d_h_ty, n);
        alloc(impl_->d_h_ty_prev, n);
        alloc(impl_->d_h_rhs, n);
        alloc(impl_->d_h_dx, n);
        alloc(impl_->d_h_band_u, n * kVecUpperWidth);
        alloc(impl_->d_h_c, n);
        alloc(impl_->d_h_rb, n);
        alloc(impl_->d_h_g_hist, 4u * n);
        alloc(impl_->d_h_f_hist, 4u * n);
        alloc(impl_->d_h_tmp, n);
        alloc(impl_->d_h_ctrl, 1);

        alloc(impl_->d_a_d0, n);
        alloc(impl_->d_a_s, n);
        alloc(impl_->d_a_ysec, n);
        alloc(impl_->d_a_yprev, n);
        alloc(impl_->d_a_ynew, n);
        alloc(impl_->d_a_k, n);
        alloc(impl_->d_a_r, n);
        alloc(impl_->d_a_override, n);
        alloc(impl_->d_a_u_comm, n * r);
        alloc(impl_->d_a_v_comm, n * r);
        alloc(impl_->d_a_u_cand, n * r);
        alloc(impl_->d_a_v_cand, n * r);
        alloc(impl_->d_a_rhs32, n);
        alloc(impl_->d_a_prop32, n);
        alloc(impl_->d_a_ctrl, 1);

        alloc(impl_->d_ep_y, n);
        alloc(impl_->d_ep_k, n);
        alloc(impl_->d_ep_full, n);
        alloc(impl_->d_ep_mid, n);
        alloc(impl_->d_ep_end, n);
        alloc(impl_->d_ep_ctrl, 1);

        impl_->arena_fp = impl_->compute_fingerprint();
        impl_->epoch_graph_ready = vec_epoch_build_graph(*impl_);
        vec_check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(init)");
    } catch (...) {
        impl_->destroy_all();
        vec_add_elapsed_ns(t0, work);
        throw;
    }
    vec_add_elapsed_ns(t0, work);
}

VectorDeviceWorkspace::~VectorDeviceWorkspace() {
    if (impl_) impl_->destroy_all();
}

std::size_t VectorDeviceWorkspace::max_dim() const noexcept {
    return impl_ ? impl_->max_dim : 0u;
}

std::uint64_t VectorDeviceWorkspace::arena_fingerprint() const noexcept {
    return impl_ ? impl_->arena_fp : 0u;
}

bool VectorDeviceWorkspace::is_pointer_stable() const noexcept {
    return impl_ && impl_->arena_fp != 0u && impl_->compute_fingerprint() == impl_->arena_fp;
}

// =============================================================================
// VectorReducedEess
// =============================================================================

mosaic_status VectorReducedEess::init_committed(
    const mosaic_eess_config &cfg,
    const double *y_pred,
    const double *basis_colmajor,
    const double *xi_samples,
    mosaic_eess_schedule_summary &out_summary,
    mosaic_work_counters &work) noexcept {
    out_summary = mosaic_eess_schedule_summary{};
    auto &im = ws_.impl();
    // Always invalidate prior staging before touching any *_stage buffer or returning an error.
    im.eess_has_staging = false;
    if (!validate_eess_cfg(cfg, im.max_dim) || y_pred == nullptr || basis_colmajor == nullptr ||
        xi_samples == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t n = static_cast<std::size_t>(cfg.dim);
    const std::size_t d = static_cast<std::size_t>(cfg.basis_dim);
    const std::size_t m = static_cast<std::size_t>(cfg.n_samples);
    if (!host_all_finite_d(y_pred, n) || !host_all_finite_d(basis_colmajor, n * d) ||
        !host_all_finite_d(xi_samples, m * d)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // Stage into temporary buffers first, validate MGS & VR, then publish atomically to committed.
    if (cudaMemcpyAsync(im.d_ypred_stage, y_pred, n * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_q_stage, basis_colmajor, n * d * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_xi_stage, xi_samples, m * d * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<uint64_t>((n + n * d + m * d) * sizeof(double));
    const double zero_scores[MOSAIC_VECTOR_MAX_SAMPLES] = {};
    if (cudaMemcpyAsync(im.d_scores_stage, zero_scores, m * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<uint64_t>(m * sizeof(double));

    // Keep committed Q intact on failure: orthonormalize into d_y_cands scratch first.
    vec_mgs_orthonormalize_kernel<<<1, kVecBlockSize, 0, im.compute_stream>>>(
        cfg.dim, cfg.basis_dim, im.d_q_stage, im.d_y_cands, im.d_ortho_err, im.d_eess_status);
    vec_vr_persistence_kernel<<<1, 32, 0, im.compute_stream>>>(
        cfg.n_samples, cfg.basis_dim, cfg.radius, cfg.capacity, im.d_xi_stage, im.d_scores_stage,
        im.d_ortho_err, im.d_labels_stage, im.d_summary_stage);
    work.cuda_kernel_launches += 2u;
    work.topology_evals += 1u;

    int st_flag = 1;
    mosaic_eess_schedule_summary s{};
    if (cudaMemcpyAsync(&st_flag, im.d_eess_status, sizeof(int), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(&s, im.d_summary_stage, sizeof(s), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<uint64_t>(sizeof(int) + sizeof(s));
    if (st_flag != 0 || !std::isfinite(s.ortho_error_max) || s.ortho_error_max > 1.0e-12) {
        vec_add_elapsed_ns(t0, &work);
        return MOSAIC_NUMERICAL_FAILURE;
    }
    // Note: first kernel already wrote d_q_comm when valid; copy exact validated d_y_cands too.
    if (cudaMemcpyAsync(im.d_q_comm, im.d_y_cands, n * d * sizeof(double), cudaMemcpyDeviceToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_ypred_comm, im.d_ypred_stage, n * sizeof(double), cudaMemcpyDeviceToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_xi_comm, im.d_xi_stage, m * d * sizeof(double), cudaMemcpyDeviceToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_scores_comm, im.d_scores_stage, m * sizeof(double), cudaMemcpyDeviceToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_labels_comm, im.d_labels_stage, m * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    s.generation = 0;
    s.committed_count = 1;
    s.is_homotopy_equivalence_claim = 0;
    im.eess_comm_cfg = cfg;
    im.eess_comm_summary = s;
    im.eess_has_committed = true;
    im.eess_has_staging = false;
    out_summary = s;
    vec_add_elapsed_ns(t0, &work);
    return MOSAIC_OK;
}

mosaic_status VectorReducedEess::project_and_score(
    int n_in,
    int basis_dim_in,
    const mosaic_eess_config &cfg,
    const double *y_prev,
    const double *y_pred,
    const double *basis_colmajor,
    const double *xi_samples,
    const double *atol_vec,
    double rtol,
    double atol_scalar,
    double *out_y_candidates_opt,
    double *out_wrms_scores,
    mosaic_eess_schedule_summary &out_summary,
    mosaic_work_counters &work) noexcept {
    out_summary = mosaic_eess_schedule_summary{};
    auto &im = ws_.impl();
    if (n_in != cfg.dim || basis_dim_in != cfg.basis_dim || !validate_eess_cfg(cfg, im.max_dim) ||
        y_prev == nullptr || y_pred == nullptr || basis_colmajor == nullptr ||
        xi_samples == nullptr || out_wrms_scores == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!std::isfinite(rtol) || rtol < 0.0 || !std::isfinite(atol_scalar) || atol_scalar < 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (atol_vec == nullptr && rtol == 0.0 && atol_scalar == 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t n = static_cast<std::size_t>(cfg.dim);
    const std::size_t d = static_cast<std::size_t>(cfg.basis_dim);
    const std::size_t m = static_cast<std::size_t>(cfg.n_samples);
    if (!host_all_finite_d(y_prev, n) || !host_all_finite_d(y_pred, n) ||
        !host_all_finite_d(basis_colmajor, n * d) || !host_all_finite_d(xi_samples, m * d) ||
        (atol_vec != nullptr && !host_all_positive_finite_d(atol_vec, n))) {
        im.eess_has_staging = false;
        return MOSAIC_INVALID_ARGUMENT;
    }

    const auto t0 = std::chrono::steady_clock::now();
    // Write ONLY to staging buffers; NEVER mutate committed buffers here!
    uint64_t h2d = 0u;
    if (cudaMemcpyAsync(im.d_yprev, y_prev, n * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_ypred_stage, y_pred, n * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_q_stage, basis_colmajor, n * d * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_xi_stage, xi_samples, m * d * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess) {
        im.eess_has_staging = false;
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    h2d += static_cast<uint64_t>((2u * n + n * d + m * d) * sizeof(double));
    const double *d_atol = nullptr;
    if (atol_vec != nullptr) {
        if (cudaMemcpyAsync(im.d_atol_vec, atol_vec, n * sizeof(double), cudaMemcpyHostToDevice,
                            im.compute_stream) != cudaSuccess) {
            im.eess_has_staging = false;
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        d_atol = im.d_atol_vec;
        h2d += static_cast<uint64_t>(n * sizeof(double));
    }
    work.cuda_h2d_bytes += h2d;

    // 1. Orthonormalize staging basis into d_r_cands[0..n*d) temporarily, then copy to d_q_stage.
    vec_mgs_orthonormalize_kernel<<<1, kVecBlockSize, 0, im.compute_stream>>>(
        cfg.dim, cfg.basis_dim, im.d_q_stage, im.d_r_cands, im.d_ortho_err, im.d_eess_status);
    if (cudaMemcpyAsync(im.d_q_stage, im.d_r_cands, n * d * sizeof(double), cudaMemcpyDeviceToDevice,
                        im.compute_stream) != cudaSuccess) {
        im.eess_has_staging = false;
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    // 2. Lift y_k = y_pred + Q xi_k
    dim3 lift_grid(static_cast<unsigned>((n + 255u) / 256u), static_cast<unsigned>(m));
    vec_eess_lift_kernel<<<lift_grid, kVecBlockSize, 0, im.compute_stream>>>(
        cfg.dim, cfg.basis_dim, cfg.n_samples, im.d_ypred_stage, im.d_q_stage, im.d_xi_stage,
        im.d_y_cands);
    // 3. Evaluate exact FP64 Brusselator 1D BDF1 discrete residual WRMS score.
    vec_eess_brusselator_score_kernel<<<static_cast<unsigned>(m), kVecBlockSize, 0, im.compute_stream>>>(
        cfg.dim, cfg.n_samples, cfg.h, cfg.bparams.alpha, cfg.bparams.A, cfg.bparams.B, rtol,
        d_atol, atol_scalar, im.d_yprev, im.d_y_cands, im.d_r_cands, im.d_scores_stage);
    // 4. GF(2) Vietoris-Rips H0/H1 summary strictly as scheduling hint.
    vec_vr_persistence_kernel<<<1, 32, 0, im.compute_stream>>>(
        cfg.n_samples, cfg.basis_dim, cfg.radius, cfg.capacity, im.d_xi_stage, im.d_scores_stage,
        im.d_ortho_err, im.d_labels_stage, im.d_summary_stage);

    work.cuda_kernel_launches += 4u;
    work.topology_evals += 1u;
    work.eess_candidate_evals += static_cast<uint64_t>(m);
    work.rhs_evals += static_cast<uint64_t>(m);
    work.residual_evals += static_cast<uint64_t>(m);

    int st_flag = 1;
    mosaic_eess_schedule_summary s{};
    uint64_t d2h = static_cast<uint64_t>(sizeof(int) + sizeof(s));
    if (cudaMemcpyAsync(&st_flag, im.d_eess_status, sizeof(int), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(&s, im.d_summary_stage, sizeof(s), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
        im.eess_has_staging = false;
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    if (st_flag != 0) {
        work.cuda_d2h_bytes += d2h;
        vec_add_elapsed_ns(t0, &work);
        im.eess_has_staging = false;
        return MOSAIC_NUMERICAL_FAILURE;
    }
    if (cudaMemcpyAsync(out_wrms_scores, im.d_scores_stage, m * sizeof(double), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess) {
        im.eess_has_staging = false;
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    d2h += static_cast<uint64_t>(m * sizeof(double));
    if (out_y_candidates_opt != nullptr) {
        if (cudaMemcpyAsync(out_y_candidates_opt, im.d_y_cands, m * n * sizeof(double),
                            cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess) {
            im.eess_has_staging = false;
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        d2h += static_cast<uint64_t>(m * n * sizeof(double));
    }
    if (cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
        im.eess_has_staging = false;
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += d2h;
    vec_add_elapsed_ns(t0, &work);
    s.generation = im.eess_has_committed ? (im.eess_comm_summary.generation + 1) : 1;
    s.committed_count = im.eess_comm_summary.committed_count;
    s.is_homotopy_equivalence_claim = 0;
    im.eess_stage_cfg = cfg;
    im.eess_stage_summary = s;
    im.eess_has_staging = true;
    out_summary = s;
    return MOSAIC_OK;
}

mosaic_status VectorReducedEess::project_vectors(
    std::size_t dim,
    std::size_t basis_dim,
    const double *y_pred,
    const double *y_samples_colmajor,
    std::size_t n_samples,
    double *out_xi_samples,
    double &out_ortho_err_max,
    mosaic_work_counters &work) noexcept {
    out_ortho_err_max = std::numeric_limits<double>::quiet_NaN();
    auto &im = ws_.impl();
    if (!im.eess_has_committed || y_pred == nullptr || y_samples_colmajor == nullptr ||
        out_xi_samples == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (dim != static_cast<std::size_t>(im.eess_comm_cfg.dim) ||
        basis_dim != static_cast<std::size_t>(im.eess_comm_cfg.basis_dim) ||
        n_samples < 1u || n_samples > MOSAIC_VECTOR_MAX_SAMPLES) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!host_all_finite_d(y_pred, dim) || !host_all_finite_d(y_samples_colmajor, n_samples * dim)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(im.d_ypred_new, y_pred, dim * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_y_cands, y_samples_colmajor, n_samples * dim * sizeof(double),
                        cudaMemcpyHostToDevice, im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<uint64_t>((dim + n_samples * dim) * sizeof(double));
    vec_eess_project_kernel<<<1, kVecBlockSize, 0, im.compute_stream>>>(
        static_cast<int>(dim), static_cast<int>(basis_dim), static_cast<int>(n_samples),
        im.d_q_comm, im.d_ypred_new, im.d_y_cands, im.d_xi_work, im.d_ortho_err);
    work.cuda_kernel_launches += 1u;

    if (cudaMemcpyAsync(out_xi_samples, im.d_xi_work, n_samples * basis_dim * sizeof(double),
                        cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(&out_ortho_err_max, im.d_ortho_err, sizeof(double), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<uint64_t>((n_samples * basis_dim + 1u) * sizeof(double));
    vec_add_elapsed_ns(t0, &work);
    return (std::isfinite(out_ortho_err_max) && out_ortho_err_max <= 1.0e-12)
               ? MOSAIC_OK
               : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status VectorReducedEess::commit_or_rollback(
    bool solver_accepted,
    double scaled_residual,
    double tol,
    const double *y_pred_new_opt,
    bool transport_basis,
    mosaic_eess_schedule_summary &out_summary,
    mosaic_work_counters &work) noexcept {
    auto &im = ws_.impl();
    const bool allow_commit =
        im.eess_has_staging && solver_accepted &&
        std::isfinite(scaled_residual) && scaled_residual >= 0.0 &&
        std::isfinite(tol) && tol > 0.0 && scaled_residual <= tol &&
        im.eess_stage_summary.valid != 0 &&
        im.eess_comm_summary.generation < std::numeric_limits<int32_t>::max();
    if (!allow_commit) {
        // Strict rollback: discard staging; committed buffers untouched byte-for-byte.
        im.eess_has_staging = false;
        out_summary = im.eess_comm_summary;
        out_summary.is_homotopy_equivalence_claim = 0;
        return MOSAIC_OK;
    }
    const std::size_t n = static_cast<std::size_t>(im.eess_stage_cfg.dim);
    const std::size_t d = static_cast<std::size_t>(im.eess_stage_cfg.basis_dim);
    const std::size_t m = static_cast<std::size_t>(im.eess_stage_cfg.n_samples);

    const auto t0 = std::chrono::steady_clock::now();
    const bool do_transport = (transport_basis && y_pred_new_opt != nullptr);
    if (do_transport) {
        if (!host_all_finite_d(y_pred_new_opt, n)) {
            im.eess_has_staging = false;
            out_summary = im.eess_comm_summary;
            out_summary.is_homotopy_equivalence_claim = 0;
            return MOSAIC_NUMERICAL_FAILURE;
        }
        if (cudaMemcpyAsync(im.d_ypred_new, y_pred_new_opt, n * sizeof(double),
                            cudaMemcpyHostToDevice, im.compute_stream) != cudaSuccess) {
            im.eess_has_staging = false;
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_h2d_bytes += static_cast<uint64_t>(n * sizeof(double));
        // Compute transported xi into scratch d_xi_work and validate finiteness BEFORE mutating committed state!
        vec_eess_transport_xi_kernel<<<1, kVecBlockSize, 0, im.compute_stream>>>(
            static_cast<int>(n), static_cast<int>(d), static_cast<int>(m), im.d_q_stage,
            im.d_ypred_stage, im.d_ypred_new, im.d_xi_stage, im.d_xi_work, im.d_eess_status);
        work.cuda_kernel_launches += 1u;
        int tr_fail = 1;
        if (cudaMemcpyAsync(&tr_fail, im.d_eess_status, sizeof(int), cudaMemcpyDeviceToHost,
                            im.compute_stream) != cudaSuccess ||
            cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
            im.eess_has_staging = false;
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_d2h_bytes += static_cast<uint64_t>(sizeof(int));
        if (tr_fail != 0) {
            im.eess_has_staging = false;
            out_summary = im.eess_comm_summary;
            out_summary.is_homotopy_equivalence_claim = 0;
            vec_add_elapsed_ns(t0, &work);
            return MOSAIC_NUMERICAL_FAILURE;
        }
    }
    if (cudaMemcpyAsync(im.d_ypred_comm, do_transport ? im.d_ypred_new : im.d_ypred_stage,
                        n * sizeof(double), cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_xi_comm, do_transport ? im.d_xi_work : im.d_xi_stage,
                        m * d * sizeof(double), cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_q_comm, im.d_q_stage, n * d * sizeof(double),
                        cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_scores_comm, im.d_scores_stage, m * sizeof(double),
                        cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(im.d_labels_comm, im.d_labels_stage, m * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
        im.eess_has_staging = false;
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }

    const int32_t next_gen = im.eess_comm_summary.generation + 1;
    const int32_t next_cnt = im.eess_comm_summary.committed_count + 1;
    im.eess_comm_cfg = im.eess_stage_cfg;
    im.eess_comm_summary = im.eess_stage_summary;
    im.eess_comm_summary.generation = next_gen;
    im.eess_comm_summary.committed_count = next_cnt;
    im.eess_comm_summary.is_homotopy_equivalence_claim = 0;
    im.eess_has_committed = true;
    im.eess_has_staging = false;
    out_summary = im.eess_comm_summary;
    vec_add_elapsed_ns(t0, &work);
    return MOSAIC_OK;
}

mosaic_status VectorReducedEess::get_committed_snapshot(
    double *out_basis_colmajor_opt,
    double *out_y_pred_opt,
    double *out_xi_samples_opt,
    double *out_scores_opt,
    int32_t *out_labels_opt,
    mosaic_eess_schedule_summary &out_summary,
    mosaic_work_counters &work) noexcept {
    auto &im = ws_.impl();
    out_summary = im.eess_comm_summary;
    out_summary.is_homotopy_equivalence_claim = 0;
    if (!im.eess_has_committed) return MOSAIC_INVALID_ARGUMENT;
    const std::size_t n = static_cast<std::size_t>(im.eess_comm_cfg.dim);
    const std::size_t d = static_cast<std::size_t>(im.eess_comm_cfg.basis_dim);
    const std::size_t m = static_cast<std::size_t>(im.eess_comm_cfg.n_samples);
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t d2h = 0u;
    if (out_basis_colmajor_opt != nullptr) {
        if (cudaMemcpyAsync(out_basis_colmajor_opt, im.d_q_comm, n * d * sizeof(double),
                            cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess) {
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        d2h += static_cast<uint64_t>(n * d * sizeof(double));
    }
    if (out_y_pred_opt != nullptr) {
        if (cudaMemcpyAsync(out_y_pred_opt, im.d_ypred_comm, n * sizeof(double),
                            cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess) {
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        d2h += static_cast<uint64_t>(n * sizeof(double));
    }
    if (out_xi_samples_opt != nullptr) {
        if (cudaMemcpyAsync(out_xi_samples_opt, im.d_xi_comm, m * d * sizeof(double),
                            cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess) {
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        d2h += static_cast<uint64_t>(m * d * sizeof(double));
    }
    if (out_scores_opt != nullptr) {
        if (cudaMemcpyAsync(out_scores_opt, im.d_scores_comm, m * sizeof(double),
                            cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess) {
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        d2h += static_cast<uint64_t>(m * sizeof(double));
    }
    if (out_labels_opt != nullptr) {
        if (cudaMemcpyAsync(out_labels_opt, im.d_labels_comm, m * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess) {
            im.drain_stream_on_error(im.compute_stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        d2h += static_cast<uint64_t>(m * sizeof(int32_t));
    }
    if (cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += d2h;
    vec_add_elapsed_ns(t0, &work);
    return MOSAIC_OK;
}

// =============================================================================
// VectorMultiLaneHomotopy
// =============================================================================

mosaic_status VectorMultiLaneHomotopy::continue_path(
    const mosaic_homotopy_config &cfg,
    const double *y_init,
    double *y_final_out,
    mosaic_homotopy_result &result_out,
    mosaic_work_counters &work) noexcept {
    result_out = mosaic_homotopy_result{};
    result_out.status = MOSAIC_INVALID_ARGUMENT;
    auto &im = ws_.impl();

    if (y_init == nullptr || y_final_out == nullptr) return MOSAIC_INVALID_ARGUMENT;
    if (cfg.dim < 2 || static_cast<std::size_t>(cfg.dim) > im.max_dim) return MOSAIC_INVALID_ARGUMENT;
    if (cfg.max_steps < 1 || cfg.max_steps > 256 || cfg.max_corrector_iters < 1 ||
        cfg.max_corrector_iters > 64) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (cfg.lane < MOSAIC_HOMOTOPY_REGULAR_NEWTON || cfg.lane > MOSAIC_HOMOTOPY_FUNCTION_ONLY) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (cfg.model_id != MOSAIC_HOMOTOPY_MODEL_BRUSSELATOR_1D &&
        cfg.model_id != MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (cfg.model_id == MOSAIC_HOMOTOPY_MODEL_BRUSSELATOR_1D &&
        ((cfg.dim % 2) != 0 || !validate_brusselator_params(cfg.bparams))) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (cfg.model_id == MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD &&
        (!std::isfinite(cfg.eps) || cfg.eps < 0.0)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!std::isfinite(cfg.ds) || cfg.ds <= 0.0 ||
        !std::isfinite(cfg.lambda_start) || !std::isfinite(cfg.lambda_target) ||
        !std::isfinite(cfg.tol) || cfg.tol <= 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }

    // Strict derivative permission gate BEFORE any kernel launch or RHS evaluation!
    if ((cfg.lane == MOSAIC_HOMOTOPY_REGULAR_NEWTON ||
         cfg.lane == MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD) &&
        cfg.derivative_policy == MOSAIC_DERIV_FORBIDDEN) {
        result_out.status = MOSAIC_PERMISSION_DENIED;
        return MOSAIC_PERMISSION_DENIED;
    }

    const std::size_t n = static_cast<std::size_t>(cfg.dim);
    if (!host_all_finite_d(y_init, n)) return MOSAIC_INVALID_ARGUMENT;
    double y_avg = 0.0;
    double y_max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        y_avg += y_init[i];
        y_max_abs = std::max(y_max_abs, std::fabs(y_init[i]));
    }
    y_avg /= static_cast<double>(n);

    const auto t0 = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(im.d_h_y, y_init, n * sizeof(double), cudaMemcpyHostToDevice,
                        im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        result_out.status = MOSAIC_INTERNAL_ERROR;
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<uint64_t>(n * sizeof(double));

    const unsigned eval_items =
        (cfg.model_id == MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD) ? static_cast<unsigned>(n)
                                                             : static_cast<unsigned>(n / 2u);
    const unsigned grid_eval = (eval_items + 255u) / 256u;
    const unsigned grid_n = static_cast<unsigned>((n + 255u) / 256u);

    auto eval_f_and_norm = [&](const double *d_y, double lam, double &out_norm) -> bool {
        vec_homotopy_eval_f_kernel<<<grid_eval, kVecBlockSize, 0, im.compute_stream>>>(
            cfg.dim, cfg.model_id, lam, cfg.eps, cfg.bparams.alpha, cfg.bparams.A, d_y, im.d_h_r);
        vec_homotopy_inf_norm_kernel<<<1, kVecBlockSize, 0, im.compute_stream>>>(
            cfg.dim, im.d_h_r, &im.d_h_ctrl->max_res);
        work.cuda_kernel_launches += 2u;
        work.rhs_evals += 1u;
        work.residual_evals += 1u;
        if (cudaMemcpyAsync(&out_norm, &im.d_h_ctrl->max_res, sizeof(double),
                            cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess ||
            cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
            return false;
        }
        work.cuda_d2h_bytes += sizeof(double);
        return true;
    };

    auto solve_banded = [&](int bordered, double lam, double tlam_val, double beta_val,
                            int rhs_neg_f, int rhs_zero, const double *d_y_at,
                            double &out_dlam, int &out_fail) -> bool {
        vec_homotopy_banded_solve_kernel<<<1, 1, 0, im.compute_stream>>>(
            cfg.dim, cfg.model_id, bordered, cfg.eps, lam, cfg.bparams.alpha, cfg.bparams.A,
            tlam_val, beta_val, rhs_neg_f, rhs_zero, d_y_at, im.d_h_r, im.d_h_ty, im.d_h_band_u,
            im.d_h_c, im.d_h_rb, im.d_h_rhs, im.d_h_dx, &im.d_h_ctrl->lin_err, &im.d_h_ctrl->failed);
        work.cuda_kernel_launches += 1u;
        work.jacobian_evals += 1u;
        work.linear_factorizations += 1u;
        work.linear_solves += 1u;
        if (cudaMemcpyAsync(&out_fail, &im.d_h_ctrl->failed, sizeof(int),
                            cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess ||
            cudaMemcpyAsync(&out_dlam, &im.d_h_ctrl->lin_err, sizeof(double),
                            cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess ||
            cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
            return false;
        }
        work.cuda_d2h_bytes += static_cast<uint64_t>(sizeof(int) + sizeof(double));
        return true;
    };

    double lambda = cfg.lambda_start;
    double max_res = 0.0;
    double min_align = 1.0;
    double dl_init = 0.0;
    double dl_final = 0.0;
    int steps = 0;
    int turning = 0;
    int reached = 0;
    mosaic_status final_status = MOSAIC_NUMERICAL_FAILURE;

    // -------------------------------------------------------------------------
    // Lane 0: Regular damped Newton continuation
    // -------------------------------------------------------------------------
    if (cfg.lane == MOSAIC_HOMOTOPY_REGULAR_NEWTON) {
        const double dir = (cfg.lambda_target >= cfg.lambda_start) ? 1.0 : -1.0;
        for (int s = 0; s < cfg.max_steps; ++s) {
            const double rem = std::fabs(cfg.lambda_target - lambda);
            if (s > 0 && rem <= 1.0e-14) {
                reached = 1;
                break;
            }
            const double step_lam = (s == 0) ? 0.0 : dir * std::min(cfg.ds, rem);
            const double lam_next = lambda + step_lam;
            bool conv = false;
            double cur_res = std::numeric_limits<double>::infinity();
            for (int it = 0; it < cfg.max_corrector_iters; ++it) {
                if (!eval_f_and_norm(im.d_h_y, lam_next, cur_res)) {
                    im.drain_stream_on_error(im.compute_stream, &work);
                    result_out.status = MOSAIC_INTERNAL_ERROR;
                    return MOSAIC_INTERNAL_ERROR;
                }
                if (std::isfinite(cur_res) && cur_res <= cfg.tol) {
                    conv = true;
                    break;
                }
                double dummy_dl = 0.0;
                int fail = 1;
                if (!solve_banded(0, lam_next, 0.0, 0.0, 1, 0, im.d_h_y, dummy_dl, fail)) {
                    im.drain_stream_on_error(im.compute_stream, &work);
                    result_out.status = MOSAIC_INTERNAL_ERROR;
                    return MOSAIC_INTERNAL_ERROR;
                }
                if (fail != 0) break;
                work.newton_iterations += 1u;
                // Simple backtracking damping if step does not reduce residual.
                double alpha_ls = 1.0;
                bool ls_ok = false;
                for (int ls = 0; ls < 6; ++ls) {
                    vec_homotopy_axpy_kernel<<<grid_n, kVecBlockSize, 0, im.compute_stream>>>(
                        cfg.dim, alpha_ls, im.d_h_dx, im.d_h_y, im.d_h_y_trial);
                    work.cuda_kernel_launches += 1u;
                    double trial_res = std::numeric_limits<double>::infinity();
                    if (!eval_f_and_norm(im.d_h_y_trial, lam_next, trial_res)) {
                        im.drain_stream_on_error(im.compute_stream, &work);
                        result_out.status = MOSAIC_INTERNAL_ERROR;
                        return MOSAIC_INTERNAL_ERROR;
                    }
                    if (std::isfinite(trial_res) && (trial_res < cur_res || trial_res <= cfg.tol)) {
                        if (cudaMemcpyAsync(im.d_h_y, im.d_h_y_trial, n * sizeof(double),
                                            cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess) {
                            im.drain_stream_on_error(im.compute_stream, &work);
                            result_out.status = MOSAIC_INTERNAL_ERROR;
                            return MOSAIC_INTERNAL_ERROR;
                        }
                        cur_res = trial_res;
                        ls_ok = true;
                        break;
                    }
                    alpha_ls *= 0.5;
                }
                if (!ls_ok) break;
                if (cur_res <= cfg.tol) {
                    conv = true;
                    break;
                }
            }
            if (!conv) {
                ++work.fallbacks;
                final_status = MOSAIC_NUMERICAL_FAILURE;
                break;
            }
            lambda = lam_next;
            max_res = cur_res;
            if (s > 0) {
                ++steps;
                work.homotopy_step_evals += 1u;
            }
            if (std::fabs(cfg.lambda_target - lambda) <= 1.0e-14) {
                reached = 1;
                final_status = MOSAIC_OK;
                break;
            }
        }
        if (reached) final_status = MOSAIC_OK;
    }
    // -------------------------------------------------------------------------
    // Lane 1: RMS-metric pseudo-arclength continuation (tracks around simple fold!)
    // -------------------------------------------------------------------------
    else if (cfg.lane == MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD) {
        // Polish starting point at fixed lambda_start so initial tangent sits on curve.
        double cur_res = 0.0;
        for (int it = 0; it < cfg.max_corrector_iters; ++it) {
            if (!eval_f_and_norm(im.d_h_y, lambda, cur_res)) {
                im.drain_stream_on_error(im.compute_stream, &work);
                result_out.status = MOSAIC_INTERNAL_ERROR;
                return MOSAIC_INTERNAL_ERROR;
            }
            if (std::isfinite(cur_res) && cur_res <= cfg.tol) break;
            double dummy_dl = 0.0;
            int fail = 1;
            if (!solve_banded(0, lambda, 0.0, 0.0, 1, 0, im.d_h_y, dummy_dl, fail) || fail != 0) {
                ++work.fallbacks;
                result_out.status = MOSAIC_NUMERICAL_FAILURE;
                vec_add_elapsed_ns(t0, &work);
                return MOSAIC_NUMERICAL_FAILURE;
            }
            work.newton_iterations += 1u;
            vec_homotopy_axpy_kernel<<<grid_n, kVecBlockSize, 0, im.compute_stream>>>(
                cfg.dim, 1.0, im.d_h_dx, im.d_h_y, im.d_h_y);
            work.cuda_kernel_launches += 1u;
        }
        if (!std::isfinite(cur_res) || cur_res > cfg.tol) {
            ++work.fallbacks;
            result_out.status = MOSAIC_NUMERICAL_FAILURE;
            vec_add_elapsed_ns(t0, &work);
            return MOSAIC_NUMERICAL_FAILURE;
        }

        // Initial tangent direction: negative lambda on negative fold branch so path tracks into fold.
        double tlam_prev = (cfg.model_id == MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD && y_avg < 0.0)
                               ? -1.0
                               : ((cfg.lambda_target >= cfg.lambda_start) ? 1.0 : -1.0);
        if (cudaMemsetAsync(im.d_h_ty_prev, 0, n * sizeof(double), im.compute_stream) != cudaSuccess ||
            cudaMemsetAsync(im.d_h_ty, 0, n * sizeof(double), im.compute_stream) != cudaSuccess) {
            im.drain_stream_on_error(im.compute_stream, &work);
            result_out.status = MOSAIC_INTERNAL_ERROR;
            return MOSAIC_INTERNAL_ERROR;
        }

        auto compute_tangent = [&](const double *d_y_at, double lam_at, int has_prev,
                                   double &out_tlam, double &out_align) -> bool {
            double raw_tlam = 0.0;
            int fail = 1;
            if (!solve_banded(1, lam_at, tlam_prev, 1.0, 0, 1, d_y_at, raw_tlam, fail)) {
                return false;
            }
            if (fail != 0) {
                out_align = -1.0;
                return true;
            }
            if (cudaMemcpyAsync(im.d_h_ty, im.d_h_dx, n * sizeof(double),
                                cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess) {
                return false;
            }
            vec_homotopy_normalize_tangent_kernel<<<1, kVecBlockSize, 0, im.compute_stream>>>(
                cfg.dim, im.d_h_ty, raw_tlam, im.d_h_ty_prev, tlam_prev, has_prev,
                &im.d_h_ctrl->lin_err, &im.d_h_ctrl->det_2x2);
            work.cuda_kernel_launches += 1u;
            if (cudaMemcpyAsync(&out_tlam, &im.d_h_ctrl->lin_err, sizeof(double),
                                cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess ||
                cudaMemcpyAsync(&out_align, &im.d_h_ctrl->det_2x2, sizeof(double),
                                cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess ||
                cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
                return false;
            }
            work.cuda_d2h_bytes += static_cast<uint64_t>(2u * sizeof(double));
            return true;
        };

        double tlam = tlam_prev;
        double align0 = 1.0;
        if (!compute_tangent(im.d_h_y, lambda, 0, tlam, align0)) {
            im.drain_stream_on_error(im.compute_stream, &work);
            result_out.status = MOSAIC_INTERNAL_ERROR;
            return MOSAIC_INTERNAL_ERROR;
        }
        if (align0 <= 0.0) {
            ++work.fallbacks;
            result_out.status = MOSAIC_NUMERICAL_FAILURE;
            vec_add_elapsed_ns(t0, &work);
            return MOSAIC_NUMERICAL_FAILURE;
        }
        dl_init = tlam;
        dl_final = tlam;
        double dl_nonzero_prev = (std::fabs(tlam) > 1.0e-15) ? tlam : 0.0;
        tlam_prev = tlam;
        if (cudaMemcpyAsync(im.d_h_ty_prev, im.d_h_ty, n * sizeof(double),
                            cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess) {
            im.drain_stream_on_error(im.compute_stream, &work);
            result_out.status = MOSAIC_INTERNAL_ERROR;
            return MOSAIC_INTERNAL_ERROR;
        }

        double ds_cur = cfg.ds;
        const bool expect_fold_climb =
            (cfg.model_id == MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD && y_avg < 0.0 &&
             cfg.lambda_target >= cfg.lambda_start);

        for (int s = 0; s < cfg.max_steps; ++s) {
            // Save base point (y_base, lam_base).
            if (cudaMemcpyAsync(im.d_h_y_base, im.d_h_y, n * sizeof(double),
                                cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess) {
                im.drain_stream_on_error(im.compute_stream, &work);
                result_out.status = MOSAIC_INTERNAL_ERROR;
                return MOSAIC_INTERNAL_ERROR;
            }
            const double lam_base = lambda;

            // Predictor step.
            vec_homotopy_axpy_kernel<<<grid_n, kVecBlockSize, 0, im.compute_stream>>>(
                cfg.dim, ds_cur, im.d_h_ty, im.d_h_y_base, im.d_h_y_trial);
            work.cuda_kernel_launches += 1u;
            double lam_trial = lam_base + ds_cur * tlam;

            bool conv = false;
            double res_f = std::numeric_limits<double>::infinity();
            double res_g = std::numeric_limits<double>::infinity();
            for (int it = 0; it < cfg.max_corrector_iters; ++it) {
                if (!eval_f_and_norm(im.d_h_y_trial, lam_trial, res_f)) {
                    im.drain_stream_on_error(im.compute_stream, &work);
                    result_out.status = MOSAIC_INTERNAL_ERROR;
                    return MOSAIC_INTERNAL_ERROR;
                }
                // Compute g = (1/n) * ty^T (y_trial - y_base) + tlam * (lam_trial - lam_base) - ds_cur
                vec_homotopy_axpy_kernel<<<grid_n, kVecBlockSize, 0, im.compute_stream>>>(
                    cfg.dim, -1.0, im.d_h_y_base, im.d_h_y_trial, im.d_h_tmp);
                vec_homotopy_rms_dot_kernel<<<1, kVecBlockSize, 0, im.compute_stream>>>(
                    cfg.dim, im.d_h_ty, im.d_h_tmp, &im.d_h_ctrl->det_2x2);
                work.cuda_kernel_launches += 2u;
                double ty_dot = 0.0;
                if (cudaMemcpyAsync(&ty_dot, &im.d_h_ctrl->det_2x2, sizeof(double),
                                    cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess ||
                    cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
                    im.drain_stream_on_error(im.compute_stream, &work);
                    result_out.status = MOSAIC_INTERNAL_ERROR;
                    return MOSAIC_INTERNAL_ERROR;
                }
                work.cuda_d2h_bytes += sizeof(double);
                res_g = ty_dot + tlam * (lam_trial - lam_base) - ds_cur;
                if (std::isfinite(res_f) && std::isfinite(res_g) &&
                    res_f <= cfg.tol && std::fabs(res_g) <= cfg.tol) {
                    conv = true;
                    break;
                }
                double dlam_step = 0.0;
                int fail = 1;
                if (!solve_banded(1, lam_trial, tlam, -res_g, 1, 0, im.d_h_y_trial,
                                  dlam_step, fail)) {
                    im.drain_stream_on_error(im.compute_stream, &work);
                    result_out.status = MOSAIC_INTERNAL_ERROR;
                    return MOSAIC_INTERNAL_ERROR;
                }
                if (fail != 0) break;
                work.newton_iterations += 1u;
                vec_homotopy_axpy_kernel<<<grid_n, kVecBlockSize, 0, im.compute_stream>>>(
                    cfg.dim, 1.0, im.d_h_dx, im.d_h_y_trial, im.d_h_y_trial);
                work.cuda_kernel_launches += 1u;
                lam_trial += dlam_step;
            }

            if (!conv) {
                ds_cur *= 0.5;
                if (ds_cur < 1.0e-5) {
                    ++work.fallbacks;
                    final_status = MOSAIC_NUMERICAL_FAILURE;
                    break;
                }
                continue;
            }

            // Compute new tangent and verify positive alignment with previous tangent.
            double tlam_new = 0.0;
            double align_new = -1.0;
            if (!compute_tangent(im.d_h_y_trial, lam_trial, 1, tlam_new, align_new)) {
                im.drain_stream_on_error(im.compute_stream, &work);
                result_out.status = MOSAIC_INTERNAL_ERROR;
                return MOSAIC_INTERNAL_ERROR;
            }
            if (!(align_new > 0.0)) {
                ds_cur *= 0.5;
                if (ds_cur < 1.0e-5) {
                    ++work.fallbacks;
                    final_status = MOSAIC_NUMERICAL_FAILURE;
                    break;
                }
                continue;
            }

            // Accept step!
            if (cudaMemcpyAsync(im.d_h_y, im.d_h_y_trial, n * sizeof(double),
                                cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess ||
                cudaMemcpyAsync(im.d_h_ty_prev, im.d_h_ty, n * sizeof(double),
                                cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess) {
                im.drain_stream_on_error(im.compute_stream, &work);
                result_out.status = MOSAIC_INTERNAL_ERROR;
                return MOSAIC_INTERNAL_ERROR;
            }
            if (std::fabs(tlam_new) > 1.0e-15) {
                if ((dl_nonzero_prev < 0.0 && tlam_new > 0.0) ||
                    (dl_nonzero_prev > 0.0 && tlam_new < 0.0)) {
                    turning = 1;
                }
                dl_nonzero_prev = tlam_new;
            }
            lambda = lam_trial;
            tlam_prev = tlam_new;
            tlam = tlam_new;
            dl_final = tlam_new;
            min_align = std::min(min_align, align_new);
            max_res = std::max(max_res, std::max(res_f, std::fabs(res_g)));
            ++steps;
            work.homotopy_step_evals += 1u;

            if (expect_fold_climb) {
                if (turning && lambda >= cfg.lambda_target) {
                    reached = 1;
                    final_status = MOSAIC_OK;
                    break;
                }
            } else if ((cfg.lambda_target >= cfg.lambda_start && lambda >= cfg.lambda_target) ||
                       (cfg.lambda_target < cfg.lambda_start && lambda <= cfg.lambda_target)) {
                reached = 1;
                final_status = MOSAIC_OK;
                break;
            }
            if (ds_cur < cfg.ds) ds_cur = std::min(cfg.ds, ds_cur * 1.5);
        }
    }
    // -------------------------------------------------------------------------
    // Lane 2: FUNCTION_ONLY (damped fixed-point + Anderson(m<=3); 0 derivatives!)
    // -------------------------------------------------------------------------
    else {
        const double dir = (cfg.lambda_target >= cfg.lambda_start) ? 1.0 : -1.0;
        for (int s = 0; s < cfg.max_steps; ++s) {
            const double rem = std::fabs(cfg.lambda_target - lambda);
            if (s > 0 && rem <= 1.0e-14) {
                reached = 1;
                final_status = MOSAIC_OK;
                break;
            }
            const double step_lam = (s == 0) ? 0.0 : dir * std::min(cfg.ds, rem);
            const double lam_next = lambda + step_lam;
            double omega = 0.0;
            if (cfg.model_id == MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD) {
                omega = 0.5 / std::max(1.0, y_max_abs + 2.0 * cfg.eps + 0.5);
            } else {
                const double m_cells = static_cast<double>(n / 2u);
                const double coeff = cfg.bparams.alpha * (m_cells + 1.0) * (m_cells + 1.0);
                omega = 0.25 / std::max(1.0, 2.0 * coeff + std::fabs(lam_next) + 4.0);
            }

            bool conv = false;
            double cur_res = std::numeric_limits<double>::infinity();
            int hist_len = 0;
            for (int it = 0; it < cfg.max_corrector_iters; ++it) {
                if (!eval_f_and_norm(im.d_h_y, lam_next, cur_res)) {
                    im.drain_stream_on_error(im.compute_stream, &work);
                    result_out.status = MOSAIC_INTERNAL_ERROR;
                    return MOSAIC_INTERNAL_ERROR;
                }
                if (!std::isfinite(cur_res)) break;
                if (cur_res <= cfg.tol) {
                    conv = true;
                    break;
                }
                int slot = hist_len;
                if (hist_len == 4) {
                    // Chronological non-overlapping slide so slot 3 is always newest (last = hist_len - 1).
                    for (int k = 0; k < 3; ++k) {
                        double *g_dst = im.d_h_g_hist + static_cast<std::size_t>(k) * n;
                        double *g_src = im.d_h_g_hist + static_cast<std::size_t>(k + 1) * n;
                        double *f_dst = im.d_h_f_hist + static_cast<std::size_t>(k) * n;
                        double *f_src = im.d_h_f_hist + static_cast<std::size_t>(k + 1) * n;
                        if (cudaMemcpyAsync(g_dst, g_src, n * sizeof(double),
                                            cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess ||
                            cudaMemcpyAsync(f_dst, f_src, n * sizeof(double),
                                            cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess) {
                            im.drain_stream_on_error(im.compute_stream, &work);
                            result_out.status = MOSAIC_INTERNAL_ERROR;
                            return MOSAIC_INTERNAL_ERROR;
                        }
                    }
                    slot = 3;
                } else {
                    ++hist_len;
                }
                double *d_g_slot = im.d_h_g_hist + static_cast<std::size_t>(slot) * n;
                double *d_f_slot = im.d_h_f_hist + static_cast<std::size_t>(slot) * n;
                vec_homotopy_fp_update_kernel<<<grid_n, kVecBlockSize, 0, im.compute_stream>>>(
                    cfg.dim, omega, im.d_h_y, im.d_h_r, d_g_slot);
                if (cudaMemcpyAsync(d_f_slot, im.d_h_r, n * sizeof(double),
                                    cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess) {
                    im.drain_stream_on_error(im.compute_stream, &work);
                    result_out.status = MOSAIC_INTERNAL_ERROR;
                    return MOSAIC_INTERNAL_ERROR;
                }
                work.cuda_kernel_launches += 1u;

                if (hist_len == 1) {
                    if (cudaMemcpyAsync(im.d_h_y, d_g_slot, n * sizeof(double),
                                        cudaMemcpyDeviceToDevice, im.compute_stream) != cudaSuccess) {
                        im.drain_stream_on_error(im.compute_stream, &work);
                        result_out.status = MOSAIC_INTERNAL_ERROR;
                        return MOSAIC_INTERNAL_ERROR;
                    }
                } else {
                    // Solve tiny constrained Anderson min ||sum c_j f_j||^2 s.t. sum c_j = 1.
                    const int m_aa = hist_len - 1;  // <= 3
                    double F[4][4] = {};
                    for (int a = 0; a < hist_len; ++a) {
                        const double *fa = im.d_h_f_hist + static_cast<std::size_t>(a) * n;
                        for (int b = a; b < hist_len; ++b) {
                            const double *fb = im.d_h_f_hist + static_cast<std::size_t>(b) * n;
                            vec_homotopy_rms_dot_kernel<<<1, kVecBlockSize, 0, im.compute_stream>>>(
                                cfg.dim, fa, fb, &im.d_h_ctrl->det_2x2);
                            work.cuda_kernel_launches += 1u;
                            double val = 0.0;
                            if (cudaMemcpyAsync(&val, &im.d_h_ctrl->det_2x2, sizeof(double),
                                                cudaMemcpyDeviceToHost, im.compute_stream) != cudaSuccess ||
                                cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
                                im.drain_stream_on_error(im.compute_stream, &work);
                                result_out.status = MOSAIC_INTERNAL_ERROR;
                                return MOSAIC_INTERNAL_ERROR;
                            }
                            work.cuda_d2h_bytes += sizeof(double);
                            F[a][b] = F[b][a] = val;
                        }
                    }
                    // Difference formulation: df_k = f_{k+1} - f_k, solve min ||f_{h-1} - dF * gamma||.
                    const int last = hist_len - 1;
                    double G[4][4] = {};
                    double rhs[4] = {};
                    double gamma[4] = {};
                    for (int a = 0; a < m_aa; ++a) {
                        rhs[a] = (F[last][a + 1] - F[last][a]);
                        for (int b = 0; b < m_aa; ++b) {
                            G[a][b] = F[a + 1][b + 1] - F[a + 1][b] - F[a][b + 1] + F[a][b];
                        }
                        G[a][a] += 1.0e-14 * std::max(1.0, F[last][last]);
                    }
                    double c[4] = {0.0, 0.0, 0.0, 0.0};
                    if (solve_small_gram(m_aa, G, rhs, gamma)) {
                        c[0] = gamma[0];
                        for (int a = 1; a < m_aa; ++a) c[a] = gamma[a] - gamma[a - 1];
                        c[last] = 1.0 - gamma[m_aa - 1];
                        double csum_abs = 0.0;
                        for (int a = 0; a < hist_len; ++a) csum_abs += std::fabs(c[a]);
                        if (!std::isfinite(csum_abs) || csum_abs > 10.0) {
                            for (int a = 0; a < hist_len; ++a) c[a] = (a == last) ? 1.0 : 0.0;
                        }
                    } else {
                        c[last] = 1.0;
                    }
                    vec_homotopy_anderson_combine_kernel<<<grid_n, kVecBlockSize, 0, im.compute_stream>>>(
                        cfg.dim, hist_len, c[0], c[1], c[2], c[3], im.d_h_g_hist, im.d_h_y);
                    work.cuda_kernel_launches += 1u;
                }
            }
            if (!conv) {
                ++work.fallbacks;
                final_status = MOSAIC_NUMERICAL_FAILURE;
                break;
            }
            lambda = lam_next;
            max_res = std::max(max_res, cur_res);
            if (s > 0) {
                ++steps;
                work.homotopy_step_evals += 1u;
            }
            if (std::fabs(cfg.lambda_target - lambda) <= 1.0e-14) {
                reached = 1;
                final_status = MOSAIC_OK;
                break;
            }
        }
    }

    if (cudaMemcpyAsync(y_final_out, im.d_h_y, n * sizeof(double), cudaMemcpyDeviceToHost,
                        im.compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(im.compute_stream) != cudaSuccess) {
        im.drain_stream_on_error(im.compute_stream, &work);
        result_out.status = MOSAIC_INTERNAL_ERROR;
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<uint64_t>(n * sizeof(double));
    vec_add_elapsed_ns(t0, &work);

    result_out.lambda_final = lambda;
    result_out.max_residual = max_res;
    result_out.min_alignment = min_align;
    result_out.dlambda_ds_initial = dl_init;
    result_out.dlambda_ds_final = dl_final;
    result_out.steps_taken = steps;
    result_out.turning_point_detected = turning;
    result_out.reached_target = reached;
    result_out.status = final_status;
    return final_status;
}

}  // namespace mosaic_ode::gpu
