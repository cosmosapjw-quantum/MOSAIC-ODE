#include "pde_workspace_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mosaic_ode::gpu {
namespace {

void check_cuda_rc(cudaError_t rc, const char *what) {
    if (rc != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(rc));
    }
}

__device__ __forceinline__ void brusselator_eval_cell(
    std::size_t i,
    std::size_t n_blocks,
    const double *__restrict__ y,
    double alpha,
    double A,
    double B,
    double coeff,
    double &fu,
    double &fv) {
    const double u = y[2u * i];
    const double v = y[2u * i + 1u];
    const double ul = (i == 0u) ? 1.0 : y[2u * (i - 1u)];
    const double ur = (i + 1u == n_blocks) ? 1.0 : y[2u * (i + 1u)];
    const double vl = (i == 0u) ? 3.0 : y[2u * (i - 1u) + 1u];
    const double vr = (i + 1u == n_blocks) ? 3.0 : y[2u * (i + 1u) + 1u];
    (void)alpha;
    fu = A + u * u * v - (B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
    fv = B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
}

__device__ __forceinline__ Mat2 brusselator_diag_block(
    double u,
    double v,
    double B,
    double coeff,
    double inv_h_gamma) {
    const double j00 = 2.0 * u * v - (B + 1.0) - 2.0 * coeff;
    const double j01 = u * u;
    const double j10 = B - 2.0 * u * v;
    const double j11 = -(u * u) - 2.0 * coeff;
    return {inv_h_gamma - j00, -j01, -j10, inv_h_gamma - j11};
}

__global__ void brusselator_rhs_and_tridiag_kernel(
    std::size_t n_blocks,
    const double *__restrict__ y,
    double alpha,
    double A,
    double B,
    double inv_h_gamma,
    double *__restrict__ f_out,
    Mat2 *__restrict__ L_out,
    Mat2 *__restrict__ D_out,
    Mat2 *__restrict__ U_out,
    Mat2 *__restrict__ Dinv_out,
    int *__restrict__ fallback_flag) {
    if (fallback_flag != nullptr && atomicAdd(fallback_flag, 0) != 0) return;
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;

    const double dx = 1.0 / static_cast<double>(n_blocks + 1u);
    const double coeff = alpha / (dx * dx);

    if (f_out != nullptr) {
        double fu = 0.0;
        double fv = 0.0;
        brusselator_eval_cell(i, n_blocks, y, alpha, A, B, coeff, fu, fv);
        f_out[2u * i] = fu;
        f_out[2u * i + 1u] = fv;
    }

    if (D_out != nullptr) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        const Mat2 d = brusselator_diag_block(u, v, B, coeff, inv_h_gamma);
        const Mat2 off = {-coeff, 0.0, 0.0, -coeff};
        const Mat2 zero = {0.0, 0.0, 0.0, 0.0};
        D_out[i] = d;
        L_out[i] = (i > 0u) ? off : zero;
        U_out[i] = (i + 1u < n_blocks) ? off : zero;
        Mat2 inv{};
        if (!mat2_invert(d, inv)) {
            atomicExch(fallback_flag, 1);
            inv = zero;
        }
        Dinv_out[i] = inv;
    }
}

__global__ void pcr_factor_smem_kernel(
    int n_blocks,
    const Mat2 *__restrict__ L_in,
    const Mat2 *__restrict__ D_in,
    const Mat2 *__restrict__ U_in,
    const Mat2 *__restrict__ Dinv_in,
    Mat2 *__restrict__ alpha_lvl,
    Mat2 *__restrict__ beta_lvl,
    Mat2 *__restrict__ D_final_inv,
    int *__restrict__ fallback_flag) {
    __shared__ Mat2 s_L[kPdeSmemPcrMaxBlocks];
    __shared__ Mat2 s_U[kPdeSmemPcrMaxBlocks];
    __shared__ Mat2 s_Dinv[kPdeSmemPcrMaxBlocks];
    __shared__ int s_fail;

    const int i = static_cast<int>(threadIdx.x);
    if (i == 0) {
        s_fail = atomicAdd(fallback_flag, 0);
    }
    __syncthreads();
    if (s_fail != 0) return;

    Mat2 Li{0.0, 0.0, 0.0, 0.0};
    Mat2 Di{0.0, 0.0, 0.0, 0.0};
    Mat2 Ui{0.0, 0.0, 0.0, 0.0};
    Mat2 Dinv_i{0.0, 0.0, 0.0, 0.0};
    if (i < n_blocks) {
        Li = L_in[i];
        Di = D_in[i];
        Ui = U_in[i];
        Dinv_i = Dinv_in[i];
    }

    int lvl = 0;
    for (int s = 1; s < n_blocks; s <<= 1, ++lvl) {
        if (i < n_blocks) {
            s_L[i] = Li;
            s_U[i] = Ui;
            s_Dinv[i] = Dinv_i;
        }
        __syncthreads();

        int bad = 0;
        Mat2 L_next{0.0, 0.0, 0.0, 0.0};
        Mat2 U_next{0.0, 0.0, 0.0, 0.0};
        Mat2 D_next = Di;
        Mat2 alpha{0.0, 0.0, 0.0, 0.0};
        Mat2 beta{0.0, 0.0, 0.0, 0.0};
        Mat2 Dinv_next{0.0, 0.0, 0.0, 0.0};

        if (i < n_blocks) {
            if (i >= s) {
                alpha = mat2_neg(mat2_mul(Li, s_Dinv[i - s]));
                D_next = mat2_add(D_next, mat2_mul(alpha, s_U[i - s]));
                L_next = mat2_mul(alpha, s_L[i - s]);
            }
            if (i + s < n_blocks) {
                beta = mat2_neg(mat2_mul(Ui, s_Dinv[i + s]));
                D_next = mat2_add(D_next, mat2_mul(beta, s_L[i + s]));
                U_next = mat2_mul(beta, s_U[i + s]);
            }
            const std::size_t off = static_cast<std::size_t>(lvl) * static_cast<std::size_t>(n_blocks) +
                                    static_cast<std::size_t>(i);
            alpha_lvl[off] = alpha;
            beta_lvl[off] = beta;
            if (!mat2_invert(D_next, Dinv_next)) {
                bad = 1;
            }
        }
        if (__syncthreads_or(bad)) {
            if (i == 0) atomicExch(fallback_flag, 1);
            return;
        }
        Li = L_next;
        Di = D_next;
        Ui = U_next;
        Dinv_i = Dinv_next;
        __syncthreads();
    }

    if (i < n_blocks) {
        D_final_inv[i] = Dinv_i;
    }
}

__global__ void pcr_factor_level_global_kernel(
    std::size_t n_blocks,
    std::size_t stride,
    std::size_t lvl,
    const Mat2 *__restrict__ L_in,
    const Mat2 *__restrict__ D_in,
    const Mat2 *__restrict__ U_in,
    const Mat2 *__restrict__ Dinv_in,
    Mat2 *__restrict__ L_out,
    Mat2 *__restrict__ D_out,
    Mat2 *__restrict__ U_out,
    Mat2 *__restrict__ Dinv_out,
    Mat2 *__restrict__ alpha_lvl,
    Mat2 *__restrict__ beta_lvl,
    int *__restrict__ fallback_flag) {
    if (atomicAdd(fallback_flag, 0) != 0) return;
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;

    const Mat2 Li = L_in[i];
    const Mat2 Di = D_in[i];
    const Mat2 Ui = U_in[i];

    Mat2 L_next{0.0, 0.0, 0.0, 0.0};
    Mat2 U_next{0.0, 0.0, 0.0, 0.0};
    Mat2 D_next = Di;
    Mat2 alpha{0.0, 0.0, 0.0, 0.0};
    Mat2 beta{0.0, 0.0, 0.0, 0.0};

    if (i >= stride) {
        const std::size_t lidx = i - stride;
        alpha = mat2_neg(mat2_mul(Li, Dinv_in[lidx]));
        D_next = mat2_add(D_next, mat2_mul(alpha, U_in[lidx]));
        L_next = mat2_mul(alpha, L_in[lidx]);
    }
    if (i + stride < n_blocks) {
        const std::size_t ridx = i + stride;
        beta = mat2_neg(mat2_mul(Ui, Dinv_in[ridx]));
        D_next = mat2_add(D_next, mat2_mul(beta, L_in[ridx]));
        U_next = mat2_mul(beta, U_in[ridx]);
    }

    const std::size_t off = lvl * n_blocks + i;
    alpha_lvl[off] = alpha;
    beta_lvl[off] = beta;
    L_out[i] = L_next;
    D_out[i] = D_next;
    U_out[i] = U_next;

    Mat2 inv{};
    if (!mat2_invert(D_next, inv)) {
        atomicExch(fallback_flag, 1);
        inv = {0.0, 0.0, 0.0, 0.0};
    }
    Dinv_out[i] = inv;
}

__global__ void pcr_solve_smem_kernel(
    int n_blocks,
    const Mat2 *__restrict__ alpha_lvl,
    const Mat2 *__restrict__ beta_lvl,
    const Mat2 *__restrict__ D_final_inv,
    const double *__restrict__ rhs_in,
    double *__restrict__ x_out,
    int *__restrict__ fallback_flag) {
    __shared__ double s_r0[kPdeSmemPcrMaxBlocks];
    __shared__ double s_r1[kPdeSmemPcrMaxBlocks];
    __shared__ int s_fail;

    const int i = static_cast<int>(threadIdx.x);
    if (i == 0) s_fail = atomicAdd(fallback_flag, 0);
    __syncthreads();
    if (s_fail != 0) return;

    double r0 = 0.0;
    double r1 = 0.0;
    if (i < n_blocks) {
        r0 = rhs_in[2 * i];
        r1 = rhs_in[2 * i + 1];
    }

    int lvl = 0;
    for (int s = 1; s < n_blocks; s <<= 1, ++lvl) {
        if (i < n_blocks) {
            s_r0[i] = r0;
            s_r1[i] = r1;
        }
        __syncthreads();
        if (i < n_blocks) {
            double nr0 = r0;
            double nr1 = r1;
            const std::size_t off = static_cast<std::size_t>(lvl) * static_cast<std::size_t>(n_blocks) +
                                    static_cast<std::size_t>(i);
            if (i >= s) {
                const Mat2 a = alpha_lvl[off];
                const double xr0 = s_r0[i - s];
                const double xr1 = s_r1[i - s];
                nr0 += a.a00 * xr0 + a.a01 * xr1;
                nr1 += a.a10 * xr0 + a.a11 * xr1;
            }
            if (i + s < n_blocks) {
                const Mat2 b = beta_lvl[off];
                const double xr0 = s_r0[i + s];
                const double xr1 = s_r1[i + s];
                nr0 += b.a00 * xr0 + b.a01 * xr1;
                nr1 += b.a10 * xr0 + b.a11 * xr1;
            }
            r0 = nr0;
            r1 = nr1;
        }
        __syncthreads();
    }

    if (i < n_blocks) {
        const Mat2 inv = D_final_inv[i];
        x_out[2 * i] = inv.a00 * r0 + inv.a01 * r1;
        x_out[2 * i + 1] = inv.a10 * r0 + inv.a11 * r1;
    }
}

__global__ void pcr_solve_level_global_kernel(
    std::size_t n_blocks,
    std::size_t stride,
    std::size_t lvl,
    const Mat2 *__restrict__ alpha_lvl,
    const Mat2 *__restrict__ beta_lvl,
    const double *__restrict__ rhs_in,
    double *__restrict__ rhs_out,
    int *__restrict__ fallback_flag) {
    if (atomicAdd(fallback_flag, 0) != 0) return;
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;

    double nr0 = rhs_in[2u * i];
    double nr1 = rhs_in[2u * i + 1u];
    const std::size_t off = lvl * n_blocks + i;
    if (i >= stride) {
        const Mat2 a = alpha_lvl[off];
        const std::size_t lidx = i - stride;
        const double xr0 = rhs_in[2u * lidx];
        const double xr1 = rhs_in[2u * lidx + 1u];
        nr0 += a.a00 * xr0 + a.a01 * xr1;
        nr1 += a.a10 * xr0 + a.a11 * xr1;
    }
    if (i + stride < n_blocks) {
        const Mat2 b = beta_lvl[off];
        const std::size_t ridx = i + stride;
        const double xr0 = rhs_in[2u * ridx];
        const double xr1 = rhs_in[2u * ridx + 1u];
        nr0 += b.a00 * xr0 + b.a01 * xr1;
        nr1 += b.a10 * xr0 + b.a11 * xr1;
    }
    rhs_out[2u * i] = nr0;
    rhs_out[2u * i + 1u] = nr1;
}

__global__ void pcr_solve_finalize_global_kernel(
    std::size_t n_blocks,
    const Mat2 *__restrict__ D_final_inv,
    const double *__restrict__ rhs_in,
    double *__restrict__ x_out,
    int *__restrict__ fallback_flag) {
    if (atomicAdd(fallback_flag, 0) != 0) return;
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;

    const Mat2 inv = D_final_inv[i];
    const double r0 = rhs_in[2u * i];
    const double r1 = rhs_in[2u * i + 1u];
    x_out[2u * i] = inv.a00 * r0 + inv.a01 * r1;
    x_out[2u * i + 1u] = inv.a10 * r0 + inv.a11 * r1;
}

__global__ void rodas5p_stage_state_kernel(
    std::size_t n,
    int stage,
    const DeviceTableau *__restrict__ tab,
    const double *__restrict__ y,
    const double *__restrict__ u_stages,
    double *__restrict__ stage_state,
    int *__restrict__ fallback_flag) {
    if (atomicAdd(fallback_flag, 0) != 0) return;
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    double val = y[k];
    for (int j = 0; j < stage; ++j) {
        const double aij = tab->A[stage * 8 + j];
        if (aij != 0.0) {
            val += aij * u_stages[static_cast<std::size_t>(j) * n + k];
        }
    }
    if (!isfinite(val)) {
        atomicExch(fallback_flag, 1);
    }
    stage_state[k] = val;
}

__global__ void rodas5p_stage_rhs_kernel(
    std::size_t n_blocks,
    int stage,
    double h,
    const DeviceTableau *__restrict__ tab,
    const double *__restrict__ stage_state,
    const double *__restrict__ u_stages,
    double alpha,
    double A,
    double B,
    double *__restrict__ stage_rhs,
    int *__restrict__ fallback_flag) {
    if (atomicAdd(fallback_flag, 0) != 0) return;
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;

    const std::size_t n = 2u * n_blocks;
    const double dx = 1.0 / static_cast<double>(n_blocks + 1u);
    const double coeff = alpha / (dx * dx);
    double fu = 0.0;
    double fv = 0.0;
    brusselator_eval_cell(i, n_blocks, stage_state, alpha, A, B, coeff, fu, fv);
    if (!isfinite(fu) || !isfinite(fv)) {
        atomicExch(fallback_flag, 1);
    }
    for (int j = 0; j < stage; ++j) {
        const double c_over_h = tab->C[stage * 8 + j] / h;
        if (c_over_h != 0.0) {
            fu += c_over_h * u_stages[static_cast<std::size_t>(j) * n + 2u * i];
            fv += c_over_h * u_stages[static_cast<std::size_t>(j) * n + 2u * i + 1u];
        }
    }
    stage_rhs[2u * i] = fu;
    stage_rhs[2u * i + 1u] = fv;
}

__global__ void rodas5p_stage0_bwd_reduce_kernel(
    std::size_t n_blocks,
    int blocks,
    const double *__restrict__ y_in,
    const double *__restrict__ f0,
    const double *__restrict__ u0,
    double alpha,
    double B,
    double inv_h_gamma,
    double *__restrict__ partials,
    int *__restrict__ fallback_flag) {
    double res_inf = 0.0;
    double w_inf = 0.0;
    double u_inf = 0.0;
    double f_inf = 0.0;

    if (atomicAdd(fallback_flag, 0) == 0) {
        const double dx = 1.0 / static_cast<double>(n_blocks + 1u);
        const double coeff = alpha / (dx * dx);
        const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n_blocks;
             i += stride) {
            const double u = y_in[2u * i];
            const double v = y_in[2u * i + 1u];
            const Mat2 d = brusselator_diag_block(u, v, B, coeff, inv_h_gamma);
            const double x0 = u0[2u * i];
            const double x1 = u0[2u * i + 1u];
            const double xl0 = (i > 0u) ? u0[2u * (i - 1u)] : 0.0;
            const double xl1 = (i > 0u) ? u0[2u * (i - 1u) + 1u] : 0.0;
            const double xr0 = (i + 1u < n_blocks) ? u0[2u * (i + 1u)] : 0.0;
            const double xr1 = (i + 1u < n_blocks) ? u0[2u * (i + 1u) + 1u] : 0.0;

            const double wu0 = d.a00 * x0 + d.a01 * x1 - coeff * (xl0 + xr0);
            const double wu1 = d.a10 * x0 + d.a11 * x1 - coeff * (xl1 + xr1);
            const double rhs0 = f0[2u * i];
            const double rhs1 = f0[2u * i + 1u];

            const double r0 = fabs(wu0 - rhs0);
            const double r1 = fabs(wu1 - rhs1);
            const double off_sum = ((i > 0u) ? fabs(coeff) : 0.0) +
                                   ((i + 1u < n_blocks) ? fabs(coeff) : 0.0);
            const double row0 = fabs(d.a00) + fabs(d.a01) + off_sum;
            const double row1 = fabs(d.a10) + fabs(d.a11) + off_sum;

            if (!isfinite(x0) || !isfinite(x1) || !isfinite(wu0) || !isfinite(wu1) ||
                !isfinite(rhs0) || !isfinite(rhs1) || !isfinite(r0) || !isfinite(r1) ||
                !isfinite(row0) || !isfinite(row1)) {
                atomicExch(fallback_flag, 1);
            } else {
                res_inf = fmax(res_inf, fmax(r0, r1));
                w_inf = fmax(w_inf, fmax(row0, row1));
                u_inf = fmax(u_inf, fmax(fabs(x0), fabs(x1)));
                f_inf = fmax(f_inf, fmax(fabs(rhs0), fabs(rhs1)));
            }
        }
    }

    res_inf = pde_warp_reduce_max(res_inf);
    w_inf = pde_warp_reduce_max(w_inf);
    u_inf = pde_warp_reduce_max(u_inf);
    f_inf = pde_warp_reduce_max(f_inf);

    __shared__ double smem[4][kPdeBlockSize / 32];
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    if (lane == 0) {
        smem[0][warp] = res_inf;
        smem[1][warp] = w_inf;
        smem[2][warp] = u_inf;
        smem[3][warp] = f_inf;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int kNumWarps = kPdeBlockSize / 32;
        res_inf = (lane < kNumWarps) ? smem[0][lane] : 0.0;
        w_inf = (lane < kNumWarps) ? smem[1][lane] : 0.0;
        u_inf = (lane < kNumWarps) ? smem[2][lane] : 0.0;
        f_inf = (lane < kNumWarps) ? smem[3][lane] : 0.0;
        res_inf = pde_warp_reduce_max(res_inf);
        w_inf = pde_warp_reduce_max(w_inf);
        u_inf = pde_warp_reduce_max(u_inf);
        f_inf = pde_warp_reduce_max(f_inf);
        if (lane == 0) {
            const int b = static_cast<int>(blockIdx.x);
            partials[0 * blocks + b] = res_inf;
            partials[1 * blocks + b] = w_inf;
            partials[2 * blocks + b] = u_inf;
            partials[3 * blocks + b] = f_inf;
        }
    }
}

__global__ void rodas5p_form_ynew_and_maxratio_kernel(
    std::size_t n,
    int form_ynew,
    const DeviceTableau *__restrict__ tab,
    const double *__restrict__ y_in,
    const double *__restrict__ u_stages,
    const double *__restrict__ y_new_in,
    const double *__restrict__ err_in,
    const double *__restrict__ atol_vec,
    double atol_scalar,
    double rtol,
    double *__restrict__ y_new_out,
    double *__restrict__ wrms_max_part,
    int *__restrict__ fallback_flag) {
    __shared__ int s_fail;
    if (threadIdx.x == 0) {
        s_fail = (form_ynew != 0) ? atomicAdd(fallback_flag, 0) : 0;
    }
    __syncthreads();
    if (s_fail != 0) {
        if (threadIdx.x == 0) wrms_max_part[blockIdx.x] = 0.0;
        return;
    }

    double local_max = 0.0;
    int local_bad = 0;
    int local_inf = 0;
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         k < n;
         k += stride) {
        const double yk = y_in[k];
        double ynk = 0.0;
        double ek = 0.0;
        if (form_ynew != 0) {
            ynk = yk;
            for (int j = 0; j < 8; ++j) {
                const double bj = tab->b_code[j];
                if (bj != 0.0) {
                    ynk += bj * u_stages[static_cast<std::size_t>(j) * n + k];
                }
            }
            if (!isfinite(ynk)) local_bad = 1;
            y_new_out[k] = ynk;
            ek = u_stages[7u * n + k];
        } else {
            ynk = y_new_in[k];
            ek = err_in[k];
        }
        const double atol_k = (atol_vec != nullptr) ? atol_vec[k] : atol_scalar;
        const double scale = atol_k + rtol * fmax(fabs(yk), fabs(ynk));
        if (!isfinite(yk) || !isfinite(ynk) || !isfinite(ek) ||
            !isfinite(scale) || !(scale >= 0.0)) {
            local_bad = 1;
        } else if (scale == 0.0) {
            if (ek != 0.0) local_inf = 1;
        } else {
            const double q = fabs(ek / scale);
            if (!isfinite(q)) {
                local_inf = 1;
            } else {
                local_max = fmax(local_max, q);
            }
        }
    }

    local_max = pde_warp_reduce_max(local_max);
    local_bad = pde_warp_reduce_or(local_bad);
    local_inf = pde_warp_reduce_or(local_inf);

    __shared__ double smem_max[kPdeBlockSize / 32];
    __shared__ int smem_bad[kPdeBlockSize / 32];
    __shared__ int smem_inf[kPdeBlockSize / 32];
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    if (lane == 0) {
        smem_max[warp] = local_max;
        smem_bad[warp] = local_bad;
        smem_inf[warp] = local_inf;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int kNumWarps = kPdeBlockSize / 32;
        double m = (lane < kNumWarps) ? smem_max[lane] : 0.0;
        int bflag = (lane < kNumWarps) ? smem_bad[lane] : 0;
        int iflag = (lane < kNumWarps) ? smem_inf[lane] : 0;
        m = pde_warp_reduce_max(m);
        bflag = pde_warp_reduce_or(bflag);
        iflag = pde_warp_reduce_or(iflag);
        if (lane == 0) {
            wrms_max_part[blockIdx.x] = m;
            if (bflag != 0) atomicExch(fallback_flag, 1);
            if (iflag != 0) atomicExch(fallback_flag + 1, 1);
        }
    }
}

__global__ void rodas5p_wrms_reduce_scaled_kernel(
    std::size_t n,
    int blocks,
    int use_u7,
    const double *__restrict__ y_in,
    const double *__restrict__ u_stages,
    const double *__restrict__ y_new_ptr,
    const double *__restrict__ err_in,
    const double *__restrict__ atol_vec,
    double atol_scalar,
    double rtol,
    const double *__restrict__ wrms_max_part,
    double *__restrict__ wrms_hi,
    double *__restrict__ wrms_lo,
    int *__restrict__ fallback_flag) {
    __shared__ double s_scale_r;
    __shared__ int s_skip;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    if (warp == 0) {
        double m = 0.0;
        for (int b = lane; b < blocks; b += 32) {
            m = fmax(m, wrms_max_part[b]);
        }
        m = pde_warp_reduce_max(m);
        if (lane == 0) {
            const int fb = atomicAdd(fallback_flag, 0);
            const int has_inf = atomicAdd(fallback_flag + 1, 0);
            s_scale_r = m;
            s_skip = (fb != 0 || has_inf != 0 || !(m > 0.0) || !isfinite(m)) ? 1 : 0;
        }
    }
    __syncthreads();

    if (s_skip != 0) {
        if (threadIdx.x == 0) {
            wrms_hi[blockIdx.x] = 0.0;
            wrms_lo[blockIdx.x] = 0.0;
        }
        return;
    }

    // Normal regime keeps unscaled double-double (0 ULP vs CPU long double);
    // extreme regime (|ratio| > 1e140 or < 1e-140) scales by max_r (dnrm2-style).
    const double max_r = s_scale_r;
    const bool use_scaling = (max_r > 1.0e140 || max_r < 1.0e-140);

    Dd acc{0.0, 0.0};
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         k < n;
         k += stride) {
        const double yk = y_in[k];
        const double ynk = y_new_ptr[k];
        const double ek = (use_u7 != 0) ? u_stages[7u * n + k] : err_in[k];
        const double atol_k = (atol_vec != nullptr) ? atol_vec[k] : atol_scalar;
        const double scale = atol_k + rtol * fmax(fabs(yk), fabs(ynk));
        if (scale == 0.0) continue;
        if (use_scaling) {
            const double ratio = (ek / scale) / max_r;
            acc = dd_add(acc, dd_sqr({ratio, 0.0}));
        } else {
            const Dd ratio = dd_div_scalar(ek, scale);
            acc = dd_add(acc, dd_sqr(ratio));
        }
    }

    acc = pde_warp_reduce_dd(acc);
    __shared__ double smem_hi[kPdeBlockSize / 32];
    __shared__ double smem_lo[kPdeBlockSize / 32];
    if (lane == 0) {
        smem_hi[warp] = acc.hi;
        smem_lo[warp] = acc.lo;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int kNumWarps = kPdeBlockSize / 32;
        Dd v{(lane < kNumWarps) ? smem_hi[lane] : 0.0,
             (lane < kNumWarps) ? smem_lo[lane] : 0.0};
        v = pde_warp_reduce_dd(v);
        if (lane == 0) {
            wrms_hi[blockIdx.x] = v.hi;
            wrms_lo[blockIdx.x] = v.lo;
        }
    }
}

__global__ void rodas5p_finalize_summary_kernel(
    std::size_t n,
    int bwd_blocks,
    int wrms_blocks,
    int check_bwd,
    const double *__restrict__ bwd_partials,
    const double *__restrict__ wrms_max_part,
    const double *__restrict__ wrms_hi,
    const double *__restrict__ wrms_lo,
    int *__restrict__ flags,
    PdeStepStats *__restrict__ stats_out) {
    const int lane = static_cast<int>(threadIdx.x & 31u);

    Dd total{0.0, 0.0};
    double max_r = 0.0;
    double res_inf = 0.0;
    double w_inf = 0.0;
    double u_inf = 0.0;
    double f_inf = 0.0;

    for (int b = lane; b < wrms_blocks; b += 32) {
        total = dd_add(total, {wrms_hi[b], wrms_lo[b]});
        max_r = fmax(max_r, wrms_max_part[b]);
    }
    if (check_bwd != 0 && bwd_partials != nullptr) {
        for (int b = lane; b < bwd_blocks; b += 32) {
            res_inf = fmax(res_inf, bwd_partials[0 * bwd_blocks + b]);
            w_inf = fmax(w_inf, bwd_partials[1 * bwd_blocks + b]);
            u_inf = fmax(u_inf, bwd_partials[2 * bwd_blocks + b]);
            f_inf = fmax(f_inf, bwd_partials[3 * bwd_blocks + b]);
        }
    }
    total = pde_warp_reduce_dd(total);
    max_r = pde_warp_reduce_max(max_r);
    if (check_bwd != 0 && bwd_partials != nullptr) {
        res_inf = pde_warp_reduce_max(res_inf);
        w_inf = pde_warp_reduce_max(w_inf);
        u_inf = pde_warp_reduce_max(u_inf);
        f_inf = pde_warp_reduce_max(f_inf);
    }

    if (lane != 0) return;

    const int fb = atomicAdd(flags, 0);
    const int has_inf = atomicAdd(flags + 1, 0);
    double bwd = 0.0;
    int final_fb = fb;
    if (check_bwd != 0 && fb == 0) {
        const double denom = w_inf * u_inf + f_inf;
        if (denom > 0.0) {
            bwd = res_inf / denom;
        } else {
            bwd = (res_inf == 0.0) ? 0.0 : __longlong_as_double(0x7ff0000000000000LL);
        }
        if (!isfinite(bwd) || bwd > 1.0e-11) {
            final_fb = 1;
        }
    }

    double wrms = 0.0;
    if (has_inf != 0) {
        wrms = __longlong_as_double(0x7ff0000000000000LL);
    } else if ((final_fb == 0 || check_bwd == 0) && max_r > 0.0) {
        const double dn = static_cast<double>(n);
        const double q1 = total.hi / dn;
        const Dd p = dd_two_prod(q1, dn);
        const double r = (total.hi - p.hi) - p.lo + total.lo;
        const double mean = q1 + r / dn;
        const double root = sqrt(fmax(0.0, mean));
        const bool use_scaling = (max_r > 1.0e140 || max_r < 1.0e-140);
        wrms = use_scaling ? (max_r * root) : root;
    }

    stats_out->wrms_error = wrms;
    stats_out->max_residual = 0.0;
    stats_out->linear_backward_error = bwd;
    stats_out->pcr_fallback = final_fb;
    stats_out->window_iters = 0;
    stats_out->status = (final_fb == 0) ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
    stats_out->reserved_pad = 0;
}

__global__ void brusselator_bdf1_factor_init_kernel(
    std::size_t n_blocks,
    const double *__restrict__ z_cur,
    const double *__restrict__ z_prev,
    double h,
    double alpha,
    double A,
    double B,
    double *__restrict__ rhs_out,
    Mat2 *__restrict__ L_out,
    Mat2 *__restrict__ D_out,
    Mat2 *__restrict__ U_out,
    Mat2 *__restrict__ Dinv_out,
    int *__restrict__ fallback_flag) {
    if (fallback_flag != nullptr && atomicAdd(fallback_flag, 0) != 0) return;
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;

    const double dx = 1.0 / static_cast<double>(n_blocks + 1u);
    const double coeff = alpha / (dx * dx);
    double fu = 0.0;
    double fv = 0.0;
    brusselator_eval_cell(i, n_blocks, z_cur, alpha, A, B, coeff, fu, fv);
    const double u = z_cur[2u * i];
    const double v = z_cur[2u * i + 1u];
    rhs_out[2u * i] = u - z_prev[2u * i] - h * fu;
    rhs_out[2u * i + 1u] = v - z_prev[2u * i + 1u] - h * fv;

    // Shifted matrix M = I - h * J(z_cur)
    const double j00 = 2.0 * u * v - (B + 1.0) - 2.0 * coeff;
    const double j01 = u * u;
    const double j10 = B - 2.0 * u * v;
    const double j11 = -(u * u) - 2.0 * coeff;
    const Mat2 d = {1.0 - h * j00, -h * j01, -h * j10, 1.0 - h * j11};
    const Mat2 off = {-h * coeff, 0.0, 0.0, -h * coeff};
    const Mat2 zero = {0.0, 0.0, 0.0, 0.0};
    D_out[i] = d;
    L_out[i] = (i > 0u) ? off : zero;
    U_out[i] = (i + 1u < n_blocks) ? off : zero;

    Mat2 inv{};
    if (!mat2_invert(d, inv)) {
        atomicExch(fallback_flag, 1);
        inv = zero;
    }
    Dinv_out[i] = inv;
}

__global__ void brusselator_bdf1_apply_delta_kernel(
    std::size_t n,
    const double *__restrict__ delta,
    double *__restrict__ z_inout,
    int *__restrict__ fallback_flag) {
    if (atomicAdd(fallback_flag, 0) != 0) return;
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const double next = z_inout[k] - delta[k];
    if (!isfinite(next)) {
        atomicExch(fallback_flag, 1);
        return;
    }
    z_inout[k] = next;
}

void brusselator_rhs_cpu_local(
    std::size_t n_blocks,
    const BrusselatorParams &p,
    const double *y,
    double *f) noexcept {
    const double dx = 1.0 / static_cast<double>(n_blocks + 1u);
    const double coeff = p.alpha / (dx * dx);
    for (std::size_t i = 0; i < n_blocks; ++i) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        const double ul = (i == 0u) ? 1.0 : y[2u * (i - 1u)];
        const double ur = (i + 1u == n_blocks) ? 1.0 : y[2u * (i + 1u)];
        const double vl = (i == 0u) ? 3.0 : y[2u * (i - 1u) + 1u];
        const double vr = (i + 1u == n_blocks) ? 3.0 : y[2u * (i + 1u) + 1u];
        f[2u * i] = p.A + u * u * v - (p.B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
        f[2u * i + 1u] = p.B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
    }
}

mosaic_status cpu_rodas5p_brusselator_banded_fallback(
    PdeWorkspaceState &impl,
    std::size_t n,
    const double *y_in,
    double h,
    double rtol,
    const double *atol_vec,
    double atol_scalar,
    const BrusselatorParams &params,
    double *y_new_out,
    PdeStepStats &stats_out,
    mosaic_work_counters &work) noexcept {
    work.fallbacks += 1u;
    stats_out = {};
    stats_out.pcr_fallback = 1;
    stats_out.status = MOSAIC_NUMERICAL_FAILURE;

    const std::size_t n_blocks = n / 2u;
    const std::size_t l = 2u;
    const std::size_t u_bw = 2u;
    const std::size_t jw = l + u_bw + 1u;
    const std::size_t width = 2u * l + u_bw + 1u;
    const double inv_h_gamma = 1.0 / (h * impl.tableau.gamma);
    const double dx = 1.0 / static_cast<double>(n_blocks + 1u);
    const double coeff = params.alpha / (dx * dx);

    double *f0 = impl.cpu_f0.data();
    double *stage_state = impl.cpu_stage_state.data();
    double *stage_rhs = impl.cpu_stage_rhs.data();
    double *u_stages = impl.cpu_u_stages.data();
    double *y_new = impl.cpu_y_new.data();
    double *jac = impl.cpu_jac_band.data();
    double *lu = impl.cpu_lu_band.data();
    std::size_t *piv = impl.cpu_pivots.data();

    brusselator_rhs_cpu_local(n_blocks, params, y_in, f0);
    std::fill_n(jac, n * jw, 0.0);
    std::fill_n(lu, n * width, 0.0);
    auto set_j = [&](std::size_t r, std::size_t c, double val) {
        jac[r * jw + (c + l - r)] = val;
    };
    for (std::size_t i = 0; i < n_blocks; ++i) {
        const double u = y_in[2u * i];
        const double v = y_in[2u * i + 1u];
        const std::size_t ru = 2u * i;
        const std::size_t rv = 2u * i + 1u;
        set_j(ru, ru, 2.0 * u * v - (params.B + 1.0) - 2.0 * coeff);
        set_j(ru, rv, u * u);
        set_j(rv, ru, params.B - 2.0 * u * v);
        set_j(rv, rv, -u * u - 2.0 * coeff);
        if (i > 0u) {
            set_j(ru, ru - 2u, coeff);
            set_j(rv, rv - 2u, coeff);
        }
        if (i + 1u < n_blocks) {
            set_j(ru, ru + 2u, coeff);
            set_j(rv, rv + 2u, coeff);
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t d = 0; d < jw; ++d) {
            lu[i * width + d] = -jac[i * jw + d];
        }
        lu[i * width + l] += inv_h_gamma;
        piv[i] = i;
    }
    auto at = [&](std::size_t r, std::size_t c) -> double & {
        return lu[r * width + (c + l - r)];
    };
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t last_row = std::min(n - 1u, k + l);
        std::size_t p = k;
        double best = std::abs(at(k, k));
        for (std::size_t i = k + 1u; i <= last_row; ++i) {
            const double val = std::abs(at(i, k));
            if (val > best) {
                best = val;
                p = i;
            }
        }
        if (!(best > 0.0) || !std::isfinite(best)) {
            return MOSAIC_NUMERICAL_FAILURE;
        }
        piv[k] = p;
        const std::size_t last_col = std::min(n - 1u, k + u_bw + l);
        if (p != k) {
            for (std::size_t j = k; j <= last_col; ++j) std::swap(at(k, j), at(p, j));
        }
        const double diag = at(k, k);
        for (std::size_t i = k + 1u; i <= last_row; ++i) {
            const double mult = at(i, k) / diag;
            at(i, k) = mult;
            if (mult != 0.0) {
                for (std::size_t j = k + 1u; j <= last_col; ++j) {
                    at(i, j) -= mult * at(k, j);
                }
            }
        }
    }

    auto solve_lu = [&](double *rhs) {
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t p = piv[k];
            if (p != k) std::swap(rhs[k], rhs[p]);
            const std::size_t last_row = std::min(n - 1u, k + l);
            const double xk = rhs[k];
            for (std::size_t i = k + 1u; i <= last_row; ++i) {
                rhs[i] -= at(i, k) * xk;
            }
        }
        for (std::size_t i = n; i-- > 0;) {
            const std::size_t last_col = std::min(n - 1u, i + u_bw + l);
            double s = rhs[i];
            for (std::size_t j = i + 1u; j <= last_col; ++j) {
                s -= at(i, j) * rhs[j];
            }
            rhs[i] = s / at(i, i);
        }
    };

    for (std::size_t s = 0; s < 8u; ++s) {
        if (s == 0u) {
            std::memcpy(stage_rhs, f0, n * sizeof(double));
        } else {
            std::memcpy(stage_state, y_in, n * sizeof(double));
            for (std::size_t j = 0; j < s; ++j) {
                const double aij = impl.tableau.A[s * 8u + j];
                if (aij == 0.0) continue;
                const double *uj = u_stages + j * n;
                for (std::size_t k = 0; k < n; ++k) stage_state[k] += aij * uj[k];
            }
            brusselator_rhs_cpu_local(n_blocks, params, stage_state, stage_rhs);
        }
        for (std::size_t j = 0; j < s; ++j) {
            const double c_over_h = impl.tableau.C[s * 8u + j] / h;
            if (c_over_h == 0.0) continue;
            const double *uj = u_stages + j * n;
            for (std::size_t k = 0; k < n; ++k) stage_rhs[k] += c_over_h * uj[k];
        }
        solve_lu(stage_rhs);
        for (std::size_t k = 0; k < n; ++k) {
            if (!std::isfinite(stage_rhs[k])) return MOSAIC_NUMERICAL_FAILURE;
        }
        std::memcpy(u_stages + s * n, stage_rhs, n * sizeof(double));
    }

    std::memcpy(y_new, y_in, n * sizeof(double));
    for (std::size_t j = 0; j < 8u; ++j) {
        const double bj = impl.tableau.b_code[j];
        if (bj == 0.0) continue;
        const double *uj = u_stages + j * n;
        for (std::size_t k = 0; k < n; ++k) y_new[k] += bj * uj[k];
    }
    for (std::size_t k = 0; k < n; ++k) {
        if (!std::isfinite(y_new[k])) return MOSAIC_NUMERICAL_FAILURE;
    }

    // Exact stage-0 backward error.
    double res_inf = 0.0, w_inf = 0.0, u_inf = 0.0, f_inf = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t j_lo = (i > l) ? (i - l) : 0u;
        const std::size_t j_hi = std::min(n - 1u, i + u_bw);
        double wxi = 0.0;
        double row_sum = 0.0;
        for (std::size_t j = j_lo; j <= j_hi; ++j) {
            const double wij = (i == j ? inv_h_gamma : 0.0) - jac[i * jw + (j + l - i)];
            wxi += wij * u_stages[j];
            row_sum += std::abs(wij);
        }
        res_inf = std::max(res_inf, std::abs(wxi - f0[i]));
        w_inf = std::max(w_inf, row_sum);
        u_inf = std::max(u_inf, std::abs(u_stages[i]));
        f_inf = std::max(f_inf, std::abs(f0[i]));
    }
    const double denom = w_inf * u_inf + f_inf;
    stats_out.linear_backward_error = (denom > 0.0) ? (res_inf / denom) : 0.0;
    if (!std::isfinite(stats_out.linear_backward_error)) {
        return MOSAIC_NUMERICAL_FAILURE;
    }

    const double *err = u_stages + 7u * n;
    long double sq_sum = 0.0L;
    for (std::size_t k = 0; k < n; ++k) {
        const double atol_k = (atol_vec != nullptr) ? atol_vec[k] : atol_scalar;
        const double scale = atol_k + rtol * std::max(std::abs(y_in[k]), std::abs(y_new[k]));
        if (scale == 0.0) {
            if (err[k] != 0.0) {
                stats_out.wrms_error = std::numeric_limits<double>::infinity();
                break;
            }
        } else {
            const long double ratio = static_cast<long double>(err[k]) / static_cast<long double>(scale);
            sq_sum += ratio * ratio;
        }
    }
    if (!std::isinf(stats_out.wrms_error)) {
        stats_out.wrms_error = std::sqrt(static_cast<double>(sq_sum / static_cast<long double>(n)));
    }
    std::memcpy(y_new_out, y_new, n * sizeof(double));
    stats_out.status = MOSAIC_OK;
    return MOSAIC_OK;
}

bool valid_brusselator_params(const BrusselatorParams &p) noexcept {
    return std::isfinite(p.alpha) && p.alpha >= 0.0 &&
           std::isfinite(p.A) && std::isfinite(p.B);
}

bool all_finite_host(const double *v, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

}  // namespace

std::vector<std::uintptr_t> PdeWorkspaceState::current_ptrs() const noexcept {
    return {
        reinterpret_cast<std::uintptr_t>(d_tableau),
        reinterpret_cast<std::uintptr_t>(d_L[0]),
        reinterpret_cast<std::uintptr_t>(d_L[1]),
        reinterpret_cast<std::uintptr_t>(d_D[0]),
        reinterpret_cast<std::uintptr_t>(d_D[1]),
        reinterpret_cast<std::uintptr_t>(d_U[0]),
        reinterpret_cast<std::uintptr_t>(d_U[1]),
        reinterpret_cast<std::uintptr_t>(d_Dinv[0]),
        reinterpret_cast<std::uintptr_t>(d_Dinv[1]),
        reinterpret_cast<std::uintptr_t>(d_alpha_lvl),
        reinterpret_cast<std::uintptr_t>(d_beta_lvl),
        reinterpret_cast<std::uintptr_t>(d_pcr_rhs[0]),
        reinterpret_cast<std::uintptr_t>(d_pcr_rhs[1]),
        reinterpret_cast<std::uintptr_t>(d_fallback),
        reinterpret_cast<std::uintptr_t>(d_y),
        reinterpret_cast<std::uintptr_t>(d_y_new),
        reinterpret_cast<std::uintptr_t>(d_atol),
        reinterpret_cast<std::uintptr_t>(d_f0),
        reinterpret_cast<std::uintptr_t>(d_stage_state),
        reinterpret_cast<std::uintptr_t>(d_stage_rhs),
        reinterpret_cast<std::uintptr_t>(d_u_stages),
        reinterpret_cast<std::uintptr_t>(d_err_in),
        reinterpret_cast<std::uintptr_t>(d_bwd_partials),
        reinterpret_cast<std::uintptr_t>(d_wrms_max_part),
        reinterpret_cast<std::uintptr_t>(d_wrms_hi),
        reinterpret_cast<std::uintptr_t>(d_wrms_lo),
        reinterpret_cast<std::uintptr_t>(d_step_stats),
        reinterpret_cast<std::uintptr_t>(d_win_y0),
        reinterpret_cast<std::uintptr_t>(d_win_z),
        reinterpret_cast<std::uintptr_t>(d_win_z_scratch),
        reinterpret_cast<std::uintptr_t>(d_win_res),
        reinterpret_cast<std::uintptr_t>(d_win_max_part),
        reinterpret_cast<std::uintptr_t>(d_win_status),
        reinterpret_cast<std::uintptr_t>(h_y),
        reinterpret_cast<std::uintptr_t>(h_y_new),
        reinterpret_cast<std::uintptr_t>(h_atol),
        reinterpret_cast<std::uintptr_t>(h_err),
        reinterpret_cast<std::uintptr_t>(h_win_z),
        reinterpret_cast<std::uintptr_t>(h_step_stats),
        reinterpret_cast<std::uintptr_t>(h_win_status),
    };
}

void PdeWorkspaceState::release_all() noexcept {
    if (stream != nullptr) {
        (void)cudaStreamSynchronize(stream);
    }
    auto dfree = [](auto *&p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    auto hfree = [](auto *&p) {
        if (p != nullptr) {
            (void)cudaFreeHost(p);
            p = nullptr;
        }
    };
    dfree(d_tableau);
    for (int i = 0; i < 2; ++i) {
        dfree(d_L[i]);
        dfree(d_D[i]);
        dfree(d_U[i]);
        dfree(d_Dinv[i]);
        dfree(d_pcr_rhs[i]);
    }
    dfree(d_alpha_lvl);
    dfree(d_beta_lvl);
    d_final_dinv = nullptr;
    dfree(d_fallback);
    dfree(d_y);
    dfree(d_y_new);
    dfree(d_atol);
    dfree(d_f0);
    dfree(d_stage_state);
    dfree(d_stage_rhs);
    dfree(d_u_stages);
    dfree(d_err_in);
    dfree(d_bwd_partials);
    dfree(d_wrms_max_part);
    dfree(d_wrms_hi);
    dfree(d_wrms_lo);
    d_wrms_flags = nullptr;
    dfree(d_step_stats);
    dfree(d_win_y0);
    dfree(d_win_z);
    dfree(d_win_z_scratch);
    dfree(d_win_res);
    dfree(d_win_max_part);
    dfree(d_win_status);

    hfree(h_y);
    hfree(h_y_new);
    hfree(h_atol);
    hfree(h_err);
    hfree(h_win_z);
    hfree(h_step_stats);
    hfree(h_win_status);

    if (owns_stream && stream != nullptr) {
        (void)cudaStreamDestroy(stream);
        stream = nullptr;
    }
}

PdeWorkspaceState::~PdeWorkspaceState() {
    release_all();
}

std::unique_ptr<PdeDeviceWorkspace> PdeDeviceWorkspace::create(
    std::size_t max_dim,
    mosaic_work_counters *work,
    cudaStream_t external_stream) {
    return std::make_unique<PdeDeviceWorkspace>(max_dim, work, external_stream);
}

PdeDeviceWorkspace::PdeDeviceWorkspace(
    std::size_t max_dim,
    mosaic_work_counters *work,
    cudaStream_t external_stream)
    : impl_(new Impl) {
    if (max_dim < 2u || max_dim > MOSAIC_PDE_MAX_DIM) {
        throw std::invalid_argument("PdeDeviceWorkspace max_dim must be in [2, 16384]");
    }
    const auto start = std::chrono::steady_clock::now();
    impl_->tableau = frozen_rodas5p_tableau();
    if (validate_strictly_lower_triangular_tableau(
            impl_->tableau.A.data(), impl_->tableau.C.data(), 8u) != MOSAIC_OK) {
        throw std::runtime_error("RODAS5P tableau failed strictly lower-triangular check");
    }

    impl_->max_dim = max_dim;
    impl_->max_blocks = (max_dim + 1u) / 2u;
    impl_->max_levels = 0;
    for (std::size_t s = 1u; s < impl_->max_blocks; s <<= 1) {
        ++impl_->max_levels;
    }
    const std::size_t alloc_levels = static_cast<std::size_t>(std::max(1, impl_->max_levels));
    impl_->max_red_blocks = kPdeMaxBlocks;

    if (external_stream == nullptr) {
        check_cuda_rc(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking),
                      "cudaStreamCreateWithFlags");
        impl_->owns_stream = true;
    } else {
        impl_->stream = external_stream;
        impl_->owns_stream = false;
    }

    const std::size_t vec_bytes = max_dim * sizeof(double);
    const std::size_t blk_bytes = impl_->max_blocks * sizeof(Mat2);
    const std::size_t lvl_bytes = alloc_levels * impl_->max_blocks * sizeof(Mat2);
    const std::size_t red_bytes = static_cast<std::size_t>(impl_->max_red_blocks) * sizeof(double);

    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_tableau), sizeof(DeviceTableau)),
                  "cudaMalloc d_tableau");
    for (int i = 0; i < 2; ++i) {
        check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_L[i]), blk_bytes), "cudaMalloc d_L");
        check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_D[i]), blk_bytes), "cudaMalloc d_D");
        check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_U[i]), blk_bytes), "cudaMalloc d_U");
        check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_Dinv[i]), blk_bytes),
                      "cudaMalloc d_Dinv");
        check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_pcr_rhs[i]), 2u * impl_->max_blocks * sizeof(double)),
                      "cudaMalloc d_pcr_rhs");
    }
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_alpha_lvl), lvl_bytes),
                  "cudaMalloc d_alpha_lvl");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_beta_lvl), lvl_bytes),
                  "cudaMalloc d_beta_lvl");
    impl_->d_final_dinv = impl_->d_Dinv[0];
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_fallback), 2u * sizeof(int)),
                  "cudaMalloc d_fallback");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_y), vec_bytes), "cudaMalloc d_y");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_y_new), vec_bytes), "cudaMalloc d_y_new");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_atol), vec_bytes), "cudaMalloc d_atol");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_f0), vec_bytes), "cudaMalloc d_f0");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_stage_state), vec_bytes),
                  "cudaMalloc d_stage_state");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_stage_rhs), vec_bytes),
                  "cudaMalloc d_stage_rhs");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_u_stages), 8u * vec_bytes),
                  "cudaMalloc d_u_stages");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_err_in), vec_bytes),
                  "cudaMalloc d_err_in");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_bwd_partials), 4u * red_bytes),
                  "cudaMalloc d_bwd_partials");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_wrms_max_part), red_bytes),
                  "cudaMalloc d_wrms_max_part");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_wrms_hi), red_bytes),
                  "cudaMalloc d_wrms_hi");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_wrms_lo), red_bytes),
                  "cudaMalloc d_wrms_lo");
    impl_->d_wrms_flags = impl_->d_fallback;
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_step_stats), sizeof(PdeStepStats)),
                  "cudaMalloc d_step_stats");
    check_cuda_rc(cudaMemsetAsync(impl_->d_step_stats, 0, sizeof(PdeStepStats), impl_->stream),
                  "cudaMemsetAsync d_step_stats");

    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_win_y0), vec_bytes),
                  "cudaMalloc d_win_y0");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_win_z), 4u * vec_bytes),
                  "cudaMalloc d_win_z");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_win_z_scratch), vec_bytes),
                  "cudaMalloc d_win_z_scratch");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_win_res), vec_bytes),
                  "cudaMalloc d_win_res");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_win_max_part), red_bytes),
                  "cudaMalloc d_win_max_part");
    check_cuda_rc(cudaMalloc(reinterpret_cast<void **>(&impl_->d_win_status), sizeof(DeviceWindowStatus)),
                  "cudaMalloc d_win_status");

    check_cuda_rc(cudaMallocHost(reinterpret_cast<void **>(&impl_->h_y), vec_bytes),
                  "cudaMallocHost h_y");
    check_cuda_rc(cudaMallocHost(reinterpret_cast<void **>(&impl_->h_y_new), vec_bytes),
                  "cudaMallocHost h_y_new");
    check_cuda_rc(cudaMallocHost(reinterpret_cast<void **>(&impl_->h_atol), vec_bytes),
                  "cudaMallocHost h_atol");
    check_cuda_rc(cudaMallocHost(reinterpret_cast<void **>(&impl_->h_err), vec_bytes),
                  "cudaMallocHost h_err");
    check_cuda_rc(cudaMallocHost(reinterpret_cast<void **>(&impl_->h_win_z), 4u * vec_bytes),
                  "cudaMallocHost h_win_z");
    check_cuda_rc(cudaMallocHost(reinterpret_cast<void **>(&impl_->h_step_stats), sizeof(PdeStepStats)),
                  "cudaMallocHost h_step_stats");
    check_cuda_rc(cudaMallocHost(reinterpret_cast<void **>(&impl_->h_win_status), sizeof(DeviceWindowStatus)),
                  "cudaMallocHost h_win_status");

    DeviceTableau htab{};
    htab.gamma = impl_->tableau.gamma;
    std::memcpy(htab.b_code, impl_->tableau.b_code.data(), sizeof(htab.b_code));
    std::memcpy(htab.A, impl_->tableau.A.data(), sizeof(htab.A));
    std::memcpy(htab.C, impl_->tableau.C.data(), sizeof(htab.C));
    check_cuda_rc(cudaMemcpyAsync(impl_->d_tableau, &htab, sizeof(DeviceTableau),
                                  cudaMemcpyHostToDevice, impl_->stream),
                  "cudaMemcpyAsync d_tableau");
    check_cuda_rc(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize init");
    if (work != nullptr) {
        work->cuda_h2d_bytes += static_cast<std::uint64_t>(sizeof(DeviceTableau));
    }

    // Pre-allocate CPU fallback buffers once (zero alloc in fallback path).
    impl_->cpu_f0.assign(max_dim, 0.0);
    impl_->cpu_stage_state.assign(max_dim, 0.0);
    impl_->cpu_stage_rhs.assign(max_dim, 0.0);
    impl_->cpu_u_stages.assign(8u * max_dim, 0.0);
    impl_->cpu_y_new.assign(max_dim, 0.0);
    impl_->cpu_jac_band.assign(max_dim * 5u, 0.0);
    impl_->cpu_lu_band.assign(max_dim * 7u, 0.0);
    impl_->cpu_pivots.assign(max_dim, 0u);

    impl_->initial_ptrs = impl_->current_ptrs();
    impl_->arena_fp = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(impl_->d_L[0]));
    impl_->realloc_count = 0u;
    add_sync_ns(start, work);
}

PdeDeviceWorkspace::~PdeDeviceWorkspace() = default;

std::size_t PdeDeviceWorkspace::max_dim() const noexcept {
    return impl_->max_dim;
}

cudaStream_t PdeDeviceWorkspace::stream() const noexcept {
    return impl_->stream;
}

std::uint64_t PdeDeviceWorkspace::arena_fingerprint() const noexcept {
    return impl_->arena_fp;
}

bool PdeDeviceWorkspace::is_pointer_stable() const noexcept {
    return impl_->realloc_count == 0u && impl_->current_ptrs() == impl_->initial_ptrs;
}

mosaic_status PdeDeviceWorkspace::brusselator_rhs_device(
    std::size_t n,
    const double *d_y,
    const BrusselatorParams &params,
    double *d_f_out,
    double *d_L_out,
    double *d_D_out,
    double *d_U_out,
    double *d_Dinv_out,
    double inv_h_gamma,
    int *d_fallback,
    mosaic_work_counters &work) noexcept {
    if (d_y == nullptr || n < 2u || (n & 1u) != 0u || n > impl_->max_dim ||
        !valid_brusselator_params(params)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (d_D_out != nullptr && (!std::isfinite(inv_h_gamma) ||
                               d_L_out == nullptr || d_U_out == nullptr ||
                               d_Dinv_out == nullptr || d_fallback == nullptr)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t n_blocks = n / 2u;
    const int grid = static_cast<int>((n_blocks + kPdeBlockSize - 1u) / kPdeBlockSize);
    brusselator_rhs_and_tridiag_kernel<<<grid, kPdeBlockSize, 0, impl_->stream>>>(
        n_blocks, d_y, params.alpha, params.A, params.B, inv_h_gamma, d_f_out,
        reinterpret_cast<Mat2 *>(d_L_out),
        reinterpret_cast<Mat2 *>(d_D_out),
        reinterpret_cast<Mat2 *>(d_U_out),
        reinterpret_cast<Mat2 *>(d_Dinv_out),
        d_fallback);
    work.cuda_kernel_launches += 1u;
    return (cudaGetLastError() == cudaSuccess) ? MOSAIC_OK : MOSAIC_INTERNAL_ERROR;
}

mosaic_status PdeDeviceWorkspace::pcr_factor_device(
    std::size_t n_blocks,
    mosaic_work_counters &work) noexcept {
    if (n_blocks == 0u || n_blocks > impl_->max_blocks) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (n_blocks <= static_cast<std::size_t>(kPdeSmemPcrMaxBlocks)) {
        pcr_factor_smem_kernel<<<1, kPdeSmemPcrMaxBlocks, 0, impl_->stream>>>(
            static_cast<int>(n_blocks),
            impl_->d_L[0], impl_->d_D[0], impl_->d_U[0], impl_->d_Dinv[0],
            impl_->d_alpha_lvl, impl_->d_beta_lvl, impl_->d_Dinv[1], impl_->d_fallback);
        work.cuda_kernel_launches += 1u;
        impl_->d_final_dinv = impl_->d_Dinv[1];
        return (cudaGetLastError() == cudaSuccess) ? MOSAIC_OK : MOSAIC_INTERNAL_ERROR;
    }

    int cur = 0;
    const int grid = static_cast<int>((n_blocks + kPdeBlockSize - 1u) / kPdeBlockSize);
    std::size_t lvl = 0u;
    for (std::size_t s = 1u; s < n_blocks; s <<= 1, ++lvl) {
        const int nxt = cur ^ 1;
        pcr_factor_level_global_kernel<<<grid, kPdeBlockSize, 0, impl_->stream>>>(
            n_blocks, s, lvl,
            impl_->d_L[cur], impl_->d_D[cur], impl_->d_U[cur], impl_->d_Dinv[cur],
            impl_->d_L[nxt], impl_->d_D[nxt], impl_->d_U[nxt], impl_->d_Dinv[nxt],
            impl_->d_alpha_lvl, impl_->d_beta_lvl, impl_->d_fallback);
        work.cuda_kernel_launches += 1u;
        if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;
        cur = nxt;
    }
    impl_->d_final_dinv = impl_->d_Dinv[cur];
    return MOSAIC_OK;
}

mosaic_status PdeDeviceWorkspace::pcr_solve_device(
    std::size_t n_blocks,
    const double *d_rhs,
    double *d_x_out,
    mosaic_work_counters &work) noexcept {
    if (n_blocks == 0u || n_blocks > impl_->max_blocks || d_rhs == nullptr || d_x_out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (n_blocks <= static_cast<std::size_t>(kPdeSmemPcrMaxBlocks)) {
        pcr_solve_smem_kernel<<<1, kPdeSmemPcrMaxBlocks, 0, impl_->stream>>>(
            static_cast<int>(n_blocks),
            impl_->d_alpha_lvl, impl_->d_beta_lvl, impl_->d_final_dinv,
            d_rhs, d_x_out, impl_->d_fallback);
        work.cuda_kernel_launches += 1u;
        return (cudaGetLastError() == cudaSuccess) ? MOSAIC_OK : MOSAIC_INTERNAL_ERROR;
    }

    int cur = 0;
    const int grid = static_cast<int>((n_blocks + kPdeBlockSize - 1u) / kPdeBlockSize);
    std::size_t lvl = 0u;
    for (std::size_t s = 1u; s < n_blocks; s <<= 1, ++lvl) {
        const int nxt = (lvl == 0u) ? 0 : (cur ^ 1);
        const double *in_ptr = (lvl == 0u) ? d_rhs : impl_->d_pcr_rhs[cur];
        pcr_solve_level_global_kernel<<<grid, kPdeBlockSize, 0, impl_->stream>>>(
            n_blocks, s, lvl, impl_->d_alpha_lvl, impl_->d_beta_lvl,
            in_ptr, impl_->d_pcr_rhs[nxt], impl_->d_fallback);
        work.cuda_kernel_launches += 1u;
        if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;
        cur = nxt;
    }
    pcr_solve_finalize_global_kernel<<<grid, kPdeBlockSize, 0, impl_->stream>>>(
        n_blocks, impl_->d_final_dinv, impl_->d_pcr_rhs[cur], d_x_out, impl_->d_fallback);
    work.cuda_kernel_launches += 1u;
    return (cudaGetLastError() == cudaSuccess) ? MOSAIC_OK : MOSAIC_INTERNAL_ERROR;
}

mosaic_status PdeDeviceWorkspace::rodas5p_brusselator_pcr_step(
    std::size_t n,
    const double *d_y,
    double h,
    double rtol,
    const double *d_atol_vec,
    double atol_scalar,
    const BrusselatorParams &params,
    double *d_y_new_out,
    PdeStepStats *d_stats_out,
    mosaic_work_counters &work) noexcept {
    if (d_y == nullptr || d_y_new_out == nullptr || d_y == d_y_new_out ||
        (d_atol_vec != nullptr && d_atol_vec == d_y_new_out) ||
        n < 2u || (n & 1u) != 0u ||
        n > impl_->max_dim || !std::isfinite(h) || !(h > 0.0) ||
        !std::isfinite(rtol) || rtol < 0.0 ||
        !std::isfinite(atol_scalar) || atol_scalar < 0.0 ||
        !valid_brusselator_params(params)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const double inv_h_gamma = 1.0 / (h * impl_->tableau.gamma);
    if (!std::isfinite(inv_h_gamma)) return MOSAIC_INVALID_ARGUMENT;

    const std::size_t n_blocks = n / 2u;
    if (cudaMemsetAsync(impl_->d_fallback, 0, 2u * sizeof(int), impl_->stream) != cudaSuccess) {
        return MOSAIC_INTERNAL_ERROR;
    }

    mosaic_status st = brusselator_rhs_device(
        n, d_y, params, impl_->d_f0,
        reinterpret_cast<double *>(impl_->d_L[0]),
        reinterpret_cast<double *>(impl_->d_D[0]),
        reinterpret_cast<double *>(impl_->d_U[0]),
        reinterpret_cast<double *>(impl_->d_Dinv[0]),
        inv_h_gamma, impl_->d_fallback, work);
    if (st != MOSAIC_OK) return st;

    st = pcr_factor_device(n_blocks, work);
    if (st != MOSAIC_OK) return st;

    const int n_grid = static_cast<int>((n + kPdeBlockSize - 1u) / kPdeBlockSize);
    const int b_grid = static_cast<int>((n_blocks + kPdeBlockSize - 1u) / kPdeBlockSize);

    for (int stage = 0; stage < 8; ++stage) {
        const double *rhs_ptr = nullptr;
        if (stage == 0) {
            rhs_ptr = impl_->d_f0;
        } else {
            rodas5p_stage_state_kernel<<<n_grid, kPdeBlockSize, 0, impl_->stream>>>(
                n, stage, impl_->d_tableau, d_y, impl_->d_u_stages,
                impl_->d_stage_state, impl_->d_fallback);
            work.cuda_kernel_launches += 1u;
            if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

            rodas5p_stage_rhs_kernel<<<b_grid, kPdeBlockSize, 0, impl_->stream>>>(
                n_blocks, stage, h, impl_->d_tableau, impl_->d_stage_state,
                impl_->d_u_stages, params.alpha, params.A, params.B,
                impl_->d_stage_rhs, impl_->d_fallback);
            work.cuda_kernel_launches += 1u;
            if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;
            rhs_ptr = impl_->d_stage_rhs;
        }
        st = pcr_solve_device(n_blocks, rhs_ptr, impl_->d_u_stages + static_cast<std::size_t>(stage) * n, work);
        if (st != MOSAIC_OK) return st;
    }

    const int bwd_blocks = std::min(impl_->max_red_blocks, b_grid);
    rodas5p_stage0_bwd_reduce_kernel<<<bwd_blocks, kPdeBlockSize, 0, impl_->stream>>>(
        n_blocks, bwd_blocks, d_y, impl_->d_f0, impl_->d_u_stages,
        params.alpha, params.B, inv_h_gamma, impl_->d_bwd_partials, impl_->d_fallback);
    work.cuda_kernel_launches += 1u;
    if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

    const int red_blocks = std::min(impl_->max_red_blocks, n_grid);
    rodas5p_form_ynew_and_maxratio_kernel<<<red_blocks, kPdeBlockSize, 0, impl_->stream>>>(
        n, 1, impl_->d_tableau, d_y, impl_->d_u_stages,
        nullptr, nullptr, d_atol_vec, atol_scalar, rtol,
        d_y_new_out, impl_->d_wrms_max_part, impl_->d_fallback);
    work.cuda_kernel_launches += 1u;
    if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

    rodas5p_wrms_reduce_scaled_kernel<<<red_blocks, kPdeBlockSize, 0, impl_->stream>>>(
        n, red_blocks, 1, d_y, impl_->d_u_stages, d_y_new_out, nullptr,
        d_atol_vec, atol_scalar, rtol, impl_->d_wrms_max_part,
        impl_->d_wrms_hi, impl_->d_wrms_lo, impl_->d_fallback);
    work.cuda_kernel_launches += 1u;
    if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

    PdeStepStats *stats_ptr = (d_stats_out != nullptr) ? d_stats_out : impl_->d_step_stats;
    rodas5p_finalize_summary_kernel<<<1, 32, 0, impl_->stream>>>(
        n, bwd_blocks, red_blocks, 1, impl_->d_bwd_partials,
        impl_->d_wrms_max_part, impl_->d_wrms_hi, impl_->d_wrms_lo, impl_->d_fallback, stats_ptr);
    work.cuda_kernel_launches += 1u;
    return (cudaGetLastError() == cudaSuccess) ? MOSAIC_OK : MOSAIC_INTERNAL_ERROR;
}

mosaic_status PdeDeviceWorkspace::brusselator_rhs_host(
    std::size_t n,
    const double *y_in,
    const BrusselatorParams &params,
    double *f_out,
    mosaic_work_counters &work) noexcept {
    if (y_in == nullptr || f_out == nullptr || n < 2u || (n & 1u) != 0u ||
        n > impl_->max_dim || !valid_brusselator_params(params)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t bytes = n * sizeof(double);
    std::memcpy(impl_->h_y, y_in, bytes);
    if (cudaMemcpyAsync(impl_->d_y, impl_->h_y, bytes, cudaMemcpyHostToDevice, impl_->stream) !=
        cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<std::uint64_t>(bytes);

    const mosaic_status st = brusselator_rhs_device(
        n, impl_->d_y, params, impl_->d_f0,
        nullptr, nullptr, nullptr, nullptr, 0.0, nullptr, work);
    if (st != MOSAIC_OK) {
        drain_stream_on_error(impl_->stream, &work);
        return st;
    }

    if (cudaMemcpyAsync(impl_->h_y_new, impl_->d_f0, bytes, cudaMemcpyDeviceToHost, impl_->stream) !=
        cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<std::uint64_t>(bytes);

    const auto sync_start = std::chrono::steady_clock::now();
    const cudaError_t rc = cudaStreamSynchronize(impl_->stream);
    add_sync_ns(sync_start, &work);
    if (rc != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

    std::memcpy(f_out, impl_->h_y_new, bytes);
    return MOSAIC_OK;
}

mosaic_status PdeDeviceWorkspace::rodas5p_brusselator_pcr_step_host(
    std::size_t n,
    const double *y_in,
    double h,
    double rtol,
    const double *atol_vec,
    double atol_scalar,
    const BrusselatorParams &params,
    double *y_new_out,
    PdeStepStats &stats_out,
    mosaic_work_counters &work) noexcept {
    stats_out = {};
    if (y_in == nullptr || y_new_out == nullptr || n < 2u || (n & 1u) != 0u ||
        n > impl_->max_dim || !std::isfinite(h) || !(h > 0.0) ||
        !std::isfinite(rtol) || rtol < 0.0 ||
        !std::isfinite(atol_scalar) || atol_scalar < 0.0 ||
        !valid_brusselator_params(params) || !all_finite_host(y_in, n)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (atol_vec != nullptr) {
        for (std::size_t k = 0; k < n; ++k) {
            if (!std::isfinite(atol_vec[k]) || atol_vec[k] < 0.0) {
                return MOSAIC_INVALID_ARGUMENT;
            }
        }
    }

    const std::size_t bytes = n * sizeof(double);
    std::memcpy(impl_->h_y, y_in, bytes);
    if (cudaMemcpyAsync(impl_->d_y, impl_->h_y, bytes, cudaMemcpyHostToDevice, impl_->stream) !=
        cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<std::uint64_t>(bytes);

    const double *d_atol_ptr = nullptr;
    if (atol_vec != nullptr) {
        std::memcpy(impl_->h_atol, atol_vec, bytes);
        if (cudaMemcpyAsync(impl_->d_atol, impl_->h_atol, bytes,
                            cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
            drain_stream_on_error(impl_->stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_h2d_bytes += static_cast<std::uint64_t>(bytes);
        d_atol_ptr = impl_->d_atol;
    }

    const mosaic_status st = rodas5p_brusselator_pcr_step(
        n, impl_->d_y, h, rtol, d_atol_ptr, atol_scalar, params,
        impl_->d_y_new, impl_->d_step_stats, work);
    if (st != MOSAIC_OK) {
        drain_stream_on_error(impl_->stream, &work);
        return st;
    }

    if (cudaMemcpyAsync(impl_->h_step_stats, impl_->d_step_stats, sizeof(PdeStepStats),
                        cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<std::uint64_t>(sizeof(PdeStepStats));

    const auto sync_start = std::chrono::steady_clock::now();
    cudaError_t rc = cudaStreamSynchronize(impl_->stream);
    add_sync_ns(sync_start, &work);
    if (rc != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

    if (impl_->h_step_stats->pcr_fallback != 0) {
        return cpu_rodas5p_brusselator_banded_fallback(
            *impl_, n, impl_->h_y, h, rtol,
            (atol_vec != nullptr) ? impl_->h_atol : nullptr,
            atol_scalar, params, y_new_out, stats_out, work);
    }

    if (cudaMemcpyAsync(impl_->h_y_new, impl_->d_y_new, bytes,
                        cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<std::uint64_t>(bytes);

    const auto sync2 = std::chrono::steady_clock::now();
    rc = cudaStreamSynchronize(impl_->stream);
    add_sync_ns(sync2, &work);
    if (rc != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

    if (!all_finite_host(impl_->h_y_new, n)) {
        return cpu_rodas5p_brusselator_banded_fallback(
            *impl_, n, impl_->h_y, h, rtol,
            (atol_vec != nullptr) ? impl_->h_atol : nullptr,
            atol_scalar, params, y_new_out, stats_out, work);
    }

    std::memcpy(y_new_out, impl_->h_y_new, bytes);
    stats_out = *impl_->h_step_stats;
    return MOSAIC_OK;
}

mosaic_status PdeDeviceWorkspace::rodas5p_wrms_host(
    std::size_t n,
    const double *y_in,
    const double *y_new_in,
    const double *err_in,
    double rtol,
    const double *atol_vec,
    double atol_scalar,
    double &wrms_out,
    mosaic_work_counters &work) noexcept {
    wrms_out = 0.0;
    if (y_in == nullptr || y_new_in == nullptr || err_in == nullptr ||
        n == 0u || n > impl_->max_dim ||
        !std::isfinite(rtol) || rtol < 0.0 ||
        !std::isfinite(atol_scalar) || atol_scalar < 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (atol_vec != nullptr) {
        for (std::size_t k = 0; k < n; ++k) {
            if (!std::isfinite(atol_vec[k]) || atol_vec[k] < 0.0) {
                return MOSAIC_INVALID_ARGUMENT;
            }
        }
    }
    const std::size_t bytes = n * sizeof(double);
    std::memcpy(impl_->h_y, y_in, bytes);
    std::memcpy(impl_->h_y_new, y_new_in, bytes);
    std::memcpy(impl_->h_err, err_in, bytes);

    if (cudaMemsetAsync(impl_->d_fallback, 0, 2u * sizeof(int), impl_->stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->d_y, impl_->h_y, bytes, cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->d_y_new, impl_->h_y_new, bytes, cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->d_err_in, impl_->h_err, bytes, cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_h2d_bytes += static_cast<std::uint64_t>(3u * bytes);

    const double *d_atol_ptr = nullptr;
    if (atol_vec != nullptr) {
        std::memcpy(impl_->h_atol, atol_vec, bytes);
        if (cudaMemcpyAsync(impl_->d_atol, impl_->h_atol, bytes,
                            cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
            drain_stream_on_error(impl_->stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_h2d_bytes += static_cast<std::uint64_t>(bytes);
        d_atol_ptr = impl_->d_atol;
    }

    const int n_grid = static_cast<int>((n + kPdeBlockSize - 1u) / kPdeBlockSize);
    const int red_blocks = std::min(impl_->max_red_blocks, n_grid);
    rodas5p_form_ynew_and_maxratio_kernel<<<red_blocks, kPdeBlockSize, 0, impl_->stream>>>(
        n, 0, impl_->d_tableau, impl_->d_y, nullptr,
        impl_->d_y_new, impl_->d_err_in, d_atol_ptr, atol_scalar, rtol,
        nullptr, impl_->d_wrms_max_part, impl_->d_fallback);
    work.cuda_kernel_launches += 1u;
    if (cudaGetLastError() != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }

    rodas5p_wrms_reduce_scaled_kernel<<<red_blocks, kPdeBlockSize, 0, impl_->stream>>>(
        n, red_blocks, 0, impl_->d_y, nullptr, impl_->d_y_new, impl_->d_err_in,
        d_atol_ptr, atol_scalar, rtol, impl_->d_wrms_max_part,
        impl_->d_wrms_hi, impl_->d_wrms_lo, impl_->d_fallback);
    work.cuda_kernel_launches += 1u;
    if (cudaGetLastError() != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }

    rodas5p_finalize_summary_kernel<<<1, 32, 0, impl_->stream>>>(
        n, 0, red_blocks, 0, nullptr, impl_->d_wrms_max_part,
        impl_->d_wrms_hi, impl_->d_wrms_lo, impl_->d_fallback, impl_->d_step_stats);
    work.cuda_kernel_launches += 1u;
    if (cudaGetLastError() != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }

    if (cudaMemcpyAsync(impl_->h_step_stats, impl_->d_step_stats, sizeof(PdeStepStats),
                        cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess) {
        drain_stream_on_error(impl_->stream, &work);
        return MOSAIC_INTERNAL_ERROR;
    }
    work.cuda_d2h_bytes += static_cast<std::uint64_t>(sizeof(PdeStepStats));

    const auto sync_start = std::chrono::steady_clock::now();
    const cudaError_t rc = cudaStreamSynchronize(impl_->stream);
    add_sync_ns(sync_start, &work);
    if (rc != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

    if (impl_->h_step_stats->pcr_fallback != 0) {
        return MOSAIC_NUMERICAL_FAILURE;
    }
    wrms_out = impl_->h_step_stats->wrms_error;
    return MOSAIC_OK;
}

mosaic_status PdeDeviceWorkspace::brusselator_bdf1_window_sweep(
    const PdeWindowConfig &cfg,
    const double *d_y0,
    double *d_z_all,
    mosaic_work_counters &work) noexcept {
    PdeWorkspaceState &impl = *impl_;
    const std::size_t n = static_cast<std::size_t>(cfg.dim);
    const std::size_t n_blocks = n / 2u;
    const int b_grid = static_cast<int>((n_blocks + kPdeBlockSize - 1u) / kPdeBlockSize);
    const int n_grid = static_cast<int>((n + kPdeBlockSize - 1u) / kPdeBlockSize);

    // Causal Gauss-Seidel overlap across W time slices using exact 2x2 block-tridiagonal PCR.
    for (int k = 0; k < cfg.width; ++k) {
        const double *z_prev = (k == 0) ? d_y0 : (d_z_all + static_cast<std::size_t>(k - 1) * n);
        double *z_cur = d_z_all + static_cast<std::size_t>(k) * n;

        brusselator_bdf1_factor_init_kernel<<<b_grid, kPdeBlockSize, 0, impl.stream>>>(
            n_blocks, z_cur, z_prev, cfg.h, 0.02, 1.0, 3.0,
            impl.d_win_res,
            impl.d_L[0], impl.d_D[0], impl.d_U[0], impl.d_Dinv[0],
            impl.d_fallback);
        work.cuda_kernel_launches += 1u;
        if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;

        mosaic_status st = pcr_factor_device(n_blocks, work);
        if (st != MOSAIC_OK) return st;

        st = pcr_solve_device(n_blocks, impl.d_win_res, impl.d_win_z_scratch, work);
        if (st != MOSAIC_OK) return st;

        brusselator_bdf1_apply_delta_kernel<<<n_grid, kPdeBlockSize, 0, impl.stream>>>(
            n, impl.d_win_z_scratch, z_cur, impl.d_fallback);
        work.cuda_kernel_launches += 1u;
        if (cudaGetLastError() != cudaSuccess) return MOSAIC_INTERNAL_ERROR;
    }
    return MOSAIC_OK;
}

}  // namespace mosaic_ode::gpu
