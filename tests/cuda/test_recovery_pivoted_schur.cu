// P05 standalone CUDA verification & equal-W 3-candidate comparison:
//   1. baseline_pcr  : Mat2 PCR matching cuda/device_trajectory_kernels.cu
//   2. s06_block_cr  : fcb714a3 hybrid Block-CR / 32-lane Warp-PCR (cuda/s06_block_cr.cuh)
//   3. pivoted_schur : Multi-CTA partially pivoted interior LU + 4-col Schur (cuda/recovery_pivoted_schur.cuh)
//
// Compares all 3 candidates against an independent host FP64 partial-pivoted
// global banded LU reference (kl=2, ku=2) and computes exact original-system
// infinity-norm backward errors eta_inf in long double.

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include "pde_workspace_internal.cuh"
#include "recovery_pivoted_schur.cuh"

#ifndef MOSAIC_S06_HYBRID
#define MOSAIC_S06_HYBRID 1
#endif

namespace mosaic_ode::gpu {
namespace {
#include "s06_block_cr.cuh"
}  // namespace
}  // namespace mosaic_ode::gpu

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace cg = cooperative_groups;
namespace rschur = mosaic_ode::recovery_schur;
using mosaic_ode::gpu::Mat2;
using mosaic_ode::gpu::mat2_add;
using mosaic_ode::gpu::mat2_invert;
using mosaic_ode::gpu::mat2_mul;
using mosaic_ode::gpu::mat2_neg;

constexpr int kSolves = 8;
constexpr double kBwdTol = 1.0e-11;
constexpr double kDeltaTol = 1.0e-11;
constexpr double kPi = 3.14159265358979323846;

void check_cuda(cudaError_t rc, const char *expr, int line) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR line %d (%s): %s\n",
                     line, expr, cudaGetErrorString(rc));
        std::exit(2);
    }
}
#define P05_CUDA(expr) check_cuda((expr), #expr, __LINE__)

void require_cond(bool ok, const char *msg, int line) {
    if (!ok) {
        std::fprintf(stderr, "CHECK FAILED line %d: %s\n", line, msg);
        std::exit(3);
    }
}
#define P05_CHECK(cond) require_cond((cond), #cond, __LINE__)

// ============================================================================
// Independent host FP64 partial-pivoted global banded LU (kl=2, ku=2) & eta_inf
// ============================================================================
struct BandSystem {
    int nb{0};
    int dim{0};
    std::vector<double> ab;       // (5, dim) row-major: ab[(2 + r - c)*dim + c]
    std::vector<Mat2> L, D, U;    // nb blocks (diagonal L, U for kl=ku=2)
    std::vector<std::vector<double>> rhs;  // kSolves vectors of size dim

    double get(int r, int c) const {
        const int d = r - c;
        if (d < -2 || d > 2 || r < 0 || r >= dim || c < 0 || c >= dim) return 0.0;
        return ab[static_cast<std::size_t>(2 + d) * static_cast<std::size_t>(dim) +
                  static_cast<std::size_t>(c)];
    }
    void set(int r, int c, double v) {
        const int d = r - c;
        if (d < -2 || d > 2 || r < 0 || r >= dim || c < 0 || c >= dim) return;
        ab[static_cast<std::size_t>(2 + d) * static_cast<std::size_t>(dim) +
           static_cast<std::size_t>(c)] = v;
    }
};

void sync_ab_from_blocks(BandSystem &sys) {
    sys.dim = 2 * sys.nb;
    sys.ab.assign(5u * static_cast<std::size_t>(sys.dim), 0.0);
    for (int i = 0; i < sys.nb; ++i) {
        const Mat2 &d = sys.D[i];
        sys.set(2 * i, 2 * i, d.a00);
        sys.set(2 * i, 2 * i + 1, d.a01);
        sys.set(2 * i + 1, 2 * i, d.a10);
        sys.set(2 * i + 1, 2 * i + 1, d.a11);
        if (i > 0) {
            sys.set(2 * i, 2 * i - 2, sys.L[i].a00);
            sys.set(2 * i + 1, 2 * i - 1, sys.L[i].a11);
        }
        if (i + 1 < sys.nb) {
            sys.set(2 * i, 2 * i + 2, sys.U[i].a00);
            sys.set(2 * i + 1, 2 * i + 3, sys.U[i].a11);
        }
    }
}

bool host_band_lu_solve_all(
    const BandSystem &sys,
    std::vector<std::vector<double>> &sols,
    double &max_eta_out) {
    const int n = sys.dim;
    constexpr int KL = 2, KU = 2, LDAB = 7, kDiag = 4;
    std::vector<double> lu(static_cast<std::size_t>(LDAB * n), 0.0);
    std::vector<int> piv(static_cast<std::size_t>(n), 0);
    double norm_a = 0.0;
    for (int r = 0; r < n; ++r) {
        double rs = 0.0;
        for (int c = std::max(0, r - 2); c < std::min(n, r + 3); ++c) {
            const double v = sys.get(r, c);
            if (!std::isfinite(v)) return false;
            lu[static_cast<std::size_t>(kDiag + r - c + c * LDAB)] = v;
            rs += std::abs(v);
        }
        norm_a = std::max(norm_a, rs);
    }
    if (!(norm_a > 0.0) || !std::isfinite(norm_a)) return false;
    const double eps = std::numeric_limits<double>::epsilon();
    for (int j = 0; j < n; ++j) {
        const int imax = std::min(n - 1, j + KL);
        int p = j;
        double best = std::abs(lu[kDiag + j * LDAB]);
        for (int i = j + 1; i <= imax; ++i) {
            const double v = std::abs(lu[kDiag + i - j + j * LDAB]);
            if (v > best) {
                best = v;
                p = i;
            }
        }
        piv[j] = p;
        if (!(best > eps * norm_a)) return false;
        const int cmax = std::min(n - 1, j + KL + KU);
        if (p != j) {
            for (int c = j; c <= cmax; ++c) {
                std::swap(lu[kDiag + j - c + c * LDAB], lu[kDiag + p - c + c * LDAB]);
            }
        }
        const double diag = lu[kDiag + j * LDAB];
        for (int i = j + 1; i <= imax; ++i) {
            const double mult = (lu[kDiag + i - j + j * LDAB] /= diag);
            for (int c = j + 1; c <= cmax; ++c) {
                lu[kDiag + i - c + c * LDAB] -= mult * lu[kDiag + j - c + c * LDAB];
            }
        }
    }
    sols.resize(kSolves);
    max_eta_out = 0.0;
    for (int s = 0; s < kSolves; ++s) {
        std::vector<double> x = sys.rhs[s];
        for (int j = 0; j < n; ++j) {
            if (piv[j] != j) std::swap(x[j], x[piv[j]]);
            const int imax = std::min(n - 1, j + KL);
            for (int i = j + 1; i <= imax; ++i) {
                x[i] -= lu[kDiag + i - j + j * LDAB] * x[j];
            }
        }
        for (int j = n - 1; j >= 0; --j) {
            x[j] /= lu[kDiag + j * LDAB];
            const int imin = std::max(0, j - KL - KU);
            for (int i = imin; i < j; ++i) {
                x[i] -= lu[kDiag + i - j + j * LDAB] * x[j];
            }
        }
        sols[s] = std::move(x);
        // Compute exact long-double infinity-norm backward error.
        long double res_m = 0.0L, w_m = 0.0L, x_m = 0.0L, b_m = 0.0L;
        for (int r = 0; r < n; ++r) {
            long double wx = 0.0L, rs = 0.0L;
            for (int c = std::max(0, r - 2); c < std::min(n, r + 3); ++c) {
                const long double a = sys.get(r, c);
                wx += a * static_cast<long double>(sols[s][c]);
                rs += std::abs(a);
            }
            const long double br = sys.rhs[s][r];
            res_m = std::max(res_m, std::abs(wx - br));
            w_m = std::max(w_m, rs);
            x_m = std::max(x_m, std::abs(static_cast<long double>(sols[s][r])));
            b_m = std::max(b_m, std::abs(br));
        }
        const long double den = w_m * x_m + b_m;
        const double eta = (den > 0.0L) ? static_cast<double>(res_m / den)
                                        : (res_m == 0.0L ? 0.0 : std::numeric_limits<double>::infinity());
        max_eta_out = std::max(max_eta_out, eta);
    }
    return true;
}

double host_eta_inf_ld(const BandSystem &sys, const std::vector<double> &b, const std::vector<double> &x) {
    const int n = sys.dim;
    long double res_m = 0.0L, w_m = 0.0L, x_m = 0.0L, b_m = 0.0L;
    for (int r = 0; r < n; ++r) {
        if (!std::isfinite(x[r]) || !std::isfinite(b[r])) {
            return std::numeric_limits<double>::infinity();
        }
        long double wx = 0.0L, rs = 0.0L;
        for (int c = std::max(0, r - 2); c < std::min(n, r + 3); ++c) {
            const long double a = sys.get(r, c);
            if (!std::isfinite(static_cast<double>(a))) {
                return std::numeric_limits<double>::infinity();
            }
            wx += a * static_cast<long double>(x[c]);
            rs += std::abs(a);
        }
        res_m = std::max(res_m, std::abs(wx - static_cast<long double>(b[r])));
        w_m = std::max(w_m, rs);
        x_m = std::max(x_m, std::abs(static_cast<long double>(x[r])));
        b_m = std::max(b_m, std::abs(static_cast<long double>(b[r])));
    }
    if (x_m == 0.0L) return (b_m == 0.0L) ? 0.0 : 1.0;
    if (w_m == 0.0L) return (b_m == 0.0L) ? std::numeric_limits<double>::infinity() : 1.0;
    return static_cast<double>(res_m / (w_m * x_m + b_m));
}

double max_abs_delta(const std::vector<double> &a, const std::vector<double> &b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<double>::infinity();
        }
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

BandSystem make_brusselator_system(int nb, double h, double phase_shift = 0.0) {
    constexpr double alpha = 0.02, A = 1.0, B = 3.0, gamma = 0.21193756319429014;
    const double dx = 1.0 / static_cast<double>(nb + 1);
    const double coeff = alpha / (dx * dx);
    const double inv_hg = 1.0 / (h * gamma);
    BandSystem sys;
    sys.nb = nb;
    sys.L.assign(nb, Mat2{});
    sys.D.assign(nb, Mat2{});
    sys.U.assign(nb, Mat2{});
    std::vector<double> y(static_cast<std::size_t>(2 * nb), 0.0);
    for (int i = 0; i < nb; ++i) {
        const double x = static_cast<double>(i + 1) / static_cast<double>(nb + 1);
        const double u = 1.0 + std::sin(2.0 * kPi * x + phase_shift);
        const double v = 3.0 + 0.25 * std::cos(4.0 * kPi * x + 0.7 * phase_shift);
        y[2 * i] = u;
        y[2 * i + 1] = v;
        const double j00 = 2.0 * u * v - (B + 1.0) - 2.0 * coeff;
        const double j01 = u * u;
        const double j10 = B - 2.0 * u * v;
        const double j11 = -(u * u) - 2.0 * coeff;
        sys.D[i] = {inv_hg - j00, -j01, -j10, inv_hg - j11};
        if (i > 0) sys.L[i] = {-coeff, 0.0, 0.0, -coeff};
        if (i + 1 < nb) sys.U[i] = {-coeff, 0.0, 0.0, -coeff};
    }
    sync_ab_from_blocks(sys);
    sys.rhs.resize(kSolves);
    for (int s = 0; s < kSolves; ++s) {
        sys.rhs[s].resize(static_cast<std::size_t>(2 * nb));
        for (int i = 0; i < nb; ++i) {
            const double u = y[2 * i], v = y[2 * i + 1];
            const double ul = (i == 0) ? 1.0 : y[2 * i - 2];
            const double ur = (i + 1 == nb) ? 1.0 : y[2 * i + 2];
            const double vl = (i == 0) ? 3.0 : y[2 * i - 1];
            const double vr = (i + 1 == nb) ? 3.0 : y[2 * i + 3];
            const double fu = A + u * u * v - (B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
            const double fv = B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
            const double sc = 1.0 + 0.13 * s * std::sin(0.37 * (i + 1) + 0.5 * s);
            sys.rhs[s][2 * i] = fu * sc + 0.07 * (s + 1) * std::cos(0.19 * i + s);
            sys.rhs[s][2 * i + 1] = fv * sc - 0.05 * (s + 1) * std::sin(0.23 * i - s);
        }
    }
    return sys;
}

// Non-commuting 2x2 diagonal & distinct diagonal off-diagonal blocks (kl=2, ku=2).
BandSystem make_noncommuting_system(int nb) {
    BandSystem sys;
    sys.nb = nb;
    sys.L.assign(nb, Mat2{});
    sys.D.assign(nb, Mat2{});
    sys.U.assign(nb, Mat2{});
    for (int i = 0; i < nb; ++i) {
        const double th = 0.37 * i + 0.21;
        sys.D[i] = {
            6.5 + 1.4 * std::sin(th),
            -1.9 + 0.8 * std::cos(1.3 * th),
            1.2 + 0.7 * std::sin(0.9 * th),
            5.8 + 1.1 * std::cos(0.7 * th),
        };
        if (i > 0) {
            sys.L[i] = {-1.1 - 0.3 * std::sin(th), 0.0, 0.0, -0.4 - 0.2 * std::cos(th)};
        }
        if (i + 1 < nb) {
            sys.U[i] = {-0.6 - 0.25 * std::cos(th), 0.0, 0.0, -1.3 - 0.35 * std::sin(th)};
        }
    }
    sync_ab_from_blocks(sys);
    sys.rhs.resize(kSolves);
    for (int s = 0; s < kSolves; ++s) {
        sys.rhs[s].resize(static_cast<std::size_t>(2 * nb));
        for (int i = 0; i < 2 * nb; ++i) {
            sys.rhs[s][i] = std::sin(0.31 * (i + 1) + 0.73 * s) + 0.2 * std::cos(0.11 * i * (s + 1));
        }
    }
    return sys;
}

// R6 singular interior counterexample (nb=4, cuts=[0,3], middle H singular at t=0, detW=-74).
BandSystem make_r6_system(double t) {
    BandSystem sys;
    sys.nb = 4;
    sys.L.assign(4, Mat2{});
    sys.D.assign(4, Mat2{});
    sys.U.assign(4, Mat2{});
    const Mat2 D{1.0, -1.0, 3.0, 4.0};
    const Mat2 A{-0.5 - 2.0 * t, -1.0, 4.5 + 2.0 * t, 4.0};
    const Mat2 negI{-1.0, 0.0, 0.0, -1.0};
    sys.D[0] = D;
    sys.D[1] = A;
    sys.D[2] = A;
    sys.D[3] = D;
    for (int i = 1; i < 4; ++i) sys.L[i] = negI;
    for (int i = 0; i < 3; ++i) sys.U[i] = negI;
    sync_ab_from_blocks(sys);
    sys.rhs.resize(kSolves);
    for (int s = 0; s < kSolves; ++s) {
        sys.rhs[s].resize(8);
        for (int i = 0; i < 8; ++i) {
            sys.rhs[s][i] = ((i % 2 == 0) ? 1.0 : -1.0) * (1.0 + i + 0.1 * s);
        }
    }
    return sys;
}

// ============================================================================
// Candidate 1: Baseline PCR (matching cuda/device_trajectory_kernels.cu)
// ============================================================================
__global__ void baseline_pcr_factor_smem_kernel(
    int nb,
    const Mat2 *__restrict__ L_in,
    const Mat2 *__restrict__ D_in,
    const Mat2 *__restrict__ U_in,
    Mat2 *__restrict__ alpha_lvl,
    Mat2 *__restrict__ beta_lvl,
    Mat2 *__restrict__ D_final_inv,
    int *__restrict__ status_out) {
    extern __shared__ unsigned char smem[];
    Mat2 *s_L = reinterpret_cast<Mat2 *>(smem);
    Mat2 *s_U = s_L + nb;
    Mat2 *s_Dinv = s_U + nb;
    const int i = static_cast<int>(threadIdx.x);
    Mat2 Li{}, Di{}, Ui{}, Dinv{};
    int bad = 0;
    if (i < nb) {
        Li = L_in[i];
        Di = D_in[i];
        Ui = U_in[i];
        if (!mat2_invert(Di, Dinv)) bad = 1;
    }
    if (__syncthreads_or(bad)) {
        if (i == 0) *status_out = 1;
        return;
    }
    int lvl = 0;
    for (int s = 1; s < nb; s <<= 1, ++lvl) {
        if (i < nb) {
            s_L[i] = Li;
            s_U[i] = Ui;
            s_Dinv[i] = Dinv;
        }
        __syncthreads();
        int lbad = 0;
        Mat2 Ln{}, Dn = Di, Un{}, a{}, b{}, Din{};
        if (i < nb) {
            if (i >= s) {
                a = mat2_neg(mat2_mul(Li, s_Dinv[i - s]));
                Dn = mat2_add(Dn, mat2_mul(a, s_U[i - s]));
                Ln = mat2_mul(a, s_L[i - s]);
            }
            if (i + s < nb) {
                b = mat2_neg(mat2_mul(Ui, s_Dinv[i + s]));
                Dn = mat2_add(Dn, mat2_mul(b, s_L[i + s]));
                Un = mat2_mul(b, s_U[i + s]);
            }
            const std::size_t off = static_cast<std::size_t>(lvl) * nb + i;
            alpha_lvl[off] = a;
            beta_lvl[off] = b;
            if (!mat2_invert(Dn, Din)) lbad = 1;
        }
        if (__syncthreads_or(lbad)) {
            if (i == 0) *status_out = 1;
            return;
        }
        Li = Ln;
        Di = Dn;
        Ui = Un;
        Dinv = Din;
        __syncthreads();
    }
    if (i < nb) D_final_inv[i] = Dinv;
    if (i == 0) *status_out = 0;
}

__global__ void baseline_pcr_solve_smem_kernel(
    int nb,
    const Mat2 *__restrict__ alpha_lvl,
    const Mat2 *__restrict__ beta_lvl,
    const Mat2 *__restrict__ D_final_inv,
    const double *__restrict__ b_in,
    double *__restrict__ x_out,
    const int *__restrict__ status_in) {
    if (*status_in != 0) return;
    extern __shared__ unsigned char smem[];
    double *s_r0 = reinterpret_cast<double *>(smem);
    double *s_r1 = s_r0 + nb;
    const int i = static_cast<int>(threadIdx.x);
    double r0 = 0.0, r1 = 0.0;
    if (i < nb) {
        r0 = b_in[2 * i];
        r1 = b_in[2 * i + 1];
    }
    int lvl = 0;
    for (int s = 1; s < nb; s <<= 1, ++lvl) {
        if (i < nb) {
            s_r0[i] = r0;
            s_r1[i] = r1;
        }
        __syncthreads();
        if (i < nb) {
            double nr0 = r0, nr1 = r1;
            const std::size_t off = static_cast<std::size_t>(lvl) * nb + i;
            if (i >= s) {
                const Mat2 a = alpha_lvl[off];
                nr0 += a.a00 * s_r0[i - s] + a.a01 * s_r1[i - s];
                nr1 += a.a10 * s_r0[i - s] + a.a11 * s_r1[i - s];
            }
            if (i + s < nb) {
                const Mat2 b = beta_lvl[off];
                nr0 += b.a00 * s_r0[i + s] + b.a01 * s_r1[i + s];
                nr1 += b.a10 * s_r0[i + s] + b.a11 * s_r1[i + s];
            }
            r0 = nr0;
            r1 = nr1;
        }
        __syncthreads();
    }
    if (i < nb) {
        const Mat2 inv = D_final_inv[i];
        x_out[2 * i] = inv.a00 * r0 + inv.a01 * r1;
        x_out[2 * i + 1] = inv.a10 * r0 + inv.a11 * r1;
    }
}

// Cooperative global PCR for nb > 512 (matching rodas5p_brusselator_traj_coop_kernel).
__global__ void baseline_pcr_factor_coop_kernel(
    int nb,
    const Mat2 *__restrict__ L_in,
    const Mat2 *__restrict__ D_in,
    const Mat2 *__restrict__ U_in,
    Mat2 *__restrict__ L0, Mat2 *__restrict__ L1,
    Mat2 *__restrict__ D0, Mat2 *__restrict__ D1,
    Mat2 *__restrict__ U0, Mat2 *__restrict__ U1,
    Mat2 *__restrict__ Di0, Mat2 *__restrict__ Di1,
    Mat2 *__restrict__ alpha_lvl,
    Mat2 *__restrict__ beta_lvl,
    Mat2 *__restrict__ D_final_inv,
    int *__restrict__ or_part,
    int *__restrict__ status_out) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    const int nwarps = static_cast<int>(blockDim.x >> 5u);
    __shared__ int s_or[32];

    int bad = 0;
    for (int i = tid; i < nb; i += stride) {
        L0[i] = L_in[i];
        D0[i] = D_in[i];
        U0[i] = U_in[i];
        Mat2 inv{};
        if (!mat2_invert(D_in[i], inv)) bad = 1;
        Di0[i] = inv;
    }
    for (int off = 16; off > 0; off >>= 1) bad |= __shfl_down_sync(0xffffffffu, bad, off);
    if (lane == 0) s_or[warp] = bad;
    __syncthreads();
    if (warp == 0) {
        int v = (lane < nwarps) ? s_or[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) v |= __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) or_part[blockIdx.x] = v;
    }
    cg::this_grid().sync();
    if (tid == 0) {
        int gb = 0;
        for (int b = 0; b < static_cast<int>(gridDim.x); ++b) gb |= or_part[b];
        *status_out = gb ? 1 : 0;
    }
    cg::this_grid().sync();
    if (*status_out != 0) return;

    Mat2 *La[2] = {L0, L1}, *Da[2] = {D0, D1}, *Ua[2] = {U0, U1}, *Dia[2] = {Di0, Di1};
    int cur = 0, lvl = 0;
    for (int s = 1; s < nb; s <<= 1, ++lvl) {
        const int nxt = cur ^ 1;
        int lbad = 0;
        for (int i = tid; i < nb; i += stride) {
            Mat2 Li = La[cur][i], Di = Da[cur][i], Ui = Ua[cur][i];
            Mat2 Ln{}, Dn = Di, Un{}, a{}, b{};
            if (i >= s) {
                a = mat2_neg(mat2_mul(Li, Dia[cur][i - s]));
                Dn = mat2_add(Dn, mat2_mul(a, Ua[cur][i - s]));
                Ln = mat2_mul(a, La[cur][i - s]);
            }
            if (i + s < nb) {
                b = mat2_neg(mat2_mul(Ui, Dia[cur][i + s]));
                Dn = mat2_add(Dn, mat2_mul(b, La[cur][i + s]));
                Un = mat2_mul(b, Ua[cur][i + s]);
            }
            const std::size_t off = static_cast<std::size_t>(lvl) * nb + i;
            alpha_lvl[off] = a;
            beta_lvl[off] = b;
            La[nxt][i] = Ln;
            Da[nxt][i] = Dn;
            Ua[nxt][i] = Un;
            Mat2 inv{};
            if (!mat2_invert(Dn, inv)) lbad = 1;
            Dia[nxt][i] = inv;
        }
        for (int off = 16; off > 0; off >>= 1) lbad |= __shfl_down_sync(0xffffffffu, lbad, off);
        if (lane == 0) s_or[warp] = lbad;
        __syncthreads();
        if (warp == 0) {
            int v = (lane < nwarps) ? s_or[lane] : 0;
            for (int off = 16; off > 0; off >>= 1) v |= __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) or_part[blockIdx.x] = v;
        }
        cg::this_grid().sync();
        if (tid == 0) {
            int gb = 0;
            for (int b = 0; b < static_cast<int>(gridDim.x); ++b) gb |= or_part[b];
            *status_out = gb ? 1 : 0;
        }
        cg::this_grid().sync();
        if (*status_out != 0) return;
        cur = nxt;
    }
    for (int i = tid; i < nb; i += stride) D_final_inv[i] = Dia[cur][i];
}

__global__ void baseline_pcr_solve_coop_kernel(
    int nb,
    const Mat2 *__restrict__ alpha_lvl,
    const Mat2 *__restrict__ beta_lvl,
    const Mat2 *__restrict__ D_final_inv,
    const double *__restrict__ b_in,
    double *__restrict__ r0_buf,
    double *__restrict__ r1_buf,
    double *__restrict__ x_out,
    const int *__restrict__ status_in) {
    if (*status_in != 0) return;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    double *ra[2] = {r0_buf, r1_buf};
    int cur = 0, lvl = 0;
    for (int s = 1; s < nb; s <<= 1, ++lvl) {
        const int nxt = (lvl == 0) ? 0 : (cur ^ 1);
        const double *in_p = (lvl == 0) ? b_in : ra[cur];
        double *out_p = ra[nxt];
        for (int i = tid; i < nb; i += stride) {
            double nr0 = in_p[2 * i], nr1 = in_p[2 * i + 1];
            const std::size_t off = static_cast<std::size_t>(lvl) * nb + i;
            if (i >= s) {
                const Mat2 a = alpha_lvl[off];
                nr0 += a.a00 * in_p[2 * (i - s)] + a.a01 * in_p[2 * (i - s) + 1];
                nr1 += a.a10 * in_p[2 * (i - s)] + a.a11 * in_p[2 * (i - s) + 1];
            }
            if (i + s < nb) {
                const Mat2 b = beta_lvl[off];
                nr0 += b.a00 * in_p[2 * (i + s)] + b.a01 * in_p[2 * (i + s) + 1];
                nr1 += b.a10 * in_p[2 * (i + s)] + b.a11 * in_p[2 * (i + s) + 1];
            }
            out_p[2 * i] = nr0;
            out_p[2 * i + 1] = nr1;
        }
        cur = nxt;
        cg::this_grid().sync();
    }
    const double *fin = (nb == 1) ? b_in : ra[cur];
    for (int i = tid; i < nb; i += stride) {
        const Mat2 inv = D_final_inv[i];
        x_out[2 * i] = inv.a00 * fin[2 * i] + inv.a01 * fin[2 * i + 1];
        x_out[2 * i + 1] = inv.a10 * fin[2 * i] + inv.a11 * fin[2 * i + 1];
    }
}

// ============================================================================
// Candidate 2: fcb714a3 hybrid Block-CR / Warp-PCR (cuda/s06_block_cr.cuh)
// ============================================================================
__global__ void s06_cr_factor_kernel(
    int nb,
    const Mat2 *__restrict__ L_in,
    const Mat2 *__restrict__ D_in,
    const Mat2 *__restrict__ U_in,
    Mat2 *__restrict__ inv_out,
    Mat2 *__restrict__ alpha_lvl,
    Mat2 *__restrict__ beta_lvl,
    int *__restrict__ status_out) {
    extern __shared__ Mat2 s06_smem[];  // 3 * nb Mat2
    const int i = static_cast<int>(threadIdx.x);
    const bool live = i < nb;
    Mat2 di{};
    const int invalid = !mosaic_ode::gpu::s06_cr::selected(nb) ||
                        (live && !mat2_invert(D_in[i], di));
    if (__syncthreads_or(invalid)) {
        if (i == 0) *status_out = -1;
        return;
    }
    const int failed = mosaic_ode::gpu::s06_cr::factor(
        i, nb,
        live ? L_in[i] : Mat2{}, live ? D_in[i] : Mat2{}, live ? U_in[i] : Mat2{}, di,
        s06_smem, s06_smem + nb, s06_smem + 2 * nb, alpha_lvl, beta_lvl);
    if (live) inv_out[i] = s06_smem[2 * nb + i];
    if (i == 0) *status_out = failed ? 1 : 0;
}

__global__ void s06_cr_solve_kernel(
    int nb,
    const Mat2 *__restrict__ inv_in,
    const Mat2 *__restrict__ alpha_lvl,
    const Mat2 *__restrict__ beta_lvl,
    const double *__restrict__ b_in,
    double *__restrict__ x_out,
    const int *__restrict__ status_in) {
    if (*status_in != 0) return;
    extern __shared__ double s06_dmem[];  // 2 * nb doubles
    const int i = static_cast<int>(threadIdx.x);
    const bool live = i < nb;
    mosaic_ode::gpu::s06_cr::Pair v = live
        ? mosaic_ode::gpu::s06_cr::Pair{b_in[2 * i], b_in[2 * i + 1]}
        : mosaic_ode::gpu::s06_cr::Pair{};
    const mosaic_ode::gpu::s06_cr::Pair z = mosaic_ode::gpu::s06_cr::solve(
        i, nb, v, s06_dmem, s06_dmem + nb, inv_in, alpha_lvl, beta_lvl);
    if (live) {
        x_out[2 * i] = z.x;
        x_out[2 * i + 1] = z.y;
    }
}

// Parallel multi-CTA original-system backward-error kernel for apples-to-apples
// timing of baseline_pcr and s06_block_cr against pivoted_schur's fused check.
__global__ void verify_eta_parallel_kernel(
    int dim,
    const double *__restrict__ ab,
    const double *__restrict__ b,
    const double *__restrict__ x,
    rschur::PartBwd *__restrict__ part_bwd,
    int num_parts,
    double *__restrict__ eta_out,
    int *__restrict__ status_io) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    const int nwarps = static_cast<int>(blockDim.x >> 5u);
    __shared__ double s_res[32], s_w[32], s_x[32], s_b[32];
    __shared__ int s_bad[32];

    double res_m = 0.0, w_m = 0.0, x_m = 0.0, b_m = 0.0;
    int bad = 0;
    for (int r = tid; r < dim; r += stride) {
        const double xr = x[r];
        const double br = b[r];
        if (!isfinite(xr) || !isfinite(br)) {
            bad = 1;
            continue;
        }
        double wx = 0.0, rs = 0.0;
        const int c0 = max(0, r - 2);
        const int c1 = min(dim, r + 3);
        for (int c = c0; c < c1; ++c) {
            const double a = rschur::band_entry_2(ab, dim, r, c);
            const double xc = x[c];
            if (!isfinite(a) || !isfinite(xc)) {
                bad = 1;
                break;
            }
            wx += a * xc;
            rs += fabs(a);
        }
        const double rr = fabs(wx - br);
        if (!isfinite(wx) || !isfinite(rs) || !isfinite(rr)) {
            bad = 1;
            continue;
        }
        res_m = fmax(res_m, rr);
        w_m = fmax(w_m, rs);
        x_m = fmax(x_m, fabs(xr));
        b_m = fmax(b_m, fabs(br));
    }
    for (int off = 16; off > 0; off >>= 1) {
        res_m = fmax(res_m, __shfl_down_sync(0xffffffffu, res_m, off));
        w_m = fmax(w_m, __shfl_down_sync(0xffffffffu, w_m, off));
        x_m = fmax(x_m, __shfl_down_sync(0xffffffffu, x_m, off));
        b_m = fmax(b_m, __shfl_down_sync(0xffffffffu, b_m, off));
        bad |= __shfl_down_sync(0xffffffffu, bad, off);
    }
    if (lane == 0) {
        s_res[warp] = res_m; s_w[warp] = w_m; s_x[warp] = x_m; s_b[warp] = b_m; s_bad[warp] = bad;
    }
    __syncthreads();
    if (warp == 0) {
        res_m = (lane < nwarps) ? s_res[lane] : 0.0;
        w_m = (lane < nwarps) ? s_w[lane] : 0.0;
        x_m = (lane < nwarps) ? s_x[lane] : 0.0;
        b_m = (lane < nwarps) ? s_b[lane] : 0.0;
        bad = (lane < nwarps) ? s_bad[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            res_m = fmax(res_m, __shfl_down_sync(0xffffffffu, res_m, off));
            w_m = fmax(w_m, __shfl_down_sync(0xffffffffu, w_m, off));
            x_m = fmax(x_m, __shfl_down_sync(0xffffffffu, x_m, off));
            b_m = fmax(b_m, __shfl_down_sync(0xffffffffu, b_m, off));
            bad |= __shfl_down_sync(0xffffffffu, bad, off);
        }
        if (lane == 0) {
            part_bwd[blockIdx.x] = rschur::PartBwd{res_m, w_m, x_m, b_m, bad, 0};
        }
    }
    cg::this_grid().sync();
    if (tid == 0) {
        if (*status_io != 0) {
            *eta_out = __longlong_as_double(0x7ff0000000000000LL);
            return;
        }
        double gr = 0.0, gw = 0.0, gx = 0.0, gb = 0.0;
        int gbad = 0;
        for (int q = 0; q < num_parts; ++q) {
            const rschur::PartBwd pb = part_bwd[q];
            gr = fmax(gr, pb.res_max); gw = fmax(gw, pb.w_max);
            gx = fmax(gx, pb.x_max); gb = fmax(gb, pb.b_max);
            gbad |= pb.bad;
        }
        double eta = 0.0;
        if (gbad != 0) {
            eta = __longlong_as_double(0x7ff0000000000000LL);
            *status_io = rschur::kFallbackNonFinite;
        } else if (gx == 0.0) {
            eta = (gb == 0.0) ? 0.0 : 1.0;
        } else if (gw == 0.0) {
            eta = (gb == 0.0) ? __longlong_as_double(0x7ff0000000000000LL) : 1.0;
        } else if (gw > 1.0e140 || gx > 1.0e140 || gw < 1.0e-140 || gx < 1.0e-140 ||
                   !isfinite(gw * gx + gb) || (gw * gx + gb) == 0.0) {
            eta = rschur::exact_eta_scaled(ab, b, x, dim);
        } else {
            eta = gr / (gw * gx + gb);
        }
        *eta_out = eta;
        if (gbad == 0 && (!isfinite(eta) || eta > rschur::kBwdErrTol)) {
            *status_io = !isfinite(eta) ? rschur::kFallbackNonFinite : rschur::kFallbackBwdErr;
        }
    }
}

struct BenchRow {
    std::string candidate;
    std::string case_name;
    int nb{0};
    int dim{0};
    bool is_diagnostic{false};
    bool selected{true};
    bool gpu_success{false};
    int status{0};
    int cta_count{0};
    int threads_per_cta{0};
    int static_smem_bytes{0};
    int dynamic_smem_bytes{0};
    int syncthreads_factor{0};
    int syncthreads_rhs{0};
    int grid_syncs_factor{0};
    int grid_syncs_rhs{0};
    std::size_t workspace_bytes{0};
    std::size_t h2d_bytes{0};
    std::size_t d2h_bytes{0};
    double factor_us{0.0};
    double solve8_pure_us{0.0};
    double solve8_us{0.0};
    double total_us{0.0};
    double max_eta_host{std::numeric_limits<double>::quiet_NaN()};
    double max_eta_device{std::numeric_limits<double>::quiet_NaN()};
    double max_delta_vs_cpu_lu{std::numeric_limits<double>::quiet_NaN()};
};

int pcr_levels(int nb) {
    int lv = 0;
    for (int s = 1; s < nb; s <<= 1) ++lv;
    return std::max(1, lv);
}

BenchRow eval_baseline_pcr(const BandSystem &sys, const std::vector<std::vector<double>> &cpu_sols,
                           const std::string &case_name, bool is_diag, int repeats) {
    BenchRow row;
    row.candidate = "baseline_pcr";
    row.case_name = case_name;
    row.nb = sys.nb;
    row.dim = sys.dim;
    row.is_diagnostic = is_diag;
    const int nb = sys.nb, dim = sys.dim, lv = pcr_levels(nb);
    const bool use_smem = (nb <= 512);
    row.threads_per_cta = use_smem ? std::max(32, ((nb + 31) / 32) * 32) : 256;
    if (use_smem) {
        row.cta_count = 1;
        row.dynamic_smem_bytes = std::max(static_cast<int>(3 * nb * sizeof(Mat2)),
                                          static_cast<int>(2 * nb * sizeof(double)));
        row.syncthreads_factor = 1 + 2 * lv;
        row.syncthreads_rhs = 2 * lv;
        row.grid_syncs_factor = 0;
        row.grid_syncs_rhs = 0;
    } else {
        row.cta_count = std::min(64, (nb + 255) / 256);
        row.dynamic_smem_bytes = 0;
        row.static_smem_bytes = 32 * static_cast<int>(sizeof(int));
        row.syncthreads_factor = 1 + lv;
        row.syncthreads_rhs = 0;
        row.grid_syncs_factor = 2 + 2 * lv;
        row.grid_syncs_rhs = lv;
    }

    Mat2 *d_L, *d_D, *d_U, *d_alpha, *d_beta, *d_Dfin;
    Mat2 *d_L0 = nullptr, *d_L1 = nullptr, *d_D0 = nullptr, *d_D1 = nullptr;
    Mat2 *d_U0 = nullptr, *d_U1 = nullptr, *d_Di0 = nullptr, *d_Di1 = nullptr;
    double *d_r0 = nullptr, *d_r1 = nullptr;
    double *d_ab, *d_b, *d_x, *d_eta;
    int *d_st, *d_or = nullptr;
    rschur::PartBwd *d_bwd = nullptr;
    int bwd_ctas = std::max(1, std::min(64, (dim + 255) / 256));
    std::size_t ws_bytes = 0;
    auto alloc_ws = [&](auto **p, std::size_t cnt) {
        P05_CUDA(cudaMalloc(reinterpret_cast<void **>(p), cnt * sizeof(**p)));
        ws_bytes += cnt * sizeof(**p);
    };
    alloc_ws(&d_alpha, static_cast<std::size_t>(lv) * nb);
    alloc_ws(&d_beta, static_cast<std::size_t>(lv) * nb);
    alloc_ws(&d_Dfin, nb);
    alloc_ws(&d_st, 1);
    alloc_ws(&d_eta, 1);
    alloc_ws(&d_bwd, static_cast<std::size_t>(bwd_ctas));
    if (!use_smem) {
        alloc_ws(&d_L0, nb); alloc_ws(&d_L1, nb);
        alloc_ws(&d_D0, nb); alloc_ws(&d_D1, nb);
        alloc_ws(&d_U0, nb); alloc_ws(&d_U1, nb);
        alloc_ws(&d_Di0, nb); alloc_ws(&d_Di1, nb);
        alloc_ws(&d_r0, dim); alloc_ws(&d_r1, dim);
        alloc_ws(&d_or, static_cast<std::size_t>(row.cta_count));
    }
    P05_CUDA(cudaMalloc(&d_L, nb * sizeof(Mat2)));
    P05_CUDA(cudaMalloc(&d_D, nb * sizeof(Mat2)));
    P05_CUDA(cudaMalloc(&d_U, nb * sizeof(Mat2)));
    P05_CUDA(cudaMalloc(&d_ab, sys.ab.size() * sizeof(double)));
    P05_CUDA(cudaMalloc(&d_b, static_cast<std::size_t>(kSolves) * dim * sizeof(double)));
    P05_CUDA(cudaMalloc(&d_x, static_cast<std::size_t>(kSolves) * dim * sizeof(double)));

    row.workspace_bytes = ws_bytes;
    row.h2d_bytes = static_cast<std::size_t>(3 * nb * sizeof(Mat2) + sys.ab.size() * sizeof(double) +
                                             kSolves * dim * sizeof(double));
    row.d2h_bytes = static_cast<std::size_t>(kSolves * dim * sizeof(double) + sizeof(int) + sizeof(double));

    P05_CUDA(cudaMemcpy(d_L, sys.L.data(), nb * sizeof(Mat2), cudaMemcpyHostToDevice));
    P05_CUDA(cudaMemcpy(d_D, sys.D.data(), nb * sizeof(Mat2), cudaMemcpyHostToDevice));
    P05_CUDA(cudaMemcpy(d_U, sys.U.data(), nb * sizeof(Mat2), cudaMemcpyHostToDevice));
    P05_CUDA(cudaMemcpy(d_ab, sys.ab.data(), sys.ab.size() * sizeof(double), cudaMemcpyHostToDevice));
    for (int s = 0; s < kSolves; ++s) {
        P05_CUDA(cudaMemcpy(d_b + static_cast<std::size_t>(s) * dim, sys.rhs[s].data(),
                            dim * sizeof(double), cudaMemcpyHostToDevice));
    }

    auto run_factor = [&]() {
        if (use_smem) {
            baseline_pcr_factor_smem_kernel<<<1, row.threads_per_cta, row.dynamic_smem_bytes>>>(
                nb, d_L, d_D, d_U, d_alpha, d_beta, d_Dfin, d_st);
        } else {
            int nbi = nb;
            void *args[] = {&nbi, &d_L, &d_D, &d_U, &d_L0, &d_L1, &d_D0, &d_D1,
                            &d_U0, &d_U1, &d_Di0, &d_Di1, &d_alpha, &d_beta, &d_Dfin, &d_or, &d_st};
            P05_CUDA(cudaLaunchCooperativeKernel(
                reinterpret_cast<void *>(baseline_pcr_factor_coop_kernel),
                dim3(row.cta_count), dim3(row.threads_per_cta), args, 0, nullptr));
        }
    };
    auto run_solve8_pure = [&]() {
        for (int s = 0; s < kSolves; ++s) {
            const double *bs = d_b + static_cast<std::size_t>(s) * dim;
            double *xs = d_x + static_cast<std::size_t>(s) * dim;
            if (use_smem) {
                baseline_pcr_solve_smem_kernel<<<1, row.threads_per_cta, 2 * nb * sizeof(double)>>>(
                    nb, d_alpha, d_beta, d_Dfin, bs, xs, d_st);
            } else {
                int nbi = nb;
                void *args[] = {&nbi, &d_alpha, &d_beta, &d_Dfin, &bs, &d_r0, &d_r1, &xs, &d_st};
                P05_CUDA(cudaLaunchCooperativeKernel(
                    reinterpret_cast<void *>(baseline_pcr_solve_coop_kernel),
                    dim3(row.cta_count), dim3(row.threads_per_cta), args, 0, nullptr));
            }
        }
    };
    auto run_bwd8 = [&]() {
        for (int s = 0; s < kSolves; ++s) {
            const double *bs = d_b + static_cast<std::size_t>(s) * dim;
            double *xs = d_x + static_cast<std::size_t>(s) * dim;
            int dimi = dim;
            int npi = bwd_ctas;
            void *bargs[] = {&dimi, &d_ab, &bs, &xs, &d_bwd, &npi, &d_eta, &d_st};
            P05_CUDA(cudaLaunchCooperativeKernel(
                reinterpret_cast<void *>(verify_eta_parallel_kernel),
                dim3(bwd_ctas), dim3(256), bargs, 0, nullptr));
        }
    };

    // Warmup once if repeats > 1.
    if (repeats > 1) {
        run_factor();
        run_solve8_pure();
        run_bwd8();
        P05_CUDA(cudaDeviceSynchronize());
    }
    cudaEvent_t e0, e1, e2, e3;
    P05_CUDA(cudaEventCreate(&e0));
    P05_CUDA(cudaEventCreate(&e1));
    P05_CUDA(cudaEventCreate(&e2));
    P05_CUDA(cudaEventCreate(&e3));
    double sum_f = 0.0, sum_sp = 0.0, sum_bw = 0.0;
    for (int r = 0; r < repeats; ++r) {
        P05_CUDA(cudaEventRecord(e0));
        run_factor();
        P05_CUDA(cudaEventRecord(e1));
        run_solve8_pure();
        P05_CUDA(cudaEventRecord(e2));
        run_bwd8();
        P05_CUDA(cudaEventRecord(e3));
        P05_CUDA(cudaEventSynchronize(e3));
        float mf = 0.0f, msp = 0.0f, mbw = 0.0f;
        P05_CUDA(cudaEventElapsedTime(&mf, e0, e1));
        P05_CUDA(cudaEventElapsedTime(&msp, e1, e2));
        P05_CUDA(cudaEventElapsedTime(&mbw, e2, e3));
        sum_f += mf * 1000.0;
        sum_sp += msp * 1000.0;
        sum_bw += mbw * 1000.0;
    }
    row.factor_us = sum_f / repeats;
    row.solve8_pure_us = sum_sp / repeats;
    row.solve8_us = (sum_sp + sum_bw) / repeats;
    row.total_us = row.factor_us + row.solve8_us;
    P05_CUDA(cudaEventDestroy(e0));
    P05_CUDA(cudaEventDestroy(e1));
    P05_CUDA(cudaEventDestroy(e2));
    P05_CUDA(cudaEventDestroy(e3));

    int h_st = 0;
    double h_eta = 0.0;
    P05_CUDA(cudaMemcpy(&h_st, d_st, sizeof(int), cudaMemcpyDeviceToHost));
    P05_CUDA(cudaMemcpy(&h_eta, d_eta, sizeof(double), cudaMemcpyDeviceToHost));
    row.status = h_st;
    row.max_eta_device = h_eta;
    row.gpu_success = (h_st == 0);
    if (h_st == 0) {
        std::vector<double> hx(static_cast<std::size_t>(dim));
        double me = 0.0, md = 0.0;
        for (int s = 0; s < kSolves; ++s) {
            P05_CUDA(cudaMemcpy(hx.data(), d_x + static_cast<std::size_t>(s) * dim,
                                dim * sizeof(double), cudaMemcpyDeviceToHost));
            me = std::max(me, host_eta_inf_ld(sys, sys.rhs[s], hx));
            if (!cpu_sols.empty()) md = std::max(md, max_abs_delta(hx, cpu_sols[s]));
        }
        row.max_eta_host = me;
        row.max_delta_vs_cpu_lu = md;
        row.gpu_success = std::isfinite(me) && me <= kBwdTol;
    }

    cudaFree(d_L); cudaFree(d_D); cudaFree(d_U); cudaFree(d_alpha); cudaFree(d_beta); cudaFree(d_Dfin);
    cudaFree(d_ab); cudaFree(d_b); cudaFree(d_x); cudaFree(d_st); cudaFree(d_eta); cudaFree(d_bwd);
    if (!use_smem) {
        cudaFree(d_L0); cudaFree(d_L1); cudaFree(d_D0); cudaFree(d_D1);
        cudaFree(d_U0); cudaFree(d_U1); cudaFree(d_Di0); cudaFree(d_Di1);
        cudaFree(d_r0); cudaFree(d_r1); cudaFree(d_or);
    }
    return row;
}

BenchRow eval_s06_block_cr(const BandSystem &sys, const std::vector<std::vector<double>> &cpu_sols,
                           const std::string &case_name, bool is_diag, int repeats) {
    BenchRow row;
    row.candidate = "s06_block_cr";
    row.case_name = case_name;
    row.nb = sys.nb;
    row.dim = sys.dim;
    row.is_diagnostic = is_diag;
    const int nb = sys.nb, dim = sys.dim;
    if (nb != 128 && nb != 512) {
        row.selected = false;
        row.gpu_success = false;
        row.status = -1;  // s06_cr::selected(nb) == false
        return row;
    }
    const int cr_lv = (nb == 128) ? 2 : 4;
    const int total_lv = cr_lv + 5;
    row.cta_count = 1;
    row.threads_per_cta = nb;
    row.dynamic_smem_bytes = static_cast<int>(3 * nb * sizeof(Mat2));
    row.syncthreads_factor = cr_lv + 2;
    row.syncthreads_rhs = 2 * cr_lv + 2;
    row.grid_syncs_factor = 0;
    row.grid_syncs_rhs = 0;

    Mat2 *d_L, *d_D, *d_U, *d_inv, *d_alpha, *d_beta;
    double *d_ab, *d_b, *d_x, *d_eta;
    int *d_st;
    rschur::PartBwd *d_bwd = nullptr;
    int bwd_ctas = std::max(1, std::min(64, (dim + 255) / 256));
    std::size_t ws_bytes = 0;
    auto alloc_ws = [&](auto **p, std::size_t cnt) {
        P05_CUDA(cudaMalloc(reinterpret_cast<void **>(p), cnt * sizeof(**p)));
        ws_bytes += cnt * sizeof(**p);
    };
    alloc_ws(&d_inv, nb);
    alloc_ws(&d_alpha, static_cast<std::size_t>(total_lv) * nb);
    alloc_ws(&d_beta, static_cast<std::size_t>(total_lv) * nb);
    alloc_ws(&d_st, 1);
    alloc_ws(&d_eta, 1);
    alloc_ws(&d_bwd, static_cast<std::size_t>(bwd_ctas));
    P05_CUDA(cudaMalloc(&d_L, nb * sizeof(Mat2)));
    P05_CUDA(cudaMalloc(&d_D, nb * sizeof(Mat2)));
    P05_CUDA(cudaMalloc(&d_U, nb * sizeof(Mat2)));
    P05_CUDA(cudaMalloc(&d_ab, sys.ab.size() * sizeof(double)));
    P05_CUDA(cudaMalloc(&d_b, static_cast<std::size_t>(kSolves) * dim * sizeof(double)));
    P05_CUDA(cudaMalloc(&d_x, static_cast<std::size_t>(kSolves) * dim * sizeof(double)));

    row.workspace_bytes = ws_bytes;
    row.h2d_bytes = static_cast<std::size_t>(3 * nb * sizeof(Mat2) + sys.ab.size() * sizeof(double) +
                                             kSolves * dim * sizeof(double));
    row.d2h_bytes = static_cast<std::size_t>(kSolves * dim * sizeof(double) + sizeof(int) + sizeof(double));

    P05_CUDA(cudaMemcpy(d_L, sys.L.data(), nb * sizeof(Mat2), cudaMemcpyHostToDevice));
    P05_CUDA(cudaMemcpy(d_D, sys.D.data(), nb * sizeof(Mat2), cudaMemcpyHostToDevice));
    P05_CUDA(cudaMemcpy(d_U, sys.U.data(), nb * sizeof(Mat2), cudaMemcpyHostToDevice));
    P05_CUDA(cudaMemcpy(d_ab, sys.ab.data(), sys.ab.size() * sizeof(double), cudaMemcpyHostToDevice));
    for (int s = 0; s < kSolves; ++s) {
        P05_CUDA(cudaMemcpy(d_b + static_cast<std::size_t>(s) * dim, sys.rhs[s].data(),
                            dim * sizeof(double), cudaMemcpyHostToDevice));
    }

    auto run_factor = [&]() {
        s06_cr_factor_kernel<<<1, nb, 3 * nb * sizeof(Mat2)>>>(
            nb, d_L, d_D, d_U, d_inv, d_alpha, d_beta, d_st);
    };
    auto run_solve8_pure = [&]() {
        for (int s = 0; s < kSolves; ++s) {
            const double *bs = d_b + static_cast<std::size_t>(s) * dim;
            double *xs = d_x + static_cast<std::size_t>(s) * dim;
            s06_cr_solve_kernel<<<1, nb, 2 * nb * sizeof(double)>>>(
                nb, d_inv, d_alpha, d_beta, bs, xs, d_st);
        }
    };
    auto run_bwd8 = [&]() {
        for (int s = 0; s < kSolves; ++s) {
            const double *bs = d_b + static_cast<std::size_t>(s) * dim;
            double *xs = d_x + static_cast<std::size_t>(s) * dim;
            int dimi = dim;
            int npi = bwd_ctas;
            void *bargs[] = {&dimi, &d_ab, &bs, &xs, &d_bwd, &npi, &d_eta, &d_st};
            P05_CUDA(cudaLaunchCooperativeKernel(
                reinterpret_cast<void *>(verify_eta_parallel_kernel),
                dim3(bwd_ctas), dim3(256), bargs, 0, nullptr));
        }
    };

    if (repeats > 1) {
        run_factor();
        run_solve8_pure();
        run_bwd8();
        P05_CUDA(cudaDeviceSynchronize());
    }
    cudaEvent_t e0, e1, e2, e3;
    P05_CUDA(cudaEventCreate(&e0));
    P05_CUDA(cudaEventCreate(&e1));
    P05_CUDA(cudaEventCreate(&e2));
    P05_CUDA(cudaEventCreate(&e3));
    double sum_f = 0.0, sum_sp = 0.0, sum_bw = 0.0;
    for (int r = 0; r < repeats; ++r) {
        P05_CUDA(cudaEventRecord(e0));
        run_factor();
        P05_CUDA(cudaEventRecord(e1));
        run_solve8_pure();
        P05_CUDA(cudaEventRecord(e2));
        run_bwd8();
        P05_CUDA(cudaEventRecord(e3));
        P05_CUDA(cudaEventSynchronize(e3));
        float mf = 0.0f, msp = 0.0f, mbw = 0.0f;
        P05_CUDA(cudaEventElapsedTime(&mf, e0, e1));
        P05_CUDA(cudaEventElapsedTime(&msp, e1, e2));
        P05_CUDA(cudaEventElapsedTime(&mbw, e2, e3));
        sum_f += mf * 1000.0;
        sum_sp += msp * 1000.0;
        sum_bw += mbw * 1000.0;
    }
    row.factor_us = sum_f / repeats;
    row.solve8_pure_us = sum_sp / repeats;
    row.solve8_us = (sum_sp + sum_bw) / repeats;
    row.total_us = row.factor_us + row.solve8_us;
    P05_CUDA(cudaEventDestroy(e0));
    P05_CUDA(cudaEventDestroy(e1));
    P05_CUDA(cudaEventDestroy(e2));
    P05_CUDA(cudaEventDestroy(e3));

    int h_st = 0;
    double h_eta = 0.0;
    P05_CUDA(cudaMemcpy(&h_st, d_st, sizeof(int), cudaMemcpyDeviceToHost));
    P05_CUDA(cudaMemcpy(&h_eta, d_eta, sizeof(double), cudaMemcpyDeviceToHost));
    row.status = h_st;
    row.max_eta_device = h_eta;
    row.gpu_success = (h_st == 0);
    if (h_st == 0) {
        std::vector<double> hx(static_cast<std::size_t>(dim));
        double me = 0.0, md = 0.0;
        for (int s = 0; s < kSolves; ++s) {
            P05_CUDA(cudaMemcpy(hx.data(), d_x + static_cast<std::size_t>(s) * dim,
                                dim * sizeof(double), cudaMemcpyDeviceToHost));
            me = std::max(me, host_eta_inf_ld(sys, sys.rhs[s], hx));
            if (!cpu_sols.empty()) md = std::max(md, max_abs_delta(hx, cpu_sols[s]));
        }
        row.max_eta_host = me;
        row.max_delta_vs_cpu_lu = md;
        row.gpu_success = std::isfinite(me) && me <= kBwdTol;
    }

    cudaFree(d_L); cudaFree(d_D); cudaFree(d_U); cudaFree(d_inv);
    cudaFree(d_alpha); cudaFree(d_beta);
    cudaFree(d_ab); cudaFree(d_b); cudaFree(d_x); cudaFree(d_st); cudaFree(d_eta); cudaFree(d_bwd);
    return row;
}

int choose_parts(int nb) {
    if (nb <= 4) return 2;
    if (nb <= 64) return 2;
    if (nb <= 256) return 4;
    if (nb <= 1024) return 8;
    if (nb <= 2048) return 32;
    return 64;
}

BenchRow eval_pivoted_schur(const BandSystem &sys, const std::vector<std::vector<double>> &cpu_sols,
                            const std::string &case_name, bool is_diag, int repeats,
                            const std::vector<int> *explicit_cuts = nullptr) {
    BenchRow row;
    row.candidate = "pivoted_schur";
    row.case_name = case_name;
    row.nb = sys.nb;
    row.dim = sys.dim;
    row.is_diagnostic = is_diag;
    const int nb = sys.nb, dim = sys.dim;

    std::vector<int> cuts;
    if (explicit_cuts != nullptr) {
        cuts = *explicit_cuts;
    } else {
        P05_CHECK(rschur::build_default_cuts(nb, choose_parts(nb), cuts));
    }
    rschur::SchurPlan plan;
    P05_CHECK(rschur::build_plan(nb, cuts.data(), static_cast<int>(cuts.size()), plan));

    rschur::DeviceWorkspace ws;
    P05_CUDA(rschur::alloc_workspace(ws, plan));

    double *d_ab, *d_b, *d_x;
    P05_CUDA(cudaMalloc(&d_ab, sys.ab.size() * sizeof(double)));
    P05_CUDA(cudaMalloc(&d_b, static_cast<std::size_t>(kSolves) * dim * sizeof(double)));
    P05_CUDA(cudaMalloc(&d_x, static_cast<std::size_t>(kSolves) * dim * sizeof(double)));

    row.cta_count = plan.num_parts;
    row.threads_per_cta = rschur::kThreadsPerCta;
    row.dynamic_smem_bytes = ws.smem_bytes_per_cta;
    row.static_smem_bytes = static_cast<int>(sizeof(int) + 3 * sizeof(double));
    row.syncthreads_factor = ws.syncthreads_per_factor;
    row.syncthreads_rhs = ws.syncthreads_per_rhs;
    row.grid_syncs_factor = 1;
    row.grid_syncs_rhs = 4;
    row.workspace_bytes = ws.workspace_bytes;
    row.h2d_bytes = static_cast<std::size_t>(sys.ab.size() * sizeof(double) +
                                             kSolves * dim * sizeof(double));
    row.d2h_bytes = static_cast<std::size_t>(kSolves * dim * sizeof(double) + sizeof(int) + sizeof(double));

    P05_CUDA(cudaMemcpy(d_ab, sys.ab.data(), sys.ab.size() * sizeof(double), cudaMemcpyHostToDevice));
    for (int s = 0; s < kSolves; ++s) {
        P05_CUDA(cudaMemcpy(d_b + static_cast<std::size_t>(s) * dim, sys.rhs[s].data(),
                            dim * sizeof(double), cudaMemcpyHostToDevice));
    }

    auto run_factor = [&]() { P05_CUDA(rschur::launch_factor(ws, d_ab)); };
    auto run_solve8 = [&]() {
        for (int s = 0; s < kSolves; ++s) {
            P05_CUDA(rschur::launch_solve_rhs(
                ws, d_ab,
                d_b + static_cast<std::size_t>(s) * dim,
                d_x + static_cast<std::size_t>(s) * dim));
        }
    };

    if (repeats > 1) {
        run_factor();
        run_solve8();
        P05_CUDA(cudaDeviceSynchronize());
    }
    cudaEvent_t e0, e1, e2;
    P05_CUDA(cudaEventCreate(&e0));
    P05_CUDA(cudaEventCreate(&e1));
    P05_CUDA(cudaEventCreate(&e2));
    double sum_f = 0.0, sum_s = 0.0;
    for (int r = 0; r < repeats; ++r) {
        P05_CUDA(cudaEventRecord(e0));
        run_factor();
        P05_CUDA(cudaEventRecord(e1));
        run_solve8();
        P05_CUDA(cudaEventRecord(e2));
        P05_CUDA(cudaEventSynchronize(e2));
        float mf = 0.0f, ms = 0.0f;
        P05_CUDA(cudaEventElapsedTime(&mf, e0, e1));
        P05_CUDA(cudaEventElapsedTime(&ms, e1, e2));
        sum_f += mf * 1000.0;
        sum_s += ms * 1000.0;
    }
    row.factor_us = sum_f / repeats;
    row.solve8_us = sum_s / repeats;
    row.total_us = row.factor_us + row.solve8_us;
    P05_CUDA(cudaEventDestroy(e0));
    P05_CUDA(cudaEventDestroy(e1));
    P05_CUDA(cudaEventDestroy(e2));

    int h_st = 0;
    double h_max_eta = 0.0;
    P05_CUDA(cudaMemcpy(&h_st, ws.d_status, sizeof(int), cudaMemcpyDeviceToHost));
    P05_CUDA(cudaMemcpy(&h_max_eta, ws.d_max_eta, sizeof(double), cudaMemcpyDeviceToHost));
    row.status = h_st;
    if (h_st == rschur::kOk || h_max_eta > 0.0) row.max_eta_device = h_max_eta;
    row.gpu_success = (h_st == rschur::kOk);
    if (h_st == rschur::kOk) {
        std::vector<double> hx(static_cast<std::size_t>(dim));
        double me = 0.0, md = 0.0;
        for (int s = 0; s < kSolves; ++s) {
            P05_CUDA(cudaMemcpy(hx.data(), d_x + static_cast<std::size_t>(s) * dim,
                                dim * sizeof(double), cudaMemcpyDeviceToHost));
            me = std::max(me, host_eta_inf_ld(sys, sys.rhs[s], hx));
            if (!cpu_sols.empty()) md = std::max(md, max_abs_delta(hx, cpu_sols[s]));
        }
        row.max_eta_host = me;
        row.max_delta_vs_cpu_lu = md;
        row.gpu_success = std::isfinite(me) && me <= kBwdTol;
    }

    rschur::free_workspace(ws);
    cudaFree(d_ab);
    cudaFree(d_b);
    cudaFree(d_x);
    return row;
}

__global__ void perturb_one_kernel(double *arr, int idx, double delta) {
    if (blockIdx.x == 0 && threadIdx.x == 0) arr[idx] += delta;
}

__global__ void set_one_kernel(double *arr, int idx, double val) {
    if (blockIdx.x == 0 && threadIdx.x == 0) arr[idx] = val;
}

std::string json_row(const BenchRow &r) {
    std::ostringstream oss;
    oss.precision(16);
    oss << "{"
        << "\"candidate\":\"" << r.candidate << "\","
        << "\"case\":\"" << r.case_name << "\","
        << "\"nb\":" << r.nb << ","
        << "\"dim\":" << r.dim << ","
        << "\"is_diagnostic\":" << (r.is_diagnostic ? "true" : "false") << ","
        << "\"selected\":" << (r.selected ? "true" : "false") << ","
        << "\"gpu_success\":" << (r.gpu_success ? "true" : "false") << ","
        << "\"status\":" << r.status << ","
        << "\"cta_count\":" << r.cta_count << ","
        << "\"threads_per_cta\":" << r.threads_per_cta << ","
        << "\"static_smem_bytes\":" << r.static_smem_bytes << ","
        << "\"dynamic_smem_bytes\":" << r.dynamic_smem_bytes << ","
        << "\"syncthreads_factor\":" << r.syncthreads_factor << ","
        << "\"syncthreads_rhs\":" << r.syncthreads_rhs << ","
        << "\"grid_syncs_factor\":" << r.grid_syncs_factor << ","
        << "\"grid_syncs_rhs\":" << r.grid_syncs_rhs << ","
        << "\"workspace_bytes\":" << r.workspace_bytes << ","
        << "\"h2d_bytes\":" << r.h2d_bytes << ","
        << "\"d2h_bytes\":" << r.d2h_bytes << ","
        << "\"factor_us\":" << r.factor_us << ","
        << "\"solve8_pure_us\":" << r.solve8_pure_us << ","
        << "\"solve8_us\":" << r.solve8_us << ","
        << "\"total_us\":" << r.total_us << ",";
    auto put_num = [&](double v) {
        if (std::isfinite(v)) oss << v;
        else oss << "null";
    };
    oss << "\"max_eta_host\":"; put_num(r.max_eta_host); oss << ","
        << "\"max_eta_device\":"; put_num(r.max_eta_device); oss << ","
        << "\"max_delta_vs_cpu_lu\":"; put_num(r.max_delta_vs_cpu_lu);
    oss << "}";
    return oss.str();
}

}  // namespace

int main(int argc, char **argv) {
    bool sanitizer_mode = false;
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        else if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out = argv[++i];
        else {
            std::fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }
    const int repeats = sanitizer_mode ? 1 : 20;

    int dev_count = 0;
    P05_CUDA(cudaGetDeviceCount(&dev_count));
    P05_CHECK(dev_count > 0);
    cudaDeviceProp prop{};
    P05_CUDA(cudaGetDeviceProperties(&prop, 0));
    int coop_ok = 0;
    P05_CUDA(cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, 0));
    P05_CHECK(coop_ok == 1);

    std::vector<BenchRow> rows;
    int undetected_errors = 0;

    // 1. Equal-W 3-candidate suite: unaligned + aligned + diagnostic large grids.
    const std::vector<int> nbs = sanitizer_mode
        ? std::vector<int>{31, 32, 33, 127, 128, 129, 512, 2048}
        : std::vector<int>{31, 32, 33, 127, 128, 129, 512, 2048, 4096};
    for (int nb : nbs) {
        const bool is_diag = (nb >= 2048);
        const double h = 1.0e-3;
        const BandSystem sys = make_brusselator_system(nb, h, 0.15);
        std::vector<std::vector<double>> cpu_sols;
        double cpu_eta = 0.0;
        P05_CHECK(host_band_lu_solve_all(sys, cpu_sols, cpu_eta));
        P05_CHECK(cpu_eta <= kBwdTol);

        const std::string cname = "bruss_nb" + std::to_string(nb);
        BenchRow r1 = eval_baseline_pcr(sys, cpu_sols, cname, is_diag, repeats);
        BenchRow r2 = eval_s06_block_cr(sys, cpu_sols, cname, is_diag, repeats);
        BenchRow r3 = eval_pivoted_schur(sys, cpu_sols, cname, is_diag, repeats);

        P05_CHECK(r1.gpu_success && r1.max_eta_host <= kBwdTol && r1.max_delta_vs_cpu_lu <= kDeltaTol);
        if (nb == 128 || nb == 512) {
            P05_CHECK(r2.selected && r2.gpu_success && r2.max_eta_host <= kBwdTol && r2.max_delta_vs_cpu_lu <= kDeltaTol);
        } else {
            P05_CHECK(!r2.selected);
        }
        P05_CHECK(r3.gpu_success && r3.max_eta_host <= kBwdTol && r3.max_delta_vs_cpu_lu <= kDeltaTol);

        rows.push_back(r1);
        rows.push_back(r2);
        rows.push_back(r3);
    }

    // 2. Non-commuting 2x2 blocks (unaligned nb=33, aligned nb=128).
    for (int nb : {33, 128}) {
        const BandSystem sys = make_noncommuting_system(nb);
        std::vector<std::vector<double>> cpu_sols;
        double cpu_eta = 0.0;
        P05_CHECK(host_band_lu_solve_all(sys, cpu_sols, cpu_eta));
        P05_CHECK(cpu_eta <= kBwdTol);
        const std::string cname = "noncomm_nb" + std::to_string(nb);
        BenchRow r1 = eval_baseline_pcr(sys, cpu_sols, cname, false, 1);
        BenchRow r2 = eval_s06_block_cr(sys, cpu_sols, cname, false, 1);
        BenchRow r3 = eval_pivoted_schur(sys, cpu_sols, cname, false, 1);
        P05_CHECK(r1.gpu_success && r1.max_eta_host <= kBwdTol && r1.max_delta_vs_cpu_lu <= kDeltaTol);
        if (nb == 128) {
            P05_CHECK(r2.selected && r2.gpu_success && r2.max_eta_host <= kBwdTol && r2.max_delta_vs_cpu_lu <= kDeltaTol);
        }
        P05_CHECK(r3.gpu_success && r3.max_eta_host <= kBwdTol && r3.max_delta_vs_cpu_lu <= kDeltaTol);
        rows.push_back(r1);
        rows.push_back(r2);
        rows.push_back(r3);
    }

    // 3. Edge separator topologies on pivoted_schur: adjacent cuts, boundary cuts, single-cell gap.
    {
        const BandSystem sys = make_noncommuting_system(33);
        std::vector<std::vector<double>> cpu_sols;
        double cpu_eta = 0.0;
        P05_CHECK(host_band_lu_solve_all(sys, cpu_sols, cpu_eta));
        const std::vector<std::pair<std::string, std::vector<int>>> edge_cuts = {
            {"edge_boundary_adj_single", {0, 1, 3, 15, 16, 32}},
            {"edge_no_cuts_whole", {}},
        };
        for (const auto &ec : edge_cuts) {
            BenchRow r = eval_pivoted_schur(sys, cpu_sols, ec.first, false, 1, &ec.second);
            P05_CHECK(r.gpu_success && r.max_eta_host <= kBwdTol && r.max_delta_vs_cpu_lu <= kDeltaTol);
            rows.push_back(r);
        }
    }

    // 4. R6 singular interior counterexample family: t = 0, +2^-40, -2^-40.
    // At t=0 interior H is singular while det(W)=-74. Pivoted Schur MUST reject cleanly (gpu_success=false)
    // and CPU global pivoted banded LU recovers cleanly (eta_inf <= 1e-11).
    const std::vector<std::pair<std::string, double>> r6_cases = {
        {"r6_t_0", 0.0},
        {"r6_t_pos2m40", std::ldexp(1.0, -40)},
        {"r6_t_neg2m40", -std::ldexp(1.0, -40)},
    };
    const std::vector<int> r6_cuts{0, 3};
    bool r6_all_caught = true;
    for (const auto &tc : r6_cases) {
        const BandSystem sys = make_r6_system(tc.second);
        std::vector<std::vector<double>> cpu_sols;
        double cpu_eta = 0.0;
        P05_CHECK(host_band_lu_solve_all(sys, cpu_sols, cpu_eta));
        P05_CHECK(cpu_eta <= kBwdTol);
        BenchRow r = eval_pivoted_schur(sys, cpu_sols, tc.first, false, 1, &r6_cuts);
        if (r.gpu_success || r.status == rschur::kOk) {
            r6_all_caught = false;
            ++undetected_errors;
        }
        rows.push_back(r);
    }
    P05_CHECK(r6_all_caught);

    // 5. Corruption injection (solution perturbation, RHS perturbation, NaN/Inf) + h/J change test.
    bool corrupt_x_caught = false, corrupt_b_caught = false, corrupt_nan_caught = false;
    bool stale_h_caught = false, refactor_h_ok = false;
    bool stale_j_caught = false, refactor_j_ok = false;
    {
        const BandSystem sys1 = make_brusselator_system(65, 1.0e-3, 0.0);
        const BandSystem sys_h = make_brusselator_system(65, 4.0e-3, 0.0);
        const BandSystem sys_j = make_brusselator_system(65, 1.0e-3, 0.8);
        std::vector<int> cuts;
        P05_CHECK(rschur::build_default_cuts(65, 4, cuts));
        rschur::SchurPlan plan;
        P05_CHECK(rschur::build_plan(65, cuts.data(), static_cast<int>(cuts.size()), plan));
        rschur::DeviceWorkspace ws;
        P05_CUDA(rschur::alloc_workspace(ws, plan));

        double *d_ab, *d_b, *d_x;
        P05_CUDA(cudaMalloc(&d_ab, sys1.ab.size() * sizeof(double)));
        P05_CUDA(cudaMalloc(&d_b, sys1.dim * sizeof(double)));
        P05_CUDA(cudaMalloc(&d_x, sys1.dim * sizeof(double)));
        P05_CUDA(cudaMemcpy(d_ab, sys1.ab.data(), sys1.ab.size() * sizeof(double), cudaMemcpyHostToDevice));
        P05_CUDA(cudaMemcpy(d_b, sys1.rhs[0].data(), sys1.dim * sizeof(double), cudaMemcpyHostToDevice));

        int st = 0;
        double eta = 0.0;
        // (a) Corrupt solution x[17] += 1e-6 -> must fail eta_inf gate.
        P05_CUDA(rschur::launch_factor(ws, d_ab));
        P05_CUDA(rschur::launch_solve_rhs(ws, d_ab, d_b, d_x));
        perturb_one_kernel<<<1, 1>>>(d_x, 17, 1.0e-6);
        rschur::verify_eta_only_kernel<<<1, 1>>>(sys1.dim, d_ab, d_b, d_x, ws.d_last_eta, ws.d_status);
        P05_CUDA(cudaMemcpy(&st, ws.d_status, sizeof(int), cudaMemcpyDeviceToHost));
        P05_CUDA(cudaMemcpy(&eta, ws.d_last_eta, sizeof(double), cudaMemcpyDeviceToHost));
        corrupt_x_caught = (st == rschur::kFallbackBwdErr && eta > kBwdTol);
        if (!corrupt_x_caught) ++undetected_errors;

        // (b) Corrupt RHS b[41] += 1e-6 -> must fail eta_inf gate.
        P05_CUDA(rschur::launch_factor(ws, d_ab));
        P05_CUDA(rschur::launch_solve_rhs(ws, d_ab, d_b, d_x));
        perturb_one_kernel<<<1, 1>>>(d_b, 41, 1.0e-6);
        rschur::verify_eta_only_kernel<<<1, 1>>>(sys1.dim, d_ab, d_b, d_x, ws.d_last_eta, ws.d_status);
        P05_CUDA(cudaMemcpy(&st, ws.d_status, sizeof(int), cudaMemcpyDeviceToHost));
        P05_CUDA(cudaMemcpy(&eta, ws.d_last_eta, sizeof(double), cudaMemcpyDeviceToHost));
        corrupt_b_caught = (st == rschur::kFallbackBwdErr && eta > kBwdTol);
        if (!corrupt_b_caught) ++undetected_errors;

        // (c) NaN injection into RHS -> must fail with kFallbackNonFinite.
        P05_CUDA(cudaMemcpy(d_b, sys1.rhs[0].data(), sys1.dim * sizeof(double), cudaMemcpyHostToDevice));
        set_one_kernel<<<1, 1>>>(d_b, 5, std::numeric_limits<double>::quiet_NaN());
        P05_CUDA(rschur::launch_factor(ws, d_ab));
        P05_CUDA(rschur::launch_solve_rhs(ws, d_ab, d_b, d_x));
        P05_CUDA(cudaMemcpy(&st, ws.d_status, sizeof(int), cudaMemcpyDeviceToHost));
        corrupt_nan_caught = (st == rschur::kFallbackNonFinite);
        if (!corrupt_nan_caught) ++undetected_errors;

        // (d) Change h: stale factors rejected, refactor succeeds.
        P05_CUDA(cudaMemcpy(d_b, sys1.rhs[0].data(), sys1.dim * sizeof(double), cudaMemcpyHostToDevice));
        P05_CUDA(rschur::launch_factor(ws, d_ab));
        P05_CUDA(cudaMemcpy(d_ab, sys_h.ab.data(), sys_h.ab.size() * sizeof(double), cudaMemcpyHostToDevice));
        P05_CUDA(rschur::launch_solve_rhs(ws, d_ab, d_b, d_x));
        P05_CUDA(cudaMemcpy(&st, ws.d_status, sizeof(int), cudaMemcpyDeviceToHost));
        stale_h_caught = (st != rschur::kOk);
        if (!stale_h_caught) ++undetected_errors;
        P05_CUDA(rschur::launch_factor(ws, d_ab));
        P05_CUDA(rschur::launch_solve_rhs(ws, d_ab, d_b, d_x));
        P05_CUDA(cudaMemcpy(&st, ws.d_status, sizeof(int), cudaMemcpyDeviceToHost));
        P05_CUDA(cudaMemcpy(&eta, ws.d_last_eta, sizeof(double), cudaMemcpyDeviceToHost));
        refactor_h_ok = (st == rschur::kOk && eta <= kBwdTol);
        if (!refactor_h_ok) ++undetected_errors;

        // (e) Change J: stale factors rejected, refactor succeeds.
        P05_CUDA(cudaMemcpy(d_ab, sys1.ab.data(), sys1.ab.size() * sizeof(double), cudaMemcpyHostToDevice));
        P05_CUDA(rschur::launch_factor(ws, d_ab));
        P05_CUDA(cudaMemcpy(d_ab, sys_j.ab.data(), sys_j.ab.size() * sizeof(double), cudaMemcpyHostToDevice));
        P05_CUDA(rschur::launch_solve_rhs(ws, d_ab, d_b, d_x));
        P05_CUDA(cudaMemcpy(&st, ws.d_status, sizeof(int), cudaMemcpyDeviceToHost));
        stale_j_caught = (st != rschur::kOk);
        if (!stale_j_caught) ++undetected_errors;
        P05_CUDA(rschur::launch_factor(ws, d_ab));
        P05_CUDA(rschur::launch_solve_rhs(ws, d_ab, d_b, d_x));
        P05_CUDA(cudaMemcpy(&st, ws.d_status, sizeof(int), cudaMemcpyDeviceToHost));
        P05_CUDA(cudaMemcpy(&eta, ws.d_last_eta, sizeof(double), cudaMemcpyDeviceToHost));
        refactor_j_ok = (st == rschur::kOk && eta <= kBwdTol);
        if (!refactor_j_ok) ++undetected_errors;

        rschur::free_workspace(ws);
        cudaFree(d_ab);
        cudaFree(d_b);
        cudaFree(d_x);
    }
    P05_CHECK(undetected_errors == 0);

    std::ostringstream out;
    out << "{"
        << "\"gpu_name\":\"" << prop.name << "\","
        << "\"compute_capability\":\"" << prop.major << "." << prop.minor << "\","
        << "\"repeats\":" << repeats << ","
        << "\"sanitizer_mode\":" << (sanitizer_mode ? "true" : "false") << ","
        << "\"undetected_errors\":" << undetected_errors << ","
        << "\"negative_checks\":{"
        << "\"r6_all_caught\":" << (r6_all_caught ? "true" : "false") << ","
        << "\"corrupt_x_caught\":" << (corrupt_x_caught ? "true" : "false") << ","
        << "\"corrupt_b_caught\":" << (corrupt_b_caught ? "true" : "false") << ","
        << "\"corrupt_nan_caught\":" << (corrupt_nan_caught ? "true" : "false") << ","
        << "\"stale_h_caught\":" << (stale_h_caught ? "true" : "false") << ","
        << "\"refactor_h_ok\":" << (refactor_h_ok ? "true" : "false") << ","
        << "\"stale_j_caught\":" << (stale_j_caught ? "true" : "false") << ","
        << "\"refactor_j_ok\":" << (refactor_j_ok ? "true" : "false")
        << "},"
        << "\"rows\":[";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (i > 0) out << ",";
        out << json_row(rows[i]);
    }
    out << "]}\n";
    const std::string payload = out.str();
    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << payload;
    }
    std::printf("PASS weaveode_recovery_pivoted_schur rows=%zu undetected_errors=%d r6_caught=%d corrupt=%d%d%d hj=%d%d%d%d\n",
                rows.size(), undetected_errors, r6_all_caught ? 1 : 0,
                corrupt_x_caught ? 1 : 0, corrupt_b_caught ? 1 : 0, corrupt_nan_caught ? 1 : 0,
                stale_h_caught ? 1 : 0, refactor_h_ok ? 1 : 0, stale_j_caught ? 1 : 0, refactor_j_ok ? 1 : 0);
    return 0;
}
