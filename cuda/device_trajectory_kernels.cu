#include "mosaic_ode/poly_backbone.hpp"
#include "mosaic_ode/step_fingerprint.hpp"
#include "mosaic_ode/trajectory_cuda_kernels.hpp"
#include "pde_workspace_internal.cuh"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace mosaic_ode::gpu {
namespace {

namespace cg = cooperative_groups;

constexpr int kTrajBlockSize = 256;
constexpr int kTrajDynBlockSize = 512;
constexpr int kTrajTileSize = 16;
constexpr int kTrajHaloTile = 18;
constexpr int kTrajNumWarps = kTrajBlockSize / 32;
constexpr int kTrajDynNumWarps = kTrajDynBlockSize / 32;
constexpr int kTrajSmemPcrMaxBlocks = 256;
constexpr int kTrajDynSmemPcrMaxBlocks = 1024;
constexpr int kTrajDynItemsPerThread = 2;
constexpr std::size_t kTrajOutHeaderBytes = 128u;
constexpr int kTrajMaxGridCap = 256;

static_assert(sizeof(Mat2) == 32u && alignof(Mat2) == 8u, "Mat2 layout mismatch for dynamic smem aliasing");

struct alignas(64) DeviceRodasTableau {
    double gamma;
    double b_code[8];
    double A[64];
    double C[64];
    double dense_H[24];
};

struct alignas(64) DeviceTrajSummary {
    double last_t;
    double last_h;
    double last_backward_error;
    double max_backward_error;
    double last_wrms;
    uint64_t accepted_steps;
    uint64_t rejected_steps;
    uint64_t rhs_evals;
    uint64_t linear_factorizations;
    uint64_t linear_solves;
    uint64_t next_output_idx;
    int32_t fallback_triggered;
    int32_t fallback_reason;
    int32_t reserved0;
    int32_t reserved1;
    uint64_t pad[3];
};

static_assert(sizeof(DeviceTrajSummary) == kTrajOutHeaderBytes,
              "DeviceTrajSummary must match kTrajOutHeaderBytes with no uninitialized padding");

struct alignas(64) DeviceRodasCtrl {
    double t_cur;
    double h_prop;
    double h_acc;
    double err_acc;
    double last_bwd;
    double max_bwd;
    double last_wrms;
    uint64_t attempts;
    uint64_t accepted_steps;
    uint64_t rejected_steps;
    uint64_t rhs_evals;
    uint64_t linear_factorizations;
    uint64_t linear_solves;
    uint64_t next_out_idx;
    int32_t has_acc_history;
    int32_t prev_rejected;
    int32_t f0_valid;
    int32_t y_cur_slot;
    int32_t stop_flag;
    int32_t fallback_reason;
    int32_t reserved0;
    int32_t reserved1;
    uint64_t pad[6];
};

struct alignas(64) DeviceErkCtrl {
    double t_cur;
    double h_prop;
    double h_acc;
    double err_acc;
    double last_wrms;
    uint64_t attempts;
    uint64_t accepted_steps;
    uint64_t rejected_steps;
    uint64_t rhs_evals;
    uint64_t next_out_idx;
    int32_t has_acc_history;
    int32_t prev_rejected;
    int32_t f0_valid;
    int32_t y_cur_slot;
    int32_t k0_slot;
    int32_t k6_slot;
    int32_t stop_flag;
    int32_t fallback_reason;
    uint64_t pad[2];
};

static_assert((sizeof(DeviceRodasCtrl) % 8u) == 0u, "DeviceRodasCtrl multiple of 8");
static_assert((sizeof(DeviceErkCtrl) % 8u) == 0u, "DeviceErkCtrl multiple of 8");

template <typename T>
__device__ __forceinline__ void store_u64_volatile(T *dst, const T &val) {
    auto *d = reinterpret_cast<volatile unsigned long long *>(dst);
    const auto *s = reinterpret_cast<const unsigned long long *>(&val);
    constexpr int kWords = static_cast<int>(sizeof(T) / 8u);
    for (int i = 0; i < kWords; ++i) {
        d[i] = s[i];
    }
}

template <typename T>
__device__ __forceinline__ T load_u64_volatile(const T *src) {
    T val{};
    const auto *s = reinterpret_cast<const volatile unsigned long long *>(src);
    auto *d = reinterpret_cast<unsigned long long *>(&val);
    constexpr int kWords = static_cast<int>(sizeof(T) / 8u);
    for (int i = 0; i < kWords; ++i) {
        d[i] = s[i];
    }
    return val;
}

// Exact DOPRI5 & TSIT5 tableaux and quartic dense output weights from cpp/integrators/dopri5_session.cpp.
struct DeviceErkTableau {
    double c[7];
    double A[7][7];
    double err_w[7];
    double dense_d[7];
};

__device__ constexpr DeviceErkTableau kDevDopri5{
    {0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0},
    {
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0},
        {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0},
        {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0, 0.0},
        {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0},
    },
    {71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0,
     -1.0 / 40.0},
    {
        -12715105075.0 / 11282082432.0,
        0.0,
        87487479700.0 / 32700410799.0,
        -10690763975.0 / 1880347072.0,
        701980252875.0 / 199316789632.0,
        -1453857185.0 / 822651844.0,
        69997945.0 / 29380423.0,
    },
};

__device__ constexpr DeviceErkTableau kDevTsit5{
    {0.0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0},
    {
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.161, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.008480655492356992, 0.3354806554923570, 0.0, 0.0, 0.0, 0.0, 0.0},
        {2.8971530571054944, -6.359448489975075, 4.362295432869581, 0.0, 0.0, 0.0, 0.0},
        {5.32586482843926, -11.74888356406283, 7.495539342889836, -0.09249506636175525, 0.0, 0.0, 0.0},
        {5.86145544294642, -12.92096931784711, 8.159367898576159, -0.07158497328140100,
         -0.02826905039406838, 0.0, 0.0},
        {0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742,
         -3.290069515436081, 2.324710524099774, 0.0},
    },
    {0.001780011052236019, 0.0008164344596214759, -0.007880878010234571, 0.14471100717326268,
     -0.5823571654526107, 0.45808210592923904, -1.0 / 66.0},
    {
        -0.9094322442332105,
        0.1675905547539352,
        1.8545989824582099,
        -4.869163534275712,
        0.38023592987152477,
        2.098977270253027,
        1.2771930411722257,
    },
};

struct RodasKernelParams {
    std::size_t n;
    std::size_t n_blocks;
    std::size_t n_outputs;
    double alpha;
    double A;
    double B;
    double rtol;
    double atol;
    double initial_step;
    double min_step;
    double max_step;
    double safety;
    double min_factor;
    double max_factor;
    double reject_max_factor;
    uint64_t max_attempts;
    uint32_t flags;
    uint32_t fault_inject_step;
    int32_t controller_kind;
    int32_t handoff_active;
    int32_t has_acc_history;
    int32_t prev_rejected;
    double init_h_acc;
    double init_err_acc;
};

struct ErkKernelParams {
    int32_t model_id;
    int32_t method_id;
    int32_t side;
    int32_t controller_kind;
    std::size_t dim;
    std::size_t n_outputs;
    double rtol;
    double atol;
    double initial_step;
    double min_step;
    double max_step;
    double safety;
    double min_factor;
    double max_factor;
    double reject_max_factor;
    uint64_t max_attempts;
    uint32_t flags;
    uint32_t handoff_active;
    int32_t has_acc_history;
    int32_t prev_rejected;
    double init_h_acc;
    double init_err_acc;
};

template <bool kCoop>
__device__ __forceinline__ void grid_barrier() {
    asm volatile("" ::: "memory");
    if constexpr (kCoop) {
        cg::this_grid().sync();
    } else {
        __syncthreads();
    }
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ double clamp_d(double x, double lo, double hi) {
    return fmin(fmax(x, lo), hi);
}

__device__ __forceinline__ int clamp_i(int x, int side) {
    return min(max(x, 0), side - 1);
}

__device__ __forceinline__ int wrap_i(int x, int side) {
    const int r = x % side;
    return (r < 0) ? (r + side) : r;
}

__device__ __forceinline__ double compute_accept_factor(
    int controller_kind,
    double wrms,
    double h,
    double h_acc,
    double err_acc,
    int has_acc_history,
    int prev_rejected,
    int clipped,
    double safety,
    double min_factor,
    double max_factor) {
    double factor = max_factor;
    if (wrms > 0.0) {
        const double f_i = clamp_d(safety * pow(wrms, -0.2), min_factor, max_factor);
        factor = f_i;
        if (controller_kind == MOSAIC_TRAJ_CTRL_PI && has_acc_history != 0) {
            const double err_prev = fmax(1.0e-4, err_acc);
            factor = clamp_d(
                safety * pow(wrms, -0.14) * pow(err_prev, 0.08),
                min_factor,
                max_factor);
        } else if (controller_kind == MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED &&
                   has_acc_history != 0 && clipped == 0) {
            const double err_prev = fmax(1.0e-2, err_acc);
            const double f_p = clamp_d(
                safety * (h / h_acc) * pow(err_prev / (wrms * wrms), 0.2),
                min_factor,
                max_factor);
            factor = fmin(f_i, f_p);
        }
    }
    if (prev_rejected != 0) {
        factor = fmin(factor, 1.0);
    }
    return factor;
}

__device__ __forceinline__ double finalize_wrms_dd(
    std::size_t n, double max_r, Dd total, int has_inf) {
    if (has_inf != 0) {
        return __longlong_as_double(0x7ff0000000000000LL);
    }
    if (!(max_r > 0.0)) {
        return 0.0;
    }
    const double dn = static_cast<double>(n);
    const double q1 = total.hi / dn;
    const Dd p = dd_two_prod(q1, dn);
    const double r = (total.hi - p.hi) - p.lo + total.lo;
    const double mean = q1 + r / dn;
    const double root = sqrt(fmax(0.0, mean));
    const bool use_scaling = (max_r > 1.0e140 || max_r < 1.0e-140);
    return use_scaling ? (max_r * root) : root;
}

__device__ __forceinline__ void block_reduce_or_store(
    int val,
    int *__restrict__ s_or,
    int *__restrict__ d_part) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    val = pde_warp_reduce_or(val);
    if (lane == 0) s_or[warp] = val;
    __syncthreads();
    if (warp == 0) {
        int v = (lane < kTrajNumWarps) ? s_or[lane] : 0;
        v = pde_warp_reduce_or(v);
        if (lane == 0) d_part[blockIdx.x] = v;
    }
    __syncthreads();
}

__device__ __forceinline__ void block_reduce_dd_store(
    Dd val,
    double *__restrict__ s_hi,
    double *__restrict__ s_lo,
    double *__restrict__ d_hi,
    double *__restrict__ d_lo) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    val = pde_warp_reduce_dd(val);
    if (lane == 0) {
        s_hi[warp] = val.hi;
        s_lo[warp] = val.lo;
    }
    __syncthreads();
    if (warp == 0) {
        Dd v{(lane < kTrajNumWarps) ? s_hi[lane] : 0.0,
             (lane < kTrajNumWarps) ? s_lo[lane] : 0.0};
        v = pde_warp_reduce_dd(v);
        if (lane == 0) {
            d_hi[blockIdx.x] = v.hi;
            d_lo[blockIdx.x] = v.lo;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void brusselator_eval_cell_traj(
    std::size_t i,
    std::size_t n_blocks,
    const double *__restrict__ y,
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
    fu = A + u * u * v - (B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
    fv = B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
}

__device__ __forceinline__ Mat2 brusselator_diag_block_traj(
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

// ----------------------------------------------------------------------------
// Kernel 1A: Single-block shared-memory PCR RODAS5P Brusselator trajectory (n <= 512)
// ----------------------------------------------------------------------------
__global__ void rodas5p_brusselator_traj_smem_kernel(
    RodasKernelParams p,
    const DeviceRodasTableau *__restrict__ tab,
    const double *__restrict__ in_pack,
    unsigned char *__restrict__ out_pack,
    double *__restrict__ y_buf0,
    double *__restrict__ y_buf1,
    double *__restrict__ f0,
    double *__restrict__ stage_state,
    double *__restrict__ stage_rhs,
    double *__restrict__ u_stages,
    Mat2 *__restrict__ alpha_lvl,
    Mat2 *__restrict__ beta_lvl,
    mosaic_traj_step_meta *__restrict__ audit_meta,
    double *__restrict__ audit_y0,
    double *__restrict__ audit_y1,
    uint64_t audit_cap) {
    __shared__ Mat2 s_L[kTrajSmemPcrMaxBlocks];
    __shared__ Mat2 s_U[kTrajSmemPcrMaxBlocks];
    __shared__ Mat2 s_Dinv[kTrajSmemPcrMaxBlocks];
    __shared__ double s_r0[kTrajSmemPcrMaxBlocks];
    __shared__ double s_r1[kTrajSmemPcrMaxBlocks];
    __shared__ double s_max0[kTrajNumWarps];
    __shared__ double s_max1[kTrajNumWarps];
    __shared__ double s_max2[kTrajNumWarps];
    __shared__ double s_max3[kTrajNumWarps];
    __shared__ double s_dd_hi[kTrajNumWarps];
    __shared__ double s_dd_lo[kTrajNumWarps];
    __shared__ int s_or0[kTrajNumWarps];
    __shared__ int s_or1[kTrajNumWarps];
    __shared__ DeviceRodasCtrl s_ctrl;
    __shared__ double s_bwd;
    __shared__ double s_max_r;
    __shared__ double s_wrms;
    __shared__ int s_bad;
    __shared__ int s_has_inf;

    const int i = static_cast<int>(threadIdx.x);
    const int lane = i & 31;
    const int warp = i >> 5;
    const std::size_t n = p.n;
    const std::size_t nb = p.n_blocks;
    const double *t_sched = in_pack;
    const double *y0_in = in_pack + p.n_outputs;
    const double t_final = t_sched[p.n_outputs - 1u];
    const double dx = 1.0 / static_cast<double>(nb + 1u);
    const double coeff = p.alpha / (dx * dx);

    auto *summary = reinterpret_cast<DeviceTrajSummary *>(out_pack);
    double *out_y_last = reinterpret_cast<double *>(out_pack + kTrajOutHeaderBytes);
    double *traj_out = out_y_last + n;

    // Initialize y_buf0 and traj_out[0].
    for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajBlockSize) {
        const double val = y0_in[k];
        y_buf0[k] = val;
        traj_out[k] = val;
    }
    if (i == 0) {
        const double span = t_final - t_sched[0];
        double h0 = (p.initial_step > 0.0) ? p.initial_step : fmin(1.0e-3, 0.05 * span);
        h0 = fmin(fmin(h0, p.max_step), span);
        s_ctrl = DeviceRodasCtrl{};
        s_ctrl.t_cur = t_sched[0];
        s_ctrl.h_prop = h0;
        s_ctrl.err_acc = 1.0;
        s_ctrl.next_out_idx = 1u;
        if (p.handoff_active != 0) {
            s_ctrl.h_acc = p.init_h_acc;
            s_ctrl.err_acc = p.init_err_acc;
            s_ctrl.has_acc_history = p.has_acc_history;
            s_ctrl.prev_rejected = p.prev_rejected;
        }
    }
    __syncthreads();

    const bool fixed_mode = (p.flags & MOSAIC_TRAJ_FLAG_FIXED_STEP) != 0u;
    const bool inject_fault = (p.flags & MOSAIC_TRAJ_FLAG_INJECT_PCR_FAILURE) != 0u;
    const bool clip_outputs = (p.flags & MOSAIC_TRAJ_FLAG_CLIP_OUTPUTS) != 0u;

    while (true) {
        if (s_ctrl.stop_flag != 0 || s_ctrl.next_out_idx >= p.n_outputs ||
            s_ctrl.t_cur >= t_final) {
            break;
        }
        const double t_cur = s_ctrl.t_cur;
        const double t_target = clip_outputs ? t_sched[s_ctrl.next_out_idx] : t_final;
        const double rem = t_target - t_cur;
        double h = fixed_mode ? p.initial_step : s_ctrl.h_prop;
        int clipped = 0;
        if (h >= rem || t_cur + h >= t_target) {
            h = rem;
            clipped = 1;
        }
        if (s_ctrl.attempts >= p.max_attempts || !(h >= p.min_step) || !(t_cur + h > t_cur) ||
            !isfinite(h)) {
            __syncthreads();
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = (s_ctrl.attempts >= p.max_attempts)
                                             ? MOSAIC_TRAJ_FALLBACK_MAX_ATTEMPTS
                                             : MOSAIC_TRAJ_FALLBACK_MIN_STEP;
            }
            __syncthreads();
            break;
        }
        if (inject_fault && s_ctrl.accepted_steps >= static_cast<uint64_t>(p.fault_inject_step)) {
            __syncthreads();
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = MOSAIC_TRAJ_FALLBACK_INJECTED;
            }
            __syncthreads();
            break;
        }

        const double *y_cur = (s_ctrl.y_cur_slot == 0) ? y_buf0 : y_buf1;
        double *y_nxt = (s_ctrl.y_cur_slot == 0) ? y_buf1 : y_buf0;
        const double inv_h_gamma = 1.0 / (h * tab->gamma);
        const int need_f0 = (s_ctrl.f0_valid == 0) ? 1 : 0;

        // 1. Evaluate f0 (if invalid) + build shifted 2x2 block-tridiagonal W = inv_h_gamma*I - J.
        Mat2 Li{0.0, 0.0, 0.0, 0.0};
        Mat2 Di{0.0, 0.0, 0.0, 0.0};
        Mat2 Ui{0.0, 0.0, 0.0, 0.0};
        Mat2 Dinv_i{0.0, 0.0, 0.0, 0.0};
        int local_bad = (!isfinite(inv_h_gamma)) ? 1 : 0;
        if (i < static_cast<int>(nb)) {
            if (need_f0 != 0) {
                double fu = 0.0, fv = 0.0;
                brusselator_eval_cell_traj(static_cast<std::size_t>(i), nb, y_cur,
                                           p.A, p.B, coeff, fu, fv);
                f0[2 * i] = fu;
                f0[2 * i + 1] = fv;
                if (!isfinite(fu) || !isfinite(fv)) local_bad = 1;
            }
            const double u = y_cur[2 * i];
            const double v = y_cur[2 * i + 1];
            Di = brusselator_diag_block_traj(u, v, p.B, coeff, inv_h_gamma);
            const Mat2 off = {-coeff, 0.0, 0.0, -coeff};
            const Mat2 zero = {0.0, 0.0, 0.0, 0.0};
            Li = (i > 0) ? off : zero;
            Ui = (i + 1 < static_cast<int>(nb)) ? off : zero;
            if (!mat2_invert(Di, Dinv_i)) {
                local_bad = 1;
                Dinv_i = zero;
            }
        }
        if (__syncthreads_or(local_bad)) {
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = MOSAIC_TRAJ_FALLBACK_SINGULAR_BLOCK;
                s_ctrl.attempts += 1u;
                s_ctrl.rhs_evals += (need_f0 != 0) ? 1u : 0u;
            }
            __syncthreads();
            break;
        }

        // 2. Shared-memory PCR factorization.
        int lvl = 0;
        int factor_fail = 0;
        for (int s = 1; s < static_cast<int>(nb); s <<= 1, ++lvl) {
            if (i < static_cast<int>(nb)) {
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
            if (i < static_cast<int>(nb)) {
                if (i >= s) {
                    alpha = mat2_neg(mat2_mul(Li, s_Dinv[i - s]));
                    D_next = mat2_add(D_next, mat2_mul(alpha, s_U[i - s]));
                    L_next = mat2_mul(alpha, s_L[i - s]);
                }
                if (i + s < static_cast<int>(nb)) {
                    beta = mat2_neg(mat2_mul(Ui, s_Dinv[i + s]));
                    D_next = mat2_add(D_next, mat2_mul(beta, s_L[i + s]));
                    U_next = mat2_mul(beta, s_U[i + s]);
                }
                const std::size_t off = static_cast<std::size_t>(lvl) * nb +
                                        static_cast<std::size_t>(i);
                alpha_lvl[off] = alpha;
                beta_lvl[off] = beta;
                if (!mat2_invert(D_next, Dinv_next)) bad = 1;
            }
            if (__syncthreads_or(bad)) {
                factor_fail = 1;
                break;
            }
            Li = L_next;
            Di = D_next;
            Ui = U_next;
            Dinv_i = Dinv_next;
            __syncthreads();
        }
        if (factor_fail != 0) {
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = MOSAIC_TRAJ_FALLBACK_SINGULAR_BLOCK;
                s_ctrl.attempts += 1u;
                s_ctrl.linear_factorizations += 1u;
                s_ctrl.rhs_evals += (need_f0 != 0) ? 1u : 0u;
            }
            __syncthreads();
            break;
        }
        const Mat2 D_final_inv_i = Dinv_i;

        // 3. Eight causal RODAS5P stage solves reusing cached PCR factors.
        int stage_bad = 0;
        for (int stage = 0; stage < 8; ++stage) {
            double r0 = 0.0;
            double r1 = 0.0;
            if (stage == 0) {
                if (i < static_cast<int>(nb)) {
                    r0 = f0[2 * i];
                    r1 = f0[2 * i + 1];
                }
            } else {
                for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajBlockSize) {
                    double val = y_cur[k];
                    for (int j = 0; j < stage; ++j) {
                        const double aij = tab->A[stage * 8 + j];
                        if (aij != 0.0) {
                            val += aij * u_stages[static_cast<std::size_t>(j) * n + k];
                        }
                    }
                    if (!isfinite(val)) stage_bad = 1;
                    stage_state[k] = val;
                }
                __syncthreads();
                if (i < static_cast<int>(nb)) {
                    double fu = 0.0, fv = 0.0;
                    brusselator_eval_cell_traj(static_cast<std::size_t>(i), nb, stage_state,
                                               p.A, p.B, coeff, fu, fv);
                    if (!isfinite(fu) || !isfinite(fv)) stage_bad = 1;
                    for (int j = 0; j < stage; ++j) {
                        const double c_over_h = tab->C[stage * 8 + j] / h;
                        if (c_over_h != 0.0) {
                            fu += c_over_h * u_stages[static_cast<std::size_t>(j) * n + 2 * i];
                            fv += c_over_h * u_stages[static_cast<std::size_t>(j) * n + 2 * i + 1];
                        }
                    }
                    r0 = fu;
                    r1 = fv;
                }
            }

            int slvl = 0;
            for (int s = 1; s < static_cast<int>(nb); s <<= 1, ++slvl) {
                if (i < static_cast<int>(nb)) {
                    s_r0[i] = r0;
                    s_r1[i] = r1;
                }
                __syncthreads();
                if (i < static_cast<int>(nb)) {
                    double nr0 = r0;
                    double nr1 = r1;
                    const std::size_t off = static_cast<std::size_t>(slvl) * nb +
                                            static_cast<std::size_t>(i);
                    if (i >= s) {
                        const Mat2 a = alpha_lvl[off];
                        const double xr0 = s_r0[i - s];
                        const double xr1 = s_r1[i - s];
                        nr0 += a.a00 * xr0 + a.a01 * xr1;
                        nr1 += a.a10 * xr0 + a.a11 * xr1;
                    }
                    if (i + s < static_cast<int>(nb)) {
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
            if (i < static_cast<int>(nb)) {
                const double x0 = D_final_inv_i.a00 * r0 + D_final_inv_i.a01 * r1;
                const double x1 = D_final_inv_i.a10 * r0 + D_final_inv_i.a11 * r1;
                if (!isfinite(x0) || !isfinite(x1)) stage_bad = 1;
                u_stages[static_cast<std::size_t>(stage) * n + 2 * i] = x0;
                u_stages[static_cast<std::size_t>(stage) * n + 2 * i + 1] = x1;
            }
            __syncthreads();

            // Stage-0 backward error gate immediately after stage 0 solve.
            if (stage == 0) {
                double res_inf = 0.0, w_inf = 0.0, u_inf = 0.0, f_inf = 0.0;
                int bwd_bad = stage_bad;
                if (i < static_cast<int>(nb)) {
                    const double u = y_cur[2 * i];
                    const double v = y_cur[2 * i + 1];
                    const Mat2 d = brusselator_diag_block_traj(u, v, p.B, coeff, inv_h_gamma);
                    const double x0 = u_stages[2 * i];
                    const double x1 = u_stages[2 * i + 1];
                    const double xl0 = (i > 0) ? u_stages[2 * (i - 1)] : 0.0;
                    const double xl1 = (i > 0) ? u_stages[2 * (i - 1) + 1] : 0.0;
                    const double xr0 = (i + 1 < static_cast<int>(nb)) ? u_stages[2 * (i + 1)] : 0.0;
                    const double xr1 = (i + 1 < static_cast<int>(nb)) ? u_stages[2 * (i + 1) + 1] : 0.0;
                    const double wu0 = d.a00 * x0 + d.a01 * x1 - coeff * (xl0 + xr0);
                    const double wu1 = d.a10 * x0 + d.a11 * x1 - coeff * (xl1 + xr1);
                    const double rhs0 = f0[2 * i];
                    const double rhs1 = f0[2 * i + 1];
                    const double rr0 = fabs(wu0 - rhs0);
                    const double rr1 = fabs(wu1 - rhs1);
                    const double off_sum = ((i > 0) ? fabs(coeff) : 0.0) +
                                           ((i + 1 < static_cast<int>(nb)) ? fabs(coeff) : 0.0);
                    const double row0 = fabs(d.a00) + fabs(d.a01) + off_sum;
                    const double row1 = fabs(d.a10) + fabs(d.a11) + off_sum;
                    if (!isfinite(x0) || !isfinite(x1) || !isfinite(wu0) || !isfinite(wu1) ||
                        !isfinite(rr0) || !isfinite(rr1) || !isfinite(row0) || !isfinite(row1)) {
                        bwd_bad = 1;
                    } else {
                        res_inf = fmax(rr0, rr1);
                        w_inf = fmax(row0, row1);
                        u_inf = fmax(fabs(x0), fabs(x1));
                        f_inf = fmax(fabs(rhs0), fabs(rhs1));
                    }
                }
                res_inf = pde_warp_reduce_max(res_inf);
                w_inf = pde_warp_reduce_max(w_inf);
                u_inf = pde_warp_reduce_max(u_inf);
                f_inf = pde_warp_reduce_max(f_inf);
                bwd_bad = pde_warp_reduce_or(bwd_bad);
                if (lane == 0) {
                    s_max0[warp] = res_inf;
                    s_max1[warp] = w_inf;
                    s_max2[warp] = u_inf;
                    s_max3[warp] = f_inf;
                    s_or0[warp] = bwd_bad;
                }
                __syncthreads();
                if (warp == 0) {
                    res_inf = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max0[lane] : 0.0);
                    w_inf = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max1[lane] : 0.0);
                    u_inf = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max2[lane] : 0.0);
                    f_inf = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max3[lane] : 0.0);
                    bwd_bad = pde_warp_reduce_or((lane < kTrajNumWarps) ? s_or0[lane] : 0);
                    if (lane == 0) {
                        const double denom = w_inf * u_inf + f_inf;
                        double bwd = 0.0;
                        if (denom > 0.0) {
                            bwd = res_inf / denom;
                        } else {
                            bwd = (res_inf == 0.0) ? 0.0
                                                   : __longlong_as_double(0x7ff0000000000000LL);
                        }
                        s_bwd = bwd;
                        s_bad = (bwd_bad != 0 || !isfinite(bwd) || bwd > 1.0e-11) ? 1 : 0;
                    }
                }
                __syncthreads();
                if (s_bad != 0) {
                    break;
                }
            }
        }

        if (s_bad != 0) {
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = (isfinite(s_bwd) && s_bwd > 1.0e-11)
                                             ? MOSAIC_TRAJ_FALLBACK_BWD_ERR
                                             : MOSAIC_TRAJ_FALLBACK_NONFINITE;
                s_ctrl.last_bwd = s_bwd;
                s_ctrl.attempts += 1u;
                s_ctrl.linear_factorizations += 1u;
                s_ctrl.linear_solves += 1u;
                s_ctrl.rhs_evals += (need_f0 != 0) ? 1u : 0u;
            }
            __syncthreads();
            break;
        }

        // 4. Form y_new and Pass-1 max |ratio|.
        double local_max = 0.0;
        int local_inf = 0;
        local_bad = stage_bad;
        for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajBlockSize) {
            const double yk = y_cur[k];
            double ynk = yk;
            for (int j = 0; j < 8; ++j) {
                const double bj = tab->b_code[j];
                if (bj != 0.0) ynk += bj * u_stages[static_cast<std::size_t>(j) * n + k];
            }
            y_nxt[k] = ynk;
            const double ek = u_stages[7u * n + k];
            const double scale = p.atol + p.rtol * fmax(fabs(yk), fabs(ynk));
            if (!isfinite(yk) || !isfinite(ynk) || !isfinite(ek) ||
                !isfinite(scale) || !(scale >= 0.0)) {
                local_bad = 1;
            } else if (scale == 0.0) {
                if (ek != 0.0) local_inf = 1;
            } else {
                const double q = fabs(ek / scale);
                if (!isfinite(q)) local_inf = 1;
                else local_max = fmax(local_max, q);
            }
        }
        local_max = pde_warp_reduce_max(local_max);
        local_bad = pde_warp_reduce_or(local_bad);
        local_inf = pde_warp_reduce_or(local_inf);
        if (lane == 0) {
            s_max0[warp] = local_max;
            s_or0[warp] = local_bad;
            s_or1[warp] = local_inf;
        }
        __syncthreads();
        if (warp == 0) {
            const double m = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max0[lane] : 0.0);
            const int b = pde_warp_reduce_or((lane < kTrajNumWarps) ? s_or0[lane] : 0);
            const int inf = pde_warp_reduce_or((lane < kTrajNumWarps) ? s_or1[lane] : 0);
            if (lane == 0) {
                s_max_r = m;
                s_bad = b;
                s_has_inf = inf;
            }
        }
        __syncthreads();
        if (s_bad != 0) {
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = MOSAIC_TRAJ_FALLBACK_NONFINITE;
                s_ctrl.attempts += 1u;
                s_ctrl.linear_factorizations += 1u;
                s_ctrl.linear_solves += 8u;
                s_ctrl.rhs_evals += 7u + ((need_f0 != 0) ? 1u : 0u);
            }
            __syncthreads();
            break;
        }

        // 5. Pass-2 max-scaled DD WRMS norm.
        Dd acc{0.0, 0.0};
        if (s_has_inf == 0 && s_max_r > 0.0) {
            const double max_r = s_max_r;
            const bool use_scaling = (max_r > 1.0e140 || max_r < 1.0e-140);
            for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajBlockSize) {
                const double yk = y_cur[k];
                const double ynk = y_nxt[k];
                const double ek = u_stages[7u * n + k];
                const double scale = p.atol + p.rtol * fmax(fabs(yk), fabs(ynk));
                if (scale == 0.0) continue;
                if (use_scaling) {
                    const double ratio = (ek / scale) / max_r;
                    acc = dd_add(acc, dd_sqr({ratio, 0.0}));
                } else {
                    const Dd ratio = dd_div_scalar(ek, scale);
                    acc = dd_add(acc, dd_sqr(ratio));
                }
            }
        }
        acc = pde_warp_reduce_dd(acc);
        if (lane == 0) {
            s_dd_hi[warp] = acc.hi;
            s_dd_lo[warp] = acc.lo;
        }
        __syncthreads();
        if (warp == 0) {
            Dd v{(lane < kTrajNumWarps) ? s_dd_hi[lane] : 0.0,
                 (lane < kTrajNumWarps) ? s_dd_lo[lane] : 0.0};
            v = pde_warp_reduce_dd(v);
            if (lane == 0) {
                s_wrms = finalize_wrms_dd(n, s_max_r, v, s_has_inf);
            }
        }
        __syncthreads();

        const double wrms = s_wrms;
        const bool accepted = fixed_mode || (isfinite(wrms) && wrms <= 1.0);
        const double t_new = (clipped != 0) ? t_target : (t_cur + h);
        const double h_eff = t_new - t_cur;

        if (accepted) {
            std::size_t out_j = s_ctrl.next_out_idx;
            const uint64_t acc_slot = s_ctrl.accepted_steps;
            while (out_j < p.n_outputs && t_sched[out_j] <= t_new) {
                const double t_q = t_sched[out_j];
                double *dst = traj_out + out_j * n;
                if (t_q <= t_cur) {
                    for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajBlockSize) {
                        dst[k] = y_cur[k];
                    }
                } else if (t_q >= t_new || !(h_eff > 0.0)) {
                    for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajBlockSize) {
                        dst[k] = y_nxt[k];
                    }
                } else {
                    const double theta = clamp_d((t_q - t_cur) / h_eff, 0.0, 1.0);
                    const double th1m = theta * (1.0 - theta);
                    for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajBlockSize) {
                        const double y0k = y_cur[k];
                        const double y1k = y_nxt[k];
                        double r0d = 0.0, r1d = 0.0, r2d = 0.0;
                        for (int j = 0; j < 8; ++j) {
                            const double uj = u_stages[static_cast<std::size_t>(j) * n + k];
                            r0d += tab->dense_H[j] * uj;
                            r1d += tab->dense_H[8 + j] * uj;
                            r2d += tab->dense_H[16 + j] * uj;
                        }
                        dst[k] = y0k + theta * (y1k - y0k) + th1m * (r0d + theta * (r1d + theta * r2d));
                    }
                }
                ++out_j;
            }
            if (audit_meta != nullptr && acc_slot < audit_cap) {
                for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajBlockSize) {
                    if (audit_y0 != nullptr) {
                        audit_y0[acc_slot * n + k] = y_cur[k];
                    }
                    audit_y1[acc_slot * n + k] = y_nxt[k];
                }
                if (i == 0) {
                    audit_meta[acc_slot] = {acc_slot, t_cur, t_new, h, wrms, s_bwd};
                }
            }
            __syncthreads();
            if (i == 0) {
                s_ctrl.attempts += 1u;
                s_ctrl.accepted_steps = acc_slot + 1u;
                s_ctrl.rhs_evals += 7u + ((need_f0 != 0) ? 1u : 0u);
                s_ctrl.linear_factorizations += 1u;
                s_ctrl.linear_solves += 8u;
                s_ctrl.last_bwd = s_bwd;
                s_ctrl.max_bwd = fmax(s_ctrl.max_bwd, s_bwd);
                s_ctrl.last_wrms = wrms;
                s_ctrl.next_out_idx = out_j;
                s_ctrl.y_cur_slot ^= 1;
                s_ctrl.f0_valid = 0;
                if (fixed_mode) {
                    s_ctrl.h_prop = p.initial_step;
                    s_ctrl.t_cur = t_new;
                    s_ctrl.prev_rejected = 0;
                } else {
                    const double factor = compute_accept_factor(
                        p.controller_kind, wrms, h, s_ctrl.h_acc, s_ctrl.err_acc,
                        s_ctrl.has_acc_history, s_ctrl.prev_rejected, clipped,
                        p.safety, p.min_factor, p.max_factor);
                    if (clipped == 0) {
                        s_ctrl.h_prop = fmin(p.max_step, h * factor);
                        s_ctrl.h_acc = h;
                        s_ctrl.err_acc = wrms;
                        s_ctrl.has_acc_history = 1;
                        s_ctrl.prev_rejected = 0;
                        s_ctrl.t_cur = t_new;
                    } else {
                        if (h >= 0.5 * s_ctrl.h_prop) {
                            s_ctrl.h_prop = fmin(p.max_step, fmax(s_ctrl.h_prop, h * factor));
                            s_ctrl.prev_rejected = 0;
                        }
                        s_ctrl.t_cur = t_target;
                    }
                }
            }
        } else {
            __syncthreads();
            if (i == 0) {
                s_ctrl.attempts += 1u;
                s_ctrl.rejected_steps += 1u;
                s_ctrl.rhs_evals += 7u + ((need_f0 != 0) ? 1u : 0u);
                s_ctrl.linear_factorizations += 1u;
                s_ctrl.linear_solves += 8u;
                s_ctrl.last_bwd = s_bwd;
                s_ctrl.max_bwd = fmax(s_ctrl.max_bwd, s_bwd);
                s_ctrl.last_wrms = wrms;
                s_ctrl.f0_valid = 1;
                const double factor = isfinite(wrms)
                                          ? clamp_d(p.safety * pow(wrms, -0.2),
                                                    p.min_factor, p.reject_max_factor)
                                          : p.reject_max_factor;
                s_ctrl.h_prop = h * factor;
                s_ctrl.prev_rejected = 1;
            }
        }
        __syncthreads();
    }

    const double *y_last = (s_ctrl.y_cur_slot == 0) ? y_buf0 : y_buf1;
    for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajBlockSize) {
        out_y_last[k] = y_last[k];
    }
    if (i == 0) {
        summary->last_t = s_ctrl.t_cur;
        summary->last_h = s_ctrl.h_prop;
        summary->last_backward_error = s_ctrl.last_bwd;
        summary->max_backward_error = s_ctrl.max_bwd;
        summary->last_wrms = s_ctrl.last_wrms;
        summary->accepted_steps = s_ctrl.accepted_steps;
        summary->rejected_steps = s_ctrl.rejected_steps;
        summary->rhs_evals = s_ctrl.rhs_evals;
        summary->linear_factorizations = s_ctrl.linear_factorizations;
        summary->linear_solves = s_ctrl.linear_solves;
        summary->next_output_idx = s_ctrl.next_out_idx;
        summary->fallback_triggered = s_ctrl.stop_flag;
        summary->fallback_reason = s_ctrl.fallback_reason;
        summary->reserved0 = 0;
        summary->reserved1 = 0;
        summary->pad[0] = 0u;
        summary->pad[1] = 0u;
        summary->pad[2] = 0u;
    }
}

// ----------------------------------------------------------------------------
// Kernel 1A-dyn: Single-block opt-in dynamic-smem PCR RODAS5P Brusselator (256 < nb <= 1024)
// Aliases s_r0/s_r1 over s_L/s_U during stage solves while keeping D_final_inv in s_Dinv.
// ----------------------------------------------------------------------------
__launch_bounds__(kTrajDynBlockSize, 1)
__global__ void rodas5p_brusselator_traj_dyn_smem_kernel(
    RodasKernelParams p,
    const DeviceRodasTableau *__restrict__ tab,
    const double *__restrict__ in_pack,
    unsigned char *__restrict__ out_pack,
    double *__restrict__ y_buf0,
    double *__restrict__ y_buf1,
    double *__restrict__ f0,
    double *__restrict__ stage_state,
    double *__restrict__ stage_rhs,
    double *__restrict__ u_stages,
    Mat2 *__restrict__ alpha_lvl,
    Mat2 *__restrict__ beta_lvl,
    mosaic_traj_step_meta *__restrict__ audit_meta,
    double *__restrict__ audit_y0,
    double *__restrict__ audit_y1,
    uint64_t audit_cap) {
    (void)stage_rhs;
    extern __shared__ unsigned char dyn_smem[];
    __shared__ double s_max0[kTrajDynNumWarps];
    __shared__ double s_max1[kTrajDynNumWarps];
    __shared__ double s_max2[kTrajDynNumWarps];
    __shared__ double s_max3[kTrajDynNumWarps];
    __shared__ double s_dd_hi[kTrajDynNumWarps];
    __shared__ double s_dd_lo[kTrajDynNumWarps];
    __shared__ int s_or0[kTrajDynNumWarps];
    __shared__ int s_or1[kTrajDynNumWarps];
    __shared__ DeviceRodasCtrl s_ctrl;
    __shared__ double s_bwd;
    __shared__ double s_max_r;
    __shared__ double s_wrms;
    __shared__ int s_bad;
    __shared__ int s_has_inf;

    const int i = static_cast<int>(threadIdx.x);
    const int lane = i & 31;
    const int warp = i >> 5;
    const std::size_t n = p.n;
    const std::size_t nb = p.n_blocks;
    const int nb_i = static_cast<int>(nb);
    Mat2 *s_L = reinterpret_cast<Mat2 *>(dyn_smem);
    Mat2 *s_U = s_L + nb;
    Mat2 *s_Dinv = s_U + nb;
    double *s_r0 = reinterpret_cast<double *>(s_L);
    double *s_r1 = reinterpret_cast<double *>(s_U);

    const double *t_sched = in_pack;
    const double *y0_in = in_pack + p.n_outputs;
    const double t_final = t_sched[p.n_outputs - 1u];
    const double dx = 1.0 / static_cast<double>(nb + 1u);
    const double coeff = p.alpha / (dx * dx);

    auto *summary = reinterpret_cast<DeviceTrajSummary *>(out_pack);
    double *out_y_last = reinterpret_cast<double *>(out_pack + kTrajOutHeaderBytes);
    double *traj_out = out_y_last + n;

    for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajDynBlockSize) {
        const double val = y0_in[k];
        y_buf0[k] = val;
        traj_out[k] = val;
    }
    if (i == 0) {
        const double span = t_final - t_sched[0];
        double h0 = (p.initial_step > 0.0) ? p.initial_step : fmin(1.0e-3, 0.05 * span);
        h0 = fmin(fmin(h0, p.max_step), span);
        s_ctrl = DeviceRodasCtrl{};
        s_ctrl.t_cur = t_sched[0];
        s_ctrl.h_prop = h0;
        s_ctrl.err_acc = 1.0;
        s_ctrl.next_out_idx = 1u;
        if (p.handoff_active != 0) {
            s_ctrl.h_acc = p.init_h_acc;
            s_ctrl.err_acc = p.init_err_acc;
            s_ctrl.has_acc_history = p.has_acc_history;
            s_ctrl.prev_rejected = p.prev_rejected;
        }
    }
    __syncthreads();

    const bool fixed_mode = (p.flags & MOSAIC_TRAJ_FLAG_FIXED_STEP) != 0u;
    const bool inject_fault = (p.flags & MOSAIC_TRAJ_FLAG_INJECT_PCR_FAILURE) != 0u;
    const bool clip_outputs = (p.flags & MOSAIC_TRAJ_FLAG_CLIP_OUTPUTS) != 0u;

    while (true) {
        if (s_ctrl.stop_flag != 0 || s_ctrl.next_out_idx >= p.n_outputs ||
            s_ctrl.t_cur >= t_final) {
            break;
        }
        const double t_cur = s_ctrl.t_cur;
        const double t_target = clip_outputs ? t_sched[s_ctrl.next_out_idx] : t_final;
        const double rem = t_target - t_cur;
        double h = fixed_mode ? p.initial_step : s_ctrl.h_prop;
        int clipped = 0;
        if (h >= rem || t_cur + h >= t_target) {
            h = rem;
            clipped = 1;
        }
        if (s_ctrl.attempts >= p.max_attempts || !(h >= p.min_step) || !(t_cur + h > t_cur) ||
            !isfinite(h)) {
            __syncthreads();
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = (s_ctrl.attempts >= p.max_attempts)
                                             ? MOSAIC_TRAJ_FALLBACK_MAX_ATTEMPTS
                                             : MOSAIC_TRAJ_FALLBACK_MIN_STEP;
            }
            __syncthreads();
            break;
        }
        if (inject_fault && s_ctrl.accepted_steps >= static_cast<uint64_t>(p.fault_inject_step)) {
            __syncthreads();
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = MOSAIC_TRAJ_FALLBACK_INJECTED;
            }
            __syncthreads();
            break;
        }

        const double *y_cur = (s_ctrl.y_cur_slot == 0) ? y_buf0 : y_buf1;
        double *y_nxt = (s_ctrl.y_cur_slot == 0) ? y_buf1 : y_buf0;
        const double inv_h_gamma = 1.0 / (h * tab->gamma);
        const int need_f0 = (s_ctrl.f0_valid == 0) ? 1 : 0;

        Mat2 Li[kTrajDynItemsPerThread];
        Mat2 Di[kTrajDynItemsPerThread];
        Mat2 Ui[kTrajDynItemsPerThread];
        Mat2 Dinv_i[kTrajDynItemsPerThread];
        int local_bad = (!isfinite(inv_h_gamma)) ? 1 : 0;
        const Mat2 off = {-coeff, 0.0, 0.0, -coeff};
        const Mat2 zero = {0.0, 0.0, 0.0, 0.0};
        for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
            Li[it] = zero;
            Di[it] = zero;
            Ui[it] = zero;
            Dinv_i[it] = zero;
            const int idx = i + it * kTrajDynBlockSize;
            if (idx < nb_i) {
                if (need_f0 != 0) {
                    double fu = 0.0, fv = 0.0;
                    brusselator_eval_cell_traj(static_cast<std::size_t>(idx), nb, y_cur,
                                               p.A, p.B, coeff, fu, fv);
                    f0[2 * idx] = fu;
                    f0[2 * idx + 1] = fv;
                    if (!isfinite(fu) || !isfinite(fv)) local_bad = 1;
                }
                const double u = y_cur[2 * idx];
                const double v = y_cur[2 * idx + 1];
                Di[it] = brusselator_diag_block_traj(u, v, p.B, coeff, inv_h_gamma);
                Li[it] = (idx > 0) ? off : zero;
                Ui[it] = (idx + 1 < nb_i) ? off : zero;
                if (!mat2_invert(Di[it], Dinv_i[it])) {
                    local_bad = 1;
                    Dinv_i[it] = zero;
                }
            }
        }
        if (__syncthreads_or(local_bad)) {
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = MOSAIC_TRAJ_FALLBACK_SINGULAR_BLOCK;
                s_ctrl.attempts += 1u;
                s_ctrl.rhs_evals += (need_f0 != 0) ? 1u : 0u;
            }
            __syncthreads();
            break;
        }

        // Dynamic shared-memory PCR factorization (2 blocks/thread max, nb <= 1024).
        int lvl = 0;
        int factor_fail = 0;
        for (int s = 1; s < nb_i; s <<= 1, ++lvl) {
            for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                const int idx = i + it * kTrajDynBlockSize;
                if (idx < nb_i) {
                    s_L[idx] = Li[it];
                    s_U[idx] = Ui[it];
                    s_Dinv[idx] = Dinv_i[it];
                }
            }
            __syncthreads();
            int bad = 0;
            Mat2 L_next[kTrajDynItemsPerThread];
            Mat2 D_next[kTrajDynItemsPerThread];
            Mat2 U_next[kTrajDynItemsPerThread];
            Mat2 Dinv_next[kTrajDynItemsPerThread];
            for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                L_next[it] = zero;
                D_next[it] = Di[it];
                U_next[it] = zero;
                Dinv_next[it] = zero;
                const int idx = i + it * kTrajDynBlockSize;
                if (idx < nb_i) {
                    Mat2 alpha = zero;
                    Mat2 beta = zero;
                    if (idx >= s) {
                        alpha = mat2_neg(mat2_mul(Li[it], s_Dinv[idx - s]));
                        D_next[it] = mat2_add(D_next[it], mat2_mul(alpha, s_U[idx - s]));
                        L_next[it] = mat2_mul(alpha, s_L[idx - s]);
                    }
                    if (idx + s < nb_i) {
                        beta = mat2_neg(mat2_mul(Ui[it], s_Dinv[idx + s]));
                        D_next[it] = mat2_add(D_next[it], mat2_mul(beta, s_L[idx + s]));
                        U_next[it] = mat2_mul(beta, s_U[idx + s]);
                    }
                    const std::size_t off_lvl = static_cast<std::size_t>(lvl) * nb +
                                                static_cast<std::size_t>(idx);
                    alpha_lvl[off_lvl] = alpha;
                    beta_lvl[off_lvl] = beta;
                    if (!mat2_invert(D_next[it], Dinv_next[it])) bad = 1;
                }
            }
            if (__syncthreads_or(bad)) {
                factor_fail = 1;
                break;
            }
            for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                Li[it] = L_next[it];
                Di[it] = D_next[it];
                Ui[it] = U_next[it];
                Dinv_i[it] = Dinv_next[it];
            }
            __syncthreads();
        }
        if (factor_fail != 0) {
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = MOSAIC_TRAJ_FALLBACK_SINGULAR_BLOCK;
                s_ctrl.attempts += 1u;
                s_ctrl.linear_factorizations += 1u;
                s_ctrl.rhs_evals += (need_f0 != 0) ? 1u : 0u;
            }
            __syncthreads();
            break;
        }
        // Keep D_final_inv in s_Dinv while s_r0/s_r1 alias s_L/s_U during stage solves.
        for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
            const int idx = i + it * kTrajDynBlockSize;
            if (idx < nb_i) {
                s_Dinv[idx] = Dinv_i[it];
            }
        }
        __syncthreads();

        int stage_bad = 0;
        for (int stage = 0; stage < 8; ++stage) {
            double r0[kTrajDynItemsPerThread];
            double r1[kTrajDynItemsPerThread];
            for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                r0[it] = 0.0;
                r1[it] = 0.0;
            }
            if (stage == 0) {
                for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                    const int idx = i + it * kTrajDynBlockSize;
                    if (idx < nb_i) {
                        r0[it] = f0[2 * idx];
                        r1[it] = f0[2 * idx + 1];
                    }
                }
            } else {
                for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajDynBlockSize) {
                    double val = y_cur[k];
                    for (int j = 0; j < stage; ++j) {
                        const double aij = tab->A[stage * 8 + j];
                        if (aij != 0.0) {
                            val += aij * u_stages[static_cast<std::size_t>(j) * n + k];
                        }
                    }
                    if (!isfinite(val)) stage_bad = 1;
                    stage_state[k] = val;
                }
                __syncthreads();
                for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                    const int idx = i + it * kTrajDynBlockSize;
                    if (idx < nb_i) {
                        double fu = 0.0, fv = 0.0;
                        brusselator_eval_cell_traj(static_cast<std::size_t>(idx), nb, stage_state,
                                                   p.A, p.B, coeff, fu, fv);
                        if (!isfinite(fu) || !isfinite(fv)) stage_bad = 1;
                        for (int j = 0; j < stage; ++j) {
                            const double c_over_h = tab->C[stage * 8 + j] / h;
                            if (c_over_h != 0.0) {
                                fu += c_over_h * u_stages[static_cast<std::size_t>(j) * n + 2 * idx];
                                fv += c_over_h * u_stages[static_cast<std::size_t>(j) * n + 2 * idx + 1];
                            }
                        }
                        r0[it] = fu;
                        r1[it] = fv;
                    }
                }
            }

            int slvl = 0;
            for (int s = 1; s < nb_i; s <<= 1, ++slvl) {
                for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                    const int idx = i + it * kTrajDynBlockSize;
                    if (idx < nb_i) {
                        s_r0[idx] = r0[it];
                        s_r1[idx] = r1[it];
                    }
                }
                __syncthreads();
                double nr0[kTrajDynItemsPerThread];
                double nr1[kTrajDynItemsPerThread];
                for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                    nr0[it] = r0[it];
                    nr1[it] = r1[it];
                    const int idx = i + it * kTrajDynBlockSize;
                    if (idx < nb_i) {
                        const std::size_t off_lvl = static_cast<std::size_t>(slvl) * nb +
                                                    static_cast<std::size_t>(idx);
                        if (idx >= s) {
                            const Mat2 a = alpha_lvl[off_lvl];
                            const double xr0 = s_r0[idx - s];
                            const double xr1 = s_r1[idx - s];
                            nr0[it] += a.a00 * xr0 + a.a01 * xr1;
                            nr1[it] += a.a10 * xr0 + a.a11 * xr1;
                        }
                        if (idx + s < nb_i) {
                            const Mat2 b = beta_lvl[off_lvl];
                            const double xr0 = s_r0[idx + s];
                            const double xr1 = s_r1[idx + s];
                            nr0[it] += b.a00 * xr0 + b.a01 * xr1;
                            nr1[it] += b.a10 * xr0 + b.a11 * xr1;
                        }
                    }
                }
                for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                    r0[it] = nr0[it];
                    r1[it] = nr1[it];
                }
                __syncthreads();
            }
            for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                const int idx = i + it * kTrajDynBlockSize;
                if (idx < nb_i) {
                    const Mat2 d_fin = s_Dinv[idx];
                    const double x0 = d_fin.a00 * r0[it] + d_fin.a01 * r1[it];
                    const double x1 = d_fin.a10 * r0[it] + d_fin.a11 * r1[it];
                    if (!isfinite(x0) || !isfinite(x1)) stage_bad = 1;
                    u_stages[static_cast<std::size_t>(stage) * n + 2 * idx] = x0;
                    u_stages[static_cast<std::size_t>(stage) * n + 2 * idx + 1] = x1;
                }
            }
            __syncthreads();

            if (stage == 0) {
                double res_inf = 0.0, w_inf = 0.0, u_inf = 0.0, f_inf = 0.0;
                int bwd_bad = stage_bad;
                for (int it = 0; it < kTrajDynItemsPerThread; ++it) {
                    const int idx = i + it * kTrajDynBlockSize;
                    if (idx < nb_i) {
                        const double u = y_cur[2 * idx];
                        const double v = y_cur[2 * idx + 1];
                        const Mat2 d = brusselator_diag_block_traj(u, v, p.B, coeff, inv_h_gamma);
                        const double x0 = u_stages[2 * idx];
                        const double x1 = u_stages[2 * idx + 1];
                        const double xl0 = (idx > 0) ? u_stages[2 * (idx - 1)] : 0.0;
                        const double xl1 = (idx > 0) ? u_stages[2 * (idx - 1) + 1] : 0.0;
                        const double xr0 = (idx + 1 < nb_i) ? u_stages[2 * (idx + 1)] : 0.0;
                        const double xr1 = (idx + 1 < nb_i) ? u_stages[2 * (idx + 1) + 1] : 0.0;
                        const double wu0 = d.a00 * x0 + d.a01 * x1 - coeff * (xl0 + xr0);
                        const double wu1 = d.a10 * x0 + d.a11 * x1 - coeff * (xl1 + xr1);
                        const double rhs0 = f0[2 * idx];
                        const double rhs1 = f0[2 * idx + 1];
                        const double rr0 = fabs(wu0 - rhs0);
                        const double rr1 = fabs(wu1 - rhs1);
                        const double off_sum = ((idx > 0) ? fabs(coeff) : 0.0) +
                                               ((idx + 1 < nb_i) ? fabs(coeff) : 0.0);
                        const double row0 = fabs(d.a00) + fabs(d.a01) + off_sum;
                        const double row1 = fabs(d.a10) + fabs(d.a11) + off_sum;
                        if (!isfinite(x0) || !isfinite(x1) || !isfinite(wu0) || !isfinite(wu1) ||
                            !isfinite(rr0) || !isfinite(rr1) || !isfinite(row0) || !isfinite(row1)) {
                            bwd_bad = 1;
                        } else {
                            res_inf = fmax(res_inf, fmax(rr0, rr1));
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
                bwd_bad = pde_warp_reduce_or(bwd_bad);
                if (lane == 0) {
                    s_max0[warp] = res_inf;
                    s_max1[warp] = w_inf;
                    s_max2[warp] = u_inf;
                    s_max3[warp] = f_inf;
                    s_or0[warp] = bwd_bad;
                }
                __syncthreads();
                if (warp == 0) {
                    res_inf = pde_warp_reduce_max((lane < kTrajDynNumWarps) ? s_max0[lane] : 0.0);
                    w_inf = pde_warp_reduce_max((lane < kTrajDynNumWarps) ? s_max1[lane] : 0.0);
                    u_inf = pde_warp_reduce_max((lane < kTrajDynNumWarps) ? s_max2[lane] : 0.0);
                    f_inf = pde_warp_reduce_max((lane < kTrajDynNumWarps) ? s_max3[lane] : 0.0);
                    bwd_bad = pde_warp_reduce_or((lane < kTrajDynNumWarps) ? s_or0[lane] : 0);
                    if (lane == 0) {
                        const double denom = w_inf * u_inf + f_inf;
                        double bwd = 0.0;
                        if (denom > 0.0) {
                            bwd = res_inf / denom;
                        } else {
                            bwd = (res_inf == 0.0) ? 0.0
                                                   : __longlong_as_double(0x7ff0000000000000LL);
                        }
                        s_bwd = bwd;
                        s_bad = (bwd_bad != 0 || !isfinite(bwd) || bwd > 1.0e-11) ? 1 : 0;
                    }
                }
                __syncthreads();
                if (s_bad != 0) {
                    break;
                }
            }
        }

        if (s_bad != 0) {
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = (isfinite(s_bwd) && s_bwd > 1.0e-11)
                                             ? MOSAIC_TRAJ_FALLBACK_BWD_ERR
                                             : MOSAIC_TRAJ_FALLBACK_NONFINITE;
                s_ctrl.last_bwd = s_bwd;
                s_ctrl.attempts += 1u;
                s_ctrl.linear_factorizations += 1u;
                s_ctrl.linear_solves += 1u;
                s_ctrl.rhs_evals += (need_f0 != 0) ? 1u : 0u;
            }
            __syncthreads();
            break;
        }

        double local_max = 0.0;
        int local_inf = 0;
        local_bad = stage_bad;
        for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajDynBlockSize) {
            const double yk = y_cur[k];
            double ynk = yk;
            for (int j = 0; j < 8; ++j) {
                const double bj = tab->b_code[j];
                if (bj != 0.0) ynk += bj * u_stages[static_cast<std::size_t>(j) * n + k];
            }
            y_nxt[k] = ynk;
            const double ek = u_stages[7u * n + k];
            const double scale = p.atol + p.rtol * fmax(fabs(yk), fabs(ynk));
            if (!isfinite(yk) || !isfinite(ynk) || !isfinite(ek) ||
                !isfinite(scale) || !(scale >= 0.0)) {
                local_bad = 1;
            } else if (scale == 0.0) {
                if (ek != 0.0) local_inf = 1;
            } else {
                const double q = fabs(ek / scale);
                if (!isfinite(q)) local_inf = 1;
                else local_max = fmax(local_max, q);
            }
        }
        local_max = pde_warp_reduce_max(local_max);
        local_bad = pde_warp_reduce_or(local_bad);
        local_inf = pde_warp_reduce_or(local_inf);
        if (lane == 0) {
            s_max0[warp] = local_max;
            s_or0[warp] = local_bad;
            s_or1[warp] = local_inf;
        }
        __syncthreads();
        if (warp == 0) {
            const double m = pde_warp_reduce_max((lane < kTrajDynNumWarps) ? s_max0[lane] : 0.0);
            const int b = pde_warp_reduce_or((lane < kTrajDynNumWarps) ? s_or0[lane] : 0);
            const int inf = pde_warp_reduce_or((lane < kTrajDynNumWarps) ? s_or1[lane] : 0);
            if (lane == 0) {
                s_max_r = m;
                s_bad = b;
                s_has_inf = inf;
            }
        }
        __syncthreads();
        if (s_bad != 0) {
            if (i == 0) {
                s_ctrl.stop_flag = 1;
                s_ctrl.fallback_reason = MOSAIC_TRAJ_FALLBACK_NONFINITE;
                s_ctrl.attempts += 1u;
                s_ctrl.linear_factorizations += 1u;
                s_ctrl.linear_solves += 8u;
                s_ctrl.rhs_evals += 7u + ((need_f0 != 0) ? 1u : 0u);
            }
            __syncthreads();
            break;
        }

        Dd acc{0.0, 0.0};
        if (s_has_inf == 0 && s_max_r > 0.0) {
            const double max_r = s_max_r;
            const bool use_scaling = (max_r > 1.0e140 || max_r < 1.0e-140);
            for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajDynBlockSize) {
                const double yk = y_cur[k];
                const double ynk = y_nxt[k];
                const double ek = u_stages[7u * n + k];
                const double scale = p.atol + p.rtol * fmax(fabs(yk), fabs(ynk));
                if (scale == 0.0) continue;
                if (use_scaling) {
                    const double ratio = (ek / scale) / max_r;
                    acc = dd_add(acc, dd_sqr({ratio, 0.0}));
                } else {
                    const Dd ratio = dd_div_scalar(ek, scale);
                    acc = dd_add(acc, dd_sqr(ratio));
                }
            }
        }
        acc = pde_warp_reduce_dd(acc);
        if (lane == 0) {
            s_dd_hi[warp] = acc.hi;
            s_dd_lo[warp] = acc.lo;
        }
        __syncthreads();
        if (warp == 0) {
            Dd v{(lane < kTrajDynNumWarps) ? s_dd_hi[lane] : 0.0,
                 (lane < kTrajDynNumWarps) ? s_dd_lo[lane] : 0.0};
            v = pde_warp_reduce_dd(v);
            if (lane == 0) {
                s_wrms = finalize_wrms_dd(n, s_max_r, v, s_has_inf);
            }
        }
        __syncthreads();

        const double wrms = s_wrms;
        const bool accepted = fixed_mode || (isfinite(wrms) && wrms <= 1.0);
        const double t_new = (clipped != 0) ? t_target : (t_cur + h);
        const double h_eff = t_new - t_cur;

        if (accepted) {
            std::size_t out_j = s_ctrl.next_out_idx;
            const uint64_t acc_slot = s_ctrl.accepted_steps;
            while (out_j < p.n_outputs && t_sched[out_j] <= t_new) {
                const double t_q = t_sched[out_j];
                double *dst = traj_out + out_j * n;
                if (t_q <= t_cur) {
                    for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajDynBlockSize) {
                        dst[k] = y_cur[k];
                    }
                } else if (t_q >= t_new || !(h_eff > 0.0)) {
                    for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajDynBlockSize) {
                        dst[k] = y_nxt[k];
                    }
                } else {
                    const double theta = clamp_d((t_q - t_cur) / h_eff, 0.0, 1.0);
                    const double th1m = theta * (1.0 - theta);
                    for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajDynBlockSize) {
                        const double y0k = y_cur[k];
                        const double y1k = y_nxt[k];
                        double r0d = 0.0, r1d = 0.0, r2d = 0.0;
                        for (int j = 0; j < 8; ++j) {
                            const double uj = u_stages[static_cast<std::size_t>(j) * n + k];
                            r0d += tab->dense_H[j] * uj;
                            r1d += tab->dense_H[8 + j] * uj;
                            r2d += tab->dense_H[16 + j] * uj;
                        }
                        dst[k] = y0k + theta * (y1k - y0k) + th1m * (r0d + theta * (r1d + theta * r2d));
                    }
                }
                ++out_j;
            }
            if (audit_meta != nullptr && acc_slot < audit_cap) {
                for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajDynBlockSize) {
                    if (audit_y0 != nullptr) {
                        audit_y0[acc_slot * n + k] = y_cur[k];
                    }
                    audit_y1[acc_slot * n + k] = y_nxt[k];
                }
                if (i == 0) {
                    audit_meta[acc_slot] = {acc_slot, t_cur, t_new, h, wrms, s_bwd};
                }
            }
            __syncthreads();
            if (i == 0) {
                s_ctrl.attempts += 1u;
                s_ctrl.accepted_steps = acc_slot + 1u;
                s_ctrl.rhs_evals += 7u + ((need_f0 != 0) ? 1u : 0u);
                s_ctrl.linear_factorizations += 1u;
                s_ctrl.linear_solves += 8u;
                s_ctrl.last_bwd = s_bwd;
                s_ctrl.max_bwd = fmax(s_ctrl.max_bwd, s_bwd);
                s_ctrl.last_wrms = wrms;
                s_ctrl.next_out_idx = out_j;
                s_ctrl.y_cur_slot ^= 1;
                s_ctrl.f0_valid = 0;
                if (fixed_mode) {
                    s_ctrl.h_prop = p.initial_step;
                    s_ctrl.t_cur = t_new;
                    s_ctrl.prev_rejected = 0;
                } else {
                    const double factor = compute_accept_factor(
                        p.controller_kind, wrms, h, s_ctrl.h_acc, s_ctrl.err_acc,
                        s_ctrl.has_acc_history, s_ctrl.prev_rejected, clipped,
                        p.safety, p.min_factor, p.max_factor);
                    if (clipped == 0) {
                        s_ctrl.h_prop = fmin(p.max_step, h * factor);
                        s_ctrl.h_acc = h;
                        s_ctrl.err_acc = wrms;
                        s_ctrl.has_acc_history = 1;
                        s_ctrl.prev_rejected = 0;
                        s_ctrl.t_cur = t_new;
                    } else {
                        if (h >= 0.5 * s_ctrl.h_prop) {
                            s_ctrl.h_prop = fmin(p.max_step, fmax(s_ctrl.h_prop, h * factor));
                            s_ctrl.prev_rejected = 0;
                        }
                        s_ctrl.t_cur = t_target;
                    }
                }
            }
        } else {
            __syncthreads();
            if (i == 0) {
                s_ctrl.attempts += 1u;
                s_ctrl.rejected_steps += 1u;
                s_ctrl.rhs_evals += 7u + ((need_f0 != 0) ? 1u : 0u);
                s_ctrl.linear_factorizations += 1u;
                s_ctrl.linear_solves += 8u;
                s_ctrl.last_bwd = s_bwd;
                s_ctrl.max_bwd = fmax(s_ctrl.max_bwd, s_bwd);
                s_ctrl.last_wrms = wrms;
                s_ctrl.f0_valid = 1;
                const double factor = isfinite(wrms)
                                          ? clamp_d(p.safety * pow(wrms, -0.2),
                                                    p.min_factor, p.reject_max_factor)
                                          : p.reject_max_factor;
                s_ctrl.h_prop = h * factor;
                s_ctrl.prev_rejected = 1;
            }
        }
        __syncthreads();
    }

    const double *y_last = (s_ctrl.y_cur_slot == 0) ? y_buf0 : y_buf1;
    for (std::size_t k = static_cast<std::size_t>(i); k < n; k += kTrajDynBlockSize) {
        out_y_last[k] = y_last[k];
    }
    if (i == 0) {
        summary->last_t = s_ctrl.t_cur;
        summary->last_h = s_ctrl.h_prop;
        summary->last_backward_error = s_ctrl.last_bwd;
        summary->max_backward_error = s_ctrl.max_bwd;
        summary->last_wrms = s_ctrl.last_wrms;
        summary->accepted_steps = s_ctrl.accepted_steps;
        summary->rejected_steps = s_ctrl.rejected_steps;
        summary->rhs_evals = s_ctrl.rhs_evals;
        summary->linear_factorizations = s_ctrl.linear_factorizations;
        summary->linear_solves = s_ctrl.linear_solves;
        summary->next_output_idx = s_ctrl.next_out_idx;
        summary->fallback_triggered = s_ctrl.stop_flag;
        summary->fallback_reason = s_ctrl.fallback_reason;
        summary->reserved0 = 0;
        summary->reserved1 = 0;
        summary->pad[0] = 0u;
        summary->pad[1] = 0u;
        summary->pad[2] = 0u;
    }
}

// ----------------------------------------------------------------------------
// Kernel 1B: Cooperative global-memory PCR RODAS5P Brusselator trajectory (n <= 16384)
// ----------------------------------------------------------------------------
template <bool kCoop>
__global__ void rodas5p_brusselator_traj_coop_kernel(
    RodasKernelParams p,
    const DeviceRodasTableau *__restrict__ tab,
    const double *__restrict__ in_pack,
    unsigned char *__restrict__ out_pack,
    double *__restrict__ y_buf0,
    double *__restrict__ y_buf1,
    double *__restrict__ f0,
    double *__restrict__ stage_state,
    double *__restrict__ stage_rhs,
    double *__restrict__ u_stages,
    Mat2 *__restrict__ L0,
    Mat2 *__restrict__ L1,
    Mat2 *__restrict__ D0,
    Mat2 *__restrict__ D1,
    Mat2 *__restrict__ U0,
    Mat2 *__restrict__ U1,
    Mat2 *__restrict__ Dinv0,
    Mat2 *__restrict__ Dinv1,
    Mat2 *__restrict__ alpha_lvl,
    Mat2 *__restrict__ beta_lvl,
    double *__restrict__ pcr_rhs0,
    double *__restrict__ pcr_rhs1,
    DeviceRodasCtrl *ctrls,
    double *red_part,   // 4 * gridCap
    double *wrms_hi_p,  // gridCap
    double *wrms_lo_p,  // gridCap
    int *or_part,       // 2 * gridCap
    double *scalars,    // [bwd, max_r, wrms]
    int *flags_buf,     // [bad, has_inf]
    mosaic_traj_step_meta *__restrict__ audit_meta,
    double *__restrict__ audit_y0,
    double *__restrict__ audit_y1,
    uint64_t audit_cap) {
    __shared__ double s_max0[kTrajNumWarps];
    __shared__ double s_max1[kTrajNumWarps];
    __shared__ double s_max2[kTrajNumWarps];
    __shared__ double s_max3[kTrajNumWarps];
    __shared__ double s_dd_hi[kTrajNumWarps];
    __shared__ double s_dd_lo[kTrajNumWarps];
    __shared__ int s_or0[kTrajNumWarps];
    __shared__ int s_or1[kTrajNumWarps];

    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const int gblocks = static_cast<int>(gridDim.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    const std::size_t n = p.n;
    const std::size_t nb = p.n_blocks;
    const double *t_sched = in_pack;
    const double *y0_in = in_pack + p.n_outputs;
    const double t_final = t_sched[p.n_outputs - 1u];
    const double dx = 1.0 / static_cast<double>(nb + 1u);
    const double coeff = p.alpha / (dx * dx);
    const bool fixed_mode = (p.flags & MOSAIC_TRAJ_FLAG_FIXED_STEP) != 0u;
    const bool inject_fault = (p.flags & MOSAIC_TRAJ_FLAG_INJECT_PCR_FAILURE) != 0u;

    auto *summary = reinterpret_cast<DeviceTrajSummary *>(out_pack);
    double *out_y_last = reinterpret_cast<double *>(out_pack + kTrajOutHeaderBytes);
    double *traj_out = out_y_last + n;

    for (std::size_t k = tid; k < n; k += stride) {
        const double val = y0_in[k];
        y_buf0[k] = val;
        traj_out[k] = val;
    }
    if (tid == 0u) {
        const double span = t_final - t_sched[0];
        double h0 = (p.initial_step > 0.0) ? p.initial_step : fmin(1.0e-3, 0.05 * span);
        h0 = fmin(fmin(h0, p.max_step), span);
        DeviceRodasCtrl c0{};
        c0.t_cur = t_sched[0];
        c0.h_prop = h0;
        c0.err_acc = 1.0;
        c0.next_out_idx = 1u;
        if (p.handoff_active != 0) {
            c0.h_acc = p.init_h_acc;
            c0.err_acc = p.init_err_acc;
            c0.has_acc_history = p.has_acc_history;
            c0.prev_rejected = p.prev_rejected;
        }
        store_u64_volatile(&ctrls[0], c0);
        store_u64_volatile(&ctrls[1], c0);
        *reinterpret_cast<volatile double *>(&scalars[0]) = 0.0;
        *reinterpret_cast<volatile double *>(&scalars[1]) = 0.0;
        *reinterpret_cast<volatile double *>(&scalars[2]) = 0.0;
        *reinterpret_cast<volatile int *>(&flags_buf[0]) = 0;
        *reinterpret_cast<volatile int *>(&flags_buf[1]) = 0;
    }
    grid_barrier<kCoop>();

    const bool clip_outputs = (p.flags & MOSAIC_TRAJ_FLAG_CLIP_OUTPUTS) != 0u;

    int ctrl_idx = 0;
    Mat2 *L_arr[2] = {L0, L1};
    Mat2 *D_arr[2] = {D0, D1};
    Mat2 *U_arr[2] = {U0, U1};
    Mat2 *Dinv_arr[2] = {Dinv0, Dinv1};
    double *rhs_arr[2] = {pcr_rhs0, pcr_rhs1};

    while (true) {
        const DeviceRodasCtrl c = load_u64_volatile(&ctrls[ctrl_idx]);
        if (c.stop_flag != 0 || c.next_out_idx >= p.n_outputs || c.t_cur >= t_final) {
            break;
        }
        const int nxt_ctrl = ctrl_idx ^ 1;
        const double t_cur = c.t_cur;
        const double t_target = clip_outputs ? t_sched[c.next_out_idx] : t_final;
        const double rem = t_target - t_cur;
        double h = fixed_mode ? p.initial_step : c.h_prop;
        int clipped = 0;
        if (h >= rem || t_cur + h >= t_target) {
            h = rem;
            clipped = 1;
        }
        if (c.attempts >= p.max_attempts || !(h >= p.min_step) || !(t_cur + h > t_cur) ||
            !isfinite(h)) {
            if (tid == 0u) {
                DeviceRodasCtrl nc = c;
                nc.stop_flag = 1;
                nc.fallback_reason = (c.attempts >= p.max_attempts)
                                         ? MOSAIC_TRAJ_FALLBACK_MAX_ATTEMPTS
                                         : MOSAIC_TRAJ_FALLBACK_MIN_STEP;
                store_u64_volatile(&ctrls[nxt_ctrl], nc);
            }
            grid_barrier<kCoop>();
            ctrl_idx = nxt_ctrl;
            break;
        }
        if (inject_fault && c.accepted_steps >= static_cast<uint64_t>(p.fault_inject_step)) {
            if (tid == 0u) {
                DeviceRodasCtrl nc = c;
                nc.stop_flag = 1;
                nc.fallback_reason = MOSAIC_TRAJ_FALLBACK_INJECTED;
                store_u64_volatile(&ctrls[nxt_ctrl], nc);
            }
            grid_barrier<kCoop>();
            ctrl_idx = nxt_ctrl;
            break;
        }

        const double *y_cur = (c.y_cur_slot == 0) ? y_buf0 : y_buf1;
        double *y_nxt = (c.y_cur_slot == 0) ? y_buf1 : y_buf0;
        const double inv_h_gamma = 1.0 / (h * tab->gamma);
        const int need_f0 = (c.f0_valid == 0) ? 1 : 0;

        // 1. Evaluate f0 (if invalid) + assemble shifted 2x2 block-tridiagonal system.
        int local_bad = (!isfinite(inv_h_gamma)) ? 1 : 0;
        for (std::size_t i = tid; i < nb; i += stride) {
            if (need_f0 != 0) {
                double fu = 0.0, fv = 0.0;
                brusselator_eval_cell_traj(i, nb, y_cur, p.A, p.B, coeff, fu, fv);
                f0[2u * i] = fu;
                f0[2u * i + 1u] = fv;
                if (!isfinite(fu) || !isfinite(fv)) local_bad = 1;
            }
            const double u = y_cur[2u * i];
            const double v = y_cur[2u * i + 1u];
            const Mat2 d = brusselator_diag_block_traj(u, v, p.B, coeff, inv_h_gamma);
            const Mat2 off = {-coeff, 0.0, 0.0, -coeff};
            const Mat2 zero = {0.0, 0.0, 0.0, 0.0};
            D0[i] = d;
            L0[i] = (i > 0u) ? off : zero;
            U0[i] = (i + 1u < nb) ? off : zero;
            Mat2 inv{};
            if (!mat2_invert(d, inv)) {
                local_bad = 1;
                inv = zero;
            }
            Dinv0[i] = inv;
        }
        block_reduce_or_store(local_bad, s_or0, or_part);
        grid_barrier<kCoop>();
        if (tid == 0u) {
            int gbad = 0;
            for (int b = 0; b < gblocks; ++b) gbad |= or_part[b];
            *reinterpret_cast<volatile int *>(&flags_buf[0]) = gbad;
        }
        grid_barrier<kCoop>();
        if (*reinterpret_cast<volatile int *>(&flags_buf[0]) != 0) {
            if (tid == 0u) {
                DeviceRodasCtrl nc = c;
                nc.stop_flag = 1;
                nc.fallback_reason = MOSAIC_TRAJ_FALLBACK_SINGULAR_BLOCK;
                nc.attempts += 1u;
                nc.rhs_evals += (need_f0 != 0) ? 1u : 0u;
                store_u64_volatile(&ctrls[nxt_ctrl], nc);
            }
            grid_barrier<kCoop>();
            ctrl_idx = nxt_ctrl;
            break;
        }

        // 2. Cooperative global-memory PCR factorization (double-buffered).
        int pcur = 0;
        std::size_t lvl = 0u;
        int factor_failed = 0;
        for (std::size_t s = 1u; s < nb; s <<= 1, ++lvl) {
            const int pnxt = pcur ^ 1;
            int lvl_bad = 0;
            for (std::size_t i = tid; i < nb; i += stride) {
                const Mat2 Li = L_arr[pcur][i];
                const Mat2 Di = D_arr[pcur][i];
                const Mat2 Ui = U_arr[pcur][i];
                Mat2 L_next{0.0, 0.0, 0.0, 0.0};
                Mat2 U_next{0.0, 0.0, 0.0, 0.0};
                Mat2 D_next = Di;
                Mat2 alpha{0.0, 0.0, 0.0, 0.0};
                Mat2 beta{0.0, 0.0, 0.0, 0.0};
                if (i >= s) {
                    const std::size_t lidx = i - s;
                    alpha = mat2_neg(mat2_mul(Li, Dinv_arr[pcur][lidx]));
                    D_next = mat2_add(D_next, mat2_mul(alpha, U_arr[pcur][lidx]));
                    L_next = mat2_mul(alpha, L_arr[pcur][lidx]);
                }
                if (i + s < nb) {
                    const std::size_t ridx = i + s;
                    beta = mat2_neg(mat2_mul(Ui, Dinv_arr[pcur][ridx]));
                    D_next = mat2_add(D_next, mat2_mul(beta, L_arr[pcur][ridx]));
                    U_next = mat2_mul(beta, U_arr[pcur][ridx]);
                }
                const std::size_t off = lvl * nb + i;
                alpha_lvl[off] = alpha;
                beta_lvl[off] = beta;
                L_arr[pnxt][i] = L_next;
                D_arr[pnxt][i] = D_next;
                U_arr[pnxt][i] = U_next;
                Mat2 inv{};
                if (!mat2_invert(D_next, inv)) {
                    lvl_bad = 1;
                    inv = {0.0, 0.0, 0.0, 0.0};
                }
                Dinv_arr[pnxt][i] = inv;
            }
            block_reduce_or_store(lvl_bad, s_or0, or_part);
            grid_barrier<kCoop>();
            if (tid == 0u) {
                int gbad = 0;
                for (int b = 0; b < gblocks; ++b) gbad |= or_part[b];
                *reinterpret_cast<volatile int *>(&flags_buf[0]) = gbad;
            }
            grid_barrier<kCoop>();
            if (*reinterpret_cast<volatile int *>(&flags_buf[0]) != 0) {
                factor_failed = 1;
                break;
            }
            pcur = pnxt;
        }
        if (factor_failed != 0) {
            if (tid == 0u) {
                DeviceRodasCtrl nc = c;
                nc.stop_flag = 1;
                nc.fallback_reason = MOSAIC_TRAJ_FALLBACK_SINGULAR_BLOCK;
                nc.attempts += 1u;
                nc.linear_factorizations += 1u;
                nc.rhs_evals += (need_f0 != 0) ? 1u : 0u;
                store_u64_volatile(&ctrls[nxt_ctrl], nc);
            }
            grid_barrier<kCoop>();
            ctrl_idx = nxt_ctrl;
            break;
        }
        const Mat2 *D_final_inv = Dinv_arr[pcur];

        // 3. Eight causal RODAS5P stages reusing cached PCR factors.
        int stage_bad_accum = 0;
        int bwd_failed = 0;
        for (int stage = 0; stage < 8; ++stage) {
            const double *rhs_in = f0;
            if (stage > 0) {
                for (std::size_t k = tid; k < n; k += stride) {
                    double val = y_cur[k];
                    for (int j = 0; j < stage; ++j) {
                        const double aij = tab->A[stage * 8 + j];
                        if (aij != 0.0) {
                            val += aij * u_stages[static_cast<std::size_t>(j) * n + k];
                        }
                    }
                    if (!isfinite(val)) stage_bad_accum = 1;
                    stage_state[k] = val;
                }
                grid_barrier<kCoop>();
                for (std::size_t i = tid; i < nb; i += stride) {
                    double fu = 0.0, fv = 0.0;
                    brusselator_eval_cell_traj(i, nb, stage_state, p.A, p.B, coeff, fu, fv);
                    if (!isfinite(fu) || !isfinite(fv)) stage_bad_accum = 1;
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
                grid_barrier<kCoop>();
                rhs_in = stage_rhs;
            }

            // PCR solve sweeps (double-buffered).
            int rcur = 0;
            std::size_t slvl = 0u;
            for (std::size_t s = 1u; s < nb; s <<= 1, ++slvl) {
                const int rnxt = (slvl == 0u) ? 0 : (rcur ^ 1);
                const double *in_ptr = (slvl == 0u) ? rhs_in : rhs_arr[rcur];
                double *out_ptr = rhs_arr[rnxt];
                for (std::size_t i = tid; i < nb; i += stride) {
                    double nr0 = in_ptr[2u * i];
                    double nr1 = in_ptr[2u * i + 1u];
                    const std::size_t off = slvl * nb + i;
                    if (i >= s) {
                        const Mat2 a = alpha_lvl[off];
                        const std::size_t lidx = i - s;
                        const double xr0 = in_ptr[2u * lidx];
                        const double xr1 = in_ptr[2u * lidx + 1u];
                        nr0 += a.a00 * xr0 + a.a01 * xr1;
                        nr1 += a.a10 * xr0 + a.a11 * xr1;
                    }
                    if (i + s < nb) {
                        const Mat2 b = beta_lvl[off];
                        const std::size_t ridx = i + s;
                        const double xr0 = in_ptr[2u * ridx];
                        const double xr1 = in_ptr[2u * ridx + 1u];
                        nr0 += b.a00 * xr0 + b.a01 * xr1;
                        nr1 += b.a10 * xr0 + b.a11 * xr1;
                    }
                    out_ptr[2u * i] = nr0;
                    out_ptr[2u * i + 1u] = nr1;
                }
                rcur = rnxt;
                grid_barrier<kCoop>();
            }
            const double *final_r = (nb == 1u) ? rhs_in : rhs_arr[rcur];
            double *u_dst = u_stages + static_cast<std::size_t>(stage) * n;
            for (std::size_t i = tid; i < nb; i += stride) {
                const Mat2 inv = D_final_inv[i];
                const double rr0 = final_r[2u * i];
                const double rr1 = final_r[2u * i + 1u];
                const double x0 = inv.a00 * rr0 + inv.a01 * rr1;
                const double x1 = inv.a10 * rr0 + inv.a11 * rr1;
                if (!isfinite(x0) || !isfinite(x1)) stage_bad_accum = 1;
                u_dst[2u * i] = x0;
                u_dst[2u * i + 1u] = x1;
            }
            grid_barrier<kCoop>();

            // Stage-0 backward error gate.
            if (stage == 0) {
                double res_inf = 0.0, w_inf = 0.0, u_inf = 0.0, f_inf = 0.0;
                int bwd_bad = stage_bad_accum;
                for (std::size_t i = tid; i < nb; i += stride) {
                    const double u = y_cur[2u * i];
                    const double v = y_cur[2u * i + 1u];
                    const Mat2 d = brusselator_diag_block_traj(u, v, p.B, coeff, inv_h_gamma);
                    const double x0 = u_stages[2u * i];
                    const double x1 = u_stages[2u * i + 1u];
                    const double xl0 = (i > 0u) ? u_stages[2u * (i - 1u)] : 0.0;
                    const double xl1 = (i > 0u) ? u_stages[2u * (i - 1u) + 1u] : 0.0;
                    const double xr0 = (i + 1u < nb) ? u_stages[2u * (i + 1u)] : 0.0;
                    const double xr1 = (i + 1u < nb) ? u_stages[2u * (i + 1u) + 1u] : 0.0;
                    const double wu0 = d.a00 * x0 + d.a01 * x1 - coeff * (xl0 + xr0);
                    const double wu1 = d.a10 * x0 + d.a11 * x1 - coeff * (xl1 + xr1);
                    const double rhs0 = f0[2u * i];
                    const double rhs1 = f0[2u * i + 1u];
                    const double rr0 = fabs(wu0 - rhs0);
                    const double rr1 = fabs(wu1 - rhs1);
                    const double off_sum = ((i > 0u) ? fabs(coeff) : 0.0) +
                                           ((i + 1u < nb) ? fabs(coeff) : 0.0);
                    const double row0 = fabs(d.a00) + fabs(d.a01) + off_sum;
                    const double row1 = fabs(d.a10) + fabs(d.a11) + off_sum;
                    if (!isfinite(x0) || !isfinite(x1) || !isfinite(wu0) || !isfinite(wu1) ||
                        !isfinite(rr0) || !isfinite(rr1) || !isfinite(row0) || !isfinite(row1)) {
                        bwd_bad = 1;
                    } else {
                        res_inf = fmax(res_inf, fmax(rr0, rr1));
                        w_inf = fmax(w_inf, fmax(row0, row1));
                        u_inf = fmax(u_inf, fmax(fabs(x0), fabs(x1)));
                        f_inf = fmax(f_inf, fmax(fabs(rhs0), fabs(rhs1)));
                    }
                }
                res_inf = pde_warp_reduce_max(res_inf);
                w_inf = pde_warp_reduce_max(w_inf);
                u_inf = pde_warp_reduce_max(u_inf);
                f_inf = pde_warp_reduce_max(f_inf);
                bwd_bad = pde_warp_reduce_or(bwd_bad);
                if (lane == 0) {
                    s_max0[warp] = res_inf;
                    s_max1[warp] = w_inf;
                    s_max2[warp] = u_inf;
                    s_max3[warp] = f_inf;
                    s_or0[warp] = bwd_bad;
                }
                __syncthreads();
                if (warp == 0) {
                    res_inf = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max0[lane] : 0.0);
                    w_inf = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max1[lane] : 0.0);
                    u_inf = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max2[lane] : 0.0);
                    f_inf = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max3[lane] : 0.0);
                    bwd_bad = pde_warp_reduce_or((lane < kTrajNumWarps) ? s_or0[lane] : 0);
                    if (lane == 0) {
                        red_part[0 * gblocks + static_cast<int>(blockIdx.x)] = res_inf;
                        red_part[1 * gblocks + static_cast<int>(blockIdx.x)] = w_inf;
                        red_part[2 * gblocks + static_cast<int>(blockIdx.x)] = u_inf;
                        red_part[3 * gblocks + static_cast<int>(blockIdx.x)] = f_inf;
                        or_part[blockIdx.x] = bwd_bad;
                    }
                }
                grid_barrier<kCoop>();
                if (tid == 0u) {
                    double gr = 0.0, gw = 0.0, gu = 0.0, gf = 0.0;
                    int gb = 0;
                    for (int b = 0; b < gblocks; ++b) {
                        gr = fmax(gr, red_part[0 * gblocks + b]);
                        gw = fmax(gw, red_part[1 * gblocks + b]);
                        gu = fmax(gu, red_part[2 * gblocks + b]);
                        gf = fmax(gf, red_part[3 * gblocks + b]);
                        gb |= or_part[b];
                    }
                    const double denom = gw * gu + gf;
                    double bwd = 0.0;
                    if (denom > 0.0) {
                        bwd = gr / denom;
                    } else {
                        bwd = (gr == 0.0) ? 0.0 : __longlong_as_double(0x7ff0000000000000LL);
                    }
                    *reinterpret_cast<volatile double *>(&scalars[0]) = bwd;
                    *reinterpret_cast<volatile int *>(&flags_buf[0]) =
                        (gb != 0 || !isfinite(bwd) || bwd > 1.0e-11) ? 1 : 0;
                }
                grid_barrier<kCoop>();
                if (*reinterpret_cast<volatile int *>(&flags_buf[0]) != 0) {
                    bwd_failed = 1;
                    break;
                }
            }
        }

        if (bwd_failed != 0) {
            if (tid == 0u) {
                const double bwd = *reinterpret_cast<volatile double *>(&scalars[0]);
                DeviceRodasCtrl nc = c;
                nc.stop_flag = 1;
                nc.fallback_reason = (isfinite(bwd) && bwd > 1.0e-11)
                                         ? MOSAIC_TRAJ_FALLBACK_BWD_ERR
                                         : MOSAIC_TRAJ_FALLBACK_NONFINITE;
                nc.last_bwd = bwd;
                nc.attempts += 1u;
                nc.linear_factorizations += 1u;
                nc.linear_solves += 1u;
                nc.rhs_evals += (need_f0 != 0) ? 1u : 0u;
                store_u64_volatile(&ctrls[nxt_ctrl], nc);
            }
            grid_barrier<kCoop>();
            ctrl_idx = nxt_ctrl;
            break;
        }

        // 4. Form y_new and Pass-1 max |ratio|.
        double local_max = 0.0;
        int local_inf = 0;
        int local_step_bad = stage_bad_accum;
        for (std::size_t k = tid; k < n; k += stride) {
            const double yk = y_cur[k];
            double ynk = yk;
            for (int j = 0; j < 8; ++j) {
                const double bj = tab->b_code[j];
                if (bj != 0.0) ynk += bj * u_stages[static_cast<std::size_t>(j) * n + k];
            }
            y_nxt[k] = ynk;
            const double ek = u_stages[7u * n + k];
            const double scale = p.atol + p.rtol * fmax(fabs(yk), fabs(ynk));
            if (!isfinite(yk) || !isfinite(ynk) || !isfinite(ek) ||
                !isfinite(scale) || !(scale >= 0.0)) {
                local_step_bad = 1;
            } else if (scale == 0.0) {
                if (ek != 0.0) local_inf = 1;
            } else {
                const double q = fabs(ek / scale);
                if (!isfinite(q)) local_inf = 1;
                else local_max = fmax(local_max, q);
            }
        }
        local_max = pde_warp_reduce_max(local_max);
        local_step_bad = pde_warp_reduce_or(local_step_bad);
        local_inf = pde_warp_reduce_or(local_inf);
        if (lane == 0) {
            s_max0[warp] = local_max;
            s_or0[warp] = local_step_bad;
            s_or1[warp] = local_inf;
        }
        __syncthreads();
        if (warp == 0) {
            const double m = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max0[lane] : 0.0);
            const int b = pde_warp_reduce_or((lane < kTrajNumWarps) ? s_or0[lane] : 0);
            const int inf = pde_warp_reduce_or((lane < kTrajNumWarps) ? s_or1[lane] : 0);
            if (lane == 0) {
                red_part[blockIdx.x] = m;
                or_part[blockIdx.x] = b;
                or_part[gblocks + static_cast<int>(blockIdx.x)] = inf;
            }
        }
        grid_barrier<kCoop>();
        if (tid == 0u) {
            double gm = 0.0;
            int gb = 0;
            int ginf = 0;
            for (int b = 0; b < gblocks; ++b) {
                gm = fmax(gm, red_part[b]);
                gb |= or_part[b];
                ginf |= or_part[gblocks + b];
            }
            *reinterpret_cast<volatile double *>(&scalars[1]) = gm;
            *reinterpret_cast<volatile int *>(&flags_buf[0]) = gb;
            *reinterpret_cast<volatile int *>(&flags_buf[1]) = ginf;
        }
        grid_barrier<kCoop>();
        if (*reinterpret_cast<volatile int *>(&flags_buf[0]) != 0) {
            if (tid == 0u) {
                DeviceRodasCtrl nc = c;
                nc.stop_flag = 1;
                nc.fallback_reason = MOSAIC_TRAJ_FALLBACK_NONFINITE;
                nc.attempts += 1u;
                nc.linear_factorizations += 1u;
                nc.linear_solves += 8u;
                nc.rhs_evals += 7u + ((need_f0 != 0) ? 1u : 0u);
                store_u64_volatile(&ctrls[nxt_ctrl], nc);
            }
            grid_barrier<kCoop>();
            ctrl_idx = nxt_ctrl;
            break;
        }

        // 5. Pass-2 max-scaled DD WRMS norm.
        const double max_r = *reinterpret_cast<volatile double *>(&scalars[1]);
        const int has_inf = *reinterpret_cast<volatile int *>(&flags_buf[1]);
        Dd acc{0.0, 0.0};
        if (has_inf == 0 && max_r > 0.0) {
            const bool use_scaling = (max_r > 1.0e140 || max_r < 1.0e-140);
            for (std::size_t k = tid; k < n; k += stride) {
                const double yk = y_cur[k];
                const double ynk = y_nxt[k];
                const double ek = u_stages[7u * n + k];
                const double scale = p.atol + p.rtol * fmax(fabs(yk), fabs(ynk));
                if (scale == 0.0) continue;
                if (use_scaling) {
                    const double ratio = (ek / scale) / max_r;
                    acc = dd_add(acc, dd_sqr({ratio, 0.0}));
                } else {
                    const Dd ratio = dd_div_scalar(ek, scale);
                    acc = dd_add(acc, dd_sqr(ratio));
                }
            }
        }
        block_reduce_dd_store(acc, s_dd_hi, s_dd_lo, wrms_hi_p, wrms_lo_p);
        grid_barrier<kCoop>();
        if (tid == 0u) {
            Dd total{0.0, 0.0};
            for (int b = 0; b < gblocks; ++b) {
                total = dd_add(total, {wrms_hi_p[b], wrms_lo_p[b]});
            }
            *reinterpret_cast<volatile double *>(&scalars[2]) = finalize_wrms_dd(n, max_r, total, has_inf);
        }
        grid_barrier<kCoop>();

        const double wrms = *reinterpret_cast<volatile double *>(&scalars[2]);
        const bool accepted = fixed_mode || (isfinite(wrms) && wrms <= 1.0);
        const double t_new = (clipped != 0) ? t_target : (t_cur + h);
        const double h_eff = t_new - t_cur;

        std::size_t out_j = c.next_out_idx;
        if (accepted) {
            if (audit_meta != nullptr && c.accepted_steps < audit_cap) {
                const uint64_t slot = c.accepted_steps;
                for (std::size_t k = tid; k < n; k += stride) {
                    if (audit_y0 != nullptr) {
                        audit_y0[slot * n + k] = y_cur[k];
                    }
                    audit_y1[slot * n + k] = y_nxt[k];
                }
                if (tid == 0u) {
                    const double bwd_s = *reinterpret_cast<volatile double *>(&scalars[0]);
                    audit_meta[slot] = {slot, t_cur, t_new, h, wrms, bwd_s};
                }
            }
            while (out_j < p.n_outputs && t_sched[out_j] <= t_new) {
                const double t_q = t_sched[out_j];
                double *dst = traj_out + out_j * n;
                if (t_q <= t_cur) {
                    for (std::size_t k = tid; k < n; k += stride) dst[k] = y_cur[k];
                } else if (t_q >= t_new || !(h_eff > 0.0)) {
                    for (std::size_t k = tid; k < n; k += stride) dst[k] = y_nxt[k];
                } else {
                    const double theta = clamp_d((t_q - t_cur) / h_eff, 0.0, 1.0);
                    const double th1m = theta * (1.0 - theta);
                    for (std::size_t k = tid; k < n; k += stride) {
                        const double y0k = y_cur[k];
                        const double y1k = y_nxt[k];
                        double r0d = 0.0, r1d = 0.0, r2d = 0.0;
                        for (int j = 0; j < 8; ++j) {
                            const double uj = u_stages[static_cast<std::size_t>(j) * n + k];
                            r0d += tab->dense_H[j] * uj;
                            r1d += tab->dense_H[8 + j] * uj;
                            r2d += tab->dense_H[16 + j] * uj;
                        }
                        dst[k] = y0k + theta * (y1k - y0k) + th1m * (r0d + theta * (r1d + theta * r2d));
                    }
                }
                ++out_j;
            }
        }
        if (tid == 0u) {
            const double bwd = *reinterpret_cast<volatile double *>(&scalars[0]);
            DeviceRodasCtrl nc = c;
            nc.attempts += 1u;
            nc.rhs_evals += 7u + ((need_f0 != 0) ? 1u : 0u);
            nc.linear_factorizations += 1u;
            nc.linear_solves += 8u;
            nc.last_bwd = bwd;
            nc.max_bwd = fmax(c.max_bwd, bwd);
            nc.last_wrms = wrms;
            if (accepted) {
                nc.accepted_steps += 1u;
                nc.next_out_idx = out_j;
                nc.y_cur_slot ^= 1;
                nc.f0_valid = 0;
                if (fixed_mode) {
                    nc.h_prop = p.initial_step;
                    nc.t_cur = t_new;
                    nc.prev_rejected = 0;
                } else {
                    const double factor = compute_accept_factor(
                        p.controller_kind, wrms, h, c.h_acc, c.err_acc,
                        c.has_acc_history, c.prev_rejected, clipped,
                        p.safety, p.min_factor, p.max_factor);
                    if (clipped == 0) {
                        nc.h_prop = fmin(p.max_step, h * factor);
                        nc.h_acc = h;
                        nc.err_acc = wrms;
                        nc.has_acc_history = 1;
                        nc.prev_rejected = 0;
                        nc.t_cur = t_new;
                    } else {
                        if (h >= 0.5 * c.h_prop) {
                            nc.h_prop = fmin(p.max_step, fmax(c.h_prop, h * factor));
                            nc.prev_rejected = 0;
                        }
                        nc.t_cur = t_target;
                    }
                }
            } else {
                nc.rejected_steps += 1u;
                nc.f0_valid = 1;
                const double factor = isfinite(wrms)
                                          ? clamp_d(p.safety * pow(wrms, -0.2),
                                                    p.min_factor, p.reject_max_factor)
                                          : p.reject_max_factor;
                nc.h_prop = h * factor;
                nc.prev_rejected = 1;
            }
            store_u64_volatile(&ctrls[nxt_ctrl], nc);
        }
        grid_barrier<kCoop>();
        ctrl_idx = nxt_ctrl;
    }

    const DeviceRodasCtrl fin = load_u64_volatile(&ctrls[ctrl_idx]);
    const double *y_last = (fin.y_cur_slot == 0) ? y_buf0 : y_buf1;
    for (std::size_t k = tid; k < n; k += stride) {
        out_y_last[k] = y_last[k];
    }
    if (tid == 0u) {
        summary->last_t = fin.t_cur;
        summary->last_h = fin.h_prop;
        summary->last_backward_error = fin.last_bwd;
        summary->max_backward_error = fin.max_bwd;
        summary->last_wrms = fin.last_wrms;
        summary->accepted_steps = fin.accepted_steps;
        summary->rejected_steps = fin.rejected_steps;
        summary->rhs_evals = fin.rhs_evals;
        summary->linear_factorizations = fin.linear_factorizations;
        summary->linear_solves = fin.linear_solves;
        summary->next_output_idx = fin.next_out_idx;
        summary->fallback_triggered = fin.stop_flag;
        summary->fallback_reason = fin.fallback_reason;
        summary->reserved0 = 0;
        summary->reserved1 = 0;
        summary->pad[0] = 0u;
        summary->pad[1] = 0u;
        summary->pad[2] = 0u;
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: 2D Halo Gray-Scott (zero-Neumann) & Allen-Cahn (periodic)
//           Adaptive Multi-Output DOPRI5 & TSIT5 with FSAL stage-index rotation
// ----------------------------------------------------------------------------
template <bool kIsGrayScott>
__device__ __forceinline__ void eval_2d_halo_rhs(
    int side,
    int tiles_x,
    int num_tiles,
    const double *__restrict__ y_in,
    double *__restrict__ k_out,
    double *__restrict__ tile_u,
    double *__restrict__ tile_v,
    int &step_bad) {
    const int tx = static_cast<int>(threadIdx.x & 15u);
    const int ty = static_cast<int>(threadIdx.x >> 4u);
    const int thid = static_cast<int>(threadIdx.x);
    const double h2 = static_cast<double>((side + 1) * (side + 1));
    const double D_ac = 0.0025 * static_cast<double>(side * side) * 0.25;

    for (int tile_id = static_cast<int>(blockIdx.x); tile_id < num_tiles; tile_id += static_cast<int>(gridDim.x)) {
        const int gx0 = (tile_id % tiles_x) * kTrajTileSize;
        const int gy0 = (tile_id / tiles_x) * kTrajTileSize;
        for (int idx = thid; idx < kTrajHaloTile * kTrajHaloTile; idx += kTrajBlockSize) {
            const int sy = idx / kTrajHaloTile;
            const int sx = idx % kTrajHaloTile;
            const int gx = kIsGrayScott ? clamp_i(gx0 + sx - 1, side) : wrap_i(gx0 + sx - 1, side);
            const int gy = kIsGrayScott ? clamp_i(gy0 + sy - 1, side) : wrap_i(gy0 + sy - 1, side);
            if constexpr (kIsGrayScott) {
                const std::size_t pos = static_cast<std::size_t>(2 * (gy * side + gx));
                tile_u[idx] = y_in[pos];
                tile_v[idx] = y_in[pos + 1u];
            } else {
                tile_u[idx] = y_in[static_cast<std::size_t>(gy * side + gx)];
            }
        }
        __syncthreads();

        const int gi = gx0 + tx;
        const int gj = gy0 + ty;
        if (gi < side && gj < side) {
            const int c = (ty + 1) * kTrajHaloTile + (tx + 1);
            const double u = tile_u[c];
            const double lap_u = tile_u[c - 1] + tile_u[c + 1] +
                                 tile_u[c - kTrajHaloTile] + tile_u[c + kTrajHaloTile] - 4.0 * u;
            if constexpr (kIsGrayScott) {
                const double v = tile_v[c];
                const double lap_v = tile_v[c - 1] + tile_v[c + 1] +
                                     tile_v[c - kTrajHaloTile] + tile_v[c + kTrajHaloTile] - 4.0 * v;
                const double fu = 2.0e-5 * h2 * lap_u - u * v * v + 0.03 * (1.0 - u);
                const double fv = 1.0e-5 * h2 * lap_v + u * v * v - 0.092 * v;
                if (!isfinite(fu) || !isfinite(fv)) step_bad = 1;
                const std::size_t pos = static_cast<std::size_t>(2 * (gj * side + gi));
                k_out[pos] = fu;
                k_out[pos + 1u] = fv;
            } else {
                const double fu = D_ac * lap_u + u - u * u * u;
                if (!isfinite(fu)) step_bad = 1;
                k_out[static_cast<std::size_t>(gj * side + gi)] = fu;
            }
        }
        __syncthreads();
    }
}

template <bool kCoop, bool kIsGrayScott>
__global__ void erk2d_traj_kernel(
    ErkKernelParams p,
    const double *__restrict__ in_pack,
    unsigned char *__restrict__ out_pack,
    double *__restrict__ y_buf0,
    double *__restrict__ y_buf1,
    double *__restrict__ stage_y,
    double *__restrict__ k_base,  // 7 * dim
    DeviceErkCtrl *ctrls,
    double *red_part,
    double *wrms_hi_p,
    double *wrms_lo_p,
    int *or_part,
    double *scalars,  // [max_r, wrms]
    int *flags_buf,   // [bad, has_inf]
    mosaic_traj_step_meta *__restrict__ audit_meta,
    double *__restrict__ audit_y0,
    double *__restrict__ audit_y1,
    uint64_t audit_cap) {
    __shared__ double s_tile_u[kTrajHaloTile * kTrajHaloTile];
    __shared__ double s_tile_v[kIsGrayScott ? (kTrajHaloTile * kTrajHaloTile) : 1];
    __shared__ double s_max0[kTrajNumWarps];
    __shared__ double s_dd_hi[kTrajNumWarps];
    __shared__ double s_dd_lo[kTrajNumWarps];
    __shared__ int s_or0[kTrajNumWarps];
    __shared__ int s_or1[kTrajNumWarps];

    const DeviceErkTableau &tab = (p.method_id == MOSAIC_TRAJ_METHOD_TSIT5) ? kDevTsit5 : kDevDopri5;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const int gblocks = static_cast<int>(gridDim.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    const int side = p.side;
    const int tiles_x = (side + kTrajTileSize - 1) / kTrajTileSize;
    const int tiles_y = tiles_x;
    const int num_tiles = tiles_x * tiles_y;
    const std::size_t dim = p.dim;
    const double *t_sched = in_pack;
    const double *y0_in = in_pack + p.n_outputs;
    const double t_final = t_sched[p.n_outputs - 1u];

    auto *summary = reinterpret_cast<DeviceTrajSummary *>(out_pack);
    double *out_y_last = reinterpret_cast<double *>(out_pack + kTrajOutHeaderBytes);
    double *traj_out = out_y_last + dim;

    for (std::size_t k = tid; k < dim; k += stride) {
        const double val = y0_in[k];
        y_buf0[k] = val;
        traj_out[k] = val;
    }
    if (tid == 0u) {
        const double span = t_final - t_sched[0];
        double h0 = (p.initial_step > 0.0) ? p.initial_step : fmin(1.0e-2, 0.1 * span);
        h0 = fmin(fmin(h0, p.max_step), span);
        DeviceErkCtrl c0{};
        c0.t_cur = t_sched[0];
        c0.h_prop = h0;
        c0.err_acc = 1.0;
        c0.next_out_idx = 1u;
        c0.k0_slot = 0;
        c0.k6_slot = 6;
        if (p.handoff_active != 0u) {
            c0.h_acc = p.init_h_acc;
            c0.err_acc = p.init_err_acc;
            c0.has_acc_history = p.has_acc_history;
            c0.prev_rejected = p.prev_rejected;
        }
        store_u64_volatile(&ctrls[0], c0);
        store_u64_volatile(&ctrls[1], c0);
        *reinterpret_cast<volatile double *>(&scalars[0]) = 0.0;
        *reinterpret_cast<volatile double *>(&scalars[1]) = 0.0;
        *reinterpret_cast<volatile int *>(&flags_buf[0]) = 0;
        *reinterpret_cast<volatile int *>(&flags_buf[1]) = 0;
    }
    grid_barrier<kCoop>();

    int ctrl_idx = 0;
    double *k_ptrs[7];
    for (int s = 0; s < 7; ++s) {
        k_ptrs[s] = k_base + static_cast<std::size_t>(s) * dim;
    }

    while (true) {
        const DeviceErkCtrl c = load_u64_volatile(&ctrls[ctrl_idx]);
        if (c.stop_flag != 0 || c.next_out_idx >= p.n_outputs || c.t_cur >= t_final) {
            break;
        }
        const int nxt_ctrl = ctrl_idx ^ 1;
        const double t_cur = c.t_cur;
        const double rem = t_final - t_cur;
        double h = c.h_prop;
        int clipped = 0;
        if (h >= rem || t_cur + h >= t_final) {
            h = rem;
            clipped = 1;
        }
        if (c.attempts >= p.max_attempts || !(h >= p.min_step) || !(t_cur + h > t_cur) ||
            !isfinite(h)) {
            if (tid == 0u) {
                DeviceErkCtrl nc = c;
                nc.stop_flag = 1;
                nc.fallback_reason = (c.attempts >= p.max_attempts)
                                         ? MOSAIC_TRAJ_FALLBACK_MAX_ATTEMPTS
                                         : MOSAIC_TRAJ_FALLBACK_MIN_STEP;
                store_u64_volatile(&ctrls[nxt_ctrl], nc);
            }
            grid_barrier<kCoop>();
            ctrl_idx = nxt_ctrl;
            break;
        }

        const double *y_cur = (c.y_cur_slot == 0) ? y_buf0 : y_buf1;
        double *y_nxt = (c.y_cur_slot == 0) ? y_buf1 : y_buf0;
        const int slot0 = c.k0_slot;
        const int slot6 = c.k6_slot;
        double *k0 = k_ptrs[slot0];
        double *k1 = k_ptrs[1];
        double *k2 = k_ptrs[2];
        double *k3 = k_ptrs[3];
        double *k4 = k_ptrs[4];
        double *k5 = k_ptrs[5];
        double *k6 = k_ptrs[slot6];

        int step_bad = 0;
        uint64_t rhs_used = 0u;

        // Stage 0 (FSAL reused via stage-index rotation after first step).
        if (c.f0_valid == 0) {
            eval_2d_halo_rhs<kIsGrayScott>(side, tiles_x, num_tiles, y_cur, k0,
                                           s_tile_u, s_tile_v, step_bad);
            rhs_used += 1u;
            grid_barrier<kCoop>();
        }

        // Stages 1..5.
        for (int s = 1; s <= 5; ++s) {
            for (std::size_t k = tid; k < dim; k += stride) {
                double val = y_cur[k];
                for (int j = 0; j < s; ++j) {
                    const double aij = tab.A[s][j];
                    if (aij != 0.0) {
                        const double *kj = (j == 0) ? k0 : k_ptrs[j];
                        val += (h * aij) * kj[k];
                    }
                }
                if (!isfinite(val)) step_bad = 1;
                stage_y[k] = val;
            }
            grid_barrier<kCoop>();
            eval_2d_halo_rhs<kIsGrayScott>(side, tiles_x, num_tiles, stage_y, k_ptrs[s],
                                           s_tile_u, s_tile_v, step_bad);
            rhs_used += 1u;
            grid_barrier<kCoop>();
        }

        // Stage 6: build y_trial directly into y_nxt (FSAL property: A[6] == b).
        for (std::size_t k = tid; k < dim; k += stride) {
            double val = y_cur[k];
            for (int j = 0; j < 6; ++j) {
                const double aij = tab.A[6][j];
                if (aij != 0.0) {
                    const double *kj = (j == 0) ? k0 : k_ptrs[j];
                    val += (h * aij) * kj[k];
                }
            }
            if (!isfinite(val)) step_bad = 1;
            y_nxt[k] = val;
        }
        grid_barrier<kCoop>();

        // Evaluate k6 directly from y_nxt AND fuse Pass-1 max |ratio| reduction.
        const int tx = static_cast<int>(threadIdx.x & 15u);
        const int ty = static_cast<int>(threadIdx.x >> 4u);
        const int thid = static_cast<int>(threadIdx.x);
        const double h2 = static_cast<double>((side + 1) * (side + 1));
        const double D_ac = 0.0025 * static_cast<double>(side * side) * 0.25;
        double local_max = 0.0;
        int local_inf = 0;

        for (int tile_id = static_cast<int>(blockIdx.x); tile_id < num_tiles; tile_id += static_cast<int>(gridDim.x)) {
            const int gx0 = (tile_id % tiles_x) * kTrajTileSize;
            const int gy0 = (tile_id / tiles_x) * kTrajTileSize;
            for (int idx = thid; idx < kTrajHaloTile * kTrajHaloTile; idx += kTrajBlockSize) {
                const int sy = idx / kTrajHaloTile;
                const int sx = idx % kTrajHaloTile;
                const int gx = kIsGrayScott ? clamp_i(gx0 + sx - 1, side) : wrap_i(gx0 + sx - 1, side);
                const int gy = kIsGrayScott ? clamp_i(gy0 + sy - 1, side) : wrap_i(gy0 + sy - 1, side);
                if constexpr (kIsGrayScott) {
                    const std::size_t pos = static_cast<std::size_t>(2 * (gy * side + gx));
                    s_tile_u[idx] = y_nxt[pos];
                    s_tile_v[idx] = y_nxt[pos + 1u];
                } else {
                    s_tile_u[idx] = y_nxt[static_cast<std::size_t>(gy * side + gx)];
                }
            }
            __syncthreads();

            const int gi = gx0 + tx;
            const int gj = gy0 + ty;
            if (gi < side && gj < side) {
                const int cc = (ty + 1) * kTrajHaloTile + (tx + 1);
                const double u = s_tile_u[cc];
                const double lap_u = s_tile_u[cc - 1] + s_tile_u[cc + 1] +
                                     s_tile_u[cc - kTrajHaloTile] + s_tile_u[cc + kTrajHaloTile] - 4.0 * u;
                auto check_elem = [&](std::size_t pos, double f6_val) {
                    k6[pos] = f6_val;
                    if (!isfinite(f6_val)) {
                        step_bad = 1;
                        return;
                    }
                    double ek = 0.0;
                    if (tab.err_w[0] != 0.0) ek += tab.err_w[0] * k0[pos];
                    if (tab.err_w[1] != 0.0) ek += tab.err_w[1] * k1[pos];
                    if (tab.err_w[2] != 0.0) ek += tab.err_w[2] * k2[pos];
                    if (tab.err_w[3] != 0.0) ek += tab.err_w[3] * k3[pos];
                    if (tab.err_w[4] != 0.0) ek += tab.err_w[4] * k4[pos];
                    if (tab.err_w[5] != 0.0) ek += tab.err_w[5] * k5[pos];
                    if (tab.err_w[6] != 0.0) ek += tab.err_w[6] * f6_val;
                    ek *= h;
                    const double yk = y_cur[pos];
                    const double ynk = y_nxt[pos];
                    const double scale = p.atol + p.rtol * fmax(fabs(yk), fabs(ynk));
                    if (!isfinite(yk) || !isfinite(ynk) || !isfinite(ek) ||
                        !isfinite(scale) || !(scale >= 0.0)) {
                        step_bad = 1;
                    } else if (scale == 0.0) {
                        if (ek != 0.0) local_inf = 1;
                    } else {
                        const double q = fabs(ek / scale);
                        if (!isfinite(q)) local_inf = 1;
                        else local_max = fmax(local_max, q);
                    }
                };
                if constexpr (kIsGrayScott) {
                    const double v = s_tile_v[cc];
                    const double lap_v = s_tile_v[cc - 1] + s_tile_v[cc + 1] +
                                         s_tile_v[cc - kTrajHaloTile] + s_tile_v[cc + kTrajHaloTile] - 4.0 * v;
                    const double fu = 2.0e-5 * h2 * lap_u - u * v * v + 0.03 * (1.0 - u);
                    const double fv = 1.0e-5 * h2 * lap_v + u * v * v - 0.092 * v;
                    const std::size_t pos = static_cast<std::size_t>(2 * (gj * side + gi));
                    check_elem(pos, fu);
                    check_elem(pos + 1u, fv);
                } else {
                    const double fu = D_ac * lap_u + u - u * u * u;
                    check_elem(static_cast<std::size_t>(gj * side + gi), fu);
                }
            }
            __syncthreads();
        }
        rhs_used += 1u;

        local_max = pde_warp_reduce_max(local_max);
        step_bad = pde_warp_reduce_or(step_bad);
        local_inf = pde_warp_reduce_or(local_inf);
        if (lane == 0) {
            s_max0[warp] = local_max;
            s_or0[warp] = step_bad;
            s_or1[warp] = local_inf;
        }
        __syncthreads();
        if (warp == 0) {
            const double m = pde_warp_reduce_max((lane < kTrajNumWarps) ? s_max0[lane] : 0.0);
            const int b = pde_warp_reduce_or((lane < kTrajNumWarps) ? s_or0[lane] : 0);
            const int inf = pde_warp_reduce_or((lane < kTrajNumWarps) ? s_or1[lane] : 0);
            if (lane == 0) {
                red_part[blockIdx.x] = m;
                or_part[blockIdx.x] = b;
                or_part[gblocks + static_cast<int>(blockIdx.x)] = inf;
            }
        }
        grid_barrier<kCoop>();
        if (tid == 0u) {
            double gm = 0.0;
            int gb = 0;
            int ginf = 0;
            for (int b = 0; b < gblocks; ++b) {
                gm = fmax(gm, red_part[b]);
                gb |= or_part[b];
                ginf |= or_part[gblocks + b];
            }
            *reinterpret_cast<volatile double *>(&scalars[0]) = gm;
            *reinterpret_cast<volatile int *>(&flags_buf[0]) = gb;
            *reinterpret_cast<volatile int *>(&flags_buf[1]) = ginf;
        }
        grid_barrier<kCoop>();

        const int bad_step = *reinterpret_cast<volatile int *>(&flags_buf[0]);
        const int has_inf = *reinterpret_cast<volatile int *>(&flags_buf[1]);
        const double max_r = *reinterpret_cast<volatile double *>(&scalars[0]);

        // Pass-2 max-scaled DD WRMS norm (skipped when bad_step != 0).
        Dd acc{0.0, 0.0};
        if (bad_step == 0 && has_inf == 0 && max_r > 0.0) {
            const bool use_scaling = (max_r > 1.0e140 || max_r < 1.0e-140);
            for (std::size_t k = tid; k < dim; k += stride) {
                double ek = 0.0;
                if (tab.err_w[0] != 0.0) ek += tab.err_w[0] * k0[k];
                if (tab.err_w[1] != 0.0) ek += tab.err_w[1] * k1[k];
                if (tab.err_w[2] != 0.0) ek += tab.err_w[2] * k2[k];
                if (tab.err_w[3] != 0.0) ek += tab.err_w[3] * k3[k];
                if (tab.err_w[4] != 0.0) ek += tab.err_w[4] * k4[k];
                if (tab.err_w[5] != 0.0) ek += tab.err_w[5] * k5[k];
                if (tab.err_w[6] != 0.0) ek += tab.err_w[6] * k6[k];
                ek *= h;
                const double scale = p.atol + p.rtol * fmax(fabs(y_cur[k]), fabs(y_nxt[k]));
                if (scale == 0.0) continue;
                if (use_scaling) {
                    const double ratio = (ek / scale) / max_r;
                    acc = dd_add(acc, dd_sqr({ratio, 0.0}));
                } else {
                    const Dd ratio = dd_div_scalar(ek, scale);
                    acc = dd_add(acc, dd_sqr(ratio));
                }
            }
        }
        block_reduce_dd_store(acc, s_dd_hi, s_dd_lo, wrms_hi_p, wrms_lo_p);
        grid_barrier<kCoop>();
        if (tid == 0u) {
            double w = __longlong_as_double(0x7ff0000000000000LL);
            if (bad_step == 0) {
                Dd total{0.0, 0.0};
                for (int b = 0; b < gblocks; ++b) {
                    total = dd_add(total, {wrms_hi_p[b], wrms_lo_p[b]});
                }
                w = finalize_wrms_dd(dim, max_r, total, has_inf);
            }
            *reinterpret_cast<volatile double *>(&scalars[1]) = w;
        }
        grid_barrier<kCoop>();

        const double wrms = *reinterpret_cast<volatile double *>(&scalars[1]);
        const bool accepted = (bad_step == 0) && isfinite(wrms) && (wrms <= 1.0);
        const double t_new = (clipped != 0) ? t_final : (t_cur + h);
        const double h_eff = t_new - t_cur;

        std::size_t out_j = c.next_out_idx;
        if (accepted) {
            if (audit_meta != nullptr && c.accepted_steps < audit_cap) {
                const uint64_t slot = c.accepted_steps;
                for (std::size_t k = tid; k < dim; k += stride) {
                    if (audit_y0 != nullptr) {
                        audit_y0[slot * dim + k] = y_cur[k];
                    }
                    audit_y1[slot * dim + k] = y_nxt[k];
                }
                if (tid == 0u) {
                    audit_meta[slot] = {slot, t_cur, t_new, h, wrms, 0.0};
                }
            }
            while (out_j < p.n_outputs && t_sched[out_j] <= t_new) {
                const double t_q = t_sched[out_j];
                double *dst = traj_out + out_j * dim;
                if (t_q <= t_cur) {
                    for (std::size_t k = tid; k < dim; k += stride) dst[k] = y_cur[k];
                } else if (t_q >= t_new || !(h_eff > 0.0)) {
                    for (std::size_t k = tid; k < dim; k += stride) dst[k] = y_nxt[k];
                } else {
                    const double theta = clamp_d((t_q - t_cur) / h_eff, 0.0, 1.0);
                    const double one_m_th = 1.0 - theta;
                    for (std::size_t k = tid; k < dim; k += stride) {
                        const double r1 = y_cur[k];
                        const double r2 = y_nxt[k] - r1;
                        const double r3 = h_eff * k0[k] - r2;
                        const double r4 = r2 - h_eff * k6[k] - r3;
                        double r5 = 0.0;
                        if (tab.dense_d[0] != 0.0) r5 += tab.dense_d[0] * k0[k];
                        if (tab.dense_d[1] != 0.0) r5 += tab.dense_d[1] * k1[k];
                        if (tab.dense_d[2] != 0.0) r5 += tab.dense_d[2] * k2[k];
                        if (tab.dense_d[3] != 0.0) r5 += tab.dense_d[3] * k3[k];
                        if (tab.dense_d[4] != 0.0) r5 += tab.dense_d[4] * k4[k];
                        if (tab.dense_d[5] != 0.0) r5 += tab.dense_d[5] * k5[k];
                        if (tab.dense_d[6] != 0.0) r5 += tab.dense_d[6] * k6[k];
                        r5 *= h_eff;
                        dst[k] = r1 + theta * (r2 + one_m_th * (r3 + theta * (r4 + one_m_th * r5)));
                    }
                }
                ++out_j;
            }
        }
        if (tid == 0u) {
            DeviceErkCtrl nc = c;
            nc.attempts += 1u;
            nc.rhs_evals += rhs_used;
            nc.last_wrms = wrms;
            if (accepted) {
                nc.accepted_steps += 1u;
                nc.next_out_idx = out_j;
                nc.y_cur_slot ^= 1;
                // Zero-copy FSAL stage-index rotation: k6 becomes next step's k0.
                nc.k0_slot = slot6;
                nc.k6_slot = slot0;
                nc.f0_valid = 1;
                const double factor = compute_accept_factor(
                    p.controller_kind, wrms, h, c.h_acc, c.err_acc,
                    c.has_acc_history, c.prev_rejected, clipped,
                    p.safety, p.min_factor, p.max_factor);
                if (clipped == 0) {
                    nc.h_prop = fmin(p.max_step, h * factor);
                    nc.h_acc = h;
                    nc.err_acc = wrms;
                    nc.has_acc_history = 1;
                    nc.prev_rejected = 0;
                    nc.t_cur = t_new;
                } else {
                    if (h >= 0.5 * c.h_prop) {
                        nc.h_prop = fmin(p.max_step, fmax(c.h_prop, h * factor));
                        nc.prev_rejected = 0;
                    }
                    nc.t_cur = t_final;
                }
            } else {
                nc.rejected_steps += 1u;
                // Retain y_cur and k0_slot intact on reject.
                nc.f0_valid = (c.f0_valid != 0 || bad_step == 0) ? 1 : 0;
                const double factor = (bad_step == 0 && isfinite(wrms))
                                          ? clamp_d(p.safety * pow(wrms, -0.2),
                                                    p.min_factor, p.reject_max_factor)
                                          : p.reject_max_factor;
                nc.h_prop = h * factor;
                nc.prev_rejected = 1;
            }
            store_u64_volatile(&ctrls[nxt_ctrl], nc);
        }
        grid_barrier<kCoop>();
        ctrl_idx = nxt_ctrl;
    }

    const DeviceErkCtrl fin = load_u64_volatile(&ctrls[ctrl_idx]);
    const double *y_last = (fin.y_cur_slot == 0) ? y_buf0 : y_buf1;
    for (std::size_t k = tid; k < dim; k += stride) {
        out_y_last[k] = y_last[k];
    }
    if (tid == 0u) {
        summary->last_t = fin.t_cur;
        summary->last_h = fin.h_prop;
        summary->last_backward_error = 0.0;
        summary->max_backward_error = 0.0;
        summary->last_wrms = fin.last_wrms;
        summary->accepted_steps = fin.accepted_steps;
        summary->rejected_steps = fin.rejected_steps;
        summary->rhs_evals = fin.rhs_evals;
        summary->linear_factorizations = 0u;
        summary->linear_solves = 0u;
        summary->next_output_idx = fin.next_out_idx;
        summary->fallback_triggered = fin.stop_flag;
        summary->fallback_reason = fin.fallback_reason;
        summary->reserved0 = 0;
        summary->reserved1 = 0;
        summary->pad[0] = 0u;
        summary->pad[1] = 0u;
        summary->pad[2] = 0u;
    }
}

void check_cuda_traj(cudaError_t rc, const char *what) {
    if (rc != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(rc));
    }
}

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool valid_schedule(const double *t_sched, std::size_t n_outputs) noexcept {
    if (t_sched == nullptr || n_outputs < 2u || n_outputs > MOSAIC_TRAJ_MAX_OUTPUTS) return false;
    for (std::size_t i = 0; i < n_outputs; ++i) {
        if (!std::isfinite(t_sched[i])) return false;
        if (i > 0u && !(t_sched[i] > t_sched[i - 1u])) return false;
    }
    return true;
}

bool valid_finite_vec(const double *v, std::size_t n) noexcept {
    if (v == nullptr) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

struct CpuBrusselatorCtx {
    std::size_t n_blocks;
    double alpha;
    double A;
    double B;
};

mosaic_status cpu_brusselator_rhs_cb(
    void *raw, double, const double *y, std::size_t, double *out) {
    const auto *c = static_cast<const CpuBrusselatorCtx *>(raw);
    const std::size_t nb = c->n_blocks;
    const double dx = 1.0 / static_cast<double>(nb + 1u);
    const double coeff = c->alpha / (dx * dx);
    for (std::size_t i = 0; i < nb; ++i) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        const double ul = (i == 0u) ? 1.0 : y[2u * (i - 1u)];
        const double ur = (i + 1u == nb) ? 1.0 : y[2u * (i + 1u)];
        const double vl = (i == 0u) ? 3.0 : y[2u * (i - 1u) + 1u];
        const double vr = (i + 1u == nb) ? 3.0 : y[2u * (i + 1u) + 1u];
        out[2u * i] = c->A + u * u * v - (c->B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
        out[2u * i + 1u] = c->B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
    }
    return MOSAIC_OK;
}

mosaic_status cpu_brusselator_jac_banded_cb(
    void *raw, double, const double *y, std::size_t dim, std::size_t l, std::size_t u_bw,
    double *band) {
    const auto *c = static_cast<const CpuBrusselatorCtx *>(raw);
    const std::size_t nb = c->n_blocks;
    const double dx = 1.0 / static_cast<double>(nb + 1u);
    const double coeff = c->alpha / (dx * dx);
    const std::size_t jw = l + u_bw + 1u;
    std::memset(band, 0, dim * jw * sizeof(double));
    auto set = [&](std::size_t r, std::size_t col, double val) {
        band[r * jw + (col + l - r)] = val;
    };
    for (std::size_t i = 0; i < nb; ++i) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        const std::size_t ru = 2u * i;
        const std::size_t rv = 2u * i + 1u;
        set(ru, ru, 2.0 * u * v - (c->B + 1.0) - 2.0 * coeff);
        set(ru, rv, u * u);
        set(rv, ru, c->B - 2.0 * u * v);
        set(rv, rv, -u * u - 2.0 * coeff);
        if (i > 0u) {
            set(ru, ru - 2u, coeff);
            set(rv, rv - 2u, coeff);
        }
        if (i + 1u < nb) {
            set(ru, ru + 2u, coeff);
            set(rv, rv + 2u, coeff);
        }
    }
    return MOSAIC_OK;
}

mosaic_status resume_rodas5p_on_cpu_real_lte(
    const mosaic_traj_rodas5p_config &cfg,
    const double *t_schedule,
    const double *y_last,
    double t_last,
    double h_last,
    std::size_t next_out_idx,
    double *traj_out,
    mosaic_traj_stats &stats_out,
    mosaic_work_counters &work,
    StepFingerprintChain *fp_chain_opt = nullptr,
    std::uint64_t fp_step_offset = 0u) noexcept {
    try {
        if (next_out_idx >= cfg.n_outputs) {
            return MOSAIC_OK;
        }
        std::vector<double> rem_sched;
        rem_sched.reserve(1u + (cfg.n_outputs - next_out_idx));
        rem_sched.push_back(t_last);
        for (std::size_t j = next_out_idx; j < cfg.n_outputs; ++j) {
            rem_sched.push_back(t_schedule[j]);
        }

        CpuBrusselatorCtx ctx{cfg.dim / 2u, cfg.alpha, cfg.A, cfg.B};
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = cfg.dim;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1;
        sys.has_banded_structure = 1;
        sys.lower_bandwidth = 2u;
        sys.upper_bandwidth = 2u;
        sys.rhs = &cpu_brusselator_rhs_cb;
        sys.jacobian_banded = &cpu_brusselator_jac_banded_cb;

        StepFingerprintAuditBridge fp_bridge{};
        AdaptiveStepConfig acfg{};
        acfg.rtol = cfg.rtol;
        acfg.atol = cfg.atol;
        acfg.initial_step = ((cfg.flags & MOSAIC_TRAJ_FLAG_INJECT_PCR_FAILURE) != 0u &&
                             cfg.fault_inject_resume_h > 0.0 &&
                             std::isfinite(cfg.fault_inject_resume_h))
                                ? cfg.fault_inject_resume_h
                                : h_last;
        acfg.min_step = cfg.min_step;
        acfg.max_step = cfg.max_step;
        acfg.safety = cfg.safety;
        acfg.min_factor = cfg.min_factor;
        acfg.max_factor = cfg.max_factor;
        acfg.reject_max_factor = cfg.reject_max_factor;
        acfg.max_attempts = cfg.max_attempts;
        acfg.controller = static_cast<StepControllerKind>(cfg.controller_kind);
        acfg.unclipped_dense_schedule = false;
        if (fp_chain_opt != nullptr && fp_chain_opt->is_valid()) {
            fp_bridge.chain = *fp_chain_opt;
            fp_bridge.emit_fp = true;
            fp_bridge.step_id_offset = fp_step_offset;
            acfg.audit_cb = &StepFingerprintAuditBridge::callback;
            acfg.audit_ctx = &fp_bridge;
        }

        Rodas5pWorkspace ws;
        mosaic_status st = ws.configure_schedule(
            Rodas5pBackend::Banded, sys, &ctx, MOSAIC_DERIV_PROVIDED_ONLY,
            y_last, rem_sched.data(), rem_sched.size(), acfg);
        if (st != MOSAIC_OK) {
            work.fallbacks += 1u;
            return st;
        }

        for (std::size_t k = 1u; k < rem_sched.size(); ++k) {
            SessionAdvance adv{};
            st = ws.advance_to(rem_sched[k], cfg.max_attempts, {}, &adv);
            if (st != MOSAIC_OK) {
                mosaic_work_counters_accumulate(&work, &ws.counters());
                work.fallbacks += 1u;
                return st;
            }
            const bool expect_done = (k + 1u == rem_sched.size());
            if (ws.checkpoint().t != rem_sched[k] ||
                adv != (expect_done ? SessionAdvance::Complete : SessionAdvance::Checkpoint)) {
                mosaic_work_counters_accumulate(&work, &ws.counters());
                work.fallbacks += 1u;
                return MOSAIC_NUMERICAL_FAILURE;
            }
            const std::size_t dst_idx = next_out_idx + (k - 1u);
            std::memcpy(traj_out + dst_idx * cfg.dim,
                        ws.checkpoint().y,
                        cfg.dim * sizeof(double));
        }

        if (fp_chain_opt != nullptr && fp_bridge.emit_fp) {
            *fp_chain_opt = fp_bridge.chain;
        }
        const auto &cw = ws.counters();
        mosaic_work_counters_accumulate(&work, &cw);
        work.fallbacks += 1u;

        stats_out.last_t = ws.checkpoint().t;
        stats_out.last_h = ws.checkpoint().proposed_h;
        stats_out.last_backward_error = ws.last_backward_error();
        stats_out.max_backward_error = std::max(stats_out.max_backward_error, ws.last_backward_error());
        stats_out.cpu_fallback_steps = cw.accepted_steps;
        stats_out.cpu_fallback_rejected_steps = cw.rejected_steps;
        stats_out.accepted_steps += cw.accepted_steps;
        stats_out.rejected_steps += cw.rejected_steps;
        stats_out.rhs_evals += cw.rhs_evals;
        stats_out.linear_factorizations += cw.linear_factorizations;
        stats_out.linear_solves += cw.linear_solves;
        stats_out.next_output_idx = cfg.n_outputs;
        stats_out.status = MOSAIC_OK;
        return MOSAIC_OK;
    } catch (...) {
        work.fallbacks += 1u;
        return MOSAIC_INTERNAL_ERROR;
    }
}

inline bool checked_align_up_256(std::size_t v, std::size_t &out) noexcept {
    constexpr std::size_t kAlign = 256u;
    if (v > std::numeric_limits<std::size_t>::max() - (kAlign - 1u)) return false;
    out = (v + (kAlign - 1u)) & ~(kAlign - 1u);
    return true;
}

struct ArenaSlabPlanner {
    std::size_t total{0u};

    std::size_t reserve(std::size_t bytes) {
        std::size_t aligned_off = 0u;
        std::size_t aligned_len = 0u;
        if (!checked_align_up_256(total, aligned_off) ||
            !checked_align_up_256(bytes, aligned_len) ||
            aligned_off > std::numeric_limits<std::size_t>::max() - aligned_len) {
            throw std::invalid_argument("TrajectoryDeviceWorkspace arena size overflow");
        }
        total = aligned_off + aligned_len;
        return aligned_off;
    }
};

struct TrajectoryDeviceWorkspaceState {
    std::size_t max_dim_rodas{};
    std::size_t max_dim_erk2d{};
    std::size_t max_dim_all{};
    std::size_t max_outputs{};
    std::size_t max_blocks_rodas{};
    int max_levels_rodas{};
    int max_grid_cap{};
    int coop_supported{};
    int dyn_smem_supported{};
    std::size_t dyn_smem_rodas_cap_bytes{};
    int max_coop_rodas_blocks{};
    int max_coop_gs_blocks{};
    int max_coop_ac_blocks{};
    cudaStream_t stream{};

    // Device tableau (uploaded once in create).
    DeviceRodasTableau *d_rodas_tab{};

    // Single-slab 256B-aligned backing allocations (S06 Ablation 2: 1 cudaMalloc + 1 cudaMallocHost).
    unsigned char *h_pinned_slab{};
    std::size_t h_pinned_bytes{};
    unsigned char *d_arena_slab{};
    std::size_t d_arena_bytes{};
    unsigned char *d_audit_slab{};
    std::size_t d_audit_bytes{};

    // Packed H2D / D2H buffers (strictly 1 H2D, 1 D2H per trajectory).
    double *h_in_pack{};
    unsigned char *h_out_pack{};
    double *d_in_pack{};
    unsigned char *d_out_pack{};
    std::size_t in_pack_bytes{};
    std::size_t out_pack_bytes{};

    // Shared state & stage buffers.
    double *d_y_buf[2]{};
    double *d_stage_state{};
    double *d_stage_rhs{};
    double *d_f0{};
    double *d_u_stages{};  // max(8 * max_dim_rodas, 7 * max_dim_erk2d)

    // RODAS5P PCR buffers.
    Mat2 *d_L[2]{};
    Mat2 *d_D[2]{};
    Mat2 *d_U[2]{};
    Mat2 *d_Dinv[2]{};
    Mat2 *d_alpha_lvl{};
    Mat2 *d_beta_lvl{};
    double *d_pcr_rhs[2]{};

    // Cooperative control & reductions (no global atomics).
    DeviceRodasCtrl *d_rodas_ctrl{};
    DeviceErkCtrl *d_erk_ctrl{};
    double *d_red_part{};
    double *d_wrms_hi{};
    double *d_wrms_lo{};
    int *d_or_part{};
    double *d_scalars{};
    int *d_flags_buf{};
    // Opt-in step audit / fingerprint side buffers (allocated lazily on AUDIT_STEPS or FINGERPRINT_STEPS).
    mosaic_traj_step_meta *d_audit_meta{};
    double *d_audit_y0{};
    double *d_audit_y1{};
    std::uint64_t audit_cap{0u};
    std::size_t audit_dim_alloc{0u};
    bool audit_has_y0{false};
    std::uint64_t last_audit_total_steps{0u};
    std::size_t last_audit_dim{0u};
    // One-shot CPU->GPU handoff state and latest MOSAIC-STEP-FP-V1 digest.
    mosaic_traj_handoff_state pending_handoff{};
    std::string last_fp_hex;
    std::uint64_t last_fp_steps{0u};
    bool last_fp_valid{false};

    std::uint64_t arena_fp{};
    std::vector<std::uintptr_t> initial_ptrs;

    [[nodiscard]] std::vector<std::uintptr_t> current_ptrs() const noexcept {
        return {
            reinterpret_cast<std::uintptr_t>(d_rodas_tab),
            reinterpret_cast<std::uintptr_t>(h_in_pack),
            reinterpret_cast<std::uintptr_t>(h_out_pack),
            reinterpret_cast<std::uintptr_t>(d_in_pack),
            reinterpret_cast<std::uintptr_t>(d_out_pack),
            reinterpret_cast<std::uintptr_t>(d_y_buf[0]),
            reinterpret_cast<std::uintptr_t>(d_y_buf[1]),
            reinterpret_cast<std::uintptr_t>(d_stage_state),
            reinterpret_cast<std::uintptr_t>(d_stage_rhs),
            reinterpret_cast<std::uintptr_t>(d_f0),
            reinterpret_cast<std::uintptr_t>(d_u_stages),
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
            reinterpret_cast<std::uintptr_t>(d_rodas_ctrl),
            reinterpret_cast<std::uintptr_t>(d_erk_ctrl),
            reinterpret_cast<std::uintptr_t>(d_red_part),
            reinterpret_cast<std::uintptr_t>(d_wrms_hi),
            reinterpret_cast<std::uintptr_t>(d_wrms_lo),
            reinterpret_cast<std::uintptr_t>(d_or_part),
            reinterpret_cast<std::uintptr_t>(d_scalars),
            reinterpret_cast<std::uintptr_t>(d_flags_buf),
        };
    }

    void release_all() noexcept {
        if (stream != nullptr) (void)cudaStreamSynchronize(stream);
        d_rodas_tab = nullptr;
        h_in_pack = nullptr;
        h_out_pack = nullptr;
        d_in_pack = nullptr;
        d_out_pack = nullptr;
        d_y_buf[0] = nullptr;
        d_y_buf[1] = nullptr;
        d_stage_state = nullptr;
        d_stage_rhs = nullptr;
        d_f0 = nullptr;
        d_u_stages = nullptr;
        for (int i = 0; i < 2; ++i) {
            d_L[i] = nullptr;
            d_D[i] = nullptr;
            d_U[i] = nullptr;
            d_Dinv[i] = nullptr;
            d_pcr_rhs[i] = nullptr;
        }
        d_alpha_lvl = nullptr;
        d_beta_lvl = nullptr;
        d_rodas_ctrl = nullptr;
        d_erk_ctrl = nullptr;
        d_red_part = nullptr;
        d_wrms_hi = nullptr;
        d_wrms_lo = nullptr;
        d_or_part = nullptr;
        d_scalars = nullptr;
        d_flags_buf = nullptr;
        d_audit_meta = nullptr;
        d_audit_y0 = nullptr;
        d_audit_y1 = nullptr;
        if (d_audit_slab != nullptr) {
            (void)cudaFree(d_audit_slab);
            d_audit_slab = nullptr;
            d_audit_bytes = 0u;
        }
        if (d_arena_slab != nullptr) {
            (void)cudaFree(d_arena_slab);
            d_arena_slab = nullptr;
            d_arena_bytes = 0u;
        }
        if (h_pinned_slab != nullptr) {
            (void)cudaFreeHost(h_pinned_slab);
            h_pinned_slab = nullptr;
            h_pinned_bytes = 0u;
        }
        audit_cap = 0u;
        audit_dim_alloc = 0u;
        audit_has_y0 = false;
        pending_handoff = {};
        last_fp_hex.clear();
        last_fp_steps = 0u;
        last_fp_valid = false;
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    ~TrajectoryDeviceWorkspaceState() {
        release_all();
    }
};

}  // namespace

class TrajectoryDeviceWorkspace {
public:
    TrajectoryDeviceWorkspace(
        std::size_t max_dim_rodas5p,
        std::size_t max_dim_erk2d,
        std::size_t max_outputs,
        mosaic_work_counters *work)
        : st_(std::make_unique<TrajectoryDeviceWorkspaceState>()) {
        if ((max_dim_rodas5p == 0u && max_dim_erk2d == 0u) ||
            max_dim_rodas5p == 1u ||
            max_dim_rodas5p > MOSAIC_TRAJ_MAX_DIM_RODAS5P ||
            max_dim_erk2d > MOSAIC_TRAJ_MAX_DIM_ERK2D ||
            max_outputs < 2u || max_outputs > MOSAIC_TRAJ_MAX_OUTPUTS) {
            throw std::invalid_argument("Invalid TrajectoryDeviceWorkspace dimensions");
        }
        const auto t0 = std::chrono::steady_clock::now();

        st_->max_dim_rodas = max_dim_rodas5p;
        st_->max_dim_erk2d = max_dim_erk2d;
        st_->max_dim_all = std::max(max_dim_rodas5p, max_dim_erk2d);
        st_->max_outputs = max_outputs;
        st_->max_blocks_rodas = (max_dim_rodas5p > 0u) ? ((max_dim_rodas5p + 1u) / 2u) : 0u;
        st_->max_levels_rodas = 0;
        for (std::size_t s = 1u; s < st_->max_blocks_rodas; s <<= 1) {
            ++st_->max_levels_rodas;
        }

        int dev = 0;
        check_cuda_traj(cudaGetDevice(&dev), "cudaGetDevice");
        int sm_count = 1;
        check_cuda_traj(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev),
                        "cudaDevAttrMultiProcessorCount");
        int coop_ok = 0;
        check_cuda_traj(cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev),
                        "cudaDevAttrCooperativeLaunch");
        st_->coop_supported = coop_ok;

        int bps_r = 1, bps_gs = 1, bps_ac = 1;
        check_cuda_traj(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                            &bps_r, rodas5p_brusselator_traj_coop_kernel<true>, kTrajBlockSize, 0),
                        "occupancy rodas5p coop");
        check_cuda_traj(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                            &bps_gs, erk2d_traj_kernel<true, true>, kTrajBlockSize, 0),
                        "occupancy gray-scott coop");
        check_cuda_traj(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                            &bps_ac, erk2d_traj_kernel<true, false>, kTrajBlockSize, 0),
                        "occupancy allen-cahn coop");
        st_->max_coop_rodas_blocks = std::max(1, std::min(kTrajMaxGridCap, sm_count * std::max(0, bps_r)));
        st_->max_coop_gs_blocks = std::max(1, std::min(kTrajMaxGridCap, sm_count * std::max(0, bps_gs)));
        st_->max_coop_ac_blocks = std::max(1, std::min(kTrajMaxGridCap, sm_count * std::max(0, bps_ac)));
        if (coop_ok == 0 || bps_r <= 0) st_->max_coop_rodas_blocks = 1;
        if (coop_ok == 0 || bps_gs <= 0) st_->max_coop_gs_blocks = 1;
        if (coop_ok == 0 || bps_ac <= 0) st_->max_coop_ac_blocks = 1;
        st_->max_grid_cap = kTrajMaxGridCap;

        if (max_dim_rodas5p > 0u && st_->max_blocks_rodas > static_cast<std::size_t>(kTrajSmemPcrMaxBlocks)) {
            static std::array<std::atomic<std::size_t>, 64> g_dyn_smem_cap_per_dev{};
            int max_optin_smem = 0;
            cudaFuncAttributes dyn_attr{};
            if (cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) ==
                    cudaSuccess &&
                cudaFuncGetAttributes(&dyn_attr, rodas5p_brusselator_traj_dyn_smem_kernel) ==
                    cudaSuccess &&
                max_optin_smem > static_cast<int>(dyn_attr.sharedSizeBytes)) {
                const std::size_t avail =
                    static_cast<std::size_t>(max_optin_smem) - static_cast<std::size_t>(dyn_attr.sharedSizeBytes);
                // Always request the full single-CTA dynamic-smem ceiling (never lower device-global state).
                const std::size_t want_bytes =
                    static_cast<std::size_t>(kTrajDynSmemPcrMaxBlocks) * 3u * sizeof(Mat2);
                const std::size_t cap_bytes = std::min(avail, want_bytes);
                if (cap_bytes >= static_cast<std::size_t>(kTrajSmemPcrMaxBlocks + 1) * 3u * sizeof(Mat2)) {
                    const std::size_t cur_cap = (dev >= 0 && dev < 64)
                                                    ? g_dyn_smem_cap_per_dev[static_cast<std::size_t>(dev)].load()
                                                    : 0u;
                    if (cur_cap >= cap_bytes) {
                        st_->dyn_smem_supported = 1;
                        st_->dyn_smem_rodas_cap_bytes = cur_cap;
                    } else if (cudaFuncSetAttribute(rodas5p_brusselator_traj_dyn_smem_kernel,
                                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(cap_bytes)) == cudaSuccess) {
                        if (dev >= 0 && dev < 64) {
                            std::size_t prev = cur_cap;
                            while (prev < cap_bytes &&
                                   !g_dyn_smem_cap_per_dev[static_cast<std::size_t>(dev)].compare_exchange_weak(
                                       prev, cap_bytes)) {
                            }
                        }
                        st_->dyn_smem_supported = 1;
                        st_->dyn_smem_rodas_cap_bytes = cap_bytes;
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            } else {
                (void)cudaGetLastError();
            }
        }

        check_cuda_traj(cudaStreamCreateWithFlags(&st_->stream, cudaStreamNonBlocking),
                        "cudaStreamCreateWithFlags");

        std::size_t in_doubles = 0u;
        std::size_t out_doubles = 0u;
        std::size_t out_vec_bytes = 0u;
        if (!checked_mul_sz(max_outputs + 1u, st_->max_dim_all, out_doubles) ||
            !checked_mul_sz(out_doubles, sizeof(double), out_vec_bytes) ||
            out_vec_bytes > std::numeric_limits<std::size_t>::max() - kTrajOutHeaderBytes) {
            throw std::invalid_argument("Trajectory buffer size overflow");
        }
        in_doubles = max_outputs + st_->max_dim_all;
        st_->in_pack_bytes = in_doubles * sizeof(double);
        st_->out_pack_bytes = kTrajOutHeaderBytes + out_vec_bytes;

        // Single pinned-host slab (2 cudaMallocHost -> 1).
        ArenaSlabPlanner h_plan;
        const std::size_t off_h_in = h_plan.reserve(st_->in_pack_bytes);
        const std::size_t off_h_out = h_plan.reserve(st_->out_pack_bytes);
        check_cuda_traj(cudaMallocHost(reinterpret_cast<void **>(&st_->h_pinned_slab), h_plan.total),
                        "cudaMallocHost h_pinned_slab");
        st_->h_pinned_bytes = h_plan.total;
        st_->h_in_pack = reinterpret_cast<double *>(st_->h_pinned_slab + off_h_in);
        st_->h_out_pack = st_->h_pinned_slab + off_h_out;

        // Single 256B-aligned device slab (~29 cudaMalloc -> 1).
        ArenaSlabPlanner d_plan;
        const std::size_t off_d_in = d_plan.reserve(st_->in_pack_bytes);
        const std::size_t off_d_out = d_plan.reserve(st_->out_pack_bytes);
        const std::size_t vec_bytes = st_->max_dim_all * sizeof(double);
        const std::size_t off_y0 = d_plan.reserve(vec_bytes);
        const std::size_t off_y1 = d_plan.reserve(vec_bytes);
        const std::size_t off_stage_state = d_plan.reserve(vec_bytes);
        const std::size_t stage_cap = std::max(8u * max_dim_rodas5p, 7u * max_dim_erk2d);
        const std::size_t off_u_stages = d_plan.reserve(stage_cap * sizeof(double));

        std::size_t off_rodas_tab = 0u, off_stage_rhs = 0u, off_f0 = 0u;
        std::size_t off_L[2]{}, off_D[2]{}, off_U[2]{}, off_Dinv[2]{}, off_pcr_rhs[2]{};
        std::size_t off_alpha_lvl = 0u, off_beta_lvl = 0u;
        if (max_dim_rodas5p > 0u) {
            const std::size_t rbytes = max_dim_rodas5p * sizeof(double);
            const std::size_t blk_bytes = st_->max_blocks_rodas * sizeof(Mat2);
            const std::size_t alloc_lvl = static_cast<std::size_t>(std::max(1, st_->max_levels_rodas));
            const std::size_t lvl_bytes = alloc_lvl * st_->max_blocks_rodas * sizeof(Mat2);
            off_rodas_tab = d_plan.reserve(sizeof(DeviceRodasTableau));
            off_stage_rhs = d_plan.reserve(rbytes);
            off_f0 = d_plan.reserve(rbytes);
            for (int i = 0; i < 2; ++i) {
                off_L[i] = d_plan.reserve(blk_bytes);
                off_D[i] = d_plan.reserve(blk_bytes);
                off_U[i] = d_plan.reserve(blk_bytes);
                off_Dinv[i] = d_plan.reserve(blk_bytes);
                off_pcr_rhs[i] = d_plan.reserve(2u * st_->max_blocks_rodas * sizeof(double));
            }
            off_alpha_lvl = d_plan.reserve(lvl_bytes);
            off_beta_lvl = d_plan.reserve(lvl_bytes);
        }
        const std::size_t off_rodas_ctrl = d_plan.reserve(2u * sizeof(DeviceRodasCtrl));
        const std::size_t off_erk_ctrl = d_plan.reserve(2u * sizeof(DeviceErkCtrl));
        const std::size_t off_red_part = d_plan.reserve(4u * static_cast<std::size_t>(st_->max_grid_cap) * sizeof(double));
        const std::size_t off_wrms_hi = d_plan.reserve(static_cast<std::size_t>(st_->max_grid_cap) * sizeof(double));
        const std::size_t off_wrms_lo = d_plan.reserve(static_cast<std::size_t>(st_->max_grid_cap) * sizeof(double));
        const std::size_t off_or_part = d_plan.reserve(2u * static_cast<std::size_t>(st_->max_grid_cap) * sizeof(int));
        const std::size_t off_scalars = d_plan.reserve(4u * sizeof(double));
        const std::size_t off_flags_buf = d_plan.reserve(4u * sizeof(int));

        check_cuda_traj(cudaMalloc(reinterpret_cast<void **>(&st_->d_arena_slab), d_plan.total),
                        "cudaMalloc d_arena_slab");
        st_->d_arena_bytes = d_plan.total;
        unsigned char *base = st_->d_arena_slab;
        st_->d_in_pack = reinterpret_cast<double *>(base + off_d_in);
        st_->d_out_pack = base + off_d_out;
        st_->d_y_buf[0] = reinterpret_cast<double *>(base + off_y0);
        st_->d_y_buf[1] = reinterpret_cast<double *>(base + off_y1);
        st_->d_stage_state = reinterpret_cast<double *>(base + off_stage_state);
        st_->d_u_stages = reinterpret_cast<double *>(base + off_u_stages);

        if (max_dim_rodas5p > 0u) {
            st_->d_rodas_tab = reinterpret_cast<DeviceRodasTableau *>(base + off_rodas_tab);
            st_->d_stage_rhs = reinterpret_cast<double *>(base + off_stage_rhs);
            st_->d_f0 = reinterpret_cast<double *>(base + off_f0);
            for (int i = 0; i < 2; ++i) {
                st_->d_L[i] = reinterpret_cast<Mat2 *>(base + off_L[i]);
                st_->d_D[i] = reinterpret_cast<Mat2 *>(base + off_D[i]);
                st_->d_U[i] = reinterpret_cast<Mat2 *>(base + off_U[i]);
                st_->d_Dinv[i] = reinterpret_cast<Mat2 *>(base + off_Dinv[i]);
                st_->d_pcr_rhs[i] = reinterpret_cast<double *>(base + off_pcr_rhs[i]);
            }
            st_->d_alpha_lvl = reinterpret_cast<Mat2 *>(base + off_alpha_lvl);
            st_->d_beta_lvl = reinterpret_cast<Mat2 *>(base + off_beta_lvl);

            const auto &tab = frozen_rodas5p_tableau();
            if (validate_strictly_lower_triangular_tableau(tab.A.data(), tab.C.data(), 8u) != MOSAIC_OK) {
                throw std::runtime_error("RODAS5P tableau failed strictly lower-triangular check");
            }
            DeviceRodasTableau htab{};
            htab.gamma = tab.gamma;
            std::memcpy(htab.b_code, tab.b_code.data(), sizeof(htab.b_code));
            std::memcpy(htab.A, tab.A.data(), sizeof(htab.A));
            std::memcpy(htab.C, tab.C.data(), sizeof(htab.C));
            std::memcpy(htab.dense_H, tab.dense_H.data(), sizeof(htab.dense_H));
            check_cuda_traj(cudaMemcpyAsync(st_->d_rodas_tab, &htab, sizeof(DeviceRodasTableau),
                                            cudaMemcpyHostToDevice, st_->stream),
                            "upload d_rodas_tab");
            // Ensure stack-local htab outlives DMA and strictly order the tableau upload
            // on the non-blocking stream before subsequent kernel launches.
            check_cuda_traj(cudaStreamSynchronize(st_->stream), "sync d_rodas_tab upload");
            if (work != nullptr) {
                work->cuda_h2d_bytes += static_cast<std::uint64_t>(sizeof(DeviceRodasTableau));
            }
        }

        st_->d_rodas_ctrl = reinterpret_cast<DeviceRodasCtrl *>(base + off_rodas_ctrl);
        st_->d_erk_ctrl = reinterpret_cast<DeviceErkCtrl *>(base + off_erk_ctrl);
        st_->d_red_part = reinterpret_cast<double *>(base + off_red_part);
        st_->d_wrms_hi = reinterpret_cast<double *>(base + off_wrms_hi);
        st_->d_wrms_lo = reinterpret_cast<double *>(base + off_wrms_lo);
        st_->d_or_part = reinterpret_cast<int *>(base + off_or_part);
        st_->d_scalars = reinterpret_cast<double *>(base + off_scalars);
        st_->d_flags_buf = reinterpret_cast<int *>(base + off_flags_buf);

        st_->initial_ptrs = st_->current_ptrs();
        st_->arena_fp = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(st_->d_out_pack));
        add_sync_ns(t0, work);
    }

    [[nodiscard]] std::uint64_t arena_fingerprint() const noexcept { return st_->arena_fp; }
    [[nodiscard]] bool is_pointer_stable() const noexcept {
        return st_->current_ptrs() == st_->initial_ptrs;
    }

    mosaic_status set_handoff_state(const mosaic_traj_handoff_state *state) noexcept {
        if (state == nullptr || state->struct_size < MOSAIC_TRAJ_HANDOFF_BASE_SIZE) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        if (state->handoff_active == 0u) {
            st_->pending_handoff = {};
            return MOSAIC_OK;
        }
        if (!std::isfinite(state->t_start) ||
            !std::isfinite(state->proposed_h) || !(state->proposed_h > 0.0) ||
            !std::isfinite(state->pi_prev_err) || state->pi_prev_err < 0.0 ||
            state->next_output_idx < 1u || state->next_output_idx >= MOSAIC_TRAJ_MAX_OUTPUTS) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        double h_acc = 0.0;
        if (state->struct_size >= sizeof(mosaic_traj_handoff_state)) {
            if (!std::isfinite(state->h_acc) || state->h_acc < 0.0) {
                return MOSAIC_INVALID_ARGUMENT;
            }
            h_acc = state->h_acc;
        }
        if ((state->reserved & MOSAIC_TRAJ_HANDOFF_FLAG_HAS_ACC_HISTORY) != 0u &&
            !(h_acc > 0.0)) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        mosaic_traj_handoff_state copy{};
        copy.struct_size = static_cast<uint32_t>(sizeof(mosaic_traj_handoff_state));
        copy.handoff_active = 1u;
        copy.t_start = state->t_start;
        copy.next_output_idx = state->next_output_idx;
        copy.step_id_offset = state->step_id_offset;
        copy.proposed_h = state->proposed_h;
        copy.pi_prev_err = state->pi_prev_err;
        copy.rejected_streak = state->rejected_streak;
        copy.reserved = state->reserved;
        std::memcpy(copy.rolling_fp_state, state->rolling_fp_state, 32u);
        copy.h_acc = h_acc;
        st_->pending_handoff = copy;
        return MOSAIC_OK;
    }

    mosaic_status get_step_fingerprint(
        char out_hex65[65],
        uint64_t *out_fp_steps) const noexcept {
        if (out_hex65 == nullptr || out_fp_steps == nullptr) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        out_hex65[0] = '\0';
        *out_fp_steps = 0u;
        if (!st_->last_fp_valid || st_->last_fp_hex.size() != 64u) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        std::memcpy(out_hex65, st_->last_fp_hex.data(), 64u);
        out_hex65[64] = '\0';
        *out_fp_steps = st_->last_fp_steps;
        return MOSAIC_OK;
    }

    mosaic_status ensure_audit_buffers(std::size_t dim, bool need_y0) noexcept {
        const std::uint64_t want_cap = (dim <= 4096u) ? 2048u : 1024u;
        if (st_->d_audit_slab != nullptr && st_->audit_dim_alloc >= dim &&
            st_->audit_cap >= want_cap && (!need_y0 || st_->audit_has_y0)) {
            return MOSAIC_OK;
        }
        st_->d_audit_meta = nullptr;
        st_->d_audit_y0 = nullptr;
        st_->d_audit_y1 = nullptr;
        if (st_->d_audit_slab != nullptr) {
            (void)cudaFree(st_->d_audit_slab);
            st_->d_audit_slab = nullptr;
            st_->d_audit_bytes = 0u;
        }
        st_->audit_cap = 0u;
        st_->audit_dim_alloc = 0u;
        st_->audit_has_y0 = false;
        std::size_t meta_bytes = 0u, vec_count = 0u, vec_bytes = 0u;
        if (!checked_mul_sz(static_cast<std::size_t>(want_cap), sizeof(mosaic_traj_step_meta), meta_bytes) ||
            !checked_mul_sz(static_cast<std::size_t>(want_cap), dim, vec_count) ||
            !checked_mul_sz(vec_count, sizeof(double), vec_bytes)) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        std::size_t off_meta = 0u, off_y1 = 0u, off_y0 = 0u, total = 0u;
        try {
            ArenaSlabPlanner a_plan;
            off_meta = a_plan.reserve(meta_bytes);
            off_y1 = a_plan.reserve(vec_bytes);
            if (need_y0) off_y0 = a_plan.reserve(vec_bytes);
            total = a_plan.total;
        } catch (...) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&st_->d_audit_slab), total) != cudaSuccess) {
            st_->d_audit_slab = nullptr;
            st_->d_audit_bytes = 0u;
            return MOSAIC_RESOURCE_EXHAUSTED;
        }
        st_->d_audit_bytes = total;
        st_->d_audit_meta = reinterpret_cast<mosaic_traj_step_meta *>(st_->d_audit_slab + off_meta);
        st_->d_audit_y1 = reinterpret_cast<double *>(st_->d_audit_slab + off_y1);
        st_->d_audit_y0 = need_y0 ? reinterpret_cast<double *>(st_->d_audit_slab + off_y0) : nullptr;
        st_->audit_cap = want_cap;
        st_->audit_dim_alloc = dim;
        st_->audit_has_y0 = need_y0;
        return MOSAIC_OK;
    }

    mosaic_status compute_step_fp_from_device(
        std::uint64_t step_count,
        std::size_t dim,
        const mosaic_traj_handoff_state &handoff,
        StepFingerprintChain &chain_out,
        mosaic_traj_stats &stats_out,
        mosaic_work_counters &work) noexcept {
        try {
            if (step_count > st_->audit_cap) {
                chain_out.invalidate();
                return MOSAIC_RESOURCE_EXHAUSTED;
            }
            if (handoff.handoff_active != 0u) {
                chain_out.restore_state(handoff.rolling_fp_state, handoff.step_id_offset);
            } else {
                chain_out.reset();
            }
            if (step_count == 0u) {
                return MOSAIC_OK;
            }
            if (st_->d_audit_meta == nullptr || st_->d_audit_y1 == nullptr) {
                chain_out.invalidate();
                return MOSAIC_INTERNAL_ERROR;
            }
            const std::size_t meta_bytes =
                static_cast<std::size_t>(step_count) * sizeof(mosaic_traj_step_meta);
            const std::size_t vec_bytes =
                static_cast<std::size_t>(step_count) * dim * sizeof(double);
            std::vector<mosaic_traj_step_meta> metas(static_cast<std::size_t>(step_count));
            std::vector<double> y1_host(static_cast<std::size_t>(step_count) * dim);
            if (cudaMemcpyAsync(metas.data(), st_->d_audit_meta, meta_bytes,
                                cudaMemcpyDeviceToHost, st_->stream) != cudaSuccess ||
                cudaMemcpyAsync(y1_host.data(), st_->d_audit_y1, vec_bytes,
                                cudaMemcpyDeviceToHost, st_->stream) != cudaSuccess) {
                drain_stream_on_error(st_->stream, &work);
                chain_out.invalidate();
                return MOSAIC_INTERNAL_ERROR;
            }
            stats_out.d2h_count += 2u;
            work.cuda_d2h_bytes += static_cast<std::uint64_t>(meta_bytes + vec_bytes);
            const auto fp_sync_t0 = std::chrono::steady_clock::now();
            const cudaError_t fp_sync_rc = cudaStreamSynchronize(st_->stream);
            add_sync_ns(fp_sync_t0, &work);
            if (fp_sync_rc != cudaSuccess) {
                chain_out.invalidate();
                return MOSAIC_INTERNAL_ERROR;
            }
            for (std::uint64_t si = 0u; si < step_count; ++si) {
                const auto &m = metas[static_cast<std::size_t>(si)];
                if (!chain_out.update(handoff.step_id_offset + m.step_id, m.t0, m.t1, dim,
                                      y1_host.data() + static_cast<std::size_t>(si) * dim)) {
                    return MOSAIC_NUMERICAL_FAILURE;
                }
            }
            return MOSAIC_OK;
        } catch (...) {
            chain_out.invalidate();
            return MOSAIC_INTERNAL_ERROR;
        }
    }

    mosaic_status copy_audit_steps(
        uint64_t *out_total_steps,
        uint64_t *out_copied_steps,
        size_t *out_dim,
        mosaic_traj_step_meta *meta_out,
        double *y0_out,
        double *y1_out,
        uint64_t max_steps) noexcept {
        if (out_total_steps == nullptr || out_copied_steps == nullptr || out_dim == nullptr) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        *out_total_steps = st_->last_audit_total_steps;
        *out_dim = st_->last_audit_dim;
        const uint64_t avail = std::min<uint64_t>(st_->last_audit_total_steps, st_->audit_cap);
        const uint64_t to_copy = std::min<uint64_t>(avail, max_steps);
        *out_copied_steps = to_copy;
        if (to_copy == 0u || st_->d_audit_meta == nullptr || st_->last_audit_dim == 0u) {
            return MOSAIC_OK;
        }
        if (meta_out == nullptr || y0_out == nullptr || y1_out == nullptr ||
            !st_->audit_has_y0 || st_->d_audit_y0 == nullptr) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        const std::size_t vec_bytes =
            static_cast<std::size_t>(to_copy) * st_->last_audit_dim * sizeof(double);
        if (cudaMemcpy(meta_out, st_->d_audit_meta,
                       static_cast<std::size_t>(to_copy) * sizeof(mosaic_traj_step_meta),
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(y0_out, st_->d_audit_y0, vec_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(y1_out, st_->d_audit_y1, vec_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return MOSAIC_INTERNAL_ERROR;
        }
        return MOSAIC_OK;
    }

    mosaic_status run_rodas5p_brusselator(
        const mosaic_traj_rodas5p_config &cfg,
        const double *y0_in,
        const double *t_sched_in,
        double *traj_out,
        mosaic_traj_stats &stats_out,
        mosaic_work_counters &work) noexcept {
        stats_out = {};
        stats_out.status = MOSAIC_INVALID_ARGUMENT;
        st_->last_audit_total_steps = 0u;
        st_->last_audit_dim = 0u;
        st_->last_fp_valid = false;
        st_->last_fp_steps = 0u;
        st_->last_fp_hex.clear();
        const mosaic_traj_handoff_state handoff = st_->pending_handoff;
        st_->pending_handoff = {};
        if (st_->max_dim_rodas == 0u || traj_out == nullptr ||
            cfg.dim < 2u || (cfg.dim & 1u) != 0u || cfg.dim > st_->max_dim_rodas ||
            !valid_schedule(t_sched_in, cfg.n_outputs) || cfg.n_outputs > st_->max_outputs ||
            !valid_finite_vec(y0_in, cfg.dim) ||
            !std::isfinite(cfg.alpha) || cfg.alpha < 0.0 ||
            !std::isfinite(cfg.A) || !std::isfinite(cfg.B) ||
            !std::isfinite(cfg.rtol) || cfg.rtol < 0.0 ||
            !std::isfinite(cfg.atol) || cfg.atol < 0.0 ||
            !std::isfinite(cfg.initial_step) || cfg.initial_step < 0.0 ||
            !std::isfinite(cfg.min_step) || !(cfg.min_step > 0.0) ||
            !std::isfinite(cfg.max_step) || !(cfg.max_step > 0.0) ||
            !std::isfinite(cfg.safety) || !(cfg.safety > 0.0 && cfg.safety < 1.0) ||
            !std::isfinite(cfg.min_factor) || !(cfg.min_factor > 0.0) ||
            !std::isfinite(cfg.max_factor) || !(cfg.max_factor >= cfg.min_factor) ||
            !std::isfinite(cfg.reject_max_factor) || !(cfg.reject_max_factor >= cfg.min_factor) ||
            cfg.max_attempts == 0u ||
            cfg.controller_kind < 0 || cfg.controller_kind > 2) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        const bool fixed_mode = (cfg.flags & MOSAIC_TRAJ_FLAG_FIXED_STEP) != 0u;
        if (fixed_mode && !(cfg.initial_step > 0.0)) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        if (handoff.handoff_active != 0u && t_sched_in[0] != handoff.t_start) {
            return MOSAIC_INVALID_ARGUMENT;
        }

        const std::size_t n = cfg.dim;
        const std::size_t nb = n / 2u;
        const std::size_t in_bytes = (cfg.n_outputs + n) * sizeof(double);
        const std::size_t out_bytes = kTrajOutHeaderBytes + (n + cfg.n_outputs * n) * sizeof(double);

        // 1 packed H2D transfer: [t_schedule, y0].
        std::memcpy(st_->h_in_pack, t_sched_in, cfg.n_outputs * sizeof(double));
        std::memcpy(st_->h_in_pack + cfg.n_outputs, y0_in, n * sizeof(double));
        if (cudaMemcpyAsync(st_->d_in_pack, st_->h_in_pack, in_bytes,
                            cudaMemcpyHostToDevice, st_->stream) != cudaSuccess) {
            drain_stream_on_error(st_->stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_h2d_bytes += static_cast<std::uint64_t>(in_bytes);
        stats_out.h2d_count = 1u;

        RodasKernelParams kp{};
        kp.n = n;
        kp.n_blocks = nb;
        kp.n_outputs = cfg.n_outputs;
        kp.alpha = cfg.alpha;
        kp.A = cfg.A;
        kp.B = cfg.B;
        kp.rtol = cfg.rtol;
        kp.atol = cfg.atol;
        kp.initial_step = cfg.initial_step;
        kp.min_step = cfg.min_step;
        kp.max_step = cfg.max_step;
        kp.safety = cfg.safety;
        kp.min_factor = cfg.min_factor;
        kp.max_factor = cfg.max_factor;
        kp.reject_max_factor = cfg.reject_max_factor;
        kp.max_attempts = cfg.max_attempts;
        kp.flags = cfg.flags;
        kp.fault_inject_step = cfg.fault_inject_step;
        kp.controller_kind = cfg.controller_kind;
        if (handoff.handoff_active != 0u) {
            kp.handoff_active = 1;
            kp.init_h_acc = handoff.h_acc;
            kp.init_err_acc = handoff.pi_prev_err;
            kp.has_acc_history = (handoff.h_acc > 0.0) ? 1 : 0;
            kp.prev_rejected = (handoff.rejected_streak > 0u) ? 1 : 0;
            if (kp.initial_step == 0.0) kp.initial_step = handoff.proposed_h;
        }

        // 1 persistent / cooperative kernel launch.
        const bool want_audit_r = (cfg.flags & MOSAIC_TRAJ_FLAG_AUDIT_STEPS) != 0u;
        const bool want_fp_r = (cfg.flags & MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS) != 0u;
        mosaic_traj_step_meta *r_ameta = nullptr;
        double *r_ay0 = nullptr;
        double *r_ay1 = nullptr;
        uint64_t r_acap = 0u;
        if (want_audit_r || want_fp_r) {
            const mosaic_status ast = ensure_audit_buffers(n, want_audit_r);
            if (ast != MOSAIC_OK) {
                drain_stream_on_error(st_->stream, &work);
                return ast;
            }
            r_ameta = st_->d_audit_meta;
            r_ay0 = want_audit_r ? st_->d_audit_y0 : nullptr;
            r_ay1 = st_->d_audit_y1;
            r_acap = st_->audit_cap;
        }
        if (nb <= static_cast<std::size_t>(kTrajSmemPcrMaxBlocks)) {
            stats_out.cooperative_launch = 0;
            stats_out.grid_blocks = 1;
            rodas5p_brusselator_traj_smem_kernel<<<1, kTrajBlockSize, 0, st_->stream>>>(
                kp, st_->d_rodas_tab, st_->d_in_pack, st_->d_out_pack,
                st_->d_y_buf[0], st_->d_y_buf[1], st_->d_f0,
                st_->d_stage_state, st_->d_stage_rhs, st_->d_u_stages,
                st_->d_alpha_lvl, st_->d_beta_lvl,
                r_ameta, r_ay0, r_ay1, r_acap);
        } else if (nb <= static_cast<std::size_t>(kTrajDynSmemPcrMaxBlocks) &&
                   st_->dyn_smem_supported != 0 &&
                   (nb * 3u * sizeof(Mat2)) <= st_->dyn_smem_rodas_cap_bytes) {
            const std::size_t dyn_bytes = nb * 3u * sizeof(Mat2);
            stats_out.cooperative_launch = 0;
            stats_out.grid_blocks = 1;
            rodas5p_brusselator_traj_dyn_smem_kernel<<<1, kTrajDynBlockSize, dyn_bytes, st_->stream>>>(
                kp, st_->d_rodas_tab, st_->d_in_pack, st_->d_out_pack,
                st_->d_y_buf[0], st_->d_y_buf[1], st_->d_f0,
                st_->d_stage_state, st_->d_stage_rhs, st_->d_u_stages,
                st_->d_alpha_lvl, st_->d_beta_lvl,
                r_ameta, r_ay0, r_ay1, r_acap);
        } else {
            const int needed = static_cast<int>((nb + kTrajBlockSize - 1u) / kTrajBlockSize);
            const bool use_coop = (st_->coop_supported != 0 && st_->max_coop_rodas_blocks >= 2 && needed >= 2);
            const int grid = use_coop ? std::min(needed, st_->max_coop_rodas_blocks) : 1;
            stats_out.cooperative_launch = use_coop ? 1 : 0;
            stats_out.grid_blocks = grid;
            if (use_coop) {
                void *args[] = {
                    &kp, &st_->d_rodas_tab, &st_->d_in_pack, &st_->d_out_pack,
                    &st_->d_y_buf[0], &st_->d_y_buf[1], &st_->d_f0,
                    &st_->d_stage_state, &st_->d_stage_rhs, &st_->d_u_stages,
                    &st_->d_L[0], &st_->d_L[1], &st_->d_D[0], &st_->d_D[1],
                    &st_->d_U[0], &st_->d_U[1], &st_->d_Dinv[0], &st_->d_Dinv[1],
                    &st_->d_alpha_lvl, &st_->d_beta_lvl,
                    &st_->d_pcr_rhs[0], &st_->d_pcr_rhs[1],
                    &st_->d_rodas_ctrl, &st_->d_red_part,
                    &st_->d_wrms_hi, &st_->d_wrms_lo,
                    &st_->d_or_part, &st_->d_scalars, &st_->d_flags_buf,
                    &r_ameta, &r_ay0, &r_ay1, &r_acap
                };
                if (cudaLaunchCooperativeKernel(
                        reinterpret_cast<const void *>(rodas5p_brusselator_traj_coop_kernel<true>),
                        dim3(static_cast<unsigned int>(grid)), dim3(kTrajBlockSize),
                        args, 0, st_->stream) != cudaSuccess) {
                    drain_stream_on_error(st_->stream, &work);
                    return MOSAIC_INTERNAL_ERROR;
                }
            } else {
                rodas5p_brusselator_traj_coop_kernel<false><<<1, kTrajBlockSize, 0, st_->stream>>>(
                    kp, st_->d_rodas_tab, st_->d_in_pack, st_->d_out_pack,
                    st_->d_y_buf[0], st_->d_y_buf[1], st_->d_f0,
                    st_->d_stage_state, st_->d_stage_rhs, st_->d_u_stages,
                    st_->d_L[0], st_->d_L[1], st_->d_D[0], st_->d_D[1],
                    st_->d_U[0], st_->d_U[1], st_->d_Dinv[0], st_->d_Dinv[1],
                    st_->d_alpha_lvl, st_->d_beta_lvl,
                    st_->d_pcr_rhs[0], st_->d_pcr_rhs[1],
                    st_->d_rodas_ctrl, st_->d_red_part,
                    st_->d_wrms_hi, st_->d_wrms_lo,
                    st_->d_or_part, st_->d_scalars, st_->d_flags_buf,
                    r_ameta, r_ay0, r_ay1, r_acap);
            }
        }
        work.cuda_kernel_launches += 1u;
        stats_out.launch_count = 1u;
        if (cudaGetLastError() != cudaSuccess) {
            drain_stream_on_error(st_->stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }

        // 1 packed D2H transfer: [DeviceTrajSummary, y_last, traj_out].
        if (cudaMemcpyAsync(st_->h_out_pack, st_->d_out_pack, out_bytes,
                            cudaMemcpyDeviceToHost, st_->stream) != cudaSuccess) {
            drain_stream_on_error(st_->stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_d2h_bytes += static_cast<std::uint64_t>(out_bytes);
        stats_out.d2h_count = 1u;

        const auto sync_t0 = std::chrono::steady_clock::now();
        const cudaError_t sync_rc = cudaStreamSynchronize(st_->stream);
        add_sync_ns(sync_t0, &work);
        if (sync_rc != cudaSuccess) {
            return MOSAIC_INTERNAL_ERROR;
        }

        const auto *summary = reinterpret_cast<const DeviceTrajSummary *>(st_->h_out_pack);
        const double *y_last = reinterpret_cast<const double *>(st_->h_out_pack + kTrajOutHeaderBytes);
        const double *dev_traj = y_last + n;

        stats_out.last_t = summary->last_t;
        stats_out.last_h = summary->last_h;
        stats_out.last_backward_error = summary->last_backward_error;
        stats_out.max_backward_error = summary->max_backward_error;
        stats_out.last_wrms = summary->last_wrms;
        stats_out.accepted_steps = summary->accepted_steps;
        st_->last_audit_total_steps = (want_audit_r) ? summary->accepted_steps : 0u;
        st_->last_audit_dim = (want_audit_r) ? n : 0u;
        stats_out.rejected_steps = summary->rejected_steps;
        stats_out.rhs_evals = summary->rhs_evals;
        stats_out.linear_factorizations = summary->linear_factorizations;
        stats_out.linear_solves = summary->linear_solves;
        stats_out.next_output_idx = summary->next_output_idx;
        stats_out.fallback_triggered = summary->fallback_triggered;
        stats_out.fallback_reason = summary->fallback_reason;

        work.rhs_evals += summary->rhs_evals;
        work.linear_factorizations += summary->linear_factorizations;
        work.linear_solves += summary->linear_solves;
        work.accepted_steps += summary->accepted_steps;
        work.rejected_steps += summary->rejected_steps;

        const std::size_t committed = static_cast<std::size_t>(
            std::min<uint64_t>(summary->next_output_idx, cfg.n_outputs));
        std::memcpy(traj_out, dev_traj, committed * n * sizeof(double));

        StepFingerprintChain fp_chain_r;
        if (want_fp_r) {
            const mosaic_status fp_rc = compute_step_fp_from_device(
                summary->accepted_steps, n, handoff, fp_chain_r, stats_out, work);
            if (fp_rc != MOSAIC_OK) {
                stats_out.status = fp_rc;
                return fp_rc;
            }
        }

        if (summary->fallback_triggered != 0) {
            if (summary->fallback_reason == MOSAIC_TRAJ_FALLBACK_MAX_ATTEMPTS) {
                stats_out.status = MOSAIC_RESOURCE_EXHAUSTED;
                return MOSAIC_RESOURCE_EXHAUSTED;
            }
            if (summary->fallback_reason == MOSAIC_TRAJ_FALLBACK_MIN_STEP) {
                stats_out.status = MOSAIC_NUMERICAL_FAILURE;
                return MOSAIC_NUMERICAL_FAILURE;
            }
            // Real-LTE CPU fallback via Rodas5pWorkspace::advance_to from last committed checkpoint.
            const mosaic_status fb_rc = resume_rodas5p_on_cpu_real_lte(
                cfg, t_sched_in, y_last, summary->last_t, summary->last_h,
                committed, traj_out, stats_out, work,
                want_fp_r ? &fp_chain_r : nullptr,
                handoff.step_id_offset + summary->accepted_steps);
            if (fb_rc == MOSAIC_OK && want_fp_r && fp_chain_r.is_valid()) {
                st_->last_fp_hex = fp_chain_r.hex_string();
                st_->last_fp_steps = fp_chain_r.step_count();
                st_->last_fp_valid = true;
            }
            return fb_rc;
        }

        if (committed != cfg.n_outputs) {
            stats_out.status = MOSAIC_NUMERICAL_FAILURE;
            return MOSAIC_NUMERICAL_FAILURE;
        }
        if (want_fp_r && fp_chain_r.is_valid()) {
            st_->last_fp_hex = fp_chain_r.hex_string();
            st_->last_fp_steps = fp_chain_r.step_count();
            st_->last_fp_valid = true;
        }
        stats_out.status = MOSAIC_OK;
        return MOSAIC_OK;
    }

    mosaic_status run_erk2d(
        const mosaic_traj_erk2d_config &cfg,
        const double *y0_in,
        const double *t_sched_in,
        double *traj_out,
        mosaic_traj_stats &stats_out,
        mosaic_work_counters &work) noexcept {
        stats_out = {};
        stats_out.status = MOSAIC_INVALID_ARGUMENT;
        st_->last_audit_total_steps = 0u;
        st_->last_audit_dim = 0u;
        st_->last_fp_valid = false;
        st_->last_fp_steps = 0u;
        st_->last_fp_hex.clear();
        const mosaic_traj_handoff_state handoff = st_->pending_handoff;
        st_->pending_handoff = {};
        const bool is_gs = (cfg.model_id == MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D);
        const bool is_ac = (cfg.model_id == MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D);
        if (st_->max_dim_erk2d == 0u || traj_out == nullptr ||
            (!is_gs && !is_ac) ||
            (cfg.method_id != MOSAIC_TRAJ_METHOD_DOPRI5 && cfg.method_id != MOSAIC_TRAJ_METHOD_TSIT5) ||
            cfg.side < 8 || cfg.side > 256) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        const std::size_t expected_dim = is_gs
                                             ? static_cast<std::size_t>(2 * cfg.side * cfg.side)
                                             : static_cast<std::size_t>(cfg.side * cfg.side);
        if (cfg.dim != expected_dim || cfg.dim > st_->max_dim_erk2d ||
            !valid_schedule(t_sched_in, cfg.n_outputs) || cfg.n_outputs > st_->max_outputs ||
            !valid_finite_vec(y0_in, cfg.dim) ||
            !std::isfinite(cfg.rtol) || cfg.rtol < 0.0 ||
            !std::isfinite(cfg.atol) || cfg.atol < 0.0 ||
            !std::isfinite(cfg.initial_step) || cfg.initial_step < 0.0 ||
            !std::isfinite(cfg.min_step) || !(cfg.min_step > 0.0) ||
            !std::isfinite(cfg.max_step) || !(cfg.max_step > 0.0) ||
            !std::isfinite(cfg.safety) || !(cfg.safety > 0.0 && cfg.safety < 1.0) ||
            !std::isfinite(cfg.min_factor) || !(cfg.min_factor > 0.0) ||
            !std::isfinite(cfg.max_factor) || !(cfg.max_factor >= cfg.min_factor) ||
            !std::isfinite(cfg.reject_max_factor) || !(cfg.reject_max_factor >= cfg.min_factor) ||
            cfg.max_attempts == 0u ||
            cfg.controller_kind < 0 || cfg.controller_kind > 2) {
            return MOSAIC_INVALID_ARGUMENT;
        }

        if (handoff.handoff_active != 0u && t_sched_in[0] != handoff.t_start) {
            return MOSAIC_INVALID_ARGUMENT;
        }

        const std::size_t dim = cfg.dim;
        const std::size_t in_bytes = (cfg.n_outputs + dim) * sizeof(double);
        const std::size_t out_bytes = kTrajOutHeaderBytes + (dim + cfg.n_outputs * dim) * sizeof(double);

        // 1 packed H2D transfer.
        std::memcpy(st_->h_in_pack, t_sched_in, cfg.n_outputs * sizeof(double));
        std::memcpy(st_->h_in_pack + cfg.n_outputs, y0_in, dim * sizeof(double));
        if (cudaMemcpyAsync(st_->d_in_pack, st_->h_in_pack, in_bytes,
                            cudaMemcpyHostToDevice, st_->stream) != cudaSuccess) {
            drain_stream_on_error(st_->stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_h2d_bytes += static_cast<std::uint64_t>(in_bytes);
        stats_out.h2d_count = 1u;

        ErkKernelParams kp{};
        kp.model_id = cfg.model_id;
        kp.method_id = cfg.method_id;
        kp.side = cfg.side;
        kp.controller_kind = cfg.controller_kind;
        kp.dim = dim;
        kp.n_outputs = cfg.n_outputs;
        kp.rtol = cfg.rtol;
        kp.atol = cfg.atol;
        kp.initial_step = cfg.initial_step;
        kp.min_step = cfg.min_step;
        kp.max_step = cfg.max_step;
        kp.safety = cfg.safety;
        kp.min_factor = cfg.min_factor;
        kp.max_factor = cfg.max_factor;
        kp.reject_max_factor = cfg.reject_max_factor;
        kp.max_attempts = cfg.max_attempts;
        kp.flags = cfg.flags;
        if (handoff.handoff_active != 0u) {
            kp.handoff_active = 1u;
            kp.init_h_acc = handoff.h_acc;
            kp.init_err_acc = handoff.pi_prev_err;
            kp.has_acc_history = (handoff.h_acc > 0.0) ? 1 : 0;
            kp.prev_rejected = (handoff.rejected_streak > 0u) ? 1 : 0;
            if (kp.initial_step == 0.0) kp.initial_step = handoff.proposed_h;
        }

        const int tiles_x = (cfg.side + kTrajTileSize - 1) / kTrajTileSize;
        const int num_tiles = tiles_x * tiles_x;
        const int max_coop = is_gs ? st_->max_coop_gs_blocks : st_->max_coop_ac_blocks;
        const bool use_coop = (st_->coop_supported != 0 && max_coop >= 2 && num_tiles >= 2);
        const int grid = use_coop ? std::min(num_tiles, max_coop) : 1;
        stats_out.cooperative_launch = use_coop ? 1 : 0;
        stats_out.grid_blocks = grid;

        // 1 persistent / cooperative kernel launch.
        const bool want_audit_e = (cfg.flags & MOSAIC_TRAJ_FLAG_AUDIT_STEPS) != 0u;
        const bool want_fp_e = (cfg.flags & MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS) != 0u;
        mosaic_traj_step_meta *e_ameta = nullptr;
        double *e_ay0 = nullptr;
        double *e_ay1 = nullptr;
        uint64_t e_acap = 0u;
        if (want_audit_e || want_fp_e) {
            const mosaic_status ast = ensure_audit_buffers(dim, want_audit_e);
            if (ast != MOSAIC_OK) {
                drain_stream_on_error(st_->stream, &work);
                return ast;
            }
            e_ameta = st_->d_audit_meta;
            e_ay0 = want_audit_e ? st_->d_audit_y0 : nullptr;
            e_ay1 = st_->d_audit_y1;
            e_acap = st_->audit_cap;
        }
        if (use_coop) {
            const void *fn = is_gs
                                 ? reinterpret_cast<const void *>(erk2d_traj_kernel<true, true>)
                                 : reinterpret_cast<const void *>(erk2d_traj_kernel<true, false>);
            void *args[] = {
                &kp, &st_->d_in_pack, &st_->d_out_pack,
                &st_->d_y_buf[0], &st_->d_y_buf[1], &st_->d_stage_state,
                &st_->d_u_stages, &st_->d_erk_ctrl, &st_->d_red_part,
                &st_->d_wrms_hi, &st_->d_wrms_lo,
                &st_->d_or_part, &st_->d_scalars, &st_->d_flags_buf,
                &e_ameta, &e_ay0, &e_ay1, &e_acap
            };
            if (cudaLaunchCooperativeKernel(fn, dim3(static_cast<unsigned int>(grid)),
                                            dim3(kTrajBlockSize), args, 0,
                                            st_->stream) != cudaSuccess) {
                drain_stream_on_error(st_->stream, &work);
                return MOSAIC_INTERNAL_ERROR;
            }
        } else if (is_gs) {
            erk2d_traj_kernel<false, true><<<1, kTrajBlockSize, 0, st_->stream>>>(
                kp, st_->d_in_pack, st_->d_out_pack,
                st_->d_y_buf[0], st_->d_y_buf[1], st_->d_stage_state,
                st_->d_u_stages, st_->d_erk_ctrl, st_->d_red_part,
                st_->d_wrms_hi, st_->d_wrms_lo,
                st_->d_or_part, st_->d_scalars, st_->d_flags_buf,
                e_ameta, e_ay0, e_ay1, e_acap);
        } else {
            erk2d_traj_kernel<false, false><<<1, kTrajBlockSize, 0, st_->stream>>>(
                kp, st_->d_in_pack, st_->d_out_pack,
                st_->d_y_buf[0], st_->d_y_buf[1], st_->d_stage_state,
                st_->d_u_stages, st_->d_erk_ctrl, st_->d_red_part,
                st_->d_wrms_hi, st_->d_wrms_lo,
                st_->d_or_part, st_->d_scalars, st_->d_flags_buf,
                e_ameta, e_ay0, e_ay1, e_acap);
        }
        work.cuda_kernel_launches += 1u;
        stats_out.launch_count = 1u;
        if (cudaGetLastError() != cudaSuccess) {
            drain_stream_on_error(st_->stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }

        // 1 packed D2H transfer.
        if (cudaMemcpyAsync(st_->h_out_pack, st_->d_out_pack, out_bytes,
                            cudaMemcpyDeviceToHost, st_->stream) != cudaSuccess) {
            drain_stream_on_error(st_->stream, &work);
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_d2h_bytes += static_cast<std::uint64_t>(out_bytes);
        stats_out.d2h_count = 1u;

        const auto sync_t0 = std::chrono::steady_clock::now();
        const cudaError_t sync_rc = cudaStreamSynchronize(st_->stream);
        add_sync_ns(sync_t0, &work);
        if (sync_rc != cudaSuccess) {
            return MOSAIC_INTERNAL_ERROR;
        }

        const auto *summary = reinterpret_cast<const DeviceTrajSummary *>(st_->h_out_pack);
        const double *y_last = reinterpret_cast<const double *>(st_->h_out_pack + kTrajOutHeaderBytes);
        const double *dev_traj = y_last + dim;

        stats_out.last_t = summary->last_t;
        stats_out.last_h = summary->last_h;
        stats_out.last_backward_error = 0.0;
        stats_out.max_backward_error = 0.0;
        stats_out.last_wrms = summary->last_wrms;
        stats_out.accepted_steps = summary->accepted_steps;
        st_->last_audit_total_steps = (want_audit_e) ? summary->accepted_steps : 0u;
        st_->last_audit_dim = (want_audit_e) ? dim : 0u;
        stats_out.rejected_steps = summary->rejected_steps;
        stats_out.rhs_evals = summary->rhs_evals;
        stats_out.linear_factorizations = 0u;
        stats_out.linear_solves = 0u;
        stats_out.next_output_idx = summary->next_output_idx;
        stats_out.fallback_triggered = summary->fallback_triggered;
        stats_out.fallback_reason = summary->fallback_reason;

        work.rhs_evals += summary->rhs_evals;
        work.accepted_steps += summary->accepted_steps;
        work.rejected_steps += summary->rejected_steps;

        const std::size_t committed = static_cast<std::size_t>(
            std::min<uint64_t>(summary->next_output_idx, cfg.n_outputs));
        std::memcpy(traj_out, dev_traj, committed * dim * sizeof(double));

        if (summary->fallback_triggered != 0) {
            stats_out.status = (summary->fallback_reason == MOSAIC_TRAJ_FALLBACK_MAX_ATTEMPTS)
                                   ? MOSAIC_RESOURCE_EXHAUSTED
                                   : MOSAIC_NUMERICAL_FAILURE;
            return stats_out.status;
        }
        if (committed != cfg.n_outputs) {
            stats_out.status = MOSAIC_NUMERICAL_FAILURE;
            return MOSAIC_NUMERICAL_FAILURE;
        }
        if (want_fp_e) {
            StepFingerprintChain fp_chain_e;
            const mosaic_status fp_rc = compute_step_fp_from_device(
                summary->accepted_steps, dim, handoff, fp_chain_e, stats_out, work);
            if (fp_rc != MOSAIC_OK) {
                stats_out.status = fp_rc;
                return fp_rc;
            }
            if (fp_chain_e.is_valid()) {
                st_->last_fp_hex = fp_chain_e.hex_string();
                st_->last_fp_steps = fp_chain_e.step_count();
                st_->last_fp_valid = true;
            }
        }
        stats_out.status = MOSAIC_OK;
        return MOSAIC_OK;
    }

private:
    std::unique_ptr<TrajectoryDeviceWorkspaceState> st_;
};

// Internal factory & dispatch entrypoints consumed by cuda/fast_companion_api.cu.
mosaic_status traj_workspace_create_impl(
    std::size_t max_dim_rodas5p,
    std::size_t max_dim_erk2d,
    std::size_t max_outputs,
    mosaic_work_counters *work,
    void **out_handle) noexcept {
    if (out_handle == nullptr) return MOSAIC_INVALID_ARGUMENT;
    *out_handle = nullptr;
    try {
        *out_handle = new TrajectoryDeviceWorkspace(
            max_dim_rodas5p, max_dim_erk2d, max_outputs, work);
        return MOSAIC_OK;
    } catch (const std::invalid_argument &) {
        return MOSAIC_INVALID_ARGUMENT;
    } catch (const std::bad_alloc &) {
        return MOSAIC_RESOURCE_EXHAUSTED;
    } catch (...) {
        return MOSAIC_INTERNAL_ERROR;
    }
}

void traj_workspace_destroy_impl(void *handle, mosaic_work_counters *work) noexcept {
    if (handle == nullptr) return;
    const auto t0 = std::chrono::steady_clock::now();
    delete static_cast<TrajectoryDeviceWorkspace *>(handle);
    add_sync_ns(t0, work);
}

std::uint64_t traj_workspace_arena_fp_impl(void *handle) noexcept {
    if (handle == nullptr) return 0u;
    return static_cast<TrajectoryDeviceWorkspace *>(handle)->arena_fingerprint();
}

int traj_workspace_is_stable_impl(void *handle) noexcept {
    if (handle == nullptr) return 0;
    return static_cast<TrajectoryDeviceWorkspace *>(handle)->is_pointer_stable() ? 1 : 0;
}

mosaic_status traj_rodas5p_brusselator_impl(
    void *handle,
    const mosaic_traj_rodas5p_config *cfg,
    const double *y0_in,
    const double *t_sched_in,
    double *traj_out,
    mosaic_traj_stats *stats_out,
    mosaic_work_counters *work) noexcept {
    if (handle == nullptr || cfg == nullptr || stats_out == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<TrajectoryDeviceWorkspace *>(handle)->run_rodas5p_brusselator(
        *cfg, y0_in, t_sched_in, traj_out, *stats_out, *work);
}

mosaic_status traj_erk2d_impl(
    void *handle,
    const mosaic_traj_erk2d_config *cfg,
    const double *y0_in,
    const double *t_sched_in,
    double *traj_out,
    mosaic_traj_stats *stats_out,
    mosaic_work_counters *work) noexcept {
    if (handle == nullptr || cfg == nullptr || stats_out == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<TrajectoryDeviceWorkspace *>(handle)->run_erk2d(
        *cfg, y0_in, t_sched_in, traj_out, *stats_out, *work);
}

mosaic_status traj_copy_audit_steps_impl(
    void *handle,
    uint64_t *out_total_steps,
    uint64_t *out_copied_steps,
    size_t *out_dim,
    mosaic_traj_step_meta *meta_out,
    double *y0_out,
    double *y1_out,
    uint64_t max_steps) noexcept {
    if (handle == nullptr) return MOSAIC_INVALID_ARGUMENT;
    return static_cast<TrajectoryDeviceWorkspace *>(handle)->copy_audit_steps(
        out_total_steps, out_copied_steps, out_dim, meta_out, y0_out, y1_out, max_steps);
}

mosaic_status traj_set_handoff_state_impl(
    void *handle,
    const mosaic_traj_handoff_state *state) noexcept {
    if (handle == nullptr) return MOSAIC_INVALID_ARGUMENT;
    return static_cast<TrajectoryDeviceWorkspace *>(handle)->set_handoff_state(state);
}

mosaic_status traj_get_step_fingerprint_impl(
    void *handle,
    char out_hex65[65],
    uint64_t *out_fp_steps) noexcept {
    if (handle == nullptr) return MOSAIC_INVALID_ARGUMENT;
    return static_cast<TrajectoryDeviceWorkspace *>(handle)->get_step_fingerprint(
        out_hex65, out_fp_steps);
}

}  // namespace mosaic_ode::gpu
