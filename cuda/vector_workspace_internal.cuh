#pragma once

#define MOSAIC_VECTOR_INCLUDE_CUDA_HEADERS 1
#include "mosaic_ode/vector_modules_cuda.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mosaic_ode::gpu {

constexpr int kVecBlockSize = 256;
constexpr int kVecBwMax = 2;
constexpr int kVecUpperWidth = 5;  // diag + up to 4 superdiagonals under partial pivoting

struct DeviceEpochCtrl {
    double t;
    double h;
    double atol;
    double max_residual;
    unsigned int attempts;
    unsigned int accepted;
    unsigned int mask;
    unsigned int limit;
    int dim;
    int model_id;
    int failed;
    int reserved;
};

struct DeviceHomotopyCtrl {
    int dim;
    int lane;
    int model_id;
    int bw_l;
    int bw_u;
    double eps;
    double lambda;
    double ds;
    double alpha;
    double A;
    double B;
    double tol;
    double max_res;
    double lin_err;
    double det_2x2;
    int failed;
    int reserved;
};

struct DeviceAdapterCtrl {
    int dim;
    int max_rank;
    int active_rank;
    int model_id;
    double factor_norm_cap;
    double min_pivot_tol;
    double h;
    double tol;
    double alpha;
    double A;
    double B;
    double cap_det;
    double cap_min_pivot;
    double cond_proxy;
    double r_old;
    double r_new;
    double wrms_res;
    double max_res;
    int guard_ok;
    int accepted;
    int has_override;
    int reserved;
};

struct VectorDeviceWorkspace::Impl {
    std::size_t max_dim{0};
    std::uint64_t arena_fp{0};
    cudaStream_t compute_stream{nullptr};
    cudaStream_t learn_stream{nullptr};
    cudaEvent_t evt_compute_to_learn{nullptr};
    cudaEvent_t evt_learn_to_compute{nullptr};
    bool has_compute_to_learn{false};
    bool has_learn_to_compute{false};

    // ----- EESS / Reduced Topology buffers -----
    double *d_q_comm{nullptr};         // max_dim * 4
    double *d_ypred_comm{nullptr};     // max_dim
    double *d_xi_comm{nullptr};        // 11 * 4
    double *d_scores_comm{nullptr};    // 11
    int32_t *d_labels_comm{nullptr};   // 11

    double *d_q_stage{nullptr};        // max_dim * 4
    double *d_ypred_stage{nullptr};    // max_dim
    double *d_ypred_new{nullptr};      // max_dim
    double *d_yprev{nullptr};          // max_dim
    double *d_xi_stage{nullptr};       // 11 * 4
    double *d_xi_work{nullptr};        // 11 * 4
    double *d_y_cands{nullptr};        // 11 * max_dim
    double *d_r_cands{nullptr};        // 11 * max_dim
    double *d_scores_stage{nullptr};   // 11
    int32_t *d_labels_stage{nullptr};  // 11
    double *d_atol_vec{nullptr};       // max_dim
    double *d_ortho_err{nullptr};      // 1
    int *d_eess_status{nullptr};       // 1
    mosaic_eess_schedule_summary *d_summary_stage{nullptr};  // 1

    bool eess_has_committed{false};
    bool eess_has_staging{false};
    mosaic_eess_config eess_comm_cfg{};
    mosaic_eess_config eess_stage_cfg{};
    mosaic_eess_schedule_summary eess_comm_summary{};
    mosaic_eess_schedule_summary eess_stage_summary{};

    // ----- Multi-lane Homotopy buffers -----
    double *d_h_y{nullptr};            // max_dim
    double *d_h_y_trial{nullptr};      // max_dim
    double *d_h_y_base{nullptr};       // max_dim
    double *d_h_r{nullptr};            // max_dim
    double *d_h_ty{nullptr};           // max_dim
    double *d_h_ty_prev{nullptr};      // max_dim
    double *d_h_rhs{nullptr};          // max_dim
    double *d_h_dx{nullptr};           // max_dim
    double *d_h_band_u{nullptr};       // max_dim * 5
    double *d_h_c{nullptr};            // max_dim
    double *d_h_rb{nullptr};           // max_dim
    double *d_h_g_hist{nullptr};       // 4 * max_dim (Anderson m <= 3)
    double *d_h_f_hist{nullptr};       // 4 * max_dim
    double *d_h_tmp{nullptr};          // max_dim
    DeviceHomotopyCtrl *d_h_ctrl{nullptr};

    // ----- Rank-r Online Adapter buffers (FP32 factors + FP64 certification) -----
    double *d_a_d0{nullptr};           // max_dim (FP64)
    double *d_a_s{nullptr};            // max_dim (FP64)
    double *d_a_ysec{nullptr};         // max_dim (FP64)
    double *d_a_yprev{nullptr};        // max_dim (FP64)
    double *d_a_ynew{nullptr};         // max_dim (FP64)
    double *d_a_k{nullptr};            // max_dim (FP64)
    double *d_a_r{nullptr};            // max_dim (FP64)
    double *d_a_override{nullptr};     // max_dim (FP64)
    float *d_a_u_comm{nullptr};        // max_dim * 4 (FP32)
    float *d_a_v_comm{nullptr};        // max_dim * 4 (FP32)
    float *d_a_u_cand{nullptr};        // max_dim * 4 (FP32)
    float *d_a_v_cand{nullptr};        // max_dim * 4 (FP32)
    float *d_a_rhs32{nullptr};         // max_dim (FP32)
    float *d_a_prop32{nullptr};        // max_dim (FP32)
    DeviceAdapterCtrl *d_a_ctrl{nullptr};

    bool adapter_initialized{false};
    mosaic_adapter_config adapter_cfg{};
    uint64_t adapter_updates{0};
    uint64_t adapter_rollbacks{0};
    uint64_t adapter_abstains{0};
    uint64_t adapter_last_step{0};
    uint32_t adapter_streak{0};
    uint32_t adapter_active_rank{0};
    double adapter_last_cap_det{1.0};
    double adapter_last_cap_min_pivot{1.0};
    double adapter_last_cond_proxy{1.0};

    // ----- Vector Graph Epoch buffers -----
    double *d_ep_y{nullptr};           // max_dim
    double *d_ep_k{nullptr};           // max_dim
    double *d_ep_full{nullptr};        // max_dim
    double *d_ep_mid{nullptr};         // max_dim
    double *d_ep_end{nullptr};         // max_dim
    DeviceEpochCtrl *d_ep_ctrl{nullptr};
    cudaGraphExec_t epoch_exec{nullptr};
    bool epoch_graph_ready{false};

    [[nodiscard]] std::uint64_t compute_fingerprint() const noexcept;
    void drain_stream_on_error(cudaStream_t s, mosaic_work_counters *work) noexcept;
    void destroy_all() noexcept;
};

inline void vec_add_elapsed_ns(
    std::chrono::steady_clock::time_point start,
    mosaic_work_counters *work) noexcept {
    if (work == nullptr) return;
    const auto end = std::chrono::steady_clock::now();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    if (ns > 0) {
        work->cuda_sync_ns += static_cast<std::uint64_t>(ns);
    }
}

inline void vec_check_cuda(cudaError_t rc, const char *what) {
    if (rc != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(rc));
    }
}

__device__ __forceinline__ double vec_warp_reduce_sum(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double vec_warp_reduce_max(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmax(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ int vec_warp_reduce_and(int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val &= __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Single-block (blockDim.x == 256) exact reductions using shared memory.
__device__ __forceinline__ double vec_block_sum(double val, double *smem) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    val = vec_warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    double res = 0.0;
    if (warp == 0) {
        double v = (lane < 8) ? smem[lane] : 0.0;
        v = vec_warp_reduce_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ double vec_block_max_finite(double val, int finite_flag, double *smem, int *iflag) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    int f = vec_warp_reduce_and(finite_flag);
    double m = vec_warp_reduce_max(finite_flag ? val : 0.0);
    if (lane == 0) {
        smem[warp] = m;
        iflag[warp] = f;
    }
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? smem[lane] : 0.0;
        int fv = (lane < 8) ? iflag[lane] : 1;
        v = vec_warp_reduce_max(v);
        fv = vec_warp_reduce_and(fv);
        if (lane == 0) {
            smem[0] = fv ? v : __longlong_as_double(0x7ff8000000000000LL);
            iflag[0] = fv;
        }
    }
    __syncthreads();
    double res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void vec_brusselator_cell(
    int cell,
    int n_blocks,
    const double *__restrict__ y,
    double alpha,
    double A,
    double B,
    double &fu,
    double &fv) {
    const double dx = 1.0 / static_cast<double>(n_blocks + 1);
    const double coeff = alpha / (dx * dx);
    const double u_bc = A;
    const double v_bc = (A > 0.0) ? (B / A) : 0.0;
    const double u = y[2 * cell];
    const double v = y[2 * cell + 1];
    const double ul = (cell == 0) ? u_bc : y[2 * (cell - 1)];
    const double ur = (cell + 1 == n_blocks) ? u_bc : y[2 * (cell + 1)];
    const double vl = (cell == 0) ? v_bc : y[2 * (cell - 1) + 1];
    const double vr = (cell + 1 == n_blocks) ? v_bc : y[2 * (cell + 1) + 1];
    fu = A + u * u * v - (B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
    fv = B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
}

// Helper defined in cuda/vector_online_graph.cu, called from VectorDeviceWorkspace ctor/dtor.
bool vec_epoch_build_graph(VectorDeviceWorkspace::Impl &impl) noexcept;
void vec_epoch_destroy_graph(VectorDeviceWorkspace::Impl &impl) noexcept;

}  // namespace mosaic_ode::gpu
