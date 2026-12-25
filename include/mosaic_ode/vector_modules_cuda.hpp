#ifndef MOSAIC_ODE_VECTOR_MODULES_CUDA_HPP
#define MOSAIC_ODE_VECTOR_MODULES_CUDA_HPP

#include "mosaic_ode/c_api.h"
#include "mosaic_ode/pde_cuda_kernels.hpp"

#include <stddef.h>
#include <stdint.h>

#define MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION 1u
#define MOSAIC_VECTOR_MAX_DIM 4096u
#define MOSAIC_VECTOR_MAX_BASIS_DIM 4u
#define MOSAIC_VECTOR_MAX_SAMPLES 11u
#define MOSAIC_VECTOR_MAX_RANK 4u
#define MOSAIC_VECTOR_MAX_EPOCH_ATTEMPTS 16u

#define MOSAIC_EESS_MODEL_BRUSSELATOR_1D 0

#define MOSAIC_HOMOTOPY_REGULAR_NEWTON 0
#define MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD 1
#define MOSAIC_HOMOTOPY_FUNCTION_ONLY 2

#define MOSAIC_HOMOTOPY_MODEL_BRUSSELATOR_1D 0
/* Coupled fold f(y, lambda) = (y^2 - lambda) + eps * L_neumann y (zero-flux 1D Laplacian). */
#define MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD 1

#define MOSAIC_ADAPTER_MODEL_DIAG_STIFF 0
#define MOSAIC_ADAPTER_MODEL_BRUSSELATOR_1D 1

#define MOSAIC_EPOCH_MODEL_DIAG_STIFF 0

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mosaic_eess_config {
    int32_t dim;
    int32_t basis_dim;
    int32_t n_samples;
    int32_t capacity;
    int32_t model_id;
    int32_t reserved;
    double radius;
    double h;
    double tol;
    mosaic_brusselator_params bparams;
} mosaic_eess_config;

typedef struct mosaic_eess_schedule_summary {
    int32_t components;
    int32_t paths;
    int32_t representatives[MOSAIC_VECTOR_MAX_SAMPLES];
    int32_t valid;
    int32_t is_homotopy_equivalence_claim;
    int32_t generation;
    int32_t committed_count;
    int32_t reserved;
    double birth;
    double death;
    double ortho_error_max;
    double min_wrms_residual;
    double best_score;
} mosaic_eess_schedule_summary;

typedef struct mosaic_homotopy_config {
    int32_t lane;
    int32_t model_id;
    int32_t dim;
    int32_t max_steps;
    int32_t max_corrector_iters;
    mosaic_derivative_policy derivative_policy;
    double ds;
    double lambda_start;
    double lambda_target;
    double eps;
    double tol;
    mosaic_brusselator_params bparams;
} mosaic_homotopy_config;

typedef struct mosaic_homotopy_result {
    double lambda_final;
    double max_residual;
    double min_alignment;
    double dlambda_ds_initial;
    double dlambda_ds_final;
    int32_t steps_taken;
    int32_t turning_point_detected;
    int32_t reached_target;
    mosaic_status status;
} mosaic_homotopy_result;

typedef struct mosaic_adapter_config {
    int32_t dim;
    int32_t max_rank;
    int32_t model_id;
    int32_t reserved;
    double factor_norm_cap;
    double min_pivot_tol;
    double h;
    double tol;
    mosaic_brusselator_params bparams;
} mosaic_adapter_config;

typedef struct mosaic_adapter_stats {
    uint64_t updates;
    uint64_t rollbacks;
    uint64_t abstains;
    uint64_t last_step;
    uint32_t streak;
    uint32_t active_rank;
    double last_cap_det;
    double last_cap_min_pivot;
    double last_cond_proxy;
    double wrms_residual;
    double max_residual;
    int32_t accepted;
    int32_t abstained;
} mosaic_adapter_stats;

typedef struct mosaic_epoch_config {
    int32_t dim;
    int32_t max_attempts;
    int32_t model_id;
    int32_t allow_graph;
    double t0;
    double h0;
    double atol;
    mosaic_brusselator_params bparams;
} mosaic_epoch_config;

typedef struct mosaic_epoch_stats {
    double t_final;
    double h_final;
    double max_residual;
    uint32_t attempts;
    uint32_t accepted;
    uint32_t accept_mask;
    uint32_t host_launches;
    int32_t graph_used;
    int32_t reserved;
} mosaic_epoch_stats;

typedef struct mosaic_fast_cuda_vector_api_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t (*library_abi_version)(void);
    mosaic_status (*vector_workspace_create)(
        size_t max_dim,
        mosaic_work_counters *work,
        void **out_handle);
    void (*vector_workspace_destroy)(
        void *handle,
        mosaic_work_counters *work);
    uint64_t (*vector_arena_fingerprint)(void *handle);
    int (*vector_is_pointer_stable)(void *handle);
    mosaic_status (*eess_init_committed)(
        void *handle,
        const mosaic_eess_config *cfg,
        const double *y_pred,
        const double *basis_colmajor,
        const double *xi_samples,
        mosaic_eess_schedule_summary *out_summary,
        mosaic_work_counters *work);
    mosaic_status (*eess_project_and_score)(
        void *handle,
        const mosaic_eess_config *cfg,
        const double *y_prev,
        const double *y_pred,
        const double *basis_colmajor,
        const double *xi_samples,
        const double *atol_vec,
        double rtol,
        double atol_scalar,
        double *out_y_candidates_opt,
        double *out_wrms_scores,
        mosaic_eess_schedule_summary *out_summary,
        mosaic_work_counters *work);
    mosaic_status (*eess_project_vectors)(
        void *handle,
        size_t dim,
        size_t basis_dim,
        const double *y_pred,
        const double *y_samples_colmajor,
        size_t n_samples,
        double *out_xi_samples,
        double *out_ortho_err_max,
        mosaic_work_counters *work);
    mosaic_status (*eess_commit_or_rollback)(
        void *handle,
        int solver_accepted,
        double scaled_residual,
        double tol,
        const double *y_pred_new_opt,
        int transport_basis,
        mosaic_eess_schedule_summary *out_summary,
        mosaic_work_counters *work);
    mosaic_status (*eess_get_committed_snapshot)(
        void *handle,
        double *out_basis_colmajor_opt,
        double *out_y_pred_opt,
        double *out_xi_samples_opt,
        double *out_scores_opt,
        int32_t *out_labels_opt,
        mosaic_eess_schedule_summary *out_summary,
        mosaic_work_counters *work);
    mosaic_status (*homotopy_continue)(
        void *handle,
        const mosaic_homotopy_config *cfg,
        const double *y_init,
        double *y_final_out,
        mosaic_homotopy_result *result_out,
        mosaic_work_counters *work);
    mosaic_status (*adapter_reset)(
        void *handle,
        const mosaic_adapter_config *cfg,
        const double *d0_vec,
        mosaic_work_counters *work);
    mosaic_status (*adapter_update_secant)(
        void *handle,
        uint64_t accepted_step,
        const double *s_fp64,
        const double *y_sec_fp64,
        float eta,
        mosaic_adapter_stats *stats_out,
        mosaic_work_counters *work);
    mosaic_status (*adapter_propose_and_certify)(
        void *handle,
        const double *y_prev,
        const double *k_diag_opt,
        const double *proposal_override_opt,
        double *y_new_out,
        mosaic_adapter_stats *stats_out,
        mosaic_work_counters *work);
    mosaic_status (*epoch_run)(
        void *handle,
        const mosaic_epoch_config *cfg,
        const double *y0_in,
        const double *k_diag_opt,
        double *y_final_out,
        mosaic_epoch_stats *stats_out,
        mosaic_work_counters *work);
    void *reserved[5];
} mosaic_fast_cuda_vector_api_v1;

typedef mosaic_status (*mosaic_get_fast_cuda_vector_api_v1_fn)(
    mosaic_fast_cuda_vector_api_v1 *out);

/* Caller must initialize out->abi_version = MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION
 * and out->struct_size = sizeof(mosaic_fast_cuda_vector_api_v1). */
MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_vector_api_v1(
    mosaic_fast_cuda_vector_api_v1 *out);

#ifdef __cplusplus
}

#include <cstddef>
#include <cstdint>
#include <memory>

#if defined(__CUDACC__) || defined(MOSAIC_VECTOR_INCLUDE_CUDA_HEADERS)
#include <cuda_runtime_api.h>
#endif

namespace mosaic_ode::gpu {

#if defined(__CUDACC__) || defined(MOSAIC_VECTOR_INCLUDE_CUDA_HEADERS)

class VectorDeviceWorkspace;

class VectorReducedEess {
public:
    explicit VectorReducedEess(VectorDeviceWorkspace &ws) noexcept : ws_(ws) {}

    mosaic_status init_committed(
        const mosaic_eess_config &cfg,
        const double *y_pred,
        const double *basis_colmajor,
        const double *xi_samples,
        mosaic_eess_schedule_summary &out_summary,
        mosaic_work_counters &work) noexcept;

    mosaic_status project_and_score(
        int n,
        int basis_dim,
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
        mosaic_work_counters &work) noexcept;

    mosaic_status project_vectors(
        std::size_t dim,
        std::size_t basis_dim,
        const double *y_pred,
        const double *y_samples_colmajor,
        std::size_t n_samples,
        double *out_xi_samples,
        double &out_ortho_err_max,
        mosaic_work_counters &work) noexcept;

    mosaic_status commit_or_rollback(
        bool solver_accepted,
        double scaled_residual,
        double tol,
        const double *y_pred_new_opt,
        bool transport_basis,
        mosaic_eess_schedule_summary &out_summary,
        mosaic_work_counters &work) noexcept;

    mosaic_status get_committed_snapshot(
        double *out_basis_colmajor_opt,
        double *out_y_pred_opt,
        double *out_xi_samples_opt,
        double *out_scores_opt,
        int32_t *out_labels_opt,
        mosaic_eess_schedule_summary &out_summary,
        mosaic_work_counters &work) noexcept;

private:
    VectorDeviceWorkspace &ws_;
};

class VectorMultiLaneHomotopy {
public:
    explicit VectorMultiLaneHomotopy(VectorDeviceWorkspace &ws) noexcept : ws_(ws) {}

    mosaic_status continue_path(
        const mosaic_homotopy_config &cfg,
        const double *y_init,
        double *y_final_out,
        mosaic_homotopy_result &result_out,
        mosaic_work_counters &work) noexcept;

private:
    VectorDeviceWorkspace &ws_;
};

class RankROnlineAdapter {
public:
    explicit RankROnlineAdapter(VectorDeviceWorkspace &ws) noexcept : ws_(ws) {}

    mosaic_status reset(
        const mosaic_adapter_config &cfg,
        const double *d0_vec,
        mosaic_work_counters &work) noexcept;

    mosaic_status update_secant(
        uint64_t accepted_step,
        const double *s_fp64,
        const double *y_sec_fp64,
        float eta,
        mosaic_adapter_stats &stats_out,
        mosaic_work_counters &work) noexcept;

    // rank is validated in [0, max_rank] (0 allows cold-start base D0^-1 proposal).
    // Execution uses the committed active_rank with live-factor guard re-validation.
    mosaic_status propose_smw(
        int n,
        int rank,
        const double *y_prev,
        const double *k_diag_opt,
        const double *proposal_override_opt,
        double *y_new_out,
        mosaic_adapter_stats &stats_out,
        mosaic_work_counters &work) noexcept;

private:
    VectorDeviceWorkspace &ws_;
};

class VectorGraphEpoch {
public:
    explicit VectorGraphEpoch(VectorDeviceWorkspace &ws) noexcept : ws_(ws) {}

    mosaic_status launch(
        int n,
        const mosaic_epoch_config &cfg,
        const double *y0_in,
        const double *k_diag_opt,
        double *y_final_out,
        mosaic_epoch_stats &stats_out,
        mosaic_work_counters &work) noexcept;

private:
    VectorDeviceWorkspace &ws_;
};

class VectorDeviceWorkspace {
public:
    static std::unique_ptr<VectorDeviceWorkspace> create(
        std::size_t max_dim,
        mosaic_work_counters *work = nullptr);

    explicit VectorDeviceWorkspace(
        std::size_t max_dim,
        mosaic_work_counters *work = nullptr);
    ~VectorDeviceWorkspace();

    VectorDeviceWorkspace(const VectorDeviceWorkspace &) = delete;
    VectorDeviceWorkspace &operator=(const VectorDeviceWorkspace &) = delete;

    [[nodiscard]] std::size_t max_dim() const noexcept;
    [[nodiscard]] std::uint64_t arena_fingerprint() const noexcept;
    [[nodiscard]] bool is_pointer_stable() const noexcept;

    VectorReducedEess eess() noexcept { return VectorReducedEess(*this); }
    VectorMultiLaneHomotopy homotopy() noexcept { return VectorMultiLaneHomotopy(*this); }
    RankROnlineAdapter adapter() noexcept { return RankROnlineAdapter(*this); }
    VectorGraphEpoch epoch() noexcept { return VectorGraphEpoch(*this); }

    struct Impl;
    Impl &impl() noexcept { return *impl_; }
    const Impl &impl() const noexcept { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

#endif  // defined(__CUDACC__) || defined(MOSAIC_VECTOR_INCLUDE_CUDA_HEADERS)

}  // namespace mosaic_ode::gpu

#endif  // __cplusplus

#endif  // MOSAIC_ODE_VECTOR_MODULES_CUDA_HPP
