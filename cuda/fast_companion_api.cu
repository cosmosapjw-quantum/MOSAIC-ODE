#include "mosaic_ode/nd_shadow_probe.hpp"
#include "mosaic_ode/pde_cuda_kernels.hpp"
#include "mosaic_ode/trajectory_cuda_kernels.hpp"
#include "vector_workspace_internal.cuh"

#include <chrono>
#include <exception>
#include <new>
#include <optional>
#include <stdexcept>

namespace {

void add_elapsed_ns(
    std::chrono::steady_clock::time_point start,
    mosaic_work_counters *work) noexcept {
    if (work == nullptr) return;
    const auto end = std::chrono::steady_clock::now();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    if (ns > 0) {
        work->cuda_sync_ns += static_cast<std::uint64_t>(ns);
    }
}

uint32_t fast_cuda_library_abi_version(void) {
    return MOSAIC_FAST_CUDA_ABI_VERSION;
}

mosaic_status fast_cuda_probe_create(
    size_t max_dim,
    mosaic_work_counters *work,
    void **out_handle) {
    if (out_handle == nullptr) return MOSAIC_INVALID_ARGUMENT;
    *out_handle = nullptr;
    if (max_dim == 0u || max_dim > MOSAIC_ND_SHADOW_PROBE_MAX_DIM) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const auto start = std::chrono::steady_clock::now();
    mosaic_status st = MOSAIC_OK;
    try {
        *out_handle = new mosaic_ode::gpu::NdShadowProbe(max_dim, nullptr);
    } catch (const std::invalid_argument &) {
        st = MOSAIC_INVALID_ARGUMENT;
    } catch (const std::bad_alloc &) {
        st = MOSAIC_RESOURCE_EXHAUSTED;
    } catch (...) {
        st = MOSAIC_INTERNAL_ERROR;
    }
    add_elapsed_ns(start, work);
    return st;
}

void fast_cuda_probe_destroy(void *handle, mosaic_work_counters *work) {
    if (handle == nullptr) return;
    const auto start = std::chrono::steady_clock::now();
    delete static_cast<mosaic_ode::gpu::NdShadowProbe *>(handle);
    add_elapsed_ns(start, work);
}

int fast_cuda_probe_has_free_slot(void *handle) {
    if (handle == nullptr) return 0;
    return static_cast<mosaic_ode::gpu::NdShadowProbe *>(handle)->has_free_slot() ? 1 : 0;
}

mosaic_status fast_cuda_probe_submit_jvp(
    void *handle,
    const mosaic_capabilities_result_v2 *caps,
    size_t dim,
    const double *v1,
    const double *w1,
    const double *v2,
    const double *w2,
    double window,
    uint64_t generation,
    uint64_t *remaining_attempts,
    mosaic_work_counters *work,
    int *out_submitted) {
    if (handle == nullptr || caps == nullptr || remaining_attempts == nullptr ||
        work == nullptr || out_submitted == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    *out_submitted = 0;
    bool submitted = false;
    const mosaic_status st =
        static_cast<mosaic_ode::gpu::NdShadowProbe *>(handle)->submit_jvp_sample(
            *caps, dim, v1, w1, v2, w2, window, generation, *remaining_attempts, *work, submitted);
    *out_submitted = submitted ? 1 : 0;
    return st;
}

mosaic_status fast_cuda_probe_poll(
    void *handle,
    uint64_t generation,
    mosaic_work_counters *work,
    int *out_ready,
    int *out_regime,
    double *out_nonnormality_residual) {
    if (handle == nullptr || work == nullptr || out_ready == nullptr || out_regime == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    *out_ready = 0;
    *out_regime = static_cast<int>(mosaic_ode::Regime::Invalid);
    if (out_nonnormality_residual != nullptr) {
        *out_nonnormality_residual = 0.0;
    }
    std::optional<mosaic_ode::gpu::NdProbeResult> result;
    const mosaic_status st =
        static_cast<mosaic_ode::gpu::NdShadowProbe *>(handle)->poll(generation, *work, result);
    if (st == MOSAIC_OK && result.has_value()) {
        *out_ready = 1;
        *out_regime = static_cast<int>(result->regime);
        if (out_nonnormality_residual != nullptr) {
            *out_nonnormality_residual = result->nonnorm_res;
        }
    }
    return st;
}

mosaic_status fast_cuda_probe_finish(void *handle, mosaic_work_counters *work) {
    if (handle == nullptr || work == nullptr) return MOSAIC_INVALID_ARGUMENT;
    return static_cast<mosaic_ode::gpu::NdShadowProbe *>(handle)->finish(*work);
}

uint32_t fast_cuda_pde_library_abi_version(void) {
    return MOSAIC_FAST_CUDA_PDE_ABI_VERSION;
}

mosaic_status fast_cuda_pde_workspace_create(
    size_t max_dim,
    mosaic_work_counters *work,
    void **out_handle) {
    if (out_handle == nullptr) return MOSAIC_INVALID_ARGUMENT;
    *out_handle = nullptr;
    if (max_dim < 2u || max_dim > MOSAIC_PDE_MAX_DIM) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    mosaic_status st = MOSAIC_OK;
    try {
        auto ptr = mosaic_ode::gpu::PdeDeviceWorkspace::create(max_dim, work, nullptr);
        *out_handle = ptr.release();
    } catch (const std::invalid_argument &) {
        st = MOSAIC_INVALID_ARGUMENT;
    } catch (const std::bad_alloc &) {
        st = MOSAIC_RESOURCE_EXHAUSTED;
    } catch (...) {
        st = MOSAIC_INTERNAL_ERROR;
    }
    return st;
}

void fast_cuda_pde_workspace_destroy(void *handle, mosaic_work_counters *work) {
    if (handle == nullptr) return;
    const auto start = std::chrono::steady_clock::now();
    delete static_cast<mosaic_ode::gpu::PdeDeviceWorkspace *>(handle);
    add_elapsed_ns(start, work);
}

uint64_t fast_cuda_pde_workspace_arena_fingerprint(void *handle) {
    if (handle == nullptr) return 0u;
    return static_cast<mosaic_ode::gpu::PdeDeviceWorkspace *>(handle)->arena_fingerprint();
}

int fast_cuda_pde_workspace_is_pointer_stable(void *handle) {
    if (handle == nullptr) return 0;
    return static_cast<mosaic_ode::gpu::PdeDeviceWorkspace *>(handle)->is_pointer_stable() ? 1 : 0;
}

mosaic_status fast_cuda_pde_brusselator_rhs_host(
    void *handle,
    size_t n,
    const double *y_in,
    const mosaic_brusselator_params *params,
    double *f_out,
    mosaic_work_counters *work) {
    if (handle == nullptr || work == nullptr) return MOSAIC_INVALID_ARGUMENT;
    const mosaic_ode::gpu::BrusselatorParams p =
        (params != nullptr) ? mosaic_ode::gpu::BrusselatorParams{params->alpha, params->A, params->B}
                            : mosaic_ode::gpu::BrusselatorParams{};
    return static_cast<mosaic_ode::gpu::PdeDeviceWorkspace *>(handle)->brusselator_rhs_host(
        n, y_in, p, f_out, *work);
}

mosaic_status fast_cuda_pde_rodas5p_step_host(
    void *handle,
    size_t n,
    const double *y_in,
    double h,
    double rtol,
    const double *atol_vec,
    double atol_scalar,
    const mosaic_brusselator_params *params,
    double *y_new_out,
    mosaic_pde_step_stats *stats_out,
    mosaic_work_counters *work) {
    if (handle == nullptr || stats_out == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const mosaic_ode::gpu::BrusselatorParams p =
        (params != nullptr) ? mosaic_ode::gpu::BrusselatorParams{params->alpha, params->A, params->B}
                            : mosaic_ode::gpu::BrusselatorParams{};
    mosaic_ode::gpu::PdeStepStats st_cpp{};
    const mosaic_status rc =
        static_cast<mosaic_ode::gpu::PdeDeviceWorkspace *>(handle)->rodas5p_brusselator_pcr_step_host(
            n, y_in, h, rtol, atol_vec, atol_scalar, p, y_new_out, st_cpp, *work);
    *stats_out = mosaic_pde_step_stats{};
    stats_out->wrms_error = st_cpp.wrms_error;
    stats_out->max_residual = st_cpp.max_residual;
    stats_out->linear_backward_error = st_cpp.linear_backward_error;
    stats_out->pcr_fallback = st_cpp.pcr_fallback;
    stats_out->window_iters = st_cpp.window_iters;
    stats_out->status = st_cpp.status;
    return rc;
}

mosaic_status fast_cuda_pde_rodas5p_wrms_host(
    void *handle,
    size_t n,
    const double *y_in,
    const double *y_new_in,
    const double *err_in,
    double rtol,
    const double *atol_vec,
    double atol_scalar,
    double *wrms_out,
    mosaic_work_counters *work) {
    if (handle == nullptr || wrms_out == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<mosaic_ode::gpu::PdeDeviceWorkspace *>(handle)->rodas5p_wrms_host(
        n, y_in, y_new_in, err_in, rtol, atol_vec, atol_scalar, *wrms_out, *work);
}

mosaic_status fast_cuda_pde_window_bdf1_solve_host(
    void *handle,
    const mosaic_pde_window_config *cfg,
    const double *y0_in,
    double *z_out,
    mosaic_pde_step_stats *stats_out,
    mosaic_work_counters *work) {
    if (handle == nullptr || cfg == nullptr || stats_out == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    mosaic_ode::gpu::PdeWindowConfig c{};
    c.model_id = cfg->model_id;
    c.dim = cfg->dim;
    c.side = cfg->side;
    c.width = cfg->width;
    c.max_iters = cfg->max_iters;
    c.h = cfg->h;
    c.tol = cfg->tol;
    mosaic_ode::gpu::PdeStepStats st_cpp{};
    const mosaic_status rc =
        static_cast<mosaic_ode::gpu::PdeDeviceWorkspace *>(handle)->window_bdf1_solve_host(
            c, y0_in, z_out, st_cpp, *work);
    *stats_out = mosaic_pde_step_stats{};
    stats_out->wrms_error = st_cpp.wrms_error;
    stats_out->max_residual = st_cpp.max_residual;
    stats_out->linear_backward_error = st_cpp.linear_backward_error;
    stats_out->pcr_fallback = st_cpp.pcr_fallback;
    stats_out->window_iters = st_cpp.window_iters;
    stats_out->status = st_cpp.status;
    return rc;
}

}  // namespace

extern "C" MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_api_v1(
    mosaic_fast_cuda_api_v1 *out) {
    if (out == nullptr ||
        out->abi_version != MOSAIC_FAST_CUDA_ABI_VERSION ||
        out->struct_size < sizeof(mosaic_fast_cuda_api_v1)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    *out = mosaic_fast_cuda_api_v1{};
    out->abi_version = MOSAIC_FAST_CUDA_ABI_VERSION;
    out->struct_size = static_cast<uint32_t>(sizeof(mosaic_fast_cuda_api_v1));
    out->library_abi_version = &fast_cuda_library_abi_version;
    out->probe_create = &fast_cuda_probe_create;
    out->probe_destroy = &fast_cuda_probe_destroy;
    out->probe_has_free_slot = &fast_cuda_probe_has_free_slot;
    out->probe_submit_jvp = &fast_cuda_probe_submit_jvp;
    out->probe_poll = &fast_cuda_probe_poll;
    out->probe_finish = &fast_cuda_probe_finish;
    return MOSAIC_OK;
}

extern "C" MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_pde_api_v1(
    mosaic_fast_cuda_pde_api_v1 *out) {
    if (out == nullptr ||
        out->abi_version != MOSAIC_FAST_CUDA_PDE_ABI_VERSION ||
        out->struct_size < sizeof(mosaic_fast_cuda_pde_api_v1)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    *out = mosaic_fast_cuda_pde_api_v1{};
    out->abi_version = MOSAIC_FAST_CUDA_PDE_ABI_VERSION;
    out->struct_size = static_cast<uint32_t>(sizeof(mosaic_fast_cuda_pde_api_v1));
    out->library_abi_version = &fast_cuda_pde_library_abi_version;
    out->workspace_create = &fast_cuda_pde_workspace_create;
    out->workspace_destroy = &fast_cuda_pde_workspace_destroy;
    out->workspace_arena_fingerprint = &fast_cuda_pde_workspace_arena_fingerprint;
    out->workspace_is_pointer_stable = &fast_cuda_pde_workspace_is_pointer_stable;
    out->brusselator_rhs_host = &fast_cuda_pde_brusselator_rhs_host;
    out->rodas5p_brusselator_pcr_step_host = &fast_cuda_pde_rodas5p_step_host;
    out->rodas5p_wrms_host = &fast_cuda_pde_rodas5p_wrms_host;
    out->window_bdf1_solve_host = &fast_cuda_pde_window_bdf1_solve_host;
    return MOSAIC_OK;
}

namespace {

uint32_t fast_cuda_vector_library_abi_version(void) {
    return MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION;
}

mosaic_status fast_cuda_vector_workspace_create(
    size_t max_dim,
    mosaic_work_counters *work,
    void **out_handle) {
    if (out_handle == nullptr) return MOSAIC_INVALID_ARGUMENT;
    *out_handle = nullptr;
    if (max_dim < 2u || max_dim > MOSAIC_VECTOR_MAX_DIM) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    mosaic_status st = MOSAIC_OK;
    try {
        auto ptr = mosaic_ode::gpu::VectorDeviceWorkspace::create(max_dim, work);
        *out_handle = ptr.release();
    } catch (const std::invalid_argument &) {
        st = MOSAIC_INVALID_ARGUMENT;
    } catch (const std::bad_alloc &) {
        st = MOSAIC_RESOURCE_EXHAUSTED;
    } catch (...) {
        st = MOSAIC_INTERNAL_ERROR;
    }
    return st;
}

void fast_cuda_vector_workspace_destroy(void *handle, mosaic_work_counters *work) {
    if (handle == nullptr) return;
    const auto start = std::chrono::steady_clock::now();
    delete static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle);
    add_elapsed_ns(start, work);
}

uint64_t fast_cuda_vector_arena_fingerprint(void *handle) {
    if (handle == nullptr) return 0u;
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->arena_fingerprint();
}

int fast_cuda_vector_is_pointer_stable(void *handle) {
    if (handle == nullptr) return 0;
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->is_pointer_stable() ? 1 : 0;
}

mosaic_status fast_cuda_eess_init_committed(
    void *handle,
    const mosaic_eess_config *cfg,
    const double *y_pred,
    const double *basis_colmajor,
    const double *xi_samples,
    mosaic_eess_schedule_summary *out_summary,
    mosaic_work_counters *work) {
    if (handle == nullptr || cfg == nullptr || out_summary == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->eess().init_committed(
        *cfg, y_pred, basis_colmajor, xi_samples, *out_summary, *work);
}

mosaic_status fast_cuda_eess_project_and_score(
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
    mosaic_work_counters *work) {
    if (handle == nullptr || cfg == nullptr || out_summary == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->eess().project_and_score(
        cfg->dim, cfg->basis_dim, *cfg, y_prev, y_pred, basis_colmajor, xi_samples,
        atol_vec, rtol, atol_scalar, out_y_candidates_opt, out_wrms_scores, *out_summary, *work);
}

mosaic_status fast_cuda_eess_project_vectors(
    void *handle,
    size_t dim,
    size_t basis_dim,
    const double *y_pred,
    const double *y_samples_colmajor,
    size_t n_samples,
    double *out_xi_samples,
    double *out_ortho_err_max,
    mosaic_work_counters *work) {
    if (handle == nullptr || out_ortho_err_max == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->eess().project_vectors(
        dim, basis_dim, y_pred, y_samples_colmajor, n_samples, out_xi_samples, *out_ortho_err_max, *work);
}

mosaic_status fast_cuda_eess_commit_or_rollback(
    void *handle,
    int solver_accepted,
    double scaled_residual,
    double tol,
    const double *y_pred_new_opt,
    int transport_basis,
    mosaic_eess_schedule_summary *out_summary,
    mosaic_work_counters *work) {
    if (handle == nullptr || out_summary == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->eess().commit_or_rollback(
        solver_accepted != 0, scaled_residual, tol, y_pred_new_opt, transport_basis != 0,
        *out_summary, *work);
}

mosaic_status fast_cuda_eess_get_committed_snapshot(
    void *handle,
    double *out_basis_colmajor_opt,
    double *out_y_pred_opt,
    double *out_xi_samples_opt,
    double *out_scores_opt,
    int32_t *out_labels_opt,
    mosaic_eess_schedule_summary *out_summary,
    mosaic_work_counters *work) {
    if (handle == nullptr || out_summary == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->eess().get_committed_snapshot(
        out_basis_colmajor_opt, out_y_pred_opt, out_xi_samples_opt, out_scores_opt, out_labels_opt,
        *out_summary, *work);
}

mosaic_status fast_cuda_homotopy_continue(
    void *handle,
    const mosaic_homotopy_config *cfg,
    const double *y_init,
    double *y_final_out,
    mosaic_homotopy_result *result_out,
    mosaic_work_counters *work) {
    if (handle == nullptr || cfg == nullptr || result_out == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->homotopy().continue_path(
        *cfg, y_init, y_final_out, *result_out, *work);
}

mosaic_status fast_cuda_adapter_reset(
    void *handle,
    const mosaic_adapter_config *cfg,
    const double *d0_vec,
    mosaic_work_counters *work) {
    if (handle == nullptr || cfg == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->adapter().reset(
        *cfg, d0_vec, *work);
}

mosaic_status fast_cuda_adapter_update_secant(
    void *handle,
    uint64_t accepted_step,
    const double *s_fp64,
    const double *y_sec_fp64,
    float eta,
    mosaic_adapter_stats *stats_out,
    mosaic_work_counters *work) {
    if (handle == nullptr || stats_out == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->adapter().update_secant(
        accepted_step, s_fp64, y_sec_fp64, eta, *stats_out, *work);
}

mosaic_status fast_cuda_adapter_propose_and_certify(
    void *handle,
    const double *y_prev,
    const double *k_diag_opt,
    const double *proposal_override_opt,
    double *y_new_out,
    mosaic_adapter_stats *stats_out,
    mosaic_work_counters *work) {
    if (handle == nullptr || stats_out == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    auto *ws = static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle);
    return ws->adapter().propose_smw(
        ws->impl().adapter_cfg.dim, static_cast<int>(ws->impl().adapter_active_rank),
        y_prev, k_diag_opt, proposal_override_opt, y_new_out, *stats_out, *work);
}

mosaic_status fast_cuda_epoch_run(
    void *handle,
    const mosaic_epoch_config *cfg,
    const double *y0_in,
    const double *k_diag_opt,
    double *y_final_out,
    mosaic_epoch_stats *stats_out,
    mosaic_work_counters *work) {
    if (handle == nullptr || cfg == nullptr || stats_out == nullptr || work == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return static_cast<mosaic_ode::gpu::VectorDeviceWorkspace *>(handle)->epoch().launch(
        cfg->dim, *cfg, y0_in, k_diag_opt, y_final_out, *stats_out, *work);
}

}  // namespace

extern "C" MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_vector_api_v1(
    mosaic_fast_cuda_vector_api_v1 *out) {
    if (out == nullptr ||
        out->abi_version != MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION ||
        out->struct_size < sizeof(mosaic_fast_cuda_vector_api_v1)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    *out = mosaic_fast_cuda_vector_api_v1{};
    out->abi_version = MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION;
    out->struct_size = static_cast<uint32_t>(sizeof(mosaic_fast_cuda_vector_api_v1));
    out->library_abi_version = &fast_cuda_vector_library_abi_version;
    out->vector_workspace_create = &fast_cuda_vector_workspace_create;
    out->vector_workspace_destroy = &fast_cuda_vector_workspace_destroy;
    out->vector_arena_fingerprint = &fast_cuda_vector_arena_fingerprint;
    out->vector_is_pointer_stable = &fast_cuda_vector_is_pointer_stable;
    out->eess_init_committed = &fast_cuda_eess_init_committed;
    out->eess_project_and_score = &fast_cuda_eess_project_and_score;
    out->eess_project_vectors = &fast_cuda_eess_project_vectors;
    out->eess_commit_or_rollback = &fast_cuda_eess_commit_or_rollback;
    out->eess_get_committed_snapshot = &fast_cuda_eess_get_committed_snapshot;
    out->homotopy_continue = &fast_cuda_homotopy_continue;
    out->adapter_reset = &fast_cuda_adapter_reset;
    out->adapter_update_secant = &fast_cuda_adapter_update_secant;
    out->adapter_propose_and_certify = &fast_cuda_adapter_propose_and_certify;
    out->epoch_run = &fast_cuda_epoch_run;
    return MOSAIC_OK;
}

namespace mosaic_ode::gpu {
mosaic_status traj_workspace_create_impl(
    std::size_t max_dim_rodas5p,
    std::size_t max_dim_erk2d,
    std::size_t max_outputs,
    mosaic_work_counters *work,
    void **out_handle) noexcept;
void traj_workspace_destroy_impl(void *handle, mosaic_work_counters *work) noexcept;
std::uint64_t traj_workspace_arena_fp_impl(void *handle) noexcept;
int traj_workspace_is_stable_impl(void *handle) noexcept;
mosaic_status traj_rodas5p_brusselator_impl(
    void *handle,
    const mosaic_traj_rodas5p_config *cfg,
    const double *y0_in,
    const double *t_sched_in,
    double *traj_out,
    mosaic_traj_stats *stats_out,
    mosaic_work_counters *work) noexcept;
mosaic_status traj_erk2d_impl(
    void *handle,
    const mosaic_traj_erk2d_config *cfg,
    const double *y0_in,
    const double *t_sched_in,
    double *traj_out,
    mosaic_traj_stats *stats_out,
    mosaic_work_counters *work) noexcept;
mosaic_status traj_copy_audit_steps_impl(
    void *handle,
    uint64_t *out_total_steps,
    uint64_t *out_copied_steps,
    size_t *out_dim,
    mosaic_traj_step_meta *meta_out,
    double *y0_out,
    double *y1_out,
    uint64_t max_steps) noexcept;
mosaic_status traj_set_handoff_state_impl(
    void *handle,
    const mosaic_traj_handoff_state *state) noexcept;
mosaic_status traj_get_step_fingerprint_impl(
    void *handle,
    char out_hex65[65],
    uint64_t *out_fp_steps) noexcept;
mosaic_status jfnk_workspace_create_impl(
    std::size_t max_dim,
    std::size_t max_krylov,
    std::size_t max_rank,
    mosaic_work_counters *work,
    void **out_handle) noexcept;
void jfnk_workspace_destroy_impl(
    void *handle,
    mosaic_work_counters *work) noexcept;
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
    mosaic_work_counters *work) noexcept;
}  // namespace mosaic_ode::gpu

namespace {

uint32_t fast_cuda_traj_library_abi_version(void) {
    return MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION;
}

mosaic_status fast_cuda_traj_workspace_create(
    size_t max_dim_rodas5p,
    size_t max_dim_erk2d,
    size_t max_outputs,
    mosaic_work_counters *work,
    void **out_handle) {
    return mosaic_ode::gpu::traj_workspace_create_impl(
        max_dim_rodas5p, max_dim_erk2d, max_outputs, work, out_handle);
}

void fast_cuda_traj_workspace_destroy(void *handle, mosaic_work_counters *work) {
    mosaic_ode::gpu::traj_workspace_destroy_impl(handle, work);
}

uint64_t fast_cuda_traj_arena_fingerprint(void *handle) {
    return mosaic_ode::gpu::traj_workspace_arena_fp_impl(handle);
}

int fast_cuda_traj_is_pointer_stable(void *handle) {
    return mosaic_ode::gpu::traj_workspace_is_stable_impl(handle);
}

mosaic_status fast_cuda_traj_rodas5p_brusselator(
    void *handle,
    const mosaic_traj_rodas5p_config *cfg,
    const double *y0_in,
    const double *t_schedule_in,
    double *traj_out,
    mosaic_traj_stats *stats_out,
    mosaic_work_counters *work) {
    return mosaic_ode::gpu::traj_rodas5p_brusselator_impl(
        handle, cfg, y0_in, t_schedule_in, traj_out, stats_out, work);
}

mosaic_status fast_cuda_traj_erk2d(
    void *handle,
    const mosaic_traj_erk2d_config *cfg,
    const double *y0_in,
    const double *t_schedule_in,
    double *traj_out,
    mosaic_traj_stats *stats_out,
    mosaic_work_counters *work) {
    return mosaic_ode::gpu::traj_erk2d_impl(
        handle, cfg, y0_in, t_schedule_in, traj_out, stats_out, work);
}

mosaic_status fast_cuda_jfnk_workspace_create(
    size_t max_dim,
    size_t max_krylov,
    size_t max_rank,
    mosaic_work_counters *work,
    void **out_handle) {
    return mosaic_ode::gpu::jfnk_workspace_create_impl(
        max_dim, max_krylov, max_rank, work, out_handle);
}

void fast_cuda_jfnk_workspace_destroy(void *handle, mosaic_work_counters *work) {
    mosaic_ode::gpu::jfnk_workspace_destroy_impl(handle, work);
}

mosaic_status fast_cuda_jfnk_bdf_solve_host(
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
    mosaic_work_counters *work) {
    return mosaic_ode::gpu::jfnk_bdf_solve_host_impl(
        handle, cfg, psi_in, y_init_in, d0_in, secant_s_in_opt, secant_y_in_opt,
        y_out, f_out_opt, stats_out, work);
}

mosaic_status fast_cuda_traj_copy_audit_steps(
    void *handle,
    uint64_t *out_total_steps,
    uint64_t *out_copied_steps,
    size_t *out_dim,
    mosaic_traj_step_meta *meta_out,
    double *y0_out,
    double *y1_out,
    uint64_t max_steps) {
    return mosaic_ode::gpu::traj_copy_audit_steps_impl(
        handle, out_total_steps, out_copied_steps, out_dim, meta_out, y0_out, y1_out, max_steps);
}

mosaic_status fast_cuda_traj_set_handoff_state(
    void *handle,
    const mosaic_traj_handoff_state *state) {
    return mosaic_ode::gpu::traj_set_handoff_state_impl(handle, state);
}

mosaic_status fast_cuda_traj_get_step_fingerprint(
    void *handle,
    char out_hex65[65],
    uint64_t *out_fp_steps) {
    return mosaic_ode::gpu::traj_get_step_fingerprint_impl(handle, out_hex65, out_fp_steps);
}

}  // namespace

extern "C" MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_traj_api_v1(
    mosaic_fast_cuda_traj_api_v1 *out) {
    if (out == nullptr ||
        out->abi_version != MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION ||
        out->struct_size < sizeof(mosaic_fast_cuda_traj_api_v1)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    *out = mosaic_fast_cuda_traj_api_v1{};
    out->abi_version = MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION;
    out->struct_size = static_cast<uint32_t>(sizeof(mosaic_fast_cuda_traj_api_v1));
    out->library_abi_version = &fast_cuda_traj_library_abi_version;
    out->workspace_create = &fast_cuda_traj_workspace_create;
    out->workspace_destroy = &fast_cuda_traj_workspace_destroy;
    out->workspace_arena_fingerprint = &fast_cuda_traj_arena_fingerprint;
    out->workspace_is_pointer_stable = &fast_cuda_traj_is_pointer_stable;
    out->rodas5p_brusselator_trajectory_host = &fast_cuda_traj_rodas5p_brusselator;
    out->erk2d_trajectory_host = &fast_cuda_traj_erk2d;
    out->jfnk_workspace_create = &fast_cuda_jfnk_workspace_create;
    out->jfnk_workspace_destroy = &fast_cuda_jfnk_workspace_destroy;
    out->jfnk_bdf_solve_host = &fast_cuda_jfnk_bdf_solve_host;
    out->copy_audit_steps_host = &fast_cuda_traj_copy_audit_steps;
    out->set_handoff_state_host = &fast_cuda_traj_set_handoff_state;
    out->get_step_fingerprint_host = &fast_cuda_traj_get_step_fingerprint;
    return MOSAIC_OK;
}
