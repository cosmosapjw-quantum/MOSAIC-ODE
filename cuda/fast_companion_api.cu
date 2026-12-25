#include "mosaic_ode/nd_shadow_probe.hpp"
#include "mosaic_ode/pde_cuda_kernels.hpp"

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
