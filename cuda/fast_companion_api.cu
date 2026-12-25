#include "mosaic_ode/nd_shadow_probe.hpp"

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
