#pragma once

#include "mosaic_ode/c_api.h"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>

namespace mosaic_ode::gpu {

// Strides in elements. Only an arena can allocate a view. Callers keep the
// owning arena alive through all asynchronous reads of these pointers.
struct StridedCandidateView {
    double *state, *residual, *score, *previous, *atol;
    unsigned char *active;
    std::size_t count, dimension, pitch;
};

enum class Lane { Commit, Spec, Learn };

class DeviceArena {
public:
    DeviceArena(std::size_t capacity, std::size_t dimension);
    ~DeviceArena();
    DeviceArena(const DeviceArena &) = delete;
    DeviceArena &operator=(const DeviceArena &) = delete;
    std::optional<StridedCandidateView> view(std::size_t count, std::size_t dim) const noexcept;
    cudaStream_t stream(Lane lane) const;
    // Order all previous producer operations before future consumer operations.
    void handoff(Lane producer, Lane consumer);
    void synchronize(Lane lane, mosaic_work_counters &work);
    bool aliases_tensors(const StridedCandidateView &v) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

enum class Model { Linear, Robertson, VanDerPol, Opaque };
struct Equation {
    Model model;
    double parameter; // linear rate or Van der Pol mu
};

class FusedResidual {
public:
    // Construction and cache operations are outside speculative epochs.
    FusedResidual(Equation eq, const std::filesystem::path &cache, mosaic_work_counters &work);
    ~FusedResidual();
    FusedResidual(const FusedResidual &) = delete;
    FusedResidual &operator=(const FusedResidual &) = delete;
    bool cache_hit() const;
    mosaic_status launch(const StridedCandidateView &v, double h, double rtol,
                         cudaStream_t stream, mosaic_work_counters &work) const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// Failure of optional device preparation or execution must not replace
// the last accepted state. Both operations write only caller-owned scratch.
template<class DeviceAttempt, class CpuAttempt>
mosaic_status device_or_cpu(Equation eq, bool enabled, mosaic_work_counters &work,
                            DeviceAttempt device, CpuAttempt cpu) {
    if (enabled && eq.model != Model::Opaque) {
        try {
            auto status = device();
            if (status != MOSAIC_UNSUPPORTED_CAPABILITY && status != MOSAIC_INTERNAL_ERROR &&
                status != MOSAIC_RESOURCE_EXHAUSTED) return status;
        } catch (const std::runtime_error &) {
            // Runtime/driver, LibTorch allocation, or compiler failure.
        } catch (const std::bad_alloc &) {
        }
    }
    ++work.fallbacks;
    return cpu();
}
} // namespace mosaic_ode::gpu
