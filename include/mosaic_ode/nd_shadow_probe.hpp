#pragma once

#include "mosaic_ode/companion_loader.hpp"

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace mosaic_ode::gpu {

struct alignas(8) NdProbeOutput {
    double nonnorm_res;
    int regime;
    int reserved;
};

static_assert(sizeof(NdProbeOutput) == MOSAIC_ND_SHADOW_PROBE_OUTPUT_BYTES,
              "NdProbeOutput ABI size mismatch");

struct NdProbeResult {
    Regime regime{Regime::Invalid};
    double nonnorm_res{0.0};
};

// Arbitrary-dimension (1..65536) matrix-free Rayleigh-quotient shadow probe.
// Double-buffered pinned host + device slots with non-timing CUDA event guards.
// Zero LibTorch / DeviceArena dependency; accepts an optional external stream.
class NdShadowProbe {
public:
    explicit NdShadowProbe(
        std::size_t max_dim = MOSAIC_ND_SHADOW_PROBE_MAX_DIM,
        cudaStream_t external_stream = nullptr);
    ~NdShadowProbe();

    NdShadowProbe(const NdShadowProbe &) = delete;
    NdShadowProbe &operator=(const NdShadowProbe &) = delete;

    [[nodiscard]] std::size_t max_dim() const noexcept;
    [[nodiscard]] cudaStream_t stream() const noexcept;
    [[nodiscard]] bool has_free_slot() const noexcept;

    mosaic_status submit_jvp_sample(
        const mosaic_capabilities_result_v2 &caps,
        std::size_t dim,
        const double *v1,
        const double *w1,
        const double *v2,
        const double *w2,
        double window,
        uint64_t generation,
        uint64_t &remaining_attempts,
        mosaic_work_counters &work,
        bool &out_submitted) noexcept;

    mosaic_status poll(
        uint64_t generation,
        mosaic_work_counters &work,
        std::optional<NdProbeResult> &out_result) noexcept;

    mosaic_status finish(mosaic_work_counters &work) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mosaic_ode::gpu
