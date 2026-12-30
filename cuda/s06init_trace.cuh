#pragma once

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

// Constructor and launch host time attribution for dedicated diagnostic runs.
// No CUDA calls, events, extra synchronization or changes to the public ABI.
namespace mosaic_ode::gpu::s06 {

#if defined(MOSAIC_S06_LEAN_INIT) && MOSAIC_S06_LEAN_INIT
inline constexpr bool lean_init = true;
#else
inline constexpr bool lean_init = false;
#endif

// If every admissible block count fits the selected CTA dispatch, global
// coefficient arrays cannot be reached, even when reusing a larger workspace.
constexpr bool needs_global_pcr(std::size_t count, std::size_t static_max,
                                std::size_t dynamic_max, std::size_t dynamic_bytes,
                                std::size_t row_bytes) noexcept {
    return count > static_max &&
           (count > dynamic_max || !row_bytes || count > dynamic_bytes / row_bytes);
}

#if defined(MOSAIC_S06_PROFILE_INIT) && MOSAIC_S06_PROFILE_INIT
class PhaseTrace {
    using Clock = std::chrono::steady_clock;
    const char *path_ = std::getenv("MOSAIC_S06_INIT_TRACE");
    Clock::time_point last_ = path_ && *path_ ? Clock::now() : Clock::time_point{};
    const char *name_[12]{};
    long long ns_[12]{};
    unsigned n_ = 0;

public:
    void lap(const char *name) noexcept {
        if (!path_ || !*path_ || n_ == 12) return;
        const auto now = Clock::now();
        name_[n_] = name;
        ns_[n_++] = std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_).count();
        last_ = now;
    }

    void emit(const char *event, bool global_r = false, bool erk = false) const noexcept {
        if (!path_ || !*path_) return;
        // Single writer per run. A missing trace must be treated as unavailable.
        auto *out = std::fopen(path_, "a");
        if (!out) return;
        std::fprintf(out, "{\"event\":\"%s\",\"unit\":\"ns\",\"lean\":%d", event, int(lean_init));
        if (event[0] == 'i') {
            std::fprintf(out, ",\"global_r\":%d,\"erk_workspace\":%d", int(global_r), int(erk));
        }
        for (unsigned i = 0; i < n_; ++i) {
            std::fprintf(out, ",\"%s\":%lld", name_[i], ns_[i]);
        }
        std::fputs("}\n", out);
        std::fclose(out);
    }
};
#else
struct PhaseTrace {
    void lap(const char *) const noexcept {}
    void emit(const char *, bool = false, bool = false) const noexcept {}
};
#endif

}  // namespace mosaic_ode::gpu::s06
