#pragma once
#include "mosaic_ode/work_model.hpp"
#include "mosaic_ode/libtorch_runtime.hpp"
#include <array>
#include "mosaic_ode/poly_backbone.hpp"
#include <span>

namespace mosaic_ode {
struct TimeRange {
    double lower_ns, upper_ns;
};
enum class Dispatch { Cpu, Shadow, Device };
struct ProbeInput {
    double a, b, c, d;  // caller-provided row-major Jacobian of a two-state system
    double window;
};
enum class Regime : int { Invalid, Nonstiff, Stiff, Oscillatory };

class CoworkScheduler {
public:
    static Dispatch decide(const mosaic_capabilities_result_v2 &caps, size_t dim,
                           RhsCostSpec cost, TimeRange cpu, TimeRange gpu, double setup_ns);
    static TimeRange cpu_interval(const mosaic_work_counters &work, size_t n, RhsCostSpec cost,
                                  TimeRange ns_per_ir);
    mosaic_route_id select(mosaic_route_id current, Regime hint, unsigned long long window,
                           const mosaic_capabilities_result_v2 &caps,
                           TimeRange current_cost, TimeRange alternative);
private:
    unsigned long long last_switch_{};
};

// One producer, one CPU poller, two slots. Never wait in submit/poll.
class ShadowProbe {
public:
    explicit ShadowProbe(gpu::DeviceArena &arena);
    ~ShadowProbe();
    ShadowProbe(const ShadowProbe &) = delete;
    ShadowProbe &operator=(const ShadowProbe &) = delete;
    bool submit(const mosaic_capabilities_result_v2 &, const ProbeInput &, uint64_t generation,
                uint64_t &remaining_attempts, mosaic_work_counters &);
    std::optional<Regime> poll(uint64_t generation, mosaic_work_counters &);
    void finish(mosaic_work_counters &);
private:
    struct Impl;
    std::unique_ptr<Impl> data_;
};

// Per-request prediction bands (ns per fixed output interval). The caller
// supplies calibrated estimates, including any unamortized setup overhead.
struct Crossover {
    RhsCostSpec rhs;
    TimeRange explicit_ns, implicit_ns, probe_ns;
    double setup_ns;
};
struct HybridResult {
    mosaic_status status{MOSAIC_OK};
    mosaic_work_counters work{};
    std::size_t outputs{};
    unsigned transitions{};
    mosaic_route_id last_route{MOSAIC_ROUTE_DOPRI5_RHS};
};
HybridResult solve_windows(const mosaic_system_vtable_v2 &, void *ctx,
    const mosaic_solver_options_v2 &, const AdaptiveStepConfig &, const Crossover &,
    std::span<const double> times, std::span<double> trajectory);
}
