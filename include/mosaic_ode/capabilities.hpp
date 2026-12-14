#ifndef MOSAIC_ODE_CAPABILITIES_HPP
#define MOSAIC_ODE_CAPABILITIES_HPP

#include "mosaic_ode/c_api.h"
#include "mosaic_ode/telemetry.hpp"
#include "weaveode/c_api.h"

#include <cstddef>
#include <cstdint>

namespace mosaic_ode {

[[nodiscard]] inline constexpr std::uint32_t route_bit(mosaic_route_id route) noexcept {
    return std::uint32_t{1u} << static_cast<std::uint32_t>(route);
}

class PolySolverSession {
public:
    // Zero-callback, zero-heap-allocation pre-solve capability query (VigilODE contract).
    [[nodiscard]] static mosaic_capabilities_result_v2 query_capabilities(
        const mosaic_system_vtable_v2 &system,
        const mosaic_solver_options_v2 &options) noexcept;
};

// Runtime callback permission gatekeeper enforcing DerivativePolicy and FUNCTION_ONLY
// BEFORE entering any user callback pointer, and conserving all attempted work counters.
class GuardedSystemInvoker {
public:
    GuardedSystemInvoker(
        const mosaic_system_vtable_v2 *system,
        void *ctx,
        mosaic_derivative_policy policy,
        mosaic_derivative_mode active_mode,
        mosaic_work_counters *counters) noexcept
        : system_(system), ctx_(ctx), policy_(policy), active_mode_(active_mode),
          counters_(counters) {}

    [[nodiscard]] mosaic_status eval_rhs(double t, const double *y, double *out) noexcept;

    [[nodiscard]] mosaic_status eval_jacobian_dense(
        double t, const double *y, double *jac_row_major) noexcept;

    [[nodiscard]] mosaic_status eval_jacobian_banded(
        double t, const double *y, double *band_storage) noexcept;

    [[nodiscard]] mosaic_status eval_jvp(
        double t, const double *y, const double *v, double *out) noexcept;

    [[nodiscard]] mosaic_status eval_time_derivative(
        double t, const double *y, double *df_dt_out) noexcept;

    // Finite-difference dense Jacobian using caller-provided scratch buffers (zero heap alloc).
    [[nodiscard]] mosaic_status eval_fd_jacobian_dense(
        double t,
        const double *y,
        const double *f_at_y,
        double *y_scratch,
        double *f_scratch,
        double *jac_row_major) noexcept;

private:
    const mosaic_system_vtable_v2 *system_{nullptr};
    void *ctx_{nullptr};
    mosaic_derivative_policy policy_{MOSAIC_DERIV_FORBIDDEN};
    mosaic_derivative_mode active_mode_{MOSAIC_DERIV_MODE_NONE};
    mosaic_work_counters *counters_{nullptr};
};

// Lossless compatibility bridge wrapping a legacy weaveode v1 system into an RHS-only v2 vtable.
struct WeaveodeV1BridgeContext {
    const weaveode_system_vtable *v1_system{nullptr};
    void *v1_ctx{nullptr};
};

[[nodiscard]] mosaic_system_vtable_v2 bridge_from_weaveode_v1(
    std::size_t dimension,
    bool is_autonomous) noexcept;

}  // namespace mosaic_ode

#endif
