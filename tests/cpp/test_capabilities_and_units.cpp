#include <cstring>
#include "mosaic_ode/capabilities.hpp"
#include "mosaic_ode/c_api.h"
#include "mosaic_ode/telemetry.hpp"
#include "weaveode/c_api.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>

#define MOSAIC_CHECK(cond)                                                               \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "MOSAIC_CHECK failed at " << __FILE__ << ":" << __LINE__        \
                      << " -> " #cond "\n";                                              \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

namespace {

#if !defined(__SANITIZE_ADDRESS__)
std::atomic<std::uint64_t> g_new_calls{0};
#endif

struct SpyCounts {
    std::uint64_t rhs{0};
    std::uint64_t jac_dense{0};
    std::uint64_t jac_banded{0};
    std::uint64_t jvp{0};
    std::uint64_t time_deriv{0};
    bool fail_rhs{false};
};

mosaic_status spy_rhs(void *ctx, double, const double *y, std::size_t n, double *out) {
    auto *s = static_cast<SpyCounts *>(ctx);
    if (s != nullptr) {
        s->rhs += 1;
        if (s->fail_rhs) return MOSAIC_CALLBACK_FAILURE;
    }
    for (std::size_t i = 0; i < n; ++i) out[i] = -2.0 * y[i];
    return MOSAIC_OK;
}

mosaic_status spy_jac_dense(void *ctx, double, const double *, std::size_t n, double *jac) {
    auto *s = static_cast<SpyCounts *>(ctx);
    if (s != nullptr) s->jac_dense += 1;
    for (std::size_t i = 0; i < n * n; ++i) jac[i] = 0.0;
    for (std::size_t i = 0; i < n; ++i) jac[i * n + i] = -2.0;
    return MOSAIC_OK;
}

mosaic_status spy_jac_banded(
    void *ctx, double, const double *, std::size_t n, std::size_t ml, std::size_t mu, double *b) {
    auto *s = static_cast<SpyCounts *>(ctx);
    if (s != nullptr) s->jac_banded += 1;
    const std::size_t rows = ml + mu + 1;
    for (std::size_t i = 0; i < rows * n; ++i) b[i] = 0.0;
    for (std::size_t i = 0; i < n; ++i) b[mu * n + i] = -2.0;
    return MOSAIC_OK;
}

mosaic_status spy_jvp(
    void *ctx, double, const double *, const double *v, std::size_t n, double *out) {
    auto *s = static_cast<SpyCounts *>(ctx);
    if (s != nullptr) s->jvp += 1;
    for (std::size_t i = 0; i < n; ++i) out[i] = -2.0 * v[i];
    return MOSAIC_OK;
}

mosaic_status spy_time_deriv(void *ctx, double, const double *, std::size_t n, double *out) {
    auto *s = static_cast<SpyCounts *>(ctx);
    if (s != nullptr) s->time_deriv += 1;
    for (std::size_t i = 0; i < n; ++i) out[i] = 0.0;
    return MOSAIC_OK;
}

weaveode_status legacy_v1_rhs(void *, double, const double *y, std::size_t n, double *out) {
    for (std::size_t i = 0; i < n; ++i) out[i] = 3.0 * y[i];
    return WEAVEODE_OK;
}

mosaic_system_vtable_v2 make_full_system(std::size_t dim) {
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = dim;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1u;
    sys.rhs = spy_rhs;
    sys.jacobian_dense = spy_jac_dense;
    sys.jacobian_banded = spy_jac_banded;
    sys.jvp = spy_jvp;
    sys.time_derivative = spy_time_deriv;
    return sys;
}

bool near(double a, double b, double tol = 1e-14) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
}

}  // namespace

#if !defined(__SANITIZE_ADDRESS__)
void *operator new(std::size_t size) {
    g_new_calls.fetch_add(1u, std::memory_order_relaxed);
    if (void *ptr = std::malloc(size == 0 ? 1 : size)) {
        return ptr;
    }
    throw std::bad_alloc();
}
void operator delete(void *ptr) noexcept { std::free(ptr); }
void operator delete(void *ptr, std::size_t) noexcept { std::free(ptr); }
#endif

int main() {
    // --- N01-A1: Zero-callback, zero-heap-allocation Capabilities query (always active in Release) ---
    {
        SpyCounts spy{};
        mosaic_solver_options_v2 opts{};
        mosaic_default_solver_options_v2(&opts);
        auto sys = make_full_system(8);

#if !defined(__SANITIZE_ADDRESS__)
        const auto allocs_before = g_new_calls.load(std::memory_order_relaxed);
#endif
        const auto cap_default = mosaic_ode::PolySolverSession::query_capabilities(sys, opts);
        MOSAIC_CHECK(cap_default.status == MOSAIC_OK);
        MOSAIC_CHECK(cap_default.primary_route == MOSAIC_ROUTE_DOPRI5_RHS);
        MOSAIC_CHECK(cap_default.shadow_probe_eligible == 0u);

        // Stiff under FORBIDDEN must refuse before any callback.
        opts.regime = MOSAIC_REGIME_STIFF;
        const auto cap_forbid = mosaic_ode::PolySolverSession::query_capabilities(sys, opts);
        MOSAIC_CHECK(cap_forbid.status == MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(cap_forbid.refusal == MOSAIC_REFUSAL_STIFF_REQUIRES_DERIVATIVE_PERMISSION);

        // Non-autonomous stiff PROVIDED_ONLY missing df/dt falls back to BDF (no RODAS5P).
        sys.is_autonomous = 0u;
        sys.time_derivative = nullptr;
        opts.derivative_policy = MOSAIC_DERIV_PROVIDED_ONLY;
        const auto cap_no_dfdt = mosaic_ode::PolySolverSession::query_capabilities(sys, opts);
        MOSAIC_CHECK(cap_no_dfdt.status == MOSAIC_OK);
        MOSAIC_CHECK((cap_no_dfdt.eligible_route_mask &
                      mosaic_ode::route_bit(MOSAIC_ROUTE_RODAS5P_DENSE)) == 0u);
        MOSAIC_CHECK(cap_no_dfdt.primary_route == MOSAIC_ROUTE_BDF_VARIABLE_ORDER);

        // Dense dim > cap with no banded/sparse/MF refused cleanly.
        sys.dimension = 128;
        sys.is_autonomous = 1u;
        sys.jvp = nullptr;
        sys.jacobian_banded = nullptr;
        const auto cap_over_dense = mosaic_ode::PolySolverSession::query_capabilities(sys, opts);
        MOSAIC_CHECK(cap_over_dense.status == MOSAIC_UNSUPPORTED_CAPABILITY);
        MOSAIC_CHECK(cap_over_dense.refusal == MOSAIC_REFUSAL_DENSE_DIMENSION_LIMIT);

        // DAE refused without research opt-in; regular mass matrix refused without experimental opt-in.
        sys.dimension = 4;
        sys.system_scope = MOSAIC_SYSTEM_DAE;
        const auto cap_dae = mosaic_ode::PolySolverSession::query_capabilities(sys, opts);
        MOSAIC_CHECK(cap_dae.status == MOSAIC_UNSUPPORTED_CAPABILITY);
        MOSAIC_CHECK(cap_dae.refusal == MOSAIC_REFUSAL_DAE_RESEARCH_ONLY);

        sys.system_scope = MOSAIC_SYSTEM_REGULAR_MASS_MATRIX;
        const auto cap_mass = mosaic_ode::PolySolverSession::query_capabilities(sys, opts);
        MOSAIC_CHECK(cap_mass.status == MOSAIC_UNSUPPORTED_CAPABILITY);
        MOSAIC_CHECK(cap_mass.refusal == MOSAIC_REFUSAL_MASS_EXPERIMENTAL_NOT_ENABLED);

        // C9 FFI defense: out-of-range enum values across C ABI must be rejected.
        std::memset(&sys.system_scope, 0xff, sizeof(sys.system_scope));
        const auto cap_bad_enum = mosaic_ode::PolySolverSession::query_capabilities(sys, opts);
        MOSAIC_CHECK(cap_bad_enum.status == MOSAIC_INVALID_ARGUMENT);
        MOSAIC_CHECK(cap_bad_enum.refusal == MOSAIC_REFUSAL_ABI_MISMATCH);

        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        auto malformed = opts;
        std::memset(&malformed.regime, 0xff, sizeof(malformed.regime));
        MOSAIC_CHECK(mosaic_ode::PolySolverSession::query_capabilities(sys, malformed).status ==
                     MOSAIC_INVALID_ARGUMENT);
        malformed = opts;
        std::memset(&malformed.derivative_policy, 0xff, sizeof(malformed.derivative_policy));
        MOSAIC_CHECK(mosaic_ode::PolySolverSession::query_capabilities(sys, malformed).status ==
                     MOSAIC_INVALID_ARGUMENT);

        // Moving WRMS guard also executes with 0 heap allocations.
        const double y0[2] = {0.0, 1.0};
        const double y1[2] = {2.0, 1.0};
        const double dy[2] = {0.5, 0.0};
        const double eh[2] = {1.2, 0.0};
        const double de[2] = {0.2, 0.0};
        const double atol[2] = {0.0, 1e-9};
        mosaic_wrms_guard_result_v2 guard{};
        MOSAIC_CHECK(mosaic_wrms_guard_v2(y0, y1, dy, eh, de, 2, atol, 1.0, &guard) == MOSAIC_OK);
        MOSAIC_CHECK(guard.verdict == MOSAIC_GUARD_CERTIFIED_ACCEPT);

#if !defined(__SANITIZE_ADDRESS__)
        const auto allocs_after = g_new_calls.load(std::memory_order_relaxed);
        MOSAIC_CHECK(allocs_after == allocs_before);
#endif
        MOSAIC_CHECK(spy.rhs == 0 && spy.jac_dense == 0 && spy.jac_banded == 0 &&
                     spy.jvp == 0 && spy.time_deriv == 0);
    }

    // --- N01-A2: Unauthorized derivative blocking (0 callback entries) ---
    {
        SpyCounts spy{};
        auto sys = make_full_system(2);
        mosaic_work_counters counters{};
        mosaic_work_counters_reset(&counters);

        double y[2] = {1.0, 2.0};
        double v[2] = {0.5, -0.5};
        double f[2] = {0.0, 0.0};
        double y_scr[2] = {0.0, 0.0};
        double f_scr[2] = {0.0, 0.0};
        double jac[4] = {0.0, 0.0, 0.0, 0.0};

        mosaic_ode::GuardedSystemInvoker forbid_inv(
            &sys, &spy, MOSAIC_DERIV_FORBIDDEN, MOSAIC_DERIV_MODE_NONE, &counters);
        MOSAIC_CHECK(forbid_inv.eval_rhs(0.0, y, f) == MOSAIC_OK);
        MOSAIC_CHECK(forbid_inv.eval_jacobian_dense(0.0, y, jac) == MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(forbid_inv.eval_jacobian_banded(0.0, y, jac) == MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(forbid_inv.eval_jvp(0.0, y, v, f_scr) == MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(forbid_inv.eval_time_derivative(0.0, y, f_scr) == MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(forbid_inv.eval_fd_jacobian_dense(0.0, y, f, y_scr, f_scr, jac) ==
                     MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(spy.rhs == 1 && spy.jac_dense == 0 && spy.jac_banded == 0 &&
                     spy.jvp == 0 && spy.time_deriv == 0);

        mosaic_ode::GuardedSystemInvoker prov_inv(
            &sys, &spy, MOSAIC_DERIV_PROVIDED_ONLY, MOSAIC_DERIV_MODE_EXPLICIT_J, &counters);
        MOSAIC_CHECK(prov_inv.eval_fd_jacobian_dense(0.0, y, f, y_scr, f_scr, jac) ==
                     MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(spy.rhs == 1 && counters.fd_rhs_evals == 0);
        MOSAIC_CHECK(prov_inv.eval_jacobian_dense(0.0, y, jac) == MOSAIC_OK);
        MOSAIC_CHECK(spy.jac_dense == 1 && counters.jacobian_evals == 1);

        mosaic_work_counters fo_counters{};
        mosaic_work_counters_reset(&fo_counters);
        mosaic_ode::GuardedSystemInvoker fo_inv(
            &sys, &spy, MOSAIC_DERIV_ALLOW_FD, MOSAIC_DERIV_MODE_FUNCTION_ONLY, &fo_counters);
        MOSAIC_CHECK(fo_inv.eval_rhs(0.0, y, f) == MOSAIC_OK);
        MOSAIC_CHECK(fo_inv.eval_jacobian_dense(0.0, y, jac) == MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(fo_inv.eval_jvp(0.0, y, v, f_scr) == MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(fo_inv.eval_fd_jacobian_dense(0.0, y, f, y_scr, f_scr, jac) ==
                     MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(mosaic_audit_derivative_mode_telemetry_v2(
                         MOSAIC_DERIV_MODE_FUNCTION_ONLY, &fo_counters) == MOSAIC_OK);
        fo_counters.jvp_evals = 1;
        MOSAIC_CHECK(mosaic_audit_derivative_mode_telemetry_v2(
                         MOSAIC_DERIV_MODE_FUNCTION_ONLY, &fo_counters) ==
                     MOSAIC_PERMISSION_DENIED);

        mosaic_work_counters fd_counters{};
        mosaic_work_counters_reset(&fd_counters);
        mosaic_ode::GuardedSystemInvoker fd_inv(
            &sys, &spy, MOSAIC_DERIV_ALLOW_FD, MOSAIC_DERIV_MODE_FD_J, &fd_counters);
        MOSAIC_CHECK(fd_inv.eval_fd_jacobian_dense(0.0, y, f, y_scr, f_scr, jac) == MOSAIC_OK);
        MOSAIC_CHECK(fd_counters.fd_rhs_evals == 2 && fd_counters.rhs_evals == 2 &&
                     fd_counters.jacobian_evals == 1);
        MOSAIC_CHECK(near(jac[0], -2.0, 1e-6) && near(jac[3], -2.0, 1e-6));
    }

    // --- N01-A3: K/U stage transforms, double-h counterexample, signs, defect ledger ---
    {
        const double gamma[4] = {2.0, 0.0, -1.0, 4.0};
        const double u_stages[4] = {1.0, -0.5, 3.5, 3.25};
        double k_out[4] = {0.0, 0.0, 0.0, 0.0};
        MOSAIC_CHECK(mosaic_transform_to_k_stages_v2(
                         MOSAIC_STAGE_LOWER_TRI_GAMMA_INV, u_stages, 2, 2, 0.25, gamma, k_out) ==
                     MOSAIC_OK);
        MOSAIC_CHECK(near(k_out[0], 0.5) && near(k_out[1], -0.25) &&
                     near(k_out[2], 1.0) && near(k_out[3], 0.75));

        const double y_base[2] = {10.0, -4.0};
        const double c_k[2] = {0.25, 0.75};
        const double c_u[2] = {7.0 / 32.0, 3.0 / 16.0};
        double y1_from_k[2] = {0.0, 0.0};
        double y1_from_u[2] = {0.0, 0.0};
        MOSAIC_CHECK(mosaic_assemble_k_readout_v2(y_base, k_out, c_k, 2, 2, 1, y1_from_k) ==
                     MOSAIC_OK);
        MOSAIC_CHECK(mosaic_assemble_k_readout_v2(y_base, u_stages, c_u, 2, 2, 1, y1_from_u) ==
                     MOSAIC_OK);
        MOSAIC_CHECK(near(y1_from_k[0], y1_from_u[0]) && near(y1_from_k[1], y1_from_u[1]));

        // CE-06: double-h contamination detection.
        double k_wrong_double_h[4] = {0.0, 0.0, 0.0, 0.0};
        MOSAIC_CHECK(mosaic_transform_to_k_stages_v2(
                         MOSAIC_STAGE_SLOPE_SCALE_H, k_out, 2, 2, 0.25, nullptr,
                         k_wrong_double_h) == MOSAIC_OK);
        double y1_wrong[2] = {0.0, 0.0};
        MOSAIC_CHECK(mosaic_assemble_k_readout_v2(y_base, k_wrong_double_h, c_k, 2, 2, 1, y1_wrong) ==
                     MOSAIC_OK);
        MOSAIC_CHECK(std::abs(y1_wrong[0] - y1_from_k[0]) > 0.5);

        const double bad_gamma[4] = {2.0, 0.1, -1.0, 4.0};
        MOSAIC_CHECK(mosaic_transform_to_k_stages_v2(
                         MOSAIC_STAGE_LOWER_TRI_GAMMA_INV, u_stages, 2, 2, 0.25, bad_gamma,
                         k_out) == MOSAIC_INVALID_ARGUMENT);
        MOSAIC_CHECK(mosaic_transform_to_k_stages_v2(
                         MOSAIC_STAGE_SLOPE_SCALE_H, u_stages, 2, 2, 0.0, nullptr, k_out) ==
                     MOSAIC_INVALID_ARGUMENT);

        const double r_alg[2] = {1.5, -2.5};
        double r_phys[2] = {0.0, 0.0};
        MOSAIC_CHECK(mosaic_convert_residual_sign_v2(
                         MOSAIC_RESIDUAL_ALGEBRAIC_LHS_MINUS_RHS,
                         MOSAIC_RESIDUAL_PHYSICAL_RHS_MINUS_LHS, r_alg, 2, r_phys) == MOSAIC_OK);
        MOSAIC_CHECK(near(r_phys[0], -1.5) && near(r_phys[1], 2.5));
        MOSAIC_CHECK(mosaic_convert_residual_sign_v2(
                         MOSAIC_RESIDUAL_PROJECTED_SUBSPACE,
                         MOSAIC_RESIDUAL_PHYSICAL_RHS_MINUS_LHS, r_alg, 2, r_phys) ==
                     MOSAIC_INVALID_ARGUMENT);
        MOSAIC_CHECK(mosaic_residual_can_certify_acceptance_v2(
                         MOSAIC_RESIDUAL_PROJECTED_SUBSPACE) == 0);

#if !defined(__SANITIZE_ADDRESS__)
        const auto allocs_before = g_new_calls.load(std::memory_order_relaxed);
#endif
        mosaic_ode::UniqueDefectLedger<16> ledger{};
        MOSAIC_CHECK(ledger.register_defect({1, 0, 1}) == MOSAIC_OK);
        MOSAIC_CHECK(ledger.register_defect({1, 1, 1}) == MOSAIC_OK);
        MOSAIC_CHECK(ledger.register_defect({1, 0, 1}) == MOSAIC_INVALID_ARGUMENT);
#if !defined(__SANITIZE_ADDRESS__)
        MOSAIC_CHECK(g_new_calls.load(std::memory_order_relaxed) == allocs_before);
#endif
    }

    // --- N01-A4: Work conservation on rejected/failed attempts & weaveode v1 bridge ---
    {
        mosaic_work_counters total{};
        mosaic_work_counters_reset(&total);
        {
            mosaic_ode::AttemptWorkTransaction tx(&total);
            tx.local().rhs_evals = 7;
            tx.local().cuda_kernel_launches = 3;
            tx.abort_rejected();
        }
        MOSAIC_CHECK(total.rhs_evals == 7 && total.cuda_kernel_launches == 3 &&
                     total.rejected_steps == 1 && total.accepted_steps == 0);
        {
            mosaic_ode::AttemptWorkTransaction tx(&total);
            tx.local().rhs_evals = 4;
            tx.local().jvp_evals = 2;
            tx.abort_shadow_discarded();
        }
        MOSAIC_CHECK(total.rhs_evals == 11 && total.jvp_evals == 2 &&
                     total.shadow_probes_discarded == 1);

        SpyCounts failing_spy{};
        failing_spy.fail_rhs = true;
        auto sys = make_full_system(2);
        mosaic_ode::GuardedSystemInvoker inv(
            &sys, &failing_spy, MOSAIC_DERIV_FORBIDDEN, MOSAIC_DERIV_MODE_NONE, &total);
        double y[2] = {1.0, 2.0};
        double out[2] = {0.0, 0.0};
        MOSAIC_CHECK(inv.eval_rhs(0.0, y, out) == MOSAIC_CALLBACK_FAILURE);
        MOSAIC_CHECK(total.rhs_evals == 12 && failing_spy.rhs == 1);

        weaveode_system_vtable v1{WEAVEODE_ABI_VERSION, legacy_v1_rhs, nullptr};
        mosaic_ode::WeaveodeV1BridgeContext bridge_ctx{&v1, nullptr};
        auto bridged_v2 = mosaic_ode::bridge_from_weaveode_v1(2, true);
        mosaic_ode::GuardedSystemInvoker v1_inv(
            &bridged_v2, &bridge_ctx, MOSAIC_DERIV_FORBIDDEN, MOSAIC_DERIV_MODE_NONE, &total);
        MOSAIC_CHECK(v1_inv.eval_rhs(0.0, y, out) == MOSAIC_OK);
        MOSAIC_CHECK(near(out[0], 3.0) && near(out[1], 6.0));
        MOSAIC_CHECK(total.rhs_evals == 13);
    }

    std::cout << "test_capabilities_and_units: ALL PASSED (0 heap allocs, 0 unauthorized callbacks)\n";
    return 0;
}
