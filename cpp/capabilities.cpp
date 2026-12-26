#include "mosaic_ode/capabilities.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

// Read the object representation first. Loading an out-of-range C enum
// as a C++ value before validating it can itself be undefined behavior.
template<class E>
auto enum_bits(const E &field) noexcept {
    // GCC 14's bit_cast can emit a typed load here under UBSan.
    std::make_unsigned_t<std::underlying_type_t<E>> bits{};
    static_assert(sizeof(bits) == sizeof(field));
    std::memcpy(&bits, &field, sizeof(bits));
    return bits;
}

bool all_finite(const double *values, std::size_t count) noexcept {
    if (values == nullptr) {
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            return false;
        }
    }
    return true;
}

mosaic_status map_weaveode_status(weaveode_status st) noexcept {
    switch (st) {
        case WEAVEODE_OK:
            return MOSAIC_OK;
        case WEAVEODE_INVALID_ARGUMENT:
            return MOSAIC_INVALID_ARGUMENT;
        case WEAVEODE_NUMERICAL_FAILURE:
            return MOSAIC_NUMERICAL_FAILURE;
        case WEAVEODE_INTERNAL_ERROR:
        default:
            return MOSAIC_INTERNAL_ERROR;
    }
}

mosaic_status v1_bridged_rhs(
    void *ctx, double t, const double *y, std::size_t dimension, double *out) noexcept {
    auto *bridge = static_cast<mosaic_ode::WeaveodeV1BridgeContext *>(ctx);
    if (bridge == nullptr || bridge->v1_system == nullptr ||
        bridge->v1_system->abi_version != WEAVEODE_ABI_VERSION ||
        bridge->v1_system->rhs == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    return map_weaveode_status(
        bridge->v1_system->rhs(bridge->v1_ctx, t, y, dimension, out));
}

void set_refusal(
    mosaic_capabilities_result_v2 *out,
    mosaic_status status,
    mosaic_refusal_code code,
    const char *reason) noexcept {
    out->status = status;
    out->refusal = code;
    out->primary_route = MOSAIC_ROUTE_DOPRI5_RHS;
    out->eligible_route_mask = 0u;
    out->gpu_cowork_eligible = 0u;
    out->shadow_probe_eligible = 0u;
    out->fd_fallback_active = 0u;
    out->reason = reason;
}

}  // namespace

extern "C" void mosaic_default_solver_options_v2(mosaic_solver_options_v2 *out) {
    if (out == nullptr) {
        return;
    }
    *out = mosaic_solver_options_v2{};
    out->abi_version = MOSAIC_ODE_ABI_VERSION;
    out->regime = MOSAIC_REGIME_UNKNOWN;
    out->derivative_policy = MOSAIC_DERIV_FORBIDDEN;
    out->max_dense_dimension = 64u;
    out->allow_matrix_free = 0u;
    out->replay_safe_callbacks = 0u;
    out->allow_gpu_cowork = 0u;
    out->request_dense_output = 0u;
    out->has_vector_atol = 0u;
    out->allow_window_escalation = 0u;
    out->allow_homotopy_escalation = 0u;
    out->allow_experimental_mass_matrix = 0u;
    out->allow_research_dae = 0u;
}

extern "C" mosaic_status mosaic_query_capabilities_v2(
    const mosaic_system_vtable_v2 *system,
    const mosaic_solver_options_v2 *options,
    mosaic_capabilities_result_v2 *out) {
    if (out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    *out = mosaic_capabilities_result_v2{};
    if (system == nullptr || options == nullptr) {
        set_refusal(out, MOSAIC_INVALID_ARGUMENT, MOSAIC_REFUSAL_ABI_MISMATCH,
                    "null system or options pointer");
        return out->status;
    }
    if (system->abi_version != MOSAIC_ODE_ABI_VERSION ||
        options->abi_version != MOSAIC_ODE_ABI_VERSION) {
        set_refusal(out, MOSAIC_INVALID_ARGUMENT, MOSAIC_REFUSAL_ABI_MISMATCH,
                    "ABI version mismatch (expected MOSAIC_ODE_ABI_VERSION=2)");
        return out->status;
    }
    if (enum_bits(system->system_scope) >
            static_cast<unsigned int>(MOSAIC_SYSTEM_DAE) ||
        enum_bits(options->regime) >
            static_cast<unsigned int>(MOSAIC_REGIME_BRANCH_CRITICAL) ||
        enum_bits(options->derivative_policy) >
            static_cast<unsigned int>(MOSAIC_DERIV_ALLOW_FD)) {
        set_refusal(out, MOSAIC_INVALID_ARGUMENT, MOSAIC_REFUSAL_ABI_MISMATCH,
                    "out-of-range enum value across C ABI boundary");
        return out->status;
    }
    if (system->dimension == 0u) {
        set_refusal(out, MOSAIC_INVALID_ARGUMENT, MOSAIC_REFUSAL_ZERO_DIMENSION,
                    "state dimension must be positive");
        return out->status;
    }
    if (system->rhs == nullptr) {
        set_refusal(out, MOSAIC_INVALID_ARGUMENT, MOSAIC_REFUSAL_MISSING_RHS,
                    "RHS callback is required");
        return out->status;
    }
    if (system->system_scope == MOSAIC_SYSTEM_DAE && options->allow_research_dae == 0u) {
        set_refusal(out, MOSAIC_UNSUPPORTED_CAPABILITY, MOSAIC_REFUSAL_DAE_RESEARCH_ONLY,
                    "DAE systems are research-only and refused in mainline scope");
        return out->status;
    }
    if (system->system_scope == MOSAIC_SYSTEM_REGULAR_MASS_MATRIX &&
        options->allow_experimental_mass_matrix == 0u) {
        set_refusal(out, MOSAIC_UNSUPPORTED_CAPABILITY,
                    MOSAIC_REFUSAL_MASS_EXPERIMENTAL_NOT_ENABLED,
                    "regular mass-matrix systems require explicit experimental opt-in");
        return out->status;
    }
    if (system->has_events != 0u && options->request_dense_output == 0u) {
        set_refusal(out, MOSAIC_UNSUPPORTED_CAPABILITY,
                    MOSAIC_REFUSAL_EVENTS_REQUIRE_DENSE_OUTPUT,
                    "event location requires dense output");
        return out->status;
    }

    const bool identity_mass = (system->system_scope == MOSAIC_SYSTEM_ODE_IDENTITY_MASS);
    const std::size_t dense_cap =
        options->max_dense_dimension > 0u ? options->max_dense_dimension : 64u;
    const bool within_dense_cap = (system->dimension <= dense_cap);

    std::uint32_t mask = 0u;
    bool has_explicit_family = false;
    bool has_oscillatory_family = false;
    bool has_implicit_family = false;
    bool fd_active = false;

    if (identity_mass) {
        mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_DOPRI5_RHS);
        mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_TSIT5_RHS);
        has_explicit_family = true;
        if (system->has_damped_rotation_carrier != 0u) {
            mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_LAWSON_DOPRI5);
            has_oscillatory_family = true;
        }
    }

    // Evaluate stiff / implicit / Rosenbrock eligibility under DerivativePolicy.
    mosaic_refusal_code stiff_blocker = MOSAIC_REFUSAL_NONE;
    mosaic_status stiff_blocker_status = MOSAIC_OK;

    if (options->derivative_policy == MOSAIC_DERIV_FORBIDDEN) {
        stiff_blocker = MOSAIC_REFUSAL_STIFF_REQUIRES_DERIVATIVE_PERMISSION;
        stiff_blocker_status = MOSAIC_PERMISSION_DENIED;
    } else {
        const bool allow_fd = (options->derivative_policy == MOSAIC_DERIV_ALLOW_FD);
        const bool time_deriv_ok =
            (system->is_autonomous != 0u) || (system->time_derivative != nullptr) || allow_fd;

        const bool separable_ok =
            identity_mass && (system->has_separable_fft_declaration != 0u);
        const bool sparse_ok =
            identity_mass && (system->has_sparse_pattern != 0u) &&
            (system->jvp != nullptr || system->jacobian_dense != nullptr || allow_fd);
        const bool banded_ok =
            (system->has_banded_structure != 0u) &&
            ((system->jacobian_banded != nullptr) || allow_fd);
        const bool dense_ok =
            within_dense_cap && ((system->jacobian_dense != nullptr) || allow_fd);
        const bool mf_ok =
            identity_mass && (options->allow_matrix_free != 0u) &&
            (system->jvp != nullptr) &&
            !(options->request_dense_output != 0u && options->has_vector_atol != 0u);

        if (separable_ok && time_deriv_ok) {
            mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_RODAS5P_SEPARABLE_FFT);
            has_implicit_family = true;
        }
        if (sparse_ok && time_deriv_ok) {
            mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_RODAS5P_SPARSE_SYM);
            has_implicit_family = true;
        }
        if (banded_ok && time_deriv_ok) {
            mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_RODAS5P_BANDED);
            has_implicit_family = true;
            if (system->jacobian_banded == nullptr && allow_fd) {
                fd_active = true;
            }
        }
        if (dense_ok && time_deriv_ok) {
            mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_RODAS5P_DENSE);
            has_implicit_family = true;
            if (system->jacobian_dense == nullptr && allow_fd) {
                fd_active = true;
            }
        }
        if (mf_ok && time_deriv_ok) {
            mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_RODAS5P_CAUSAL_MF);
            has_implicit_family = true;
        }
        if (dense_ok || banded_ok || sparse_ok || mf_ok) {
            mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_BDF_VARIABLE_ORDER);
            has_implicit_family = true;
            if (allow_fd && system->jacobian_dense == nullptr &&
                system->jacobian_banded == nullptr && system->jvp == nullptr) {
                fd_active = true;
            }
        }

        if (!has_implicit_family) {
            if (!time_deriv_ok &&
                (system->jacobian_dense != nullptr || system->jacobian_banded != nullptr ||
                 system->jvp != nullptr)) {
                stiff_blocker = MOSAIC_REFUSAL_MISSING_TIME_DERIVATIVE;
                stiff_blocker_status = MOSAIC_PERMISSION_DENIED;
            } else if (system->jvp != nullptr && options->allow_matrix_free == 0u) {
                stiff_blocker = MOSAIC_REFUSAL_MATRIX_FREE_NOT_ENABLED;
                stiff_blocker_status = MOSAIC_UNSUPPORTED_CAPABILITY;
            } else if (system->jvp != nullptr && options->allow_matrix_free != 0u &&
                       options->request_dense_output != 0u && options->has_vector_atol != 0u) {
                stiff_blocker = MOSAIC_REFUSAL_VECTOR_ATOL_UNSUPPORTED_ON_ROUTE;
                stiff_blocker_status = MOSAIC_UNSUPPORTED_CAPABILITY;
            } else if (!within_dense_cap &&
                       (system->jacobian_dense != nullptr || allow_fd)) {
                stiff_blocker = MOSAIC_REFUSAL_DENSE_DIMENSION_LIMIT;
                stiff_blocker_status = MOSAIC_UNSUPPORTED_CAPABILITY;
            } else {
                stiff_blocker = MOSAIC_REFUSAL_MISSING_PROVIDED_DERIVATIVE;
                stiff_blocker_status = MOSAIC_PERMISSION_DENIED;
            }
        }
    }

    if (has_implicit_family && options->allow_window_escalation != 0u) {
        mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_WINDOW_ALL_AT_ONCE);
    }
    if (options->allow_homotopy_escalation != 0u) {
        mask |= mosaic_ode::route_bit(MOSAIC_ROUTE_HOMOTOPY_ESCALATION);
    }

    // Select primary route based on declared regime and verified capabilities.
    auto select_best_implicit = [&](mosaic_route_id *chosen) -> bool {
        const mosaic_route_id order[] = {
            MOSAIC_ROUTE_RODAS5P_SEPARABLE_FFT,
            MOSAIC_ROUTE_RODAS5P_SPARSE_SYM,
            MOSAIC_ROUTE_RODAS5P_BANDED,
            MOSAIC_ROUTE_RODAS5P_DENSE,
            MOSAIC_ROUTE_RODAS5P_CAUSAL_MF,
            MOSAIC_ROUTE_BDF_VARIABLE_ORDER
        };
        for (mosaic_route_id r : order) {
            if ((mask & mosaic_ode::route_bit(r)) != 0u) {
                *chosen = r;
                return true;
            }
        }
        return false;
    };

    mosaic_route_id primary = MOSAIC_ROUTE_DOPRI5_RHS;
    if (options->regime == MOSAIC_REGIME_STIFF || !identity_mass) {
        if (!select_best_implicit(&primary)) {
            set_refusal(out, stiff_blocker_status, stiff_blocker,
                        "stiff/implicit regime has no authorized executable route");
            return out->status;
        }
    } else if (options->regime == MOSAIC_REGIME_OSCILLATORY) {
        if (has_oscillatory_family) {
            primary = MOSAIC_ROUTE_LAWSON_DOPRI5;
        } else {
            primary = MOSAIC_ROUTE_DOPRI5_RHS;
        }
    } else if (options->regime == MOSAIC_REGIME_BRANCH_CRITICAL) {
        if (options->allow_homotopy_escalation != 0u) {
            primary = MOSAIC_ROUTE_HOMOTOPY_ESCALATION;
        } else if (!select_best_implicit(&primary)) {
            primary = MOSAIC_ROUTE_DOPRI5_RHS;
        }
    } else {
        primary = MOSAIC_ROUTE_DOPRI5_RHS;
    }

    const unsigned int family_count =
        static_cast<unsigned int>(has_explicit_family) +
        static_cast<unsigned int>(has_oscillatory_family) +
        static_cast<unsigned int>(has_implicit_family);

    out->status = MOSAIC_OK;
    out->refusal = MOSAIC_REFUSAL_NONE;
    out->primary_route = primary;
    out->eligible_route_mask = mask;
    out->fd_fallback_active = fd_active ? 1u : 0u;
    out->shadow_probe_eligible =
        (options->replay_safe_callbacks != 0u && family_count >= 2u) ? 1u : 0u;
    out->gpu_cowork_eligible =
        (options->allow_gpu_cowork != 0u &&
         (system->dimension >= 16u || options->allow_window_escalation != 0u ||
          options->allow_homotopy_escalation != 0u))
            ? 1u
            : 0u;
    out->reason = "admitted";
    return MOSAIC_OK;
}

extern "C" mosaic_status mosaic_wrms_guard_v2(
    const double *y0,
    const double *y1_hat,
    const double *dy_bound,
    const double *e_hat,
    const double *de_bound,
    size_t dimension,
    const double *atol,
    double rtol,
    mosaic_wrms_guard_result_v2 *out) {
    if (out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    *out = mosaic_wrms_guard_result_v2{};
    out->verdict = MOSAIC_GUARD_INVALID_INPUT;
    out->eps_hat = std::numeric_limits<double>::quiet_NaN();
    out->rho = std::numeric_limits<double>::quiet_NaN();
    out->kappa_s = std::numeric_limits<double>::quiet_NaN();
    out->b_guard = std::numeric_limits<double>::quiet_NaN();
    out->eps_lower = std::numeric_limits<double>::quiet_NaN();
    out->eps_upper = std::numeric_limits<double>::quiet_NaN();

    if (dimension == 0u || !std::isfinite(rtol) || rtol < 0.0 ||
        !all_finite(atol, dimension)) {
        out->status = MOSAIC_INVALID_ARGUMENT;
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!all_finite(y0, dimension) || !all_finite(y1_hat, dimension) ||
        !all_finite(dy_bound, dimension) || !all_finite(e_hat, dimension) ||
        !all_finite(de_bound, dimension)) {
        out->status = MOSAIC_NUMERICAL_FAILURE;
        return MOSAIC_NUMERICAL_FAILURE;
    }
    for (std::size_t j = 0; j < dimension; ++j) {
        if (atol[j] < 0.0 || dy_bound[j] < 0.0 || de_bound[j] < 0.0) {
            out->status = MOSAIC_INVALID_ARGUMENT;
            return MOSAIC_INVALID_ARGUMENT;
        }
    }

    long double sum_e_sq = 0.0L;
    long double sum_de_sq = 0.0L;
    long double kappa_s = 0.0L;
    bool zero_scale_violation = false;

    for (std::size_t j = 0; j < dimension; ++j) {
        const long double y_mag = static_cast<long double>(
            std::max(std::abs(y0[j]), std::abs(y1_hat[j])));
        const long double s_hat =
            static_cast<long double>(atol[j]) + static_cast<long double>(rtol) * y_mag;
        if (s_hat == 0.0L) {
            if (e_hat[j] != 0.0 || de_bound[j] != 0.0 || dy_bound[j] != 0.0) {
                zero_scale_violation = true;
            }
            continue;
        }
        const long double z_e = static_cast<long double>(e_hat[j]) / s_hat;
        const long double z_de = static_cast<long double>(de_bound[j]) / s_hat;
        sum_e_sq += z_e * z_e;
        sum_de_sq += z_de * z_de;
        const long double local_kappa =
            (static_cast<long double>(rtol) * static_cast<long double>(dy_bound[j])) / s_hat;
        if (local_kappa > kappa_s) {
            kappa_s = local_kappa;
        }
    }

    if (zero_scale_violation) {
        const double inf = std::numeric_limits<double>::infinity();
        out->status = MOSAIC_OK;
        out->verdict = MOSAIC_GUARD_REJECT_ZERO_SCALE;
        out->eps_hat = inf;
        out->rho = inf;
        out->kappa_s = inf;
        out->b_guard = inf;
        out->eps_lower = inf;
        out->eps_upper = inf;
        return MOSAIC_OK;
    }

    const long double inv_n = 1.0L / static_cast<long double>(dimension);
    const long double eps_hat = std::sqrt(sum_e_sq * inv_n);
    const long double rho = std::sqrt(sum_de_sq * inv_n);

    out->eps_hat = static_cast<double>(eps_hat);
    out->rho = static_cast<double>(rho);
    out->kappa_s = static_cast<double>(kappa_s);

    if (!(kappa_s < 1.0L)) {
        const double inf = std::numeric_limits<double>::infinity();
        out->status = MOSAIC_GUARD_OVERLAP;
        out->verdict = MOSAIC_GUARD_OVERLAP_NEEDS_REFINE;
        out->b_guard = inf;
        out->eps_lower = static_cast<double>(
            std::max(0.0L, (eps_hat - rho) / (1.0L + kappa_s)));
        out->eps_upper = inf;
        return MOSAIC_GUARD_OVERLAP;
    }

    const long double b_guard = (rho + kappa_s * eps_hat) / (1.0L - kappa_s);
    const long double eps_upper = eps_hat + b_guard;
    const long double eps_lower = std::max(0.0L, (eps_hat - rho) / (1.0L + kappa_s));

    out->b_guard = static_cast<double>(b_guard);
    out->eps_lower = static_cast<double>(eps_lower);
    out->eps_upper = static_cast<double>(eps_upper);

    if (eps_upper <= 1.0L) {
        out->status = MOSAIC_OK;
        out->verdict = MOSAIC_GUARD_CERTIFIED_ACCEPT;
        return MOSAIC_OK;
    }
    if (eps_lower > 1.0L) {
        out->status = MOSAIC_OK;
        out->verdict = MOSAIC_GUARD_CERTIFIED_REJECT;
        return MOSAIC_OK;
    }
    out->status = MOSAIC_GUARD_OVERLAP;
    out->verdict = MOSAIC_GUARD_OVERLAP_NEEDS_REFINE;
    return MOSAIC_GUARD_OVERLAP;
}

extern "C" mosaic_status mosaic_transform_to_k_stages_v2(
    mosaic_stage_transform_kind kind,
    const double *u_stages,
    size_t n_stages,
    size_t dimension,
    double h,
    const double *gamma_lower_tri,
    double *k_stages_out) {
    if (u_stages == nullptr || k_stages_out == nullptr || n_stages == 0u || dimension == 0u ||
        !std::isfinite(h) || !(h > 0.0) || !all_finite(u_stages, n_stages * dimension)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t total = n_stages * dimension;
    if (kind == MOSAIC_STAGE_IDENTITY_K) {
        for (std::size_t idx = 0; idx < total; ++idx) {
            k_stages_out[idx] = u_stages[idx];
        }
        return MOSAIC_OK;
    }
    if (kind == MOSAIC_STAGE_SLOPE_SCALE_H) {
        for (std::size_t idx = 0; idx < total; ++idx) {
            const double val = h * u_stages[idx];
            if (!std::isfinite(val)) {
                return MOSAIC_NUMERICAL_FAILURE;
            }
            k_stages_out[idx] = val;
        }
        return MOSAIC_OK;
    }
    if (kind == MOSAIC_STAGE_LOWER_TRI_GAMMA_INV) {
        if (gamma_lower_tri == nullptr || !all_finite(gamma_lower_tri, n_stages * n_stages)) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        // Verify strict lower-triangularity and non-zero diagonal before solving Gamma * K = U.
        for (std::size_t i = 0; i < n_stages; ++i) {
            if (gamma_lower_tri[i * n_stages + i] == 0.0) {
                return MOSAIC_INVALID_ARGUMENT;
            }
            for (std::size_t j = i + 1; j < n_stages; ++j) {
                if (gamma_lower_tri[i * n_stages + j] != 0.0) {
                    return MOSAIC_INVALID_ARGUMENT;
                }
            }
        }
        for (std::size_t i = 0; i < n_stages; ++i) {
            const long double diag = static_cast<long double>(gamma_lower_tri[i * n_stages + i]);
            for (std::size_t d = 0; d < dimension; ++d) {
                long double rhs = static_cast<long double>(u_stages[i * dimension + d]);
                for (std::size_t j = 0; j < i; ++j) {
                    rhs -= static_cast<long double>(gamma_lower_tri[i * n_stages + j]) *
                           static_cast<long double>(k_stages_out[j * dimension + d]);
                }
                const double val = static_cast<double>(rhs / diag);
                if (!std::isfinite(val)) {
                    return MOSAIC_NUMERICAL_FAILURE;
                }
                k_stages_out[i * dimension + d] = val;
            }
        }
        return MOSAIC_OK;
    }
    return MOSAIC_INVALID_ARGUMENT;
}

extern "C" mosaic_status mosaic_assemble_k_readout_v2(
    const double *y_base,
    const double *k_stages,
    const double *row_weights,
    size_t n_stages,
    size_t dimension,
    int add_base,
    double *out) {
    if (k_stages == nullptr || row_weights == nullptr || out == nullptr ||
        n_stages == 0u || dimension == 0u || (add_base != 0 && y_base == nullptr) ||
        !all_finite(k_stages, n_stages * dimension) || !all_finite(row_weights, n_stages) ||
        (add_base != 0 && !all_finite(y_base, dimension))) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t d = 0; d < dimension; ++d) {
        long double acc = add_base != 0 ? static_cast<long double>(y_base[d]) : 0.0L;
        for (std::size_t i = 0; i < n_stages; ++i) {
            acc += static_cast<long double>(row_weights[i]) *
                   static_cast<long double>(k_stages[i * dimension + d]);
        }
        const double val = static_cast<double>(acc);
        if (!std::isfinite(val)) {
            return MOSAIC_NUMERICAL_FAILURE;
        }
        out[d] = val;
    }
    return MOSAIC_OK;
}

extern "C" mosaic_status mosaic_convert_residual_sign_v2(
    mosaic_residual_sign_kind from_kind,
    mosaic_residual_sign_kind to_kind,
    const double *residual_in,
    size_t dimension,
    double *residual_out) {
    if (enum_bits(from_kind) >
            static_cast<unsigned int>(MOSAIC_RESIDUAL_PROJECTED_SUBSPACE) ||
        enum_bits(to_kind) >
            static_cast<unsigned int>(MOSAIC_RESIDUAL_PROJECTED_SUBSPACE)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (residual_in == nullptr || residual_out == nullptr || dimension == 0u ||
        !all_finite(residual_in, dimension)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (from_kind == MOSAIC_RESIDUAL_PROJECTED_SUBSPACE ||
        to_kind == MOSAIC_RESIDUAL_PROJECTED_SUBSPACE) {
        // Cannot losslessly convert between projected subspace and full original space by sign flip.
        if (from_kind != to_kind) {
            return MOSAIC_INVALID_ARGUMENT;
        }
    }
    const double sign = (from_kind == to_kind) ? 1.0 : -1.0;
    for (std::size_t d = 0; d < dimension; ++d) {
        residual_out[d] = sign * residual_in[d];
    }
    return MOSAIC_OK;
}

extern "C" int mosaic_residual_can_certify_acceptance_v2(mosaic_residual_sign_kind kind) {
    return (kind == MOSAIC_RESIDUAL_ALGEBRAIC_LHS_MINUS_RHS ||
            kind == MOSAIC_RESIDUAL_PHYSICAL_RHS_MINUS_LHS)
               ? 1
               : 0;
}

extern "C" void mosaic_work_counters_reset(mosaic_work_counters *counters) {
    if (counters != nullptr) {
        *counters = mosaic_work_counters{};
    }
}

extern "C" void mosaic_work_counters_accumulate(
    mosaic_work_counters *dst,
    const mosaic_work_counters *src) {
    if (dst == nullptr || src == nullptr) {
        return;
    }
    dst->rhs_evals += src->rhs_evals;
    dst->jvp_evals += src->jvp_evals;
    dst->jacobian_evals += src->jacobian_evals;
    dst->time_deriv_evals += src->time_deriv_evals;
    dst->fd_rhs_evals += src->fd_rhs_evals;
    dst->residual_evals += src->residual_evals;
    dst->linear_factorizations += src->linear_factorizations;
    dst->linear_solves += src->linear_solves;
    dst->krylov_iterations += src->krylov_iterations;
    dst->newton_iterations += src->newton_iterations;
    dst->accepted_steps += src->accepted_steps;
    dst->rejected_steps += src->rejected_steps;
    dst->shadow_probes_discarded += src->shadow_probes_discarded;
    dst->topology_evals += src->topology_evals;
    dst->eess_candidate_evals += src->eess_candidate_evals;
    dst->homotopy_step_evals += src->homotopy_step_evals;
    dst->cuda_kernel_launches += src->cuda_kernel_launches;
    dst->libtorch_op_launches += src->libtorch_op_launches;
    dst->cuda_h2d_bytes += src->cuda_h2d_bytes;
    dst->cuda_d2h_bytes += src->cuda_d2h_bytes;
    dst->nvrtc_compile_ns += src->nvrtc_compile_ns;
    dst->cuda_sync_ns += src->cuda_sync_ns;
    dst->online_update_accepted += src->online_update_accepted;
    dst->online_update_rolled_back += src->online_update_rolled_back;
    dst->fallbacks += src->fallbacks;
    dst->hot_loop_heap_allocs += src->hot_loop_heap_allocs;
}

extern "C" mosaic_status mosaic_audit_derivative_mode_telemetry_v2(
    mosaic_derivative_mode mode,
    const mosaic_work_counters *counters) {
    if (counters == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (mode == MOSAIC_DERIV_MODE_FUNCTION_ONLY) {
        if (counters->jacobian_evals != 0u || counters->jvp_evals != 0u ||
            counters->time_deriv_evals != 0u || counters->fd_rhs_evals != 0u) {
            return MOSAIC_PERMISSION_DENIED;
        }
    }
    return MOSAIC_OK;
}

namespace mosaic_ode {

mosaic_capabilities_result_v2 PolySolverSession::query_capabilities(
    const mosaic_system_vtable_v2 &system,
    const mosaic_solver_options_v2 &options) noexcept {
    mosaic_capabilities_result_v2 result{};
    (void)mosaic_query_capabilities_v2(&system, &options, &result);
    return result;
}

mosaic_status GuardedSystemInvoker::eval_rhs(
    double t, const double *y, double *out) noexcept {
    if (system_ == nullptr || system_->rhs == nullptr || system_->dimension == 0u ||
        !std::isfinite(t) || !all_finite(y, system_->dimension) || out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (counters_ != nullptr) {
        counters_->rhs_evals += 1u;
    }
    const mosaic_status st = system_->rhs(ctx_, t, y, system_->dimension, out);
    if (st != MOSAIC_OK) {
        return st;
    }
    if (!all_finite(out, system_->dimension)) {
        return MOSAIC_NUMERICAL_FAILURE;
    }
    return MOSAIC_OK;
}

mosaic_status GuardedSystemInvoker::eval_jacobian_dense(
    double t, const double *y, double *jac_row_major) noexcept {
    if (policy_ == MOSAIC_DERIV_FORBIDDEN || active_mode_ == MOSAIC_DERIV_MODE_FUNCTION_ONLY) {
        return MOSAIC_PERMISSION_DENIED;
    }
    if (system_ == nullptr || system_->jacobian_dense == nullptr || system_->dimension == 0u ||
        !std::isfinite(t) || !all_finite(y, system_->dimension) || jac_row_major == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (counters_ != nullptr) {
        counters_->jacobian_evals += 1u;
    }
    const mosaic_status st =
        system_->jacobian_dense(ctx_, t, y, system_->dimension, jac_row_major);
    if (st != MOSAIC_OK) {
        return st;
    }
    if (!all_finite(jac_row_major, system_->dimension * system_->dimension)) {
        return MOSAIC_NUMERICAL_FAILURE;
    }
    return MOSAIC_OK;
}

mosaic_status GuardedSystemInvoker::eval_jacobian_banded(
    double t, const double *y, double *band_storage) noexcept {
    if (policy_ == MOSAIC_DERIV_FORBIDDEN || active_mode_ == MOSAIC_DERIV_MODE_FUNCTION_ONLY) {
        return MOSAIC_PERMISSION_DENIED;
    }
    if (system_ == nullptr || system_->jacobian_banded == nullptr || system_->dimension == 0u ||
        !std::isfinite(t) || !all_finite(y, system_->dimension) || band_storage == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (counters_ != nullptr) {
        counters_->jacobian_evals += 1u;
    }
    const mosaic_status st = system_->jacobian_banded(
        ctx_, t, y, system_->dimension, system_->lower_bandwidth, system_->upper_bandwidth,
        band_storage);
    if (st != MOSAIC_OK) {
        return st;
    }
    const std::size_t band_rows = system_->lower_bandwidth + system_->upper_bandwidth + 1u;
    if (!all_finite(band_storage, band_rows * system_->dimension)) {
        return MOSAIC_NUMERICAL_FAILURE;
    }
    return MOSAIC_OK;
}

mosaic_status GuardedSystemInvoker::eval_jvp(
    double t, const double *y, const double *v, double *out) noexcept {
    if (policy_ == MOSAIC_DERIV_FORBIDDEN || active_mode_ == MOSAIC_DERIV_MODE_FUNCTION_ONLY) {
        return MOSAIC_PERMISSION_DENIED;
    }
    if (system_ == nullptr || system_->jvp == nullptr || system_->dimension == 0u ||
        !std::isfinite(t) || !all_finite(y, system_->dimension) ||
        !all_finite(v, system_->dimension) || out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (counters_ != nullptr) {
        counters_->jvp_evals += 1u;
    }
    const mosaic_status st = system_->jvp(ctx_, t, y, v, system_->dimension, out);
    if (st != MOSAIC_OK) {
        return st;
    }
    if (!all_finite(out, system_->dimension)) {
        return MOSAIC_NUMERICAL_FAILURE;
    }
    return MOSAIC_OK;
}

mosaic_status GuardedSystemInvoker::eval_time_derivative(
    double t, const double *y, double *df_dt_out) noexcept {
    if (policy_ == MOSAIC_DERIV_FORBIDDEN || active_mode_ == MOSAIC_DERIV_MODE_FUNCTION_ONLY) {
        return MOSAIC_PERMISSION_DENIED;
    }
    if (system_ == nullptr || system_->time_derivative == nullptr || system_->dimension == 0u ||
        !std::isfinite(t) || !all_finite(y, system_->dimension) || df_dt_out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (counters_ != nullptr) {
        counters_->time_deriv_evals += 1u;
    }
    const mosaic_status st = system_->time_derivative(ctx_, t, y, system_->dimension, df_dt_out);
    if (st != MOSAIC_OK) {
        return st;
    }
    if (!all_finite(df_dt_out, system_->dimension)) {
        return MOSAIC_NUMERICAL_FAILURE;
    }
    return MOSAIC_OK;
}

mosaic_status GuardedSystemInvoker::eval_fd_jacobian_dense(
    double t,
    const double *y,
    const double *f_at_y,
    double *y_scratch,
    double *f_scratch,
    double *jac_row_major) noexcept {
    if (policy_ != MOSAIC_DERIV_ALLOW_FD || active_mode_ == MOSAIC_DERIV_MODE_FUNCTION_ONLY) {
        return MOSAIC_PERMISSION_DENIED;
    }
    if (system_ == nullptr || system_->rhs == nullptr || system_->dimension == 0u ||
        !std::isfinite(t) || !all_finite(y, system_->dimension) ||
        !all_finite(f_at_y, system_->dimension) || y_scratch == nullptr ||
        f_scratch == nullptr || jac_row_major == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t n = system_->dimension;
    const double eps = std::sqrt(std::numeric_limits<double>::epsilon());
    for (std::size_t i = 0; i < n; ++i) {
        y_scratch[i] = y[i];
    }
    for (std::size_t col = 0; col < n; ++col) {
        const double step = eps * std::max(1.0, std::abs(y[col]));
        y_scratch[col] = y[col] + step;
        if (counters_ != nullptr) {
            counters_->fd_rhs_evals += 1u;
            counters_->rhs_evals += 1u;
        }
        const mosaic_status st = system_->rhs(ctx_, t, y_scratch, n, f_scratch);
        y_scratch[col] = y[col];
        if (st != MOSAIC_OK) {
            return st;
        }
        if (!all_finite(f_scratch, n)) {
            return MOSAIC_NUMERICAL_FAILURE;
        }
        for (std::size_t row = 0; row < n; ++row) {
            jac_row_major[row * n + col] = (f_scratch[row] - f_at_y[row]) / step;
        }
    }
    if (counters_ != nullptr) {
        counters_->jacobian_evals += 1u;
    }
    return MOSAIC_OK;
}

mosaic_system_vtable_v2 bridge_from_weaveode_v1(
    std::size_t dimension,
    bool is_autonomous) noexcept {
    mosaic_system_vtable_v2 v2{};
    v2.abi_version = MOSAIC_ODE_ABI_VERSION;
    v2.dimension = dimension;
    v2.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    v2.is_autonomous = is_autonomous ? 1u : 0u;
    v2.rhs = v1_bridged_rhs;
    return v2;
}

}  // namespace mosaic_ode
