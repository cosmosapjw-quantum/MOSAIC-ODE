#include "mosaic_ode/c_api.h"
#include "mosaic_ode/vector_modules_cuda.hpp"
#include "weaveode/c_api.h"

#include <math.h>
#include <stdio.h>

static mosaic_status spy_rhs(
    void *ctx, double t, const double *y, size_t dimension, double *out) {
    size_t *hits = (size_t *)ctx;
    (void)t;
    (void)y;
    (void)dimension;
    (void)out;
    if (hits != NULL) {
        *hits += 1u;
    }
    return MOSAIC_CALLBACK_FAILURE;
}

int main(void) {
    mosaic_solver_options_v2 opts;
    mosaic_default_solver_options_v2(&opts);
    if (opts.abi_version != MOSAIC_ODE_ABI_VERSION || opts.max_dense_dimension != 64u) {
        return 1;
    }

    mosaic_system_vtable_v2 sys;
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.reserved_u32 = 0u;
    sys.dimension = 4u;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1u;
    sys.has_banded_structure = 0u;
    sys.has_sparse_pattern = 0u;
    sys.has_separable_fft_declaration = 0u;
    sys.has_damped_rotation_carrier = 0u;
    sys.has_events = 0u;
    sys.reserved_flags[0] = 0u;
    sys.reserved_flags[1] = 0u;
    sys.lower_bandwidth = 0u;
    sys.upper_bandwidth = 0u;
    sys.rhs = spy_rhs;
    sys.jacobian_dense = NULL;
    sys.jacobian_banded = NULL;
    sys.jvp = NULL;
    sys.time_derivative = NULL;
    sys.destroy = NULL;

    mosaic_capabilities_result_v2 cap;
    if (mosaic_query_capabilities_v2(&sys, &opts, &cap) != MOSAIC_OK) {
        return 2;
    }
    if (cap.primary_route != MOSAIC_ROUTE_DOPRI5_RHS || cap.refusal != MOSAIC_REFUSAL_NONE) {
        return 3;
    }

    /* Check residual acceptance certification gate from pure C11. */
    if (mosaic_residual_can_certify_acceptance_v2(MOSAIC_RESIDUAL_ALGEBRAIC_LHS_MINUS_RHS) != 1) {
        return 4;
    }
    if (mosaic_residual_can_certify_acceptance_v2(MOSAIC_RESIDUAL_PHYSICAL_RHS_MINUS_LHS) != 1) {
        return 5;
    }
    if (mosaic_residual_can_certify_acceptance_v2(MOSAIC_RESIDUAL_PROJECTED_SUBSPACE) != 0) {
        return 6;
    }

    /* Check moving WRMS guard from pure C11. */
    const double y0[1] = {0.0};
    const double y1[1] = {2.0};
    const double dy[1] = {0.5};
    const double eh[1] = {1.2};
    const double de[1] = {0.2};
    const double atol[1] = {0.0};
    mosaic_wrms_guard_result_v2 guard;
    if (mosaic_wrms_guard_v2(y0, y1, dy, eh, de, 1u, atol, 1.0, &guard) != MOSAIC_OK) {
        return 7;
    }
    if (guard.verdict != MOSAIC_GUARD_CERTIFIED_ACCEPT ||
        fabs(guard.b_guard - (1.0 / 3.0)) > 1e-14) {
        return 8;
    }

    /* Verify weaveode v1 symbol coexistence. */
    const double res[2] = {1.0, -2.0};
    const double sc[2] = {2.0, 4.0};
    double wscore[1] = {0.0};
    if (weaveode_wrms_scores(res, 1u, 2u, sc, wscore) != WEAVEODE_OK) {
        return 9;
    }

    /* Verify strict C11 cleanliness of vector_modules_cuda.hpp. */
    mosaic_fast_cuda_vector_api_v1 vec_api;
    vec_api.abi_version = MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION;
    vec_api.struct_size = (uint32_t)sizeof(mosaic_fast_cuda_vector_api_v1);
    if (vec_api.abi_version != 1u ||
        vec_api.struct_size < 16u ||
        MOSAIC_VECTOR_MAX_DIM != 4096u ||
        MOSAIC_VECTOR_MAX_BASIS_DIM != 4u ||
        MOSAIC_VECTOR_MAX_SAMPLES != 11u ||
        MOSAIC_VECTOR_MAX_RANK != 4u ||
        MOSAIC_VECTOR_MAX_EPOCH_ATTEMPTS != 16u) {
        return 10;
    }

    puts("C11 API v2 smoke passed");
    return 0;
}
