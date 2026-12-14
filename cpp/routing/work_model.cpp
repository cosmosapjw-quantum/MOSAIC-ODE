#include "mosaic_ode/work_model.hpp"

#include <limits>

namespace mosaic_ode {
namespace {

constexpr u128 kU128Max = ~static_cast<u128>(0);

[[nodiscard]] std::optional<u128> checked_add(u128 a, u128 b) noexcept {
    if (a > kU128Max - b) {
        return std::nullopt;
    }
    return a + b;
}

[[nodiscard]] std::optional<u128> checked_mul(u128 a, u128 b) noexcept {
    if (a == 0 || b == 0) {
        return u128{0};
    }
    if (a > kU128Max / b) {
        return std::nullopt;
    }
    return a * b;
}

[[nodiscard]] u128 div_ceil_u128(u128 num, u128 den) noexcept {
    if (num == 0) {
        return 0;
    }
    return (num - 1) / den + 1;
}

}  // namespace

std::optional<u128> PolynomialWeight::eval_checked(std::size_t n) const noexcept {
    const u128 dim = static_cast<u128>(n);
    u128 acc = static_cast<u128>(a3);

    auto step = checked_mul(acc, dim);
    if (!step) return std::nullopt;
    step = checked_add(*step, static_cast<u128>(a2));
    if (!step) return std::nullopt;
    acc = *step;

    step = checked_mul(acc, dim);
    if (!step) return std::nullopt;
    step = checked_add(*step, static_cast<u128>(a1));
    if (!step) return std::nullopt;
    acc = *step;

    step = checked_mul(acc, dim);
    if (!step) return std::nullopt;
    return checked_add(*step, static_cast<u128>(a0));
}

std::optional<u128> WorkModelCpu::estimate_overhead_ir(
    const mosaic_work_counters &counters,
    std::size_t dimension,
    const CpuLinearWorkBreakdown *breakdown) noexcept {
    const std::uint64_t direct_solves =
        breakdown != nullptr
            ? breakdown->direct_solve_calls
            : (counters.linear_factorizations > 0 ? counters.linear_solves : 0ULL);

    struct Term {
        std::uint64_t count;
        const PolynomialWeight *weight;
    };
    const Term items[9] = {
        {counters.linear_solves, &FROZEN_WORK_MODEL_WEIGHTS.linear_solves},
        {counters.krylov_iterations, &FROZEN_WORK_MODEL_WEIGHTS.linear_iterations},
        {breakdown ? breakdown->orthogonalization_inner_products : 0ULL,
         &FROZEN_WORK_MODEL_WEIGHTS.orthogonalization_inner_products},
        {breakdown ? breakdown->orthogonalization_vector_updates : 0ULL,
         &FROZEN_WORK_MODEL_WEIGHTS.orthogonalization_vector_updates},
        {counters.linear_factorizations, &FROZEN_WORK_MODEL_WEIGHTS.direct_factorizations},
        {direct_solves, &FROZEN_WORK_MODEL_WEIGHTS.direct_solve_calls},
        {breakdown ? breakdown->phi_krylov_vectors : 0ULL,
         &FROZEN_WORK_MODEL_WEIGHTS.phi_krylov_vectors},
        {breakdown ? breakdown->phi_projected_exponentials : 0ULL,
         &FROZEN_WORK_MODEL_WEIGHTS.phi_projected_exponentials},
        {breakdown ? breakdown->preconditioner_apps : 0ULL,
         &FROZEN_WORK_MODEL_WEIGHTS.preconditioner_apps},
    };

    u128 numerator = 0;
    for (const auto &item : items) {
        if (item.count == 0) {
            continue;
        }
        const auto w = item.weight->eval_checked(dimension);
        if (!w) return std::nullopt;
        const auto contrib = checked_mul(static_cast<u128>(item.count), *w);
        if (!contrib) return std::nullopt;
        const auto next = checked_add(numerator, *contrib);
        if (!next) return std::nullopt;
        numerator = *next;
    }
    return numerator / static_cast<u128>(WORK_MODEL_DENOMINATOR);
}

std::optional<u128> WorkModelCpu::estimate_total_ir(
    const mosaic_work_counters &counters,
    std::size_t dimension,
    RhsCostSpec rhs_cost,
    const CpuLinearWorkBreakdown *breakdown) noexcept {
    // Note: GuardedSystemInvoker charges FD probes into rhs_evals (and fd_rhs_evals)
    // without incrementing jacobian_evals, so jacobian_evals * dimension + rhs_evals
    // never double-counts FD evaluations.
    const auto jac_units = checked_mul(
        static_cast<u128>(counters.jacobian_evals), static_cast<u128>(dimension));
    if (!jac_units) return std::nullopt;

    auto cb_units = checked_add(*jac_units, static_cast<u128>(counters.rhs_evals));
    if (!cb_units) return std::nullopt;
    cb_units = checked_add(*cb_units, static_cast<u128>(counters.jvp_evals));
    if (!cb_units) return std::nullopt;
    cb_units = checked_add(*cb_units, static_cast<u128>(counters.time_deriv_evals));
    if (!cb_units) return std::nullopt;

    const auto cb_ir = checked_mul(*cb_units, static_cast<u128>(rhs_cost.ir_per_eval));
    if (!cb_ir) return std::nullopt;

    const auto overhead_ir = estimate_overhead_ir(counters, dimension, breakdown);
    if (!overhead_ir) return std::nullopt;

    return checked_add(*cb_ir, *overhead_ir);
}

std::optional<std::size_t> WorkModelCpu::dense_fd_break_even_length(
    std::size_t dimension) noexcept {
    if (dimension == 0) {
        return std::nullopt;
    }
    const u128 n = static_cast<u128>(dimension);
    const auto cb_num = checked_add(n, u128{11});
    if (!cb_num) return std::nullopt;
    const u128 callbacks = div_ceil_u128(*cb_num, u128{6});

    auto ops = checked_mul(n, u128{2});
    if (!ops) return std::nullopt;
    ops = checked_add(*ops, u128{54});
    if (!ops) return std::nullopt;
    ops = checked_mul(*ops, n);
    if (!ops) return std::nullopt;
    ops = checked_add(*ops, u128{384});
    if (!ops) return std::nullopt;
    const u128 operations = div_ceil_u128(*ops, u128{156});

    const u128 best = callbacks > operations ? callbacks : operations;
    if (best > static_cast<u128>(std::numeric_limits<std::size_t>::max())) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(best);
}

}  // namespace mosaic_ode
