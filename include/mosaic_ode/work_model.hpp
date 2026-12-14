#ifndef MOSAIC_ODE_WORK_MODEL_HPP
#define MOSAIC_ODE_WORK_MODEL_HPP

#include "mosaic_ode/c_api.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace mosaic_ode {

__extension__ using u128 = unsigned __int128;

// Fixed-point polynomial denominator for WorkModel v2 weights (2^16 = 65536).
inline constexpr std::uint64_t WORK_MODEL_DENOMINATOR = 65536ULL;

// Fixed-point polynomial weight in system dimension n: P(n) = a0 + a1*n + a2*n^2 + a3*n^3.
struct PolynomialWeight {
    std::uint64_t a0{0};
    std::uint64_t a1{0};
    std::uint64_t a2{0};
    std::uint64_t a3{0};

    [[nodiscard]] std::optional<u128> eval_checked(std::size_t n) const noexcept;
};

struct RhsCostSpec {
    std::uint64_t ir_per_eval{50};

    [[nodiscard]] static constexpr RhsCostSpec cheap() noexcept { return {50}; }
    [[nodiscard]] static constexpr RhsCostSpec moderate() noexcept { return {500}; }
    [[nodiscard]] static constexpr RhsCostSpec expensive() noexcept { return {5000}; }
    [[nodiscard]] static constexpr RhsCostSpec declared(std::uint64_t ir) noexcept { return {ir}; }
};

struct WorkModelV2Weights {
    PolynomialWeight linear_solves;
    PolynomialWeight linear_iterations;
    PolynomialWeight orthogonalization_inner_products;
    PolynomialWeight orthogonalization_vector_updates;
    PolynomialWeight direct_factorizations;
    PolynomialWeight direct_solve_calls;
    PolynomialWeight phi_krylov_vectors;
    PolynomialWeight phi_projected_exponentials;
    PolynomialWeight preconditioner_apps;
};

// Frozen fixed-point polynomial weights over denominator 65536 (VigilODE work_model.rs parity).
inline constexpr WorkModelV2Weights FROZEN_WORK_MODEL_WEIGHTS{
    /*linear_solves=*/{6553600ULL, 65536ULL, 0ULL, 0ULL},
    /*linear_iterations=*/{655360ULL, 131072ULL, 0ULL, 0ULL},
    /*orthogonalization_inner_products=*/{0ULL, 131072ULL, 0ULL, 0ULL},
    /*orthogonalization_vector_updates=*/{0ULL, 131072ULL, 0ULL, 0ULL},
    /*direct_factorizations=*/{0ULL, 0ULL, 0ULL, 43691ULL},
    /*direct_solve_calls=*/{0ULL, 0ULL, 131072ULL, 0ULL},
    /*phi_krylov_vectors=*/{0ULL, 131072ULL, 0ULL, 0ULL},
    /*phi_projected_exponentials=*/{6553600ULL, 0ULL, 0ULL, 0ULL},
    /*preconditioner_apps=*/{0ULL, 131072ULL, 0ULL, 0ULL},
};

// Optional fine-grained linear-algebra breakdown extending mosaic_work_counters.
struct CpuLinearWorkBreakdown {
    std::uint64_t orthogonalization_inner_products{0};
    std::uint64_t orthogonalization_vector_updates{0};
    std::uint64_t direct_solve_calls{0};
    std::uint64_t phi_krylov_vectors{0};
    std::uint64_t phi_projected_exponentials{0};
    std::uint64_t preconditioner_apps{0};
};

class WorkModelCpu {
public:
    [[nodiscard]] static std::optional<u128> estimate_overhead_ir(
        const mosaic_work_counters &counters,
        std::size_t dimension,
        const CpuLinearWorkBreakdown *breakdown = nullptr) noexcept;

    [[nodiscard]] static std::optional<u128> estimate_total_ir(
        const mosaic_work_counters &counters,
        std::size_t dimension,
        RhsCostSpec rhs_cost,
        const CpuLinearWorkBreakdown *breakdown = nullptr) noexcept;

    // Historical V27 diagnostic: DOPRI5 attempts covering one fresh nonautonomous dense-FD RODAS5P attempt.
    [[nodiscard]] static std::optional<std::size_t> dense_fd_break_even_length(
        std::size_t dimension) noexcept;
};

}  // namespace mosaic_ode

#endif
