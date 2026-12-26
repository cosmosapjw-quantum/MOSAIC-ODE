#ifndef MOSAIC_ODE_RHS_AST_HPP
#define MOSAIC_ODE_RHS_AST_HPP

#include "mosaic_ode/c_api.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mosaic_ode::ast {

/* Hard fail-closed security ceilings; caller spec values cannot exceed these. */
inline constexpr std::size_t kMaxAstDepth = 64u;
inline constexpr std::size_t kMaxAstTokens = 4096u;
inline constexpr std::size_t kMaxComponents = 256u;
inline constexpr std::size_t kMaxParams = 256u;
inline constexpr std::size_t kMaxTotalAstNodes = 65536u;
inline constexpr std::size_t kMaxExpressionBytes = 32768u;
inline constexpr std::size_t kMaxStateDim = 65536u;
inline constexpr std::size_t kMaxOutputs = 1024u;

enum class DomainMode : std::uint8_t {
    Ode = 0,
    Stencil1D = 1,
    Stencil2D = 2
};

enum class StencilBoundary : std::uint8_t {
    ZeroNeumann = 0,
    Periodic = 1
};

enum class RkMethod : std::uint8_t {
    Dopri5 = 0,
    Tsit5 = 1
};

enum class StepController : std::uint8_t {
    Integral = 0,
    Pi = 1,
    PredictiveCapped = 2
};

struct Dual64 {
    double val{0.0};
    double dot{0.0};
};

struct RhsAstSpec {
    DomainMode domain_mode{DomainMode::Ode};
    StencilBoundary lap1d_boundary{StencilBoundary::ZeroNeumann};
    std::size_t num_components{0u};   /* 1..256: ODE dim or species per cell */
    std::size_t num_params{0u};       /* 0..256 */
    std::size_t grid_nx{1u};          /* >= 1 */
    std::size_t grid_ny{1u};          /* >= 1 */
    std::size_t max_ast_depth{kMaxAstDepth};
    std::size_t max_ast_tokens{kMaxAstTokens};   /* per-component expression cap */
    std::size_t max_components{kMaxComponents};
    std::vector<std::string> expressions;        /* size == num_components */
};

enum class NodeKind : std::uint8_t {
    Literal = 0,
    Time,
    StateRef,       /* index = component c (0 <= c < num_components) */
    ParamRef,       /* index = parameter k (0 <= k < num_params) */
    Lap1DNeumann,   /* index = component c (Stencil1D only; unscaled 3-pt stencil) */
    Lap1DPeriodic,  /* index = component c (Stencil1D only; unscaled 3-pt stencil) */
    Lap2DNeumann,   /* index = component c (Stencil2D only; unscaled 5-pt stencil) */
    Lap2DPeriodic,  /* index = component c (Stencil2D only; unscaled 5-pt stencil) */
    Neg,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Sin,
    Cos,
    Tan,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Sinh,
    Cosh,
    Abs,
    Min,
    Max
};

/*
 * Typed AST node with zero raw string fields.
 * Structural invariant: caller text can never pass through to CUDA source emission.
 */
struct AstNode {
    NodeKind kind{NodeKind::Literal};
    std::uint32_t lhs{0u};
    std::uint32_t rhs{0u};
    std::uint32_t index{0u};
    double literal{0.0};
};

struct RhsAstProgram {
    DomainMode domain_mode{DomainMode::Ode};
    StencilBoundary lap1d_boundary{StencilBoundary::ZeroNeumann};
    std::size_t num_components{0u};
    std::size_t num_params{0u};
    std::size_t max_depth_seen{0u};
    std::size_t max_tokens_seen{0u};
    std::size_t total_tokens{0u};
    std::vector<AstNode> nodes;
    std::vector<std::uint32_t> roots;
    std::uint64_t canonical_digest64{0u};
};

struct AstTrajectoryConfig {
    RkMethod method{RkMethod::Dopri5};
    StepController controller{StepController::PredictiveCapped};
    double rtol{1.0e-8};
    double atol{1.0e-10};
    double initial_step{0.0};
    double min_step{1.0e-15};
    double max_step{1.0e30};
    double safety{0.9};
    double min_factor{0.2};
    double max_factor{5.0};
    double reject_max_factor{0.5};
    std::uint64_t max_attempts{100000u};
    bool fixed_step{false};
};

struct AstTrajectoryStats {
    double last_t{0.0};
    double last_h{0.0};
    double last_wrms{0.0};
    std::uint64_t accepted_steps{0u};
    std::uint64_t rejected_steps{0u};
    std::uint64_t rhs_evals{0u};
    std::uint64_t next_output_idx{0u};
    mosaic_status status{MOSAIC_OK};
};

/*
 * Strict allowlist parser and validator for mathematical ODE/PDE expressions.
 *
 * Allowed grammar:
 *   expr    := term (('+' | '-') term)*
 *   term    := unary (('*' | '/') unary)*
 *   unary   := ('+' | '-') unary | power
 *   power   := primary ('^' unary)?
 *   primary := literal | 't' | state_ref | param_ref | func_call | '(' expr ')'
 *
 * - state_ref:
 *     Ode mode:       y[i] or u_i  (0 <= i < num_components, no leading zero on multi-digit index)
 *     Stencil1D/2D:   u[c], y[c], or u_c (0 <= c < num_components)
 * - param_ref:        p[k] (0 <= k < num_params)
 * - 1-arg math funcs: sin, cos, tan, exp, log, sqrt, tanh, sinh, cosh, abs
 * - 2-arg math funcs: pow, min, max
 * - stencil funcs (unscaled discrete Laplacians; multiply by p[k] = D / dx^2 as needed):
 *     Stencil1D: lap1d(c) (uses lap1d_boundary), lap1d_neumann(c), lap1d_periodic(c)
 *     Stencil2D: lap2d_neumann(c), lap2d_periodic(c)
 *
 * Rejects fail-closed with MOSAIC_INVALID_ARGUMENT on any `; # { } \ " ' -> ::`, block/line comments,
 * pointer/bitwise/comparison/assignment/ternary/modulo ops, unknown identifiers/functions,
 * hex/suffix/non-finite literals, embedded NUL or non-ASCII bytes, OOB indices, arity errors,
 * AST/parse depth > 64, per-expression tokens > 4096, or components > 256.
 */
mosaic_status parse_and_validate(
    const RhsAstSpec &spec,
    RhsAstProgram &out,
    std::string &err);

/* Emits canonical --fmad=false-compatible FP64 RHS & Dual64 JVP CUDA device functions
 * strictly from typed AST nodes. Never echoes raw caller text. */
std::string emit_cuda_device_functions(const RhsAstProgram &program);

/* Emits complete self-contained NVRTC CUDA translation unit (zero external headers)
 * containing RHS, Dual64 JVP, and single-block adaptive DOPRI5/TSIT5 trajectory kernels. */
std::string emit_cuda_kernel_unit(const RhsAstProgram &program);

/*
 * Dual64 non-differentiable / boundary conventions (identical on CPU and CUDA):
 * - sqrt(u): u' / (2 * sqrt(u)) -> non-finite at u <= 0 (MOSAIC_NUMERICAL_FAILURE).
 * - log(u):  u' / u             -> non-finite at u <= 0 (MOSAIC_NUMERICAL_FAILURE).
 * - div(a,b): q = a.val / b.val; dot = (a.dot - q * b.dot) / b.val -> non-finite at b == 0.
 * - tan(u):  c = cos(u); dot = (u' / c) / c -> non-finite at c == 0.
 * - pow(a,b): when b.dot == 0, handles b == 0, 1, 2, 3 and general b * pow(a.val, b - 1) * a.dot
 *             so negative bases with integer exponents differentiate cleanly; when b.dot != 0,
 *             requires a.val > 0 (else NaN -> MOSAIC_NUMERICAL_FAILURE).
 * - abs(u):  symmetric subgradient 0.0 at u == 0; NaN propagated.
 * - min/max: left branch derivative on tie (u == v); NaN propagated.
 */
mosaic_status eval_rhs_cpu(
    const RhsAstProgram &program,
    double t,
    const double *y,
    std::size_t y_len,
    const double *params,
    std::size_t params_len,
    std::size_t nx,
    std::size_t ny,
    double *out_f) noexcept;

mosaic_status eval_jvp_cpu(
    const RhsAstProgram &program,
    double t,
    const double *y,
    const double *v,
    std::size_t y_len,
    const double *params,
    std::size_t params_len,
    std::size_t nx,
    std::size_t ny,
    double *out_f_opt,
    double *out_jv) noexcept;

/* Validates total state dimension against mode, grid extents, and kMaxStateDim. */
bool validate_domain_dims(
    DomainMode mode,
    std::size_t num_components,
    std::size_t nx,
    std::size_t ny,
    std::size_t &out_dim) noexcept;

/* Deterministic CPU adaptive/fixed DOPRI5/TSIT5 trajectory solver using eval_rhs_cpu. */
mosaic_status solve_trajectory_cpu(
    const RhsAstProgram &program,
    const AstTrajectoryConfig &cfg,
    const double *y0,
    std::size_t y_len,
    const double *params,
    std::size_t params_len,
    std::size_t nx,
    std::size_t ny,
    const double *t_schedule,
    std::size_t n_outputs,
    double *traj_out,
    AstTrajectoryStats &stats_out) noexcept;

}  // namespace mosaic_ode::ast

#endif  /* MOSAIC_ODE_RHS_AST_HPP */
