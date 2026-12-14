#include "mosaic_ode/poly_backbone.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace mosaic_ode {
namespace {

constexpr double kLawsonC[7] = {
    0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0};

constexpr double kLawsonA[7][7] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0},
    {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0},
    {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0, 0.0},
    {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0},
};

constexpr double kLawsonErrW[7] = {
    71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0,
    -1.0 / 40.0};

[[nodiscard]] inline std::size_t tri_slot(std::size_t i, std::size_t j) noexcept {
    return i * (i + 1) / 2 + j;
}

[[nodiscard]] bool all_finite(const double *v, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

void dense_matmul(const double *A, const double *B, double *C, std::size_t k) noexcept {
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            double s = 0.0;
            for (std::size_t p = 0; p < k; ++p) {
                s += A[i * k + p] * B[p * k + j];
            }
            C[i * k + j] = s;
        }
    }
}

[[nodiscard]] mosaic_status small_dense_lu_solve_multi(
    double *A, double *B, std::size_t *pivots, std::size_t k) noexcept {
    for (std::size_t i = 0; i < k; ++i) pivots[i] = i;
    for (std::size_t col = 0; col < k; ++col) {
        std::size_t p = col;
        double max_val = std::abs(A[col * k + col]);
        for (std::size_t r = col + 1; r < k; ++r) {
            const double v = std::abs(A[r * k + col]);
            if (v > max_val) {
                max_val = v;
                p = r;
            }
        }
        if (!(max_val > 0.0) || !std::isfinite(max_val)) {
            return MOSAIC_NUMERICAL_FAILURE;
        }
        pivots[col] = p;
        if (p != col) {
            for (std::size_t j = 0; j < k; ++j) {
                std::swap(A[col * k + j], A[p * k + j]);
                std::swap(B[col * k + j], B[p * k + j]);
            }
        }
        const double diag = A[col * k + col];
        for (std::size_t r = col + 1; r < k; ++r) {
            const double mult = A[r * k + col] / diag;
            A[r * k + col] = mult;
            if (mult != 0.0) {
                for (std::size_t j = col + 1; j < k; ++j) {
                    A[r * k + j] -= mult * A[col * k + j];
                }
                for (std::size_t j = 0; j < k; ++j) {
                    B[r * k + j] -= mult * B[col * k + j];
                }
            }
        }
    }
    for (std::size_t col = k; col-- > 0;) {
        const double diag = A[col * k + col];
        for (std::size_t j = 0; j < k; ++j) {
            double s = B[col * k + j];
            for (std::size_t r = col + 1; r < k; ++r) {
                s -= A[col * k + r] * B[r * k + j];
            }
            B[col * k + j] = s / diag;
        }
    }
    return MOSAIC_OK;
}

}  // namespace

// ============================================================================
// DampedRotationFlow
// ============================================================================
mosaic_status DampedRotationFlow::configure(
    const DampedRotationBlock *blocks, std::size_t n_blocks) {
    groups_.clear();
    indices_.clear();
    if (blocks == nullptr || n_blocks == 0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    indices_.reserve(n_blocks);
    for (std::size_t i = 0; i < n_blocks; ++i) {
        const double d = blocks[i].damping;
        const double w = blocks[i].frequency;
        if (!std::isfinite(d) || d < 0.0 || !std::isfinite(w)) {
            groups_.clear();
            indices_.clear();
            return MOSAIC_INVALID_ARGUMENT;
        }
        const DampedRotationBlock canon{d == 0.0 ? 0.0 : d, w == 0.0 ? 0.0 : w};
        const auto d_bits = std::bit_cast<std::uint64_t>(canon.damping);
        const auto w_bits = std::bit_cast<std::uint64_t>(canon.frequency);
        std::size_t group_id = groups_.size();
        for (std::size_t g = 0; g < groups_.size(); ++g) {
            if (std::bit_cast<std::uint64_t>(groups_[g].damping) == d_bits &&
                std::bit_cast<std::uint64_t>(groups_[g].frequency) == w_bits) {
                group_id = g;
                break;
            }
        }
        if (group_id == groups_.size()) {
            groups_.push_back(canon);
        }
        indices_.push_back(group_id);
    }
    return MOSAIC_OK;
}

mosaic_status DampedRotationFlow::compute_factor_scaled(
    DampedRotationBlock block,
    double h,
    double fraction,
    DampedRotationFactor *out) noexcept {
    if (out == nullptr || !std::isfinite(h) || h < 0.0 || !std::isfinite(fraction)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (fraction == 0.0) {
        *out = {1.0, 0.0, 1.0};
        return MOSAIC_OK;
    }
    const double full_damp = block.damping * h;
    const double exponent = std::isfinite(full_damp) ? (-full_damp * fraction)
                                                     : (-block.damping * (h * fraction));
    if (exponent < -1500.0) {
        *out = {0.0, 0.0, 1.0};
        return MOSAIC_OK;
    }
    const double full_phase = block.frequency * h;
    const double phase = std::isfinite(full_phase) ? (full_phase * fraction)
                                                   : (block.frequency * (h * fraction));
    if (!std::isfinite(phase)) {
        return MOSAIC_NUMERICAL_FAILURE;
    }
    const double s = std::sin(phase);
    const double c = std::cos(phase);
    if (exponent < -700.0) {
        *out = {c, s, std::exp(0.5 * exponent)};
    } else {
        const double damp = std::exp(exponent);
        *out = {damp * c, damp * s, 1.0};
    }
    return MOSAIC_OK;
}

void DampedRotationFlow::apply_factor(
    DampedRotationFactor f, double x, double z, double *ox, double *oz) noexcept {
    if (f.scale_half != 1.0) {
        x = (x * f.scale_half) * f.scale_half;
        z = (z * f.scale_half) * f.scale_half;
    }
    *ox = f.c * x - f.s * z;
    *oz = f.s * x + f.c * z;
}

mosaic_status DampedRotationFlow::apply_generator(const double *x, double *out) const noexcept {
    if (x == nullptr || out == nullptr || indices_.empty()) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t k = 0; k < indices_.size(); ++k) {
        const DampedRotationBlock &b = groups_[indices_[k]];
        const double x0 = x[2 * k];
        const double x1 = x[2 * k + 1];
        out[2 * k] = -b.damping * x0 - b.frequency * x1;
        out[2 * k + 1] = b.frequency * x0 - b.damping * x1;
    }
    return all_finite(out, dimension()) ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status DampedRotationFlow::apply_exp(double dt, const double *x, double *out) const noexcept {
    if (x == nullptr || out == nullptr || indices_.empty() || !std::isfinite(dt) || dt < 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t k = 0; k < indices_.size(); ++k) {
        DampedRotationFactor f{};
        const mosaic_status st = compute_factor_scaled(groups_[indices_[k]], dt, 1.0, &f);
        if (st != MOSAIC_OK) return st;
        apply_factor(f, x[2 * k], x[2 * k + 1], &out[2 * k], &out[2 * k + 1]);
    }
    return all_finite(out, dimension()) ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

// ============================================================================
// LawsonDopri5Solver
// ============================================================================
mosaic_status LawsonDopri5Solver::configure(
    const DampedRotationFlow &flow,
    const mosaic_system_vtable_v2 &residual_system,
    void *residual_ctx,
    const double *y0,
    double t0,
    double t_final,
    const AdaptiveStepConfig &config,
    const mosaic_system_vtable_v2 *full_rhs_verifier,
    void *full_rhs_ctx,
    double consistency_tol) {
    initialized_ = false;
    if (flow.dimension() == 0 || residual_system.abi_version != MOSAIC_ODE_ABI_VERSION ||
        residual_system.dimension != flow.dimension() || residual_system.rhs == nullptr ||
        y0 == nullptr || !std::isfinite(t0) || !std::isfinite(t_final) || !(t_final > t0) ||
        !all_finite(y0, flow.dimension()) || !std::isfinite(consistency_tol) ||
        consistency_tol < 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }

    flow_ = flow;
    residual_sys_ = residual_system;
    residual_ctx_ = residual_ctx;
    config_ = config;
    dim_ = flow.dimension();
    t_ = t0;
    t_final_ = t_final;

    y_.assign(y0, y0 + dim_);
    y_trial_.assign(dim_, 0.0);
    stage_state_.assign(dim_, 0.0);
    err_.assign(dim_, 0.0);
    stages_.assign(7 * dim_, 0.0);
    verify_scratch_a_.assign(dim_, 0.0);
    verify_scratch_b_.assign(dim_, 0.0);
    factors_.assign(flow_.distinct_groups() * 28, DampedRotationFactor{});

    mosaic_work_counters_reset(&counters_);
    attempts_ = 0;
    stiff_shrink_events_ = 0;
    fsal_valid_ = false;

    // Optional original-operator consistency check (N02-A4): f_full(t0, y0) == A*y0 + N(t0, y0).
    if (full_rhs_verifier != nullptr) {
        if (full_rhs_verifier->rhs == nullptr || full_rhs_verifier->dimension != dim_) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        mosaic_status st = flow_.apply_generator(y_.data(), verify_scratch_a_.data());
        if (st != MOSAIC_OK) return st;
        st = residual_sys_.rhs(residual_ctx_, t0, y_.data(), dim_, stages_.data());
        if (st != MOSAIC_OK) return st;
        st = full_rhs_verifier->rhs(full_rhs_ctx, t0, y_.data(), dim_, verify_scratch_b_.data());
        if (st != MOSAIC_OK) return st;
        double max_diff = 0.0;
        double max_full = 0.0;
        for (std::size_t k = 0; k < dim_; ++k) {
            const double sum = verify_scratch_a_[k] + stages_[k];
            max_diff = std::max(max_diff, std::abs(verify_scratch_b_[k] - sum));
            max_full = std::max(max_full, std::abs(verify_scratch_b_[k]));
        }
        if (!std::isfinite(max_diff) || max_diff > consistency_tol * (1.0 + max_full)) {
            return MOSAIC_UNSUPPORTED_CAPABILITY;
        }
        // We already evaluated N(t0, y0) into stages_[0..dim]; charge 1 RHS eval and mark FSAL valid.
        counters_.rhs_evals += 1;
        fsal_valid_ = true;
    }

    const double span = t_final_ - t_;
    double h0 = config_.initial_step > 0.0 ? config_.initial_step : std::min(1.0e-2, 0.1 * span);
    proposed_h_ = std::min(std::min(h0, config_.max_step), span);
    initialized_ = true;
    return MOSAIC_OK;
}

mosaic_status LawsonDopri5Solver::evaluate_trial(double h) noexcept {
    const std::size_t ng = flow_.distinct_groups();
    for (std::size_t g = 0; g < ng; ++g) {
        const DampedRotationBlock b = flow_.group(g);
        for (std::size_t i = 0; i < 7; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                const mosaic_status st = DampedRotationFlow::compute_factor_scaled(
                    b, h, kLawsonC[i] - kLawsonC[j], &factors_[g * 28 + tri_slot(i, j)]);
                if (st != MOSAIC_OK) return st;
            }
        }
    }

    GuardedSystemInvoker invoker(
        &residual_sys_, residual_ctx_, MOSAIC_DERIV_FORBIDDEN, MOSAIC_DERIV_MODE_FUNCTION_ONLY,
        &counters_);
    if (!fsal_valid_) {
        const mosaic_status st = invoker.eval_rhs(t_, y_.data(), stages_.data());
        if (st != MOSAIC_OK) return st;
        if (!all_finite(stages_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;
        fsal_valid_ = true;
    }

    const std::size_t nb = flow_.num_blocks();
    for (std::size_t i = 1; i < 7; ++i) {
        for (std::size_t k = 0; k < nb; ++k) {
            const std::size_t g = flow_.block_group(k);
            DampedRotationFlow::apply_factor(
                factors_[g * 28 + tri_slot(i, 0)], y_[2 * k], y_[2 * k + 1],
                &stage_state_[2 * k], &stage_state_[2 * k + 1]);
        }
        for (std::size_t j = 0; j < i; ++j) {
            const double aij = kLawsonA[i][j];
            if (aij == 0.0) continue;
            const double *kj = stages_.data() + j * dim_;
            for (std::size_t k = 0; k < nb; ++k) {
                const std::size_t g = flow_.block_group(k);
                double ox = 0.0, oz = 0.0;
                DampedRotationFlow::apply_factor(
                    factors_[g * 28 + tri_slot(i, j)],
                    h * kj[2 * k],
                    h * kj[2 * k + 1],
                    &ox,
                    &oz);
                stage_state_[2 * k] += aij * ox;
                stage_state_[2 * k + 1] += aij * oz;
            }
        }
        if (!all_finite(stage_state_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;
        const double ti = (i >= 5) ? (t_ + h) : (t_ + kLawsonC[i] * h);
        const mosaic_status st = invoker.eval_rhs(ti, stage_state_.data(), stages_.data() + i * dim_);
        if (st != MOSAIC_OK) return st;
        if (!all_finite(stages_.data() + i * dim_, dim_)) return MOSAIC_NUMERICAL_FAILURE;
        if (i == 6) {
            std::memcpy(y_trial_.data(), stage_state_.data(), dim_ * sizeof(double));
        }
    }

    // Embedded error at endpoint: sum_j err_w[j] * exp((1 - c_j) * h * A) * (h * k_j)
    std::fill(err_.begin(), err_.end(), 0.0);
    for (std::size_t j = 0; j < 7; ++j) {
        const double ew = kLawsonErrW[j];
        if (ew == 0.0) continue;
        const double *kj = stages_.data() + j * dim_;
        for (std::size_t k = 0; k < nb; ++k) {
            const std::size_t g = flow_.block_group(k);
            double ox = 0.0, oz = 0.0;
            DampedRotationFlow::apply_factor(
                factors_[g * 28 + tri_slot(6, j)],
                h * kj[2 * k],
                h * kj[2 * k + 1],
                &ox,
                &oz);
            err_[2 * k] += ew * ox;
            err_[2 * k + 1] += ew * oz;
        }
    }
    return all_finite(err_.data(), dim_) ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status LawsonDopri5Solver::step_fixed(double h) noexcept {
    if (!initialized_ || !std::isfinite(h) || h <= 0.0 || !(t_ + h > t_)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    ++attempts_;
    const mosaic_status st = evaluate_trial(h);
    if (st != MOSAIC_OK) return st;
    std::memcpy(y_.data(), y_trial_.data(), dim_ * sizeof(double));
    std::memcpy(stages_.data(), stages_.data() + 6 * dim_, dim_ * sizeof(double));
    fsal_valid_ = true;
    t_ += h;
    counters_.accepted_steps += 1;
    return MOSAIC_OK;
}

mosaic_status LawsonDopri5Solver::solve_to_end() noexcept {
    if (!initialized_) return MOSAIC_INVALID_ARGUMENT;
    while (t_ < t_final_) {
        if (attempts_ >= config_.max_attempts) return MOSAIC_RESOURCE_EXHAUSTED;
        double h = std::min(proposed_h_, t_final_ - t_);
        const bool clipped = (h == t_final_ - t_);
        if (h < config_.min_step || !(t_ + h > t_)) return MOSAIC_NUMERICAL_FAILURE;
        ++attempts_;
        const mosaic_status st = evaluate_trial(h);
        if (st != MOSAIC_OK) {
            counters_.rejected_steps += 1;
            proposed_h_ = h * config_.reject_max_factor;
            ++stiff_shrink_events_;
            continue;
        }
        long double sq_sum = 0.0L;
        for (std::size_t k = 0; k < dim_; ++k) {
            const double scale =
                config_.atol + config_.rtol * std::max(std::abs(y_[k]), std::abs(y_trial_[k]));
            const long double r = static_cast<long double>(err_[k]) / static_cast<long double>(scale);
            sq_sum += r * r;
        }
        const double err_norm = std::sqrt(static_cast<double>(sq_sum / static_cast<long double>(dim_)));
        if (std::isfinite(err_norm) && err_norm <= 1.0) {
            std::memcpy(y_.data(), y_trial_.data(), dim_ * sizeof(double));
            std::memcpy(stages_.data(), stages_.data() + 6 * dim_, dim_ * sizeof(double));
            fsal_valid_ = true;
            t_ = clipped ? t_final_ : (t_ + h);
            counters_.accepted_steps += 1;
            const double factor = (err_norm == 0.0)
                                      ? config_.max_factor
                                      : std::clamp(config_.safety * std::pow(err_norm, -0.2),
                                                   config_.min_factor, config_.max_factor);
            proposed_h_ = std::min(config_.max_step, h * factor);
        } else {
            counters_.rejected_steps += 1;
            ++stiff_shrink_events_;
            const double factor = std::isfinite(err_norm)
                                      ? std::clamp(config_.safety * std::pow(err_norm, -0.2),
                                                   config_.min_factor, config_.reject_max_factor)
                                      : config_.reject_max_factor;
            proposed_h_ = h * factor;
        }
    }
    return MOSAIC_OK;
}

// ============================================================================
// MagnusKrylovExpSolver
// ============================================================================
mosaic_status MagnusKrylovExpSolver::configure(std::size_t dimension, std::size_t max_krylov_dim) {
    configured_ = false;
    if (dimension == 0 || max_krylov_dim == 0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    dim_ = dimension;
    m_max_ = std::min(max_krylov_dim, dimension);
    const std::size_t kcap = m_max_ + 2;

    V_.assign((m_max_ + 1) * dim_, 0.0);
    H_.assign(kcap * kcap, 0.0);
    w_tmp_.assign(dim_, 0.0);
    tmp1_.assign(dim_, 0.0);
    tmp2_.assign(dim_, 0.0);
    tmp3_.assign(dim_, 0.0);

    M_scaled_.assign(kcap * kcap, 0.0);
    M2_.assign(kcap * kcap, 0.0);
    M4_.assign(kcap * kcap, 0.0);
    M6_.assign(kcap * kcap, 0.0);
    U_pade_.assign(kcap * kcap, 0.0);
    V_pade_.assign(kcap * kcap, 0.0);
    N_pade_.assign(kcap * kcap, 0.0);
    D_pade_.assign(kcap * kcap, 0.0);
    E_out_.assign(kcap * kcap, 0.0);
    E_tmp_.assign(kcap * kcap, 0.0);
    pade_pivots_.assign(kcap, 0);
    configured_ = true;
    return MOSAIC_OK;
}

// Computes E_out_ = exp(H_[0..k, 0..k]) in-place via scaling & squaring Pade(6,6) (zero alloc).
mosaic_status MagnusKrylovExpSolver::pade66_expm(std::size_t k) noexcept {
    // Higham [6/6] integer-scaled coefficients (denom 665280)
    constexpr double b0 = 665280.0;
    constexpr double b1 = 332640.0;
    constexpr double b2 = 75600.0;
    constexpr double b3 = 10080.0;
    constexpr double b4 = 840.0;
    constexpr double b5 = 42.0;
    constexpr double b6 = 1.0;

    double inf_norm = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        double row_sum = 0.0;
        for (std::size_t j = 0; j < k; ++j) {
            row_sum += std::abs(H_[i * k + j]);
        }
        inf_norm = std::max(inf_norm, row_sum);
    }
    if (!std::isfinite(inf_norm)) return MOSAIC_NUMERICAL_FAILURE;

    int squarings = 0;
    if (inf_norm > 0.25) {
        squarings = std::max(0, static_cast<int>(std::ceil(std::log2(inf_norm / 0.25))));
    }
    const double inv_scale = std::ldexp(1.0, -squarings);
    for (std::size_t i = 0; i < k * k; ++i) {
        M_scaled_[i] = H_[i] * inv_scale;
    }

    dense_matmul(M_scaled_.data(), M_scaled_.data(), M2_.data(), k);
    dense_matmul(M2_.data(), M2_.data(), M4_.data(), k);
    dense_matmul(M4_.data(), M2_.data(), M6_.data(), k);

    // U_inner = b5*M4 + b3*M2 + b1*I; U = M_scaled * U_inner
    // V = b6*M6 + b4*M4 + b2*M2 + b0*I
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            const std::size_t idx = i * k + j;
            const double eye = (i == j) ? 1.0 : 0.0;
            E_tmp_[idx] = b5 * M4_[idx] + b3 * M2_[idx] + b1 * eye;
            V_pade_[idx] = b6 * M6_[idx] + b4 * M4_[idx] + b2 * M2_[idx] + b0 * eye;
        }
    }
    dense_matmul(M_scaled_.data(), E_tmp_.data(), U_pade_.data(), k);

    for (std::size_t i = 0; i < k * k; ++i) {
        D_pade_[i] = V_pade_[i] - U_pade_[i];
        N_pade_[i] = V_pade_[i] + U_pade_[i];
    }
    const mosaic_status st = small_dense_lu_solve_multi(D_pade_.data(), N_pade_.data(), pade_pivots_.data(), k);
    if (st != MOSAIC_OK) return st;

    std::memcpy(E_out_.data(), N_pade_.data(), k * k * sizeof(double));
    for (int s = 0; s < squarings; ++s) {
        dense_matmul(E_out_.data(), E_out_.data(), E_tmp_.data(), k);
        std::memcpy(E_out_.data(), E_tmp_.data(), k * k * sizeof(double));
    }
    return all_finite(E_out_.data(), k * k) ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status MagnusKrylovExpSolver::expm_action(
    mosaic_linop_mv_fn matvec,
    void *ctx,
    double t_eval,
    double dt,
    const double *v,
    double *out,
    double tol,
    mosaic_work_counters *counters,
    CpuLinearWorkBreakdown *breakdown) noexcept {
    if (!configured_ || matvec == nullptr || v == nullptr || out == nullptr ||
        !std::isfinite(dt) || !std::isfinite(tol) || tol <= 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    double beta_sq = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) beta_sq += v[i] * v[i];
    const double beta = std::sqrt(beta_sq);
    if (!std::isfinite(beta)) return MOSAIC_NUMERICAL_FAILURE;
    if (beta == 0.0 || dt == 0.0) {
        std::memcpy(out, v, dim_ * sizeof(double));
        return MOSAIC_OK;
    }

    for (std::size_t i = 0; i < dim_; ++i) V_[i] = v[i] / beta;
    const std::size_t kcap = m_max_ + 1;
    std::fill(H_.begin(), H_.begin() + kcap * kcap, 0.0);

    std::size_t m = 0;
    bool invariant = false;
    for (std::size_t j = 0; j < m_max_; ++j) {
        const mosaic_status st = matvec(ctx, t_eval, V_.data() + j * dim_, dim_, w_tmp_.data());
        if (st != MOSAIC_OK) return st;
        if (counters != nullptr) {
            counters->jvp_evals += 1;
            counters->krylov_iterations += 1;
        }
        if (breakdown != nullptr) {
            breakdown->phi_krylov_vectors += 1;
        }
        // Double-reorthogonalized MGS
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t i = 0; i <= j; ++i) {
                double dot = 0.0;
                const double *vi = V_.data() + i * dim_;
                for (std::size_t k = 0; k < dim_; ++k) dot += vi[k] * w_tmp_[k];
                H_[i * kcap + j] += dot;
                for (std::size_t k = 0; k < dim_; ++k) w_tmp_[k] -= dot * vi[k];
                if (breakdown != nullptr) {
                    breakdown->orthogonalization_inner_products += 1;
                    breakdown->orthogonalization_vector_updates += 1;
                }
            }
        }
        double h_next_sq = 0.0;
        for (std::size_t k = 0; k < dim_; ++k) h_next_sq += w_tmp_[k] * w_tmp_[k];
        const double h_next = std::sqrt(h_next_sq);
        m = j + 1;
        if (h_next <= 1.0e-14 * (1.0 + beta)) {
            invariant = true;
            break;
        }
        H_[(j + 1) * kcap + j] = h_next;
        for (std::size_t k = 0; k < dim_; ++k) V_[(j + 1) * dim_ + k] = w_tmp_[k] / h_next;
    }

    // Compactly pack dt * H[0..m, 0..m] into H_[0..m*m]
    const std::size_t k = invariant ? m : (m + 1);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            M_scaled_[i * k + j] = (j < m) ? (dt * H_[i * kcap + j]) : 0.0;
        }
    }
    std::memcpy(H_.data(), M_scaled_.data(), k * k * sizeof(double));
    const mosaic_status pst = pade66_expm(k);
    if (pst != MOSAIC_OK) return pst;
    if (breakdown != nullptr) breakdown->phi_projected_exponentials += 1;

    std::fill(out, out + dim_, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        const double coeff = beta * E_out_[i * k + 0];
        const double *vi = V_.data() + i * dim_;
        for (std::size_t r = 0; r < dim_; ++r) {
            out[r] += coeff * vi[r];
        }
    }
    return all_finite(out, dim_) ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status MagnusKrylovExpSolver::phi1_action(
    mosaic_linop_mv_fn matvec,
    void *ctx,
    double t_eval,
    double dt,
    const double *w,
    double *out,
    double tol,
    mosaic_work_counters *counters,
    CpuLinearWorkBreakdown *breakdown) noexcept {
    if (!configured_ || matvec == nullptr || w == nullptr || out == nullptr ||
        !std::isfinite(dt) || !std::isfinite(tol) || tol <= 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    double beta_sq = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) beta_sq += w[i] * w[i];
    const double beta = std::sqrt(beta_sq);
    if (!std::isfinite(beta)) return MOSAIC_NUMERICAL_FAILURE;
    if (beta == 0.0 || dt == 0.0) {
        std::fill(out, out + dim_, 0.0);
        return MOSAIC_OK;
    }

    for (std::size_t i = 0; i < dim_; ++i) V_[i] = w[i] / beta;
    const std::size_t kcap = m_max_ + 2;
    std::fill(H_.begin(), H_.begin() + kcap * kcap, 0.0);

    std::size_t m = 0;
    for (std::size_t j = 0; j < m_max_; ++j) {
        const mosaic_status st = matvec(ctx, t_eval, V_.data() + j * dim_, dim_, w_tmp_.data());
        if (st != MOSAIC_OK) return st;
        if (counters != nullptr) {
            counters->jvp_evals += 1;
            counters->krylov_iterations += 1;
        }
        if (breakdown != nullptr) breakdown->phi_krylov_vectors += 1;
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t i = 0; i <= j; ++i) {
                double dot = 0.0;
                const double *vi = V_.data() + i * dim_;
                for (std::size_t k = 0; k < dim_; ++k) dot += vi[k] * w_tmp_[k];
                H_[i * kcap + j] += dot;
                for (std::size_t k = 0; k < dim_; ++k) w_tmp_[k] -= dot * vi[k];
                if (breakdown != nullptr) {
                    breakdown->orthogonalization_inner_products += 1;
                    breakdown->orthogonalization_vector_updates += 1;
                }
            }
        }
        double h_next_sq = 0.0;
        for (std::size_t k = 0; k < dim_; ++k) h_next_sq += w_tmp_[k] * w_tmp_[k];
        const double h_next = std::sqrt(h_next_sq);
        m = j + 1;
        if (h_next <= 1.0e-14 * (1.0 + beta)) break;
        H_[(j + 1) * kcap + j] = h_next;
        for (std::size_t k = 0; k < dim_; ++k) V_[(j + 1) * dim_ + k] = w_tmp_[k] / h_next;
    }

    // Augmented matrix [dt * H_m, e_1; 0, 0] of dimension k = m + 1
    const std::size_t k = m + 1;
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            double val = 0.0;
            if (i < m && j < m) {
                val = dt * H_[i * kcap + j];
            } else if (i == 0 && j == m) {
                val = 1.0;
            }
            M_scaled_[i * k + j] = val;
        }
    }
    std::memcpy(H_.data(), M_scaled_.data(), k * k * sizeof(double));
    const mosaic_status pst = pade66_expm(k);
    if (pst != MOSAIC_OK) return pst;
    if (breakdown != nullptr) breakdown->phi_projected_exponentials += 1;

    std::fill(out, out + dim_, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        const double coeff = dt * beta * E_out_[i * k + m];
        const double *vi = V_.data() + i * dim_;
        for (std::size_t r = 0; r < dim_; ++r) {
            out[r] += coeff * vi[r];
        }
    }
    return all_finite(out, dim_) ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

namespace {

struct Magnus4OpContext {
    mosaic_linop_mv_fn matvec;
    void *user_ctx;
    double t1;
    double t2;
    double h;
    double *tmp1;
    double *tmp2;
    double *tmp3;
};

mosaic_status magnus4_omega_mv(
    void *raw_ctx, double /*t_unused*/, const double *v, std::size_t dim, double *out) {
    auto *ctx = static_cast<Magnus4OpContext *>(raw_ctx);
    // tmp1 = A(t1) * v; tmp2 = A(t2) * v
    mosaic_status st = ctx->matvec(ctx->user_ctx, ctx->t1, v, dim, ctx->tmp1);
    if (st != MOSAIC_OK) return st;
    st = ctx->matvec(ctx->user_ctx, ctx->t2, v, dim, ctx->tmp2);
    if (st != MOSAIC_OK) return st;

    // tmp3 = A(t1) * (A(t2) * v)
    st = ctx->matvec(ctx->user_ctx, ctx->t1, ctx->tmp2, dim, ctx->tmp3);
    if (st != MOSAIC_OK) return st;
    // out = A(t2) * (A(t1) * v)
    st = ctx->matvec(ctx->user_ctx, ctx->t2, ctx->tmp1, dim, out);
    if (st != MOSAIC_OK) return st;

    // Omega4 * v = 0.5*h*(A1 v + A2 v) - (sqrt(3)/12)*h^2*(A1 A2 v - A2 A1 v)
    constexpr double kSqrt3Over12 = 0.14433756729740644;  // sqrt(3) / 12
    const double c1 = 0.5 * ctx->h;
    const double c2 = kSqrt3Over12 * ctx->h * ctx->h;
    for (std::size_t i = 0; i < dim; ++i) {
        out[i] = c1 * (ctx->tmp1[i] + ctx->tmp2[i]) - c2 * (ctx->tmp3[i] - out[i]);
    }
    return MOSAIC_OK;
}

}  // namespace

mosaic_status MagnusKrylovExpSolver::step_magnus4(
    mosaic_linop_mv_fn matvec,
    void *ctx,
    double t,
    double h,
    const double *y_in,
    double *y_out,
    double krylov_tol,
    mosaic_work_counters *counters,
    CpuLinearWorkBreakdown *breakdown) noexcept {
    if (!configured_ || matvec == nullptr || y_in == nullptr || y_out == nullptr ||
        !std::isfinite(t) || !std::isfinite(h) || h <= 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    constexpr double kHalfMinusSqrt3Over6 = 0.21132486540518713;  // 1/2 - sqrt(3)/6
    constexpr double kHalfPlusSqrt3Over6 = 0.7886751345948129;    // 1/2 + sqrt(3)/6
    Magnus4OpContext op_ctx{
        matvec, ctx, t + kHalfMinusSqrt3Over6 * h, t + kHalfPlusSqrt3Over6 * h, h,
        tmp1_.data(), tmp2_.data(), tmp3_.data()};
    const mosaic_status st = expm_action(
        magnus4_omega_mv, &op_ctx, t, 1.0, y_in, y_out, krylov_tol, counters, breakdown);
    if (st == MOSAIC_OK && counters != nullptr) {
        counters->accepted_steps += 1;
    }
    return st;
}

}  // namespace mosaic_ode
