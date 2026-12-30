#include "mosaic_ode/poly_backbone.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mosaic_ode {
namespace {

// Exact Gear Nordsieck update vectors l^(q) normalized so l_0 = 1 (verified exact on degree-q polynomials).
constexpr double kGearL[6][6] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {1.0, 1.0, 0.0, 0.0, 0.0, 0.0},
    {1.0, 3.0 / 2.0, 1.0 / 2.0, 0.0, 0.0, 0.0},
    {1.0, 11.0 / 6.0, 1.0, 1.0 / 6.0, 0.0, 0.0},
    {1.0, 25.0 / 12.0, 35.0 / 24.0, 5.0 / 12.0, 1.0 / 24.0, 0.0},
    {1.0, 137.0 / 60.0, 15.0 / 8.0, 17.0 / 24.0, 1.0 / 8.0, 1.0 / 120.0},
};

// Exact Shampine/CVODE LTE constants: 1 / ((q + 1) * gamma_q)
constexpr double kBdfErrConst[6] = {
    1.0,
    1.0 / 2.0,
    2.0 / 9.0,
    3.0 / 22.0,
    12.0 / 125.0,
    10.0 / 137.0,
};

// Exact unsigned Stirling first-kind conversion from backward differences nabla^m y_n to Nordsieck Z_k:
// Z_k = sum_{m=k}^q kStirlingConv[m][k] * nabla^m y_n
constexpr double kStirlingConv[6][6] = {
    {1.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.0, 1.0, 0.0, 0.0, 0.0, 0.0},
    {0.0, 1.0 / 2.0, 1.0 / 2.0, 0.0, 0.0, 0.0},
    {0.0, 1.0 / 3.0, 1.0 / 2.0, 1.0 / 6.0, 0.0, 0.0},
    {0.0, 1.0 / 4.0, 11.0 / 24.0, 1.0 / 4.0, 1.0 / 24.0, 0.0},
    {0.0, 1.0 / 5.0, 5.0 / 12.0, 7.0 / 24.0, 1.0 / 12.0, 1.0 / 120.0},
};

constexpr double kRk5C[7] = {0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0};
constexpr double kRk5A[7][7] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0},
    {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0},
    {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0, 0.0},
    {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0},
};

[[nodiscard]] bool all_finite(const double *v, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

}  // namespace

mosaic_status BdfNordsieckWorkspace::configure(
    const mosaic_system_vtable_v2 &system,
    void *ctx,
    mosaic_derivative_policy derivative_policy,
    const double *y0,
    double t0,
    double t_final,
    const BdfConfig &config,
    const double *atol_vector) {
    initialized_ = false;
    if (system.abi_version != MOSAIC_ODE_ABI_VERSION || system.dimension == 0 ||
        system.rhs == nullptr || y0 == nullptr || !std::isfinite(t0) || !std::isfinite(t_final) ||
        !(t_final > t0) || !all_finite(y0, system.dimension) ||
        config.min_order < 1 || config.max_order > 5 || config.min_order > config.max_order ||
        config.max_newton_iters <= 0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (system.system_scope != MOSAIC_SYSTEM_ODE_IDENTITY_MASS) {
        return MOSAIC_UNSUPPORTED_CAPABILITY;
    }
    // Zero-callback derivative permission gate BEFORE allocations/callbacks (N02-A4).
    if (derivative_policy == MOSAIC_DERIV_FORBIDDEN) {
        return MOSAIC_PERMISSION_DENIED;
    }
    if (derivative_policy == MOSAIC_DERIV_PROVIDED_ONLY) {
        if (config.use_banded_lu) {
            if (system.jacobian_banded == nullptr && system.jacobian_dense == nullptr) {
                return MOSAIC_PERMISSION_DENIED;
            }
        } else if (system.jacobian_dense == nullptr) {
            return MOSAIC_PERMISSION_DENIED;
        }
    }

    system_ = system;
    ctx_ = ctx;
    deriv_policy_ = derivative_policy;
    config_ = config;
    dim_ = system.dimension;
    lower_bw_ = system.lower_bandwidth;
    upper_bw_ = system.upper_bandwidth;

    if (atol_vector != nullptr) {
        atol_vec_.assign(atol_vector, atol_vector + dim_);
    } else {
        atol_vec_.assign(dim_, config_.adaptive.atol);
    }

    Z_.assign(6 * dim_, 0.0);
    Z_pred_.assign(6 * dim_, 0.0);
    Z_saved_.assign(6 * dim_, 0.0);
    last_Z_.assign(6 * dim_, 0.0);
    last_y0_.assign(dim_, 0.0);
    last_f0_.assign(dim_, 0.0);
    delta_.assign(dim_, 0.0);
    d_step_.assign(dim_, 0.0);
    y_iter_.assign(dim_, 0.0);
    f_iter_.assign(dim_, 0.0);
    rhs_buf_.assign(dim_, 0.0);
    prev_delta_.assign(dim_, 0.0);
    fd_y_buf_.assign(dim_, 0.0);
    fd_f_buf_.assign(dim_, 0.0);
    pivots_.assign(dim_, 0);
    rk_stages_.assign(7 * dim_, 0.0);
    rk_pts_.assign(6 * dim_, 0.0);
    rk_tmp_.assign(dim_, 0.0);

    if (config_.use_banded_lu && system_.has_banded_structure) {
        jac_band_.assign(dim_ * (lower_bw_ + upper_bw_ + 1), 0.0);
        lu_band_.assign(dim_ * (2 * lower_bw_ + upper_bw_ + 1), 0.0);
        if (system_.jacobian_banded == nullptr) {
            jac_dense_.assign(dim_ * dim_, 0.0);
        }
    } else {
        config_.use_banded_lu = false;
        jac_dense_.assign(dim_ * dim_, 0.0);
        lu_dense_.assign(dim_ * dim_, 0.0);
    }

    std::memcpy(Z_.data(), y0, dim_ * sizeof(double));
    std::memcpy(last_y0_.data(), y0, dim_ * sizeof(double));
    t_ = t0;
    t_final_ = t_final;
    last_t0_ = t0;
    last_t1_ = t0;
    last_h_ = 0.0;
    const double span = t_final_ - t_;
    double h0 = config_.adaptive.initial_step > 0.0
                    ? config_.adaptive.initial_step
                    : std::min(1.0e-4, 0.01 * span);
    h_cur_ = std::min(std::min(h0, config_.adaptive.max_step), span);
    h_lu_ = 0.0;
    order_ = config_.min_order;
    last_order_ = order_;
    order_lu_ = 0;
    steps_at_order_ = 0;
    steps_since_jac_ = 0;
    consecutive_failures_ = 0;
    jac_valid_ = false;
    lu_valid_ = false;
    init_deriv_ready_ = false;
    has_last_step_ = false;
    completed_ = false;
    stopped_ = false;
    stop_status_ = MOSAIC_OK;
    schedule_.clear();
    epochs_ = {};
    next_schedule_idx_ = 1;
    attempts_ = 0;
    order_demotions_ = 0;
    last_jac_inf_norm_ = 0.0;
    has_jac_inf_norm_ = false;
    mosaic_work_counters_reset(&counters_);
    initialized_ = true;
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::configure_schedule(
    const mosaic_system_vtable_v2 &system,
    void *ctx,
    mosaic_derivative_policy derivative_policy,
    const double *y0,
    const double *schedule,
    std::size_t schedule_len,
    const BdfConfig &config,
    const double *atol_vector,
    SessionEpochs epochs) {
    initialized_ = false;
    if (schedule == nullptr || schedule_len < 2) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0; i < schedule_len; ++i) {
        if (!std::isfinite(schedule[i])) return MOSAIC_INVALID_ARGUMENT;
        if (i > 0 && !(schedule[i] > schedule[i - 1])) return MOSAIC_INVALID_ARGUMENT;
    }
    const mosaic_status st = configure(
        system, ctx, derivative_policy, y0, schedule[0], schedule[schedule_len - 1],
        config, atol_vector);
    if (st != MOSAIC_OK) return st;
    schedule_.assign(schedule, schedule + schedule_len);
    epochs_ = epochs;
    next_schedule_idx_ = 1;
    completed_ = false;
    stopped_ = false;
    stop_status_ = MOSAIC_OK;
    return MOSAIC_OK;
}

double BdfNordsieckWorkspace::compute_wrms(
    const double *vec, const double *y_a, const double *y_b) const noexcept {
    long double sq_sum = 0.0L;
    for (std::size_t k = 0; k < dim_; ++k) {
        const double scale =
            atol_vec_[k] + config_.adaptive.rtol * std::max(std::abs(y_a[k]), std::abs(y_b[k]));
        if (!(scale >= 0.0) || !std::isfinite(scale)) {
            return std::numeric_limits<double>::infinity();
        }
        if (scale == 0.0) {
            if (vec[k] != 0.0) return std::numeric_limits<double>::infinity();
        } else {
            const long double r = static_cast<long double>(vec[k]) / static_cast<long double>(scale);
            sq_sum += r * r;
        }
    }
    return std::sqrt(static_cast<double>(sq_sum / static_cast<long double>(dim_)));
}

void BdfNordsieckWorkspace::pascal_predict() noexcept {
    // In-place Pascal triangle update on Z_pred_ = P * Z_ (columns 0..order_).
    std::memcpy(Z_pred_.data(), Z_.data(), (order_ + 1) * dim_ * sizeof(double));
    for (int k = 1; k <= order_; ++k) {
        for (int j = order_; j >= k; --j) {
            double *dst = Z_pred_.data() + static_cast<std::size_t>(j - 1) * dim_;
            const double *src = Z_pred_.data() + static_cast<std::size_t>(j) * dim_;
            for (std::size_t i = 0; i < dim_; ++i) {
                dst[i] += src[i];
            }
        }
    }
}

void BdfNordsieckWorkspace::rescale_nordsieck(double r) noexcept {
    double r_pow = r;
    for (int k = 1; k <= order_; ++k) {
        double *col = Z_.data() + static_cast<std::size_t>(k) * dim_;
        for (std::size_t i = 0; i < dim_; ++i) {
            col[i] *= r_pow;
        }
        r_pow *= r;
    }
}

mosaic_status BdfNordsieckWorkspace::refresh_jacobian(
    double t, const double *y, GuardedSystemInvoker &invoker) noexcept {
    mosaic_status st = MOSAIC_OK;
    if (config_.use_banded_lu) {
        std::fill(jac_band_.begin(), jac_band_.end(), 0.0);
        if (system_.jacobian_banded != nullptr) {
            st = invoker.eval_jacobian_banded(t, y, jac_band_.data());
        } else if (system_.jacobian_dense != nullptr) {
            st = invoker.eval_jacobian_dense(t, y, jac_dense_.data());
            if (st == MOSAIC_OK) {
                const std::size_t jw = lower_bw_ + upper_bw_ + 1;
                for (std::size_t i = 0; i < dim_; ++i) {
                    const std::size_t j_lo = (i > lower_bw_) ? (i - lower_bw_) : 0;
                    const std::size_t j_hi = std::min(dim_ - 1, i + upper_bw_);
                    for (std::size_t j = j_lo; j <= j_hi; ++j) {
                        jac_band_[i * jw + (j + lower_bw_ - i)] = jac_dense_[i * dim_ + j];
                    }
                }
            }
        } else {
            return MOSAIC_PERMISSION_DENIED;
        }
    } else {
        if (system_.jacobian_dense != nullptr) {
            st = invoker.eval_jacobian_dense(t, y, jac_dense_.data());
        } else if (deriv_policy_ == MOSAIC_DERIV_ALLOW_FD) {
            st = invoker.eval_rhs(t, y, f_iter_.data());
            if (st != MOSAIC_OK) return st;
            st = invoker.eval_fd_jacobian_dense(
                t, y, f_iter_.data(), fd_y_buf_.data(), fd_f_buf_.data(), jac_dense_.data());
        } else {
            return MOSAIC_PERMISSION_DENIED;
        }
    }
    if (st != MOSAIC_OK) return st;
    double j_inf = 0.0;
    if (config_.use_banded_lu) {
        const std::size_t jw = lower_bw_ + upper_bw_ + 1;
        for (std::size_t r = 0; r < dim_; ++r) {
            const std::size_t j_lo = (r > lower_bw_) ? (r - lower_bw_) : 0;
            const std::size_t j_hi = std::min(dim_ - 1, r + upper_bw_);
            double row_sum = 0.0;
            for (std::size_t c = j_lo; c <= j_hi; ++c) {
                row_sum += std::abs(jac_band_[r * jw + (c + lower_bw_ - r)]);
            }
            j_inf = std::max(j_inf, row_sum);
        }
    } else {
        for (std::size_t r = 0; r < dim_; ++r) {
            double row_sum = 0.0;
            const double *jrow = jac_dense_.data() + r * dim_;
            for (std::size_t c = 0; c < dim_; ++c) {
                row_sum += std::abs(jrow[c]);
            }
            j_inf = std::max(j_inf, row_sum);
        }
    }
    last_jac_inf_norm_ = j_inf;
    has_jac_inf_norm_ = true;
    jac_valid_ = true;
    lu_valid_ = false;
    steps_since_jac_ = 0;
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::factor_iteration_matrix(double h, int q) noexcept {
    // Iteration matrix: W = l1 * I - h * J
    const double l1 = kGearL[q][1];
    if (config_.use_banded_lu) {
        const std::size_t l = lower_bw_;
        const std::size_t u = upper_bw_;
        const std::size_t jw = l + u + 1;
        const std::size_t width = 2 * l + u + 1;
        std::fill(lu_band_.begin(), lu_band_.end(), 0.0);
        for (std::size_t i = 0; i < dim_; ++i) {
            for (std::size_t d = 0; d < jw; ++d) {
                lu_band_[i * width + d] = -h * jac_band_[i * jw + d];
            }
            lu_band_[i * width + l] += l1;
            pivots_[i] = i;
        }
        auto at = [&](std::size_t r, std::size_t c) -> double & {
            return lu_band_[r * width + (c + l - r)];
        };
        for (std::size_t k = 0; k < dim_; ++k) {
            const std::size_t last_row = std::min(dim_ - 1, k + l);
            std::size_t p = k;
            double best = std::abs(at(k, k));
            for (std::size_t i = k + 1; i <= last_row; ++i) {
                const double v = std::abs(at(i, k));
                if (v > best) {
                    best = v;
                    p = i;
                }
            }
            if (!(best > 0.0) || !std::isfinite(best)) return MOSAIC_NUMERICAL_FAILURE;
            pivots_[k] = p;
            const std::size_t last_col = std::min(dim_ - 1, k + u + l);
            if (p != k) {
                for (std::size_t j = k; j <= last_col; ++j) std::swap(at(k, j), at(p, j));
            }
            const double diag = at(k, k);
            for (std::size_t i = k + 1; i <= last_row; ++i) {
                const double mult = at(i, k) / diag;
                at(i, k) = mult;
                if (mult != 0.0) {
                    for (std::size_t j = k + 1; j <= last_col; ++j) at(i, j) -= mult * at(k, j);
                }
            }
        }
    } else {
        for (std::size_t i = 0; i < dim_; ++i) {
            for (std::size_t j = 0; j < dim_; ++j) {
                lu_dense_[i * dim_ + j] = (i == j ? l1 : 0.0) - h * jac_dense_[i * dim_ + j];
            }
            pivots_[i] = i;
        }
        for (std::size_t k = 0; k < dim_; ++k) {
            std::size_t p = k;
            double best = std::abs(lu_dense_[k * dim_ + k]);
            for (std::size_t i = k + 1; i < dim_; ++i) {
                const double v = std::abs(lu_dense_[i * dim_ + k]);
                if (v > best) {
                    best = v;
                    p = i;
                }
            }
            if (!(best > 0.0) || !std::isfinite(best)) return MOSAIC_NUMERICAL_FAILURE;
            pivots_[k] = p;
            if (p != k) {
                for (std::size_t j = 0; j < dim_; ++j) {
                    std::swap(lu_dense_[k * dim_ + j], lu_dense_[p * dim_ + j]);
                }
            }
            const double diag = lu_dense_[k * dim_ + k];
            for (std::size_t i = k + 1; i < dim_; ++i) {
                const double mult = lu_dense_[i * dim_ + k] / diag;
                lu_dense_[i * dim_ + k] = mult;
                if (mult != 0.0) {
                    for (std::size_t j = k + 1; j < dim_; ++j) {
                        lu_dense_[i * dim_ + j] -= mult * lu_dense_[k * dim_ + j];
                    }
                }
            }
        }
    }
    h_lu_ = h;
    order_lu_ = q;
    lu_valid_ = true;
    return MOSAIC_OK;
}

void BdfNordsieckWorkspace::solve_iteration_matrix(double *rhs_inout) noexcept {
    if (config_.use_banded_lu) {
        const std::size_t l = lower_bw_;
        const std::size_t u = upper_bw_;
        const std::size_t width = 2 * l + u + 1;
        auto at = [&](std::size_t r, std::size_t c) -> double {
            return lu_band_[r * width + (c + l - r)];
        };
        for (std::size_t k = 0; k < dim_; ++k) {
            const std::size_t p = pivots_[k];
            if (p != k) std::swap(rhs_inout[k], rhs_inout[p]);
            const std::size_t last_row = std::min(dim_ - 1, k + l);
            for (std::size_t i = k + 1; i <= last_row; ++i) rhs_inout[i] -= at(i, k) * rhs_inout[k];
        }
        for (std::size_t i = dim_; i-- > 0;) {
            const std::size_t last_col = std::min(dim_ - 1, i + u + l);
            double s = rhs_inout[i];
            for (std::size_t j = i + 1; j <= last_col; ++j) s -= at(i, j) * rhs_inout[j];
            rhs_inout[i] = s / at(i, i);
        }
    } else {
        for (std::size_t k = 0; k < dim_; ++k) {
            const std::size_t p = pivots_[k];
            if (p != k) std::swap(rhs_inout[k], rhs_inout[p]);
        }
        for (std::size_t i = 1; i < dim_; ++i) {
            double s = rhs_inout[i];
            for (std::size_t j = 0; j < i; ++j) s -= lu_dense_[i * dim_ + j] * rhs_inout[j];
            rhs_inout[i] = s;
        }
        for (std::size_t i = dim_; i-- > 0;) {
            double s = rhs_inout[i];
            for (std::size_t j = i + 1; j < dim_; ++j) s -= lu_dense_[i * dim_ + j] * rhs_inout[j];
            rhs_inout[i] = s / lu_dense_[i * dim_ + i];
        }
    }
}

mosaic_status BdfNordsieckWorkspace::solve_newton_corrector(
    double t_next,
    double h,
    int q,
    double newton_tol,
    GuardedSystemInvoker &invoker,
    double *out_delta_wrms) noexcept {
    // Solve R(delta) = l1 * delta + Z_pred[1] - h * f(t_next, y_pred + delta) = 0
    const double l1 = kGearL[q][1];
    const double *y_pred = Z_pred_.data();
    const double *hy_pred = Z_pred_.data() + dim_;

    std::fill(delta_.begin(), delta_.end(), 0.0);
    std::memcpy(y_iter_.data(), y_pred, dim_ * sizeof(double));

    double prev_step_norm = 0.0;
    for (int iter = 0; iter < config_.max_newton_iters; ++iter) {
        const mosaic_status st = invoker.eval_rhs(t_next, y_iter_.data(), f_iter_.data());
        if (st != MOSAIC_OK) return st;
        if (!all_finite(f_iter_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;

        double res_inf = 0.0;
        double y_inf = 0.0;
        double hf_inf = 0.0;
        for (std::size_t i = 0; i < dim_; ++i) {
            // rhs = -R(delta) = h * f(t_next, y_iter) - hy_pred - l1 * delta
            const double hf = h * f_iter_[i];
            rhs_buf_[i] = hf - hy_pred[i] - l1 * delta_[i];
            res_inf = std::max(res_inf, std::abs(rhs_buf_[i]));
            y_inf = std::max(y_inf, std::abs(y_iter_[i]));
            hf_inf = std::max(hf_inf, std::abs(hf));
        }
        if (res_inf <= 1.0e-14 * (1.0 + y_inf + hf_inf)) {
            *out_delta_wrms = compute_wrms(delta_.data(), Z_.data(), y_iter_.data());
            return MOSAIC_OK;
        }
        std::memcpy(d_step_.data(), rhs_buf_.data(), dim_ * sizeof(double));
        solve_iteration_matrix(d_step_.data());
        if (!all_finite(d_step_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;

        for (std::size_t i = 0; i < dim_; ++i) {
            delta_[i] += d_step_[i];
            y_iter_[i] = y_pred[i] + delta_[i];
        }
        if (!all_finite(y_iter_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;

        const double step_norm = compute_wrms(d_step_.data(), Z_.data(), y_iter_.data());
        if (!std::isfinite(step_norm)) return MOSAIC_NUMERICAL_FAILURE;
        if (iter == 0) {
            if (step_norm <= (steps_since_jac_ == 0 ? newton_tol : 0.5 * newton_tol)) {
                *out_delta_wrms = compute_wrms(delta_.data(), Z_.data(), y_iter_.data());
                return MOSAIC_OK;
            }
        } else {
            const double rate = step_norm / std::max(1.0e-300, prev_step_norm);
            if (rate >= 1.0) {
                return MOSAIC_NUMERICAL_FAILURE;
            }
            const double est_err = (rate / (1.0 - rate)) * step_norm;
            if (step_norm <= newton_tol && est_err <= newton_tol) {
                *out_delta_wrms = compute_wrms(delta_.data(), Z_.data(), y_iter_.data());
                return MOSAIC_OK;
            }
        }
        prev_step_norm = step_norm;
    }
    return MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status BdfNordsieckWorkspace::rk5_substep(
    double t_cur, double dt, const double *y_in, double *y_out,
    GuardedSystemInvoker &invoker) noexcept {
    mosaic_status st = invoker.eval_rhs(t_cur, y_in, rk_stages_.data());
    if (st != MOSAIC_OK) return st;
    for (std::size_t s = 1; s < 7; ++s) {
        std::memcpy(rk_tmp_.data(), y_in, dim_ * sizeof(double));
        for (std::size_t j = 0; j < s; ++j) {
            const double aij = kRk5A[s][j];
            if (aij == 0.0) continue;
            const double w = dt * aij;
            const double *kj = rk_stages_.data() + j * dim_;
            for (std::size_t k = 0; k < dim_; ++k) rk_tmp_[k] += w * kj[k];
        }
        if (s == 6) {
            std::memcpy(y_out, rk_tmp_.data(), dim_ * sizeof(double));
            return MOSAIC_OK;
        }
        st = invoker.eval_rhs(t_cur + kRk5C[s] * dt, rk_tmp_.data(), rk_stages_.data() + s * dim_);
        if (st != MOSAIC_OK) return st;
    }
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::bootstrap_fixed_order(int order, double h) noexcept {
    if (!initialized_ || order < 1 || order > 5 || !std::isfinite(h) || h <= 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    order_ = order;
    h_cur_ = h;
    AttemptWorkTransaction tx(&counters_);
    const mosaic_derivative_mode mode =
        (system_.jacobian_dense != nullptr || system_.jacobian_banded != nullptr)
            ? MOSAIC_DERIV_MODE_EXPLICIT_J
            : MOSAIC_DERIV_MODE_FD_J;
    GuardedSystemInvoker invoker(&system_, ctx_, deriv_policy_, mode, &tx.local());

    // Store y_0 in rk_pts_[0], then advance q steps of size h using 8 fine RK5 substeps each
    // (truncation error ~ (h/8)^5 << h^5 so startup never contaminates BDF2-5 asymptotic order!).
    std::memcpy(rk_pts_.data(), Z_.data(), dim_ * sizeof(double));
    constexpr int kSub = 8;
    const double dt = h / static_cast<double>(kSub);
    double t_walk = t_;
    for (int step = 1; step <= order; ++step) {
        std::memcpy(y_iter_.data(), rk_pts_.data() + static_cast<std::size_t>(step - 1) * dim_,
                    dim_ * sizeof(double));
        for (int s = 0; s < kSub; ++s) {
            const mosaic_status st = rk5_substep(t_walk, dt, y_iter_.data(), f_iter_.data(), invoker);
            if (st != MOSAIC_OK) {
                tx.abort_failure();
                return st;
            }
            std::memcpy(y_iter_.data(), f_iter_.data(), dim_ * sizeof(double));
            t_walk += dt;
        }
        std::memcpy(rk_pts_.data() + static_cast<std::size_t>(step) * dim_, y_iter_.data(),
                    dim_ * sizeof(double));
    }

    // Form backward differences nabla^m y_q in-place inside Z_saved_[m * dim_] (m = 0..order)
    // Initially col j holds y_{q - j} (j = 0..order), then difference repeatedly.
    for (int j = 0; j <= order; ++j) {
        std::memcpy(Z_saved_.data() + static_cast<std::size_t>(j) * dim_,
                    rk_pts_.data() + static_cast<std::size_t>(order - j) * dim_,
                    dim_ * sizeof(double));
    }
    // In-place backward difference table: after loop, col m holds nabla^m y_q
    for (int m = 1; m <= order; ++m) {
        for (int j = order; j >= m; --j) {
            double *dst = Z_saved_.data() + static_cast<std::size_t>(j) * dim_;
            const double *prev = Z_saved_.data() + static_cast<std::size_t>(j - 1) * dim_;
            for (std::size_t i = 0; i < dim_; ++i) {
                dst[i] = prev[i] - dst[i];
            }
        }
    }

    // Convert backward differences nabla^m y_q -> exact Nordsieck Z_k via Stirling coefficients
    std::fill(Z_.begin(), Z_.end(), 0.0);
    for (int k = 0; k <= order; ++k) {
        double *zk = Z_.data() + static_cast<std::size_t>(k) * dim_;
        for (int m = k; m <= order; ++m) {
            const double c = kStirlingConv[m][k];
            const double *nb = Z_saved_.data() + static_cast<std::size_t>(m) * dim_;
            for (std::size_t i = 0; i < dim_; ++i) zk[i] += c * nb[i];
        }
    }
    t_ += static_cast<double>(order) * h;
    jac_valid_ = false;
    lu_valid_ = false;
    init_deriv_ready_ = true;
    has_last_step_ = false;
    tx.abort_failure();  // Conserve startup RHS work without inflating accepted_steps
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::step_fixed_order(double h) noexcept {
    if (!initialized_ || !std::isfinite(h) || h <= 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    has_last_step_ = false;
    if (std::abs(h - h_cur_) > 1.0e-15 * std::max(1.0, h_cur_)) {
        rescale_nordsieck(h / h_cur_);
        h_cur_ = h;
        lu_valid_ = false;
    }

    AttemptWorkTransaction tx(&counters_);
    const mosaic_derivative_mode mode =
        (system_.jacobian_dense != nullptr || system_.jacobian_banded != nullptr)
            ? MOSAIC_DERIV_MODE_EXPLICIT_J
            : MOSAIC_DERIV_MODE_FD_J;
    GuardedSystemInvoker invoker(&system_, ctx_, deriv_policy_, mode, &tx.local());
    ++attempts_;

    pascal_predict();
    const mosaic_status jst = refresh_jacobian(t_ + h, Z_pred_.data(), invoker);
    if (jst != MOSAIC_OK) {
        tx.abort_failure();
        return jst;
    }
    const mosaic_status fst = factor_iteration_matrix(h, order_);
    tx.local().linear_factorizations += 1;
    if (fst != MOSAIC_OK) {
        tx.abort_failure();
        return fst;
    }

    double delta_wrms = 0.0;
    const mosaic_status nst = solve_newton_corrector(
        t_ + h, h, order_, 1.0e-2, invoker, &delta_wrms);
    tx.local().newton_iterations += 1;
    tx.local().linear_solves += 1;
    if (nst != MOSAIC_OK) {
        tx.abort_failure();
        return nst;
    }

    std::memcpy(last_y0_.data(), Z_.data(), dim_ * sizeof(double));
    const double inv_h = 1.0 / h;
    for (std::size_t i = 0; i < dim_; ++i) {
        last_f0_[i] = Z_[dim_ + i] * inv_h;
    }
    for (int k = 0; k <= order_; ++k) {
        const double lk = kGearL[order_][k];
        double *zk = Z_.data() + static_cast<std::size_t>(k) * dim_;
        const double *zp = Z_pred_.data() + static_cast<std::size_t>(k) * dim_;
        for (std::size_t i = 0; i < dim_; ++i) zk[i] = zp[i] + lk * delta_[i];
    }
    std::memcpy(last_Z_.data(), Z_.data(), static_cast<std::size_t>(order_ + 1) * dim_ * sizeof(double));
    last_order_ = order_;
    last_t0_ = t_;
    last_t1_ = t_ + h;
    last_h_ = h;
    has_last_step_ = true;
    init_deriv_ready_ = true;
    ++steps_since_jac_;
    t_ += h;
    tx.commit_accepted();
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::ensure_initial_derivative() noexcept {
    if (init_deriv_ready_) return MOSAIC_OK;
    AttemptWorkTransaction init_tx(&counters_);
    const mosaic_derivative_mode mode =
        (system_.jacobian_dense != nullptr || system_.jacobian_banded != nullptr)
            ? MOSAIC_DERIV_MODE_EXPLICIT_J
            : MOSAIC_DERIV_MODE_FD_J;
    GuardedSystemInvoker invoker(&system_, ctx_, deriv_policy_, mode, &init_tx.local());
    const mosaic_status st = invoker.eval_rhs(t_, Z_.data(), f_iter_.data());
    if (st != MOSAIC_OK) {
        init_tx.abort_failure();
        return st;
    }
    if (!all_finite(f_iter_.data(), dim_)) {
        init_tx.abort_failure();
        return MOSAIC_NUMERICAL_FAILURE;
    }
    for (std::size_t i = 0; i < dim_; ++i) Z_[dim_ + i] = h_cur_ * f_iter_[i];
    init_deriv_ready_ = true;
    init_tx.abort_failure();  // Conserve initial RHS work without counting an accepted step
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::step_adaptive_once(
    double clip_target, bool *out_accepted, SessionAdvance *out_stop_advance) noexcept {
    *out_accepted = false;
    has_last_step_ = false;
    if (attempts_ >= config_.adaptive.max_attempts) {
        stopped_ = true;
        stop_status_ = MOSAIC_RESOURCE_EXHAUSTED;
        *out_stop_advance = SessionAdvance::Stopped;
        return stop_status_;
    }

    // Snapshot Nordsieck history for atomic rollback on rejection
    std::memcpy(Z_saved_.data(), Z_.data(), 6 * dim_ * sizeof(double));
    const double h_saved = h_cur_;

    double h_try = h_cur_;
    bool clipped = false;
    const double rem = clip_target - t_;
    if (h_try >= rem || t_ + h_try >= clip_target) {
        h_try = rem;
        clipped = true;
    }
    if (h_try < config_.adaptive.min_step || !(t_ + h_try > t_)) {
        stopped_ = true;
        stop_status_ = MOSAIC_NUMERICAL_FAILURE;
        *out_stop_advance = SessionAdvance::Stopped;
        return stop_status_;
    }
    if (clipped && h_try != h_cur_) {
        rescale_nordsieck(h_try / h_cur_);
        h_cur_ = h_try;
    }

    ++attempts_;
    AttemptWorkTransaction tx(&counters_);
    const mosaic_derivative_mode mode =
        (system_.jacobian_dense != nullptr || system_.jacobian_banded != nullptr)
            ? MOSAIC_DERIV_MODE_EXPLICIT_J
            : MOSAIC_DERIV_MODE_FD_J;
    GuardedSystemInvoker invoker(&system_, ctx_, deriv_policy_, mode, &tx.local());

    pascal_predict();

    // Check whether LU matrix needs refactorization or Jacobian refresh
    bool need_lu = !lu_valid_ || order_lu_ != order_;
    if (!need_lu && h_lu_ > 0.0) {
        const double ratio = h_cur_ / h_lu_;
        if (ratio < 0.7 || ratio > 1.3) need_lu = true;
    }
    if (steps_since_jac_ >= 20) {
        jac_valid_ = false;
    }
    if (!jac_valid_) {
        const mosaic_status jst = refresh_jacobian(t_, Z_.data(), invoker);
        if (jst != MOSAIC_OK) {
            std::memcpy(Z_.data(), Z_saved_.data(), 6 * dim_ * sizeof(double));
            h_cur_ = h_saved;
            tx.abort_failure();
            stopped_ = true;
            stop_status_ = jst;
            *out_stop_advance = SessionAdvance::Stopped;
            return jst;
        }
        need_lu = true;
    }
    if (need_lu) {
        const mosaic_status fst = factor_iteration_matrix(h_cur_, order_);
        tx.local().linear_factorizations += 1;
        if (fst != MOSAIC_OK) {
            std::memcpy(Z_.data(), Z_saved_.data(), 6 * dim_ * sizeof(double));
            h_cur_ = h_saved;
            tx.abort_rejected();
            h_cur_ *= 0.25;
            rescale_nordsieck(0.25);
            jac_valid_ = false;
            lu_valid_ = false;
            ++consecutive_failures_;
            return MOSAIC_OK;
        }
    }

    const double newton_tol = std::max(
        1.0e-12, config_.newton_tol_factor / static_cast<double>(order_ + 1));
    double delta_wrms = 0.0;
    mosaic_status nst = solve_newton_corrector(
        t_ + h_cur_, h_cur_, order_, newton_tol, invoker, &delta_wrms);
    tx.local().newton_iterations += 1;
    tx.local().linear_solves += 1;

    if (nst != MOSAIC_OK && jac_valid_) {
        // Retry once with fresh Jacobian at accepted base state before rejecting step
        const mosaic_status jst = refresh_jacobian(t_, Z_.data(), invoker);
        if (jst == MOSAIC_OK) {
            const mosaic_status fst = factor_iteration_matrix(h_cur_, order_);
            tx.local().linear_factorizations += 1;
            if (fst == MOSAIC_OK) {
                nst = solve_newton_corrector(
                    t_ + h_cur_, h_cur_, order_, newton_tol, invoker, &delta_wrms);
                tx.local().newton_iterations += 1;
                tx.local().linear_solves += 1;
            }
        }
    }

    bool nonneg_bad = false;
    if (nst == MOSAIC_OK && config_.adaptive.enforce_nonnegativity) {
        for (std::size_t i = 0; i < dim_; ++i) {
            if (y_iter_[i] < -config_.adaptive.nonneg_tol) {
                nonneg_bad = true;
                break;
            }
        }
    }

    if (nst != MOSAIC_OK || nonneg_bad) {
        // Atomic rollback & step shrink; demote high order on stiff oscillatory stall (R8)
        std::memcpy(Z_.data(), Z_saved_.data(), 6 * dim_ * sizeof(double));
        h_cur_ = h_saved;
        tx.abort_rejected();
        ++consecutive_failures_;
        const double shrink = 0.5;
        if (order_ > config_.min_order && consecutive_failures_ >= 2) {
            order_ = std::max(config_.min_order, order_ - 1);
            ++order_demotions_;
            steps_at_order_ = 0;
        }
        rescale_nordsieck(shrink);
        h_cur_ *= shrink;
        if (consecutive_failures_ >= 3 && config_.min_order == 1) {
            // Clean BDF1 restart after repeated stiff-jump failures
            if (order_ > 1) ++order_demotions_;
            order_ = 1;
            steps_at_order_ = 0;
            if (invoker.eval_rhs(t_, Z_.data(), f_iter_.data()) == MOSAIC_OK &&
                all_finite(f_iter_.data(), dim_)) {
                for (std::size_t i = 0; i < dim_; ++i) Z_[dim_ + i] = h_cur_ * f_iter_[i];
            } else {
                init_deriv_ready_ = false;
                jac_valid_ = false;
                lu_valid_ = false;
                return MOSAIC_NUMERICAL_FAILURE;
            }
        }
        jac_valid_ = false;
        lu_valid_ = false;
        return MOSAIC_OK;
    }

    const double err_norm = kBdfErrConst[order_] * delta_wrms;
    if (std::isfinite(err_norm) && err_norm <= 1.0) {
        // Accept step: Z = Z_pred + delta * l^(q)
        std::memcpy(last_y0_.data(), Z_saved_.data(), dim_ * sizeof(double));
        const double inv_h_saved = 1.0 / h_saved;
        for (std::size_t i = 0; i < dim_; ++i) {
            last_f0_[i] = Z_saved_[dim_ + i] * inv_h_saved;
        }
        for (int k = 0; k <= order_; ++k) {
            const double lk = kGearL[order_][k];
            double *zk = Z_.data() + static_cast<std::size_t>(k) * dim_;
            const double *zp = Z_pred_.data() + static_cast<std::size_t>(k) * dim_;
            for (std::size_t i = 0; i < dim_; ++i) zk[i] = zp[i] + lk * delta_[i];
        }
        // Snapshot committed Nordsieck polynomial BEFORE order change or step-size rescale.
        std::memcpy(
            last_Z_.data(), Z_.data(), static_cast<std::size_t>(order_ + 1) * dim_ * sizeof(double));
        last_order_ = order_;
        last_t0_ = t_;
        last_t1_ = clipped ? clip_target : (t_ + h_cur_);
        last_h_ = last_t1_ - last_t0_;
        has_last_step_ = true;

        tx.commit_accepted();
        t_ = last_t1_;
        ++steps_at_order_;
        ++steps_since_jac_;
        consecutive_failures_ = 0;
        *out_accepted = true;

        if (config_.adaptive.audit_cb != nullptr) {
            StepAuditRecord rec{};
            rec.method = "BDF";
            rec.step_index = counters_.accepted_steps - 1u;
            rec.dim = dim_;
            rec.order = last_order_;
            rec.t0 = last_t0_;
            rec.t1 = last_t1_;
            rec.h = h_cur_;
            rec.rtol = config_.adaptive.rtol;
            rec.atol = config_.adaptive.atol;
            rec.wrms_reported = err_norm;
            rec.backward_error_reported = 0.0;
            rec.enforce_nonnegativity = config_.adaptive.enforce_nonnegativity;
            rec.nonneg_tol = config_.adaptive.nonneg_tol;
            rec.atol_vec = atol_vec_.data();
            rec.y0 = last_y0_.data();
            rec.y1 = last_Z_.data();
            rec.f0 = last_f0_.data();
            rec.stages = last_Z_.data();
            rec.aux = Z_pred_.data();
            rec.err_or_delta = delta_.data();
            config_.adaptive.audit_cb(config_.adaptive.audit_ctx, rec);
        }

        if (clipped) {
            // Restore unclipped step proposal on sliver landing when step was short.
            if (h_try < 0.5 * h_saved && h_saved > 0.0) {
                const double restore_r = h_saved / h_cur_;
                rescale_nordsieck(restore_r);
                h_cur_ = h_saved;
                lu_valid_ = false;
            }
            return MOSAIC_OK;
        }

        // Quasi-constant step-size rule (Shampine & Reichelt / CVODE): hold (h, order, LU)
        // constant for (order + 1) accepted steps so backward differences (delta - prev_delta)
        // are exact constant-h differences and LU factorizations are amortized.
        if (steps_at_order_ < order_ + 1) {
            std::memcpy(prev_delta_.data(), delta_.data(), dim_ * sizeof(double));
            return MOSAIC_OK;
        }

        // Evaluate step-size factor for current order q, plus q-1 / q+1 order adjustment
        const double q_exp = 1.0 / static_cast<double>(order_ + 1);
        double factor_same = (err_norm == 0.0)
                                 ? 2.0
                                 : (config_.adaptive.safety * std::pow(err_norm, -q_exp));
        int new_order = order_;
        double best_factor = factor_same;

        {
            constexpr double kFact[6] = {1.0, 1.0, 2.0, 6.0, 24.0, 120.0};
            if (order_ > config_.min_order) {
                const double *zq = Z_.data() + static_cast<std::size_t>(order_) * dim_;
                const double err_down =
                    kBdfErrConst[order_ - 1] * kFact[order_] *
                    compute_wrms(zq, Z_.data(), y_iter_.data());
                const double f_down =
                    (err_down == 0.0)
                        ? 2.0
                        : (config_.adaptive.safety *
                           std::pow(err_down, -1.0 / static_cast<double>(order_)));
                if (f_down > 1.1 * best_factor) {
                    best_factor = f_down;
                    new_order = order_ - 1;
                }
            }
            if (order_ < config_.max_order) {
                for (std::size_t i = 0; i < dim_; ++i) {
                    rhs_buf_[i] = delta_[i] - prev_delta_[i];
                }
                const double err_up =
                    kBdfErrConst[order_ + 1] *
                    compute_wrms(rhs_buf_.data(), Z_.data(), y_iter_.data());
                const double f_up =
                    (err_up == 0.0)
                        ? 2.0
                        : (config_.adaptive.safety *
                           std::pow(err_up, -1.0 / static_cast<double>(order_ + 2)));
                if (f_up > 1.15 * best_factor) {
                    best_factor = f_up;
                    new_order = order_ + 1;
                }
            }
        }
        std::memcpy(prev_delta_.data(), delta_.data(), dim_ * sizeof(double));

        if (new_order != order_) {
            if (new_order > order_) {
                double *z_new = Z_.data() + static_cast<std::size_t>(new_order) * dim_;
                const double coeff = kGearL[order_][order_] / static_cast<double>(new_order);
                for (std::size_t i = 0; i < dim_; ++i) z_new[i] = coeff * delta_[i];
            } else {
                ++order_demotions_;
            }
            order_ = new_order;
            lu_valid_ = false;
        }

        const double max_ratio =
            (order_ == 1)
                ? config_.adaptive.max_factor
                : ((order_ == 2) ? std::min(config_.adaptive.max_factor,
                                            0.95 * BDF2_ZERO_STABILITY_RATIO_MAX)
                                 : std::min(config_.adaptive.max_factor, 2.0));
        double r = std::clamp(best_factor, config_.adaptive.min_factor, max_ratio);
        if (r > 1.0 && r < 1.15) {
            r = 1.0;
        }
        if (h_cur_ * r > config_.adaptive.max_step) {
            r = config_.adaptive.max_step / h_cur_;
        }
        if (r != 1.0) {
            rescale_nordsieck(r);
            h_cur_ *= r;
            lu_valid_ = false;
        }
        steps_at_order_ = 0;
    } else {
        std::memcpy(Z_.data(), Z_saved_.data(), 6 * dim_ * sizeof(double));
        h_cur_ = h_saved;
        tx.abort_rejected();
        ++consecutive_failures_;
        const double q_exp = 1.0 / static_cast<double>(order_ + 1);
        const double shrink = std::isfinite(err_norm)
                                  ? std::clamp(config_.adaptive.safety * std::pow(err_norm, -q_exp),
                                               config_.adaptive.min_factor,
                                               config_.adaptive.reject_max_factor)
                                  : 0.5;
        if (order_ > config_.min_order && consecutive_failures_ >= 2) {
            order_ = std::max(config_.min_order, order_ - 1);
            ++order_demotions_;
            steps_at_order_ = 0;
        }
        rescale_nordsieck(shrink);
        h_cur_ *= shrink;
        steps_at_order_ = 0;
        if (consecutive_failures_ >= 3 && config_.min_order == 1) {
            if (order_ > 1) ++order_demotions_;
            order_ = 1;
            if (invoker.eval_rhs(t_, Z_.data(), f_iter_.data()) == MOSAIC_OK &&
                all_finite(f_iter_.data(), dim_)) {
                for (std::size_t i = 0; i < dim_; ++i) Z_[dim_ + i] = h_cur_ * f_iter_[i];
            } else {
                init_deriv_ready_ = false;
                jac_valid_ = false;
                lu_valid_ = false;
                return MOSAIC_NUMERICAL_FAILURE;
            }
        }
    }
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::solve_to_end() noexcept {
    if (!initialized_) return MOSAIC_INVALID_ARGUMENT;
    const mosaic_status ist = ensure_initial_derivative();
    if (ist != MOSAIC_OK) return ist;

    while (t_ < t_final_) {
        bool accepted = false;
        SessionAdvance stop_adv = SessionAdvance::Stopped;
        const mosaic_status st = step_adaptive_once(t_final_, &accepted, &stop_adv);
        if (st != MOSAIC_OK) return st;
    }
    completed_ = true;
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::advance_one_step(
    std::uint64_t attempt_quota,
    SessionEpochs epochs,
    SessionAdvance *out_advance,
    double max_target) noexcept {
    if (!initialized_ || out_advance == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!(epochs == epochs_)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (completed_) {
        *out_advance = SessionAdvance::Complete;
        return MOSAIC_OK;
    }
    if (stopped_) {
        *out_advance = SessionAdvance::Stopped;
        return stop_status_;
    }
    double clip_target = t_final_;
    if (std::isfinite(max_target)) {
        if (max_target < t_) return MOSAIC_INVALID_ARGUMENT;
        if (max_target == t_) {
            *out_advance = (t_ >= t_final_) ? SessionAdvance::Complete : SessionAdvance::Checkpoint;
            return MOSAIC_OK;
        }
        clip_target = std::min(clip_target, max_target);
    }
    const mosaic_status ist = ensure_initial_derivative();
    if (ist != MOSAIC_OK) {
        stopped_ = true;
        stop_status_ = ist;
        *out_advance = SessionAdvance::Stopped;
        return ist;
    }

    std::uint64_t quota_used = 0;
    while (t_ < clip_target) {
        if (quota_used >= attempt_quota) {
            *out_advance = SessionAdvance::Yield;
            return MOSAIC_OK;
        }
        ++quota_used;
        bool accepted = false;
        SessionAdvance stop_adv = SessionAdvance::Stopped;
        const mosaic_status st = step_adaptive_once(clip_target, &accepted, &stop_adv);
        if (st != MOSAIC_OK) {
            *out_advance = stop_adv;
            return st;
        }
        if (accepted) {
            while (next_schedule_idx_ < schedule_.size() && schedule_[next_schedule_idx_] <= t_) {
                ++next_schedule_idx_;
            }
            if (t_ >= t_final_) {
                completed_ = true;
                *out_advance = SessionAdvance::Complete;
            } else {
                *out_advance = SessionAdvance::Checkpoint;
            }
            return MOSAIC_OK;
        }
    }
    if (t_ >= t_final_) {
        completed_ = true;
        *out_advance = SessionAdvance::Complete;
    } else {
        *out_advance = SessionAdvance::Checkpoint;
    }
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::advance_to(
    double target_time,
    std::uint64_t attempt_quota,
    SessionEpochs epochs,
    SessionAdvance *out_advance) noexcept {
    if (!initialized_ || out_advance == nullptr || schedule_.size() < 2) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!(epochs == epochs_)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (completed_) {
        *out_advance = SessionAdvance::Complete;
        return MOSAIC_OK;
    }
    if (stopped_) {
        *out_advance = SessionAdvance::Stopped;
        return stop_status_;
    }
    if (!std::isfinite(target_time)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (target_time == t_) {
        *out_advance = (t_ >= t_final_) ? SessionAdvance::Complete : SessionAdvance::Checkpoint;
        return MOSAIC_OK;
    }

    if (config_.adaptive.unclipped_dense_schedule) {
        if (target_time < t_) {
            if (has_last_step_ && target_time >= last_t0_) {
                *out_advance = (t_ >= t_final_) ? SessionAdvance::Complete : SessionAdvance::Checkpoint;
                return MOSAIC_OK;
            }
            return MOSAIC_INVALID_ARGUMENT;
        }
        bool valid_target = false;
        for (std::size_t idx = 1; idx < schedule_.size(); ++idx) {
            if (schedule_[idx] == target_time) {
                valid_target = true;
                break;
            }
        }
        if (!valid_target) return MOSAIC_INVALID_ARGUMENT;
        const mosaic_status ist = ensure_initial_derivative();
        if (ist != MOSAIC_OK) {
            stopped_ = true;
            stop_status_ = ist;
            *out_advance = SessionAdvance::Stopped;
            return ist;
        }
        std::uint64_t quota_used = 0;
        while (t_ < target_time) {
            if (quota_used >= attempt_quota) {
                *out_advance = SessionAdvance::Yield;
                return MOSAIC_OK;
            }
            ++quota_used;
            bool accepted = false;
            SessionAdvance stop_adv = SessionAdvance::Stopped;
            const mosaic_status st = step_adaptive_once(t_final_, &accepted, &stop_adv);
            if (st != MOSAIC_OK) {
                *out_advance = stop_adv;
                return st;
            }
            if (accepted) {
                while (next_schedule_idx_ < schedule_.size() && schedule_[next_schedule_idx_] <= t_) {
                    ++next_schedule_idx_;
                }
            }
        }
        if (t_ >= t_final_) {
            completed_ = true;
            *out_advance = SessionAdvance::Complete;
        } else {
            *out_advance = SessionAdvance::Checkpoint;
        }
        return MOSAIC_OK;
    }

    bool valid_target = false;
    for (std::size_t idx = next_schedule_idx_; idx < schedule_.size(); ++idx) {
        if (schedule_[idx] == target_time) {
            valid_target = true;
            break;
        }
    }
    if (!valid_target) return MOSAIC_INVALID_ARGUMENT;

    const mosaic_status ist = ensure_initial_derivative();
    if (ist != MOSAIC_OK) {
        stopped_ = true;
        stop_status_ = ist;
        *out_advance = SessionAdvance::Stopped;
        return ist;
    }

    std::uint64_t quota_used = 0;
    while (t_ < target_time) {
        if (quota_used >= attempt_quota) {
            *out_advance = SessionAdvance::Yield;
            return MOSAIC_OK;
        }
        ++quota_used;
        const double next_obs = schedule_[next_schedule_idx_];
        bool accepted = false;
        SessionAdvance stop_adv = SessionAdvance::Stopped;
        const mosaic_status st = step_adaptive_once(next_obs, &accepted, &stop_adv);
        if (st != MOSAIC_OK) {
            *out_advance = stop_adv;
            return st;
        }
        if (accepted && t_ >= next_obs) {
            ++next_schedule_idx_;
        }
    }
    if (t_ >= t_final_) {
        completed_ = true;
        *out_advance = SessionAdvance::Complete;
    } else {
        *out_advance = SessionAdvance::Checkpoint;
    }
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::evaluate_dense(double theta, double *y_out) const noexcept {
    if (!initialized_ || !has_last_step_ || y_out == nullptr ||
        !std::isfinite(theta) || theta < 0.0 || theta > 1.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (theta == 1.0) {
        std::memcpy(y_out, last_Z_.data(), dim_ * sizeof(double));
        return MOSAIC_OK;
    }
    const double s = theta - 1.0;
    for (std::size_t i = 0; i < dim_; ++i) {
        double val = last_Z_[static_cast<std::size_t>(last_order_) * dim_ + i];
        for (int k = last_order_ - 1; k >= 0; --k) {
            val = val * s + last_Z_[static_cast<std::size_t>(k) * dim_ + i];
        }
        y_out[i] = val;
    }
    return MOSAIC_OK;
}

mosaic_status BdfNordsieckWorkspace::next_output_via_dense(
    double t_query, double *y_out) const noexcept {
    if (!initialized_ || !has_last_step_ || y_out == nullptr || !std::isfinite(t_query)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (t_query < last_t0_ || t_query > last_t1_) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (t_query == last_t0_) {
        return evaluate_dense(0.0, y_out);
    }
    if (t_query == last_t1_ || !(last_h_ > 0.0)) {
        return evaluate_dense(1.0, y_out);
    }
    const double theta = std::clamp((t_query - last_t0_) / last_h_, 0.0, 1.0);
    return evaluate_dense(theta, y_out);
}

mosaic_status BdfNordsieckWorkspace::truncate_to_event(
    double t_event, const double *y_event) noexcept {
    if (!initialized_ || y_event == nullptr || !std::isfinite(t_event) ||
        !all_finite(y_event, dim_)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    t_ = t_event;
    std::memcpy(Z_.data(), y_event, dim_ * sizeof(double));
    has_last_step_ = false;
    jac_valid_ = false;
    lu_valid_ = false;
    init_deriv_ready_ = false;
    completed_ = false;
    stopped_ = true;
    stop_status_ = MOSAIC_OK;
    return MOSAIC_OK;
}

SessionCheckpointView BdfNordsieckWorkspace::checkpoint() const noexcept {
    SessionCheckpointView view{};
    view.t = t_;
    view.y = Z_.data();
    view.dimension = dim_;
    view.proposed_h = h_cur_;
    view.attempts = attempts_;
    view.accepted_steps = counters_.accepted_steps;
    view.rejected_steps = counters_.rejected_steps;
    view.fsal_reuses = 0;
    view.stop_status = stop_status_;
    view.counters = &counters_;
    return view;
}

}  // namespace mosaic_ode
