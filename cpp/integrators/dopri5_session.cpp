#include "mosaic_ode/poly_backbone.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mosaic_ode {
namespace {

struct ExplicitTableau {
    double c[7];
    double A[7][7];
    double err_w[7];
};

constexpr ExplicitTableau kDopri5Tableau{
    {0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0},
    {
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0},
        {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0},
        {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0, 0.0},
        {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0},
    },
    {71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0,
     -1.0 / 40.0},
};

// Tsitouras (2011) 7-stage FSAL 5(4) tableau (verified < 9e-16 across all 17 order-5 & 8 order-4 trees).
constexpr ExplicitTableau kTsit5Tableau{
    {0.0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0},
    {
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.161, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.008480655492356992, 0.3354806554923570, 0.0, 0.0, 0.0, 0.0, 0.0},
        {2.8971530571054944, -6.359448489975075, 4.362295432869581, 0.0, 0.0, 0.0, 0.0},
        {5.32586482843926, -11.74888356406283, 7.495539342889836, -0.09249506636175525, 0.0, 0.0, 0.0},
        {5.86145544294642, -12.92096931784711, 8.159367898576159, -0.07158497328140100,
         -0.02826905039406838, 0.0, 0.0},
        {0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742,
         -3.290069515436081, 2.324710524099774, 0.0},
    },
    {0.001780011052236019, 0.0008164344596214759, -0.007880878010234571, 0.14471100717326268,
     -0.5823571654526107, 0.45808210592923904, -1.0 / 66.0},
};

[[nodiscard]] const ExplicitTableau &get_tableau(ExplicitRkMethod method) noexcept {
    return method == ExplicitRkMethod::Tsit5 ? kTsit5Tableau : kDopri5Tableau;
}

[[nodiscard]] bool all_finite(const double *v, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace

mosaic_status PersistentExplicitSession::configure(
    ExplicitRkMethod method,
    const mosaic_system_vtable_v2 &system,
    void *ctx,
    const double *y0,
    const double *schedule,
    std::size_t schedule_len,
    const AdaptiveStepConfig &config,
    const double *atol_vector,
    SessionEpochs epochs) {
    initialized_ = false;
    completed_ = false;
    stopped_ = false;
    stop_status_ = MOSAIC_OK;

    if (system.abi_version != MOSAIC_ODE_ABI_VERSION || system.dimension == 0 ||
        system.rhs == nullptr || y0 == nullptr || schedule == nullptr || schedule_len < 2) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (system.system_scope != MOSAIC_SYSTEM_ODE_IDENTITY_MASS) {
        return MOSAIC_UNSUPPORTED_CAPABILITY;
    }
    if (!std::isfinite(config.rtol) || config.rtol < 0.0 ||
        !std::isfinite(config.atol) || config.atol < 0.0 ||
        !std::isfinite(config.min_step) || config.min_step <= 0.0 ||
        !std::isfinite(config.safety) || config.safety <= 0.0 || config.safety >= 1.0 ||
        config.max_attempts == 0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!all_finite(y0, system.dimension)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0; i < schedule_len; ++i) {
        if (!std::isfinite(schedule[i])) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        if (i > 0 && !(schedule[i] > schedule[i - 1])) {
            return MOSAIC_INVALID_ARGUMENT;
        }
    }
    if (atol_vector != nullptr) {
        for (std::size_t i = 0; i < system.dimension; ++i) {
            if (!std::isfinite(atol_vector[i]) || atol_vector[i] < 0.0) {
                return MOSAIC_INVALID_ARGUMENT;
            }
        }
    }

    method_ = method;
    system_ = system;
    ctx_ = ctx;
    config_ = config;
    epochs_ = epochs;
    dim_ = system.dimension;

    schedule_.assign(schedule, schedule + schedule_len);
    atol_vec_.resize(dim_);
    if (atol_vector != nullptr) {
        std::memcpy(atol_vec_.data(), atol_vector, dim_ * sizeof(double));
    } else {
        std::fill(atol_vec_.begin(), atol_vec_.end(), config_.atol);
    }
    y_.assign(y0, y0 + dim_);
    y_trial_.assign(dim_, 0.0);
    stage_y_.assign(dim_, 0.0);
    err_.assign(dim_, 0.0);
    stages_.assign(7 * dim_, 0.0);

    t_ = schedule_.front();
    t_final_ = schedule_.back();
    next_schedule_idx_ = 1;
    const double span = t_final_ - t_;
    double h0 = config_.initial_step > 0.0 ? config_.initial_step : std::min(1.0e-2, 0.1 * span);
    h0 = std::min(h0, config_.max_step);
    h0 = std::min(h0, span);
    if (!(h0 > 0.0) || !std::isfinite(h0)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    proposed_h_ = h0;
    h_acc_ = 0.0;
    err_acc_ = 1.0;
    has_acc_history_ = false;
    prev_rejected_ = false;
    fsal_valid_ = false;
    attempts_ = 0;
    fsal_reuses_ = 0;
    mosaic_work_counters_reset(&counters_);
    initialized_ = true;
    return MOSAIC_OK;
}

mosaic_status PersistentExplicitSession::step_fixed(double h) noexcept {
    if (!initialized_ || !std::isfinite(h) || h <= 0.0 || !(t_ + h > t_)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const ExplicitTableau &tab = get_tableau(method_);
    AttemptWorkTransaction tx(&counters_);
    GuardedSystemInvoker invoker(
        &system_, ctx_, MOSAIC_DERIV_FORBIDDEN, MOSAIC_DERIV_MODE_FUNCTION_ONLY, &tx.local());
    ++attempts_;

    if (!fsal_valid_) {
        const mosaic_status st = invoker.eval_rhs(t_, y_.data(), stages_.data());
        if (st != MOSAIC_OK) {
            tx.abort_failure();
            return st;
        }
        if (!all_finite(stages_.data(), dim_)) {
            tx.abort_failure();
            return MOSAIC_NUMERICAL_FAILURE;
        }
    } else {
        ++fsal_reuses_;
    }

    for (std::size_t s = 1; s < 7; ++s) {
        std::memcpy(stage_y_.data(), y_.data(), dim_ * sizeof(double));
        for (std::size_t j = 0; j < s; ++j) {
            const double aij = tab.A[s][j];
            if (aij == 0.0) continue;
            const double w = h * aij;
            const double *kj = stages_.data() + j * dim_;
            for (std::size_t k = 0; k < dim_; ++k) {
                stage_y_[k] += w * kj[k];
            }
        }
        if (!all_finite(stage_y_.data(), dim_)) {
            tx.abort_failure();
            return MOSAIC_NUMERICAL_FAILURE;
        }
        const double ts = (s >= 5) ? (t_ + h) : (t_ + tab.c[s] * h);
        double *ks = stages_.data() + s * dim_;
        const mosaic_status st = invoker.eval_rhs(ts, stage_y_.data(), ks);
        if (st != MOSAIC_OK) {
            tx.abort_failure();
            return st;
        }
        if (!all_finite(ks, dim_)) {
            tx.abort_failure();
            return MOSAIC_NUMERICAL_FAILURE;
        }
        if (s == 6) {
            std::memcpy(y_trial_.data(), stage_y_.data(), dim_ * sizeof(double));
        }
    }

    std::memcpy(y_.data(), y_trial_.data(), dim_ * sizeof(double));
    std::memcpy(stages_.data(), stages_.data() + 6 * dim_, dim_ * sizeof(double));
    fsal_valid_ = true;
    t_ += h;
    tx.commit_accepted();
    return MOSAIC_OK;
}

mosaic_status PersistentExplicitSession::advance_to(
    double target_time,
    std::uint64_t attempt_quota,
    SessionEpochs epochs,
    SessionAdvance *out_advance) noexcept {
    if (!initialized_ || out_advance == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    // Check declared session epochs BEFORE entering any user callback.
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
    // target_time must be a registered future time in schedule_ to guarantee bit-invariance.
    bool valid_target = false;
    for (std::size_t idx = next_schedule_idx_; idx < schedule_.size(); ++idx) {
        if (schedule_[idx] == target_time) {
            valid_target = true;
            break;
        }
    }
    if (!valid_target) {
        return MOSAIC_INVALID_ARGUMENT;
    }

    const ExplicitTableau &tab = get_tableau(method_);
    std::uint64_t quota_used = 0;

    while (t_ < target_time) {
        if (quota_used >= attempt_quota) {
            *out_advance = SessionAdvance::Yield;
            return MOSAIC_OK;
        }
        if (attempts_ >= config_.max_attempts) {
            stopped_ = true;
            stop_status_ = MOSAIC_RESOURCE_EXHAUSTED;
            *out_advance = SessionAdvance::Stopped;
            return stop_status_;
        }

        const double next_obs = schedule_[next_schedule_idx_];
        double h = proposed_h_;
        bool clipped = false;
        const double rem = next_obs - t_;
        // A rounded sum may land on next_obs even when h is just below rem.
        if (h >= rem || t_ + h >= next_obs) {
            h = rem;
            clipped = true;
        }
        if (h < config_.min_step || !(t_ + h > t_)) {
            stopped_ = true;
            stop_status_ = MOSAIC_NUMERICAL_FAILURE;
            *out_advance = SessionAdvance::Stopped;
            return stop_status_;
        }

        ++attempts_;
        ++quota_used;
        AttemptWorkTransaction tx(&counters_);
        GuardedSystemInvoker invoker(
            &system_, ctx_, MOSAIC_DERIV_FORBIDDEN, MOSAIC_DERIV_MODE_FUNCTION_ONLY, &tx.local());

        if (!fsal_valid_) {
            const mosaic_status st = invoker.eval_rhs(t_, y_.data(), stages_.data());
            if (st != MOSAIC_OK) {
                tx.abort_failure();
                stopped_ = true;
                stop_status_ = st;
                *out_advance = SessionAdvance::Stopped;
                return stop_status_;
            }
            if (!all_finite(stages_.data(), dim_)) {
                tx.abort_failure();
                stopped_ = true;
                stop_status_ = MOSAIC_NUMERICAL_FAILURE;
                *out_advance = SessionAdvance::Stopped;
                return stop_status_;
            }
            fsal_valid_ = true;
        } else {
            ++fsal_reuses_;
        }

        bool stage_nonfinite = false;
        for (std::size_t s = 1; s < 7; ++s) {
            std::memcpy(stage_y_.data(), y_.data(), dim_ * sizeof(double));
            for (std::size_t j = 0; j < s; ++j) {
                const double aij = tab.A[s][j];
                if (aij == 0.0) continue;
                const double w = h * aij;
                const double *kj = stages_.data() + j * dim_;
                for (std::size_t k = 0; k < dim_; ++k) {
                    stage_y_[k] += w * kj[k];
                }
            }
            if (!all_finite(stage_y_.data(), dim_)) {
                stage_nonfinite = true;
                break;
            }
            const double ts = (s >= 5) ? (clipped ? next_obs : t_ + h) : (t_ + tab.c[s] * h);
            double *ks = stages_.data() + s * dim_;
            const mosaic_status st = invoker.eval_rhs(ts, stage_y_.data(), ks);
            if (st != MOSAIC_OK) {
                tx.abort_failure();
                stopped_ = true;
                stop_status_ = st;
                *out_advance = SessionAdvance::Stopped;
                return stop_status_;
            }
            if (!all_finite(ks, dim_)) {
                stage_nonfinite = true;
                break;
            }
            if (s == 6) {
                std::memcpy(y_trial_.data(), stage_y_.data(), dim_ * sizeof(double));
            }
        }

        if (stage_nonfinite) {
            tx.abort_rejected();
            proposed_h_ = h * config_.reject_max_factor;
            prev_rejected_ = true;
            continue;
        }

        bool pos_violated = false;
        if (config_.enforce_nonnegativity) {
            for (std::size_t k = 0; k < dim_; ++k) {
                if (y_trial_[k] < -config_.nonneg_tol) {
                    pos_violated = true;
                    break;
                }
            }
        }

        long double sq_sum = 0.0L;
        bool scale_bad = false;
        for (std::size_t k = 0; k < dim_; ++k) {
            double ek = 0.0;
            for (std::size_t j = 0; j < 7; ++j) {
                const double ew = tab.err_w[j];
                if (ew != 0.0) {
                    ek += ew * stages_[j * dim_ + k];
                }
            }
            ek *= h;
            err_[k] = ek;
            const double scale = atol_vec_[k] + config_.rtol * std::max(std::abs(y_[k]), std::abs(y_trial_[k]));
            if (!std::isfinite(scale) || scale < 0.0 || !std::isfinite(ek)) {
                scale_bad = true;
                break;
            }
            if (scale == 0.0) {
                if (ek != 0.0) {
                    sq_sum = std::numeric_limits<long double>::infinity();
                    break;
                }
            } else {
                const long double ratio = static_cast<long double>(ek) / static_cast<long double>(scale);
                sq_sum += ratio * ratio;
            }
        }

        if (scale_bad || pos_violated) {
            tx.abort_rejected();
            proposed_h_ = h * config_.reject_max_factor;
            prev_rejected_ = true;
            continue;
        }

        const double err_norm = std::sqrt(static_cast<double>(sq_sum / static_cast<long double>(dim_)));
        if (!std::isfinite(err_norm)) {
            tx.abort_rejected();
            proposed_h_ = h * config_.reject_max_factor;
            prev_rejected_ = true;
            continue;
        }

        if (err_norm <= 1.0) {
            tx.commit_accepted();
            std::memcpy(y_.data(), y_trial_.data(), dim_ * sizeof(double));
            std::memcpy(stages_.data(), stages_.data() + 6 * dim_, dim_ * sizeof(double));
            fsal_valid_ = true;

            double factor = config_.max_factor;
            if (err_norm > 0.0) {
                const double f_i = std::clamp(
                    config_.safety * std::pow(err_norm, -0.2), config_.min_factor, config_.max_factor);
                factor = f_i;
                if (config_.controller == StepControllerKind::PredictiveCapped &&
                    has_acc_history_ && !clipped) {
                    const double err_prev = std::max(1.0e-2, err_acc_);
                    const double f_p = std::clamp(
                        config_.safety * (h / h_acc_) *
                            std::pow(err_prev / (err_norm * err_norm), 0.2),
                        config_.min_factor,
                        config_.max_factor);
                    factor = std::min(f_i, f_p);
                } else if (config_.controller == StepControllerKind::Pi && has_acc_history_) {
                    const double err_prev = std::max(1.0e-4, err_acc_);
                    factor = std::clamp(
                        config_.safety * std::pow(err_norm, -0.14) * std::pow(err_prev, 0.08),
                        config_.min_factor,
                        config_.max_factor);
                }
            }
            if (prev_rejected_) {
                factor = std::min(factor, 1.0);
            }

            if (!clipped) {
                proposed_h_ = std::min(config_.max_step, h * factor);
                h_acc_ = h;
                err_acc_ = err_norm;
                has_acc_history_ = true;
                prev_rejected_ = false;
                t_ += h;
            } else {
                // Preserve unclipped step proposal across informative/sliver landings (VigilODE ALG05).
                if (h >= 0.5 * proposed_h_) {
                    proposed_h_ = std::min(config_.max_step, std::max(proposed_h_, h * factor));
                    prev_rejected_ = false;
                }
                t_ = next_obs;
                ++next_schedule_idx_;
            }
        } else {
            tx.abort_rejected();
            // Reject: retain y_ and stages_[0..dim] (fsal_valid_ remains true).
            const double factor = std::clamp(
                config_.safety * std::pow(err_norm, -0.2),
                config_.min_factor,
                config_.reject_max_factor);
            proposed_h_ = h * factor;
            prev_rejected_ = true;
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

SessionCheckpointView PersistentExplicitSession::checkpoint() const noexcept {
    SessionCheckpointView view{};
    view.t = t_;
    view.y = y_.data();
    view.dimension = dim_;
    view.proposed_h = proposed_h_;
    view.attempts = attempts_;
    view.accepted_steps = counters_.accepted_steps;
    view.rejected_steps = counters_.rejected_steps;
    view.fsal_reuses = fsal_reuses_;
    view.stop_status = stop_status_;
    view.counters = &counters_;
    return view;
}

}  // namespace mosaic_ode
