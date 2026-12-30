#include "mosaic_ode/poly_session.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace mosaic_ode {
namespace {

[[nodiscard]] bool all_finite(const double *v, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

[[nodiscard]] double vec_l2_diff(const double *a, const double *b, std::size_t n) noexcept {
    long double s = 0.0L;
    for (std::size_t i = 0; i < n; ++i) {
        const long double d = static_cast<long double>(a[i]) - static_cast<long double>(b[i]);
        s += d * d;
    }
    return std::sqrt(static_cast<double>(s));
}

[[nodiscard]] double vec_l2(const double *a, std::size_t n) noexcept {
    long double s = 0.0L;
    for (std::size_t i = 0; i < n; ++i) {
        const long double x = static_cast<long double>(a[i]);
        s += x * x;
    }
    return std::sqrt(static_cast<double>(s));
}

[[nodiscard]] mosaic_status eval_event_at_theta(
    const EventSpec &spec,
    double t0,
    double span,
    std::size_t dim,
    mosaic_dense_eval_fn dense_eval,
    void *dense_ctx,
    double theta,
    double *scratch_y,
    double *out_g,
    double *out_t) noexcept {
    const double t = (theta == 0.0) ? t0 : ((theta == 1.0) ? (t0 + span) : (t0 + theta * span));
    mosaic_status st = dense_eval(dense_ctx, theta, scratch_y);
    if (st != MOSAIC_OK) return st;
    if (!all_finite(scratch_y, dim)) return MOSAIC_NUMERICAL_FAILURE;
    double g = 0.0;
    st = spec.eval(spec.ctx, t, scratch_y, dim, &g);
    if (st != MOSAIC_OK) return st;
    if (!std::isfinite(g)) return MOSAIC_NUMERICAL_FAILURE;
    *out_g = g;
    *out_t = t;
    return MOSAIC_OK;
}

// Brent-Dekker root finder on bracket [th_a, th_b] with fa*fb < 0 (guaranteed bisection fallback).
[[nodiscard]] mosaic_status brent_dekker_refine(
    const EventSpec &spec,
    double t0,
    double span,
    std::size_t dim,
    mosaic_dense_eval_fn dense_eval,
    void *dense_ctx,
    double th_a,
    double fa,
    double th_b,
    double fb,
    double *scratch_y,
    double *out_theta,
    double *out_t,
    double *out_g) noexcept {
    const double eps = std::numeric_limits<double>::epsilon();
    const double t1 = t0 + span;
    const double req_tol = (spec.tol > 0.0 && std::isfinite(spec.tol)) ? spec.tol : 1.0e-13;
    const double min_fp64_tol = 4.0 * eps * std::max({1.0, std::abs(t0), std::abs(t1)});
    if (min_fp64_tol >= 0.01 * std::max(1.0, span)) {
        return MOSAIC_NUMERICAL_FAILURE;
    }
    const double eff_t_tol = std::max(req_tol, min_fp64_tol);

    double a = th_a;
    double b = th_b;
    double c = th_b;
    double fc = fb;
    double d = 0.0;
    double e = 0.0;
    double tb = t0 + b * span;

    // Tiny bracket: return whichever endpoint has smaller |f| directly (zero wasted iterations).
    if (span <= eff_t_tol) {
        const bool pick_a = std::abs(fa) <= std::abs(fb);
        const double th_pick = pick_a ? th_a : th_b;
        double g_pick = 0.0;
        double t_pick = 0.0;
        const mosaic_status st = eval_event_at_theta(
            spec, t0, span, dim, dense_eval, dense_ctx, th_pick, scratch_y, &g_pick, &t_pick);
        if (st != MOSAIC_OK) return st;
        *out_theta = th_pick;
        *out_t = t_pick;
        *out_g = g_pick;
        return MOSAIC_OK;
    }

    for (int iter = 0; iter < 120; ++iter) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if (std::abs(fc) < std::abs(fb)) {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        const double tol_th = std::max(
            2.0 * eps * std::max(1.0, std::abs(b)),
            0.5 * eff_t_tol / span);
        const double xm = 0.5 * (c - b);
        if (std::abs(xm) <= tol_th || fb == 0.0) {
            // Re-evaluate at final b so scratch_y holds the exact state at the returned root.
            const mosaic_status st = eval_event_at_theta(
                spec, t0, span, dim, dense_eval, dense_ctx, b, scratch_y, &fb, &tb);
            if (st != MOSAIC_OK) return st;
            *out_theta = b;
            *out_t = tb;
            *out_g = fb;
            return MOSAIC_OK;
        }
        if (std::abs(e) >= tol_th && std::abs(fa) > std::abs(fb)) {
            const double s = fb / fa;
            double p = 0.0;
            double q = 0.0;
            if (a == c) {
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {
                q = fa / fc;
                const double r = fb / fc;
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0));
                q = (q - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0) {
                q = -q;
            }
            p = std::abs(p);
            const double min1 = 3.0 * xm * q - std::abs(tol_th * q);
            const double min2 = std::abs(e * q);
            if (2.0 * p < std::min(min1, min2)) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if (std::abs(d) > tol_th) {
            b += d;
        } else {
            b += (xm >= 0.0) ? tol_th : -tol_th;
        }
        b = std::clamp(b, th_a, th_b);
        const mosaic_status st = eval_event_at_theta(
            spec, t0, span, dim, dense_eval, dense_ctx, b, scratch_y, &fb, &tb);
        if (st != MOSAIC_OK) return st;
    }

    // Guaranteed midpoint fallback after iteration cap.
    const double mid = 0.5 * (a + b);
    double gm = 0.0;
    double tm = 0.0;
    const mosaic_status st = eval_event_at_theta(
        spec, t0, span, dim, dense_eval, dense_ctx, mid, scratch_y, &gm, &tm);
    if (st != MOSAIC_OK) return st;
    *out_theta = mid;
    *out_t = tm;
    *out_g = gm;
    return MOSAIC_OK;
}

void insert_event_chronological(
    EventRecord *records,
    double *states,
    std::size_t dim,
    std::size_t max_out,
    std::size_t *count,
    const EventRecord &rec,
    const double *state_vec) noexcept {
    if (max_out == 0) return;
    std::size_t pos = *count;
    if (pos == max_out) {
        const EventRecord &last = records[max_out - 1];
        if (rec.t > last.t || (rec.t == last.t && rec.event_index >= last.event_index)) {
            return;
        }
        // Reuse state slot of displaced latest record (zero heap alloc, zero row shifts).
        const std::size_t reused_off = last.state_offset;
        EventRecord placed = rec;
        placed.state_offset = reused_off;
        if (states != nullptr) {
            std::memcpy(states + reused_off, state_vec, dim * sizeof(double));
        }
        std::size_t i = max_out - 1;
        while (i > 0 && (placed.t < records[i - 1].t ||
                         (placed.t == records[i - 1].t &&
                          placed.event_index < records[i - 1].event_index))) {
            records[i] = records[i - 1];
            --i;
        }
        records[i] = placed;
        return;
    }

    const std::size_t off = pos * dim;
    EventRecord placed = rec;
    placed.state_offset = off;
    if (states != nullptr) {
        std::memcpy(states + off, state_vec, dim * sizeof(double));
    }
    while (pos > 0 && (placed.t < records[pos - 1].t ||
                       (placed.t == records[pos - 1].t &&
                        placed.event_index < records[pos - 1].event_index))) {
        records[pos] = records[pos - 1];
        --pos;
    }
    records[pos] = placed;
    ++(*count);
}

}  // namespace

mosaic_status find_step_events(
    double t0,
    double t1,
    std::size_t dimension,
    mosaic_dense_eval_fn dense_eval,
    void *dense_ctx,
    const EventSpec *specs,
    std::size_t num_events,
    double *scratch_y,
    double *scratch_y_best,
    EventRecord *out_records,
    double *out_states,
    std::size_t max_out,
    std::size_t *out_count,
    bool *out_terminal_triggered,
    double *out_terminal_theta,
    std::size_t subintervals) noexcept {
    if (out_count == nullptr || out_terminal_triggered == nullptr || out_terminal_theta == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    *out_count = 0;
    *out_terminal_triggered = false;
    *out_terminal_theta = 1.0;

    if (num_events == 0) {
        return MOSAIC_OK;
    }
    if (specs == nullptr || dense_eval == nullptr || scratch_y == nullptr ||
        scratch_y_best == nullptr || out_records == nullptr || max_out == 0 ||
        dimension == 0 || subintervals == 0 || !std::isfinite(t0) || !std::isfinite(t1) ||
        !(t1 > t0)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const double span = t1 - t0;

    for (std::size_t ei = 0; ei < num_events; ++ei) {
        const EventSpec &spec = specs[ei];
        if (spec.eval == nullptr || spec.direction < -1 || spec.direction > 1) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        double th_a = 0.0;
        double ta = t0;
        double ga = 0.0;
        mosaic_status st = eval_event_at_theta(
            spec, t0, span, dimension, dense_eval, dense_ctx, th_a, scratch_y, &ga, &ta);
        if (st != MOSAIC_OK) return st;

        for (std::size_t s = 1; s <= subintervals; ++s) {
            const double th_b = (s == subintervals)
                                    ? 1.0
                                    : (static_cast<double>(s) / static_cast<double>(subintervals));
            double tb = t1;
            double gb = 0.0;
            st = eval_event_at_theta(
                spec, t0, span, dimension, dense_eval, dense_ctx, th_b, scratch_y, &gb, &tb);
            if (st != MOSAIC_OK) return st;

            int dir_crossed = 0;
            bool exact_at_b = false;
            if (ga < 0.0 && gb > 0.0) {
                dir_crossed = +1;
            } else if (ga > 0.0 && gb < 0.0) {
                dir_crossed = -1;
            } else if (ga != 0.0 && gb == 0.0) {
                if (s < subintervals) {
                    // Peek at next sub-interval node to reject tangential even-multiplicity zeros.
                    const double th_c =
                        (s + 1 == subintervals)
                            ? 1.0
                            : (static_cast<double>(s + 1) / static_cast<double>(subintervals));
                    double tc = t1;
                    double gc = 0.0;
                    st = eval_event_at_theta(
                        spec, t0, span, dimension, dense_eval, dense_ctx, th_c,
                        scratch_y_best, &gc, &tc);
                    if (st != MOSAIC_OK) return st;
                    if (ga < 0.0 && gc > 0.0) {
                        dir_crossed = +1;
                        exact_at_b = true;
                    } else if (ga > 0.0 && gc < 0.0) {
                        dir_crossed = -1;
                        exact_at_b = true;
                    }
                } else {
                    dir_crossed = (ga < 0.0) ? +1 : -1;
                    exact_at_b = true;
                }
            }

            if (dir_crossed != 0 && (spec.direction == 0 || spec.direction == dir_crossed)) {
                double th_root = th_b;
                double t_root = tb;
                double g_root = gb;
                if (exact_at_b) {
                    std::memcpy(scratch_y_best, scratch_y, dimension * sizeof(double));
                } else {
                    st = brent_dekker_refine(
                        spec, t0, span, dimension, dense_eval, dense_ctx,
                        th_a, ga, th_b, gb, scratch_y_best, &th_root, &t_root, &g_root);
                    if (st != MOSAIC_OK) return st;
                }
                EventRecord rec{};
                rec.event_index = ei;
                rec.t = t_root;
                rec.direction_crossed = dir_crossed;
                rec.terminal = spec.terminal;
                rec.g_val = g_root;
                insert_event_chronological(
                    out_records, out_states, dimension, max_out, out_count, rec, scratch_y_best);
            }

            th_a = th_b;
            ga = gb;
        }
    }

    for (std::size_t i = 0; i < *out_count; ++i) {
        if (out_records[i].terminal) {
            *out_terminal_triggered = true;
            *out_terminal_theta = std::clamp((out_records[i].t - t0) / span, 0.0, 1.0);
            *out_count = i + 1;
            break;
        }
    }
    return MOSAIC_OK;
}

// ============================================================================
// PolyAutoSession
// ============================================================================
mosaic_status PolyAutoSession::dense_eval_trampoline(
    void *ctx, double theta, double *y_out) noexcept {
    const auto *self = static_cast<const PolyAutoSession *>(ctx);
    return self->evaluate_dense(theta, y_out);
}

AutoActiveMethod PolyAutoSession::chosen_stiff_method() const noexcept {
    if (config_.regime_policy == SessionRegimePolicy::StiffBdf || config_.prefer_bdf_for_stiff) {
        return AutoActiveMethod::Bdf;
    }
    const bool has_banded_j =
        system_.has_banded_structure &&
        (system_.jacobian_banded != nullptr ||
         (system_.jacobian_dense != nullptr && system_.dimension <= config_.max_dense_dim));
    if (has_banded_j) {
        return AutoActiveMethod::Rodas5pBanded;
    }
    return AutoActiveMethod::Rodas5pDense;
}

mosaic_status PolyAutoSession::configure(
    const mosaic_system_vtable_v2 &system,
    void *ctx,
    mosaic_derivative_policy derivative_policy,
    const double *y0,
    const double *schedule,
    std::size_t schedule_len,
    const PolyAutoConfig &config,
    const EventSpec *events,
    std::size_t num_events,
    const double *atol_vector,
    SessionEpochs epochs,
    RegimeProbeHook probe_hook) {
    initialized_ = false;
    completed_ = false;
    stopped_ = false;
    terminal_event_triggered_ = false;
    initial_events_checked_ = false;
    pending_switch_ = false;
    stop_status_ = MOSAIC_OK;

    if (system.abi_version != MOSAIC_ODE_ABI_VERSION || system.dimension == 0 ||
        system.rhs == nullptr || y0 == nullptr || schedule == nullptr || schedule_len < 2 ||
        !all_finite(y0, system.dimension)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (system.system_scope != MOSAIC_SYSTEM_ODE_IDENTITY_MASS) {
        return MOSAIC_UNSUPPORTED_CAPABILITY;
    }
    if (num_events > 0 && events == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (num_events > 0 && config.max_recorded_events == 0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (config.event_subintervals == 0 || config.reject_window_size == 0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0; i < schedule_len; ++i) {
        if (!std::isfinite(schedule[i])) return MOSAIC_INVALID_ARGUMENT;
        if (i > 0 && !(schedule[i] > schedule[i - 1])) return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0; i < num_events; ++i) {
        if (events[i].eval == nullptr || events[i].direction < -1 || events[i].direction > 1) {
            return MOSAIC_INVALID_ARGUMENT;
        }
    }

    const bool has_banded_j =
        system.has_banded_structure &&
        (system.jacobian_banded != nullptr ||
         (system.jacobian_dense != nullptr && system.dimension <= config.max_dense_dim));
    const bool has_dense_j = system.jacobian_dense != nullptr;
    const bool can_fd_dense =
        derivative_policy == MOSAIC_DERIV_ALLOW_FD && system.dimension <= config.max_dense_dim;
    const bool nonauto_ok =
        system.is_autonomous || system.time_derivative != nullptr ||
        derivative_policy == MOSAIC_DERIV_ALLOW_FD;
    const bool can_stiff =
        (derivative_policy != MOSAIC_DERIV_FORBIDDEN) && nonauto_ok &&
        (has_banded_j || (has_dense_j && system.dimension <= config.max_dense_dim) || can_fd_dense);

    if ((config.regime_policy == SessionRegimePolicy::StiffRodas5p ||
         config.regime_policy == SessionRegimePolicy::StiffBdf) &&
        !can_stiff) {
        return MOSAIC_PERMISSION_DENIED;
    }

    system_ = system;
    ctx_ = ctx;
    deriv_policy_ = derivative_policy;
    config_ = config;
    config_.adaptive.unclipped_dense_schedule = true;
    config_.bdf.adaptive = config_.adaptive;
    epochs_ = epochs;
    probe_hook_ = probe_hook;
    dim_ = system.dimension;
    can_stiff_ = can_stiff;

    schedule_.assign(schedule, schedule + schedule_len);
    atol_vec_.resize(dim_);
    if (atol_vector != nullptr) {
        std::memcpy(atol_vec_.data(), atol_vector, dim_ * sizeof(double));
    } else {
        std::fill(atol_vec_.begin(), atol_vec_.end(), config_.adaptive.atol);
    }
    y_.assign(y0, y0 + dim_);
    scratch_y_.assign(dim_, 0.0);
    scratch_y_best_.assign(dim_, 0.0);
    scratch_f_.assign(dim_, 0.0);

    if (num_events > 0) {
        event_specs_.assign(events, events + num_events);
    } else {
        event_specs_.clear();
    }
    event_records_.clear();
    event_records_.reserve(config_.max_recorded_events);
    event_states_.assign(config_.max_recorded_events * dim_, 0.0);
    event_count_ = 0;
    dropped_events_ = 0;
    terminal_event_record_ = EventRecord{};
    terminal_event_state_.assign(dim_, 0.0);
    const std::size_t step_buf_cap = std::max(config_.max_recorded_events, num_events);
    step_event_buf_.assign(step_buf_cap, EventRecord{});
    step_event_states_.assign(step_buf_cap * dim_, 0.0);

    reject_ring_.assign(config_.reject_window_size, 0);
    reject_ring_pos_ = 0;
    reject_ring_filled_ = 0;

    t_ = schedule_.front();
    t_final_ = schedule_.back();
    last_t0_ = t_;
    last_t1_ = t_;
    last_h_ = 0.0;
    last_stiffness_proxy_ = 0.0;
    has_last_step_ = false;
    regime_switches_ = 0;
    steps_since_switch_ = 0;
    total_attempts_ = 0;
    total_fsal_reuses_ = 0;
    stiff_streak_ = 0;
    nonstiff_streak_ = 0;
    probe_generation_ = 0;
    mosaic_work_counters_reset(&archived_counters_);
    mosaic_work_counters_reset(&total_counters_);
    mosaic_work_counters_reset(&active_snapshot_);

    // Pre-allocate sub-solver workspaces once so regime switching performs zero heap allocations.
    const double span_sched[2] = {t_, t_final_};
    const double *atol_ptr = (atol_vector != nullptr) ? atol_vec_.data() : nullptr;
    AdaptiveStepConfig sub_cfg = config_.adaptive;
    if (config_.adaptive.audit_cb != nullptr) {
        sub_cfg.audit_cb = &PolyAutoSession::audit_relay;
        sub_cfg.audit_ctx = this;
    }

    mosaic_status st = explicit_sess_.configure(
        config_.initial_explicit, system_, ctx_, y_.data(), span_sched, 2,
        sub_cfg, atol_ptr, epochs_);
    if (st != MOSAIC_OK) return st;

    if (can_stiff_) {
        const Rodas5pBackend rbe =
            has_banded_j ? Rodas5pBackend::Banded : Rodas5pBackend::Dense;
        st = rodas_ws_.configure_schedule(
            rbe, system_, ctx_, deriv_policy_, y_.data(), span_sched, 2,
            sub_cfg, atol_ptr, epochs_);
        if (st != MOSAIC_OK) return st;

        BdfConfig bcfg = config_.bdf;
        bcfg.adaptive = sub_cfg;
        bcfg.use_banded_lu = has_banded_j;
        st = bdf_ws_.configure_schedule(
            system_, ctx_, deriv_policy_, y_.data(), span_sched, 2,
            bcfg, atol_ptr, epochs_);
        if (st != MOSAIC_OK) return st;
    }

    if (config_.regime_policy == SessionRegimePolicy::StiffRodas5p) {
        active_method_ = has_banded_j ? AutoActiveMethod::Rodas5pBanded
                                      : AutoActiveMethod::Rodas5pDense;
    } else if (config_.regime_policy == SessionRegimePolicy::StiffBdf) {
        active_method_ = AutoActiveMethod::Bdf;
    } else {
        active_method_ = (config_.initial_explicit == ExplicitRkMethod::Tsit5)
                             ? AutoActiveMethod::Tsit5
                             : AutoActiveMethod::Dopri5;
    }

    initialized_ = true;
    return MOSAIC_OK;
}

void PolyAutoSession::accumulate_active_counters() noexcept {
    SessionCheckpointView view{};
    if (active_is_explicit()) {
        view = explicit_sess_.checkpoint();
    } else if (active_method_ == AutoActiveMethod::Bdf) {
        view = bdf_ws_.checkpoint();
    } else {
        view = rodas_ws_.checkpoint();
    }
    const mosaic_work_counters &c = *view.counters;
    total_counters_.rhs_evals = archived_counters_.rhs_evals + c.rhs_evals;
    total_counters_.jvp_evals = archived_counters_.jvp_evals + c.jvp_evals;
    total_counters_.jacobian_evals = archived_counters_.jacobian_evals + c.jacobian_evals;
    total_counters_.time_deriv_evals = archived_counters_.time_deriv_evals + c.time_deriv_evals;
    total_counters_.fd_rhs_evals = archived_counters_.fd_rhs_evals + c.fd_rhs_evals;
    total_counters_.residual_evals = archived_counters_.residual_evals + c.residual_evals;
    total_counters_.linear_factorizations =
        archived_counters_.linear_factorizations + c.linear_factorizations;
    total_counters_.linear_solves = archived_counters_.linear_solves + c.linear_solves;
    total_counters_.krylov_iterations = archived_counters_.krylov_iterations + c.krylov_iterations;
    total_counters_.newton_iterations = archived_counters_.newton_iterations + c.newton_iterations;
    total_counters_.accepted_steps = archived_counters_.accepted_steps + c.accepted_steps;
    total_counters_.rejected_steps = archived_counters_.rejected_steps + c.rejected_steps;
    total_counters_.shadow_probes_discarded =
        archived_counters_.shadow_probes_discarded + c.shadow_probes_discarded;
    total_counters_.topology_evals = archived_counters_.topology_evals + c.topology_evals;
    total_counters_.eess_candidate_evals =
        archived_counters_.eess_candidate_evals + c.eess_candidate_evals;
    total_counters_.homotopy_step_evals =
        archived_counters_.homotopy_step_evals + c.homotopy_step_evals;
    total_counters_.fallbacks = archived_counters_.fallbacks + c.fallbacks;
    total_counters_.hot_loop_heap_allocs =
        archived_counters_.hot_loop_heap_allocs + c.hot_loop_heap_allocs;
    active_snapshot_ = c;
}

void PolyAutoSession::sync_state_from_active() noexcept {
    if (active_is_explicit()) {
        t_ = explicit_sess_.current_time();
        std::memcpy(y_.data(), explicit_sess_.current_state(), dim_ * sizeof(double));
        has_last_step_ = explicit_sess_.has_last_step();
        last_t0_ = explicit_sess_.last_step_t0();
        last_t1_ = explicit_sess_.last_step_t1();
        last_h_ = explicit_sess_.last_step_h();
    } else if (active_method_ == AutoActiveMethod::Bdf) {
        t_ = bdf_ws_.current_time();
        std::memcpy(y_.data(), bdf_ws_.current_state(), dim_ * sizeof(double));
        has_last_step_ = bdf_ws_.has_last_step();
        last_t0_ = bdf_ws_.last_step_t0();
        last_t1_ = bdf_ws_.last_step_t1();
        last_h_ = bdf_ws_.last_step_h();
    } else {
        t_ = rodas_ws_.current_time();
        std::memcpy(y_.data(), rodas_ws_.current_state(), dim_ * sizeof(double));
        has_last_step_ = rodas_ws_.has_last_step();
        last_t0_ = rodas_ws_.last_step_t0();
        last_t1_ = rodas_ws_.last_step_t1();
        last_h_ = rodas_ws_.last_step_h();
    }
}

void PolyAutoSession::record_attempt_outcome(bool rejected) noexcept {
    reject_ring_[reject_ring_pos_] = rejected ? 1u : 0u;
    reject_ring_pos_ = (reject_ring_pos_ + 1u) % config_.reject_window_size;
    if (reject_ring_filled_ < config_.reject_window_size) {
        ++reject_ring_filled_;
    }
}

std::uint32_t PolyAutoSession::recent_rejections() const noexcept {
    std::uint32_t sum = 0;
    for (std::uint32_t i = 0; i < reject_ring_filled_; ++i) {
        sum += reject_ring_[i];
    }
    return sum;
}

double PolyAutoSession::compute_explicit_stiffness_proxy() const noexcept {
    if (!explicit_sess_.has_last_step()) return 0.0;
    const double hw_est = explicit_sess_.last_stiffness_estimate();
    const double dy = vec_l2_diff(
        explicit_sess_.current_state(), explicit_sess_.last_step_y0(), dim_);
    const double y0n = vec_l2(explicit_sess_.last_step_y0(), dim_);
    double ep_est = 0.0;
    if (dy > 1.0e-12 * (1.0 + y0n)) {
        const double df = vec_l2_diff(
            explicit_sess_.last_step_k6(), explicit_sess_.last_step_k0(), dim_);
        ep_est = explicit_sess_.last_step_h() * (df / dy);
    }
    return std::max(hw_est, ep_est);
}

double PolyAutoSession::compute_implicit_stiffness_proxy(
    double t0, const double *y0, const double *f0, double t1, const double *y1) noexcept {
    const double dy = vec_l2_diff(y1, y0, dim_);
    const double y0n = vec_l2(y0, dim_);
    if (!(dy > 1.0e-12 * (1.0 + y0n))) {
        return 1.0e9;  // Indeterminate; stay conservative in stiff regime.
    }
    (void)t0;
    mosaic_work_counters local{};
    mosaic_work_counters_reset(&local);
    GuardedSystemInvoker invoker(
        &system_, ctx_, MOSAIC_DERIV_FORBIDDEN, MOSAIC_DERIV_MODE_FUNCTION_ONLY, &local);
    const mosaic_status st = invoker.eval_rhs(t1, y1, scratch_f_.data());
    archived_counters_.rhs_evals += local.rhs_evals;
    if (st != MOSAIC_OK || !all_finite(scratch_f_.data(), dim_)) {
        return 1.0e9;
    }
    const double df = vec_l2_diff(scratch_f_.data(), f0, dim_);
    return (t1 - t0) * (df / dy);
}

void PolyAutoSession::audit_relay(void *ctx, const StepAuditRecord &rec) noexcept {
    auto *self = static_cast<PolyAutoSession *>(ctx);
    if (self == nullptr || self->config_.adaptive.audit_cb == nullptr) return;
    StepAuditRecord shifted = rec;
    shifted.step_index = self->archived_counters_.accepted_steps + rec.step_index;
    self->config_.adaptive.audit_cb(self->config_.adaptive.audit_ctx, shifted);
}

mosaic_status PolyAutoSession::switch_to_method(
    AutoActiveMethod target, double initial_h) noexcept {
    if (target == active_method_) return MOSAIC_OK;
    if (target != AutoActiveMethod::Dopri5 && target != AutoActiveMethod::Tsit5 && !can_stiff_) {
        return MOSAIC_PERMISSION_DENIED;
    }

    // Archive completed solver counters & attempts before reconfiguring target solver.
    SessionCheckpointView prev_view{};
    if (active_is_explicit()) {
        prev_view = explicit_sess_.checkpoint();
    } else if (active_method_ == AutoActiveMethod::Bdf) {
        prev_view = bdf_ws_.checkpoint();
    } else {
        prev_view = rodas_ws_.checkpoint();
    }
    mosaic_work_counters_accumulate(&archived_counters_, prev_view.counters);
    total_attempts_ += prev_view.attempts;
    total_fsal_reuses_ += prev_view.fsal_reuses;

    const double span = t_final_ - t_;
    if (!(span > 0.0)) {
        completed_ = true;
        return MOSAIC_OK;
    }
    const std::uint64_t rem_attempts =
        (config_.adaptive.max_attempts > total_attempts_)
            ? (config_.adaptive.max_attempts - total_attempts_)
            : 0;
    if (rem_attempts == 0) {
        return MOSAIC_RESOURCE_EXHAUSTED;
    }
    AdaptiveStepConfig scfg = config_.adaptive;
    if (config_.adaptive.audit_cb != nullptr) {
        scfg.audit_cb = &PolyAutoSession::audit_relay;
        scfg.audit_ctx = this;
    }
    scfg.max_attempts = rem_attempts;
    scfg.unclipped_dense_schedule = true;
    scfg.initial_step = std::clamp(initial_h, scfg.min_step, std::min(scfg.max_step, span));
    const double span_sched[2] = {t_, t_final_};

    mosaic_status st = MOSAIC_OK;
    if (target == AutoActiveMethod::Dopri5 || target == AutoActiveMethod::Tsit5) {
        const ExplicitRkMethod m =
            (target == AutoActiveMethod::Tsit5) ? ExplicitRkMethod::Tsit5 : ExplicitRkMethod::Dopri5;
        st = explicit_sess_.configure(
            m, system_, ctx_, y_.data(), span_sched, 2, scfg, atol_vec_.data(), epochs_);
    } else if (target == AutoActiveMethod::Bdf) {
        BdfConfig bcfg = config_.bdf;
        bcfg.adaptive = scfg;
        bcfg.use_banded_lu =
            system_.has_banded_structure &&
            (system_.jacobian_banded != nullptr ||
             (system_.jacobian_dense != nullptr && system_.dimension <= config_.max_dense_dim));
        st = bdf_ws_.configure_schedule(
            system_, ctx_, deriv_policy_, y_.data(), span_sched, 2, bcfg, atol_vec_.data(), epochs_);
    } else {
        const Rodas5pBackend rbe =
            (target == AutoActiveMethod::Rodas5pBanded) ? Rodas5pBackend::Banded
                                                        : Rodas5pBackend::Dense;
        st = rodas_ws_.configure_schedule(
            rbe, system_, ctx_, deriv_policy_, y_.data(), span_sched, 2, scfg, atol_vec_.data(), epochs_);
    }
    if (st != MOSAIC_OK) return st;

    active_method_ = target;
    ++regime_switches_;
    steps_since_switch_ = 0;
    stiff_streak_ = 0;
    nonstiff_streak_ = 0;
    has_last_step_ = false;
    std::fill(reject_ring_.begin(), reject_ring_.end(), 0);
    reject_ring_pos_ = 0;
    reject_ring_filled_ = 0;
    mosaic_work_counters_reset(&active_snapshot_);
    accumulate_active_counters();
    return MOSAIC_OK;
}

mosaic_status PolyAutoSession::advance_one_step(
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

    // Apply any deferred regime switch at the start of the next step so the outgoing solver's
    // dense output remained valid across [last_t0_, last_t1_] after the triggering step.
    if (pending_switch_) {
        const AutoActiveMethod target = pending_target_method_;
        const double h_init = pending_switch_h_;
        pending_switch_ = false;
        const mosaic_status sw_st = switch_to_method(target, h_init);
        if (sw_st != MOSAIC_OK) {
            stopped_ = true;
            stop_status_ = sw_st;
            *out_advance = SessionAdvance::Stopped;
            return sw_st;
        }
    }

    const std::uint64_t rej_before = total_counters_.rejected_steps;
    SessionAdvance adv = SessionAdvance::Checkpoint;
    mosaic_status st = MOSAIC_OK;

    if (active_is_explicit()) {
        st = explicit_sess_.advance_one_step(attempt_quota, epochs, &adv, max_target);
    } else if (active_method_ == AutoActiveMethod::Bdf) {
        st = bdf_ws_.advance_one_step(attempt_quota, epochs, &adv, max_target);
    } else {
        st = rodas_ws_.advance_one_step(attempt_quota, epochs, &adv, max_target);
    }

    accumulate_active_counters();
    const std::uint64_t rej_added = total_counters_.rejected_steps - rej_before;
    for (std::uint64_t r = 0; r < rej_added; ++r) {
        record_attempt_outcome(true);
    }

    if (st != MOSAIC_OK) {
        stopped_ = true;
        stop_status_ = st;
        *out_advance = SessionAdvance::Stopped;
        return st;
    }
    if (adv == SessionAdvance::Yield) {
        has_last_step_ = false;
        *out_advance = SessionAdvance::Yield;
        return MOSAIC_OK;
    }

    record_attempt_outcome(false);
    sync_state_from_active();
    ++steps_since_switch_;

    // Run zero-alloc Brent-Dekker event detection on the newly committed dense step BEFORE switching.
    // Always scan even when max_recorded_events is full so terminal events are never missed.
    if (!event_specs_.empty() && has_last_step_ && last_t1_ > last_t0_) {
        std::size_t found = 0;
        bool term_hit = false;
        double term_theta = 1.0;

        // Check exact t0 root once on the very first step [schedule_.front(), t1].
        if (!initial_events_checked_ && last_t0_ == schedule_.front()) {
            initial_events_checked_ = true;
            const double span0 = last_t1_ - last_t0_;
            const double th_probe = 1.0 / static_cast<double>(config_.event_subintervals);
            bool init_term_hit = false;
            std::size_t init_found = 0;
            for (std::size_t ei = 0; ei < event_specs_.size(); ++ei) {
                const EventSpec &spec = event_specs_[ei];
                double g0 = 0.0;
                double t_init = last_t0_;
                st = eval_event_at_theta(
                    spec, last_t0_, span0, dim_, &PolyAutoSession::dense_eval_trampoline, this,
                    0.0, scratch_y_.data(), &g0, &t_init);
                if (st != MOSAIC_OK) {
                    stopped_ = true;
                    stop_status_ = st;
                    *out_advance = SessionAdvance::Stopped;
                    return st;
                }
                if (g0 == 0.0) {
                    double outgoing = 0.0;
                    double th_p = th_probe;
                    for (int ps = 0; ps < 16; ++ps) {
                        double t_probe = last_t0_;
                        st = eval_event_at_theta(
                            spec, last_t0_, span0, dim_, &PolyAutoSession::dense_eval_trampoline, this,
                            th_p, scratch_y_best_.data(), &outgoing, &t_probe);
                        if (st != MOSAIC_OK) {
                            stopped_ = true;
                            stop_status_ = st;
                            *out_advance = SessionAdvance::Stopped;
                            return st;
                        }
                        if (outgoing != 0.0) break;
                        th_p *= 0.5;
                        if (!(last_t0_ + th_p * span0 > last_t0_)) break;
                    }
                    if (spec.direction == 0 || static_cast<double>(spec.direction) * outgoing > 0.0) {
                        // Re-evaluate state at theta=0.0 into scratch_y_ before recording.
                        st = dense_eval_trampoline(this, 0.0, scratch_y_.data());
                        if (st != MOSAIC_OK) {
                            stopped_ = true;
                            stop_status_ = st;
                            *out_advance = SessionAdvance::Stopped;
                            return st;
                        }
                        EventRecord rec{};
                        rec.event_index = ei;
                        rec.t = last_t0_;
                        rec.direction_crossed = (outgoing > 0.0) ? +1 : ((outgoing < 0.0) ? -1 : 0);
                        rec.terminal = spec.terminal;
                        rec.g_val = g0;
                        if (init_found < step_event_buf_.size()) {
                            insert_event_chronological(
                                step_event_buf_.data(), step_event_states_.data(), dim_,
                                step_event_buf_.size(), &init_found, rec, scratch_y_.data());
                        }
                    }
                }
            }
            for (std::size_t i = 0; i < init_found; ++i) {
                const EventRecord &src = step_event_buf_[i];
                if (event_count_ < config_.max_recorded_events) {
                    const std::size_t dst_off = event_count_ * dim_;
                    std::memcpy(
                        event_states_.data() + dst_off,
                        step_event_states_.data() + src.state_offset,
                        dim_ * sizeof(double));
                    EventRecord dst = src;
                    dst.state_offset = dst_off;
                    event_records_.push_back(dst);
                    ++event_count_;
                } else {
                    ++dropped_events_;
                }
                if (src.terminal) {
                    init_term_hit = true;
                    terminal_event_record_ = src;
                    terminal_event_record_.state_offset = 0;
                    std::memcpy(
                        terminal_event_state_.data(),
                        step_event_states_.data() + src.state_offset,
                        dim_ * sizeof(double));
                    break;
                }
            }
            if (init_term_hit) {
                if (active_is_explicit()) {
                    (void)explicit_sess_.truncate_to_event(terminal_event_record_.t, terminal_event_state_.data());
                } else if (active_method_ == AutoActiveMethod::Bdf) {
                    (void)bdf_ws_.truncate_to_event(terminal_event_record_.t, terminal_event_state_.data());
                } else {
                    (void)rodas_ws_.truncate_to_event(terminal_event_record_.t, terminal_event_state_.data());
                }
                t_ = terminal_event_record_.t;
                std::memcpy(y_.data(), terminal_event_state_.data(), dim_ * sizeof(double));
                has_last_step_ = false;
                pending_switch_ = false;
                completed_ = false;
                terminal_event_triggered_ = true;
                stopped_ = true;
                stop_status_ = MOSAIC_OK;
                *out_advance = SessionAdvance::Stopped;
                return MOSAIC_OK;
            }
        }

        st = find_step_events(
            last_t0_, last_t1_, dim_,
            &PolyAutoSession::dense_eval_trampoline, this,
            event_specs_.data(), event_specs_.size(),
            scratch_y_.data(), scratch_y_best_.data(),
            step_event_buf_.data(), step_event_states_.data(),
            step_event_buf_.size(), &found, &term_hit, &term_theta,
            config_.event_subintervals);
        if (st != MOSAIC_OK) {
            stopped_ = true;
            stop_status_ = st;
            *out_advance = SessionAdvance::Stopped;
            return st;
        }
        for (std::size_t i = 0; i < found; ++i) {
            const EventRecord &src = step_event_buf_[i];
            if (event_count_ < config_.max_recorded_events) {
                const std::size_t dst_off = event_count_ * dim_;
                std::memcpy(
                    event_states_.data() + dst_off,
                    step_event_states_.data() + src.state_offset,
                    dim_ * sizeof(double));
                EventRecord dst = src;
                dst.state_offset = dst_off;
                event_records_.push_back(dst);
                ++event_count_;
            } else {
                ++dropped_events_;
            }
        }
        if (term_hit && found > 0) {
            const EventRecord &trec = step_event_buf_[found - 1];
            const double *tstate = step_event_states_.data() + trec.state_offset;
            terminal_event_record_ = trec;
            terminal_event_record_.state_offset = 0;
            std::memcpy(terminal_event_state_.data(), tstate, dim_ * sizeof(double));
            if (active_is_explicit()) {
                (void)explicit_sess_.truncate_to_event(trec.t, tstate);
            } else if (active_method_ == AutoActiveMethod::Bdf) {
                (void)bdf_ws_.truncate_to_event(trec.t, tstate);
            } else {
                (void)rodas_ws_.truncate_to_event(trec.t, tstate);
            }
            t_ = trec.t;
            std::memcpy(y_.data(), tstate, dim_ * sizeof(double));
            has_last_step_ = false;
            pending_switch_ = false;
            completed_ = false;
            terminal_event_triggered_ = true;
            stopped_ = true;
            stop_status_ = MOSAIC_OK;
            *out_advance = SessionAdvance::Stopped;
            return MOSAIC_OK;
        }
    }

    if (adv == SessionAdvance::Complete || t_ >= t_final_) {
        completed_ = true;
        pending_switch_ = false;
        *out_advance = SessionAdvance::Complete;
        return MOSAIC_OK;
    }

    // Hysteretic stiffness monitoring & optional NdShadowProbe hint at step boundary.
    // Switches are deferred to the start of the next advance_one_step so dense output remains
    // valid on the switching step [last_t0_, last_t1_].
    if (config_.regime_policy == SessionRegimePolicy::Auto && can_stiff_) {
        int probe_regime = -1;
        if (probe_hook_.poll_regime != nullptr) {
            double nonnorm = 0.0;
            probe_regime = probe_hook_.poll_regime(probe_hook_.ctx, ++probe_generation_, &nonnorm);
        }

        if (active_is_explicit()) {
            const double proxy = compute_explicit_stiffness_proxy();
            last_stiffness_proxy_ = proxy;
            if (proxy >= config_.stiff_proxy_threshold) {
                ++stiff_streak_;
            } else {
                stiff_streak_ = 0;
            }
            const std::uint32_t rrej = recent_rejections();
            const bool probe_stiff = (probe_regime == 1);  // companion Regime::Stiff == 1
            const bool streak_trigger =
                (stiff_streak_ >= config_.stiff_dwell_steps) &&
                (steps_since_switch_ >= config_.min_switch_dwell);
            const bool cluster_trigger =
                (rrej >= config_.reject_cluster_threshold) &&
                (proxy >= config_.reject_stiff_proxy_floor || probe_stiff);
            const bool probe_trigger =
                probe_stiff && (steps_since_switch_ >= config_.min_switch_dwell) &&
                (proxy >= config_.nonstiff_proxy_threshold);

            if (streak_trigger || cluster_trigger || probe_trigger) {
                pending_switch_ = true;
                pending_target_method_ = chosen_stiff_method();
                pending_switch_h_ = std::max(config_.adaptive.min_step, 0.5 * last_h_);
            }
        } else {
            // Use h * ||J||_inf whenever a Jacobian has been computed (including exact ||J||_inf == 0.0).
            const bool has_j_inf = (active_method_ == AutoActiveMethod::Bdf)
                                       ? bdf_ws_.has_jacobian_inf_norm()
                                       : rodas_ws_.has_jacobian_inf_norm();
            double proxy = 0.0;
            if (has_j_inf) {
                const double j_inf = (active_method_ == AutoActiveMethod::Bdf)
                                         ? bdf_ws_.last_jacobian_inf_norm()
                                         : rodas_ws_.last_jacobian_inf_norm();
                proxy = last_h_ * j_inf;
            } else if (steps_since_switch_ >= 1) {
                const double *y0 = (active_method_ == AutoActiveMethod::Bdf)
                                       ? bdf_ws_.last_step_y0()
                                       : rodas_ws_.last_step_y0();
                const double *f0 = (active_method_ == AutoActiveMethod::Bdf)
                                       ? bdf_ws_.last_step_f0()
                                       : rodas_ws_.last_step_f0();
                proxy = compute_implicit_stiffness_proxy(last_t0_, y0, f0, last_t1_, y_.data());
                accumulate_active_counters();
            } else {
                proxy = config_.nonstiff_proxy_threshold;  // Wait 1 step if no Jacobian yet.
            }
            last_stiffness_proxy_ = proxy;
            const bool probe_nonstiff =
                (probe_regime == 0) && (proxy < 2.0 * config_.nonstiff_proxy_threshold);
            if (proxy < config_.nonstiff_proxy_threshold || probe_nonstiff) {
                ++nonstiff_streak_;
            } else {
                nonstiff_streak_ = 0;
            }
            if (nonstiff_streak_ >= config_.nonstiff_dwell_steps) {
                pending_switch_ = true;
                pending_target_method_ =
                    (config_.initial_explicit == ExplicitRkMethod::Tsit5)
                        ? AutoActiveMethod::Tsit5
                        : AutoActiveMethod::Dopri5;
                pending_switch_h_ = std::max(config_.adaptive.min_step, last_h_);
            }
        }
    }

    *out_advance = SessionAdvance::Checkpoint;
    return MOSAIC_OK;
}

mosaic_status PolyAutoSession::advance_to(
    double target_time,
    std::uint64_t attempt_quota,
    SessionEpochs epochs,
    SessionAdvance *out_advance) noexcept {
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
    if (!std::isfinite(target_time)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (target_time <= t_) {
        if (target_time == t_ || (has_last_step_ && target_time >= last_t0_)) {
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

    std::uint64_t remaining = attempt_quota;
    while (t_ < target_time) {
        if (remaining == 0) {
            *out_advance = SessionAdvance::Yield;
            return MOSAIC_OK;
        }
        const std::uint64_t att_before = total_counters_.accepted_steps + total_counters_.rejected_steps;
        SessionAdvance adv = SessionAdvance::Checkpoint;
        const mosaic_status st = advance_one_step(remaining, epochs, &adv);
        const std::uint64_t att_after = total_counters_.accepted_steps + total_counters_.rejected_steps;
        const std::uint64_t used = (att_after >= att_before) ? (att_after - att_before) : 0;
        remaining = (used < remaining) ? (remaining - used) : 0;
        if (st != MOSAIC_OK || adv == SessionAdvance::Stopped ||
            adv == SessionAdvance::Complete || adv == SessionAdvance::Yield) {
            *out_advance = adv;
            return st;
        }
    }
    *out_advance = (t_ >= t_final_) ? SessionAdvance::Complete : SessionAdvance::Checkpoint;
    return MOSAIC_OK;
}

mosaic_status PolyAutoSession::evaluate_dense(double theta, double *y_out) const noexcept {
    if (!initialized_ || !has_last_step_ || y_out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (active_is_explicit()) {
        return explicit_sess_.evaluate_dense(theta, y_out);
    }
    if (active_method_ == AutoActiveMethod::Bdf) {
        return bdf_ws_.evaluate_dense(theta, y_out);
    }
    return rodas_ws_.evaluate_dense(theta, y_out);
}

mosaic_status PolyAutoSession::next_output_via_dense(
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

SessionCheckpointView PolyAutoSession::checkpoint() const noexcept {
    SessionCheckpointView view{};
    SessionCheckpointView av{};
    if (active_is_explicit()) {
        av = explicit_sess_.checkpoint();
    } else if (active_method_ == AutoActiveMethod::Bdf) {
        av = bdf_ws_.checkpoint();
    } else {
        av = rodas_ws_.checkpoint();
    }
    view.t = t_;
    view.y = y_.data();
    view.dimension = dim_;
    view.proposed_h = av.proposed_h;
    view.attempts = total_attempts_ + av.attempts;
    view.accepted_steps = total_counters_.accepted_steps;
    view.rejected_steps = total_counters_.rejected_steps;
    view.fsal_reuses = total_fsal_reuses_ + av.fsal_reuses;
    view.stop_status = stop_status_;
    view.counters = &total_counters_;
    return view;
}

}  // namespace mosaic_ode
