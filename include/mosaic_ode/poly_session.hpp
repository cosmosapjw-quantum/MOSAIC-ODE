#ifndef MOSAIC_ODE_POLY_SESSION_HPP
#define MOSAIC_ODE_POLY_SESSION_HPP

#include "mosaic_ode/poly_backbone.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace mosaic_ode {

// ============================================================================
// 1. Zero-Alloc Brent-Dekker Event Engine
// ============================================================================
typedef mosaic_status (*mosaic_event_fn)(
    void *ctx, double t, const double *y, std::size_t dimension, double *out);

typedef mosaic_status (*mosaic_dense_eval_fn)(
    void *ctx, double theta, double *y_out) noexcept;

struct EventSpec {
    mosaic_event_fn eval{nullptr};
    void *ctx{nullptr};
    int direction{0};  // -1: falling only, 0: both, +1: rising only
    bool terminal{false};
    double tol{1.0e-13};
};

struct EventRecord {
    std::size_t event_index{0};
    double t{0.0};
    int direction_crossed{0};  // +1: rising, -1: falling
    bool terminal{false};
    double g_val{0.0};
    std::size_t state_offset{0};  // offset into caller/session event_states_ buffer (in doubles)
};

// Locate, refine (Brent-Dekker with bisection fallback), and chronologically sort all event
// crossings in (t0, t1] using sub-interval dense-output sampling (default N=8).
// Performs zero heap allocations. If a terminal event occurs, records are truncated strictly
// after the earliest terminal event and *out_terminal_theta is set in [0, 1].
[[nodiscard]] mosaic_status find_step_events(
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
    std::size_t subintervals = 8) noexcept;

// ============================================================================
// 2. Regime Policy & Optional NdShadowProbe Hook
// ============================================================================
enum class SessionRegimePolicy : std::uint8_t {
    Auto = 0,
    NonstiffOnly = 1,
    StiffRodas5p = 2,
    StiffBdf = 3,
};

inline constexpr SessionRegimePolicy MOSAIC_REGIME_AUTO = SessionRegimePolicy::Auto;

enum class AutoActiveMethod : std::uint8_t {
    Dopri5 = 0,
    Tsit5 = 1,
    Rodas5pDense = 2,
    Rodas5pBanded = 3,
    Bdf = 4,
};

// Optional non-CUDA callback hook wrapping mosaic_ode::gpu::NdShadowProbe::poll().
// poll_regime returns companion Regime integer (0=Nonstiff, 1=Stiff, 2=Oscillatory) or <0 if unavailable.
struct RegimeProbeHook {
    int (*poll_regime)(void *ctx, std::uint64_t generation, double *out_nonnorm_res) noexcept {nullptr};
    void *ctx{nullptr};
};

struct PolyAutoConfig {
    AdaptiveStepConfig adaptive{};
    BdfConfig bdf{};
    SessionRegimePolicy regime_policy{MOSAIC_REGIME_AUTO};
    ExplicitRkMethod initial_explicit{ExplicitRkMethod::Tsit5};
    bool prefer_bdf_for_stiff{false};
    std::size_t max_dense_dim{256};
    std::size_t max_recorded_events{64};
    std::size_t event_subintervals{8};

    // Stiffness-switch hysteresis parameters (Hairer-Wanner stage proxy: h * ||k6-k5|| / ||y6-y5||)
    double stiff_proxy_threshold{2.0};
    double reject_stiff_proxy_floor{1.2};
    double nonstiff_proxy_threshold{0.5};
    std::uint32_t stiff_dwell_steps{4};
    std::uint32_t reject_cluster_threshold{5};
    std::uint32_t reject_window_size{10};
    std::uint32_t nonstiff_dwell_steps{15};
    std::uint32_t min_switch_dwell{5};
};

// ============================================================================
// 3. PolyAutoSession (Explicit <-> Stiff Implicit + Dense Output + Events)
// ============================================================================
class PolyAutoSession {
public:
    PolyAutoSession() = default;

    [[nodiscard]] mosaic_status configure(
        const mosaic_system_vtable_v2 &system,
        void *ctx,
        mosaic_derivative_policy derivative_policy,
        const double *y0,
        const double *schedule,
        std::size_t schedule_len,
        const PolyAutoConfig &config = {},
        const EventSpec *events = nullptr,
        std::size_t num_events = 0,
        const double *atol_vector = nullptr,
        SessionEpochs epochs = {},
        RegimeProbeHook probe_hook = {});

    [[nodiscard]] mosaic_status advance_one_step(
        std::uint64_t attempt_quota,
        SessionEpochs epochs,
        SessionAdvance *out_advance,
        double max_target = std::numeric_limits<double>::quiet_NaN()) noexcept;

    [[nodiscard]] mosaic_status advance_to(
        double target_time,
        std::uint64_t attempt_quota,
        SessionEpochs epochs,
        SessionAdvance *out_advance) noexcept;

    [[nodiscard]] mosaic_status evaluate_dense(double theta, double *y_out) const noexcept;
    [[nodiscard]] mosaic_status next_output_via_dense(double t_query, double *y_out) const noexcept;

    [[nodiscard]] SessionCheckpointView checkpoint() const noexcept;
    [[nodiscard]] const mosaic_work_counters &counters() const noexcept { return total_counters_; }
    [[nodiscard]] AutoActiveMethod active_method() const noexcept { return active_method_; }
    [[nodiscard]] std::uint64_t regime_switches() const noexcept { return regime_switches_; }
    [[nodiscard]] const std::vector<EventRecord> &events() const noexcept { return event_records_; }
    [[nodiscard]] std::size_t event_count() const noexcept { return event_count_; }
    [[nodiscard]] const EventRecord &event(std::size_t idx) const noexcept { return event_records_[idx]; }
    [[nodiscard]] const double *event_state(std::size_t idx) const noexcept {
        return event_states_.data() + event_records_[idx].state_offset;
    }
    [[nodiscard]] std::size_t dropped_event_count() const noexcept { return dropped_events_; }
    [[nodiscard]] bool terminal_event_triggered() const noexcept { return terminal_event_triggered_; }
    [[nodiscard]] const EventRecord &terminal_event() const noexcept { return terminal_event_record_; }
    [[nodiscard]] const double *terminal_event_state() const noexcept {
        return terminal_event_state_.data();
    }
    [[nodiscard]] bool is_complete() const noexcept { return completed_; }
    [[nodiscard]] bool is_stopped() const noexcept { return stopped_; }
    [[nodiscard]] double current_time() const noexcept { return t_; }
    [[nodiscard]] const double *current_state() const noexcept { return y_.data(); }
    [[nodiscard]] std::size_t dimension() const noexcept { return dim_; }
    [[nodiscard]] double last_step_t0() const noexcept { return last_t0_; }
    [[nodiscard]] double last_step_t1() const noexcept { return last_t1_; }
    [[nodiscard]] double last_step_h() const noexcept { return last_h_; }
    [[nodiscard]] bool has_last_step() const noexcept { return has_last_step_; }
    [[nodiscard]] double last_stiffness_proxy() const noexcept { return last_stiffness_proxy_; }

private:
    [[nodiscard]] static mosaic_status dense_eval_trampoline(
        void *ctx, double theta, double *y_out) noexcept;
    static void audit_relay(void *ctx, const StepAuditRecord &rec) noexcept;
    [[nodiscard]] mosaic_status switch_to_method(
        AutoActiveMethod target, double initial_h) noexcept;
    void accumulate_active_counters() noexcept;
    void sync_state_from_active() noexcept;
    void record_attempt_outcome(bool rejected) noexcept;
    [[nodiscard]] double compute_explicit_stiffness_proxy() const noexcept;
    [[nodiscard]] double compute_implicit_stiffness_proxy(
        double t0, const double *y0, const double *f0, double t1, const double *y1) noexcept;
    [[nodiscard]] std::uint32_t recent_rejections() const noexcept;
    [[nodiscard]] bool can_switch_to_stiff() const noexcept { return can_stiff_; }
    [[nodiscard]] AutoActiveMethod chosen_stiff_method() const noexcept;
    [[nodiscard]] bool active_is_explicit() const noexcept {
        return active_method_ == AutoActiveMethod::Dopri5 ||
               active_method_ == AutoActiveMethod::Tsit5;
    }

    mosaic_system_vtable_v2 system_{};
    void *ctx_{nullptr};
    mosaic_derivative_policy deriv_policy_{MOSAIC_DERIV_FORBIDDEN};
    PolyAutoConfig config_{};
    SessionEpochs epochs_{};
    RegimeProbeHook probe_hook_{};

    std::size_t dim_{0};
    double t_{0.0};
    double t_final_{0.0};
    double last_t0_{0.0};
    double last_t1_{0.0};
    double last_h_{0.0};
    double last_stiffness_proxy_{0.0};
    bool has_last_step_{false};
    bool can_stiff_{false};
    bool initialized_{false};
    bool completed_{false};
    bool stopped_{false};
    bool terminal_event_triggered_{false};
    bool initial_events_checked_{false};
    bool pending_switch_{false};
    AutoActiveMethod pending_target_method_{AutoActiveMethod::Tsit5};
    double pending_switch_h_{0.0};
    mosaic_status stop_status_{MOSAIC_OK};

    AutoActiveMethod active_method_{AutoActiveMethod::Tsit5};
    std::uint64_t regime_switches_{0};
    std::uint64_t steps_since_switch_{0};
    std::uint64_t total_attempts_{0};
    std::uint64_t total_fsal_reuses_{0};
    std::uint32_t stiff_streak_{0};
    std::uint32_t nonstiff_streak_{0};
    std::uint64_t probe_generation_{0};
    std::uint32_t reject_ring_pos_{0};
    std::uint32_t reject_ring_filled_{0};
    std::vector<std::uint8_t> reject_ring_;

    mosaic_work_counters archived_counters_{};
    mosaic_work_counters total_counters_{};
    mosaic_work_counters active_snapshot_{};

    std::vector<double> schedule_;
    std::vector<double> atol_vec_;
    std::vector<double> y_;
    std::vector<double> scratch_y_;
    std::vector<double> scratch_y_best_;
    std::vector<double> scratch_f_;
    std::vector<EventSpec> event_specs_;
    std::vector<EventRecord> event_records_;
    std::vector<double> event_states_;
    std::size_t event_count_{0};
    std::size_t dropped_events_{0};
    EventRecord terminal_event_record_{};
    std::vector<double> terminal_event_state_;
    std::vector<EventRecord> step_event_buf_;
    std::vector<double> step_event_states_;

    PersistentExplicitSession explicit_sess_;
    Rodas5pWorkspace rodas_ws_;
    BdfNordsieckWorkspace bdf_ws_;
};

}  // namespace mosaic_ode

#endif
