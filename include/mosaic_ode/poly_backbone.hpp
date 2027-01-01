#ifndef MOSAIC_ODE_POLY_BACKBONE_HPP
#define MOSAIC_ODE_POLY_BACKBONE_HPP

#include "mosaic_ode/c_api.h"
#include "mosaic_ode/capabilities.hpp"
#include "mosaic_ode/telemetry.hpp"
#include "mosaic_ode/work_model.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace mosaic_ode {

enum class StepControllerKind : std::uint8_t {
    Integral = 0,
    Pi = 1,
    PredictiveCapped = 2,
};

struct StepAuditRecord {
    const char *method{nullptr};
    std::uint64_t step_index{0};
    std::size_t dim{0};
    int order{0};
    double t0{0.0};
    double t1{0.0};
    double h{0.0};
    double rtol{0.0};
    double atol{0.0};
    double wrms_reported{0.0};
    double backward_error_reported{0.0};
    bool enforce_nonnegativity{false};
    double nonneg_tol{0.0};
    const double *atol_vec{nullptr};
    const double *y0{nullptr};
    const double *y1{nullptr};
    const double *f0{nullptr};
    const double *stages{nullptr};
    const double *aux{nullptr};
    const double *err_or_delta{nullptr};
};

using StepAuditCallback = void (*)(void *user_ctx, const StepAuditRecord &rec) noexcept;

struct AdaptiveStepConfig {
    double atol{1.0e-9};
    double rtol{1.0e-6};
    double initial_step{0.0};  // 0 => automatic heuristic based on span and ||f0||
    double min_step{1.0e-15};
    double max_step{std::numeric_limits<double>::infinity()};
    std::uint64_t max_attempts{100000};
    double safety{0.9};
    double min_factor{0.2};
    double max_factor{5.0};
    double reject_max_factor{0.5};
    StepControllerKind controller{StepControllerKind::PredictiveCapped};
    bool enforce_nonnegativity{false};
    double nonneg_tol{1.0e-14};
    bool unclipped_dense_schedule{false};
    StepAuditCallback audit_cb{nullptr};
    void *audit_ctx{nullptr};
};

struct SessionEpochs {
    std::uint64_t model{0};
    std::uint64_t provider{0};
    std::uint64_t norm{0};
    std::uint64_t tolerance{0};

    [[nodiscard]] constexpr bool operator==(const SessionEpochs &other) const noexcept = default;
};

enum class SessionAdvance : std::uint8_t {
    Yield = 0,
    Checkpoint = 1,
    Complete = 2,
    Stopped = 3,
};

struct SessionCheckpointView {
    double t{0.0};
    const double *y{nullptr};
    std::size_t dimension{0};
    double proposed_h{0.0};
    std::uint64_t attempts{0};
    std::uint64_t accepted_steps{0};
    std::uint64_t rejected_steps{0};
    std::uint64_t fsal_reuses{0};
    mosaic_status stop_status{MOSAIC_OK};
    const mosaic_work_counters *counters{nullptr};
};

// ============================================================================
// 1. Explicit RK5(4) FSAL Persistent Session (DOPRI5 & TSIT5)
// ============================================================================
enum class ExplicitRkMethod : std::uint8_t {
    Dopri5 = 0,
    Tsit5 = 1,
};

class PersistentExplicitSession {
public:
    PersistentExplicitSession() = default;

    // Allocates workspace once during warmup. No heap allocations occur in advance_to/step_fixed.
    [[nodiscard]] mosaic_status configure(
        ExplicitRkMethod method,
        const mosaic_system_vtable_v2 &system,
        void *ctx,
        const double *y0,
        const double *schedule,
        std::size_t schedule_len,
        const AdaptiveStepConfig &config,
        const double *atol_vector = nullptr,
        SessionEpochs epochs = {});

    // Advance toward a registered schedule time with bounded attempt_quota (zero heap alloc).
    [[nodiscard]] mosaic_status advance_to(
        double target_time,
        std::uint64_t attempt_quota,
        SessionEpochs epochs,
        SessionAdvance *out_advance) noexcept;

    // Advance by at most one accepted adaptive step (zero heap alloc).
    // Does not clip to intermediate schedule points; clips only to min(t_final_, max_target).
    [[nodiscard]] mosaic_status advance_one_step(
        std::uint64_t attempt_quota,
        SessionEpochs epochs,
        SessionAdvance *out_advance,
        double max_target = std::numeric_limits<double>::quiet_NaN()) noexcept;

    // Single fixed-step RK5(4) trial for order-of-accuracy verification (zero heap alloc).
    [[nodiscard]] mosaic_status step_fixed(double h) noexcept;

    // Continuous order-4 (quartic O(h^5) local) dense output over the most recently accepted step
    // (0 extra RHS evaluations, 0 heap allocations). Cleared at the start of every trial step.
    [[nodiscard]] mosaic_status evaluate_dense(double theta, double *y_out) const noexcept;

    // Evaluate dense output at t_query in [last_step_t0(), last_step_t1()] (0 extra RHS, 0 alloc).
    [[nodiscard]] mosaic_status next_output_via_dense(double t_query, double *y_out) const noexcept;

    // Truncate committed state to a terminal event (t_event, y_event) and invalidate dense output.
    [[nodiscard]] mosaic_status truncate_to_event(double t_event, const double *y_event) noexcept;

    [[nodiscard]] SessionCheckpointView checkpoint() const noexcept;
    [[nodiscard]] const mosaic_work_counters &counters() const noexcept { return counters_; }
    [[nodiscard]] ExplicitRkMethod method() const noexcept { return method_; }
    [[nodiscard]] double current_time() const noexcept { return t_; }
    [[nodiscard]] const double *current_state() const noexcept { return y_.data(); }
    [[nodiscard]] std::size_t dimension() const noexcept { return dim_; }
    [[nodiscard]] double last_step_t0() const noexcept { return last_t0_; }
    [[nodiscard]] double last_step_t1() const noexcept { return last_t1_; }
    [[nodiscard]] double last_step_h() const noexcept { return last_h_; }
    [[nodiscard]] bool has_last_step() const noexcept { return has_last_step_; }
    [[nodiscard]] const double *last_step_y0() const noexcept { return y_step_base_.data(); }
    [[nodiscard]] const double *last_step_k0() const noexcept { return last_k_stages_.data(); }
    [[nodiscard]] const double *last_step_k6() const noexcept {
        return last_k_stages_.data() + 6 * dim_;
    }
    [[nodiscard]] double last_stiffness_estimate() const noexcept { return last_stiffness_est_; }
    [[nodiscard]] double last_acc_h() const noexcept { return h_acc_; }
    [[nodiscard]] double last_acc_err() const noexcept { return err_acc_; }
    [[nodiscard]] bool has_acc_history() const noexcept { return has_acc_history_; }
    [[nodiscard]] bool prev_rejected() const noexcept { return prev_rejected_; }
    [[nodiscard]] std::uint32_t rejected_streak() const noexcept { return rejected_streak_; }
    void set_controller_history(
        double proposed_h,
        double h_acc,
        double err_acc,
        bool has_acc_history,
        bool prev_rejected,
        std::uint32_t rejected_streak) noexcept {
        proposed_h_ = proposed_h;
        h_acc_ = h_acc;
        err_acc_ = err_acc;
        has_acc_history_ = has_acc_history;
        prev_rejected_ = prev_rejected;
        rejected_streak_ = rejected_streak;
    }
    [[nodiscard]] bool is_complete() const noexcept { return completed_; }
    [[nodiscard]] bool is_stopped() const noexcept { return stopped_; }

private:
    [[nodiscard]] mosaic_status try_single_step(
        double next_obs,
        bool unclipped_mode,
        bool *out_accepted,
        SessionAdvance *out_stop_advance) noexcept;

    ExplicitRkMethod method_{ExplicitRkMethod::Dopri5};
    mosaic_system_vtable_v2 system_{};
    void *ctx_{nullptr};
    AdaptiveStepConfig config_{};
    SessionEpochs epochs_{};

    std::size_t dim_{0};
    double t_{0.0};
    double t_final_{0.0};
    double last_t0_{0.0};
    double last_t1_{0.0};
    double last_h_{0.0};
    double last_stiffness_est_{0.0};
    double proposed_h_{0.0};
    double h_acc_{0.0};
    double err_acc_{1.0};
    bool has_acc_history_{false};
    bool prev_rejected_{false};
    std::uint32_t rejected_streak_{0};
    bool fsal_valid_{false};
    bool has_last_step_{false};
    bool initialized_{false};
    bool completed_{false};
    bool stopped_{false};
    mosaic_status stop_status_{MOSAIC_OK};
    std::size_t next_schedule_idx_{1};

    std::uint64_t attempts_{0};
    std::uint64_t fsal_reuses_{0};
    mosaic_work_counters counters_{};

    std::vector<double> schedule_;
    std::vector<double> atol_vec_;
    std::vector<double> y_;
    std::vector<double> y_step_base_;
    std::vector<double> y_trial_;
    std::vector<double> stage_y_;
    std::vector<double> err_;
    std::vector<double> stages_;         // 7 * dim_
    std::vector<double> last_k_stages_;  // 7 * dim_ snapshot before FSAL rotation
};

// ============================================================================
// 2. Exponential & Damped-Rotation Carrier Integrators (LawsonDopri5 & Magnus/Krylov-phi)
// ============================================================================
struct DampedRotationBlock {
    double damping{0.0};    // >= 0
    double frequency{0.0};  // real angular frequency
};

struct DampedRotationFactor {
    double c{1.0};
    double s{0.0};
    double scale_half{1.0};
};

class DampedRotationFlow {
public:
    [[nodiscard]] mosaic_status configure(const DampedRotationBlock *blocks, std::size_t n_blocks);

    [[nodiscard]] std::size_t dimension() const noexcept { return indices_.size() * 2; }
    [[nodiscard]] std::size_t num_blocks() const noexcept { return indices_.size(); }
    [[nodiscard]] std::size_t distinct_groups() const noexcept { return groups_.size(); }
    [[nodiscard]] const DampedRotationBlock &group(std::size_t g) const noexcept { return groups_[g]; }
    [[nodiscard]] std::size_t block_group(std::size_t k) const noexcept { return indices_[k]; }

    // Apply A*x into out (zero heap alloc).
    [[nodiscard]] mosaic_status apply_generator(const double *x, double *out) const noexcept;

    // Apply exp(dt * A) * x into out (zero heap alloc, subnormal-safe).
    [[nodiscard]] mosaic_status apply_exp(double dt, const double *x, double *out) const noexcept;

    [[nodiscard]] static mosaic_status compute_factor_scaled(
        DampedRotationBlock block,
        double h,
        double fraction,
        DampedRotationFactor *out) noexcept;

    static void apply_factor(
        DampedRotationFactor f, double x, double z, double *ox, double *oz) noexcept;

private:
    std::vector<DampedRotationBlock> groups_;
    std::vector<std::size_t> indices_;
};

// Pre-allocated Lawson-DOPRI5 workspace for y' = A*y + N(t, y) (zero heap alloc in step loop).
class LawsonDopri5Solver {
public:
    [[nodiscard]] mosaic_status configure(
        const DampedRotationFlow &flow,
        const mosaic_system_vtable_v2 &residual_system,
        void *residual_ctx,
        const double *y0,
        double t0,
        double t_final,
        const AdaptiveStepConfig &config,
        const mosaic_system_vtable_v2 *full_rhs_verifier = nullptr,
        void *full_rhs_ctx = nullptr,
        double consistency_tol = 1.0e-10);

    [[nodiscard]] mosaic_status step_fixed(double h) noexcept;
    [[nodiscard]] mosaic_status solve_to_end() noexcept;

    [[nodiscard]] double current_time() const noexcept { return t_; }
    [[nodiscard]] const double *current_state() const noexcept { return y_.data(); }
    [[nodiscard]] std::size_t dimension() const noexcept { return dim_; }
    [[nodiscard]] const mosaic_work_counters &counters() const noexcept { return counters_; }
    [[nodiscard]] std::uint64_t stiff_shrink_events() const noexcept { return stiff_shrink_events_; }

private:
    [[nodiscard]] mosaic_status evaluate_trial(double h) noexcept;

    DampedRotationFlow flow_{};
    mosaic_system_vtable_v2 residual_sys_{};
    void *residual_ctx_{nullptr};
    AdaptiveStepConfig config_{};
    std::size_t dim_{0};
    double t_{0.0};
    double t_final_{0.0};
    double proposed_h_{0.0};
    bool fsal_valid_{false};
    bool initialized_{false};
    std::uint64_t attempts_{0};
    std::uint64_t stiff_shrink_events_{0};
    mosaic_work_counters counters_{};

    std::vector<double> y_;
    std::vector<double> y_trial_;
    std::vector<double> stage_state_;
    std::vector<double> err_;
    std::vector<double> stages_;            // 7 * dim_
    std::vector<double> verify_scratch_a_;  // dim_
    std::vector<double> verify_scratch_b_;  // dim_
    std::vector<DampedRotationFactor> factors_;  // distinct_groups * 28
};

// Callback for linear time-dependent operator A(t) * v (matrix-free) and optional dense A(t).
typedef mosaic_status (*mosaic_linop_mv_fn)(
    void *ctx, double t, const double *v, std::size_t dimension, double *out);

class MagnusKrylovExpSolver {
public:
    [[nodiscard]] mosaic_status configure(std::size_t dimension, std::size_t max_krylov_dim = 24);

    // Compute exp(dt * A) * v via Arnoldi Krylov + Pade(6,6) (zero heap alloc).
    [[nodiscard]] mosaic_status expm_action(
        mosaic_linop_mv_fn matvec,
        void *ctx,
        double t_eval,
        double dt,
        const double *v,
        double *out,
        double tol,
        mosaic_work_counters *counters,
        CpuLinearWorkBreakdown *breakdown = nullptr) noexcept;

    // Compute dt * phi_1(dt * A) * w via augmented Arnoldi + Pade(6,6) (zero heap alloc).
    [[nodiscard]] mosaic_status phi1_action(
        mosaic_linop_mv_fn matvec,
        void *ctx,
        double t_eval,
        double dt,
        const double *w,
        double *out,
        double tol,
        mosaic_work_counters *counters,
        CpuLinearWorkBreakdown *breakdown = nullptr) noexcept;

    // Single 4th-order 2-stage Gauss-Legendre Magnus step for y' = A(t) * y (zero heap alloc).
    // Uses matrix-free A(t1), A(t2) via matvec to evaluate Omega4 * v = 0.5*h*(A1+A2)v - sqrt(3)/12*h^2*(A1(A2 v) - A2(A1 v)).
    [[nodiscard]] mosaic_status step_magnus4(
        mosaic_linop_mv_fn matvec,
        void *ctx,
        double t,
        double h,
        const double *y_in,
        double *y_out,
        double krylov_tol,
        mosaic_work_counters *counters,
        CpuLinearWorkBreakdown *breakdown = nullptr) noexcept;

private:
    [[nodiscard]] mosaic_status pade66_expm(std::size_t k) noexcept;

    std::size_t dim_{0};
    std::size_t m_max_{0};
    bool configured_{false};

    // Arnoldi basis & Hessenberg buffers
    std::vector<double> V_;       // (m_max + 1) * dim_
    std::vector<double> H_;       // (m_max + 2) * (m_max + 2)
    std::vector<double> w_tmp_;   // dim_
    std::vector<double> tmp1_;    // dim_
    std::vector<double> tmp2_;    // dim_
    std::vector<double> tmp3_;    // dim_

    // Small dense Pade(6,6) scratch buffers of size (m_max + 2)^2
    std::vector<double> M_scaled_;
    std::vector<double> M2_;
    std::vector<double> M4_;
    std::vector<double> M6_;
    std::vector<double> U_pade_;
    std::vector<double> V_pade_;
    std::vector<double> N_pade_;
    std::vector<double> D_pade_;
    std::vector<double> E_out_;
    std::vector<double> E_tmp_;
    std::vector<std::size_t> pade_pivots_;
};

// ============================================================================
// 3. Causal & Structured RODAS5P Engine (Dense, Banded, SparseSym, SeparableFFT, CausalMF)
// ============================================================================
enum class Rodas5pBackend : std::uint8_t {
    Dense = 0,
    Banded = 1,
    SparseSym = 2,
    SeparableFft = 3,
    CausalMf = 4,
};

struct SeparableFftSpec {
    std::size_t nx{0};
    std::size_t ny{1};
    double lx{1.0};
    double ly{1.0};
    double diffusivity{0.0};
    double linear_rate{0.0};
    bool verified_mode{true};
    std::size_t max_corrections{4};
    double backward_tol{1.0e-10};
    bool allow_protected_fallback{false};
};

// Callback filling numeric CSC values matching a pre-validated (col_ptr, row_idx) pattern.
typedef mosaic_status (*mosaic_sparse_csc_fn)(
    void *ctx, double t, const double *y, std::size_t dimension, std::size_t nnz, double *values_out);

struct SparseCscPatternSpec {
    const std::size_t *col_ptr{nullptr};  // length dim + 1
    const std::size_t *row_idx{nullptr};  // length nnz
    std::size_t nnz{0};
    mosaic_sparse_csc_fn fill_values{nullptr};
};

struct CausalMfSpec {
    std::size_t initial_basis_dim{8};
    std::size_t max_basis_dim{32};
    double leakage_tol{1.0e-3};
    bool allow_protected_fallback{true};
};

struct Rodas5pTableau {
    double gamma{0.0};
    std::array<double, 64> A{};
    std::array<double, 64> C{};
    std::array<double, 8> c{};
    std::array<double, 8> b_code{};
    std::array<double, 8> gamma_rows{};
    std::array<double, 24> dense_H{};
    std::array<double, 24> dense_D{};
};

[[nodiscard]] const Rodas5pTableau &frozen_rodas5p_tableau() noexcept;

// N02-A4 guard: rejects any non-zero diagonal or upper-triangular entry (even 1e-300).
[[nodiscard]] mosaic_status validate_strictly_lower_triangular_tableau(
    const double *A_row_major,
    const double *C_row_major,
    std::size_t stages) noexcept;

class Rodas5pWorkspace {
public:
    [[nodiscard]] mosaic_status configure(
        Rodas5pBackend backend,
        const mosaic_system_vtable_v2 &system,
        void *ctx,
        mosaic_derivative_policy derivative_policy,
        const double *y0,
        double t0,
        double t_final,
        const AdaptiveStepConfig &config,
        const double *atol_vector = nullptr,
        const SparseCscPatternSpec *sparse_spec = nullptr,
        const SeparableFftSpec *fft_spec = nullptr,
        const CausalMfSpec *causal_spec = nullptr);

    [[nodiscard]] mosaic_status configure_schedule(
        Rodas5pBackend backend,
        const mosaic_system_vtable_v2 &system,
        void *ctx,
        mosaic_derivative_policy derivative_policy,
        const double *y0,
        const double *schedule,
        std::size_t schedule_len,
        const AdaptiveStepConfig &config,
        const double *atol_vector = nullptr,
        SessionEpochs epochs = {},
        const SparseCscPatternSpec *sparse_spec = nullptr,
        const SeparableFftSpec *fft_spec = nullptr,
        const CausalMfSpec *causal_spec = nullptr);

    // Optional override tableau check (e.g. for N02-A4 negative lower-triangular tests).
    [[nodiscard]] mosaic_status set_tableau_checked(const Rodas5pTableau &tableau) noexcept;

    [[nodiscard]] mosaic_status advance_to(
        double target_time,
        std::uint64_t attempt_quota,
        SessionEpochs epochs,
        SessionAdvance *out_advance) noexcept;

    [[nodiscard]] mosaic_status advance_one_step(
        std::uint64_t attempt_quota,
        SessionEpochs epochs,
        SessionAdvance *out_advance,
        double max_target = std::numeric_limits<double>::quiet_NaN()) noexcept;

    // Order-4 global (O(h^5) local, degree-4) continuous dense output over the most recently committed step (theta in [0, 1]).
    // Invalidated before any subsequent trial step overwrites stage buffers.
    [[nodiscard]] mosaic_status evaluate_dense(double theta, double *y_out) const noexcept;
    [[nodiscard]] mosaic_status next_output_via_dense(double t_query, double *y_out) const noexcept;
    [[nodiscard]] mosaic_status truncate_to_event(double t_event, const double *y_event) noexcept;

    [[nodiscard]] mosaic_status step_fixed(double h) noexcept;
    [[nodiscard]] mosaic_status solve_to_end() noexcept;

    [[nodiscard]] SessionCheckpointView checkpoint() const noexcept;
    [[nodiscard]] Rodas5pBackend active_backend() const noexcept { return active_backend_; }
    [[nodiscard]] bool is_complete() const noexcept { return completed_; }
    [[nodiscard]] bool is_stopped() const noexcept { return stopped_; }
    [[nodiscard]] double current_time() const noexcept { return t_; }
    [[nodiscard]] const double *current_state() const noexcept { return y_.data(); }
    [[nodiscard]] std::size_t dimension() const noexcept { return dim_; }
    [[nodiscard]] double last_step_t0() const noexcept { return last_t0_; }
    [[nodiscard]] double last_step_t1() const noexcept { return last_t1_; }
    [[nodiscard]] double last_step_h() const noexcept { return last_h_; }
    [[nodiscard]] bool has_last_step() const noexcept { return has_last_step_; }
    [[nodiscard]] const double *last_step_y0() const noexcept { return y_step_base_.data(); }
    [[nodiscard]] const double *last_step_f0() const noexcept { return f0_.data(); }
    [[nodiscard]] const mosaic_work_counters &counters() const noexcept { return counters_; }
    [[nodiscard]] double last_backward_error() const noexcept { return last_backward_error_; }
    [[nodiscard]] double last_causal_leakage() const noexcept { return last_causal_leakage_; }
    [[nodiscard]] double last_jacobian_inf_norm() const noexcept { return last_jac_inf_norm_; }
    [[nodiscard]] bool has_jacobian_inf_norm() const noexcept { return has_jac_inf_norm_; }
    [[nodiscard]] double last_acc_h() const noexcept { return h_acc_; }
    [[nodiscard]] double last_acc_err() const noexcept { return err_acc_; }
    [[nodiscard]] bool has_acc_history() const noexcept { return has_acc_history_; }
    [[nodiscard]] bool prev_rejected() const noexcept { return prev_rejected_; }
    [[nodiscard]] std::uint32_t rejected_streak() const noexcept { return rejected_streak_; }
    void set_controller_history(
        double proposed_h,
        double h_acc,
        double err_acc,
        bool has_acc_history,
        bool prev_rejected,
        std::uint32_t rejected_streak) noexcept {
        proposed_h_ = proposed_h;
        h_acc_ = h_acc;
        err_acc_ = err_acc;
        has_acc_history_ = has_acc_history;
        prev_rejected_ = prev_rejected;
        rejected_streak_ = rejected_streak;
    }

private:
    [[nodiscard]] mosaic_status eval_base_derivatives(
        double t, const double *y, GuardedSystemInvoker &invoker) noexcept;
    [[nodiscard]] mosaic_status factor_backend(
        double t, double h, GuardedSystemInvoker &invoker) noexcept;
    [[nodiscard]] mosaic_status solve_backend(
        double t, double h, double *rhs_inout, GuardedSystemInvoker &invoker) noexcept;
    [[nodiscard]] mosaic_status run_causal_mf_attempt(
        double t, double h, GuardedSystemInvoker &invoker, double *out_wrms) noexcept;
    [[nodiscard]] mosaic_status run_stage_attempt(
        double t, double h, GuardedSystemInvoker &invoker, double *out_wrms) noexcept;
    [[nodiscard]] mosaic_status apply_separable_fft_solve(double z, const double *b, double *x) noexcept;
    [[nodiscard]] mosaic_status eval_actual_jvp(
        double t, const double *v, double *out, GuardedSystemInvoker &invoker) noexcept;
    [[nodiscard]] mosaic_status factor_dense_lu(double inv_h_gamma) noexcept;
    void solve_dense_lu(double *rhs_inout) noexcept;
    [[nodiscard]] mosaic_status factor_banded_lu(double inv_h_gamma) noexcept;
    void solve_banded_lu(double *rhs_inout) noexcept;
    [[nodiscard]] mosaic_status factor_sparse_sym(double inv_h_gamma) noexcept;
    void solve_sparse_sym(double *rhs_inout) noexcept;

    Rodas5pBackend backend_{Rodas5pBackend::Dense};
    Rodas5pBackend active_backend_{Rodas5pBackend::Dense};
    mosaic_system_vtable_v2 system_{};
    void *ctx_{nullptr};
    mosaic_derivative_policy deriv_policy_{MOSAIC_DERIV_PROVIDED_ONLY};
    AdaptiveStepConfig config_{};
    Rodas5pTableau tableau_{};

    std::size_t dim_{0};
    std::size_t lower_bw_{0};
    std::size_t upper_bw_{0};
    double t_{0.0};
    double t_final_{0.0};
    double last_t0_{0.0};
    double last_t1_{0.0};
    double last_h_{0.0};
    double proposed_h_{0.0};
    double h_acc_{0.0};
    double err_acc_{1.0};
    bool has_acc_history_{false};
    bool prev_rejected_{false};
    std::uint32_t rejected_streak_{0};
    bool base_deriv_valid_{false};
    bool initialized_{false};
    bool has_last_step_{false};
    bool completed_{false};
    bool stopped_{false};
    mosaic_status stop_status_{MOSAIC_OK};
    SessionEpochs epochs_{};
    std::size_t next_schedule_idx_{1};
    std::uint64_t attempts_{0};
    double last_backward_error_{0.0};
    double last_causal_leakage_{0.0};
    double last_jac_inf_norm_{0.0};
    bool has_jac_inf_norm_{false};
    mosaic_work_counters counters_{};

    // Core pre-allocated state & stage buffers
    std::vector<double> schedule_;
    std::vector<double> atol_vec_;
    std::vector<double> y_;
    std::vector<double> y_step_base_;
    std::vector<double> y_new_;
    std::vector<double> f0_;
    std::vector<double> ft_;
    std::vector<double> stage_state_;
    std::vector<double> stage_rhs_;
    std::vector<double> u_stages_;   // 8 * dim_
    std::vector<double> fd_y_buf_;   // dim_
    std::vector<double> fd_f_buf_;   // dim_

    // Dense & Banded LU buffers
    std::vector<double> jac_dense_;  // dim_ * dim_ (when needed)
    std::vector<double> lu_dense_;   // dim_ * dim_
    std::vector<std::size_t> row_end_;
    std::vector<std::size_t> l_start_;
    std::vector<double> jac_band_;   // dim_ * (l + u + 1)
    std::vector<double> lu_band_;    // dim_ * (2*l + u + 1)
    std::vector<std::size_t> pivots_;

    // Sparse Symbolic LU Reuse buffers (fixed symbolic pattern + pre-allocated numeric workspace)
    std::vector<std::size_t> csc_col_ptr_;
    std::vector<std::size_t> csc_row_idx_;
    std::vector<double> csc_values_;
    mosaic_sparse_csc_fn sparse_fill_{nullptr};
    std::vector<std::size_t> sym_row_start_;
    std::vector<std::size_t> sym_row_end_;

    // Verified Separable FFT buffers
    SeparableFftSpec fft_spec_{};
    std::vector<double> fft_eigvals_;             // dim_
    std::vector<std::complex<double>> fft_buf_;   // dim_
    std::vector<std::complex<double>> fft_line_;  // max(nx, ny)
    std::vector<std::complex<double>> twiddle_x_;
    std::vector<std::complex<double>> twiddle_y_;
    std::vector<double> fft_x_;
    std::vector<double> fft_r_;
    std::vector<double> fft_jv_;
    std::vector<double> fft_corr_;

    // Causal Shared-Basis Matrix-Free buffers (Proposition C1)
    CausalMfSpec causal_spec_{};
    std::vector<double> Q_basis_;   // m_max * dim_
    std::vector<double> JQ_basis_;  // m_max * dim_
    std::vector<double> B_proj_;    // m_max * m_max
    std::vector<double> Wm_lu_;     // m_max * m_max
    std::vector<std::size_t> Wm_pivots_;
    std::vector<double> z_stages_;  // 8 * m_max
    std::vector<double> q_rhs_;     // m_max
    std::vector<double> q_f0_;      // m_max
    std::vector<double> q_ft_;      // m_max
    std::vector<double> mf_tmp_;    // dim_
};

// ============================================================================
// 4. Variable-Order Nordsieck BDF1-BDF5 Engine
// ============================================================================
inline constexpr double BDF2_ZERO_STABILITY_RATIO_MAX = 2.414213562373095;

struct BdfConfig {
    AdaptiveStepConfig adaptive{};
    int min_order{1};
    int max_order{5};
    int max_newton_iters{8};
    double newton_tol_factor{0.1};
    bool use_banded_lu{false};
};

class BdfNordsieckWorkspace {
public:
    [[nodiscard]] mosaic_status configure(
        const mosaic_system_vtable_v2 &system,
        void *ctx,
        mosaic_derivative_policy derivative_policy,
        const double *y0,
        double t0,
        double t_final,
        const BdfConfig &config,
        const double *atol_vector = nullptr);

    [[nodiscard]] mosaic_status configure_schedule(
        const mosaic_system_vtable_v2 &system,
        void *ctx,
        mosaic_derivative_policy derivative_policy,
        const double *y0,
        const double *schedule,
        std::size_t schedule_len,
        const BdfConfig &config,
        const double *atol_vector = nullptr,
        SessionEpochs epochs = {});

    [[nodiscard]] mosaic_status advance_to(
        double target_time,
        std::uint64_t attempt_quota,
        SessionEpochs epochs,
        SessionAdvance *out_advance) noexcept;

    [[nodiscard]] mosaic_status advance_one_step(
        std::uint64_t attempt_quota,
        SessionEpochs epochs,
        SessionAdvance *out_advance,
        double max_target = std::numeric_limits<double>::quiet_NaN()) noexcept;

    // Continuous order-q Nordsieck dense output over [last_step_t0(), last_step_t1()]
    // using y(t0 + theta*h) = sum_{k=0}^q (theta - 1)^k Z_k (0 extra RHS, 0 heap alloc).
    [[nodiscard]] mosaic_status evaluate_dense(double theta, double *y_out) const noexcept;
    [[nodiscard]] mosaic_status next_output_via_dense(double t_query, double *y_out) const noexcept;
    [[nodiscard]] mosaic_status truncate_to_event(double t_event, const double *y_event) noexcept;

    // Bootstrap exact order-q Nordsieck history using fine RK5 substeps at fixed step h (zero heap alloc).
    // Used for exact fixed-order BDF2-BDF5 convergence verification (N02-A1).
    [[nodiscard]] mosaic_status bootstrap_fixed_order(int order, double h) noexcept;

    // Single fixed-step, fixed-order Nordsieck BDF step (zero heap alloc).
    [[nodiscard]] mosaic_status step_fixed_order(double h) noexcept;

    // Full adaptive variable-order BDF1-BDF5 integration to t_final (zero heap alloc).
    [[nodiscard]] mosaic_status solve_to_end() noexcept;

    [[nodiscard]] SessionCheckpointView checkpoint() const noexcept;
    [[nodiscard]] bool is_complete() const noexcept { return completed_; }
    [[nodiscard]] bool is_stopped() const noexcept { return stopped_; }
    [[nodiscard]] double current_time() const noexcept { return t_; }
    [[nodiscard]] const double *current_state() const noexcept { return Z_.data(); }
    [[nodiscard]] std::size_t dimension() const noexcept { return dim_; }
    [[nodiscard]] double last_step_t0() const noexcept { return last_t0_; }
    [[nodiscard]] double last_step_t1() const noexcept { return last_t1_; }
    [[nodiscard]] double last_step_h() const noexcept { return last_h_; }
    [[nodiscard]] bool has_last_step() const noexcept { return has_last_step_; }
    [[nodiscard]] const double *last_step_y0() const noexcept { return last_y0_.data(); }
    [[nodiscard]] const double *last_step_f0() const noexcept { return last_f0_.data(); }
    [[nodiscard]] int current_order() const noexcept { return order_; }
    [[nodiscard]] const mosaic_work_counters &counters() const noexcept { return counters_; }
    [[nodiscard]] std::uint64_t order_demotions() const noexcept { return order_demotions_; }
    [[nodiscard]] double last_jacobian_inf_norm() const noexcept { return last_jac_inf_norm_; }
    [[nodiscard]] bool has_jacobian_inf_norm() const noexcept { return has_jac_inf_norm_; }

private:
    [[nodiscard]] mosaic_status ensure_initial_derivative() noexcept;
    [[nodiscard]] mosaic_status step_adaptive_once(
        double clip_target, bool *out_accepted, SessionAdvance *out_stop_advance) noexcept;
    void pascal_predict() noexcept;
    void rescale_nordsieck(double r) noexcept;
    [[nodiscard]] mosaic_status refresh_jacobian(
        double t, const double *y, GuardedSystemInvoker &invoker) noexcept;
    [[nodiscard]] mosaic_status factor_iteration_matrix(double h, int q) noexcept;
    void solve_iteration_matrix(double *rhs_inout) noexcept;
    [[nodiscard]] mosaic_status solve_newton_corrector(
        double t_next,
        double h,
        int q,
        double newton_tol,
        GuardedSystemInvoker &invoker,
        double *out_delta_wrms) noexcept;
    [[nodiscard]] double compute_wrms(
        const double *vec, const double *y_a, const double *y_b) const noexcept;
    [[nodiscard]] mosaic_status rk5_substep(
        double t_cur, double dt, const double *y_in, double *y_out,
        GuardedSystemInvoker &invoker) noexcept;

    mosaic_system_vtable_v2 system_{};
    void *ctx_{nullptr};
    mosaic_derivative_policy deriv_policy_{MOSAIC_DERIV_PROVIDED_ONLY};
    BdfConfig config_{};
    std::size_t dim_{0};
    std::size_t lower_bw_{0};
    std::size_t upper_bw_{0};
    double t_{0.0};
    double t_final_{0.0};
    double last_t0_{0.0};
    double last_t1_{0.0};
    double last_h_{0.0};
    int last_order_{1};
    double h_cur_{0.0};
    double h_lu_{0.0};
    int order_{1};
    int order_lu_{0};
    int steps_at_order_{0};
    int steps_since_jac_{0};
    int consecutive_failures_{0};
    bool jac_valid_{false};
    bool lu_valid_{false};
    bool init_deriv_ready_{false};
    bool has_last_step_{false};
    bool initialized_{false};
    bool completed_{false};
    bool stopped_{false};
    mosaic_status stop_status_{MOSAIC_OK};
    SessionEpochs epochs_{};
    std::size_t next_schedule_idx_{1};
    std::uint64_t attempts_{0};
    std::uint64_t order_demotions_{0};
    double last_jac_inf_norm_{0.0};
    bool has_jac_inf_norm_{false};
    mosaic_work_counters counters_{};

    // Pre-allocated Nordsieck & Newton buffers (zero alloc in step loop)
    std::vector<double> schedule_;
    std::vector<double> atol_vec_;
    std::vector<double> Z_;            // 6 * dim_ (col k at k * dim_)
    std::vector<double> Z_pred_;       // 6 * dim_
    std::vector<double> Z_saved_;      // 6 * dim_
    std::vector<double> last_Z_;       // 6 * dim_ (snapshot of accepted step before rescale/order change)
    std::vector<double> last_y0_;      // dim_
    std::vector<double> last_f0_;      // dim_
    std::vector<double> delta_;        // dim_
    std::vector<double> d_step_;       // dim_
    std::vector<double> y_iter_;       // dim_
    std::vector<double> f_iter_;       // dim_
    std::vector<double> rhs_buf_;      // dim_
    std::vector<double> prev_delta_;   // dim_ (for order+1 error estimate)
    std::vector<double> fd_y_buf_;     // dim_
    std::vector<double> fd_f_buf_;     // dim_
    std::vector<double> jac_dense_;    // dim_ * dim_
    std::vector<double> lu_dense_;     // dim_ * dim_
    std::vector<double> jac_band_;     // dim_ * (l + u + 1)
    std::vector<double> lu_band_;      // dim_ * (2*l + u + 1)
    std::vector<std::size_t> pivots_;  // dim_
    // Scratch for RK5 fixed-order startup (zero alloc)
    std::vector<double> rk_stages_;    // 7 * dim_
    std::vector<double> rk_pts_;       // 6 * dim_
    std::vector<double> rk_tmp_;       // dim_
};

}  // namespace mosaic_ode

#endif
