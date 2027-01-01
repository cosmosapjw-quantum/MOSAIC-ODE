#ifndef MOSAIC_ODE_INTEGRATED_DRIVER_HPP
#define MOSAIC_ODE_INTEGRATED_DRIVER_HPP

#include "mosaic_ode/c_api.h"
#include "mosaic_ode/companion_loader.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mosaic_ode {

enum ModuleFlag : std::uint32_t {
    MOSAIC_MOD_B = 1u << 0,
    MOSAIC_MOD_W = 1u << 1,
    MOSAIC_MOD_E = 1u << 2,
    MOSAIC_MOD_T = 1u << 3,
    MOSAIC_MOD_H = 1u << 4,
    MOSAIC_MOD_M = 1u << 5,
    MOSAIC_MOD_G = 1u << 6,
    MOSAIC_MOD_A = 1u << 7,
};

enum class BuiltinCaseId : int {
    Brusselator512 = 0,
    Brusselator2048 = 1,
    GrayScott2048 = 2,
    AllenCahn4096 = 3,
};

enum class DiscreteResidualKind : std::uint8_t {
    Bdf1 = 0,
    Rodas5pEmbedded = 1,
    ExplicitRkOutputCheck = 2,
};

enum class CouplingMode : std::uint8_t {
    ShadowSidecarVerified = 0,
    ClosedLoopSolverCoupled = 1,
};

enum class FaultInjectKind : std::uint8_t {
    None = 0,
    CapabilityDenied = 1,
    SimulatedOom = 2,
    StaleCache = 3,
    GpuKernelError = 4,
};

struct ResidualVerificationResult {
    bool accepted{false};
    bool false_acceptance_blocked{false};
    double max_residual{0.0};
    double wrms_score{0.0};
    double backward_error{0.0};
    mosaic_status status{MOSAIC_OK};
};

struct ComponentTimingsNs {
    std::uint64_t companion_load_ns{0};
    std::uint64_t workspace_create_ns{0};
    std::uint64_t step_solve_ns{0};
    std::uint64_t window_ns{0};
    std::uint64_t eess_ns{0};
    std::uint64_t topology_ns{0};
    std::uint64_t homotopy_ns{0};
    std::uint64_t adapter_ns{0};
    std::uint64_t graph_epoch_ns{0};
    std::uint64_t shadow_probe_ns{0};
    std::uint64_t residual_verify_ns{0};
    std::uint64_t teardown_ns{0};
};

struct ModuleExecutionStats {
    std::uint64_t window_calls{0};
    std::uint64_t window_converged{0};
    std::uint64_t window_verified{0};
    std::uint64_t eess_calls{0};
    std::uint64_t eess_stencil_calls{0};
    std::uint64_t eess_commits{0};
    std::uint64_t eess_rollbacks{0};
    std::uint64_t topo_calls{0};
    std::uint64_t topo_total_candidates{0};
    std::uint64_t topo_pruned_candidates{0};
    std::uint64_t homotopy_calls{0};
    std::uint64_t homotopy_converged{0};
    std::uint64_t homotopy_verified_bdf1{0};
    std::uint64_t adapter_calls{0};
    std::uint64_t adapter_updates{0};
    std::uint64_t adapter_rollbacks{0};
    std::uint64_t adapter_abstains{0};
    std::uint64_t adapter_verified{0};
    std::uint64_t graph_epoch_calls{0};
    std::uint64_t graph_epoch_used{0};
    std::uint64_t graph_epoch_host_launches{0};
    std::uint64_t graph_epoch_proxy_accepted{0};
    std::uint64_t graph_epoch_proxy_rejected{0};
    std::uint64_t graph_epoch_proxy_residual_evals{0};
    std::uint64_t pcr_steps{0};
    std::uint64_t pcr_fallbacks{0};
    std::uint64_t probe_submitted{0};
    std::uint64_t probe_completed{0};
    std::uint64_t probe_discarded{0};
    int last_probe_regime{0};
    double last_probe_nonnormality{0.0};
    std::uint64_t residual_verifications{0};
    std::uint64_t aux_proposals_rejected{0};
    std::uint64_t unsupported_module_fallbacks{0};
    std::uint64_t bdf1_candidates_verified{0};
    // M10P-N04 closed-loop BDF1/BDF2 Newton-GMRES/JFNK telemetry.
    std::uint64_t window_warmstarts_used{0};
    std::uint64_t adapter_precond_applies{0};
    std::uint64_t adapter_smw_fallbacks{0};
    std::uint64_t eess_rescues_attempted{0};
    std::uint64_t eess_seeds_accepted{0};
    std::uint64_t topo_pruned_seeds{0};
    std::uint64_t homotopy_step_calls{0};
    std::uint64_t homotopy_seeds_accepted{0};
    std::uint64_t probe_routing_decisions{0};
    std::uint64_t jfnk_gpu_solves{0};
    std::uint64_t jfnk_cpu_solves{0};
    std::uint64_t jfnk_gpu_fallbacks{0};
    std::uint64_t bdf1_steps{0};
    std::uint64_t bdf2_steps{0};
    std::uint64_t rescue_newton_iterations{0};
    std::uint64_t rescue_krylov_iterations{0};
    // M10Q-N07 homotopy fold/residual/branch telemetry.
    std::uint64_t homotopy_folds_detected{0};
    std::uint64_t homotopy_branch_reversals{0};
    double homotopy_max_path_residual{0.0};
    double homotopy_min_alignment{0.0};
};

struct MosaicSolveConfig {
    std::uint32_t module_mask{MOSAIC_MOD_B};
    std::string flags_requested{"B"};
    int case_id{0};
    bool is_cal_case{false};
    double tau{1.0e-4};
    double rtol{1.0e-4};
    double atol{1.0e-6};
    std::uint64_t max_attempts{100000};
    std::size_t n_outputs{101};
    double t0{0.0};
    double t_end{10.0};
    bool use_cold_gate{false};
    bool require_gpu{false};
    bool allow_gpu_cowork{true};
    bool has_cost_bounds{false};
    double cpu_prefix_lower_ns{0.0};
    double cpu_residual_lower_ns{0.0};
    double gpu_paid_prefix_ns{0.0};
    double gpu_total_upper_ns{0.0};
    bool use_overlap_critical_path{false};
    double overlap_critical_path_upper_ns{0.0};
    bool enable_traj_handoff{false};
    bool emit_step_fingerprint{false};
    double cold_init_ns_estimate{0.0};
    mosaic_derivative_policy derivative_policy{MOSAIC_DERIV_PROVIDED_ONLY};
    const char *explicit_companion_path{nullptr};
    CouplingMode coupling_mode{CouplingMode::ShadowSidecarVerified};
    FaultInjectKind fault_inject{FaultInjectKind::None};
    double rescue_trigger_wrms{0.0};
    int32_t gmres_m{0};
    int32_t smw_max_rank{0};
    std::string audit_ledger_path;
};

struct MosaicSolveResult {
    mosaic_status status{MOSAIC_OK};
    bool success{false};
    bool gpu_used{false};
    bool companion_loaded{false};
    bool is_cal_case{false};
    std::string injected_fault{"none"};
    std::string flags_requested;
    std::string canonical_flags;
    std::string coupling_mode{"shadow_sidecar_verified"};
    std::string route;
    std::string model_name;
    std::string error_message;
    std::string gate_decision{"CpuOnly"};
    std::string step_fingerprint;
    std::uint64_t fp_steps{0};
    bool handoff_occurred{false};
    double handoff_t{0.0};
    double handoff_h_proposed{0.0};
    double handoff_pi_prev_err{0.0};
    std::uint32_t handoff_rejected_streak{0};
    std::uint64_t handoff_next_output_idx{0};
    std::uint64_t handoff_step_id_offset{0};
    std::size_t dim{0};
    std::size_t n_outputs{0};
    double seconds{0.0};
    std::uint64_t false_acceptances{0};
    mosaic_work_counters counters{};
    ComponentTimingsNs component_ns{};
    ModuleExecutionStats module_stats{};
    std::vector<double> t_grid;
    std::vector<double> trajectory;  // row-major [n_outputs * dim]
};

// Strict parser: rejects nullptr, empty string, unknown chars, duplicates, or missing 'B'.
[[nodiscard]] bool parse_module_flags(
    const char *flags,
    std::uint32_t &out_mask,
    std::string *err_out = nullptr) noexcept;

[[nodiscard]] std::string canonical_module_flags(std::uint32_t mask);

[[nodiscard]] std::size_t builtin_case_dim(int case_id) noexcept;
[[nodiscard]] std::size_t case_dim_for(int case_id, bool is_cal_case) noexcept;
[[nodiscard]] int case_side_for(int case_id, bool is_cal_case) noexcept;
[[nodiscard]] const char *builtin_case_model(int case_id) noexcept;
[[nodiscard]] double builtin_case_t_end(int case_id) noexcept;
[[nodiscard]] bool make_builtin_initial_state(
    int case_id,
    std::vector<double> &y0_out) noexcept;
[[nodiscard]] bool make_case_initial_state(
    int case_id,
    bool is_cal_case,
    std::vector<double> &y0_out) noexcept;
[[nodiscard]] const char *fault_inject_name(FaultInjectKind kind) noexcept;

// Single shared FP64 discrete residual & acceptance authority used unconditionally
// across ALL module combinations (B, W, E, T, H, M, G, A).
[[nodiscard]] ResidualVerificationResult verify_step_residual_fp64(
    const mosaic_system_vtable_v2 &sys,
    void *ctx,
    DiscreteResidualKind kind,
    double t_prev,
    const double *y_prev,
    const double *y_new,
    double h,
    double rtol,
    double atol,
    const double *atol_vec,
    const double *err_vec_opt,
    double provided_wrms,
    double provided_bwd,
    double residual_tol,
    double *f_scratch,
    mosaic_work_counters &work) noexcept;

// Zero-LibTorch unified native trajectory driver (dynamically loads libmosaic_cuda_fast.so
// via CompanionLoader ONLY when a GPU flag {W,E,T,H,M,G,A} is active or cold gate selects FastCuda).
[[nodiscard]] MosaicSolveResult solve_ivp_mosaic(
    const MosaicSolveConfig &config,
    const double *y0_override = nullptr,
    std::size_t y0_len = 0) noexcept;

// Query whether the FastCuda companion shared library is loadable and which ABI extensions exist.
struct CompanionProbeStatus {
    bool loaded{false};
    CompanionTier tier{CompanionTier::CpuOnly};
    bool has_core_api{false};
    bool has_pde_api{false};
    bool has_vector_api{false};
    std::uint32_t core_abi_version{0};
    std::uint32_t pde_abi_version{0};
    std::uint32_t vector_abi_version{0};
    std::uint64_t load_ns{0};
    std::string last_error;
};

[[nodiscard]] CompanionProbeStatus probe_companion_status(
    const char *explicit_path = nullptr) noexcept;

}  // namespace mosaic_ode

#endif  // MOSAIC_ODE_INTEGRATED_DRIVER_HPP
