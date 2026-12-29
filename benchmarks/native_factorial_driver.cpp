// M10R-N05 Unified Native Multi-Module Factorial Driver (B,W,E,T,H,M,G,A).
// Linked ONLY to weaveode_core + dl (strictly zero libtorch and zero libcudart DT_NEEDED).
//
// CLI:
//   mosaic_native_factorial_driver --flags <FLAGS> --case <0..3> --tau <tol>
//                                  --rtol <rtol> --atol <atol> [--ic-builtin]
//                                  [--lib <path>] [--max-attempts <N>]
//
// Reads initial state (n FP64 doubles) from stdin unless --ic-builtin is passed
// (or stdin is an interactive tty). Emits full JSON telemetry on stderr and
// raw binary trajectory (101 * n FP64 doubles) on stdout.

#include "mosaic_ode/integrated_driver.hpp"
#include "mosaic_ode/step_audit_jsonl.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool parse_double(const char *s, double &out) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    char *end = nullptr;
    out = std::strtod(s, &end);
    return end != nullptr && *end == '\0' && std::isfinite(out);
}

bool parse_int(const char *s, int &out) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == nullptr || *end != '\0' || v < 0 || v > 1000000) return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_u64(const char *s, std::uint64_t &out) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    char *end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (end == nullptr || *end != '\0') return false;
    out = static_cast<std::uint64_t>(v);
    return true;
}

std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

void emit_json_telemetry(const mosaic_ode::MosaicSolveResult &r, double tau, double rtol, double atol) {
    const auto &c = r.counters;
    const auto &t = r.component_ns;
    const auto &m = r.module_stats;
    const std::string err_esc = json_escape(r.error_message);
    const std::string flags_esc = json_escape(r.flags_requested);
    const std::string cflags_esc = json_escape(r.canonical_flags);
    const std::string model_esc = json_escape(r.model_name);
    const std::string route_esc = json_escape(r.route);
    std::fprintf(
        stderr,
        "{"
        "\"success\":%s,"
        "\"status\":%d,"
        "\"error_message\":\"%s\","
        "\"flags\":\"%s\","
        "\"canonical_flags\":\"%s\","
        "\"coupling_mode\":\"%s\","
        "\"model\":\"%s\","
        "\"route\":\"%s\","
        "\"is_cal_case\":%s,"
        "\"injected_fault\":\"%s\","
        "\"dim\":%zu,"
        "\"outputs\":%zu,"
        "\"tau\":%.16g,"
        "\"rtol\":%.16g,"
        "\"atol\":%.16g,"
        "\"seconds\":%.9f,"
        "\"gpu_used\":%s,"
        "\"companion_loaded\":%s,"
        "\"false_acceptances\":null,\"audited_accept_count\":0,\"audit_kind\":\"not_run\","
        "\"traj_sha256\":\"%s\","
        "\"fallbacks\":%llu,"
        "\"component_ns\":{"
        "\"companion_load_ns\":%llu,"
        "\"workspace_create_ns\":%llu,"
        "\"step_solve_ns\":%llu,"
        "\"window_ns\":%llu,"
        "\"eess_ns\":%llu,"
        "\"topology_ns\":%llu,"
        "\"homotopy_ns\":%llu,"
        "\"adapter_ns\":%llu,"
        "\"graph_epoch_ns\":%llu,"
        "\"shadow_probe_ns\":%llu,"
        "\"residual_verify_ns\":%llu,"
        "\"teardown_ns\":%llu"
        "},"
        "\"counters\":{"
        "\"rhs_evals\":%llu,"
        "\"jvp_evals\":%llu,"
        "\"jacobian_evals\":%llu,"
        "\"time_deriv_evals\":%llu,"
        "\"fd_rhs_evals\":%llu,"
        "\"residual_evals\":%llu,"
        "\"linear_factorizations\":%llu,"
        "\"linear_solves\":%llu,"
        "\"krylov_iterations\":%llu,"
        "\"newton_iterations\":%llu,"
        "\"accepted_steps\":%llu,"
        "\"rejected_steps\":%llu,"
        "\"shadow_probes_discarded\":%llu,"
        "\"topology_evals\":%llu,"
        "\"eess_candidate_evals\":%llu,"
        "\"homotopy_step_evals\":%llu,"
        "\"cuda_kernel_launches\":%llu,"
        "\"libtorch_op_launches\":%llu,"
        "\"cuda_h2d_bytes\":%llu,"
        "\"cuda_d2h_bytes\":%llu,"
        "\"nvrtc_compile_ns\":%llu,"
        "\"cuda_sync_ns\":%llu,"
        "\"online_update_accepted\":%llu,"
        "\"online_update_rolled_back\":%llu,"
        "\"fallbacks\":%llu,"
        "\"hot_loop_heap_allocs\":%llu"
        "},"
        "\"module_stats\":{"
        "\"window_calls\":%llu,"
        "\"window_converged\":%llu,"
        "\"window_verified\":%llu,"
        "\"eess_calls\":%llu,"
        "\"eess_stencil_calls\":%llu,"
        "\"eess_commits\":%llu,"
        "\"eess_rollbacks\":%llu,"
        "\"topo_calls\":%llu,"
        "\"topo_total_candidates\":%llu,"
        "\"topo_pruned_candidates\":%llu,"
        "\"homotopy_calls\":%llu,"
        "\"homotopy_converged\":%llu,"
        "\"homotopy_verified_bdf1\":%llu,"
        "\"adapter_calls\":%llu,"
        "\"adapter_updates\":%llu,"
        "\"adapter_rollbacks\":%llu,"
        "\"adapter_abstains\":%llu,"
        "\"adapter_verified\":%llu,"
        "\"graph_epoch_calls\":%llu,"
        "\"graph_epoch_used\":%llu,"
        "\"graph_epoch_host_launches\":%llu,"
        "\"graph_epoch_proxy_accepted\":%llu,"
        "\"graph_epoch_proxy_rejected\":%llu,"
        "\"graph_epoch_proxy_residual_evals\":%llu,"
        "\"pcr_steps\":%llu,"
        "\"pcr_fallbacks\":%llu,"
        "\"probe_submitted\":%llu,"
        "\"probe_completed\":%llu,"
        "\"probe_discarded\":%llu,"
        "\"last_probe_regime\":%d,"
        "\"last_probe_nonnormality\":%.16g,"
        "\"residual_verifications\":%llu,"
        "\"aux_proposals_rejected\":%llu,"
        "\"unsupported_module_fallbacks\":%llu,"
        "\"bdf1_candidates_verified\":%llu,"
        "\"window_warmstarts_used\":%llu,"
        "\"adapter_precond_applies\":%llu,"
        "\"adapter_smw_fallbacks\":%llu,"
        "\"eess_rescues_attempted\":%llu,"
        "\"eess_seeds_accepted\":%llu,"
        "\"topo_pruned_seeds\":%llu,"
        "\"homotopy_step_calls\":%llu,"
        "\"homotopy_seeds_accepted\":%llu,"
        "\"probe_routing_decisions\":%llu,"
        "\"jfnk_gpu_solves\":%llu,"
        "\"jfnk_cpu_solves\":%llu,"
        "\"jfnk_gpu_fallbacks\":%llu,"
        "\"bdf1_steps\":%llu,"
        "\"bdf2_steps\":%llu,"
        "\"rescue_newton_iterations\":%llu,"
        "\"rescue_krylov_iterations\":%llu,"
        "\"homotopy_folds_detected\":%llu,"
        "\"homotopy_branch_reversals\":%llu,"
        "\"homotopy_max_path_residual\":%.16g,"
        "\"homotopy_min_alignment\":%.16g"
        "}"
        "}\n",
        r.success ? "true" : "false",
        static_cast<int>(r.status),
        err_esc.c_str(),
        flags_esc.c_str(),
        cflags_esc.c_str(),
        json_escape(r.coupling_mode).c_str(),
        model_esc.c_str(),
        route_esc.c_str(),
        r.is_cal_case ? "true" : "false",
        json_escape(r.injected_fault).c_str(),
        r.dim,
        r.n_outputs,
        tau,
        rtol,
        atol,
        r.seconds,
        r.gpu_used ? "true" : "false",
        r.companion_loaded ? "true" : "false",
        r.success
            ? mosaic_ode::detail_sha256::compute_traj_sha256(
                  r.dim, r.n_outputs, c.accepted_steps, r.trajectory.data()).c_str()
            : "",
        static_cast<unsigned long long>(c.fallbacks),
        static_cast<unsigned long long>(t.companion_load_ns),
        static_cast<unsigned long long>(t.workspace_create_ns),
        static_cast<unsigned long long>(t.step_solve_ns),
        static_cast<unsigned long long>(t.window_ns),
        static_cast<unsigned long long>(t.eess_ns),
        static_cast<unsigned long long>(t.topology_ns),
        static_cast<unsigned long long>(t.homotopy_ns),
        static_cast<unsigned long long>(t.adapter_ns),
        static_cast<unsigned long long>(t.graph_epoch_ns),
        static_cast<unsigned long long>(t.shadow_probe_ns),
        static_cast<unsigned long long>(t.residual_verify_ns),
        static_cast<unsigned long long>(t.teardown_ns),
        static_cast<unsigned long long>(c.rhs_evals),
        static_cast<unsigned long long>(c.jvp_evals),
        static_cast<unsigned long long>(c.jacobian_evals),
        static_cast<unsigned long long>(c.time_deriv_evals),
        static_cast<unsigned long long>(c.fd_rhs_evals),
        static_cast<unsigned long long>(c.residual_evals),
        static_cast<unsigned long long>(c.linear_factorizations),
        static_cast<unsigned long long>(c.linear_solves),
        static_cast<unsigned long long>(c.krylov_iterations),
        static_cast<unsigned long long>(c.newton_iterations),
        static_cast<unsigned long long>(c.accepted_steps),
        static_cast<unsigned long long>(c.rejected_steps),
        static_cast<unsigned long long>(c.shadow_probes_discarded),
        static_cast<unsigned long long>(c.topology_evals),
        static_cast<unsigned long long>(c.eess_candidate_evals),
        static_cast<unsigned long long>(c.homotopy_step_evals),
        static_cast<unsigned long long>(c.cuda_kernel_launches),
        static_cast<unsigned long long>(c.libtorch_op_launches),
        static_cast<unsigned long long>(c.cuda_h2d_bytes),
        static_cast<unsigned long long>(c.cuda_d2h_bytes),
        static_cast<unsigned long long>(c.nvrtc_compile_ns),
        static_cast<unsigned long long>(c.cuda_sync_ns),
        static_cast<unsigned long long>(c.online_update_accepted),
        static_cast<unsigned long long>(c.online_update_rolled_back),
        static_cast<unsigned long long>(c.fallbacks),
        static_cast<unsigned long long>(c.hot_loop_heap_allocs),
        static_cast<unsigned long long>(m.window_calls),
        static_cast<unsigned long long>(m.window_converged),
        static_cast<unsigned long long>(m.window_verified),
        static_cast<unsigned long long>(m.eess_calls),
        static_cast<unsigned long long>(m.eess_stencil_calls),
        static_cast<unsigned long long>(m.eess_commits),
        static_cast<unsigned long long>(m.eess_rollbacks),
        static_cast<unsigned long long>(m.topo_calls),
        static_cast<unsigned long long>(m.topo_total_candidates),
        static_cast<unsigned long long>(m.topo_pruned_candidates),
        static_cast<unsigned long long>(m.homotopy_calls),
        static_cast<unsigned long long>(m.homotopy_converged),
        static_cast<unsigned long long>(m.homotopy_verified_bdf1),
        static_cast<unsigned long long>(m.adapter_calls),
        static_cast<unsigned long long>(m.adapter_updates),
        static_cast<unsigned long long>(m.adapter_rollbacks),
        static_cast<unsigned long long>(m.adapter_abstains),
        static_cast<unsigned long long>(m.adapter_verified),
        static_cast<unsigned long long>(m.graph_epoch_calls),
        static_cast<unsigned long long>(m.graph_epoch_used),
        static_cast<unsigned long long>(m.graph_epoch_host_launches),
        static_cast<unsigned long long>(m.graph_epoch_proxy_accepted),
        static_cast<unsigned long long>(m.graph_epoch_proxy_rejected),
        static_cast<unsigned long long>(m.graph_epoch_proxy_residual_evals),
        static_cast<unsigned long long>(m.pcr_steps),
        static_cast<unsigned long long>(m.pcr_fallbacks),
        static_cast<unsigned long long>(m.probe_submitted),
        static_cast<unsigned long long>(m.probe_completed),
        static_cast<unsigned long long>(m.probe_discarded),
        m.last_probe_regime,
        std::isfinite(m.last_probe_nonnormality) ? m.last_probe_nonnormality : 0.0,
        static_cast<unsigned long long>(m.residual_verifications),
        static_cast<unsigned long long>(m.aux_proposals_rejected),
        static_cast<unsigned long long>(m.unsupported_module_fallbacks),
        static_cast<unsigned long long>(m.bdf1_candidates_verified),
        static_cast<unsigned long long>(m.window_warmstarts_used),
        static_cast<unsigned long long>(m.adapter_precond_applies),
        static_cast<unsigned long long>(m.adapter_smw_fallbacks),
        static_cast<unsigned long long>(m.eess_rescues_attempted),
        static_cast<unsigned long long>(m.eess_seeds_accepted),
        static_cast<unsigned long long>(m.topo_pruned_seeds),
        static_cast<unsigned long long>(m.homotopy_step_calls),
        static_cast<unsigned long long>(m.homotopy_seeds_accepted),
        static_cast<unsigned long long>(m.probe_routing_decisions),
        static_cast<unsigned long long>(m.jfnk_gpu_solves),
        static_cast<unsigned long long>(m.jfnk_cpu_solves),
        static_cast<unsigned long long>(m.jfnk_gpu_fallbacks),
        static_cast<unsigned long long>(m.bdf1_steps),
        static_cast<unsigned long long>(m.bdf2_steps),
        static_cast<unsigned long long>(m.rescue_newton_iterations),
        static_cast<unsigned long long>(m.rescue_krylov_iterations),
        static_cast<unsigned long long>(m.homotopy_folds_detected),
        static_cast<unsigned long long>(m.homotopy_branch_reversals),
        std::isfinite(m.homotopy_max_path_residual) ? m.homotopy_max_path_residual : 0.0,
        std::isfinite(m.homotopy_min_alignment) ? m.homotopy_min_alignment : 0.0);
}

}  // namespace

int main(int argc, char **argv) {
    const char *flags = nullptr;
    const char *lib_path = nullptr;
    const char *coupling_str = "shadow";
    const char *audit_ledger = nullptr;
    const char *inject_fault_str = "none";
    const char *deriv_policy_str = "provided_only";
    int case_id = -1;
    bool is_cal_case = false;
    bool saw_case = false;
    bool saw_cal_case = false;
    double tau = 0.0;
    double rtol = 0.0;
    double atol = 0.0;
    double rescue_trigger = 0.0;
    int gmres_m = 0;
    int smw_max_rank = 0;
    bool ic_builtin = false;
    bool no_stdout_traj = false;
    std::uint64_t max_attempts = 100000u;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--flags") == 0 && i + 1 < argc) {
            flags = argv[++i];
        } else if (std::strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], case_id)) return 2;
            saw_case = true;
        } else if (std::strcmp(argv[i], "--cal-case") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], case_id)) return 2;
            is_cal_case = true;
            saw_cal_case = true;
        } else if (std::strcmp(argv[i], "--inject-fault") == 0 && i + 1 < argc) {
            inject_fault_str = argv[++i];
        } else if (std::strcmp(argv[i], "--deriv-policy") == 0 && i + 1 < argc) {
            deriv_policy_str = argv[++i];
        } else if (std::strcmp(argv[i], "--tau") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], tau)) return 2;
        } else if (std::strcmp(argv[i], "--rtol") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], rtol)) return 2;
        } else if (std::strcmp(argv[i], "--atol") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], atol)) return 2;
        } else if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
            lib_path = argv[++i];
        } else if (std::strcmp(argv[i], "--coupling") == 0 && i + 1 < argc) {
            coupling_str = argv[++i];
        } else if (std::strcmp(argv[i], "--audit-ledger") == 0 && i + 1 < argc) {
            audit_ledger = argv[++i];
        } else if (std::strcmp(argv[i], "--rescue-trigger") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], rescue_trigger)) return 2;
        } else if (std::strcmp(argv[i], "--gmres-m") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], gmres_m)) return 2;
        } else if (std::strcmp(argv[i], "--smw-max-rank") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], smw_max_rank)) return 2;
        } else if (std::strcmp(argv[i], "--max-attempts") == 0 && i + 1 < argc) {
            if (!parse_u64(argv[++i], max_attempts)) return 2;
        } else if (std::strcmp(argv[i], "--ic-builtin") == 0) {
            ic_builtin = true;
        } else if (std::strcmp(argv[i], "--no-stdout-traj") == 0) {
            no_stdout_traj = true;
        } else {
            std::fprintf(stderr, "{\"error\":\"unknown or incomplete CLI argument: %s\"}\n", argv[i]);
            return 2;
        }
    }

    mosaic_ode::CouplingMode coupling_mode = mosaic_ode::CouplingMode::ShadowSidecarVerified;
    if (std::strcmp(coupling_str, "shadow") == 0) {
        coupling_mode = mosaic_ode::CouplingMode::ShadowSidecarVerified;
    } else if (std::strcmp(coupling_str, "closed-loop") == 0) {
        coupling_mode = mosaic_ode::CouplingMode::ClosedLoopSolverCoupled;
    } else {
        std::fprintf(stderr, "{\"error\":\"invalid --coupling value (expected shadow or closed-loop)\"}\n");
        return 2;
    }

    if (saw_case && saw_cal_case) {
        std::fprintf(stderr, "{\"error\":\"--case and --cal-case are mutually exclusive\"}\n");
        return 2;
    }

    mosaic_ode::FaultInjectKind fault_inject = mosaic_ode::FaultInjectKind::None;
    if (std::strcmp(inject_fault_str, "none") == 0) {
        fault_inject = mosaic_ode::FaultInjectKind::None;
    } else if (std::strcmp(inject_fault_str, "capability_denied") == 0) {
        fault_inject = mosaic_ode::FaultInjectKind::CapabilityDenied;
    } else if (std::strcmp(inject_fault_str, "oom") == 0) {
        fault_inject = mosaic_ode::FaultInjectKind::SimulatedOom;
    } else if (std::strcmp(inject_fault_str, "stale_cache") == 0) {
        fault_inject = mosaic_ode::FaultInjectKind::StaleCache;
    } else if (std::strcmp(inject_fault_str, "gpu_error") == 0) {
        fault_inject = mosaic_ode::FaultInjectKind::GpuKernelError;
    } else {
        std::fprintf(stderr, "{\"error\":\"invalid --inject-fault value\"}\n");
        return 2;
    }

    mosaic_derivative_policy deriv_policy = MOSAIC_DERIV_PROVIDED_ONLY;
    if (std::strcmp(deriv_policy_str, "provided_only") == 0) {
        deriv_policy = MOSAIC_DERIV_PROVIDED_ONLY;
    } else if (std::strcmp(deriv_policy_str, "fd_allowed") == 0) {
        deriv_policy = MOSAIC_DERIV_ALLOW_FD;
    } else if (std::strcmp(deriv_policy_str, "forbidden") == 0) {
        deriv_policy = MOSAIC_DERIV_FORBIDDEN;
    } else {
        std::fprintf(stderr, "{\"error\":\"invalid --deriv-policy value\"}\n");
        return 2;
    }

    if (flags == nullptr || case_id < 0 || case_id > 3 || !(tau > 0.0) ||
        !(rtol > 0.0) || !(atol > 0.0)) {
        std::fprintf(stderr, "{\"error\":\"missing required CLI args (--flags --case|--cal-case --tau --rtol --atol)\"}\n");
        return 2;
    }

    std::uint32_t mask = 0u;
    std::string parse_err;
    if (!mosaic_ode::parse_module_flags(flags, mask, &parse_err)) {
        std::fprintf(stderr, "{\"error\":\"%s\"}\n", parse_err.c_str());
        return 2;
    }

    const std::size_t dim = mosaic_ode::case_dim_for(case_id, is_cal_case);
    std::vector<double> y0;
    const double *y0_ptr = nullptr;
    std::size_t y0_len = 0u;

    if (!ic_builtin && !isatty(fileno(stdin))) {
        y0.resize(dim);
        const std::size_t got = std::fread(y0.data(), sizeof(double), dim, stdin);
        if (got == dim) {
            y0_ptr = y0.data();
            y0_len = dim;
        } else if (got != 0u) {
            std::fprintf(stderr, "{\"error\":\"truncated stdin initial state (%zu/%zu doubles)\"}\n",
                         got, dim);
            return 2;
        }
        // got == 0 falls back cleanly to built-in deterministic initial state matching reaction_reference.py.
    }

    mosaic_ode::MosaicSolveConfig cfg{};
    cfg.module_mask = mask;
    cfg.flags_requested = flags;
    cfg.case_id = case_id;
    cfg.is_cal_case = is_cal_case;
    cfg.tau = tau;
    cfg.rtol = rtol;
    cfg.atol = atol;
    cfg.max_attempts = max_attempts;
    cfg.n_outputs = 101u;
    cfg.t0 = 0.0;
    cfg.t_end = mosaic_ode::builtin_case_t_end(case_id);
    cfg.explicit_companion_path = lib_path;
    cfg.coupling_mode = coupling_mode;
    cfg.fault_inject = fault_inject;
    cfg.derivative_policy = deriv_policy;
    cfg.rescue_trigger_wrms = rescue_trigger;
    cfg.gmres_m = static_cast<int32_t>(gmres_m);
    cfg.smw_max_rank = static_cast<int32_t>(smw_max_rank);
    if (audit_ledger != nullptr) cfg.audit_ledger_path = audit_ledger;

    const auto result = mosaic_ode::solve_ivp_mosaic(cfg, y0_ptr, y0_len);
    emit_json_telemetry(result, tau, rtol, atol);

    if (!result.success) {
        return 3;
    }
    if (!no_stdout_traj) {
        const std::size_t total = result.trajectory.size();
        if (std::fwrite(result.trajectory.data(), sizeof(double), total, stdout) != total) {
            return 4;
        }
    }
    return 0;
}
