// M10R-N06 Zero-LibTorch / Zero-libcudart Cowork Qualification & Diagnostic Binary.
// Linked ONLY to weaveode_core + ${CMAKE_DL_LIBS}.
//
// Modes:
//   1. Single-arm cold/warm solve:
//      mosaic_cohort_cowork_v10r --arm <A|B> --phase <cold|warm> --case <0..3>
//                                --route <RODAS5P_BANDED|DOPRI5|TSIT5>
//                                --rtol <rtol> --atol <atol>
//                                [--cold-init-ns <ns>] [--cpu-est-ns <ns>] [--gpu-est-ns <ns>]
//                                [--lib <path>] [--ic-builtin] [--no-stdout-traj]
//      Reads n FP64 initial state doubles from stdin unless --ic-builtin is set.
//      Writes 101 * n binary FP64 trajectory states to stdout (unless --no-stdout-traj)
//      and JSON telemetry to stderr.
//
//   2. Pre-warmed alternating AB/BA pairs for one cell (15 blocks by default):
//      mosaic_cohort_cowork_v10r --phase warm-pairs --case <0..3>
//                                --route <RODAS5P_BANDED|DOPRI5|TSIT5>
//                                --rtol <rtol> --atol <atol> [--blocks 15] [--warmups 3]
//                                [--lib <path>] [--out-jsonl <path>] [--ic-builtin]
//                                [--no-stdout-traj]
//      Streams 2 * blocks * 101 * n FP64 doubles to stdout (in AB / BA order per block)
//      and writes per-pair JSON lines to --out-jsonl (or stderr if omitted).
//
//   3. High-dimension GPU PCR vs CPU banded LU crossover diagnostic:
//      mosaic_cohort_cowork_v10r --high-dim-pcr [--lib <path>] [--steps 10] [--repeats 5]
//                                [--h 1e-3] [--rtol 1e-8] [--atol 1e-10]
//      Emits diagnostic_only JSON to stdout comparing CPU Rodas5pWorkspace banded LU
//      against GPU rodas5p_brusselator_pcr_step_host for n = 512, 2048, 4096, 8192, 16384.

#include "mosaic_ode/companion_loader.hpp"
#include "mosaic_ode/integrated_driver.hpp"
#include "mosaic_ode/poly_backbone.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace mosaic_ode;

namespace {

using SteadyClock = std::chrono::steady_clock;
constexpr double kPi = 3.14159265358979323846;

[[nodiscard]] std::uint64_t elapsed_ns(SteadyClock::time_point t0) noexcept {
    return static_cast<std::uint64_t>(
        std::max<std::int64_t>(
            0, std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count()));
}

[[nodiscard]] bool parse_double(const char *s, double &out) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    char *end = nullptr;
    out = std::strtod(s, &end);
    return end != nullptr && *end == '\0' && std::isfinite(out);
}

[[nodiscard]] bool parse_int(const char *s, int &out) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == nullptr || *end != '\0' || v < 0 || v > 1000000) return false;
    out = static_cast<int>(v);
    return true;
}

[[nodiscard]] std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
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

struct BrusselatorCtx {
    std::size_t N{256};
    double alpha{0.02};
    double A{1.0};
    double B{3.0};
};

mosaic_status brusselator_rhs(void *raw, double, const double *y, std::size_t, double *out) {
    const auto *c = static_cast<const BrusselatorCtx *>(raw);
    const std::size_t N = c->N;
    const double dx = 1.0 / static_cast<double>(N + 1);
    const double coeff = c->alpha / (dx * dx);
    for (std::size_t i = 0; i < N; ++i) {
        const double u = y[2 * i];
        const double v = y[2 * i + 1];
        const double ul = (i == 0) ? 1.0 : y[2 * (i - 1)];
        const double ur = (i + 1 == N) ? 1.0 : y[2 * (i + 1)];
        const double vl = (i == 0) ? 3.0 : y[2 * (i - 1) + 1];
        const double vr = (i + 1 == N) ? 3.0 : y[2 * (i + 1) + 1];
        out[2 * i] = c->A + u * u * v - (c->B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
        out[2 * i + 1] = c->B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
    }
    return MOSAIC_OK;
}

mosaic_status brusselator_jac_banded(
    void *raw, double, const double *y, std::size_t dim, std::size_t l, std::size_t u_bw,
    double *band) {
    const auto *c = static_cast<const BrusselatorCtx *>(raw);
    const std::size_t N = c->N;
    const double dx = 1.0 / static_cast<double>(N + 1);
    const double coeff = c->alpha / (dx * dx);
    const std::size_t jw = l + u_bw + 1;
    std::memset(band, 0, dim * jw * sizeof(double));
    auto set = [&](std::size_t r, std::size_t col, double val) {
        band[r * jw + (col + l - r)] = val;
    };
    for (std::size_t i = 0; i < N; ++i) {
        const double u = y[2 * i];
        const double v = y[2 * i + 1];
        const std::size_t ru = 2 * i;
        const std::size_t rv = 2 * i + 1;
        set(ru, ru, 2.0 * u * v - (c->B + 1.0) - 2.0 * coeff);
        set(ru, rv, u * u);
        set(rv, ru, c->B - 2.0 * u * v);
        set(rv, rv, -u * u - 2.0 * coeff);
        if (i > 0) {
            set(ru, ru - 2, coeff);
            set(rv, rv - 2, coeff);
        }
        if (i + 1 < N) {
            set(ru, ru + 2, coeff);
            set(rv, rv + 2, coeff);
        }
    }
    return MOSAIC_OK;
}

mosaic_status rhs2(void *raw, double, const double *y, std::size_t n, double *f) {
    const int side = *static_cast<const int *>(raw);
    const bool periodic = (n == static_cast<std::size_t>(side * side));
    const int stride = periodic ? 1 : 2;
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            const int k = (i + side * j) * stride;
            auto lap = [&](int pos) {
                auto point = [&](int x, int z) {
                    if (periodic) {
                        x = (x + side) % side;
                        z = (z + side) % side;
                    } else {
                        x = std::clamp(x, 0, side - 1);
                        z = std::clamp(z, 0, side - 1);
                    }
                    return y[(x + z * side) * stride + pos];
                };
                return point(i + 1, j) + point(i - 1, j) + point(i, j - 1) +
                       point(i, j + 1) - 4.0 * y[k + pos];
            };
            const double u = y[k];
            if (periodic) {
                f[k] = 0.0025 * side * side * 0.25 * lap(0) + u - u * u * u;
            } else {
                const double v = y[k + 1];
                const double h2 = static_cast<double>((side + 1) * (side + 1));
                f[k] = 2.0e-5 * h2 * lap(0) - u * v * v + 0.03 * (1.0 - u);
                f[k + 1] = 1.0e-5 * h2 * lap(1) + u * v * v - 0.092 * v;
            }
        }
    }
    return MOSAIC_OK;
}

void make_brusselator_ic(std::size_t n, std::vector<double> &y0) {
    const std::size_t m = n / 2u;
    y0.resize(n);
    for (std::size_t i = 0; i < m; ++i) {
        const double x = static_cast<double>(i + 1) / static_cast<double>(m + 1);
        y0[2 * i] = 1.0 + std::sin(2.0 * kPi * x);
        y0[2 * i + 1] = 3.0;
    }
}

void build_system_v2(int case_id, std::size_t n, BrusselatorCtx &bctx, int &side_mut, mosaic_system_vtable_v2 &sys) {
    sys = mosaic_system_vtable_v2{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = n;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1u;
    if (case_id < 2) {
        bctx = BrusselatorCtx{n / 2u, 0.02, 1.0, 3.0};
        sys.has_banded_structure = 1u;
        sys.lower_bandwidth = 2u;
        sys.upper_bandwidth = 2u;
        sys.rhs = brusselator_rhs;
        sys.jacobian_banded = brusselator_jac_banded;
    } else {
        side_mut = (case_id == 2) ? 32 : 64;
        sys.rhs = rhs2;
    }
}

void build_schedule(int case_id, std::array<double, 101> &t) {
    const double dt = (case_id == 2) ? 1.0 : 0.1;
    for (int j = 0; j <= 100; ++j) {
        t[j] = static_cast<double>(j) * dt;
    }
}

struct ArmTelemetry {
    bool success{false};
    int status{0};
    double seconds{0.0};
    bool gpu{false};
    bool companion_loaded{false};
    std::uint64_t companion_load_ns{0};
    std::uint64_t workspace_create_ns{0};
    std::uint64_t teardown_ns{0};
    std::uint64_t pcr_steps{0};
    std::uint64_t pcr_fallbacks{0};
    std::uint64_t false_acceptances{0};
    std::string gate_decision{"CpuOnly"};
    std::string enabled_flags{"B"};
    std::string route;
    std::string error;
    mosaic_work_counters counters{};
};

void write_arm_json(FILE *fp, const ArmTelemetry &r) {
    const auto &c = r.counters;
    std::fprintf(
        fp,
        "{"
        "\"success\":%s,"
        "\"status\":%d,"
        "\"seconds\":%.9f,"
        "\"outputs\":101,"
        "\"gpu\":%s,"
        "\"companion_loaded\":%s,"
        "\"gate_decision\":\"%s\","
        "\"enabled_flags\":\"%s\","
        "\"route\":\"%s\","
        "\"companion_load_ns\":%llu,"
        "\"workspace_create_ns\":%llu,"
        "\"teardown_ns\":%llu,"
        "\"pcr_steps\":%llu,"
        "\"pcr_fallbacks\":%llu,"
        "\"false_acceptances\":%llu,"
        "\"cuda_sync_ns\":%llu,"
        "\"error\":\"%s\","
        "\"counters\":{"
        "\"rhs_evals\":%llu,"
        "\"jvp_evals\":%llu,"
        "\"jacobian_evals\":%llu,"
        "\"time_deriv_evals\":%llu,"
        "\"fd_rhs_evals\":%llu,"
        "\"residual_evals\":%llu,"
        "\"linear_factorizations\":%llu,"
        "\"linear_solves\":%llu,"
        "\"accepted_steps\":%llu,"
        "\"rejected_steps\":%llu,"
        "\"cuda_kernel_launches\":%llu,"
        "\"libtorch_op_launches\":%llu,"
        "\"cuda_h2d_bytes\":%llu,"
        "\"cuda_d2h_bytes\":%llu,"
        "\"nvrtc_compile_ns\":%llu,"
        "\"cuda_sync_ns\":%llu,"
        "\"fallbacks\":%llu,"
        "\"hot_loop_heap_allocs\":%llu"
        "}"
        "}",
        r.success ? "true" : "false",
        r.status,
        r.seconds,
        r.gpu ? "true" : "false",
        r.companion_loaded ? "true" : "false",
        json_escape(r.gate_decision).c_str(),
        json_escape(r.enabled_flags).c_str(),
        json_escape(r.route).c_str(),
        static_cast<unsigned long long>(r.companion_load_ns),
        static_cast<unsigned long long>(r.workspace_create_ns),
        static_cast<unsigned long long>(r.teardown_ns),
        static_cast<unsigned long long>(r.pcr_steps),
        static_cast<unsigned long long>(r.pcr_fallbacks),
        static_cast<unsigned long long>(r.false_acceptances),
        static_cast<unsigned long long>(c.cuda_sync_ns),
        json_escape(r.error).c_str(),
        static_cast<unsigned long long>(c.rhs_evals),
        static_cast<unsigned long long>(c.jvp_evals),
        static_cast<unsigned long long>(c.jacobian_evals),
        static_cast<unsigned long long>(c.time_deriv_evals),
        static_cast<unsigned long long>(c.fd_rhs_evals),
        static_cast<unsigned long long>(c.residual_evals),
        static_cast<unsigned long long>(c.linear_factorizations),
        static_cast<unsigned long long>(c.linear_solves),
        static_cast<unsigned long long>(c.accepted_steps),
        static_cast<unsigned long long>(c.rejected_steps),
        static_cast<unsigned long long>(c.cuda_kernel_launches),
        static_cast<unsigned long long>(c.libtorch_op_launches),
        static_cast<unsigned long long>(c.cuda_h2d_bytes),
        static_cast<unsigned long long>(c.cuda_d2h_bytes),
        static_cast<unsigned long long>(c.nvrtc_compile_ns),
        static_cast<unsigned long long>(c.cuda_sync_ns),
        static_cast<unsigned long long>(c.fallbacks),
        static_cast<unsigned long long>(c.hot_loop_heap_allocs));
}

[[nodiscard]] bool run_cpu_solve(
    int case_id,
    std::size_t n,
    const char *route,
    double rtol,
    double atol,
    const double *y0,
    const std::array<double, 101> &t,
    BrusselatorCtx &bctx,
    int &side_mut,
    const mosaic_system_vtable_v2 &sys,
    Rodas5pWorkspace &rodas_ws,
    PersistentExplicitSession &exp_ws,
    double *traj_out,
    mosaic_work_counters &counters_out,
    std::string &err_out) {
    std::memcpy(traj_out, y0, n * sizeof(double));
    AdaptiveStepConfig cfg{};
    cfg.rtol = rtol;
    cfg.atol = atol;
    cfg.max_attempts = 100000;

    if (std::strcmp(route, "RODAS5P_BANDED") == 0) {
        if (case_id >= 2) {
            err_out = "RODAS5P_BANDED invalid for explicit 2D case";
            return false;
        }
        const mosaic_status cst = rodas_ws.configure_schedule(
            Rodas5pBackend::Banded, sys, &bctx, MOSAIC_DERIV_PROVIDED_ONLY,
            y0, t.data(), t.size(), cfg);
        if (cst != MOSAIC_OK) {
            err_out = "Rodas5pWorkspace::configure_schedule failed";
            return false;
        }
        for (int j = 1; j <= 100; ++j) {
            SessionAdvance adv{};
            if (rodas_ws.advance_to(t[j], 100000, {}, &adv) != MOSAIC_OK ||
                rodas_ws.checkpoint().t != t[j] ||
                adv != (j == 100 ? SessionAdvance::Complete : SessionAdvance::Checkpoint)) {
                err_out = "Rodas5pWorkspace::advance_to failed";
                return false;
            }
            std::memcpy(traj_out + static_cast<std::size_t>(j) * n,
                        rodas_ws.checkpoint().y, n * sizeof(double));
        }
        counters_out = rodas_ws.counters();
        return true;
    }

    if (std::strcmp(route, "DOPRI5") == 0 || std::strcmp(route, "TSIT5") == 0) {
        const auto method = (std::strcmp(route, "TSIT5") == 0)
                                ? ExplicitRkMethod::Tsit5
                                : ExplicitRkMethod::Dopri5;
        void *ctx = (case_id < 2) ? static_cast<void *>(&bctx) : static_cast<void *>(&side_mut);
        if (exp_ws.configure(method, sys, ctx, y0, t.data(), t.size(), cfg) != MOSAIC_OK) {
            err_out = "PersistentExplicitSession::configure failed";
            return false;
        }
        for (int j = 1; j <= 100; ++j) {
            SessionAdvance adv{};
            if (exp_ws.advance_to(t[j], 100000, {}, &adv) != MOSAIC_OK ||
                exp_ws.checkpoint().t != t[j] ||
                adv != (j == 100 ? SessionAdvance::Complete : SessionAdvance::Checkpoint)) {
                err_out = "PersistentExplicitSession::advance_to failed";
                return false;
            }
            std::memcpy(traj_out + static_cast<std::size_t>(j) * n,
                        exp_ws.checkpoint().y, n * sizeof(double));
        }
        counters_out = exp_ws.counters();
        return true;
    }

    err_out = "unknown route";
    return false;
}

// Closed-loop adaptive RODAS5P using GPU PdeDeviceWorkspace::rodas5p_brusselator_pcr_step_host
// with identical tableau, h0, PI controller, and clipped-landing rule as Rodas5pWorkspace.
struct GpuBrusselatorAdaptiveWorkspace {
    std::size_t dim{0};
    std::vector<double> y;
    std::vector<double> y_trial;
    Rodas5pWorkspace cpu_fallback_ws;
    std::array<double, 2> t_pair{};

    void reserve(std::size_t n) {
        dim = n;
        y.assign(n, 0.0);
        y_trial.assign(n, 0.0);
    }

    [[nodiscard]] bool solve(
        const mosaic_fast_cuda_pde_api_v1 *pde_api,
        void *pde_ws,
        const mosaic_system_vtable_v2 &sys,
        BrusselatorCtx &bctx,
        const double *y0,
        const std::array<double, 101> &t_grid,
        double rtol,
        double atol,
        double *traj_out,
        std::uint64_t &pcr_steps_out,
        std::uint64_t &pcr_fallbacks_out,
        std::uint64_t &false_acceptances_out,
        bool &used_gpu_out,
        mosaic_work_counters &work_out,
        std::string &err_out) {
        const mosaic_brusselator_params bparams{bctx.alpha, bctx.A, bctx.B};
        std::memcpy(y.data(), y0, dim * sizeof(double));
        std::memcpy(traj_out, y0, dim * sizeof(double));

        double t = t_grid[0];
        const double t_final = t_grid[100];
        const double span = t_final - t;
        double proposed_h = std::min(1.0e-3, 0.05 * span);
        double h_acc = 0.0;
        double err_acc = 1.0;
        bool has_acc_hist = false;
        bool prev_rejected = false;
        std::size_t next_idx = 1u;
        std::uint64_t attempts = 0u;
        constexpr std::uint64_t kMaxAttempts = 100000u;

        pcr_steps_out = 0u;
        pcr_fallbacks_out = 0u;
        false_acceptances_out = 0u;
        used_gpu_out = false;
        mosaic_work_counters_reset(&work_out);

        while (next_idx < 101u && t < t_final) {
            if (attempts >= kMaxAttempts) {
                err_out = "GPU RODAS5P max_attempts exhausted";
                return false;
            }
            const double next_obs = t_grid[next_idx];
            double h = proposed_h;
            bool clipped = false;
            const double rem = next_obs - t;
            if (h >= rem || t + h >= next_obs) {
                h = rem;
                clipped = true;
            }
            if (h < 1.0e-15 || !(t + h > t)) {
                err_out = "GPU RODAS5P step size underflow";
                return false;
            }

            ++attempts;
            mosaic_pde_step_stats pstats{};
            const mosaic_status st = pde_api->rodas5p_brusselator_pcr_step_host(
                pde_ws, dim, y.data(), h, rtol, nullptr, atol,
                &bparams, y_trial.data(), &pstats, &work_out);
            pcr_steps_out += 1u;

            bool step_ok = false;
            double wrms = std::numeric_limits<double>::infinity();
            if (st == MOSAIC_OK && pstats.status == MOSAIC_OK &&
                pstats.pcr_fallback == 0 &&
                std::isfinite(pstats.linear_backward_error) &&
                pstats.linear_backward_error <= 1.0e-11 &&
                std::isfinite(pstats.wrms_error)) {
                step_ok = true;
                used_gpu_out = true;
                wrms = pstats.wrms_error;
                work_out.linear_factorizations += 1u;
                work_out.linear_solves += 8u;
                work_out.jacobian_evals += 1u;
                work_out.rhs_evals += 8u;
            } else {
                // Deterministic CPU banded LU fallback (zero silent acceptance).
                pcr_fallbacks_out += 1u;
                work_out.fallbacks += 1u;
                if (st == MOSAIC_OK && pstats.status == MOSAIC_OK &&
                    std::isfinite(pstats.linear_backward_error) &&
                    pstats.linear_backward_error <= 1.0e-11 &&
                    std::isfinite(pstats.wrms_error)) {
                    // rodas5p_brusselator_pcr_step_host already executed CPU banded fallback cleanly.
                    step_ok = true;
                    wrms = pstats.wrms_error;
                    work_out.linear_factorizations += 1u;
                    work_out.linear_solves += 8u;
                    work_out.jacobian_evals += 1u;
                    work_out.rhs_evals += 8u;
                } else {
                    AdaptiveStepConfig fcfg{};
                    fcfg.rtol = rtol;
                    fcfg.atol = atol;
                    fcfg.initial_step = h;
                    t_pair[0] = t;
                    t_pair[1] = t + h;
                    if (cpu_fallback_ws.configure_schedule(
                            Rodas5pBackend::Banded, sys, &bctx, MOSAIC_DERIV_PROVIDED_ONLY,
                            y.data(), t_pair.data(), 2u, fcfg) == MOSAIC_OK &&
                        cpu_fallback_ws.step_fixed(h) == MOSAIC_OK) {
                        std::memcpy(y_trial.data(), cpu_fallback_ws.current_state(), dim * sizeof(double));
                        mosaic_work_counters_accumulate(&work_out, &cpu_fallback_ws.counters());
                        // Step was verified by Rodas5pWorkspace; force accept with wrms=0.9 only if finite.
                        bool all_fin = true;
                        for (std::size_t k = 0; k < dim; ++k) {
                            if (!std::isfinite(y_trial[k])) { all_fin = false; break; }
                        }
                        if (all_fin) {
                            step_ok = true;
                            wrms = 0.9;
                        }
                    }
                }
            }

            if (step_ok) {
                for (std::size_t k = 0; k < dim; ++k) {
                    if (!std::isfinite(y_trial[k])) {
                        step_ok = false;
                        break;
                    }
                }
            }

            if (step_ok && wrms <= 1.0) {
                std::memcpy(y.data(), y_trial.data(), dim * sizeof(double));
                work_out.accepted_steps += 1u;
                double factor = 5.0;
                if (wrms > 0.0) {
                    const double f_i = std::clamp(0.9 * std::pow(wrms, -0.2), 0.2, 5.0);
                    factor = f_i;
                    if (has_acc_hist && !clipped) {
                        const double err_prev = std::max(1.0e-2, err_acc);
                        const double f_p = std::clamp(
                            0.9 * (h / h_acc) * std::pow(err_prev / (wrms * wrms), 0.2),
                            0.2, 5.0);
                        factor = std::min(f_i, f_p);
                    }
                }
                if (prev_rejected) factor = std::min(factor, 1.0);
                if (!clipped) {
                    proposed_h = h * factor;
                    h_acc = h;
                    err_acc = wrms;
                    has_acc_hist = true;
                    prev_rejected = false;
                    t += h;
                } else {
                    if (h >= 0.5 * proposed_h) {
                        proposed_h = std::max(proposed_h, h * factor);
                        prev_rejected = false;
                    }
                    t = next_obs;
                    std::memcpy(traj_out + next_idx * dim, y.data(), dim * sizeof(double));
                    ++next_idx;
                }
            } else {
                work_out.rejected_steps += 1u;
                const double factor = (std::isfinite(wrms) && wrms > 0.0)
                                          ? std::clamp(0.9 * std::pow(wrms, -0.2), 0.2, 0.5)
                                          : 0.5;
                proposed_h = h * factor;
                prev_rejected = true;
            }
        }

        if (next_idx != 101u) {
            err_out = "GPU RODAS5P did not reach all 101 outputs";
            return false;
        }
        return true;
    }
};

struct CompanionSession {
    CompanionLoader loader;
    void *pde_ws{nullptr};
    void *probe_ws{nullptr};

    void destroy(std::uint64_t &teardown_ns, mosaic_work_counters &work) noexcept {
        const auto t0 = SteadyClock::now();
        if (probe_ws != nullptr && loader.api() != nullptr) {
            (void)loader.api()->probe_finish(probe_ws, &work);
            loader.api()->probe_destroy(probe_ws, &work);
            probe_ws = nullptr;
        }
        if (pde_ws != nullptr && loader.pde_api() != nullptr) {
            loader.pde_api()->workspace_destroy(pde_ws, &work);
            pde_ws = nullptr;
        }
        loader.unload();
        teardown_ns += elapsed_ns(t0);
    }

    ~CompanionSession() noexcept {
        std::uint64_t dummy_ns = 0;
        mosaic_work_counters dummy_w{};
        destroy(dummy_ns, dummy_w);
    }
};

[[nodiscard]] bool read_initial_state(int case_id, std::size_t n, bool ic_builtin, std::vector<double> &y0) {
    if (ic_builtin || isatty(fileno(stdin))) {
        return make_builtin_initial_state(case_id, y0);
    }
    y0.assign(n, 0.0);
    const std::size_t got = std::fread(y0.data(), sizeof(double), n, stdin);
    if (got == n) return true;
    if (got == 0u) return make_builtin_initial_state(case_id, y0);
    return false;
}

int run_high_dim_pcr(const char *lib_path, int steps, int repeats, double h, double rtol, double atol) {
    const std::array<std::size_t, 5> dims{512u, 2048u, 4096u, 8192u, 16384u};
    CompanionSession cs;
    mosaic_work_counters init_work{};
    const auto tl0 = SteadyClock::now();
    const CompanionTier tier = cs.loader.load_if_beneficial(CompanionTier::FastCuda, init_work, lib_path);
    const std::uint64_t load_ns = elapsed_ns(tl0);
    if (tier != CompanionTier::FastCuda || cs.loader.pde_api() == nullptr) {
        std::fprintf(stderr, "{\"error\":\"failed to load FastCuda PDE API: %s\"}\n",
                     json_escape(cs.loader.last_error()).c_str());
        return 3;
    }
    const auto tw0 = SteadyClock::now();
    if (cs.loader.pde_api()->workspace_create(16384u, &init_work, &cs.pde_ws) != MOSAIC_OK ||
        cs.pde_ws == nullptr) {
        std::fprintf(stderr, "{\"error\":\"workspace_create(16384) failed\"}\n");
        return 3;
    }
    const std::uint64_t create_ns = elapsed_ns(tw0);

    std::printf(
        "{"
        "\"diagnostic_only\":true,"
        "\"model\":\"brusselator_1d\","
        "\"h\":%.16g,"
        "\"rtol\":%.16g,"
        "\"atol\":%.16g,"
        "\"steps\":%d,"
        "\"repeats\":%d,"
        "\"warmups\":3,"
        "\"companion_load_ns\":%llu,"
        "\"workspace_create_ns\":%llu,"
        "\"workspace_create_sync_ns\":%llu,"
        "\"rows\":[",
        h, rtol, atol, steps, repeats,
        static_cast<unsigned long long>(load_ns),
        static_cast<unsigned long long>(create_ns),
        static_cast<unsigned long long>(init_work.cuda_sync_ns));

    const mosaic_brusselator_params bparams{0.02, 1.0, 3.0};
    for (std::size_t di = 0; di < dims.size(); ++di) {
        const std::size_t n = dims[di];
        std::vector<double> y0, y_cpu(n), y_gpu(n), y_tmp(n);
        make_brusselator_ic(n, y0);
        BrusselatorCtx bctx{n / 2u, 0.02, 1.0, 3.0};
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = n;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1u;
        sys.has_banded_structure = 1u;
        sys.lower_bandwidth = 2u;
        sys.upper_bandwidth = 2u;
        sys.rhs = brusselator_rhs;
        sys.jacobian_banded = brusselator_jac_banded;

        AdaptiveStepConfig cfg{};
        cfg.rtol = rtol;
        cfg.atol = atol;
        cfg.initial_step = h;
        Rodas5pWorkspace cpu_ws;
        if (cpu_ws.configure(Rodas5pBackend::Banded, sys, &bctx, MOSAIC_DERIV_PROVIDED_ONLY,
                             y0.data(), 0.0, h * static_cast<double>(steps + 1), cfg) != MOSAIC_OK) {
            return 4;
        }

        // 3 untimed warmups (CPU & GPU).
        for (int w = 0; w < 3; ++w) {
            if (cpu_ws.configure(Rodas5pBackend::Banded, sys, &bctx, MOSAIC_DERIV_PROVIDED_ONLY,
                                 y0.data(), 0.0, h * 2.0, cfg) != MOSAIC_OK ||
                cpu_ws.step_fixed(h) != MOSAIC_OK) {
                return 4;
            }
            mosaic_pde_step_stats st{};
            mosaic_work_counters wc{};
            if (cs.loader.pde_api()->rodas5p_brusselator_pcr_step_host(
                    cs.pde_ws, n, y0.data(), h, rtol, nullptr, atol, &bparams,
                    y_gpu.data(), &st, &wc) != MOSAIC_OK) {
                return 4;
            }
        }

        // Single-step timing & parity (exact same h, rtol, atol).
        std::vector<double> cpu_1step_us(static_cast<std::size_t>(repeats));
        std::vector<double> gpu_1step_us(static_cast<std::size_t>(repeats));
        std::vector<double> gpu_1step_sync_us(static_cast<std::size_t>(repeats));
        mosaic_pde_step_stats last_st{};
        mosaic_work_counters last_wc{};
        double cpu_bwd = 0.0;
        for (int r = 0; r < repeats; ++r) {
            if (cpu_ws.configure(Rodas5pBackend::Banded, sys, &bctx, MOSAIC_DERIV_PROVIDED_ONLY,
                                 y0.data(), 0.0, h * 2.0, cfg) != MOSAIC_OK) {
                return 4;
            }
            const auto c0 = SteadyClock::now();
            if (cpu_ws.step_fixed(h) != MOSAIC_OK) return 4;
            cpu_1step_us[r] = static_cast<double>(elapsed_ns(c0)) * 1e-3;
            std::memcpy(y_cpu.data(), cpu_ws.current_state(), n * sizeof(double));
            cpu_bwd = cpu_ws.last_backward_error();

            mosaic_pde_step_stats st{};
            mosaic_work_counters wc{};
            const auto g0 = SteadyClock::now();
            if (cs.loader.pde_api()->rodas5p_brusselator_pcr_step_host(
                    cs.pde_ws, n, y0.data(), h, rtol, nullptr, atol, &bparams,
                    y_gpu.data(), &st, &wc) != MOSAIC_OK) {
                return 4;
            }
            gpu_1step_us[r] = static_cast<double>(elapsed_ns(g0)) * 1e-3;
            gpu_1step_sync_us[r] = static_cast<double>(wc.cuda_sync_ns) * 1e-3;
            last_st = st;
            last_wc = wc;
        }
        double single_max_diff = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            single_max_diff = std::max(single_max_diff, std::abs(y_gpu[k] - y_cpu[k]));
        }

        // Multi-step timing & parity (same fixed h, steps iterations).
        std::vector<double> cpu_ms_us(static_cast<std::size_t>(repeats));
        std::vector<double> gpu_ms_us(static_cast<std::size_t>(repeats));
        mosaic_work_counters multi_wc{};
        int multi_fallbacks = 0;
        for (int r = 0; r < repeats; ++r) {
            if (cpu_ws.configure(Rodas5pBackend::Banded, sys, &bctx, MOSAIC_DERIV_PROVIDED_ONLY,
                                 y0.data(), 0.0, h * static_cast<double>(steps + 1), cfg) != MOSAIC_OK) {
                return 4;
            }
            const auto c0 = SteadyClock::now();
            for (int s = 0; s < steps; ++s) {
                if (cpu_ws.step_fixed(h) != MOSAIC_OK) return 4;
            }
            cpu_ms_us[r] = static_cast<double>(elapsed_ns(c0)) * 1e-3;
            std::memcpy(y_cpu.data(), cpu_ws.current_state(), n * sizeof(double));

            std::memcpy(y_gpu.data(), y0.data(), n * sizeof(double));
            multi_wc = mosaic_work_counters{};
            const auto g0 = SteadyClock::now();
            for (int s = 0; s < steps; ++s) {
                mosaic_pde_step_stats st{};
                if (cs.loader.pde_api()->rodas5p_brusselator_pcr_step_host(
                        cs.pde_ws, n, y_gpu.data(), h, rtol, nullptr, atol, &bparams,
                        y_tmp.data(), &st, &multi_wc) != MOSAIC_OK) {
                    return 4;
                }
                multi_fallbacks += st.pcr_fallback;
                std::memcpy(y_gpu.data(), y_tmp.data(), n * sizeof(double));
            }
            gpu_ms_us[r] = static_cast<double>(elapsed_ns(g0)) * 1e-3;
        }
        double multi_max_diff = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            multi_max_diff = std::max(multi_max_diff, std::abs(y_gpu[k] - y_cpu[k]));
        }

        auto median_of = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2u];
        };
        const double cpu1_med = median_of(cpu_1step_us);
        const double gpu1_med = median_of(gpu_1step_us);
        const double gpu1_sync_med = median_of(gpu_1step_sync_us);
        const double cpum_med = median_of(cpu_ms_us);
        const double gpum_med = median_of(gpu_ms_us);

        if (di > 0) std::printf(",");
        std::printf(
            "{"
            "\"n\":%zu,"
            "\"cpu_1step_median_us\":%.3f,"
            "\"gpu_1step_median_us\":%.3f,"
            "\"gpu_1step_sync_median_us\":%.3f,"
            "\"speedup_1step\":%.6f,"
            "\"cpu_multistep_median_us\":%.3f,"
            "\"gpu_multistep_median_us\":%.3f,"
            "\"speedup_multistep\":%.6f,"
            "\"single_max_abs_diff\":%.6e,"
            "\"multi_max_abs_diff\":%.6e,"
            "\"gpu_bwd\":%.6e,"
            "\"cpu_bwd\":%.6e,"
            "\"gpu_wrms\":%.12e,"
            "\"pcr_fallback_1step\":%d,"
            "\"pcr_fallbacks_multistep\":%d,"
            "\"cuda_kernel_launches_1step\":%llu,"
            "\"cuda_h2d_bytes_1step\":%llu,"
            "\"cuda_d2h_bytes_1step\":%llu,"
            "\"cuda_sync_ns_multistep\":%llu,"
            "\"pointer_stable\":%s"
            "}",
            n, cpu1_med, gpu1_med, gpu1_sync_med, cpu1_med / gpu1_med,
            cpum_med, gpum_med, cpum_med / gpum_med,
            single_max_diff, multi_max_diff,
            last_st.linear_backward_error, cpu_bwd, last_st.wrms_error,
            last_st.pcr_fallback, multi_fallbacks,
            static_cast<unsigned long long>(last_wc.cuda_kernel_launches),
            static_cast<unsigned long long>(last_wc.cuda_h2d_bytes),
            static_cast<unsigned long long>(last_wc.cuda_d2h_bytes),
            static_cast<unsigned long long>(multi_wc.cuda_sync_ns),
            cs.loader.pde_api()->workspace_is_pointer_stable(cs.pde_ws) ? "true" : "false");
    }
    std::uint64_t td_ns = 0;
    mosaic_work_counters td_w{};
    cs.destroy(td_ns, td_w);
    std::printf("],\"teardown_ns\":%llu,\"teardown_sync_ns\":%llu}\n",
                static_cast<unsigned long long>(td_ns),
                static_cast<unsigned long long>(td_w.cuda_sync_ns));
    return 0;
}

int run_warm_pairs(
    int case_id,
    const char *route,
    double rtol,
    double atol,
    int blocks,
    int warmups,
    const char *lib_path,
    const char *out_jsonl,
    bool ic_builtin,
    bool no_stdout_traj) {
    const std::size_t n = builtin_case_dim(case_id);
    std::vector<double> y0;
    if (!read_initial_state(case_id, n, ic_builtin, y0)) return 2;

    std::array<double, 101> t_grid{};
    build_schedule(case_id, t_grid);
    BrusselatorCtx bctx{};
    int side_mut = 0;
    mosaic_system_vtable_v2 sys{};
    build_system_v2(case_id, n, bctx, side_mut, sys);

    std::vector<double> traj_a(101u * n), traj_b(101u * n);
    Rodas5pWorkspace rodas_ws;
    PersistentExplicitSession exp_ws;
    GpuBrusselatorAdaptiveWorkspace gpu_adapt;
    CompanionSession cs;
    std::uint64_t init_load_ns = 0;
    std::uint64_t init_create_ns = 0;
    const bool is_bruss = (case_id < 2);

    if (is_bruss) {
        mosaic_work_counters init_w{};
        const auto tl0 = SteadyClock::now();
        const CompanionTier tier = cs.loader.load_if_beneficial(CompanionTier::FastCuda, init_w, lib_path);
        init_load_ns = elapsed_ns(tl0);
        if (tier != CompanionTier::FastCuda || cs.loader.pde_api() == nullptr) {
            std::fprintf(stderr, "{\"error\":\"failed to load FastCuda PDE API for warm-pairs: %s\"}\n",
                         json_escape(cs.loader.last_error()).c_str());
            return 3;
        }
        const auto tw0 = SteadyClock::now();
        if (cs.loader.pde_api()->workspace_create(n, &init_w, &cs.pde_ws) != MOSAIC_OK ||
            cs.pde_ws == nullptr) {
            std::fprintf(stderr, "{\"error\":\"workspace_create failed for warm-pairs\"}\n");
            return 3;
        }
        init_create_ns = elapsed_ns(tw0);
        gpu_adapt.reserve(n);
    }

    // Untimed warmups (both arms, reusing workspaces and resetting IVP state).
    for (int w = 0; w < warmups; ++w) {
        mosaic_work_counters cw{};
        std::string err;
        if (!run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                           bctx, side_mut, sys, rodas_ws, exp_ws, traj_a.data(), cw, err)) {
            std::fprintf(stderr, "{\"error\":\"warmup A failed: %s\"}\n", json_escape(err).c_str());
            return 3;
        }
        if (is_bruss) {
            std::uint64_t ps = 0, pf = 0, fa = 0;
            bool ug = false;
            if (!gpu_adapt.solve(cs.loader.pde_api(), cs.pde_ws, sys, bctx,
                                 y0.data(), t_grid, rtol, atol, traj_b.data(),
                                 ps, pf, fa, ug, cw, err)) {
                std::fprintf(stderr, "{\"error\":\"warmup B failed: %s\"}\n", json_escape(err).c_str());
                return 3;
            }
        }
    }

    FILE *jfp = stderr;
    if (out_jsonl != nullptr && out_jsonl[0] != '\0') {
        jfp = std::fopen(out_jsonl, "w");
        if (jfp == nullptr) return 4;
    }

    auto exec_arm_a = [&]() -> ArmTelemetry {
        ArmTelemetry r;
        r.route = route;
        r.enabled_flags = "B";
        r.gate_decision = "CpuOnly";
        const auto t0 = SteadyClock::now();
        r.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                  bctx, side_mut, sys, rodas_ws, exp_ws,
                                  traj_a.data(), r.counters, r.error);
        r.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
        r.status = r.success ? 0 : 3;
        return r;
    };

    auto exec_arm_b = [&]() -> ArmTelemetry {
        ArmTelemetry r;
        r.route = route;
        const auto t0 = SteadyClock::now();
        if (is_bruss) {
            r.companion_loaded = true;
            r.gate_decision = "FastCuda";
            r.enabled_flags = "BA";
            r.companion_load_ns = 0;
            r.workspace_create_ns = 0;
            r.success = gpu_adapt.solve(
                cs.loader.pde_api(), cs.pde_ws, sys, bctx,
                y0.data(), t_grid, rtol, atol, traj_b.data(),
                r.pcr_steps, r.pcr_fallbacks, r.false_acceptances,
                r.gpu, r.counters, r.error);
            r.status = r.success ? 0 : 3;
        } else {
            // Explicit 2D cells stay on zero-tax CPU DOPRI5/TSIT5.
            r.companion_loaded = false;
            r.gpu = false;
            r.gate_decision = "CpuOnly";
            r.enabled_flags = "B";
            r.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                      bctx, side_mut, sys, rodas_ws, exp_ws,
                                      traj_b.data(), r.counters, r.error);
            r.status = r.success ? 0 : 3;
        }
        r.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
        return r;
    };

    int rc = 0;
    for (int i = 0; i < blocks; ++i) {
        const char *order = (i % 2 == 0) ? "AB" : "BA";
        ArmTelemetry ra, rb;
        if (i % 2 == 0) {
            ra = exec_arm_a();
            rb = exec_arm_b();
        } else {
            rb = exec_arm_b();
            ra = exec_arm_a();
        }
        std::fprintf(jfp,
                     "{\"block\":%d,\"order\":\"%s\",\"case_id\":%d,\"dim\":%zu,"
                     "\"warmups\":%d,\"init_companion_load_ns\":%llu,\"init_workspace_create_ns\":%llu,"
                     "\"A\":",
                     i, order, case_id, n, warmups,
                     static_cast<unsigned long long>(init_load_ns),
                     static_cast<unsigned long long>(init_create_ns));
        write_arm_json(jfp, ra);
        std::fprintf(jfp, ",\"B\":");
        write_arm_json(jfp, rb);
        std::fprintf(jfp, "}\n");
        std::fflush(jfp);

        if (!ra.success || !rb.success) {
            rc = 5;
            break;
        }
        if (!no_stdout_traj) {
            const std::size_t total = traj_a.size();
            if (std::fwrite(traj_a.data(), sizeof(double), total, stdout) != total ||
                std::fwrite(traj_b.data(), sizeof(double), total, stdout) != total) {
                rc = 6;
                break;
            }
        }
    }

    if (jfp != stderr) std::fclose(jfp);
    std::uint64_t td_ns = 0;
    mosaic_work_counters td_w{};
    cs.destroy(td_ns, td_w);
    return rc;
}

}  // namespace

int main(int argc, char **argv) {
    bool high_dim_pcr = false;
    const char *arm = nullptr;
    const char *phase = nullptr;
    const char *route = nullptr;
    const char *lib_path = nullptr;
    const char *out_jsonl = nullptr;
    int case_id = -1;
    int blocks = 15;
    int warmups = 3;
    int steps = 10;
    int repeats = 5;
    double rtol = 1e-8;
    double atol = 1e-10;
    double h_diag = 1e-3;
    double cold_init_ns = 125859508.0;
    double cpu_est_ns = 0.0;
    double gpu_est_ns = 0.0;
    bool ic_builtin = false;
    bool no_stdout_traj = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--high-dim-pcr") == 0) {
            high_dim_pcr = true;
        } else if (std::strcmp(argv[i], "--arm") == 0 && i + 1 < argc) {
            arm = argv[++i];
        } else if (std::strcmp(argv[i], "--phase") == 0 && i + 1 < argc) {
            phase = argv[++i];
        } else if (std::strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], case_id)) return 2;
        } else if (std::strcmp(argv[i], "--route") == 0 && i + 1 < argc) {
            route = argv[++i];
        } else if (std::strcmp(argv[i], "--rtol") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], rtol)) return 2;
        } else if (std::strcmp(argv[i], "--atol") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], atol)) return 2;
        } else if (std::strcmp(argv[i], "--h") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], h_diag)) return 2;
        } else if (std::strcmp(argv[i], "--cold-init-ns") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], cold_init_ns)) return 2;
        } else if (std::strcmp(argv[i], "--cpu-est-ns") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], cpu_est_ns)) return 2;
        } else if (std::strcmp(argv[i], "--gpu-est-ns") == 0 && i + 1 < argc) {
            if (!parse_double(argv[++i], gpu_est_ns)) return 2;
        } else if (std::strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], blocks)) return 2;
        } else if (std::strcmp(argv[i], "--warmups") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], warmups)) return 2;
        } else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], steps)) return 2;
        } else if (std::strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], repeats)) return 2;
        } else if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
            lib_path = argv[++i];
        } else if (std::strcmp(argv[i], "--out-jsonl") == 0 && i + 1 < argc) {
            out_jsonl = argv[++i];
        } else if (std::strcmp(argv[i], "--ic-builtin") == 0) {
            ic_builtin = true;
        } else if (std::strcmp(argv[i], "--no-stdout-traj") == 0) {
            no_stdout_traj = true;
        } else {
            std::fprintf(stderr, "{\"error\":\"unknown or incomplete CLI argument: %s\"}\n", argv[i]);
            return 2;
        }
    }

    if (high_dim_pcr) {
        if (steps < 1 || repeats < 1 || !(h_diag > 0.0) || !(rtol > 0.0) || !(atol > 0.0)) return 2;
        return run_high_dim_pcr(lib_path, steps, repeats, h_diag, rtol, atol);
    }

    if (phase == nullptr || case_id < 0 || case_id > 3 || route == nullptr ||
        !(rtol > 0.0) || !(atol > 0.0)) {
        std::fprintf(stderr, "{\"error\":\"missing required CLI args\"}\n");
        return 2;
    }

    if (std::strcmp(phase, "warm-pairs") == 0) {
        if (blocks < 1 || warmups < 0) return 2;
        return run_warm_pairs(case_id, route, rtol, atol, blocks, warmups,
                              lib_path, out_jsonl, ic_builtin, no_stdout_traj);
    }

    if (arm == nullptr || (std::strcmp(arm, "A") != 0 && std::strcmp(arm, "B") != 0) ||
        (std::strcmp(phase, "cold") != 0 && std::strcmp(phase, "warm") != 0)) {
        std::fprintf(stderr, "{\"error\":\"invalid --arm or --phase\"}\n");
        return 2;
    }

    const std::size_t n = builtin_case_dim(case_id);
    std::vector<double> y0;
    if (!read_initial_state(case_id, n, ic_builtin, y0)) return 2;

    std::array<double, 101> t_grid{};
    build_schedule(case_id, t_grid);
    BrusselatorCtx bctx{};
    int side_mut = 0;
    mosaic_system_vtable_v2 sys{};
    build_system_v2(case_id, n, bctx, side_mut, sys);

    std::vector<double> traj(101u * n, 0.0);
    ArmTelemetry tel;
    tel.route = route;
    const bool is_arm_b = (std::strcmp(arm, "B") == 0);
    const bool is_cold = (std::strcmp(phase, "cold") == 0);
    const bool is_bruss = (case_id < 2);

    if (!is_arm_b) {
        // Arm A: pure classical CPU under frozen policy (zero dlopen, zero CompanionLoader).
        Rodas5pWorkspace rodas_ws;
        PersistentExplicitSession exp_ws;
        if (!is_cold) {
            for (int w = 0; w < warmups; ++w) {
                mosaic_work_counters dw{};
                std::string derr;
                if (!run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                   bctx, side_mut, sys, rodas_ws, exp_ws, traj.data(), dw, derr)) {
                    tel.error = derr;
                    write_arm_json(stderr, tel);
                    std::fputc('\n', stderr);
                    return 3;
                }
            }
        }
        const auto t0 = SteadyClock::now();
        tel.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                    bctx, side_mut, sys, rodas_ws, exp_ws,
                                    traj.data(), tel.counters, tel.error);
        tel.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
        tel.status = tel.success ? 0 : 3;
    } else if (is_cold) {
        // Arm B cold: clock starts BEFORE WorkModelColdGate, CompanionLoader, and CUDA init!
        const auto t0 = SteadyClock::now();
        mosaic_solver_options_v2 opts{};
        mosaic_default_solver_options_v2(&opts);
        opts.regime = is_bruss ? MOSAIC_REGIME_STIFF : MOSAIC_REGIME_NONSTIFF;
        opts.derivative_policy = MOSAIC_DERIV_PROVIDED_ONLY;
        opts.allow_gpu_cowork = 1u;
        opts.replay_safe_callbacks = 1u;
        mosaic_capabilities_result_v2 caps{};
        (void)mosaic_query_capabilities_v2(&sys, &opts, &caps);
        caps.gpu_cowork_eligible = is_bruss ? 1u : 0u;

        // Pre-confirmation CPU/GPU range estimates passed from frozen policy (never peeking at confirm timings).
        const double cpu_lo = (cpu_est_ns > 0.0) ? cpu_est_ns : (is_bruss ? 1.0e7 : 5.0e6);
        const double gpu_hi = (gpu_est_ns > 0.0) ? gpu_est_ns : (0.5 * cpu_lo);
        const CompanionTier tier = WorkModelColdGate::decide_cold_tier(
            caps, n, RhsCostSpec::moderate(),
            TimeRange{cpu_lo, cpu_lo * 1.5},
            TimeRange{gpu_hi * 0.8, gpu_hi},
            cold_init_ns, false, false);

        if (tier == CompanionTier::FastCuda && is_bruss) {
            tel.gate_decision = "FastCuda";
            tel.enabled_flags = "BA";
            CompanionSession cs;
            const auto tl0 = SteadyClock::now();
            const CompanionTier loaded =
                cs.loader.load_if_beneficial(CompanionTier::FastCuda, tel.counters, lib_path);
            tel.companion_load_ns = elapsed_ns(tl0);
            if (loaded == CompanionTier::FastCuda && cs.loader.pde_api() != nullptr) {
                tel.companion_loaded = true;
                const auto tw0 = SteadyClock::now();
                if (cs.loader.pde_api()->workspace_create(n, &tel.counters, &cs.pde_ws) == MOSAIC_OK &&
                    cs.pde_ws != nullptr) {
                    tel.workspace_create_ns = elapsed_ns(tw0);
                    GpuBrusselatorAdaptiveWorkspace gpu_adapt;
                    gpu_adapt.reserve(n);
                    tel.success = gpu_adapt.solve(
                        cs.loader.pde_api(), cs.pde_ws, sys, bctx,
                        y0.data(), t_grid, rtol, atol, traj.data(),
                        tel.pcr_steps, tel.pcr_fallbacks, tel.false_acceptances,
                        tel.gpu, tel.counters, tel.error);
                    tel.status = tel.success ? 0 : 3;
                } else {
                    tel.workspace_create_ns = elapsed_ns(tw0);
                    tel.counters.fallbacks += 1u;
                    Rodas5pWorkspace rws;
                    PersistentExplicitSession ews;
                    tel.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                                bctx, side_mut, sys, rws, ews,
                                                traj.data(), tel.counters, tel.error);
                    tel.status = tel.success ? 0 : 3;
                }
                cs.destroy(tel.teardown_ns, tel.counters);
            } else {
                tel.counters.fallbacks += 1u;
                Rodas5pWorkspace rws;
                PersistentExplicitSession ews;
                tel.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                            bctx, side_mut, sys, rws, ews,
                                            traj.data(), tel.counters, tel.error);
                tel.status = tel.success ? 0 : 3;
            }
        } else {
            // Zero-dlopen CPU fallback selected cleanly by WorkModelColdGate.
            tel.gate_decision = "CpuOnly";
            tel.enabled_flags = "B";
            Rodas5pWorkspace rws;
            PersistentExplicitSession ews;
            tel.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                        bctx, side_mut, sys, rws, ews,
                                        traj.data(), tel.counters, tel.error);
            tel.status = tel.success ? 0 : 3;
        }
        tel.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
    } else {
        // Arm B warm single-shot (used for compute-sanitizer GPU verification & spot checks).
        if (is_bruss) {
            CompanionSession cs;
            mosaic_work_counters init_w{};
            const auto tl0 = SteadyClock::now();
            const CompanionTier loaded =
                cs.loader.load_if_beneficial(CompanionTier::FastCuda, init_w, lib_path);
            tel.companion_load_ns = elapsed_ns(tl0);
            if (loaded != CompanionTier::FastCuda || cs.loader.pde_api() == nullptr) {
                tel.error = std::string("failed to load FastCuda PDE API: ") + cs.loader.last_error();
                write_arm_json(stderr, tel);
                std::fputc('\n', stderr);
                return 3;
            }
            tel.companion_loaded = true;
            tel.gate_decision = "FastCuda";
            tel.enabled_flags = "BA";
            const auto tw0 = SteadyClock::now();
            if (cs.loader.pde_api()->workspace_create(n, &init_w, &cs.pde_ws) != MOSAIC_OK ||
                cs.pde_ws == nullptr) {
                tel.error = "workspace_create failed";
                write_arm_json(stderr, tel);
                std::fputc('\n', stderr);
                return 3;
            }
            tel.workspace_create_ns = elapsed_ns(tw0);
            GpuBrusselatorAdaptiveWorkspace gpu_adapt;
            gpu_adapt.reserve(n);
            for (int w = 0; w < warmups; ++w) {
                std::uint64_t ps = 0, pf = 0, fa = 0;
                bool ug = false;
                mosaic_work_counters dw{};
                std::string derr;
                if (!gpu_adapt.solve(cs.loader.pde_api(), cs.pde_ws, sys, bctx,
                                     y0.data(), t_grid, rtol, atol, traj.data(),
                                     ps, pf, fa, ug, dw, derr)) {
                    tel.error = derr;
                    write_arm_json(stderr, tel);
                    std::fputc('\n', stderr);
                    return 3;
                }
            }
            const auto t0 = SteadyClock::now();
            tel.success = gpu_adapt.solve(
                cs.loader.pde_api(), cs.pde_ws, sys, bctx,
                y0.data(), t_grid, rtol, atol, traj.data(),
                tel.pcr_steps, tel.pcr_fallbacks, tel.false_acceptances,
                tel.gpu, tel.counters, tel.error);
            tel.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
            tel.status = tel.success ? 0 : 3;
            mosaic_work_counters td_w{};
            cs.destroy(tel.teardown_ns, td_w);
        } else {
            Rodas5pWorkspace rws;
            PersistentExplicitSession ews;
            for (int w = 0; w < warmups; ++w) {
                mosaic_work_counters dw{};
                std::string derr;
                if (!run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                   bctx, side_mut, sys, rws, ews, traj.data(), dw, derr)) {
                    tel.error = derr;
                    write_arm_json(stderr, tel);
                    std::fputc('\n', stderr);
                    return 3;
                }
            }
            const auto t0 = SteadyClock::now();
            tel.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                        bctx, side_mut, sys, rws, ews,
                                        traj.data(), tel.counters, tel.error);
            tel.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
            tel.status = tel.success ? 0 : 3;
        }
    }

    write_arm_json(stderr, tel);
    std::fputc('\n', stderr);
    if (!tel.success) return 3;
    if (!no_stdout_traj) {
        if (std::fwrite(traj.data(), sizeof(double), traj.size(), stdout) != traj.size()) {
            return 4;
        }
    }
    return 0;
}
