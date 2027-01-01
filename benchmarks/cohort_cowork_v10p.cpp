// M10P-N06 Zero-LibTorch / Zero-libcudart Device-Resident Cowork Qualification Harness.
// Linked ONLY to weaveode_core + ${CMAKE_DL_LIBS}.
//
// Design invariants:
//   - Tight caller-sized GPU TrajectoryDeviceWorkspace ((dim, 0, 101) for 1D RODAS5P,
//     (0, dim, 101) for 2D ERK5(4)) so cold single-IVP arms never pay a needless 512 MiB
//     cudaMallocHost penalty.
//   - Warm 180-pair cohort executes 1-H2D / 1-D2H device-resident custom CUDA kernels
//     across ALL 3 PDE families: Brusselator 1D (RODAS5P block-PCR), Gray-Scott 2D
//     (DOPRI5/TSIT5 halo), and Allen-Cahn 2D (DOPRI5/TSIT5 halo).
//   - Real-LTE CPU fallback on any GPU error exit (0 step_fixed in fallback or adaptive
//     paths, 0 hardcoded wrms=0.9, 0 false acceptances).
//
// Modes:
//   1. Single-arm cold/warm solve:
//      mosaic_cohort_cowork_v10p --arm <A|B> --phase <cold|warm> --case <0..3>
//                                --route <RODAS5P_BANDED|DOPRI5_DENSE|TSIT5_DENSE|DOPRI5|TSIT5>
//                                --rtol <rtol> --atol <atol>
//                                [--cold-init-ns <ns>] [--cpu-est-ns <ns>] [--gpu-est-ns <ns>]
//                                [--warmups <k>] [--lib <path>] [--ic-builtin] [--no-stdout-traj]
//   2. Pre-warmed alternating AB/BA pairs for one cell (15 blocks by default):
//      mosaic_cohort_cowork_v10p --phase warm-pairs --case <0..3>
//                                --route <RODAS5P_BANDED|DOPRI5_DENSE|TSIT5_DENSE|DOPRI5|TSIT5>
//                                --rtol <rtol> --atol <atol> [--blocks 15] [--warmups 3]
//                                [--lib <path>] [--out-jsonl <path>] [--ic-builtin]
//                                [--no-stdout-traj]
//   3. High-dimension crossover diagnostic (n = 512, 1024, 2048, 4096, 8192, 16384):
//      mosaic_cohort_cowork_v10p --high-dim-pcr [--lib <path>] [--steps 10] [--repeats 5]
//                                [--h 1e-3] [--rtol 1e-8] [--atol 1e-10]

#include "mosaic_ode/companion_loader.hpp"
#include "mosaic_ode/integrated_driver.hpp"
#include "mosaic_ode/poly_backbone.hpp"
#include "mosaic_ode/step_audit_jsonl.hpp"
#include "mosaic_ode/step_fingerprint.hpp"
#include "mosaic_ode/trajectory_cuda_kernels.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

using namespace mosaic_ode;

namespace {

using SteadyClock = std::chrono::steady_clock;
constexpr double kPi = 3.14159265358979323846;
constexpr std::size_t kOutputs = 101u;
constexpr std::uint64_t kMaxAttempts = 100000u;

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
    const double dx = 1.0 / static_cast<double>(N + 1u);
    const double coeff = c->alpha / (dx * dx);
    for (std::size_t i = 0; i < N; ++i) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        const double ul = (i == 0u) ? 1.0 : y[2u * (i - 1u)];
        const double ur = (i + 1u == N) ? 1.0 : y[2u * (i + 1u)];
        const double vl = (i == 0u) ? 3.0 : y[2u * (i - 1u) + 1u];
        const double vr = (i + 1u == N) ? 3.0 : y[2u * (i + 1u) + 1u];
        out[2u * i] = c->A + u * u * v - (c->B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
        out[2u * i + 1u] = c->B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
    }
    return MOSAIC_OK;
}

mosaic_status brusselator_jac_banded(
    void *raw, double, const double *y, std::size_t dim, std::size_t l, std::size_t u_bw,
    double *band) {
    const auto *c = static_cast<const BrusselatorCtx *>(raw);
    const std::size_t N = c->N;
    const double dx = 1.0 / static_cast<double>(N + 1u);
    const double coeff = c->alpha / (dx * dx);
    const std::size_t jw = l + u_bw + 1u;
    std::memset(band, 0, dim * jw * sizeof(double));
    auto set = [&](std::size_t r, std::size_t col, double val) {
        band[r * jw + (col + l - r)] = val;
    };
    for (std::size_t i = 0; i < N; ++i) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        const std::size_t ru = 2u * i;
        const std::size_t rv = 2u * i + 1u;
        set(ru, ru, 2.0 * u * v - (c->B + 1.0) - 2.0 * coeff);
        set(ru, rv, u * u);
        set(rv, ru, c->B - 2.0 * u * v);
        set(rv, rv, -u * u - 2.0 * coeff);
        if (i > 0u) {
            set(ru, ru - 2u, coeff);
            set(rv, rv - 2u, coeff);
        }
        if (i + 1u < N) {
            set(ru, ru + 2u, coeff);
            set(rv, rv + 2u, coeff);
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
                f[k] = 0.0025 * static_cast<double>(side * side) * 0.25 * lap(0) + u - u * u * u;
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
        const double x = static_cast<double>(i + 1u) / static_cast<double>(m + 1u);
        y0[2u * i] = 1.0 + std::sin(2.0 * kPi * x);
        y0[2u * i + 1u] = 3.0;
    }
}

void make_gray_scott_ic(int side, std::vector<double> &y0) {
    y0.resize(static_cast<std::size_t>(2 * side * side));
    for (int j = 0; j < side; ++j) {
        const double yy = static_cast<double>(j + 1) / static_cast<double>(side + 1) - 0.5;
        for (int i = 0; i < side; ++i) {
            const double xx = static_cast<double>(i + 1) / static_cast<double>(side + 1) - 0.5;
            const bool inside = (xx * xx + yy * yy) < (0.15 * 0.15);
            const std::size_t k = static_cast<std::size_t>(2 * (j * side + i));
            y0[k] = inside ? 0.5 : 1.0;
            y0[k + 1u] = inside ? 0.25 : 0.0;
        }
    }
}

void make_allen_cahn_ic(int side, std::vector<double> &y0) {
    y0.resize(static_cast<std::size_t>(side * side));
    const double denom = 0.05 * std::sqrt(2.0);
    for (int j = 0; j < side; ++j) {
        const double yy = -1.0 + static_cast<double>(j + 1) * 2.0 / static_cast<double>(side);
        for (int i = 0; i < side; ++i) {
            const double xx = -1.0 + static_cast<double>(i + 1) * 2.0 / static_cast<double>(side);
            y0[static_cast<std::size_t>(j * side + i)] =
                std::tanh((0.5 - std::sqrt(xx * xx + yy * yy)) / denom);
        }
    }
}

int erk_side_for(int case_id, bool is_cal) noexcept {
    return mosaic_ode::case_side_for(case_id, is_cal);
}

void build_system_v2(
    int case_id, std::size_t n, BrusselatorCtx &bctx, int &side_mut,
    mosaic_system_vtable_v2 &sys, bool is_cal = false) {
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
        side_mut = erk_side_for(case_id, is_cal);
        sys.rhs = rhs2;
    }
}

void build_schedule(int case_id, std::array<double, kOutputs> &t) {
    const double dt = (case_id == 2) ? 1.0 : 0.1;
    for (std::size_t j = 0u; j < kOutputs; ++j) {
        t[j] = static_cast<double>(j) * dt;
    }
}

[[nodiscard]] bool is_tsit5_route(const char *route) noexcept {
    return std::strcmp(route, "TSIT5_DENSE") == 0 || std::strcmp(route, "TSIT5") == 0;
}

[[nodiscard]] bool is_dense_route(const char *route) noexcept {
    return std::strcmp(route, "DOPRI5_DENSE") == 0 || std::strcmp(route, "TSIT5_DENSE") == 0;
}

[[nodiscard]] bool is_valid_route_for_case(int case_id, const char *route) noexcept {
    if (case_id < 2) {
        return std::strcmp(route, "RODAS5P_BANDED") == 0;
    }
    return std::strcmp(route, "DOPRI5_DENSE") == 0 ||
           std::strcmp(route, "TSIT5_DENSE") == 0 ||
           std::strcmp(route, "DOPRI5") == 0 ||
           std::strcmp(route, "TSIT5") == 0;
}

struct ThreadJoinGuard {
    std::thread thr;
    void join() noexcept {
        if (thr.joinable()) thr.join();
    }
    ~ThreadJoinGuard() noexcept {
        join();
    }
};

void accumulate_work_counters_delta(
    mosaic_work_counters &dst,
    const mosaic_work_counters &post,
    const mosaic_work_counters &pre) noexcept {
    dst.rhs_evals += (post.rhs_evals - pre.rhs_evals);
    dst.jvp_evals += (post.jvp_evals - pre.jvp_evals);
    dst.jacobian_evals += (post.jacobian_evals - pre.jacobian_evals);
    dst.time_deriv_evals += (post.time_deriv_evals - pre.time_deriv_evals);
    dst.fd_rhs_evals += (post.fd_rhs_evals - pre.fd_rhs_evals);
    dst.residual_evals += (post.residual_evals - pre.residual_evals);
    dst.linear_factorizations += (post.linear_factorizations - pre.linear_factorizations);
    dst.linear_solves += (post.linear_solves - pre.linear_solves);
    dst.krylov_iterations += (post.krylov_iterations - pre.krylov_iterations);
    dst.newton_iterations += (post.newton_iterations - pre.newton_iterations);
    dst.accepted_steps += (post.accepted_steps - pre.accepted_steps);
    dst.rejected_steps += (post.rejected_steps - pre.rejected_steps);
    dst.shadow_probes_discarded += (post.shadow_probes_discarded - pre.shadow_probes_discarded);
    dst.topology_evals += (post.topology_evals - pre.topology_evals);
    dst.eess_candidate_evals += (post.eess_candidate_evals - pre.eess_candidate_evals);
    dst.homotopy_step_evals += (post.homotopy_step_evals - pre.homotopy_step_evals);
    dst.cuda_kernel_launches += (post.cuda_kernel_launches - pre.cuda_kernel_launches);
    dst.libtorch_op_launches += (post.libtorch_op_launches - pre.libtorch_op_launches);
    dst.cuda_h2d_bytes += (post.cuda_h2d_bytes - pre.cuda_h2d_bytes);
    dst.cuda_d2h_bytes += (post.cuda_d2h_bytes - pre.cuda_d2h_bytes);
    dst.nvrtc_compile_ns += (post.nvrtc_compile_ns - pre.nvrtc_compile_ns);
    dst.cuda_sync_ns += (post.cuda_sync_ns - pre.cuda_sync_ns);
    dst.online_update_accepted += (post.online_update_accepted - pre.online_update_accepted);
    dst.online_update_rolled_back += (post.online_update_rolled_back - pre.online_update_rolled_back);
    dst.fallbacks += (post.fallbacks - pre.fallbacks);
    dst.hot_loop_heap_allocs += (post.hot_loop_heap_allocs - pre.hot_loop_heap_allocs);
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
    std::uint64_t h2d_count{0};
    std::uint64_t d2h_count{0};
    std::uint64_t launch_count{0};
    std::uint64_t cpu_fallback_steps{0};
    std::uint64_t cpu_fallback_rejected_steps{0};
    std::uint64_t gpu_error_fallbacks{0};
    std::uint64_t cpu_prefix_ns{0};
    std::uint64_t cpu_prefix_steps{0};
    std::uint64_t gpu_suffix_ns{0};
    std::uint64_t gpu_suffix_steps{0};
    std::uint64_t init_thread_total_ns{0};
    std::uint64_t handoff_output_idx{0};
    double handoff_t{0.0};
    double handoff_h_proposed{0.0};
    double handoff_pi_prev_err{0.0};
    double handoff_h_acc{0.0};
    std::uint32_t handoff_rejected_streak{0};
    std::uint64_t handoff_step_id_offset{0};
    bool handoff_occurred{false};
    bool natural_selection_eligible{true};
    bool is_cal_case{false};
    int test_init_delay_us{0};
    int test_cpu_step_delay_us{0};
    int test_inject_gpu_suffix_fail{0};
    std::string cold_mode{"gate"};
    std::string step_fingerprint;
    std::uint64_t fp_steps{0};
    std::uint64_t fp_overhead_ns{0};
    bool emit_step_fp{false};
    // This timing driver has no independent replay of accepted steps.
    double max_backward_error{0.0};
    int32_t fallback_triggered{0};
    int32_t fallback_reason{0};
    int32_t cooperative_launch{0};
    int32_t grid_blocks{0};
    std::string gate_decision{"CpuOnly"};
    std::string enabled_flags{"B"};
    std::string route;
    std::string kernel_family{"cpu"};
    std::string traj_sha256;
    std::string error;
    mosaic_work_counters counters{};
};

void write_arm_json(FILE *fp, const ArmTelemetry &r) {
    const auto &c = r.counters;
    const std::string fp_json =
        r.step_fingerprint.empty()
            ? std::string("null")
            : (std::string("\"") + json_escape(r.step_fingerprint) + "\"");
    std::fprintf(
        fp,
        "{"
        "\"success\":%s,"
        "\"status\":%d,"
        "\"seconds\":%.9f,"
        "\"outputs\":%zu,"
        "\"gpu\":%s,"
        "\"companion_loaded\":%s,"
        "\"gate_decision\":\"%s\","
        "\"enabled_flags\":\"%s\","
        "\"route\":\"%s\","
        "\"kernel_family\":\"%s\","
        "\"companion_load_ns\":%llu,"
        "\"workspace_create_ns\":%llu,"
        "\"teardown_ns\":%llu,"
        "\"h2d_count\":%llu,"
        "\"d2h_count\":%llu,"
        "\"launch_count\":%llu,"
        "\"cooperative_launch\":%d,"
        "\"grid_blocks\":%d,"
        "\"fallback_triggered\":%d,"
        "\"fallback_reason\":%d,"
        "\"cpu_fallback_steps\":%llu,"
        "\"cpu_fallback_rejected_steps\":%llu,"
        "\"gpu_error_fallbacks\":%llu,"
        "\"cold_mode\":\"%s\","
        "\"is_cal_case\":%s,"
        "\"handoff_occurred\":%s,"
        "\"handoff_t\":%.17g,"
        "\"handoff_output_idx\":%llu,"
        "\"handoff_h_proposed\":%.17g,"
        "\"handoff_pi_prev_err\":%.17g,"
        "\"handoff_h_acc\":%.17g,"
        "\"handoff_rejected_streak\":%u,"
        "\"handoff_step_id_offset\":%llu,"
        "\"natural_selection_eligible\":%s,"
        "\"cpu_prefix_ns\":%llu,"
        "\"cpu_prefix_steps\":%llu,"
        "\"gpu_suffix_ns\":%llu,"
        "\"gpu_suffix_steps\":%llu,"
        "\"init_thread_total_ns\":%llu,"
        "\"test_init_delay_us\":%d,"
        "\"test_cpu_step_delay_us\":%d,"
        "\"test_inject_gpu_suffix_fail\":%d,"
        "\"step_fingerprint\":%s,"
        "\"fp_steps\":%llu,"
        "\"fp_overhead_ns\":%llu,"
        "\"false_acceptances\":null,\"audited_accept_count\":0,\"audit_kind\":\"not_run\","
        "\"traj_sha256\":\"%s\","
        "\"max_backward_error\":%.17g,"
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
        kOutputs,
        r.gpu ? "true" : "false",
        r.companion_loaded ? "true" : "false",
        json_escape(r.gate_decision).c_str(),
        json_escape(r.enabled_flags).c_str(),
        json_escape(r.route).c_str(),
        json_escape(r.kernel_family).c_str(),
        static_cast<unsigned long long>(r.companion_load_ns),
        static_cast<unsigned long long>(r.workspace_create_ns),
        static_cast<unsigned long long>(r.teardown_ns),
        static_cast<unsigned long long>(r.h2d_count),
        static_cast<unsigned long long>(r.d2h_count),
        static_cast<unsigned long long>(r.launch_count),
        r.cooperative_launch,
        r.grid_blocks,
        r.fallback_triggered,
        r.fallback_reason,
        static_cast<unsigned long long>(r.cpu_fallback_steps),
        static_cast<unsigned long long>(r.cpu_fallback_rejected_steps),
        static_cast<unsigned long long>(r.gpu_error_fallbacks),
        json_escape(r.cold_mode).c_str(),
        r.is_cal_case ? "true" : "false",
        r.handoff_occurred ? "true" : "false",
        r.handoff_t,
        static_cast<unsigned long long>(r.handoff_output_idx),
        r.handoff_h_proposed,
        r.handoff_pi_prev_err,
        r.handoff_h_acc,
        static_cast<unsigned int>(r.handoff_rejected_streak),
        static_cast<unsigned long long>(r.handoff_step_id_offset),
        r.natural_selection_eligible ? "true" : "false",
        static_cast<unsigned long long>(r.cpu_prefix_ns),
        static_cast<unsigned long long>(r.cpu_prefix_steps),
        static_cast<unsigned long long>(r.gpu_suffix_ns),
        static_cast<unsigned long long>(r.gpu_suffix_steps),
        static_cast<unsigned long long>(r.init_thread_total_ns),
        r.test_init_delay_us,
        r.test_cpu_step_delay_us,
        r.test_inject_gpu_suffix_fail,
        fp_json.c_str(),
        static_cast<unsigned long long>(r.fp_steps),
        static_cast<unsigned long long>(r.fp_overhead_ns),
        json_escape(r.traj_sha256).c_str(),
        r.max_backward_error,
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

[[nodiscard]] bool all_finite(const double *data, std::size_t count) noexcept {
    for (std::size_t i = 0u; i < count; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

[[nodiscard]] bool run_cpu_solve(
    int case_id,
    std::size_t n,
    const char *route,
    double rtol,
    double atol,
    const double *y0,
    const std::array<double, kOutputs> &t,
    BrusselatorCtx &bctx,
    int &side_mut,
    const mosaic_system_vtable_v2 &sys,
    Rodas5pWorkspace &rodas_ws,
    PersistentExplicitSession &exp_ws,
    double *traj_out,
    mosaic_work_counters &counters_out,
    double &max_bwd_out,
    std::string &err_out,
    StepAuditJsonlWriter *audit_writer = nullptr,
    StepFingerprintAuditBridge *fp_bridge = nullptr) {
    std::memcpy(traj_out, y0, n * sizeof(double));
    AdaptiveStepConfig cfg{};
    cfg.rtol = rtol;
    cfg.atol = atol;
    cfg.max_attempts = kMaxAttempts;
    if (fp_bridge != nullptr) {
        fp_bridge->inner_cb = (audit_writer != nullptr && audit_writer->is_open())
                                  ? StepAuditJsonlWriter::callback
                                  : nullptr;
        fp_bridge->inner_ctx = (audit_writer != nullptr && audit_writer->is_open())
                                   ? audit_writer
                                   : nullptr;
        cfg.audit_cb = StepFingerprintAuditBridge::callback;
        cfg.audit_ctx = fp_bridge;
    } else if (audit_writer != nullptr && audit_writer->is_open()) {
        cfg.audit_cb = StepAuditJsonlWriter::callback;
        cfg.audit_ctx = audit_writer;
    }
    max_bwd_out = 0.0;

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
        for (std::size_t j = 1u; j < kOutputs; ++j) {
            SessionAdvance adv{};
            if (rodas_ws.advance_to(t[j], kMaxAttempts, {}, &adv) != MOSAIC_OK ||
                rodas_ws.checkpoint().t != t[j] ||
                adv != (j + 1u == kOutputs ? SessionAdvance::Complete : SessionAdvance::Checkpoint)) {
                err_out = "Rodas5pWorkspace::advance_to failed";
                return false;
            }
            std::memcpy(traj_out + j * n, rodas_ws.checkpoint().y, n * sizeof(double));
            max_bwd_out = std::max(max_bwd_out, rodas_ws.last_backward_error());
        }
        counters_out = rodas_ws.counters();
        return all_finite(traj_out, kOutputs * n);
    }

    if (is_dense_route(route)) {
        const auto method = is_tsit5_route(route) ? ExplicitRkMethod::Tsit5 : ExplicitRkMethod::Dopri5;
        cfg.unclipped_dense_schedule = true;
        void *ctx = (case_id < 2) ? static_cast<void *>(&bctx) : static_cast<void *>(&side_mut);
        if (exp_ws.configure(method, sys, ctx, y0, t.data(), t.size(), cfg) != MOSAIC_OK) {
            err_out = "PersistentExplicitSession::configure failed";
            return false;
        }
        std::size_t out_j = 1u;
        while (!exp_ws.is_complete()) {
            SessionAdvance adv{};
            if (exp_ws.advance_one_step(kMaxAttempts, {}, &adv) != MOSAIC_OK ||
                (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                err_out = "PersistentExplicitSession::advance_one_step failed";
                return false;
            }
            while (out_j < kOutputs && t[out_j] <= exp_ws.last_step_t1()) {
                if (exp_ws.next_output_via_dense(t[out_j], traj_out + out_j * n) != MOSAIC_OK) {
                    err_out = "PersistentExplicitSession::next_output_via_dense failed";
                    return false;
                }
                ++out_j;
            }
        }
        if (out_j != kOutputs) {
            err_out = "PersistentExplicitSession dense output incomplete";
            return false;
        }
        counters_out = exp_ws.counters();
        return all_finite(traj_out, kOutputs * n);
    }

    if (std::strcmp(route, "DOPRI5") == 0 || std::strcmp(route, "TSIT5") == 0) {
        const auto method = is_tsit5_route(route) ? ExplicitRkMethod::Tsit5 : ExplicitRkMethod::Dopri5;
        void *ctx = (case_id < 2) ? static_cast<void *>(&bctx) : static_cast<void *>(&side_mut);
        if (exp_ws.configure(method, sys, ctx, y0, t.data(), t.size(), cfg) != MOSAIC_OK) {
            err_out = "PersistentExplicitSession::configure failed";
            return false;
        }
        for (std::size_t j = 1u; j < kOutputs; ++j) {
            SessionAdvance adv{};
            if (exp_ws.advance_to(t[j], kMaxAttempts, {}, &adv) != MOSAIC_OK ||
                exp_ws.checkpoint().t != t[j] ||
                adv != (j + 1u == kOutputs ? SessionAdvance::Complete : SessionAdvance::Checkpoint)) {
                err_out = "PersistentExplicitSession::advance_to failed";
                return false;
            }
            std::memcpy(traj_out + j * n, exp_ws.checkpoint().y, n * sizeof(double));
        }
        counters_out = exp_ws.counters();
        return all_finite(traj_out, kOutputs * n);
    }

    err_out = "unknown route";
    return false;
}

[[nodiscard]] mosaic_traj_rodas5p_config make_rodas_traj_cfg(
    std::size_t n, std::size_t n_outputs, double rtol, double atol) noexcept {
    mosaic_traj_rodas5p_config c{};
    c.dim = n;
    c.n_outputs = n_outputs;
    c.alpha = 0.02;
    c.A = 1.0;
    c.B = 3.0;
    c.rtol = rtol;
    c.atol = atol;
    c.initial_step = 0.0;
    c.min_step = 1.0e-15;
    c.max_step = 1.0e30;
    c.safety = 0.9;
    c.min_factor = 0.2;
    c.max_factor = 5.0;
    c.reject_max_factor = 0.5;
    c.max_attempts = kMaxAttempts;
    c.flags = MOSAIC_TRAJ_FLAG_NONE;
    c.controller_kind = MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED;
    return c;
}

[[nodiscard]] mosaic_traj_erk2d_config make_erk_traj_cfg(
    int model_id, int method_id, int side, std::size_t dim,
    std::size_t n_outputs, double rtol, double atol) noexcept {
    mosaic_traj_erk2d_config c{};
    c.model_id = model_id;
    c.method_id = method_id;
    c.side = side;
    c.controller_kind = MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED;
    c.dim = dim;
    c.n_outputs = n_outputs;
    c.rtol = rtol;
    c.atol = atol;
    c.initial_step = 0.0;
    c.min_step = 1.0e-15;
    c.max_step = 1.0e30;
    c.safety = 0.9;
    c.min_factor = 0.2;
    c.max_factor = 5.0;
    c.reject_max_factor = 0.5;
    c.max_attempts = kMaxAttempts;
    c.flags = MOSAIC_TRAJ_FLAG_NONE;
    return c;
}

// Device-resident 1-H2D/1-D2H trajectory solve across all 3 PDE families with
// strict real-LTE CPU fallback on any GPU error exit (zero step_fixed, zero wrms=0.9).
[[nodiscard]] bool run_gpu_traj_solve(
    const mosaic_fast_cuda_traj_api_v1 *tapi,
    void *traj_ws,
    int case_id,
    std::size_t n,
    const char *route,
    double rtol,
    double atol,
    const double *y0,
    const std::array<double, kOutputs> &t_grid,
    BrusselatorCtx &bctx,
    int &side_mut,
    const mosaic_system_vtable_v2 &sys,
    Rodas5pWorkspace &rodas_fb_ws,
    PersistentExplicitSession &exp_fb_ws,
    double *traj_out,
    ArmTelemetry &tel,
    StepAuditJsonlWriter *audit_writer = nullptr,
    bool is_cal = false) {
    mosaic_traj_stats st{};
    mosaic_work_counters wc{};
    mosaic_status rc = MOSAIC_INTERNAL_ERROR;
    const bool want_audit = (audit_writer != nullptr && audit_writer->is_open());
    const bool want_fp = tel.emit_step_fp && (tapi->get_step_fingerprint_host != nullptr);

    if (case_id < 2) {
        tel.kernel_family = "brusselator_1d_rodas5p_pcr";
        auto cfg = make_rodas_traj_cfg(n, kOutputs, rtol, atol);
        cfg.flags = MOSAIC_TRAJ_FLAG_CLIP_OUTPUTS |
                    (want_audit ? MOSAIC_TRAJ_FLAG_AUDIT_STEPS : 0u) |
                    (want_fp ? MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS : 0u);
        rc = tapi->rodas5p_brusselator_trajectory_host(
            traj_ws, &cfg, y0, t_grid.data(), traj_out, &st, &wc);
        if (want_fp) tel.fp_overhead_ns = 0u;
    } else {
        const int model_id = (case_id == 2)
                                 ? MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D
                                 : MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D;
        const int method_id = is_tsit5_route(route)
                                  ? MOSAIC_TRAJ_METHOD_TSIT5
                                  : MOSAIC_TRAJ_METHOD_DOPRI5;
        const int side = erk_side_for(case_id, is_cal);
        tel.kernel_family = (case_id == 2)
                                ? (method_id == MOSAIC_TRAJ_METHOD_TSIT5
                                       ? "gray_scott_2d_tsit5_halo"
                                       : "gray_scott_2d_dopri5_halo")
                                : (method_id == MOSAIC_TRAJ_METHOD_TSIT5
                                       ? "allen_cahn_2d_tsit5_halo"
                                       : "allen_cahn_2d_dopri5_halo");
        auto cfg = make_erk_traj_cfg(model_id, method_id, side, n, kOutputs, rtol, atol);
        if (want_audit) cfg.flags |= MOSAIC_TRAJ_FLAG_AUDIT_STEPS;
        if (want_fp) cfg.flags |= MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS;
        rc = tapi->erk2d_trajectory_host(
            traj_ws, &cfg, y0, t_grid.data(), traj_out, &st, &wc);
    }

    tel.h2d_count = st.h2d_count;
    tel.d2h_count = st.d2h_count;
    tel.launch_count = st.launch_count;
    tel.cooperative_launch = st.cooperative_launch;
    tel.grid_blocks = st.grid_blocks;
    tel.fallback_triggered = st.fallback_triggered;
    tel.fallback_reason = st.fallback_reason;
    tel.cpu_fallback_steps = st.cpu_fallback_steps;
    tel.cpu_fallback_rejected_steps = st.cpu_fallback_rejected_steps;
    tel.max_backward_error = st.max_backward_error;
    tel.counters = wc;

    const bool traj_ok =
        (rc == MOSAIC_OK) &&
        (st.status == MOSAIC_OK) &&
        (st.next_output_idx == kOutputs) &&
        (case_id >= 2 || (std::isfinite(st.max_backward_error) && st.max_backward_error <= 1.0e-11)) &&
        all_finite(traj_out, kOutputs * n);

    if (traj_ok) {
        tel.gpu = true;
        tel.status = 0;
        if (want_fp) {
            char hex65[65]{};
            uint64_t fp_steps = 0u;
            if (tapi->get_step_fingerprint_host(traj_ws, hex65, &fp_steps) == MOSAIC_OK &&
                fp_steps == st.accepted_steps) {
                tel.step_fingerprint.assign(hex65, 64u);
                tel.fp_steps = fp_steps;
            } else {
                tel.error = "GPU step fingerprint retrieval failed or step count mismatch";
                tel.status = 3;
                return false;
            }
        }
        if (want_audit) {
            if (tapi->copy_audit_steps_host == nullptr) {
                tel.error = "GPU companion lacks copy_audit_steps_host";
                tel.status = 3;
                return false;
            }
            if (st.accepted_steps == 0u) {
                tel.error = "GPU audit requested but accepted_steps == 0";
                tel.status = 3;
                return false;
            }
            std::vector<mosaic_traj_step_meta> metas(static_cast<std::size_t>(st.accepted_steps));
            std::vector<double> ay0(static_cast<std::size_t>(st.accepted_steps) * n);
            std::vector<double> ay1(static_cast<std::size_t>(st.accepted_steps) * n);
            uint64_t total_st = 0u, copied_st = 0u;
            std::size_t adim = 0u;
            const mosaic_status cst = tapi->copy_audit_steps_host(
                traj_ws, &total_st, &copied_st, &adim,
                metas.data(), ay0.data(), ay1.data(), st.accepted_steps);
            if (cst != MOSAIC_OK || adim != n || total_st != st.accepted_steps ||
                copied_st != st.accepted_steps) {
                tel.error = "GPU audit step capture truncated or failed";
                tel.status = 3;
                return false;
            }
            const char *mname = (case_id < 2) ? "RODAS5P" : (is_tsit5_route(route) ? "TSIT5" : "DOPRI5");
            for (uint64_t si = 0u; si < copied_st; ++si) {
                const auto &m = metas[static_cast<std::size_t>(si)];
                audit_writer->write_minimal_step(
                    mname, m.step_id, n, m.t0, m.t1, m.h, rtol, atol, m.wrms, m.bwd,
                    ay0.data() + static_cast<std::size_t>(si) * n,
                    ay1.data() + static_cast<std::size_t>(si) * n);
            }
        }
        return true;
    }

    // Real-LTE CPU fallback on any GPU kernel error exit (0 step_fixed, 0 hardcoded wrms=0.9).
    tel.gpu_error_fallbacks += 1u;
    tel.fallback_triggered = 1;
    tel.gpu = false;
    mosaic_work_counters fb_wc{};
    double fb_bwd = 0.0;
    std::string fb_err;
    StepFingerprintAuditBridge fb_fp{};
    if (want_fp) fb_fp.reset(true);
    const bool fb_ok = run_cpu_solve(
        case_id, n, route, rtol, atol, y0, t_grid,
        bctx, side_mut, sys, rodas_fb_ws, exp_fb_ws,
        traj_out, fb_wc, fb_bwd, fb_err, audit_writer, want_fp ? &fb_fp : nullptr);
    if (want_fp && fb_ok && fb_fp.chain.is_valid()) {
        tel.step_fingerprint = fb_fp.chain.hex_string();
        tel.fp_steps = fb_fp.chain.step_count();
        tel.fp_overhead_ns = fb_fp.overhead_ns;
    }
    mosaic_work_counters_accumulate(&tel.counters, &fb_wc);
    tel.counters.fallbacks += 1u;
    tel.cpu_fallback_steps += fb_wc.accepted_steps;
    tel.cpu_fallback_rejected_steps += fb_wc.rejected_steps;
    tel.max_backward_error = std::max(tel.max_backward_error, fb_bwd);
    if (!fb_ok) {
        tel.error = fb_err.empty() ? "real-LTE CPU fallback failed" : fb_err;
        tel.status = 3;
        return false;
    }
    tel.status = 0;
    return true;
}

struct CompanionSession {
    CompanionLoader loader;
    void *pde_ws{nullptr};
    void *traj_ws{nullptr};

    void destroy_workspaces(std::uint64_t &teardown_ns, mosaic_work_counters &work) noexcept {
        const auto t0 = SteadyClock::now();
        if (traj_ws != nullptr && loader.traj_api() != nullptr) {
            loader.traj_api()->workspace_destroy(traj_ws, &work);
            traj_ws = nullptr;
        }
        if (pde_ws != nullptr && loader.pde_api() != nullptr) {
            loader.pde_api()->workspace_destroy(pde_ws, &work);
            pde_ws = nullptr;
        }
        teardown_ns += elapsed_ns(t0);
    }

    void destroy(std::uint64_t &teardown_ns, mosaic_work_counters &work) noexcept {
        destroy_workspaces(teardown_ns, work);
        const auto t0 = SteadyClock::now();
        loader.unload();
        teardown_ns += elapsed_ns(t0);
    }

    ~CompanionSession() noexcept {
        std::uint64_t dummy_ns = 0u;
        mosaic_work_counters dummy_w{};
        destroy(dummy_ns, dummy_w);
    }
};

[[nodiscard]] bool read_initial_state(
    int case_id, std::size_t n, bool ic_builtin, std::vector<double> &y0) {
    if (ic_builtin || isatty(fileno(stdin))) {
        return make_builtin_initial_state(case_id, y0);
    }
    y0.assign(n, 0.0);
    const std::size_t got = std::fread(y0.data(), sizeof(double), n, stdin);
    if (got == n) return true;
    if (got == 0u) return make_builtin_initial_state(case_id, y0);
    return false;
}

[[nodiscard]] double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

[[nodiscard]] double max_abs_diff(
    const double *a, const double *b, std::size_t count) noexcept {
    double m = 0.0;
    for (std::size_t k = 0u; k < count; ++k) {
        if (!std::isfinite(a[k]) || !std::isfinite(b[k])) {
            return std::numeric_limits<double>::infinity();
        }
        m = std::max(m, std::abs(a[k] - b[k]));
    }
    return m;
}

int run_high_dim_crossover(
    const char *lib_path, int steps, int repeats, double h, double rtol, double atol) {
    const std::array<std::size_t, 6> dims{512u, 1024u, 2048u, 4096u, 8192u, 16384u};
    CompanionSession cs;
    mosaic_work_counters init_work{};
    const auto tl0 = SteadyClock::now();
    const CompanionTier tier = cs.loader.load_if_beneficial(CompanionTier::FastCuda, init_work, lib_path);
    const std::uint64_t load_ns = elapsed_ns(tl0);
    if (tier != CompanionTier::FastCuda || cs.loader.pde_api() == nullptr || cs.loader.traj_api() == nullptr) {
        std::fprintf(stderr, "{\"error\":\"failed to load FastCuda PDE/TRAJ API: %s\"}\n",
                     json_escape(cs.loader.last_error()).c_str());
        return 3;
    }

    const auto tw0 = SteadyClock::now();
    if (cs.loader.pde_api()->workspace_create(16384u, &init_work, &cs.pde_ws) != MOSAIC_OK ||
        cs.pde_ws == nullptr) {
        std::fprintf(stderr, "{\"error\":\"pde workspace_create(16384) failed\"}\n");
        return 3;
    }
    const std::uint64_t pde_create_ns = elapsed_ns(tw0);

    std::printf(
        "{"
        "\"diagnostic_only\":true,"
        "\"model\":\"brusselator_1d_and_erk2d_halo\","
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
        static_cast<unsigned long long>(pde_create_ns),
        static_cast<unsigned long long>(init_work.cuda_sync_ns));

    const mosaic_brusselator_params bparams{0.02, 1.0, 3.0};
    for (std::size_t di = 0u; di < dims.size(); ++di) {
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

        // Fixed-step diagnostic ONLY (never used in fallback or adaptive trajectories).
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
        const double single_max_diff = max_abs_diff(y_gpu.data(), y_cpu.data(), n);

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
        const double multi_max_diff = max_abs_diff(y_gpu.data(), y_cpu.data(), n);

        const double cpu1_med = median_of(cpu_1step_us);
        const double gpu1_med = median_of(gpu_1step_us);
        const double gpu1_sync_med = median_of(gpu_1step_sync_us);
        const double cpum_med = median_of(cpu_ms_us);
        const double gpum_med = median_of(gpu_ms_us);

        if (di > 0u) std::printf(",");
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
    std::printf("],");

    std::uint64_t td_ns = 0u;
    mosaic_work_counters td_w{};
    cs.destroy_workspaces(td_ns, td_w);

    // Part B: 101-point device-resident adaptive Brusselator 1D RODAS5P PCR trajectory (n=512..16384).
    const int traj_repeats = std::min(repeats, 3);
    mosaic_work_counters tr_init_w{};
    const auto tr_t0 = SteadyClock::now();
    if (cs.loader.traj_api()->workspace_create(16384u, 0u, kOutputs, &tr_init_w, &cs.traj_ws) != MOSAIC_OK ||
        cs.traj_ws == nullptr) {
        std::fprintf(stderr, "{\"error\":\"traj workspace_create(16384,0,101) failed\"}\n");
        return 3;
    }
    const std::uint64_t traj_bruss_create_ns = elapsed_ns(tr_t0);
    std::printf("\"traj_bruss_create_ns\":%llu,\"brusselator_1d_trajectory\":[",
                static_cast<unsigned long long>(traj_bruss_create_ns));
    std::array<double, kOutputs> t_bruss{};
    for (std::size_t j = 0u; j < kOutputs; ++j) t_bruss[j] = 0.1 * static_cast<double>(j);

    for (std::size_t di = 0u; di < dims.size(); ++di) {
        const std::size_t n = dims[di];
        std::vector<double> y0, traj_cpu(kOutputs * n), traj_gpu(kOutputs * n);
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

        AdaptiveStepConfig ccfg{};
        ccfg.rtol = rtol;
        ccfg.atol = atol;
        ccfg.max_attempts = kMaxAttempts;
        ccfg.unclipped_dense_schedule = true;
        Rodas5pWorkspace cws;
        const auto gcfg = make_rodas_traj_cfg(n, kOutputs, rtol, atol);

        auto run_cpu_rodas_dense = [&]() -> bool {
            std::memcpy(traj_cpu.data(), y0.data(), n * sizeof(double));
            if (cws.configure_schedule(Rodas5pBackend::Banded, sys, &bctx,
                                       MOSAIC_DERIV_PROVIDED_ONLY, y0.data(),
                                       t_bruss.data(), kOutputs, ccfg) != MOSAIC_OK) {
                return false;
            }
            std::size_t out_j = 1u;
            while (!cws.is_complete()) {
                SessionAdvance adv{};
                if (cws.advance_one_step(kMaxAttempts, {}, &adv) != MOSAIC_OK) return false;
                while (out_j < kOutputs && t_bruss[out_j] <= cws.last_step_t1()) {
                    if (cws.next_output_via_dense(t_bruss[out_j], traj_cpu.data() + out_j * n) != MOSAIC_OK) {
                        return false;
                    }
                    ++out_j;
                }
            }
            return out_j == kOutputs;
        };

        mosaic_traj_stats last_st{};
        mosaic_work_counters last_wc{};
        if (!run_cpu_rodas_dense()) return 4;
        if (cs.loader.traj_api()->rodas5p_brusselator_trajectory_host(
                cs.traj_ws, &gcfg, y0.data(), t_bruss.data(), traj_gpu.data(), &last_st, &last_wc) != MOSAIC_OK) {
            return 4;
        }
        std::vector<double> cms(static_cast<std::size_t>(traj_repeats));
        std::vector<double> gms(static_cast<std::size_t>(traj_repeats));
        for (int r = 0; r < traj_repeats; ++r) {
            const auto c0 = SteadyClock::now();
            if (!run_cpu_rodas_dense()) return 4;
            cms[r] = static_cast<double>(elapsed_ns(c0)) * 1e-6;
            last_wc = {};
            const auto g0 = SteadyClock::now();
            if (cs.loader.traj_api()->rodas5p_brusselator_trajectory_host(
                    cs.traj_ws, &gcfg, y0.data(), t_bruss.data(), traj_gpu.data(), &last_st, &last_wc) != MOSAIC_OK) {
                return 4;
            }
            gms[r] = static_cast<double>(elapsed_ns(g0)) * 1e-6;
        }
        const double c_med = median_of(cms);
        const double g_med = median_of(gms);
        const double diff = max_abs_diff(traj_gpu.data(), traj_cpu.data(), kOutputs * n);
        if (di > 0u) std::printf(",");
        std::printf(
            "{\"n\":%zu,\"cpu_traj_median_ms\":%.3f,\"gpu_traj_median_ms\":%.3f,"
            "\"speedup_traj\":%.6f,\"max_abs_diff\":%.6e,\"bwd_max\":%.6e,"
            "\"h2d_count\":%llu,\"d2h_count\":%llu,\"launch_count\":%llu,"
            "\"cooperative_launch\":%d,\"grid_blocks\":%d,\"fallback_triggered\":%d,"
            "\"accepted_steps\":%llu,\"rejected_steps\":%llu,\"pointer_stable\":%s}",
            n, c_med, g_med, c_med / std::max(1e-9, g_med), diff, last_st.max_backward_error,
            static_cast<unsigned long long>(last_st.h2d_count),
            static_cast<unsigned long long>(last_st.d2h_count),
            static_cast<unsigned long long>(last_st.launch_count),
            last_st.cooperative_launch, last_st.grid_blocks, last_st.fallback_triggered,
            static_cast<unsigned long long>(last_st.accepted_steps),
            static_cast<unsigned long long>(last_st.rejected_steps),
            cs.loader.traj_api()->workspace_is_pointer_stable(cs.traj_ws) ? "true" : "false");
    }
    std::printf("],");
    cs.destroy_workspaces(td_ns, td_w);

    // Part C: 101-point device-resident 2D halo ERK5(4) trajectories covering n=512..16384.
    struct ErkSpec {
        int model_id;
        const char *model_name;
        int side;
        std::size_t dim;
        double dt;
        int method_id;
        const char *method_name;
    };
    const std::array<ErkSpec, 12> erk_specs{{
        {MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D, "gray_scott_2d", 16, 512u, 1.0, MOSAIC_TRAJ_METHOD_DOPRI5, "DOPRI5"},
        {MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D, "gray_scott_2d", 16, 512u, 1.0, MOSAIC_TRAJ_METHOD_TSIT5, "TSIT5"},
        {MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D, "allen_cahn_2d", 32, 1024u, 0.1, MOSAIC_TRAJ_METHOD_DOPRI5, "DOPRI5"},
        {MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D, "allen_cahn_2d", 32, 1024u, 0.1, MOSAIC_TRAJ_METHOD_TSIT5, "TSIT5"},
        {MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D, "gray_scott_2d", 32, 2048u, 1.0, MOSAIC_TRAJ_METHOD_DOPRI5, "DOPRI5"},
        {MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D, "gray_scott_2d", 32, 2048u, 1.0, MOSAIC_TRAJ_METHOD_TSIT5, "TSIT5"},
        {MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D, "allen_cahn_2d", 64, 4096u, 0.1, MOSAIC_TRAJ_METHOD_DOPRI5, "DOPRI5"},
        {MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D, "allen_cahn_2d", 64, 4096u, 0.1, MOSAIC_TRAJ_METHOD_TSIT5, "TSIT5"},
        {MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D, "gray_scott_2d", 64, 8192u, 1.0, MOSAIC_TRAJ_METHOD_DOPRI5, "DOPRI5"},
        {MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D, "gray_scott_2d", 64, 8192u, 1.0, MOSAIC_TRAJ_METHOD_TSIT5, "TSIT5"},
        {MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D, "allen_cahn_2d", 128, 16384u, 0.1, MOSAIC_TRAJ_METHOD_DOPRI5, "DOPRI5"},
        {MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D, "allen_cahn_2d", 128, 16384u, 0.1, MOSAIC_TRAJ_METHOD_TSIT5, "TSIT5"},
    }};
    mosaic_work_counters erk_init_w{};
    const auto erk_t0 = SteadyClock::now();
    if (cs.loader.traj_api()->workspace_create(0u, 16384u, kOutputs, &erk_init_w, &cs.traj_ws) != MOSAIC_OK ||
        cs.traj_ws == nullptr) {
        std::fprintf(stderr, "{\"error\":\"traj workspace_create(0,16384,101) failed\"}\n");
        return 3;
    }
    const std::uint64_t traj_erk_create_ns = elapsed_ns(erk_t0);
    std::printf("\"traj_erk_create_ns\":%llu,\"erk2d_halo_trajectory\":[",
                static_cast<unsigned long long>(traj_erk_create_ns));

    for (std::size_t si = 0u; si < erk_specs.size(); ++si) {
        const auto &sp = erk_specs[si];
        std::vector<double> y0, traj_cpu(kOutputs * sp.dim), traj_gpu(kOutputs * sp.dim);
        if (sp.model_id == MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D) {
            make_gray_scott_ic(sp.side, y0);
        } else {
            make_allen_cahn_ic(sp.side, y0);
        }
        std::array<double, kOutputs> t_erk{};
        for (std::size_t j = 0u; j < kOutputs; ++j) t_erk[j] = sp.dt * static_cast<double>(j);
        int side_mut = sp.side;
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = sp.dim;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1u;
        sys.rhs = rhs2;
        PersistentExplicitSession ews;
        Rodas5pWorkspace unused_rws;
        BrusselatorCtx unused_bctx{};
        const char *rname = (sp.method_id == MOSAIC_TRAJ_METHOD_TSIT5) ? "TSIT5_DENSE" : "DOPRI5_DENSE";
        const int dummy_case = (sp.model_id == MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D) ? 2 : 3;
        const auto gcfg = make_erk_traj_cfg(sp.model_id, sp.method_id, sp.side, sp.dim, kOutputs, rtol, atol);

        mosaic_work_counters cwc{};
        double cbwd = 0.0;
        std::string cerr;
        if (!run_cpu_solve(dummy_case, sp.dim, rname, rtol, atol, y0.data(), t_erk,
                           unused_bctx, side_mut, sys, unused_rws, ews, traj_cpu.data(), cwc, cbwd, cerr)) {
            return 4;
        }
        mosaic_traj_stats last_st{};
        mosaic_work_counters last_wc{};
        if (cs.loader.traj_api()->erk2d_trajectory_host(
                cs.traj_ws, &gcfg, y0.data(), t_erk.data(), traj_gpu.data(), &last_st, &last_wc) != MOSAIC_OK) {
            return 4;
        }
        std::vector<double> cms(static_cast<std::size_t>(traj_repeats));
        std::vector<double> gms(static_cast<std::size_t>(traj_repeats));
        for (int r = 0; r < traj_repeats; ++r) {
            const auto c0 = SteadyClock::now();
            if (!run_cpu_solve(dummy_case, sp.dim, rname, rtol, atol, y0.data(), t_erk,
                               unused_bctx, side_mut, sys, unused_rws, ews, traj_cpu.data(), cwc, cbwd, cerr)) {
                return 4;
            }
            cms[r] = static_cast<double>(elapsed_ns(c0)) * 1e-6;
            last_wc = {};
            const auto g0 = SteadyClock::now();
            if (cs.loader.traj_api()->erk2d_trajectory_host(
                    cs.traj_ws, &gcfg, y0.data(), t_erk.data(), traj_gpu.data(), &last_st, &last_wc) != MOSAIC_OK) {
                return 4;
            }
            gms[r] = static_cast<double>(elapsed_ns(g0)) * 1e-6;
        }
        const double c_med = median_of(cms);
        const double g_med = median_of(gms);
        const double diff = max_abs_diff(traj_gpu.data(), traj_cpu.data(), kOutputs * sp.dim);
        if (si > 0u) std::printf(",");
        std::printf(
            "{\"model\":\"%s\",\"method\":\"%s\",\"side\":%d,\"n\":%zu,"
            "\"cpu_traj_median_ms\":%.3f,\"gpu_traj_median_ms\":%.3f,\"speedup_traj\":%.6f,"
            "\"max_abs_diff\":%.6e,\"h2d_count\":%llu,\"d2h_count\":%llu,\"launch_count\":%llu,"
            "\"cooperative_launch\":%d,\"grid_blocks\":%d,\"fallback_triggered\":%d,"
            "\"accepted_steps\":%llu,\"rejected_steps\":%llu,\"pointer_stable\":%s}",
            sp.model_name, sp.method_name, sp.side, sp.dim,
            c_med, g_med, c_med / std::max(1e-9, g_med), diff,
            static_cast<unsigned long long>(last_st.h2d_count),
            static_cast<unsigned long long>(last_st.d2h_count),
            static_cast<unsigned long long>(last_st.launch_count),
            last_st.cooperative_launch, last_st.grid_blocks, last_st.fallback_triggered,
            static_cast<unsigned long long>(last_st.accepted_steps),
            static_cast<unsigned long long>(last_st.rejected_steps),
            cs.loader.traj_api()->workspace_is_pointer_stable(cs.traj_ws) ? "true" : "false");
    }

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

    std::array<double, kOutputs> t_grid{};
    build_schedule(case_id, t_grid);
    BrusselatorCtx bctx{};
    int side_mut = 0;
    mosaic_system_vtable_v2 sys{};
    build_system_v2(case_id, n, bctx, side_mut, sys);

    std::vector<double> traj_a(kOutputs * n), traj_b(kOutputs * n);
    Rodas5pWorkspace rodas_ws;
    PersistentExplicitSession exp_ws;
    CompanionSession cs;
    const bool is_bruss = (case_id < 2);

    // Load FastCuda companion and create tight caller-sized TrajectoryDeviceWorkspace for ALL 3 PDE families!
    mosaic_work_counters init_w{};
    const auto tl0 = SteadyClock::now();
    const CompanionTier tier = cs.loader.load_if_beneficial(CompanionTier::FastCuda, init_w, lib_path);
    const std::uint64_t init_load_ns = elapsed_ns(tl0);
    if (tier != CompanionTier::FastCuda || cs.loader.traj_api() == nullptr) {
        std::fprintf(stderr, "{\"error\":\"failed to load FastCuda TRAJ API for warm-pairs: %s\"}\n",
                     json_escape(cs.loader.last_error()).c_str());
        return 3;
    }
    const auto tw0 = SteadyClock::now();
    const std::size_t max_r = is_bruss ? n : 0u;
    const std::size_t max_e = is_bruss ? 0u : n;
    if (cs.loader.traj_api()->workspace_create(max_r, max_e, kOutputs, &init_w, &cs.traj_ws) != MOSAIC_OK ||
        cs.traj_ws == nullptr) {
        std::fprintf(stderr, "{\"error\":\"traj workspace_create(%zu,%zu,%zu) failed\"}\n",
                     max_r, max_e, kOutputs);
        return 3;
    }
    const std::uint64_t init_create_ns = elapsed_ns(tw0);

    // Untimed warmups (both arms, reusing device workspace and resetting IVP state).
    for (int w = 0; w < warmups; ++w) {
        mosaic_work_counters cw{};
        double cbwd = 0.0;
        std::string err;
        if (!run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                           bctx, side_mut, sys, rodas_ws, exp_ws, traj_a.data(), cw, cbwd, err)) {
            std::fprintf(stderr, "{\"error\":\"warmup A failed: %s\"}\n", json_escape(err).c_str());
            return 3;
        }
        ArmTelemetry dummy;
        dummy.route = route;
        if (!run_gpu_traj_solve(cs.loader.traj_api(), cs.traj_ws, case_id, n, route,
                                rtol, atol, y0.data(), t_grid, bctx, side_mut, sys,
                                rodas_ws, exp_ws, traj_b.data(), dummy)) {
            std::fprintf(stderr, "{\"error\":\"warmup B failed: %s\"}\n", json_escape(dummy.error).c_str());
            return 3;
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
        r.kernel_family = "cpu";
        const auto t0 = SteadyClock::now();
        r.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                  bctx, side_mut, sys, rodas_ws, exp_ws,
                                  traj_a.data(), r.counters, r.max_backward_error, r.error);
        r.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
        r.status = r.success ? 0 : 3;
        if (r.success) {
            r.traj_sha256 = detail_sha256::compute_traj_sha256(
                n, kOutputs, r.counters.accepted_steps, traj_a.data());
        }
        return r;
    };

    auto exec_arm_b = [&]() -> ArmTelemetry {
        ArmTelemetry r;
        r.route = route;
        r.companion_loaded = true;
        r.gate_decision = "FastCudaDeviceResident";
        r.enabled_flags = "BA";
        const auto t0 = SteadyClock::now();
        r.success = run_gpu_traj_solve(
            cs.loader.traj_api(), cs.traj_ws, case_id, n, route,
            rtol, atol, y0.data(), t_grid, bctx, side_mut, sys,
            rodas_ws, exp_ws, traj_b.data(), r);
        r.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
        if (r.success) {
            r.traj_sha256 = detail_sha256::compute_traj_sha256(
                n, kOutputs, r.counters.accepted_steps, traj_b.data());
        }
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
        std::fprintf(
            jfp,
            "{\"block\":%d,\"order\":\"%s\",\"case_id\":%d,\"dim\":%zu,"
            "\"warmups\":%d,\"init_companion_load_ns\":%llu,\"init_workspace_create_ns\":%llu,"
            "\"workspace_pointer_stable\":%s,\"A\":",
            i, order, case_id, n, warmups,
            static_cast<unsigned long long>(init_load_ns),
            static_cast<unsigned long long>(init_create_ns),
            cs.loader.traj_api()->workspace_is_pointer_stable(cs.traj_ws) ? "true" : "false");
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
    std::uint64_t td_ns = 0u;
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
    const char *audit_ledger = nullptr;
    int case_id = -1;
    bool is_cal_case = false;
    bool saw_case = false;
    bool saw_cal_case = false;
    bool probe_budget = false;
    bool supplied_init = false;
    bool saw_cold_mode = false;
    const char *cold_mode = "gate";
    int test_init_delay_us = 0;
    int test_cpu_step_delay_us = 0;
    int test_inject_gpu_suffix_fail = 0;
    bool saw_test_delay_or_fault = false;
    int blocks = 15;
    int warmups = 3;
    int steps = 10;
    int repeats = 5;
    double rtol = 1e-8;
    double atol = 1e-10;
    double h_diag = 1e-3;
    double cold_init_ns = 221303110.0;
    double cpu_est_ns = 0.0;
    double gpu_est_ns = 0.0;
    bool ic_builtin = false;
    bool no_stdout_traj = false;
    int emit_step_fp = 1;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--high-dim-pcr") == 0) {
            high_dim_pcr = true;
        } else if (std::strcmp(argv[i], "--arm") == 0 && i + 1 < argc) {
            arm = argv[++i];
        } else if (std::strcmp(argv[i], "--phase") == 0 && i + 1 < argc) {
            phase = argv[++i];
        } else if (std::strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], case_id)) return 2;
            saw_case = true;
        } else if (std::strcmp(argv[i], "--cal-case") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], case_id)) return 2;
            is_cal_case = true;
            saw_cal_case = true;
        } else if (std::strcmp(argv[i], "--cold-mode") == 0 && i + 1 < argc) {
            cold_mode = argv[++i];
            saw_cold_mode = true;
        } else if (std::strcmp(argv[i], "--test-init-delay-us") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], test_init_delay_us)) return 2;
            saw_test_delay_or_fault = true;
        } else if (std::strcmp(argv[i], "--test-cpu-step-delay-us") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], test_cpu_step_delay_us)) return 2;
            saw_test_delay_or_fault = true;
        } else if (std::strcmp(argv[i], "--test-inject-gpu-suffix-fail") == 0) {
            test_inject_gpu_suffix_fail = 1;
            saw_test_delay_or_fault = true;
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
            supplied_init = true;
        } else if (std::strcmp(argv[i], "--probe-prefix-budget") == 0) {
            probe_budget = true;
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
        } else if (std::strcmp(argv[i], "--audit-ledger") == 0 && i + 1 < argc) {
            audit_ledger = argv[++i];
        } else if (std::strcmp(argv[i], "--ic-builtin") == 0) {
            ic_builtin = true;
        } else if (std::strcmp(argv[i], "--no-stdout-traj") == 0) {
            no_stdout_traj = true;
        } else if (std::strcmp(argv[i], "--emit-step-fp") == 0 && i + 1 < argc) {
            if (!parse_int(argv[++i], emit_step_fp) || (emit_step_fp != 0 && emit_step_fp != 1)) return 2;
        } else {
            std::fprintf(stderr, "{\"error\":\"unknown or incomplete CLI argument: %s\"}\n", argv[i]);
            return 2;
        }
    }

    // Synthetic budget injection is restricted to stiff calibration. It
    // cannot enter a confirmation arm or be mistaken for a policy decision.
    constexpr std::uint64_t max_ns = 1ull << 50;
    const auto ns_ok = [](double v) {
        return v > 0.0 && v <= static_cast<double>(max_ns) && v == std::floor(v);
    };
    if (probe_budget && (high_dim_pcr || !saw_cal_case || case_id > 1 || !phase ||
                         std::strcmp(phase, "cold") || !arm || std::strcmp(arm, "B") ||
                         std::strcmp(cold_mode, "causal-gate") || !supplied_init ||
                         !ns_ok(cold_init_ns) || !ns_ok(cpu_est_ns) || !ns_ok(gpu_est_ns))) {
        std::fprintf(stderr, "{\"error\":\"invalid calibration budget probe\"}\n");
        return 2;
    }
    if (saw_case && saw_cal_case) {
        std::fprintf(stderr, "{\"error\":\"--case and --cal-case are mutually exclusive\"}\n");
        return 2;
    }

    if (high_dim_pcr) {
        if (phase != nullptr || arm != nullptr || saw_case || saw_cal_case || saw_cold_mode ||
            saw_test_delay_or_fault) {
            std::fprintf(stderr, "{\"error\":\"--high-dim-pcr is mutually exclusive with phase/arm/case/cold-mode/test flags\"}\n");
            return 2;
        }
        if (steps < 1 || repeats < 1 || !(h_diag > 0.0) || !(rtol > 0.0) || !(atol > 0.0)) return 2;
        return run_high_dim_crossover(lib_path, steps, repeats, h_diag, rtol, atol);
    }

    if (phase == nullptr || case_id < 0 || case_id > 3 || route == nullptr ||
        !is_valid_route_for_case(case_id, route) || !(rtol > 0.0) || !(atol > 0.0)) {
        std::fprintf(stderr, "{\"error\":\"missing or invalid required CLI args\"}\n");
        return 2;
    }

    if (std::strcmp(phase, "warm-pairs") == 0) {
        if (arm != nullptr || saw_cal_case || saw_cold_mode || saw_test_delay_or_fault) {
            std::fprintf(stderr, "{\"error\":\"--phase warm-pairs is mutually exclusive with --arm/--cal-case/--cold-mode/test flags\"}\n");
            return 2;
        }
        if (blocks < 1 || warmups < 0) return 2;
        return run_warm_pairs(case_id, route, rtol, atol, blocks, warmups,
                              lib_path, out_jsonl, ic_builtin, no_stdout_traj);
    }

    if (arm == nullptr || (std::strcmp(arm, "A") != 0 && std::strcmp(arm, "B") != 0) ||
        (std::strcmp(phase, "cold") != 0 && std::strcmp(phase, "warm") != 0)) {
        std::fprintf(stderr, "{\"error\":\"invalid --arm or --phase\"}\n");
        return 2;
    }

    if (std::strcmp(phase, "warm") == 0 && saw_cold_mode) {
        std::fprintf(stderr, "{\"error\":\"--cold-mode is invalid with --phase warm\"}\n");
        return 2;
    }
    if (std::strcmp(arm, "A") == 0 && saw_cold_mode) {
        std::fprintf(stderr, "{\"error\":\"--cold-mode is invalid with --arm A\"}\n");
        return 2;
    }
    if (saw_test_delay_or_fault &&
        !(std::strcmp(arm, "B") == 0 && std::strcmp(phase, "cold") == 0 &&
          std::strcmp(cold_mode, "overlap-cowork") == 0)) {
        std::fprintf(stderr, "{\"error\":\"--test-init-delay-us, --test-cpu-step-delay-us, and --test-inject-gpu-suffix-fail are allowed only with --arm B --phase cold --cold-mode overlap-cowork\"}\n");
        return 2;
    }

    const bool valid_cold_mode =
        std::strcmp(cold_mode, "gate") == 0 ||
        std::strcmp(cold_mode, "causal-gate") == 0 ||
        std::strcmp(cold_mode, "serial-gpu") == 0 ||
        std::strcmp(cold_mode, "overlap-cowork") == 0 ||
        std::strcmp(cold_mode, "cpu-abstain") == 0;
    if (!valid_cold_mode) {
        std::fprintf(stderr, "{\"error\":\"invalid --cold-mode\"}\n");
        return 2;
    }

    const std::size_t n = mosaic_ode::case_dim_for(case_id, is_cal_case);
    std::vector<double> y0;
    if (is_cal_case) {
        if (!mosaic_ode::make_case_initial_state(case_id, true, y0)) return 2;
    } else {
        if (!read_initial_state(case_id, n, ic_builtin, y0)) return 2;
    }

    std::array<double, kOutputs> t_grid{};
    build_schedule(case_id, t_grid);
    BrusselatorCtx bctx{};
    int side_mut = 0;
    mosaic_system_vtable_v2 sys{};
    build_system_v2(case_id, n, bctx, side_mut, sys, is_cal_case);

    // Open optional audit ledger BEFORE cold_start so cold I/O never skews cold timer.
    StepAuditJsonlWriter audit_writer;
    if (audit_ledger != nullptr) {
        if (!audit_writer.open(audit_ledger)) {
            std::fprintf(stderr, "{\"error\":\"failed to open --audit-ledger\"}\n");
            return 2;
        }
    }
    StepAuditJsonlWriter *audit_ptr = audit_writer.is_open() ? &audit_writer : nullptr;

    // Cold A and B start after common input preparation, before trajectory
    // storage, session construction and (for B) routing/accelerator setup.
    const auto cold_start = SteadyClock::now();
    std::vector<double> traj(kOutputs * n, 0.0);
    ArmTelemetry tel;
    tel.route = route;
    tel.is_cal_case = is_cal_case;
    tel.cold_mode = probe_budget ? "prefix-budget-probe" : cold_mode;
    tel.natural_selection_eligible =
        !probe_budget && !saw_test_delay_or_fault &&
        (std::strcmp(cold_mode, "serial-gpu") != 0) &&
        (std::strcmp(cold_mode, "overlap-cowork") != 0);
    tel.test_init_delay_us = test_init_delay_us;
    tel.test_cpu_step_delay_us = test_cpu_step_delay_us;
    tel.test_inject_gpu_suffix_fail = test_inject_gpu_suffix_fail;
    const bool is_arm_b = (std::strcmp(arm, "B") == 0);
    const bool is_cold = (std::strcmp(phase, "cold") == 0);
    const bool is_bruss = (case_id < 2);
    const bool want_fp = (emit_step_fp != 0);

    if (!is_arm_b) {
        Rodas5pWorkspace rodas_ws;
        PersistentExplicitSession exp_ws;
        if (!is_cold) {
            for (int w = 0; w < warmups; ++w) {
                mosaic_work_counters dw{};
                double dbwd = 0.0;
                std::string derr;
                if (!run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                   bctx, side_mut, sys, rodas_ws, exp_ws, traj.data(), dw, dbwd, derr)) {
                    tel.error = derr;
                    write_arm_json(stderr, tel);
                    std::fputc('\n', stderr);
                    return 3;
                }
            }
        }
        StepFingerprintAuditBridge fp_bridge{};
        if (want_fp) fp_bridge.reset(true);
        const auto t0 = is_cold ? cold_start : SteadyClock::now();
        tel.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                    bctx, side_mut, sys, rodas_ws, exp_ws,
                                    traj.data(), tel.counters, tel.max_backward_error, tel.error,
                                    audit_ptr, want_fp ? &fp_bridge : nullptr);
        tel.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
        tel.status = tel.success ? 0 : 3;
        if (want_fp && tel.success && fp_bridge.chain.is_valid()) {
            tel.step_fingerprint = fp_bridge.chain.hex_string();
            tel.fp_steps = fp_bridge.chain.step_count();
            tel.fp_overhead_ns = fp_bridge.overhead_ns;
        }
    } else if (is_cold) {
        // Arm B cold: clock starts BEFORE WorkModelColdGate, CompanionLoader, and CUDA init.
        const auto t0 = cold_start;
        mosaic_solver_options_v2 opts{};
        mosaic_default_solver_options_v2(&opts);
        opts.regime = is_bruss ? MOSAIC_REGIME_STIFF : MOSAIC_REGIME_NONSTIFF;
        opts.derivative_policy = MOSAIC_DERIV_PROVIDED_ONLY;
        opts.allow_gpu_cowork = 1u;
        opts.replay_safe_callbacks = 1u;
        mosaic_capabilities_result_v2 caps{};
        const auto queried = mosaic_query_capabilities_v2(&sys, &opts, &caps);
        if (queried != MOSAIC_OK) {
            caps.status = queried;
            caps.gpu_cowork_eligible = 0u;
        }

        const double cpu_lo = (cpu_est_ns > 0.0) ? cpu_est_ns : (is_bruss ? 1.0e7 : 5.0e6);
        const double gpu_hi = (gpu_est_ns > 0.0) ? gpu_est_ns : cpu_lo;
        const CompanionTier tier = (std::strcmp(cold_mode, "serial-gpu") == 0 ||
                                    std::strcmp(cold_mode, "overlap-cowork") == 0)
                                       ? CompanionTier::FastCuda
                                       : (std::strcmp(cold_mode, "cpu-abstain") == 0
                                              ? CompanionTier::CpuOnly
                                              : WorkModelColdGate::decide_cold_tier(
                                                    caps, n, RhsCostSpec::moderate(),
                                                    TimeRange{cpu_lo, cpu_lo * 1.5},
                                                    TimeRange{gpu_hi * 0.8, gpu_hi},
                                                    cold_init_ns, false, false));

        Rodas5pWorkspace rodas_ws;
        PersistentExplicitSession exp_ws;
        if (std::strcmp(cold_mode, "causal-gate") == 0) {
            // S06 Ablation 1: strictly causal k=4 CPU-prefix work bound before any dlopen/CUDA init.
            // Uses zero post-hoc accepted_steps and zero GPU context queries on abstain.
            std::memcpy(traj.data(), y0.data(), n * sizeof(double));
            const bool dense_sched = is_dense_route(route);
            AdaptiveStepConfig acfg{};
            acfg.rtol = rtol;
            acfg.atol = atol;
            acfg.max_attempts = kMaxAttempts;
            acfg.unclipped_dense_schedule = dense_sched;
            StepFingerprintAuditBridge fp_bridge{};
            if (want_fp) {
                fp_bridge.reset(true, audit_ptr ? StepAuditJsonlWriter::callback : nullptr, audit_ptr, 0u);
                acfg.audit_cb = StepFingerprintAuditBridge::callback;
                acfg.audit_ctx = &fp_bridge;
            } else if (audit_ptr != nullptr) {
                acfg.audit_cb = StepAuditJsonlWriter::callback;
                acfg.audit_ctx = audit_ptr;
            }
            const auto pfx0 = SteadyClock::now();
            bool cpu_ok = false;
            std::size_t out_j = 1u;
            int prefix_k = 0;
            double t_reached = t_grid[0];
            if (is_bruss) {
                cpu_ok = (rodas_ws.configure_schedule(
                              Rodas5pBackend::Banded, sys, &bctx, MOSAIC_DERIV_PROVIDED_ONLY,
                              y0.data(), t_grid.data(), t_grid.size(), acfg) == MOSAIC_OK);
                while (cpu_ok && out_j < kOutputs && !rodas_ws.is_complete() && prefix_k < 4) {
                    SessionAdvance adv{};
                    if (rodas_ws.advance_one_step(kMaxAttempts, {}, &adv, t_grid[out_j]) != MOSAIC_OK ||
                        (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                        cpu_ok = false;
                        break;
                    }
                    const auto ck = rodas_ws.checkpoint();
                    if (ck.t >= t_grid[out_j]) {
                        std::memcpy(traj.data() + out_j * n, ck.y, n * sizeof(double));
                        ++out_j;
                    }
                    t_reached = ck.t;
                    tel.max_backward_error = std::max(tel.max_backward_error, rodas_ws.last_backward_error());
                    ++prefix_k;
                }
            } else {
                const auto method = is_tsit5_route(route) ? ExplicitRkMethod::Tsit5 : ExplicitRkMethod::Dopri5;
                cpu_ok = (exp_ws.configure(method, sys, &side_mut, y0.data(),
                                           t_grid.data(), t_grid.size(), acfg) == MOSAIC_OK);
                while (cpu_ok && out_j < kOutputs && !exp_ws.is_complete() && prefix_k < 4) {
                    SessionAdvance adv{};
                    if (dense_sched) {
                        if (exp_ws.advance_one_step(kMaxAttempts, {}, &adv) != MOSAIC_OK ||
                            (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                            cpu_ok = false;
                            break;
                        }
                        while (out_j < kOutputs && t_grid[out_j] <= exp_ws.last_step_t1()) {
                            if (exp_ws.next_output_via_dense(t_grid[out_j], traj.data() + out_j * n) != MOSAIC_OK) {
                                cpu_ok = false;
                                break;
                            }
                            ++out_j;
                        }
                    } else {
                        if (exp_ws.advance_one_step(kMaxAttempts, {}, &adv, t_grid[out_j]) != MOSAIC_OK ||
                            (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                            cpu_ok = false;
                            break;
                        }
                        const auto ck_cur = exp_ws.checkpoint();
                        if (ck_cur.t >= t_grid[out_j]) {
                            std::memcpy(traj.data() + out_j * n, ck_cur.y, n * sizeof(double));
                            ++out_j;
                        }
                    }
                    t_reached = exp_ws.checkpoint().t;
                    ++prefix_k;
                }
            }
            tel.cpu_prefix_ns = elapsed_ns(pfx0);
            tel.cpu_prefix_steps = static_cast<std::uint64_t>(prefix_k);
            const double t_span = t_grid[kOutputs - 1u] - t_grid[0];
            const double t_done = std::max(0.0, t_reached - t_grid[0]);
            // No causal residual certificate is installed. Never extrapolate
            // from t_done or pass an invalid zero interval as an estimate.
            CompanionTier causal_tier = CompanionTier::CpuOnly;
            if (probe_budget && cpu_ok && out_j < kOutputs && t_done > 0.0 && t_done < t_span) {
                // A is the whole CPU lower bound. U excludes init and includes
                // all remaining work, decision overhead and teardown.
                const auto paid = elapsed_ns(t0);
                const auto a = static_cast<std::uint64_t>(cpu_est_ns);
                const auto u = static_cast<std::uint64_t>(gpu_est_ns);
                const auto init = static_cast<std::uint64_t>(cold_init_ns);
                if (paid <= max_ns && 5u * (paid + u + init) <= 4u * a) {
                    const double other = static_cast<double>(paid + u);
                    causal_tier = WorkModelColdGate::decide_cold_tier(
                        caps, n, RhsCostSpec::moderate(), TimeRange{cpu_est_ns, cpu_est_ns},
                        TimeRange{other, other}, cold_init_ns, false, false);
                }
            }
            if (cpu_ok && (out_j == kOutputs || causal_tier == CompanionTier::CpuOnly)) {
                tel.gate_decision = probe_budget ? "PrefixProbeCpu" :
                    ((out_j == kOutputs) ? "CausalGateCpuComplete" : "CausalGateCpuAbstain");
                tel.enabled_flags = "B";
                tel.kernel_family = "cpu_causal_gate_abstain";
                if (is_bruss) {
                    while (cpu_ok && out_j < kOutputs && !rodas_ws.is_complete()) {
                        SessionAdvance adv{};
                        if (rodas_ws.advance_one_step(kMaxAttempts, {}, &adv, t_grid[out_j]) != MOSAIC_OK ||
                            (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                            cpu_ok = false;
                            break;
                        }
                        const auto ck = rodas_ws.checkpoint();
                        if (ck.t >= t_grid[out_j]) {
                            std::memcpy(traj.data() + out_j * n, ck.y, n * sizeof(double));
                            ++out_j;
                        }
                        tel.max_backward_error = std::max(tel.max_backward_error, rodas_ws.last_backward_error());
                    }
                    tel.counters = rodas_ws.counters();
                } else {
                    while (cpu_ok && out_j < kOutputs && !exp_ws.is_complete()) {
                        SessionAdvance adv{};
                        if (dense_sched) {
                            if (exp_ws.advance_one_step(kMaxAttempts, {}, &adv) != MOSAIC_OK ||
                                (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                                cpu_ok = false;
                                break;
                            }
                            while (out_j < kOutputs && t_grid[out_j] <= exp_ws.last_step_t1()) {
                                if (exp_ws.next_output_via_dense(t_grid[out_j], traj.data() + out_j * n) != MOSAIC_OK) {
                                    cpu_ok = false;
                                    break;
                                }
                                ++out_j;
                            }
                        } else {
                            if (exp_ws.advance_one_step(kMaxAttempts, {}, &adv, t_grid[out_j]) != MOSAIC_OK ||
                                (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                                cpu_ok = false;
                                break;
                            }
                            const auto ck_cur = exp_ws.checkpoint();
                            if (ck_cur.t >= t_grid[out_j]) {
                                std::memcpy(traj.data() + out_j * n, ck_cur.y, n * sizeof(double));
                                ++out_j;
                            }
                        }
                    }
                    tel.counters = exp_ws.counters();
                }
                tel.success = cpu_ok && (out_j == kOutputs) && all_finite(traj.data(), kOutputs * n);
                tel.status = tel.success ? 0 : 3;
                if (want_fp && tel.success && fp_bridge.chain.is_valid()) {
                    tel.step_fingerprint = fp_bridge.chain.hex_string();
                    tel.fp_steps = fp_bridge.chain.step_count();
                    tel.fp_overhead_ns = fp_bridge.overhead_ns;
                }
            } else if (cpu_ok) {
                // Only an explicitly injected diagnostic bound reaches this branch.
                tel.gate_decision = "PrefixProbeGpuAttempt";
                tel.enabled_flags = "BA";
                tel.counters = is_bruss ? rodas_ws.counters() : exp_ws.counters();
                const auto ck = is_bruss ? rodas_ws.checkpoint() : exp_ws.checkpoint();
                const StepFingerprintChain saved_fp_chain = fp_bridge.chain;
                mosaic_traj_handoff_state hs{};
                hs.struct_size = static_cast<uint32_t>(sizeof(mosaic_traj_handoff_state));
                hs.handoff_active = 1u;
                hs.t_start = ck.t;
                hs.next_output_idx = static_cast<uint64_t>(out_j);
                hs.step_id_offset = ck.accepted_steps;
                hs.proposed_h = ck.proposed_h;
                hs.pi_prev_err = is_bruss ? rodas_ws.last_acc_err() : exp_ws.last_acc_err();
                hs.rejected_streak = is_bruss ? rodas_ws.rejected_streak() : exp_ws.rejected_streak();
                hs.reserved = (is_bruss ? rodas_ws.has_acc_history() : exp_ws.has_acc_history())
                                  ? MOSAIC_TRAJ_HANDOFF_FLAG_HAS_ACC_HISTORY
                                  : 0u;
                hs.h_acc = is_bruss ? rodas_ws.last_acc_h() : exp_ws.last_acc_h();
                saved_fp_chain.snapshot_state(hs.rolling_fp_state);
                tel.handoff_pi_prev_err = hs.pi_prev_err;
                tel.handoff_h_acc = hs.h_acc;
                tel.handoff_rejected_streak = hs.rejected_streak;
                tel.handoff_step_id_offset = hs.step_id_offset;
                const auto before_attempt = tel.counters.fallbacks;
                CompanionSession cs;
                const auto tl0 = SteadyClock::now();
                const CompanionTier loaded =
                    cs.loader.load_if_beneficial(CompanionTier::FastCuda, tel.counters, lib_path);
                tel.companion_load_ns = elapsed_ns(tl0);
                if (loaded == CompanionTier::FastCuda && cs.loader.traj_api() != nullptr) {
                    tel.companion_loaded = true;
                    const std::size_t max_r = is_bruss ? n : 0u;
                    const std::size_t max_e = is_bruss ? 0u : n;
                    const auto tw0 = SteadyClock::now();
                    const mosaic_status ws_rc =
                        cs.loader.traj_api()->workspace_create(max_r, max_e, kOutputs, &tel.counters, &cs.traj_ws);
                    tel.workspace_create_ns = elapsed_ns(tw0);
                    if (ws_rc == MOSAIC_OK && cs.traj_ws != nullptr) {
                        std::vector<double> t_sub;
                        t_sub.push_back(ck.t);
                        for (std::size_t j = out_j; j < kOutputs; ++j) {
                            if (t_grid[j] > ck.t) t_sub.push_back(t_grid[j]);
                        }
                        std::vector<double> traj_sub(t_sub.size() * n, 0.0);
                        mosaic_traj_stats st{};
                        mosaic_work_counters gwc{};
                        const bool want_audit = (audit_ptr != nullptr);
                        mosaic_status hrc = MOSAIC_UNSUPPORTED_CAPABILITY;
                        if (cs.loader.traj_api()->set_handoff_state_host != nullptr) {
                            hrc = cs.loader.traj_api()->set_handoff_state_host(cs.traj_ws, &hs);
                        }
                        const auto gs0 = SteadyClock::now();
                        mosaic_status grc = (hrc == MOSAIC_OK) ? MOSAIC_INTERNAL_ERROR : hrc;
                        if (hrc == MOSAIC_OK && is_bruss) {
                            auto gcfg = make_rodas_traj_cfg(n, t_sub.size(), rtol, atol);
                            gcfg.initial_step = (ck.proposed_h > 0.0 && std::isfinite(ck.proposed_h)) ? ck.proposed_h : 0.0;
                            gcfg.flags = MOSAIC_TRAJ_FLAG_CLIP_OUTPUTS |
                                         (want_audit ? MOSAIC_TRAJ_FLAG_AUDIT_STEPS : 0u) |
                                         (want_fp ? MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS : 0u);
                            grc = cs.loader.traj_api()->rodas5p_brusselator_trajectory_host(
                                cs.traj_ws, &gcfg, ck.y, t_sub.data(), traj_sub.data(), &st, &gwc);
                        } else if (hrc == MOSAIC_OK) {
                            const int model_id = (case_id == 2) ? MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D : MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D;
                            const int method_id = is_tsit5_route(route) ? MOSAIC_TRAJ_METHOD_TSIT5 : MOSAIC_TRAJ_METHOD_DOPRI5;
                            auto gcfg = make_erk_traj_cfg(model_id, method_id, erk_side_for(case_id, is_cal_case), n, t_sub.size(), rtol, atol);
                            gcfg.initial_step = (ck.proposed_h > 0.0 && std::isfinite(ck.proposed_h)) ? ck.proposed_h : 0.0;
                            if (want_audit) gcfg.flags |= MOSAIC_TRAJ_FLAG_AUDIT_STEPS;
                            if (want_fp) gcfg.flags |= MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS;
                            grc = cs.loader.traj_api()->erk2d_trajectory_host(
                                cs.traj_ws, &gcfg, ck.y, t_sub.data(), traj_sub.data(), &st, &gwc);
                        }
                        tel.gpu_suffix_ns = elapsed_ns(gs0);
                        tel.fallback_reason = st.fallback_reason;
                        tel.max_backward_error = std::max(tel.max_backward_error, st.max_backward_error);
                        // Retain even a rejected attempt's transport and fallback work.
                        tel.h2d_count = st.h2d_count;
                        tel.d2h_count = st.d2h_count;
                        tel.launch_count = st.launch_count;
                        tel.cooperative_launch = st.cooperative_launch;
                        tel.grid_blocks = st.grid_blocks;
                        tel.cpu_fallback_steps = st.cpu_fallback_steps;
                        tel.cpu_fallback_rejected_steps = st.cpu_fallback_rejected_steps;
                        bool gpu_ok = (grc == MOSAIC_OK && st.status == MOSAIC_OK &&
                                             !st.fallback_triggered && !st.fallback_reason &&
                                             !st.cpu_fallback_steps && !st.cpu_fallback_rejected_steps &&
                                             !gwc.fallbacks && gwc.accepted_steps == st.accepted_steps &&
                                             st.accepted_steps <= kMaxAttempts &&
                                             gwc.cuda_kernel_launches == st.launch_count &&
                                             gwc.cuda_h2d_bytes > 0 && gwc.cuda_d2h_bytes > 0 &&
                                             std::memcmp(traj_sub.data(), ck.y, n * sizeof(double)) == 0 &&
                                             t_sub.size() == 1 + kOutputs - out_j &&
                                             st.next_output_idx == t_sub.size() &&
                                             st.accepted_steps > 0 && st.launch_count > 0 &&
                                             st.h2d_count > 0 && st.d2h_count > 0 &&
                                             std::isfinite(st.max_backward_error) &&
                                             st.max_backward_error >= 0.0 && st.max_backward_error <= 1e-11 &&
                                             all_finite(traj_sub.data(), traj_sub.size()));
                        if (gpu_ok) {
                            tel.gpu = true;
                            tel.handoff_occurred = true;
                            tel.handoff_t = ck.t;
                            tel.handoff_output_idx = out_j;
                            tel.handoff_h_proposed = ck.proposed_h;
                            tel.gpu_suffix_steps = st.accepted_steps;
                            tel.kernel_family = is_bruss ? "brusselator_1d_causal_gate_gpu" : "erk2d_causal_gate_gpu";
                            const std::uint64_t cpu_acc = ck.accepted_steps;
                            if (want_fp) {
                                if (cs.loader.traj_api()->get_step_fingerprint_host == nullptr) {
                                    gpu_ok = false;
                                } else {
                                    char hex65[65]{};
                                    uint64_t fp_steps = 0u;
                                    if (cs.loader.traj_api()->get_step_fingerprint_host(cs.traj_ws, hex65, &fp_steps) == MOSAIC_OK &&
                                        fp_steps == hs.step_id_offset + st.accepted_steps) {
                                        tel.step_fingerprint.assign(hex65, 64u);
                                        tel.fp_steps = fp_steps;
                                        tel.fp_overhead_ns = fp_bridge.overhead_ns;
                                    } else {
                                        gpu_ok = false;
                                    }
                                }
                            }
                            if (gpu_ok) {
                            mosaic_work_counters_accumulate(&tel.counters, &gwc);
                            const std::size_t need = kOutputs - out_j;
                            std::memcpy(traj.data() + out_j * n,
                                        traj_sub.data() + (t_sub.size() - need) * n,
                                        need * n * sizeof(double));
                            if (want_audit) {
                                if (cs.loader.traj_api()->copy_audit_steps_host == nullptr || st.accepted_steps == 0u) {
                                    tel.error = "causal-gate GPU lacks copy_audit_steps_host or accepted_steps == 0";
                                    tel.success = false;
                                    tel.status = 3;
                                } else {
                                    std::vector<mosaic_traj_step_meta> metas(static_cast<std::size_t>(st.accepted_steps));
                                    std::vector<double> ay0(static_cast<std::size_t>(st.accepted_steps) * n);
                                    std::vector<double> ay1(static_cast<std::size_t>(st.accepted_steps) * n);
                                    uint64_t total_st = 0u, copied_st = 0u;
                                    std::size_t adim = 0u;
                                    const mosaic_status cst = cs.loader.traj_api()->copy_audit_steps_host(
                                        cs.traj_ws, &total_st, &copied_st, &adim,
                                        metas.data(), ay0.data(), ay1.data(), st.accepted_steps);
                                    if (cst != MOSAIC_OK || adim != n ||
                                        total_st != st.accepted_steps || copied_st != st.accepted_steps) {
                                        tel.error = "causal-gate GPU audit step capture truncated or failed";
                                        tel.success = false;
                                        tel.status = 3;
                                    } else {
                                        const char *mname = is_bruss ? "RODAS5P" : (is_tsit5_route(route) ? "TSIT5" : "DOPRI5");
                                        for (uint64_t si = 0u; si < copied_st; ++si) {
                                            const auto &m = metas[static_cast<std::size_t>(si)];
                                            audit_ptr->write_minimal_step(
                                                mname, cpu_acc + m.step_id, n, m.t0, m.t1, m.h, rtol, atol, m.wrms, m.bwd,
                                                ay0.data() + static_cast<std::size_t>(si) * n,
                                                ay1.data() + static_cast<std::size_t>(si) * n);
                                        }
                                        tel.success = true;
                                        tel.status = 0;
                                    }
                                }
                            } else {
                                tel.success = true;
                                tel.status = 0;
                            }
                            }
                        }
                        if (!gpu_ok) {
                            // Preserve wasted GPU telemetry without double-counting accepted_steps.
                            mosaic_work_counters wasted = gwc;
                            wasted.accepted_steps = 0u;
                            mosaic_work_counters_accumulate(&tel.counters, &wasted);
                            tel.gpu = false;
                            tel.handoff_occurred = false;
                            tel.step_fingerprint.clear();
                            tel.fp_steps = 0u;
                        }
                    }
                    cs.destroy(tel.teardown_ns, tel.counters);
                }
                if (!tel.success && tel.error.empty()) {
                    // Fail-closed CPU fallback from exact checkpoint (restore saved fp chain).
                    fp_bridge.chain = saved_fp_chain;
                    tel.gpu_error_fallbacks += 1u;
                    if (tel.counters.fallbacks == before_attempt) ++tel.counters.fallbacks;
                    tel.fallback_triggered = 1;
                    tel.gpu = false;
                    tel.kernel_family = is_bruss
                                            ? "brusselator_1d_causal_gate_cpu_resume_fallback"
                                            : "erk2d_causal_gate_cpu_resume_fallback";
                    const mosaic_work_counters pre = is_bruss ? rodas_ws.counters() : exp_ws.counters();
                    while (cpu_ok && out_j < kOutputs && !(is_bruss ? rodas_ws.is_complete() : exp_ws.is_complete())) {
                        SessionAdvance adv{};
                        if (is_bruss) {
                            if (rodas_ws.advance_one_step(kMaxAttempts, {}, &adv, t_grid[out_j]) != MOSAIC_OK ||
                                (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) { cpu_ok = false; break; }
                            const auto c2 = rodas_ws.checkpoint();
                            if (c2.t >= t_grid[out_j]) { std::memcpy(traj.data() + out_j * n, c2.y, n * sizeof(double)); ++out_j; }
                            tel.max_backward_error = std::max(tel.max_backward_error, rodas_ws.last_backward_error());
                        } else if (dense_sched) {
                            if (exp_ws.advance_one_step(kMaxAttempts, {}, &adv) != MOSAIC_OK ||
                                (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) { cpu_ok = false; break; }
                            while (out_j < kOutputs && t_grid[out_j] <= exp_ws.last_step_t1()) {
                                if (exp_ws.next_output_via_dense(t_grid[out_j], traj.data() + out_j * n) != MOSAIC_OK) { cpu_ok = false; break; }
                                ++out_j;
                            }
                        } else {
                            if (exp_ws.advance_one_step(kMaxAttempts, {}, &adv, t_grid[out_j]) != MOSAIC_OK ||
                                (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) { cpu_ok = false; break; }
                            const auto c2 = exp_ws.checkpoint();
                            if (c2.t >= t_grid[out_j]) { std::memcpy(traj.data() + out_j * n, c2.y, n * sizeof(double)); ++out_j; }
                        }
                    }
                    const mosaic_work_counters post = is_bruss ? rodas_ws.counters() : exp_ws.counters();
                    accumulate_work_counters_delta(tel.counters, post, pre);
                    tel.cpu_fallback_steps += (post.accepted_steps - pre.accepted_steps);
                    tel.cpu_fallback_rejected_steps += (post.rejected_steps - pre.rejected_steps);
                    tel.success = cpu_ok && (out_j == kOutputs) && all_finite(traj.data(), kOutputs * n);
                    tel.status = tel.success ? 0 : 3;
                    if (want_fp && tel.success && fp_bridge.chain.is_valid()) {
                        tel.step_fingerprint = fp_bridge.chain.hex_string();
                        tel.fp_steps = fp_bridge.chain.step_count();
                        tel.fp_overhead_ns = fp_bridge.overhead_ns;
                    }
                }
            } else {
                tel.error = "causal-gate CPU prefix failed";
                tel.success = false;
                tel.status = 3;
            }
        } else if (std::strcmp(cold_mode, "overlap-cowork") == 0) {
            // Concurrent CPU-prefix + async-GPU-init cowork with exact state/history handoff.
            tel.gate_decision = "OverlapCowork";
            tel.enabled_flags = "BA";
            CompanionSession cs;
            std::atomic<bool> init_done{false};
            std::atomic<bool> init_ok{false};
            std::uint64_t t_load_ns = 0u, t_create_ns = 0u, t_thread_ns = 0u;
            mosaic_work_counters init_wc{};
            const std::size_t max_r = is_bruss ? n : 0u;
            const std::size_t max_e = is_bruss ? 0u : n;

            ThreadJoinGuard init_thr{std::thread([&]() {
                const auto thr0 = SteadyClock::now();
                const auto tl0 = SteadyClock::now();
                const CompanionTier loaded =
                    cs.loader.load_if_beneficial(CompanionTier::FastCuda, init_wc, lib_path);
                t_load_ns = elapsed_ns(tl0);
                if (test_init_delay_us > 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(test_init_delay_us));
                }
                bool ok = false;
                if (loaded == CompanionTier::FastCuda && cs.loader.traj_api() != nullptr) {
                    const auto tw0 = SteadyClock::now();
                    if (cs.loader.traj_api()->workspace_create(max_r, max_e, kOutputs, &init_wc, &cs.traj_ws) ==
                            MOSAIC_OK &&
                        cs.traj_ws != nullptr) {
                        ok = true;
                    }
                    t_create_ns = elapsed_ns(tw0);
                }
                t_thread_ns = elapsed_ns(thr0);
                init_ok.store(ok, std::memory_order_release);
                init_done.store(true, std::memory_order_release);
            })};

            std::memcpy(traj.data(), y0.data(), n * sizeof(double));
            const bool dense_sched = is_dense_route(route);
            AdaptiveStepConfig acfg{};
            acfg.rtol = rtol;
            acfg.atol = atol;
            acfg.max_attempts = kMaxAttempts;
            acfg.unclipped_dense_schedule = dense_sched;
            StepFingerprintAuditBridge fp_bridge{};
            if (want_fp) {
                fp_bridge.reset(true, audit_ptr ? StepAuditJsonlWriter::callback : nullptr, audit_ptr, 0u);
                acfg.audit_cb = StepFingerprintAuditBridge::callback;
                acfg.audit_ctx = &fp_bridge;
            } else if (audit_ptr != nullptr) {
                acfg.audit_cb = StepAuditJsonlWriter::callback;
                acfg.audit_ctx = audit_ptr;
            }
            const auto pfx0 = SteadyClock::now();
            bool cpu_ok = false;
            std::size_t out_j = 1u;
            bool handoff = false;
            double t_ho = 0.0, h_prop = 0.0;
            double ho_pi_err = 1.0, ho_h_acc = 0.0;
            bool ho_has_acc = false;
            std::uint32_t ho_rej_streak = 0u;
            std::uint64_t cpu_acc = 0u;
            StepFingerprintChain saved_fp_chain;
            std::vector<double> y_ho;

            auto advance_cpu_loop = [&](bool stop_on_gpu_ready) -> bool {
                if (is_bruss) {
                    while (out_j < kOutputs && !rodas_ws.is_complete()) {
                        SessionAdvance adv{};
                        if (rodas_ws.advance_one_step(kMaxAttempts, {}, &adv, t_grid[out_j]) != MOSAIC_OK ||
                            (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                            return false;
                        }
                        const auto ck = rodas_ws.checkpoint();
                        if (ck.t >= t_grid[out_j]) {
                            std::memcpy(traj.data() + out_j * n, ck.y, n * sizeof(double));
                            ++out_j;
                        }
                        tel.max_backward_error = std::max(tel.max_backward_error, rodas_ws.last_backward_error());
                        if (stop_on_gpu_ready) {
                            if (test_cpu_step_delay_us > 0) {
                                std::this_thread::sleep_for(std::chrono::microseconds(test_cpu_step_delay_us));
                            }
                            if (init_done.load(std::memory_order_acquire) &&
                                init_ok.load(std::memory_order_relaxed) &&
                                out_j < kOutputs && !rodas_ws.is_complete() &&
                                ck.t < t_grid[kOutputs - 1u]) {
                                handoff = true;
                                t_ho = ck.t;
                                h_prop = ck.proposed_h;
                                cpu_acc = ck.accepted_steps;
                                ho_pi_err = rodas_ws.last_acc_err();
                                ho_h_acc = rodas_ws.last_acc_h();
                                ho_has_acc = rodas_ws.has_acc_history();
                                ho_rej_streak = rodas_ws.rejected_streak();
                                saved_fp_chain = fp_bridge.chain;
                                y_ho.assign(ck.y, ck.y + n);
                                break;
                            }
                        }
                    }
                    return true;
                }
                while (out_j < kOutputs && !exp_ws.is_complete()) {
                    SessionAdvance adv{};
                    if (dense_sched) {
                        if (exp_ws.advance_one_step(kMaxAttempts, {}, &adv) != MOSAIC_OK ||
                            (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                            return false;
                        }
                        while (out_j < kOutputs && t_grid[out_j] <= exp_ws.last_step_t1()) {
                            if (exp_ws.next_output_via_dense(t_grid[out_j], traj.data() + out_j * n) != MOSAIC_OK) {
                                return false;
                            }
                            ++out_j;
                        }
                    } else {
                        if (exp_ws.advance_one_step(kMaxAttempts, {}, &adv, t_grid[out_j]) != MOSAIC_OK ||
                            (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                            return false;
                        }
                        const auto ck_cur = exp_ws.checkpoint();
                        if (ck_cur.t >= t_grid[out_j]) {
                            std::memcpy(traj.data() + out_j * n, ck_cur.y, n * sizeof(double));
                            ++out_j;
                        }
                    }
                    if (stop_on_gpu_ready) {
                        if (test_cpu_step_delay_us > 0) {
                            std::this_thread::sleep_for(std::chrono::microseconds(test_cpu_step_delay_us));
                        }
                        const auto ck = exp_ws.checkpoint();
                        if (init_done.load(std::memory_order_acquire) &&
                            init_ok.load(std::memory_order_relaxed) &&
                            out_j < kOutputs && !exp_ws.is_complete() &&
                            ck.t < t_grid[kOutputs - 1u]) {
                            handoff = true;
                            t_ho = ck.t;
                            h_prop = ck.proposed_h;
                            cpu_acc = ck.accepted_steps;
                            ho_pi_err = exp_ws.last_acc_err();
                            ho_h_acc = exp_ws.last_acc_h();
                            ho_has_acc = exp_ws.has_acc_history();
                            ho_rej_streak = exp_ws.rejected_streak();
                            saved_fp_chain = fp_bridge.chain;
                            y_ho.assign(ck.y, ck.y + n);
                            break;
                        }
                    }
                }
                return true;
            };

            if (is_bruss) {
                cpu_ok = (rodas_ws.configure_schedule(
                              Rodas5pBackend::Banded, sys, &bctx, MOSAIC_DERIV_PROVIDED_ONLY,
                              y0.data(), t_grid.data(), t_grid.size(), acfg) == MOSAIC_OK);
                if (cpu_ok) cpu_ok = advance_cpu_loop(true);
                tel.counters = rodas_ws.counters();
            } else {
                const auto method = is_tsit5_route(route) ? ExplicitRkMethod::Tsit5 : ExplicitRkMethod::Dopri5;
                cpu_ok = (exp_ws.configure(method, sys, &side_mut, y0.data(),
                                           t_grid.data(), t_grid.size(), acfg) == MOSAIC_OK);
                if (cpu_ok) cpu_ok = advance_cpu_loop(true);
                tel.counters = exp_ws.counters();
            }
            tel.cpu_prefix_ns = elapsed_ns(pfx0);
            tel.cpu_prefix_steps = tel.counters.accepted_steps;

            init_thr.join();
            tel.companion_load_ns = t_load_ns;
            tel.workspace_create_ns = t_create_ns;
            tel.init_thread_total_ns = t_thread_ns;
            tel.companion_loaded = init_ok.load(std::memory_order_relaxed);
            mosaic_work_counters_accumulate(&tel.counters, &init_wc);

            if (cpu_ok && handoff && tel.companion_loaded) {
                tel.handoff_occurred = true;
                tel.handoff_t = t_ho;
                tel.handoff_output_idx = out_j;
                tel.handoff_h_proposed = h_prop;
                tel.handoff_pi_prev_err = ho_pi_err;
                tel.handoff_h_acc = ho_h_acc;
                tel.handoff_rejected_streak = ho_rej_streak;
                tel.handoff_step_id_offset = cpu_acc;

                mosaic_traj_handoff_state hs{};
                hs.struct_size = static_cast<uint32_t>(sizeof(mosaic_traj_handoff_state));
                hs.handoff_active = 1u;
                hs.t_start = t_ho;
                hs.next_output_idx = static_cast<uint64_t>(out_j);
                hs.step_id_offset = cpu_acc;
                hs.proposed_h = h_prop;
                hs.pi_prev_err = ho_pi_err;
                hs.rejected_streak = ho_rej_streak;
                hs.reserved = ho_has_acc ? MOSAIC_TRAJ_HANDOFF_FLAG_HAS_ACC_HISTORY : 0u;
                hs.h_acc = ho_h_acc;
                saved_fp_chain.snapshot_state(hs.rolling_fp_state);

                std::vector<double> t_sub;
                t_sub.reserve(1u + (kOutputs - out_j));
                t_sub.push_back(t_ho);
                for (std::size_t j = out_j; j < kOutputs; ++j) {
                    if (t_grid[j] > t_ho) t_sub.push_back(t_grid[j]);
                }
                std::vector<double> traj_sub(t_sub.size() * n, 0.0);
                mosaic_traj_stats st{};
                mosaic_work_counters gwc{};
                mosaic_status hrc = MOSAIC_UNSUPPORTED_CAPABILITY;
                if (cs.loader.traj_api()->set_handoff_state_host != nullptr) {
                    hrc = cs.loader.traj_api()->set_handoff_state_host(cs.traj_ws, &hs);
                }
                mosaic_status grc = (hrc == MOSAIC_OK) ? MOSAIC_INTERNAL_ERROR : hrc;
                const bool want_audit = (audit_ptr != nullptr);
                const auto gs0 = SteadyClock::now();
                if (hrc == MOSAIC_OK && is_bruss) {
                    tel.kernel_family = "brusselator_1d_rodas5p_pcr_overlap";
                    auto gcfg = make_rodas_traj_cfg(n, t_sub.size(), rtol, atol);
                    gcfg.initial_step = (h_prop > 0.0 && std::isfinite(h_prop)) ? h_prop : 0.0;
                    gcfg.flags = MOSAIC_TRAJ_FLAG_CLIP_OUTPUTS;
                    if (test_inject_gpu_suffix_fail != 0) {
                        gcfg.flags |= MOSAIC_TRAJ_FLAG_INJECT_PCR_FAILURE;
                        gcfg.fault_inject_step = 1;
                    } else {
                        if (want_audit) gcfg.flags |= MOSAIC_TRAJ_FLAG_AUDIT_STEPS;
                        if (want_fp) gcfg.flags |= MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS;
                    }
                    grc = cs.loader.traj_api()->rodas5p_brusselator_trajectory_host(
                        cs.traj_ws, &gcfg, y_ho.data(), t_sub.data(), traj_sub.data(), &st, &gwc);
                } else if (hrc == MOSAIC_OK) {
                    const int model_id = (case_id == 2)
                                             ? MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D
                                             : MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D;
                    const int method_id = is_tsit5_route(route)
                                              ? MOSAIC_TRAJ_METHOD_TSIT5
                                              : MOSAIC_TRAJ_METHOD_DOPRI5;
                    const int side = erk_side_for(case_id, is_cal_case);
                    tel.kernel_family = (case_id == 2) ? "gray_scott_2d_overlap" : "allen_cahn_2d_overlap";
                    if (test_inject_gpu_suffix_fail != 0) {
                        grc = MOSAIC_NUMERICAL_FAILURE;
                        st.status = MOSAIC_NUMERICAL_FAILURE;
                        st.fallback_triggered = 1;
                        st.fallback_reason = MOSAIC_TRAJ_FALLBACK_INJECTED;
                    } else {
                        auto gcfg = make_erk_traj_cfg(model_id, method_id, side, n, t_sub.size(), rtol, atol);
                        gcfg.initial_step = (h_prop > 0.0 && std::isfinite(h_prop)) ? h_prop : 0.0;
                        if (want_audit) gcfg.flags |= MOSAIC_TRAJ_FLAG_AUDIT_STEPS;
                        if (want_fp) gcfg.flags |= MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS;
                        grc = cs.loader.traj_api()->erk2d_trajectory_host(
                            cs.traj_ws, &gcfg, y_ho.data(), t_sub.data(), traj_sub.data(), &st, &gwc);
                    }
                }
                bool gpu_ok = (hrc == MOSAIC_OK) && (grc == MOSAIC_OK) && (st.status == MOSAIC_OK) &&
                              (st.fallback_triggered == 0) && (st.fallback_reason == 0) &&
                              (st.next_output_idx == t_sub.size()) &&
                              (test_inject_gpu_suffix_fail == 0) &&
                              all_finite(traj_sub.data(), traj_sub.size());
                if (gpu_ok && want_fp) {
                    if (cs.loader.traj_api()->get_step_fingerprint_host == nullptr) {
                        gpu_ok = false;
                        tel.step_fingerprint.clear();
                        tel.fp_steps = 0u;
                    } else {
                        char hex65[65]{};
                        uint64_t fp_steps = 0u;
                        if (cs.loader.traj_api()->get_step_fingerprint_host(cs.traj_ws, hex65, &fp_steps) == MOSAIC_OK &&
                            fp_steps == hs.step_id_offset + st.accepted_steps) {
                            tel.step_fingerprint.assign(hex65, 64u);
                            tel.fp_steps = fp_steps;
                            tel.fp_overhead_ns = fp_bridge.overhead_ns;
                        } else {
                            gpu_ok = false;
                            tel.step_fingerprint.clear();
                            tel.fp_steps = 0u;
                        }
                    }
                }
                tel.gpu_suffix_ns = elapsed_ns(gs0);
                tel.gpu_suffix_steps = gpu_ok ? st.accepted_steps : 0u;
                tel.h2d_count = st.h2d_count;
                tel.d2h_count = st.d2h_count;
                tel.launch_count = st.launch_count;
                tel.cooperative_launch = st.cooperative_launch;
                tel.grid_blocks = st.grid_blocks;
                tel.fallback_triggered = st.fallback_triggered;
                tel.fallback_reason = st.fallback_reason;
                tel.max_backward_error = std::max(tel.max_backward_error, st.max_backward_error);
                if (gpu_ok) {
                    mosaic_work_counters_accumulate(&tel.counters, &gwc);
                } else {
                    // Do not double-count discarded GPU/internal-fallback steps into committed accepted_steps.
                    mosaic_work_counters wasted = gwc;
                    wasted.accepted_steps = 0u;
                    mosaic_work_counters_accumulate(&tel.counters, &wasted);
                }
                if (gpu_ok) {
                    tel.gpu = true;
                    const std::size_t need = kOutputs - out_j;
                    std::memcpy(traj.data() + out_j * n,
                                traj_sub.data() + (t_sub.size() - need) * n,
                                need * n * sizeof(double));
                    if (want_audit) {
                        if (cs.loader.traj_api()->copy_audit_steps_host == nullptr || st.accepted_steps == 0u) {
                            tel.error = "overlap GPU lacks copy_audit_steps_host or accepted_steps == 0";
                            tel.success = false;
                            tel.status = 3;
                        } else {
                            std::vector<mosaic_traj_step_meta> metas(static_cast<std::size_t>(st.accepted_steps));
                            std::vector<double> ay0(static_cast<std::size_t>(st.accepted_steps) * n);
                            std::vector<double> ay1(static_cast<std::size_t>(st.accepted_steps) * n);
                            uint64_t total_st = 0u, copied_st = 0u;
                            std::size_t adim = 0u;
                            const mosaic_status cst = cs.loader.traj_api()->copy_audit_steps_host(
                                cs.traj_ws, &total_st, &copied_st, &adim,
                                metas.data(), ay0.data(), ay1.data(), st.accepted_steps);
                            if (cst != MOSAIC_OK || adim != n ||
                                total_st != st.accepted_steps || copied_st != st.accepted_steps) {
                                tel.error = "overlap GPU audit step capture truncated or failed";
                                tel.success = false;
                                tel.status = 3;
                            } else {
                                const char *mname = is_bruss ? "RODAS5P" : (is_tsit5_route(route) ? "TSIT5" : "DOPRI5");
                                for (uint64_t si = 0u; si < copied_st; ++si) {
                                    const auto &m = metas[static_cast<std::size_t>(si)];
                                    audit_ptr->write_minimal_step(
                                        mname, cpu_acc + m.step_id, n, m.t0, m.t1, m.h, rtol, atol, m.wrms, m.bwd,
                                        ay0.data() + static_cast<std::size_t>(si) * n,
                                        ay1.data() + static_cast<std::size_t>(si) * n);
                                }
                                tel.success = true;
                                tel.status = 0;
                            }
                        }
                    } else {
                        tel.success = true;
                        tel.status = 0;
                    }
                } else {
                    // Real-LTE CPU resume from exact handoff checkpoint (t_ho, y_ho).
                    fp_bridge.chain = saved_fp_chain;
                    tel.step_fingerprint.clear();
                    tel.fp_steps = 0u;
                    tel.gpu_error_fallbacks += 1u;
                    tel.counters.fallbacks += 1u;
                    tel.fallback_triggered = 1;
                    tel.gpu = false;
                    const mosaic_work_counters pre_fb_wc = is_bruss ? rodas_ws.counters() : exp_ws.counters();
                    const bool resume_ok = advance_cpu_loop(false);
                    const mosaic_work_counters post_fb_wc = is_bruss ? rodas_ws.counters() : exp_ws.counters();
                    accumulate_work_counters_delta(tel.counters, post_fb_wc, pre_fb_wc);
                    tel.cpu_fallback_steps += (post_fb_wc.accepted_steps - pre_fb_wc.accepted_steps);
                    tel.cpu_fallback_rejected_steps += (post_fb_wc.rejected_steps - pre_fb_wc.rejected_steps);
                    tel.kernel_family = is_bruss
                                            ? "brusselator_1d_overlap_cpu_resume_fallback"
                                            : "erk2d_overlap_cpu_resume_fallback";
                    tel.success = resume_ok && (out_j == kOutputs) && all_finite(traj.data(), kOutputs * n);
                    tel.status = tel.success ? 0 : 3;
                    if (want_fp && tel.success && fp_bridge.chain.is_valid()) {
                        tel.step_fingerprint = fp_bridge.chain.hex_string();
                        tel.fp_steps = fp_bridge.chain.step_count();
                        tel.fp_overhead_ns = fp_bridge.overhead_ns;
                    }
                    if (!tel.success) {
                        tel.error = "overlap GPU suffix failed and CPU resume fallback failed";
                    }
                }
            } else if (cpu_ok && out_j == kOutputs) {
                tel.kernel_family = "cpu_finished_before_gpu_ready";
                tel.success = all_finite(traj.data(), kOutputs * n);
                tel.status = tel.success ? 0 : 3;
                if (want_fp && tel.success && fp_bridge.chain.is_valid()) {
                    tel.step_fingerprint = fp_bridge.chain.hex_string();
                    tel.fp_steps = fp_bridge.chain.step_count();
                    tel.fp_overhead_ns = fp_bridge.overhead_ns;
                }
            } else {
                tel.error = "overlap CPU prefix failed";
                tel.success = false;
                tel.status = 3;
            }
            cs.destroy(tel.teardown_ns, tel.counters);
        } else if (tier == CompanionTier::FastCuda) {
            tel.gate_decision = "FastCudaDeviceResident";
            tel.enabled_flags = "BA";
            CompanionSession cs;
            const auto tl0 = SteadyClock::now();
            const CompanionTier loaded =
                cs.loader.load_if_beneficial(CompanionTier::FastCuda, tel.counters, lib_path);
            tel.companion_load_ns = elapsed_ns(tl0);
            if (loaded == CompanionTier::FastCuda && cs.loader.traj_api() != nullptr) {
                tel.companion_loaded = true;
                // Tight caller-sized workspace: (dim, 0, 101) or (0, dim, 101).
                const std::size_t max_r = is_bruss ? n : 0u;
                const std::size_t max_e = is_bruss ? 0u : n;
                const auto tw0 = SteadyClock::now();
                if (cs.loader.traj_api()->workspace_create(max_r, max_e, kOutputs, &tel.counters, &cs.traj_ws) ==
                        MOSAIC_OK &&
                    cs.traj_ws != nullptr) {
                    tel.workspace_create_ns = elapsed_ns(tw0);
                    const auto gs0 = SteadyClock::now();
                    tel.emit_step_fp = want_fp;
                    tel.success = run_gpu_traj_solve(
                        cs.loader.traj_api(), cs.traj_ws, case_id, n, route,
                        rtol, atol, y0.data(), t_grid, bctx, side_mut, sys,
                        rodas_ws, exp_ws, traj.data(), tel, audit_ptr, is_cal_case);
                    tel.gpu_suffix_ns = elapsed_ns(gs0);
                    if (tel.gpu) tel.gpu_suffix_steps = tel.counters.accepted_steps;
                } else {
                    tel.workspace_create_ns = elapsed_ns(tw0);
                    tel.gpu_error_fallbacks += 1u;
                    tel.fallback_triggered = 1;
                    StepFingerprintAuditBridge fp_fb{};
                    if (want_fp) fp_fb.reset(true);
                    tel.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                                bctx, side_mut, sys, rodas_ws, exp_ws,
                                                traj.data(), tel.counters, tel.max_backward_error, tel.error,
                                                audit_ptr, want_fp ? &fp_fb : nullptr);
                    if (want_fp && tel.success && fp_fb.chain.is_valid()) {
                        tel.step_fingerprint = fp_fb.chain.hex_string();
                        tel.fp_steps = fp_fb.chain.step_count();
                        tel.fp_overhead_ns = fp_fb.overhead_ns;
                    }
                    tel.counters.fallbacks += 1u;
                    tel.status = tel.success ? 0 : 3;
                }
                cs.destroy(tel.teardown_ns, tel.counters);
            } else {
                tel.gpu_error_fallbacks += 1u;
                tel.fallback_triggered = 1;
                StepFingerprintAuditBridge fp_fb{};
                if (want_fp) fp_fb.reset(true);
                tel.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                            bctx, side_mut, sys, rodas_ws, exp_ws,
                                            traj.data(), tel.counters, tel.max_backward_error, tel.error,
                                            audit_ptr, want_fp ? &fp_fb : nullptr);
                if (want_fp && tel.success && fp_fb.chain.is_valid()) {
                    tel.step_fingerprint = fp_fb.chain.hex_string();
                    tel.fp_steps = fp_fb.chain.step_count();
                    tel.fp_overhead_ns = fp_fb.overhead_ns;
                }
                tel.counters.fallbacks += 1u;
                tel.status = tel.success ? 0 : 3;
            }
        } else {
            // Zero-dlopen CPU fallback selected cleanly by WorkModelColdGate.
            tel.gate_decision = "CpuOnly";
            tel.enabled_flags = "B";
            StepFingerprintAuditBridge fp_bridge{};
            if (want_fp) fp_bridge.reset(true);
            tel.success = run_cpu_solve(case_id, n, route, rtol, atol, y0.data(), t_grid,
                                        bctx, side_mut, sys, rodas_ws, exp_ws,
                                        traj.data(), tel.counters, tel.max_backward_error, tel.error,
                                        audit_ptr, want_fp ? &fp_bridge : nullptr);
            tel.status = tel.success ? 0 : 3;
            if (want_fp && tel.success && fp_bridge.chain.is_valid()) {
                tel.step_fingerprint = fp_bridge.chain.hex_string();
                tel.fp_steps = fp_bridge.chain.step_count();
                tel.fp_overhead_ns = fp_bridge.overhead_ns;
            }
        }
        tel.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
    } else {
        // Arm B warm single-shot (device-resident across all 3 PDE families).
        CompanionSession cs;
        mosaic_work_counters init_w{};
        const auto tl0 = SteadyClock::now();
        const CompanionTier loaded =
            cs.loader.load_if_beneficial(CompanionTier::FastCuda, init_w, lib_path);
        tel.companion_load_ns = elapsed_ns(tl0);
        if (loaded != CompanionTier::FastCuda || cs.loader.traj_api() == nullptr) {
            tel.error = std::string("failed to load FastCuda TRAJ API: ") + cs.loader.last_error();
            audit_writer.close();
            write_arm_json(stderr, tel);
            std::fputc('\n', stderr);
            return 3;
        }
        tel.companion_loaded = true;
        tel.gate_decision = "FastCudaDeviceResident";
        tel.enabled_flags = "BA";
        const std::size_t max_r = is_bruss ? n : 0u;
        const std::size_t max_e = is_bruss ? 0u : n;
        const auto tw0 = SteadyClock::now();
        if (cs.loader.traj_api()->workspace_create(max_r, max_e, kOutputs, &init_w, &cs.traj_ws) != MOSAIC_OK ||
            cs.traj_ws == nullptr) {
            tel.error = "traj workspace_create failed";
            audit_writer.close();
            write_arm_json(stderr, tel);
            std::fputc('\n', stderr);
            return 3;
        }
        tel.workspace_create_ns = elapsed_ns(tw0);
        Rodas5pWorkspace rodas_ws;
        PersistentExplicitSession exp_ws;
        for (int w = 0; w < warmups; ++w) {
            ArmTelemetry dummy;
            dummy.route = route;
            if (!run_gpu_traj_solve(cs.loader.traj_api(), cs.traj_ws, case_id, n, route,
                                    rtol, atol, y0.data(), t_grid, bctx, side_mut, sys,
                                    rodas_ws, exp_ws, traj.data(), dummy, nullptr, is_cal_case)) {
                tel.error = dummy.error;
                audit_writer.close();
                write_arm_json(stderr, tel);
                std::fputc('\n', stderr);
                return 3;
            }
        }
        const auto t0 = SteadyClock::now();
        tel.emit_step_fp = want_fp;
        tel.success = run_gpu_traj_solve(
            cs.loader.traj_api(), cs.traj_ws, case_id, n, route,
            rtol, atol, y0.data(), t_grid, bctx, side_mut, sys,
            rodas_ws, exp_ws, traj.data(), tel, audit_ptr, is_cal_case);
        tel.seconds = static_cast<double>(elapsed_ns(t0)) * 1e-9;
        mosaic_work_counters td_w{};
        cs.destroy(tel.teardown_ns, td_w);
    }

    audit_writer.close();
    if (audit_writer.has_io_error()) {
        tel.success = false;
        tel.status = 3;
        tel.error = "audit_ledger write failed";
    }
    if (tel.success) {
        tel.traj_sha256 = detail_sha256::compute_traj_sha256(
            n, kOutputs, tel.counters.accepted_steps, traj.data());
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
