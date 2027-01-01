#include "mosaic_ode/companion_loader.hpp"
#include "mosaic_ode/poly_backbone.hpp"
#include "mosaic_ode/trajectory_cuda_kernels.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mosaic_ode;

#define CHECK(x)                                                               \
    do {                                                                       \
        if (!(x)) {                                                            \
            std::fprintf(stderr, "CHECK FAILED at line %d: %s\n", __LINE__, #x); \
            throw std::runtime_error(#x);                                      \
        }                                                                      \
    } while (false)

namespace {

constexpr double kPi = 3.14159265358979323846;

struct EnvGuard {
    std::string name;
    bool had{false};
    std::string prev;
    explicit EnvGuard(const char *n) : name(n) {
        if (const char *v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    ~EnvGuard() {
        if (had) setenv(name.c_str(), prev.c_str(), 1);
        else unsetenv(name.c_str());
    }
};

struct BrusselatorCtx {
    std::size_t n_blocks{32};
    double alpha{0.02};
    double A{1.0};
    double B{3.0};
};

mosaic_status brusselator_rhs_cb(void *raw, double, const double *y, std::size_t, double *out) {
    const auto *c = static_cast<const BrusselatorCtx *>(raw);
    const std::size_t nb = c->n_blocks;
    const double dx = 1.0 / static_cast<double>(nb + 1u);
    const double coeff = c->alpha / (dx * dx);
    for (std::size_t i = 0; i < nb; ++i) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        const double ul = (i == 0u) ? 1.0 : y[2u * (i - 1u)];
        const double ur = (i + 1u == nb) ? 1.0 : y[2u * (i + 1u)];
        const double vl = (i == 0u) ? 3.0 : y[2u * (i - 1u) + 1u];
        const double vr = (i + 1u == nb) ? 3.0 : y[2u * (i + 1u) + 1u];
        out[2u * i] = c->A + u * u * v - (c->B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
        out[2u * i + 1u] = c->B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
    }
    return MOSAIC_OK;
}

mosaic_status brusselator_jac_banded_cb(
    void *raw, double, const double *y, std::size_t dim, std::size_t l, std::size_t u_bw,
    double *band) {
    const auto *c = static_cast<const BrusselatorCtx *>(raw);
    const std::size_t nb = c->n_blocks;
    const double dx = 1.0 / static_cast<double>(nb + 1u);
    const double coeff = c->alpha / (dx * dx);
    const std::size_t jw = l + u_bw + 1u;
    std::memset(band, 0, dim * jw * sizeof(double));
    auto set = [&](std::size_t r, std::size_t col, double val) {
        band[r * jw + (col + l - r)] = val;
    };
    for (std::size_t i = 0; i < nb; ++i) {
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
        if (i + 1u < nb) {
            set(ru, ru + 2u, coeff);
            set(rv, rv + 2u, coeff);
        }
    }
    return MOSAIC_OK;
}

mosaic_status erk2d_rhs_cb(void *raw, double, const double *y, std::size_t n, double *f) {
    const int side = *static_cast<const int *>(raw);
    const bool periodic = (n == static_cast<std::size_t>(side * side));
    const int stride = periodic ? 1 : 2;
    const double h2 = static_cast<double>((side + 1) * (side + 1));
    const double D_ac = 0.0025 * static_cast<double>(side * side) * 0.25;
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            const int k = (j * side + i) * stride;
            auto pt = [&](int x, int z, int pos) {
                if (periodic) {
                    x = (x % side + side) % side;
                    z = (z % side + side) % side;
                } else {
                    x = std::clamp(x, 0, side - 1);
                    z = std::clamp(z, 0, side - 1);
                }
                return y[(z * side + x) * stride + pos];
            };
            const double u = y[k];
            if (periodic) {
                const double lap = pt(i + 1, j, 0) + pt(i - 1, j, 0) +
                                   pt(i, j - 1, 0) + pt(i, j + 1, 0) - 4.0 * u;
                f[k] = D_ac * lap + u - u * u * u;
            } else {
                const double v = y[k + 1];
                const double lap_u = pt(i + 1, j, 0) + pt(i - 1, j, 0) +
                                     pt(i, j - 1, 0) + pt(i, j + 1, 0) - 4.0 * u;
                const double lap_v = pt(i + 1, j, 1) + pt(i - 1, j, 1) +
                                     pt(i, j - 1, 1) + pt(i, j + 1, 1) - 4.0 * v;
                f[k] = 2.0e-5 * h2 * lap_u - u * v * v + 0.03 * (1.0 - u);
                f[k + 1] = 1.0e-5 * h2 * lap_v + u * v * v - 0.092 * v;
            }
        }
    }
    return MOSAIC_OK;
}

std::vector<double> make_brusselator_ic(std::size_t n) {
    const std::size_t m = n / 2u;
    std::vector<double> y(n);
    for (std::size_t i = 0; i < m; ++i) {
        const double x = static_cast<double>(i + 1u) / static_cast<double>(m + 1u);
        y[2u * i] = 1.0 + std::sin(2.0 * kPi * x);
        y[2u * i + 1u] = 3.0;
    }
    return y;
}

std::vector<double> make_gray_scott_ic(int side) {
    std::vector<double> y(static_cast<std::size_t>(2 * side * side));
    for (int j = 0; j < side; ++j) {
        const double yy = static_cast<double>(j + 1) / static_cast<double>(side + 1) - 0.5;
        for (int i = 0; i < side; ++i) {
            const double xx = static_cast<double>(i + 1) / static_cast<double>(side + 1) - 0.5;
            const bool inside = (xx * xx + yy * yy) < (0.15 * 0.15);
            const std::size_t k = static_cast<std::size_t>(2 * (j * side + i));
            y[k] = inside ? 0.5 : 1.0;
            y[k + 1u] = inside ? 0.25 : 0.0;
        }
    }
    return y;
}

std::vector<double> make_allen_cahn_ic(int side) {
    std::vector<double> y(static_cast<std::size_t>(side * side));
    const double denom = 0.05 * std::sqrt(2.0);
    for (int j = 0; j < side; ++j) {
        const double yy = -1.0 + static_cast<double>(j + 1) * 2.0 / static_cast<double>(side);
        for (int i = 0; i < side; ++i) {
            const double xx = -1.0 + static_cast<double>(i + 1) * 2.0 / static_cast<double>(side);
            y[static_cast<std::size_t>(j * side + i)] =
                std::tanh((0.5 - std::sqrt(xx * xx + yy * yy)) / denom);
        }
    }
    return y;
}

std::vector<double> make_schedule(double t0, double t_end, std::size_t n_outputs) {
    std::vector<double> t(n_outputs);
    for (std::size_t j = 0; j < n_outputs; ++j) {
        t[j] = t0 + (t_end - t0) * (static_cast<double>(j) / static_cast<double>(n_outputs - 1u));
    }
    return t;
}

double max_abs_diff(const std::vector<double> &a, const std::vector<double> &b) {
    CHECK(a.size() == b.size());
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<double>::infinity();
        }
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

double run_cpu_rodas5p_traj(
    std::size_t n,
    const std::vector<double> &y0,
    const std::vector<double> &t_sched,
    double rtol,
    double atol,
    int controller_kind,
    std::vector<double> &traj_out,
    mosaic_work_counters *out_counters = nullptr) {
    BrusselatorCtx ctx{n / 2u, 0.02, 1.0, 3.0};
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = n;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1;
    sys.has_banded_structure = 1;
    sys.lower_bandwidth = 2u;
    sys.upper_bandwidth = 2u;
    sys.rhs = &brusselator_rhs_cb;
    sys.jacobian_banded = &brusselator_jac_banded_cb;

    AdaptiveStepConfig cfg{};
    cfg.rtol = rtol;
    cfg.atol = atol;
    cfg.max_attempts = 100000;
    cfg.controller = static_cast<StepControllerKind>(controller_kind);
    cfg.unclipped_dense_schedule = true;

    traj_out.assign(t_sched.size() * n, 0.0);
    std::memcpy(traj_out.data(), y0.data(), n * sizeof(double));

    const auto t0 = std::chrono::steady_clock::now();
    Rodas5pWorkspace ws;
    CHECK(ws.configure_schedule(Rodas5pBackend::Banded, sys, &ctx, MOSAIC_DERIV_PROVIDED_ONLY,
                                y0.data(), t_sched.data(), t_sched.size(), cfg) == MOSAIC_OK);
    std::size_t out_j = 1u;
    while (!ws.is_complete()) {
        SessionAdvance adv{};
        CHECK(ws.advance_one_step(100000, {}, &adv) == MOSAIC_OK);
        CHECK(adv == SessionAdvance::Checkpoint || adv == SessionAdvance::Complete);
        while (out_j < t_sched.size() && t_sched[out_j] <= ws.last_step_t1()) {
            CHECK(ws.next_output_via_dense(t_sched[out_j], traj_out.data() + out_j * n) == MOSAIC_OK);
            ++out_j;
        }
    }
    CHECK(out_j == t_sched.size());
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    if (out_counters != nullptr) *out_counters = ws.counters();
    return ms;
}

double run_cpu_rodas5p_fixed_traj(
    std::size_t n,
    const std::vector<double> &y0,
    double h,
    std::size_t steps,
    std::vector<double> &traj_out) {
    BrusselatorCtx ctx{n / 2u, 0.02, 1.0, 3.0};
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = n;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1;
    sys.has_banded_structure = 1;
    sys.lower_bandwidth = 2u;
    sys.upper_bandwidth = 2u;
    sys.rhs = &brusselator_rhs_cb;
    sys.jacobian_banded = &brusselator_jac_banded_cb;

    AdaptiveStepConfig cfg{};
    cfg.rtol = 1.0e-8;
    cfg.atol = 1.0e-10;
    cfg.max_attempts = 10000;

    traj_out.assign((steps + 1u) * n, 0.0);
    std::memcpy(traj_out.data(), y0.data(), n * sizeof(double));
    const auto t0 = std::chrono::steady_clock::now();
    Rodas5pWorkspace ws;
    CHECK(ws.configure(Rodas5pBackend::Banded, sys, &ctx, MOSAIC_DERIV_PROVIDED_ONLY,
                       y0.data(), 0.0, static_cast<double>(steps) * h, cfg) == MOSAIC_OK);
    for (std::size_t s = 1u; s <= steps; ++s) {
        CHECK(ws.step_fixed(h) == MOSAIC_OK);
        std::memcpy(traj_out.data() + s * n, ws.current_state(), n * sizeof(double));
    }
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

double run_cpu_erk2d_traj(
    int model_id,
    int method_id,
    int side,
    const std::vector<double> &y0,
    const std::vector<double> &t_sched,
    double rtol,
    double atol,
    int controller_kind,
    std::vector<double> &traj_out,
    mosaic_work_counters *out_counters = nullptr) {
    const std::size_t dim = (model_id == MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D)
                                ? static_cast<std::size_t>(2 * side * side)
                                : static_cast<std::size_t>(side * side);
    int side_mut = side;
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = dim;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1;
    sys.rhs = &erk2d_rhs_cb;

    AdaptiveStepConfig cfg{};
    cfg.rtol = rtol;
    cfg.atol = atol;
    cfg.max_attempts = 100000;
    cfg.controller = static_cast<StepControllerKind>(controller_kind);
    cfg.unclipped_dense_schedule = true;

    const auto method = (method_id == MOSAIC_TRAJ_METHOD_TSIT5)
                            ? ExplicitRkMethod::Tsit5
                            : ExplicitRkMethod::Dopri5;

    traj_out.assign(t_sched.size() * dim, 0.0);
    std::memcpy(traj_out.data(), y0.data(), dim * sizeof(double));

    const auto t0 = std::chrono::steady_clock::now();
    PersistentExplicitSession ws;
    CHECK(ws.configure(method, sys, &side_mut, y0.data(), t_sched.data(), t_sched.size(), cfg) ==
          MOSAIC_OK);
    std::size_t out_j = 1u;
    while (!ws.is_complete()) {
        SessionAdvance adv{};
        CHECK(ws.advance_one_step(100000, {}, &adv) == MOSAIC_OK);
        CHECK(adv == SessionAdvance::Checkpoint || adv == SessionAdvance::Complete);
        while (out_j < t_sched.size() && t_sched[out_j] <= ws.last_step_t1()) {
            CHECK(ws.next_output_via_dense(t_sched[out_j], traj_out.data() + out_j * dim) == MOSAIC_OK);
            ++out_j;
        }
    }
    CHECK(out_j == t_sched.size());
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    if (out_counters != nullptr) *out_counters = ws.counters();
    return ms;
}

mosaic_traj_rodas5p_config make_rodas_cfg(
    std::size_t n, std::size_t n_outputs, double rtol, double atol, int controller_kind) {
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
    c.max_attempts = 100000;
    c.flags = MOSAIC_TRAJ_FLAG_NONE;
    c.controller_kind = controller_kind;
    return c;
}

mosaic_traj_erk2d_config make_erk_cfg(
    int model_id, int method_id, int side, std::size_t n_outputs,
    double rtol, double atol, int controller_kind) {
    mosaic_traj_erk2d_config c{};
    c.model_id = model_id;
    c.method_id = method_id;
    c.side = side;
    c.controller_kind = controller_kind;
    c.dim = (model_id == MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D)
                ? static_cast<std::size_t>(2 * side * side)
                : static_cast<std::size_t>(side * side);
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
    c.max_attempts = 100000;
    c.flags = MOSAIC_TRAJ_FLAG_NONE;
    return c;
}

}  // namespace

int main(int argc, char **argv) try {
    bool sanitizer_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
    }

    // 0. Native CompanionLoader discovery without env mutation + fail-closed override check.
    const mosaic_fast_cuda_traj_api_v1 *tapi = nullptr;
    CompanionLoader loader;
    {
        EnvGuard eg("MOSAIC_CUDA_FAST_LIB");
        CHECK(unsetenv("MOSAIC_CUDA_FAST_LIB") == 0);
        mosaic_work_counters lw{};
        const CompanionTier tier = loader.load_if_beneficial(CompanionTier::FastCuda, lw);
        CHECK(tier == CompanionTier::FastCuda);
        CHECK(loader.is_loaded());
        CHECK(loader.api() != nullptr);
        CHECK(loader.pde_api() != nullptr);
        CHECK(loader.vector_api() != nullptr);
        CHECK(loader.traj_api() != nullptr);
        tapi = loader.traj_api();
        std::printf("[discovery] auto_loaded=1 api=%p pde=%p vec=%p traj=%p sync_ns=%llu\n",
                    static_cast<const void *>(loader.api()),
                    static_cast<const void *>(loader.pde_api()),
                    static_cast<const void *>(loader.vector_api()),
                    static_cast<const void *>(loader.traj_api()),
                    static_cast<unsigned long long>(lw.cuda_sync_ns));

        // Verify M10P-N04 replaced slots 0..2 with JFNK hooks, M10Q-N03 promoted slot 3
        // to copy_audit_steps_host, and P06 populated handoff + step-fingerprint hooks,
        // leaving reserved[0..1] strictly zeroed.
        CHECK(tapi->jfnk_workspace_create != nullptr);
        CHECK(tapi->jfnk_workspace_destroy != nullptr);
        CHECK(tapi->jfnk_bdf_solve_host != nullptr);
        CHECK(tapi->copy_audit_steps_host != nullptr);
        CHECK(tapi->set_handoff_state_host != nullptr);
        CHECK(tapi->get_step_fingerprint_host != nullptr);
        for (int r = 0; r < 2; ++r) {
            CHECK(tapi->reserved[r] == nullptr);
        }

        // Verify explicit MOSAIC_CUDA_FAST_LIB override remains fail-closed.
        CompanionLoader bad_loader;
        CHECK(setenv("MOSAIC_CUDA_FAST_LIB", "/nonexistent/mosaic_missing_override.so", 1) == 0);
        mosaic_work_counters bw{};
        CHECK(bad_loader.load_if_beneficial(CompanionTier::FastCuda, bw) == CompanionTier::CpuOnly);
        CHECK(!bad_loader.is_loaded());
        CHECK(bad_loader.traj_api() == nullptr);
        CHECK(bw.fallbacks == 1u);
    }

    // 1. Negative ABI checks on mosaic_get_fast_cuda_traj_api_v1.
    {
        const char *lib_path = std::getenv("MOSAIC_CUDA_FAST_LIB");
        void *raw = dlopen(lib_path ? lib_path : "libmosaic_cuda_fast.so", RTLD_NOW | RTLD_LOCAL);
        CHECK(raw != nullptr);
        void *sym = dlsym(raw, "mosaic_get_fast_cuda_traj_api_v1");
        CHECK(sym != nullptr);
        mosaic_get_fast_cuda_traj_api_v1_fn get_api = nullptr;
        std::memcpy(&get_api, &sym, sizeof(get_api));
        CHECK(get_api(nullptr) == MOSAIC_INVALID_ARGUMENT);
        mosaic_fast_cuda_traj_api_v1 bad{};
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
        bad.abi_version = 99u;
        bad.struct_size = static_cast<uint32_t>(sizeof(bad));
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
        bad.abi_version = MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION;
        bad.struct_size = 8u;
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
        CHECK(tapi->library_abi_version() == MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION);
    }

    // 2. Create pre-allocated TrajectoryDeviceWorkspace.
    const std::size_t ws_max_rodas = 16384u;
    const std::size_t ws_max_erk = sanitizer_mode ? 16384u : 65536u;
    const std::size_t ws_max_out = 101u;
    mosaic_work_counters cw{};
    void *ws = nullptr;
    CHECK(tapi->workspace_create(ws_max_rodas, ws_max_erk, ws_max_out, &cw, &ws) == MOSAIC_OK);
    CHECK(ws != nullptr);
    const uint64_t fp0 = tapi->workspace_arena_fingerprint(ws);
    CHECK(fp0 != 0u);
    CHECK(tapi->workspace_is_pointer_stable(ws) == 1);
    std::printf("[workspace] fp=0x%llx create_sync_ns=%llu init_h2d=%llu\n",
                static_cast<unsigned long long>(fp0),
                static_cast<unsigned long long>(cw.cuda_sync_ns),
                static_cast<unsigned long long>(cw.cuda_h2d_bytes));

    const int n_warmup = 1;
    const int n_cpu_runs = sanitizer_mode ? 1 : 3;
    const int n_gpu_runs = sanitizer_mode ? 1 : 5;

    std::printf("\n| Case | Method | Dim | Outputs | CPU (ms) | GPU (ms) | Speedup | H2D | D2H | Launches | Coop/Blk | Acc/Rej | MaxDiff | BwdMax |\n");
    std::printf("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|\n");

    // 3. Brusselator 1D RODAS5P fixed-step parity (<= 1e-13).
    for (std::size_t n : {std::size_t{512}, std::size_t{2048}}) {
        const auto y0 = make_brusselator_ic(n);
        const std::size_t steps = 20u;
        const double h = 1.0e-3;
        const auto t_sched = make_schedule(0.0, static_cast<double>(steps) * h, steps + 1u);
        std::vector<double> traj_cpu, traj_gpu(t_sched.size() * n, 0.0);
        (void)run_cpu_rodas5p_fixed_traj(n, y0, h, steps, traj_cpu);
        auto cfg = make_rodas_cfg(n, t_sched.size(), 1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED);
        cfg.flags = MOSAIC_TRAJ_FLAG_FIXED_STEP;
        cfg.initial_step = h;
        mosaic_traj_stats st{};
        mosaic_work_counters w{};
        CHECK(tapi->rodas5p_brusselator_trajectory_host(
                  ws, &cfg, y0.data(), t_sched.data(), traj_gpu.data(), &st, &w) == MOSAIC_OK);
        const double diff = max_abs_diff(traj_gpu, traj_cpu);
        std::printf("[fixed_rodas5p] n=%zu steps=%zu h=%.1e diff=%.3e bwd_max=%.3e h2d=%llu d2h=%llu launches=%llu\n",
                    n, steps, h, diff, st.max_backward_error,
                    static_cast<unsigned long long>(st.h2d_count),
                    static_cast<unsigned long long>(st.d2h_count),
                    static_cast<unsigned long long>(st.launch_count));
        CHECK(st.h2d_count == 1u && st.d2h_count == 1u && st.launch_count == 1u);
        CHECK(st.fallback_triggered == 0);
        CHECK(st.max_backward_error <= 1.0e-11);
        CHECK(diff <= 1.0e-13);
        CHECK(tapi->workspace_is_pointer_stable(ws) == 1);
    }

    // 4. Brusselator 1D RODAS5P adaptive edge sizes (n=2, 258, 514) + PI controller check.
    for (std::size_t n : {std::size_t{2}, std::size_t{258}, std::size_t{514}}) {
        const auto y0 = make_brusselator_ic(n);
        const auto t_sched = make_schedule(0.0, 2.0, 101u);
        std::vector<double> traj_cpu, traj_gpu(t_sched.size() * n, 0.0);
        (void)run_cpu_rodas5p_traj(n, y0, t_sched, 1.0e-8, 1.0e-10,
                                   MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED, traj_cpu);
        auto cfg = make_rodas_cfg(n, t_sched.size(), 1.0e-8, 1.0e-10,
                                  MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED);
        mosaic_traj_stats st{};
        mosaic_work_counters w{};
        CHECK(tapi->rodas5p_brusselator_trajectory_host(
                  ws, &cfg, y0.data(), t_sched.data(), traj_gpu.data(), &st, &w) == MOSAIC_OK);
        const double diff = max_abs_diff(traj_gpu, traj_cpu);
        std::printf("[edge_rodas5p] n=%zu ctrl=%d diff=%.3e bwd_max=%.3e acc=%llu rej=%llu\n",
                    n, cfg.controller_kind, diff, st.max_backward_error,
                    static_cast<unsigned long long>(st.accepted_steps),
                    static_cast<unsigned long long>(st.rejected_steps));
        CHECK(st.h2d_count == 1u && st.d2h_count == 1u && st.launch_count == 1u);
        CHECK(st.fallback_triggered == 0 && st.max_backward_error <= 1.0e-11);
        CHECK(diff <= 1.0e-9);
    }
    // 4b. Dedicated PI controller (controller_kind=1) check against tight reference.
    {
        const std::size_t n = 514u;
        const auto y0 = make_brusselator_ic(n);
        const auto t_sched = make_schedule(0.0, 2.0, 101u);
        std::vector<double> traj_ref, traj_pi(t_sched.size() * n, 0.0);
        (void)run_cpu_rodas5p_traj(n, y0, t_sched, 1.0e-10, 1.0e-12,
                                   MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED, traj_ref);
        auto cfg = make_rodas_cfg(n, t_sched.size(), 1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PI);
        mosaic_traj_stats st{};
        mosaic_work_counters w{};
        CHECK(tapi->rodas5p_brusselator_trajectory_host(
                  ws, &cfg, y0.data(), t_sched.data(), traj_pi.data(), &st, &w) == MOSAIC_OK);
        const double diff = max_abs_diff(traj_pi, traj_ref);
        std::printf("[pi_ctrl_rodas5p] n=%zu ctrl=1 ref_diff=%.3e bwd_max=%.3e acc=%llu rej=%llu\n",
                    n, diff, st.max_backward_error,
                    static_cast<unsigned long long>(st.accepted_steps),
                    static_cast<unsigned long long>(st.rejected_steps));
        CHECK(st.h2d_count == 1u && st.d2h_count == 1u && st.launch_count == 1u);
        CHECK(st.fallback_triggered == 0 && st.max_backward_error <= 1.0e-11);
        CHECK(diff <= 1.0e-7);
    }

    // 5. Brusselator 1D RODAS5P adaptive 101-point parity + warm benchmark (512..16384).
    const std::vector<std::size_t> bruss_dims =
        sanitizer_mode
            ? std::vector<std::size_t>{512u, 2048u}
            : std::vector<std::size_t>{512u, 2048u, 4096u, 8192u, 16384u};
    for (std::size_t n : bruss_dims) {
        const auto y0 = make_brusselator_ic(n);
        const auto t_sched = make_schedule(0.0, 10.0, 101u);
        std::vector<double> traj_cpu, traj_gpu(t_sched.size() * n, 0.0);
        std::vector<double> cpu_times, gpu_times;
        for (int r = 0; r < n_cpu_runs; ++r) {
            cpu_times.push_back(run_cpu_rodas5p_traj(
                n, y0, t_sched, 1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED, traj_cpu));
        }
        auto cfg = make_rodas_cfg(n, t_sched.size(), 1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED);
        mosaic_traj_stats st{};
        mosaic_work_counters w_last{};
        for (int r = 0; r < n_warmup; ++r) {
            mosaic_work_counters ww{};
            CHECK(tapi->rodas5p_brusselator_trajectory_host(
                      ws, &cfg, y0.data(), t_sched.data(), traj_gpu.data(), &st, &ww) == MOSAIC_OK);
        }
        for (int r = 0; r < n_gpu_runs; ++r) {
            w_last = {};
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(tapi->rodas5p_brusselator_trajectory_host(
                      ws, &cfg, y0.data(), t_sched.data(), traj_gpu.data(), &st, &w_last) == MOSAIC_OK);
            gpu_times.push_back(std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count());
        }
        const double diff = max_abs_diff(traj_gpu, traj_cpu);
        const double c_ms = median_ms(cpu_times);
        const double g_ms = median_ms(gpu_times);
        std::printf("| Brusselator-1D | RODAS5P-PCR | %zu | %zu | %.3f | %.3f | %.2fx | %llu | %llu | %llu | %d/%d | %llu/%llu | %.3e | %.3e |\n",
                    n, t_sched.size(), c_ms, g_ms, c_ms / std::max(1.0e-9, g_ms),
                    static_cast<unsigned long long>(st.h2d_count),
                    static_cast<unsigned long long>(st.d2h_count),
                    static_cast<unsigned long long>(st.launch_count),
                    st.cooperative_launch, st.grid_blocks,
                    static_cast<unsigned long long>(st.accepted_steps),
                    static_cast<unsigned long long>(st.rejected_steps),
                    diff, st.max_backward_error);
        CHECK(st.h2d_count == 1u && st.d2h_count == 1u && st.launch_count == 1u);
        CHECK(w_last.cuda_kernel_launches == 1u);
        CHECK(w_last.cuda_h2d_bytes == (t_sched.size() + n) * sizeof(double));
        CHECK(w_last.cuda_d2h_bytes == 128u + (n + t_sched.size() * n) * sizeof(double));
        CHECK(w_last.cuda_sync_ns > 0u);
        CHECK(st.fallback_triggered == 0 && st.max_backward_error <= 1.0e-11);
        CHECK(diff <= 1.0e-9);
        CHECK(tapi->workspace_is_pointer_stable(ws) == 1);
    }

    // 6. Fault-injection test: mid-trajectory PCR failure -> real-LTE CPU fallback with wrms > 1.0 rejection!
    for (std::size_t n : {std::size_t{512}, std::size_t{2048}}) {
        const auto y0 = make_brusselator_ic(n);
        const auto t_sched = make_schedule(0.0, 10.0, 101u);
        std::vector<double> traj_ref, traj_fb(t_sched.size() * n, 0.0);
        (void)run_cpu_rodas5p_traj(n, y0, t_sched, 1.0e-8, 1.0e-10,
                                   MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED, traj_ref);
        auto cfg = make_rodas_cfg(n, t_sched.size(), 1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED);
        cfg.flags = MOSAIC_TRAJ_FLAG_INJECT_PCR_FAILURE;
        cfg.fault_inject_step = 5u;
        cfg.fault_inject_resume_h = 0.25;  // Intentionally oversized to force real wrms > 1.0 rejection!
        mosaic_traj_stats st{};
        mosaic_work_counters w{};
        CHECK(tapi->rodas5p_brusselator_trajectory_host(
                  ws, &cfg, y0.data(), t_sched.data(), traj_fb.data(), &st, &w) == MOSAIC_OK);
        const double diff = max_abs_diff(traj_fb, traj_ref);
        std::printf("[fault_inject] n=%zu fallback=%d reason=%d next_out=%llu cpu_acc=%llu cpu_rej=%llu diff=%.3e fallbacks=%llu h2d=%llu d2h=%llu launches=%llu\n",
                    n, st.fallback_triggered, st.fallback_reason,
                    static_cast<unsigned long long>(st.next_output_idx),
                    static_cast<unsigned long long>(st.cpu_fallback_steps),
                    static_cast<unsigned long long>(st.cpu_fallback_rejected_steps),
                    diff, static_cast<unsigned long long>(w.fallbacks),
                    static_cast<unsigned long long>(st.h2d_count),
                    static_cast<unsigned long long>(st.d2h_count),
                    static_cast<unsigned long long>(st.launch_count));
        CHECK(st.fallback_triggered == 1);
        CHECK(st.fallback_reason == MOSAIC_TRAJ_FALLBACK_INJECTED);
        CHECK(st.cpu_fallback_steps > 0u);
        CHECK(st.cpu_fallback_rejected_steps >= 1u);  // Must reject oversized step (wrms > 1.0)!
        CHECK(st.next_output_idx == t_sched.size());
        CHECK(w.fallbacks >= 1u);
        CHECK(w.rejected_steps >= st.cpu_fallback_rejected_steps);
        CHECK(st.h2d_count == 1u && st.d2h_count == 1u && st.launch_count == 1u);
        CHECK(st.max_backward_error <= 1.0e-11);
        CHECK(diff <= 1.0e-7);  // Zero false acceptances; matches reference cleanly to 101 outputs!
    }

    // 7. Gray-Scott 2D zero-Neumann (side = 16, 32, 64) DOPRI5 & TSIT5.
    for (int side : {16, 32, 64}) {
        const auto y0 = make_gray_scott_ic(side);
        const auto t_sched = make_schedule(0.0, 100.0, 101u);
        for (int method_id : {MOSAIC_TRAJ_METHOD_DOPRI5, MOSAIC_TRAJ_METHOD_TSIT5}) {
            const char *mname = (method_id == MOSAIC_TRAJ_METHOD_TSIT5) ? "TSIT5" : "DOPRI5";
            std::vector<double> traj_cpu, traj_gpu(t_sched.size() * y0.size(), 0.0);
            std::vector<double> cpu_times, gpu_times;
            for (int r = 0; r < n_cpu_runs; ++r) {
                cpu_times.push_back(run_cpu_erk2d_traj(
                    MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D, method_id, side, y0, t_sched,
                    1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED, traj_cpu));
            }
            auto cfg = make_erk_cfg(MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D, method_id, side,
                                    t_sched.size(), 1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED);
            mosaic_traj_stats st{};
            mosaic_work_counters w_last{};
            for (int r = 0; r < n_warmup; ++r) {
                mosaic_work_counters ww{};
                const mosaic_status rc = tapi->erk2d_trajectory_host(
                    ws, &cfg, y0.data(), t_sched.data(), traj_gpu.data(), &st, &ww);
                if (rc != MOSAIC_OK) {
                    std::fprintf(stderr, "ERK2D fail side=%d method=%s rc=%d fb=%d reason=%d t=%.6g h=%.3e acc=%llu rej=%llu wrms=%.3e next=%llu\n",
                                 side, mname, static_cast<int>(rc), st.fallback_triggered, st.fallback_reason,
                                 st.last_t, st.last_h,
                                 static_cast<unsigned long long>(st.accepted_steps),
                                 static_cast<unsigned long long>(st.rejected_steps),
                                 st.last_wrms,
                                 static_cast<unsigned long long>(st.next_output_idx));
                }
                CHECK(rc == MOSAIC_OK);
            }
            for (int r = 0; r < n_gpu_runs; ++r) {
                w_last = {};
                const auto t0 = std::chrono::steady_clock::now();
                CHECK(tapi->erk2d_trajectory_host(
                          ws, &cfg, y0.data(), t_sched.data(), traj_gpu.data(), &st, &w_last) == MOSAIC_OK);
                gpu_times.push_back(std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count());
            }
            const double diff = max_abs_diff(traj_gpu, traj_cpu);
            const double c_ms = median_ms(cpu_times);
            const double g_ms = median_ms(gpu_times);
            std::printf("| Gray-Scott-2D(s=%d) | %s | %zu | %zu | %.3f | %.3f | %.2fx | %llu | %llu | %llu | %d/%d | %llu/%llu | %.3e | 0 |\n",
                        side, mname, y0.size(), t_sched.size(), c_ms, g_ms,
                        c_ms / std::max(1.0e-9, g_ms),
                        static_cast<unsigned long long>(st.h2d_count),
                        static_cast<unsigned long long>(st.d2h_count),
                        static_cast<unsigned long long>(st.launch_count),
                        st.cooperative_launch, st.grid_blocks,
                        static_cast<unsigned long long>(st.accepted_steps),
                        static_cast<unsigned long long>(st.rejected_steps),
                        diff);
            CHECK(st.h2d_count == 1u && st.d2h_count == 1u && st.launch_count == 1u);
            CHECK(w_last.cuda_kernel_launches == 1u);
            CHECK(w_last.cuda_h2d_bytes == (t_sched.size() + y0.size()) * sizeof(double));
            CHECK(w_last.cuda_d2h_bytes == 128u + (y0.size() + t_sched.size() * y0.size()) * sizeof(double));
            CHECK(w_last.cuda_sync_ns > 0u);
            CHECK(diff <= 1.0e-9);
            CHECK(tapi->workspace_is_pointer_stable(ws) == 1);
        }
    }

    // 8. Allen-Cahn 2D periodic (side = 16, 32, 64, 128) DOPRI5 & TSIT5 + odd side=17 check.
    const std::vector<int> ac_sides = sanitizer_mode ? std::vector<int>{16, 17, 32, 64}
                                                     : std::vector<int>{16, 17, 32, 64, 128};
    for (int side : ac_sides) {
        const auto y0 = make_allen_cahn_ic(side);
        const double t_end = (side == 17) ? 1.0 : 10.0;
        const auto t_sched = make_schedule(0.0, t_end, 101u);
        for (int method_id : {MOSAIC_TRAJ_METHOD_DOPRI5, MOSAIC_TRAJ_METHOD_TSIT5}) {
            if (side == 17 && method_id == MOSAIC_TRAJ_METHOD_TSIT5) continue;
            const char *mname = (method_id == MOSAIC_TRAJ_METHOD_TSIT5) ? "TSIT5" : "DOPRI5";
            std::vector<double> traj_cpu, traj_gpu(t_sched.size() * y0.size(), 0.0);
            std::vector<double> cpu_times, gpu_times;
            for (int r = 0; r < n_cpu_runs; ++r) {
                cpu_times.push_back(run_cpu_erk2d_traj(
                    MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D, method_id, side, y0, t_sched,
                    1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED, traj_cpu));
            }
            auto cfg = make_erk_cfg(MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D, method_id, side,
                                    t_sched.size(), 1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED);
            mosaic_traj_stats st{};
            mosaic_work_counters w_last{};
            for (int r = 0; r < n_warmup; ++r) {
                mosaic_work_counters ww{};
                const mosaic_status rc = tapi->erk2d_trajectory_host(
                    ws, &cfg, y0.data(), t_sched.data(), traj_gpu.data(), &st, &ww);
                if (rc != MOSAIC_OK) {
                    std::fprintf(stderr, "ERK2D fail side=%d method=%s rc=%d fb=%d reason=%d t=%.6g h=%.3e acc=%llu rej=%llu wrms=%.3e next=%llu\n",
                                 side, mname, static_cast<int>(rc), st.fallback_triggered, st.fallback_reason,
                                 st.last_t, st.last_h,
                                 static_cast<unsigned long long>(st.accepted_steps),
                                 static_cast<unsigned long long>(st.rejected_steps),
                                 st.last_wrms,
                                 static_cast<unsigned long long>(st.next_output_idx));
                }
                CHECK(rc == MOSAIC_OK);
            }
            for (int r = 0; r < n_gpu_runs; ++r) {
                w_last = {};
                const auto t0 = std::chrono::steady_clock::now();
                CHECK(tapi->erk2d_trajectory_host(
                          ws, &cfg, y0.data(), t_sched.data(), traj_gpu.data(), &st, &w_last) == MOSAIC_OK);
                gpu_times.push_back(std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count());
            }
            const double diff = max_abs_diff(traj_gpu, traj_cpu);
            const double c_ms = median_ms(cpu_times);
            const double g_ms = median_ms(gpu_times);
            std::printf("| Allen-Cahn-2D(s=%d) | %s | %zu | %zu | %.3f | %.3f | %.2fx | %llu | %llu | %llu | %d/%d | %llu/%llu | %.3e | 0 |\n",
                        side, mname, y0.size(), t_sched.size(), c_ms, g_ms,
                        c_ms / std::max(1.0e-9, g_ms),
                        static_cast<unsigned long long>(st.h2d_count),
                        static_cast<unsigned long long>(st.d2h_count),
                        static_cast<unsigned long long>(st.launch_count),
                        st.cooperative_launch, st.grid_blocks,
                        static_cast<unsigned long long>(st.accepted_steps),
                        static_cast<unsigned long long>(st.rejected_steps),
                        diff);
            CHECK(st.h2d_count == 1u && st.d2h_count == 1u && st.launch_count == 1u);
            CHECK(w_last.cuda_kernel_launches == 1u);
            CHECK(w_last.cuda_h2d_bytes == (t_sched.size() + y0.size()) * sizeof(double));
            CHECK(w_last.cuda_d2h_bytes == 128u + (y0.size() + t_sched.size() * y0.size()) * sizeof(double));
            CHECK(w_last.cuda_sync_ns > 0u);
            CHECK(diff <= 1.0e-9);
            CHECK(tapi->workspace_is_pointer_stable(ws) == 1);
        }
    }

    // 9. Boundary check: Allen-Cahn side=256 (dim=65536 = MOSAIC_TRAJ_MAX_DIM_ERK2D), short t_end.
    if (!sanitizer_mode) {
        const int side = 256;
        const auto y0 = make_allen_cahn_ic(side);
        const auto t_sched = make_schedule(0.0, 0.2, 11u);
        std::vector<double> traj_cpu, traj_gpu(t_sched.size() * y0.size(), 0.0);
        const double c_ms = run_cpu_erk2d_traj(
            MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D, MOSAIC_TRAJ_METHOD_DOPRI5, side, y0, t_sched,
            1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED, traj_cpu);
        auto cfg = make_erk_cfg(MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D, MOSAIC_TRAJ_METHOD_DOPRI5, side,
                                t_sched.size(), 1.0e-8, 1.0e-10, MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED);
        mosaic_traj_stats st{};
        mosaic_work_counters w{};
        CHECK(tapi->erk2d_trajectory_host(
                  ws, &cfg, y0.data(), t_sched.data(), traj_gpu.data(), &st, &w) == MOSAIC_OK);
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(tapi->erk2d_trajectory_host(
                  ws, &cfg, y0.data(), t_sched.data(), traj_gpu.data(), &st, &w) == MOSAIC_OK);
        const double g_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
        const double diff = max_abs_diff(traj_gpu, traj_cpu);
        std::printf("| Allen-Cahn-2D(s=256) | DOPRI5 | %zu | %zu | %.3f | %.3f | %.2fx | %llu | %llu | %llu | %d/%d | %llu/%llu | %.3e | 0 |\n",
                    y0.size(), t_sched.size(), c_ms, g_ms, c_ms / std::max(1.0e-9, g_ms),
                    static_cast<unsigned long long>(st.h2d_count),
                    static_cast<unsigned long long>(st.d2h_count),
                    static_cast<unsigned long long>(st.launch_count),
                    st.cooperative_launch, st.grid_blocks,
                    static_cast<unsigned long long>(st.accepted_steps),
                    static_cast<unsigned long long>(st.rejected_steps),
                    diff);
        CHECK(st.h2d_count == 1u && st.d2h_count == 1u && st.launch_count == 1u);
        CHECK(diff <= 1.0e-9);
    }

    CHECK(tapi->workspace_arena_fingerprint(ws) == fp0);
    CHECK(tapi->workspace_is_pointer_stable(ws) == 1);
    mosaic_work_counters dw{};
    tapi->workspace_destroy(ws, &dw);
    std::printf("\n[DONE] pointer_stable=1 destroy_sync_ns=%llu\n",
                static_cast<unsigned long long>(dw.cuda_sync_ns));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
