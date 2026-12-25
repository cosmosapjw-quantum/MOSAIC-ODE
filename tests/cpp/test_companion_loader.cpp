#include "mosaic_ode/companion_loader.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mosaic_ode;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

namespace {

struct CallbackSpy {
    int rhs_calls{0};
    int jvp_calls{0};
    int banded_calls{0};
    int dense_calls{0};
};

mosaic_status spy_rhs(void *ctx, double, const double *y, size_t n, double *out) {
    auto *spy = static_cast<CallbackSpy *>(ctx);
    ++spy->rhs_calls;
    for (size_t i = 0; i < n; ++i) {
        out[i] = -3.0 * y[i] + 0.5 * y[(i + 1) % n];
    }
    return MOSAIC_OK;
}

mosaic_status spy_jvp(
    void *ctx, double, const double *, const double *v, size_t n, double *out) {
    auto *spy = static_cast<CallbackSpy *>(ctx);
    ++spy->jvp_calls;
    for (size_t i = 0; i < n; ++i) {
        out[i] = -3.0 * v[i] + 0.5 * v[(i + 1) % n];
    }
    return MOSAIC_OK;
}

mosaic_status spy_banded(
    void *ctx, double, const double *, size_t n, size_t lb, size_t ub, double *band) {
    auto *spy = static_cast<CallbackSpy *>(ctx);
    ++spy->banded_calls;
    const size_t jw = lb + ub + 1;
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < jw; ++k) band[i * jw + k] = 0.0;
        band[i * jw + lb] = -2.0;
        if (i > 0 && lb >= 1) band[i * jw + (lb - 1)] = 1.0;
        if (i + 1 < n && ub >= 1) band[i * jw + (lb + 1)] = 1.0;
    }
    return MOSAIC_OK;
}

mosaic_status spy_dense(void *ctx, double, const double *, size_t n, double *jac) {
    auto *spy = static_cast<CallbackSpy *>(ctx);
    ++spy->dense_calls;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            jac[i * n + j] = (i == j) ? -5.0 : ((j == (i + 1) % n) ? 1.0 : 0.0);
        }
    }
    return MOSAIC_OK;
}

double dot(const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

}  // namespace

int main() try {
    // 1. WorkModelColdGate checks
    {
        mosaic_capabilities_result_v2 caps{};
        caps.status = MOSAIC_OK;
        caps.gpu_cowork_eligible = 1;
        caps.shadow_probe_eligible = 1;
        caps.eligible_route_mask = 1u << MOSAIC_ROUTE_RODAS5P_BANDED;

        const TimeRange cpu{1.0e6, 1.2e6};
        const TimeRange gpu{2.0e5, 3.0e5};
        // Cold init dominates -> CpuOnly.
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 512, RhsCostSpec::moderate(), cpu, gpu, 1.5e9, false) ==
              CompanionTier::CpuOnly);
        // Amortized / already loaded -> FastCuda.
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 512, RhsCostSpec::moderate(), cpu, gpu, 1.5e9, true) ==
              CompanionTier::FastCuda);
        // Small cold init fits within 0.8 * cpu.lower_ns -> FastCuda.
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 512, RhsCostSpec::moderate(), cpu, gpu, 4.9e5, false) ==
              CompanionTier::FastCuda);
        // Exact boundary > 0.8 -> CpuOnly.
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 512, RhsCostSpec::moderate(), cpu, gpu, 5.1e5, false) ==
              CompanionTier::CpuOnly);
        // prefer_libtorch -> LibTorchCuda.
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 512, RhsCostSpec::moderate(), cpu, gpu, 1.0e5, false, true) ==
              CompanionTier::LibTorchCuda);
        // Invalid / ineligible caps, dim == 0, invalid ranges, negative/NaN cold_init -> CpuOnly.
        auto bad_caps = caps;
        bad_caps.gpu_cowork_eligible = 0;
        CHECK(WorkModelColdGate::decide_cold_tier(
                  bad_caps, 512, RhsCostSpec::moderate(), cpu, gpu, 0.0, true) ==
              CompanionTier::CpuOnly);
        bad_caps = caps;
        bad_caps.status = MOSAIC_PERMISSION_DENIED;
        CHECK(WorkModelColdGate::decide_cold_tier(
                  bad_caps, 512, RhsCostSpec::moderate(), cpu, gpu, 0.0, true) ==
              CompanionTier::CpuOnly);
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 0, RhsCostSpec::moderate(), cpu, gpu, 0.0, true) ==
              CompanionTier::CpuOnly);
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 512, RhsCostSpec::moderate(), {0.0, 1.0}, gpu, 0.0, true) ==
              CompanionTier::CpuOnly);
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 512, RhsCostSpec::moderate(), cpu, {3.0, 2.0}, 0.0, true) ==
              CompanionTier::CpuOnly);
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 512, RhsCostSpec::moderate(), cpu, gpu, -1.0, false) ==
              CompanionTier::CpuOnly);
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 512, RhsCostSpec::moderate(), cpu, gpu,
                  std::numeric_limits<double>::quiet_NaN(), false) ==
              CompanionTier::CpuOnly);
        // Small-cheap guard (dim <= 8, cheap RHS) -> CpuOnly.
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 2, RhsCostSpec::cheap(), cpu, gpu, 0.0, true) ==
              CompanionTier::CpuOnly);
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 8, RhsCostSpec::cheap(), cpu, gpu, 0.0, true) ==
              CompanionTier::CpuOnly);
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 8, RhsCostSpec::moderate(), cpu, gpu, 0.0, true) ==
              CompanionTier::FastCuda);
        CHECK(WorkModelColdGate::decide_cold_tier(
                  caps, 9, RhsCostSpec::cheap(), cpu, gpu, 0.0, true) ==
              CompanionTier::FastCuda);
    }

    // 2. CompanionLoader: CpuOnly zero dlopen, missing explicit path, LibTorchCuda fallback,
    //    and MOSAIC_CUDA_FAST_LIB fail-closed.
    {
        CompanionLoader loader;
        mosaic_work_counters w{};
        CHECK(!loader.is_loaded());
        CHECK(loader.load_if_beneficial(CompanionTier::CpuOnly, w) == CompanionTier::CpuOnly);
        CHECK(w.fallbacks == 0);
        CHECK(w.cuda_sync_ns == 0);
        CHECK(!loader.is_loaded());

        CHECK(loader.load_if_beneficial(
                  CompanionTier::FastCuda, w,
                  "/nonexistent/path/libmosaic_cuda_fast_missing.so") == CompanionTier::CpuOnly);
        CHECK(w.fallbacks == 1);
        CHECK(w.cuda_sync_ns > 0);
        CHECK(!loader.is_loaded());
        CHECK(loader.api() == nullptr);
        CHECK(loader.last_error()[0] != '\0');

        CHECK(loader.load_if_beneficial(CompanionTier::LibTorchCuda, w) ==
              CompanionTier::CpuOnly);
        CHECK(w.fallbacks == 2);
        CHECK(std::strstr(loader.last_error(), "M10R-N04/N05") != nullptr);

        // Fail-closed MOSAIC_CUDA_FAST_LIB override (restored via RAII).
        struct EnvGuard {
            bool had{false};
            std::string prev;
            EnvGuard() {
                if (const char *v = std::getenv("MOSAIC_CUDA_FAST_LIB")) {
                    had = true;
                    prev = v;
                }
            }
            ~EnvGuard() {
                if (had) setenv("MOSAIC_CUDA_FAST_LIB", prev.c_str(), 1);
                else unsetenv("MOSAIC_CUDA_FAST_LIB");
            }
        } env_guard;
        CHECK(setenv("MOSAIC_CUDA_FAST_LIB", "/nonexistent/does_not_exist.so", 1) == 0);
        const auto sync_before = w.cuda_sync_ns;
        CHECK(loader.load_if_beneficial(CompanionTier::FastCuda, w) == CompanionTier::CpuOnly);
        CHECK(w.fallbacks == 3);
        CHECK(w.cuda_sync_ns > sync_before);
        CHECK(!loader.is_loaded());
        CHECK(std::strstr(loader.last_error(), "does_not_exist.so") != nullptr);
    }

    // 3. build_orthogonal_probe_basis for dim = 1, 512, 2048, 4096
    for (size_t dim : {size_t{1}, size_t{512}, size_t{2048}, size_t{4096}}) {
        std::vector<double> v1(dim, 0.0), v2(dim, 0.0);
        CHECK(build_orthogonal_probe_basis(dim, 0x123456789abcdef0ULL + dim, v1.data(), v2.data()) ==
              MOSAIC_OK);
        const double n1 = std::sqrt(dot(v1, v1));
        CHECK(std::abs(n1 - 1.0) < 1.0e-14);
        if (dim == 1) {
            CHECK(v1[0] == 1.0 && v2[0] == 0.0);
        } else {
            const double n2 = std::sqrt(dot(v2, v2));
            const double ip = dot(v1, v2);
            CHECK(std::abs(n2 - 1.0) < 1.0e-14);
            CHECK(std::abs(ip) < 1.0e-14);
        }
    }
    CHECK(build_orthogonal_probe_basis(0, 1, nullptr, nullptr) == MOSAIC_INVALID_ARGUMENT);

    // 4. evaluate_probe_jw / evaluate_probe_basis_jw permission and accounting checks
    {
        const size_t dim = 8;
        std::vector<double> y(dim, 1.0), v1(dim), v2(dim), w1(dim), w2(dim);
        std::vector<double> ys(dim), fs(dim), jac(dim * dim);
        CHECK(build_orthogonal_probe_basis(dim, 42, v1.data(), v2.data()) == MOSAIC_OK);

        CallbackSpy spy{};
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = dim;
        sys.is_autonomous = 1;
        sys.rhs = spy_rhs;
        sys.jvp = spy_jvp;
        sys.jacobian_dense = spy_dense;

        mosaic_solver_options_v2 opts{};
        mosaic_default_solver_options_v2(&opts);

        // FORBIDDEN: 0 callbacks
        opts.derivative_policy = MOSAIC_DERIV_FORBIDDEN;
        mosaic_work_counters w{};
        CHECK(evaluate_probe_jw(sys, &spy, opts, 0.0, y.data(), nullptr, v1.data(), dim,
                                ys.data(), fs.data(), jac.data(), jac.size(), w, w1.data()) ==
              MOSAIC_PERMISSION_DENIED);
        CHECK(spy.rhs_calls == 0 && spy.jvp_calls == 0 && spy.banded_calls == 0 &&
              spy.dense_calls == 0);
        CHECK(w.rhs_evals == 0 && w.jvp_evals == 0 && w.jacobian_evals == 0 && w.fd_rhs_evals == 0);

        // PROVIDED_ONLY prefers JVP
        opts.derivative_policy = MOSAIC_DERIV_PROVIDED_ONLY;
        CHECK(evaluate_probe_jw(sys, &spy, opts, 0.0, y.data(), nullptr, v1.data(), dim,
                                ys.data(), fs.data(), jac.data(), jac.size(), w, w1.data()) ==
              MOSAIC_OK);
        CHECK(spy.jvp_calls == 1 && spy.dense_calls == 0 && w.jvp_evals == 1);

        // PROVIDED_ONLY banded fallback charges jacobian_evals ONCE for pair
        spy = {};
        w = {};
        sys.jvp = nullptr;
        sys.has_banded_structure = 1;
        sys.lower_bandwidth = 1;
        sys.upper_bandwidth = 1;
        sys.jacobian_banded = spy_banded;
        CHECK(evaluate_probe_basis_jw(sys, &spy, opts, 0.0, y.data(), nullptr, v1.data(),
                                      v2.data(), dim, ys.data(), fs.data(), jac.data(), jac.size(),
                                      w, w1.data(), w2.data()) == MOSAIC_OK);
        CHECK(spy.banded_calls == 1 && spy.dense_calls == 0 && w.jacobian_evals == 1);
        for (size_t i = 0; i < dim; ++i) {
            const double expected = -2.0 * v1[i] + (i > 0 ? v1[i - 1] : 0.0) +
                                    (i + 1 < dim ? v1[i + 1] : 0.0);
            CHECK(std::abs(w1[i] - expected) < 1.0e-14);
        }

        // PROVIDED_ONLY dense fallback charges jacobian_evals ONCE for pair
        spy = {};
        w = {};
        sys.has_banded_structure = 0;
        sys.jacobian_banded = nullptr;
        CHECK(evaluate_probe_basis_jw(sys, &spy, opts, 0.0, y.data(), nullptr, v1.data(),
                                      v2.data(), dim, ys.data(), fs.data(), jac.data(), jac.size(),
                                      w, w1.data(), w2.data()) == MOSAIC_OK);
        CHECK(spy.dense_calls == 1 && w.jacobian_evals == 1);

        // PROVIDED_ONLY dense exceeding max_dense_dimension -> PERMISSION_DENIED, 0 callbacks
        spy = {};
        w = {};
        opts.max_dense_dimension = 4;
        CHECK(evaluate_probe_jw(sys, &spy, opts, 0.0, y.data(), nullptr, v1.data(), dim,
                                ys.data(), fs.data(), jac.data(), jac.size(), w, w1.data()) ==
              MOSAIC_PERMISSION_DENIED);
        CHECK(spy.dense_calls == 0 && w.jacobian_evals == 0);

        // ALLOW_FD with no provided derivative requires replay_safe_callbacks == 1
        spy = {};
        w = {};
        sys.jacobian_dense = nullptr;
        opts.derivative_policy = MOSAIC_DERIV_ALLOW_FD;
        opts.replay_safe_callbacks = 0;
        CHECK(evaluate_probe_jw(sys, &spy, opts, 0.0, y.data(), nullptr, v1.data(), dim,
                                ys.data(), fs.data(), nullptr, 0, w, w1.data()) ==
              MOSAIC_PERMISSION_DENIED);
        CHECK(spy.rhs_calls == 0 && w.fd_rhs_evals == 0);

        // ALLOW_FD with replay_safe_callbacks == 1 charges fd_rhs_evals and rhs_evals
        opts.replay_safe_callbacks = 1;
        CHECK(evaluate_probe_jw(sys, &spy, opts, 0.0, y.data(), nullptr, v1.data(), dim,
                                ys.data(), fs.data(), nullptr, 0, w, w1.data()) == MOSAIC_OK);
        CHECK(spy.rhs_calls == 2 && w.rhs_evals == 2 && w.fd_rhs_evals == 1);
        for (size_t i = 0; i < dim; ++i) {
            const double exact = -3.0 * v1[i] + 0.5 * v1[(i + 1) % dim];
            CHECK(std::abs(w1[i] - exact) < 1.0e-6);
        }
        // With precomputed f0, only 1 perturbed RHS eval is billed.
        spy = {};
        w = {};
        std::vector<double> f0(dim);
        CHECK(spy_rhs(&spy, 0.0, y.data(), dim, f0.data()) == MOSAIC_OK);
        spy.rhs_calls = 0;
        CHECK(evaluate_probe_jw(sys, &spy, opts, 0.0, y.data(), f0.data(), v1.data(), dim,
                                ys.data(), fs.data(), nullptr, 0, w, w1.data()) == MOSAIC_OK);
        CHECK(spy.rhs_calls == 1 && w.rhs_evals == 1 && w.fd_rhs_evals == 1);

        // Pairwise evaluate_probe_basis_jw with ALLOW_FD and f0 == nullptr:
        // 1 base RHS + 2 perturbed FD RHS = 3 rhs_evals, 2 fd_rhs_evals.
        spy = {};
        w = {};
        CHECK(evaluate_probe_basis_jw(sys, &spy, opts, 0.0, y.data(), nullptr, v1.data(),
                                      v2.data(), dim, ys.data(), fs.data(), nullptr, 0, w,
                                      w1.data(), w2.data()) == MOSAIC_OK);
        CHECK(spy.rhs_calls == 3 && w.rhs_evals == 3 && w.fd_rhs_evals == 2);
        for (size_t i = 0; i < dim; ++i) {
            const double ex1 = -3.0 * v1[i] + 0.5 * v1[(i + 1) % dim];
            const double ex2 = -3.0 * v2[i] + 0.5 * v2[(i + 1) % dim];
            CHECK(std::abs(w1[i] - ex1) < 1.0e-6);
            CHECK(std::abs(w2[i] - ex2) < 1.0e-6);
        }
    }

    std::printf("companion_loader tests PASSED\n");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
