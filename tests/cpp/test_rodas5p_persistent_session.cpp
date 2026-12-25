#include "mosaic_ode/poly_backbone.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#define MOSAIC_CHECK(cond)                                                                         \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "MOSAIC_CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<std::uint64_t> g_alloc_count{0};

struct AllocGuard {
    AllocGuard() noexcept {
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_release);
    }
    ~AllocGuard() noexcept {
        g_track_allocs.store(false, std::memory_order_release);
    }
    [[nodiscard]] std::uint64_t count() const noexcept {
        return g_alloc_count.load(std::memory_order_acquire);
    }
};

}  // namespace

#if defined(__SANITIZE_ADDRESS__)
#  define MOSAIC_HAS_ASAN 1
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define MOSAIC_HAS_ASAN 1
#  else
#    define MOSAIC_HAS_ASAN 0
#  endif
#else
#  define MOSAIC_HAS_ASAN 0
#endif

#if !MOSAIC_HAS_ASAN
void *operator new(std::size_t size) {
    if (g_track_allocs.load(std::memory_order_acquire)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (size == 0) size = 1;
    void *p = std::malloc(size);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void *operator new[](std::size_t size) { return ::operator new(size); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }
#endif

namespace {

using namespace mosaic_ode;

struct CallbackCounter {
    std::uint64_t rhs_calls{0};
    std::uint64_t jac_calls{0};
    std::size_t N{32};
    double alpha{0.02};
    double A{1.0};
    double B{3.0};
};

mosaic_status brusselator_rhs(void *raw, double, const double *y, std::size_t, double *out) {
    auto *c = static_cast<CallbackCounter *>(raw);
    ++c->rhs_calls;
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
    auto *c = static_cast<CallbackCounter *>(raw);
    ++c->jac_calls;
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

struct KapsCtx {
    double lambda{1000.0};
    std::uint64_t rhs_calls{0};
    std::uint64_t jac_calls{0};
};

mosaic_status kaps_rhs(void *raw, double, const double *y, std::size_t, double *out) {
    auto *c = static_cast<KapsCtx *>(raw);
    ++c->rhs_calls;
    out[0] = -(c->lambda + 2.0) * y[0] + c->lambda * y[1] * y[1];
    out[1] = y[0] - y[1] - y[1] * y[1];
    return MOSAIC_OK;
}

mosaic_status kaps_jac_dense(void *raw, double, const double *y, std::size_t, double *J) {
    auto *c = static_cast<KapsCtx *>(raw);
    ++c->jac_calls;
    J[0] = -(c->lambda + 2.0);
    J[1] = 2.0 * c->lambda * y[1];
    J[2] = 1.0;
    J[3] = -1.0 - 2.0 * y[1];
    return MOSAIC_OK;
}

mosaic_status riccati_rhs(void *, double, const double *y, std::size_t, double *out) {
    out[0] = y[0] * y[0];
    return MOSAIC_OK;
}

mosaic_status riccati_jac(void *, double, const double *y, std::size_t, double *J) {
    J[0] = 2.0 * y[0];
    return MOSAIC_OK;
}

void test_brusselator_persistent_schedule_vs_reconfigure() {
    constexpr std::size_t N = 32;
    constexpr std::size_t dim = 2 * N;
    constexpr double kPi = 3.14159265358979323846;

    std::vector<double> y0(dim);
    for (std::size_t i = 0; i < N; ++i) {
        const double x = static_cast<double>(i + 1) / static_cast<double>(N + 1);
        y0[2 * i] = 1.0 + std::sin(2.0 * kPi * x);
        y0[2 * i + 1] = 3.0;
    }
    std::vector<double> schedule(101);
    for (std::size_t k = 0; k <= 100; ++k) {
        schedule[k] = static_cast<double>(k) * 0.1;
    }

    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = dim;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1;
    sys.has_banded_structure = 1;
    sys.lower_bandwidth = 2;
    sys.upper_bandwidth = 2;
    sys.rhs = brusselator_rhs;
    sys.jacobian_banded = brusselator_jac_banded;

    AdaptiveStepConfig cfg{};
    cfg.rtol = 1.0e-6;
    cfg.atol = 1.0e-8;
    cfg.max_attempts = 100000;

    // Baseline: 100x configure() + solve_to_end()
    CallbackCounter base_ctx{0, 0, N};
    std::vector<double> y_base = y0;
    std::uint64_t base_facts = 0;
    std::uint64_t base_rhs = 0;
    Rodas5pWorkspace w_base;
    for (std::size_t k = 1; k <= 100; ++k) {
        MOSAIC_CHECK(w_base.configure(
                         Rodas5pBackend::Banded, sys, &base_ctx, MOSAIC_DERIV_PROVIDED_ONLY,
                         y_base.data(), schedule[k - 1], schedule[k], cfg) == MOSAIC_OK);
        MOSAIC_CHECK(w_base.solve_to_end() == MOSAIC_OK);
        std::memcpy(y_base.data(), w_base.current_state(), dim * sizeof(double));
        base_facts += w_base.counters().linear_factorizations;
        base_rhs += w_base.counters().rhs_evals;
    }

    // Persistent: 1x configure_schedule() + 100x advance_to() with zero heap allocations
    CallbackCounter pers_ctx{0, 0, N};
    Rodas5pWorkspace w_pers;
    MOSAIC_CHECK(w_pers.configure_schedule(
                     Rodas5pBackend::Banded, sys, &pers_ctx, MOSAIC_DERIV_PROVIDED_ONLY,
                     y0.data(), schedule.data(), schedule.size(), cfg) == MOSAIC_OK);
    {
        AllocGuard guard;
        for (std::size_t k = 1; k <= 100; ++k) {
            SessionAdvance adv{};
            MOSAIC_CHECK(w_pers.advance_to(schedule[k], 100000, {}, &adv) == MOSAIC_OK);
            MOSAIC_CHECK(w_pers.checkpoint().t == schedule[k]);
            MOSAIC_CHECK(adv == (k == 100 ? SessionAdvance::Complete : SessionAdvance::Checkpoint));
        }
#if !MOSAIC_HAS_ASAN
        MOSAIC_CHECK(guard.count() == 0);
#endif
    }
    double max_diff = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double d = std::abs(w_pers.checkpoint().y[i] - y_base[i]);
        if (d > max_diff) max_diff = d;
    }
    std::fprintf(stderr,
                 "Brusselator64 base_facts=%llu pers_facts=%llu base_rhs=%llu pers_rhs=%llu max_diff=%.3e\n",
                 static_cast<unsigned long long>(base_facts),
                 static_cast<unsigned long long>(w_pers.counters().linear_factorizations),
                 static_cast<unsigned long long>(base_rhs),
                 static_cast<unsigned long long>(w_pers.counters().rhs_evals),
                 max_diff);
    MOSAIC_CHECK(max_diff < 5.0e-5);
    MOSAIC_CHECK(w_pers.counters().linear_factorizations < base_facts);
    MOSAIC_CHECK(w_pers.counters().rhs_evals < base_rhs);
    MOSAIC_CHECK(w_pers.is_complete());
}

void test_kaps_persistent_and_dense_order() {
    KapsCtx ctx{1000.0};
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = 2;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1;
    sys.rhs = kaps_rhs;
    sys.jacobian_dense = kaps_jac_dense;

    const double y0[2]{1.0, 1.0};
    const double sched[5]{0.0, 0.25, 0.5, 0.75, 1.0};
    AdaptiveStepConfig cfg{};
    cfg.rtol = 1.0e-8;
    cfg.atol = 1.0e-10;
    Rodas5pWorkspace w;
    MOSAIC_CHECK(w.configure_schedule(
                     Rodas5pBackend::Dense, sys, &ctx, MOSAIC_DERIV_PROVIDED_ONLY,
                     y0, sched, 5, cfg) == MOSAIC_OK);
    for (int k = 1; k <= 4; ++k) {
        SessionAdvance adv{};
        MOSAIC_CHECK(w.advance_to(sched[k], 100000, {}, &adv) == MOSAIC_OK);
        const double t = sched[k];
        const double e0 = std::abs(w.current_state()[0] - std::exp(-2.0 * t));
        const double e1 = std::abs(w.current_state()[1] - std::exp(-t));
        MOSAIC_CHECK(e0 < 1.0e-6 && e1 < 1.0e-6);
    }

    // Order-4 global (O(h^5) local, degree-4) dense output verification on scalar y'=y^2, y(0)=0.5
    mosaic_system_vtable_v2 rsys{};
    rsys.abi_version = MOSAIC_ODE_ABI_VERSION;
    rsys.dimension = 1;
    rsys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    rsys.is_autonomous = 1;
    rsys.rhs = riccati_rhs;
    rsys.jacobian_dense = riccati_jac;
    const double ry0[1]{0.5};
    double err_h1 = 0.0, err_h2 = 0.0;
    for (int lvl = 0; lvl < 2; ++lvl) {
        const double h = (lvl == 0) ? 0.1 : 0.05;
        Rodas5pWorkspace rw;
        MOSAIC_CHECK(rw.configure(
                         Rodas5pBackend::Dense, rsys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY,
                         ry0, 0.0, h, cfg) == MOSAIC_OK);
        double v0 = 0.0, vhalf = 0.0, v1 = 0.0;
        MOSAIC_CHECK(rw.evaluate_dense(0.5, &vhalf) == MOSAIC_INVALID_ARGUMENT);
        MOSAIC_CHECK(rw.step_fixed(h) == MOSAIC_OK);
        {
            AllocGuard guard;
            MOSAIC_CHECK(rw.evaluate_dense(0.0, &v0) == MOSAIC_OK);
            MOSAIC_CHECK(rw.evaluate_dense(0.5, &vhalf) == MOSAIC_OK);
            MOSAIC_CHECK(rw.evaluate_dense(1.0, &v1) == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
            MOSAIC_CHECK(guard.count() == 0);
#endif
        }
        MOSAIC_CHECK(rw.evaluate_dense(-0.1, &v0) == MOSAIC_INVALID_ARGUMENT);
        MOSAIC_CHECK(rw.evaluate_dense(1.1, &v0) == MOSAIC_INVALID_ARGUMENT);
        MOSAIC_CHECK(rw.evaluate_dense(0.5, nullptr) == MOSAIC_INVALID_ARGUMENT);
        MOSAIC_CHECK(std::abs(v0 - 0.5) < 1.0e-15);
        MOSAIC_CHECK(std::abs(v1 - rw.current_state()[0]) < 1.0e-15);
        const double exact_mid = 1.0 / (2.0 - 0.5 * h);
        if (lvl == 0) err_h1 = std::abs(vhalf - exact_mid);
        else err_h2 = std::abs(vhalf - exact_mid);
    }
    const double order = std::log2(err_h1 / err_h2);
    std::fprintf(stderr, "RODAS5P dense_H local order=%.3f (err1=%.3e err2=%.3e)\n", order, err_h1, err_h2);
    MOSAIC_CHECK(order >= 4.5);

    // Rejected/yielded attempt invalidates evaluate_dense() rather than returning corrupted stages.
    {
        AdaptiveStepConfig tight = cfg;
        tight.rtol = 1.0e-12;
        tight.atol = 1.0e-14;
        tight.initial_step = 0.05;
        Rodas5pWorkspace rw;
        const double rsched[3]{0.0, 0.25, 0.5};
        MOSAIC_CHECK(rw.configure_schedule(
                         Rodas5pBackend::Dense, rsys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY,
                         ry0, rsched, 3, tight) == MOSAIC_OK);
        MOSAIC_CHECK(rw.step_fixed(0.01) == MOSAIC_OK);
        double probe = 0.0;
        MOSAIC_CHECK(rw.evaluate_dense(0.5, &probe) == MOSAIC_OK);
        // Trigger a rejected trial + Yield via attempt_quota=1 and overly large initial step.
        tight.initial_step = 0.25;
        MOSAIC_CHECK(rw.configure_schedule(
                         Rodas5pBackend::Dense, rsys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY,
                         ry0, rsched, 3, tight) == MOSAIC_OK);
        MOSAIC_CHECK(rw.step_fixed(1.0e-3) == MOSAIC_OK);
        MOSAIC_CHECK(rw.evaluate_dense(0.5, &probe) == MOSAIC_OK);
        SessionAdvance adv{};
        MOSAIC_CHECK(rw.advance_to(0.25, 1, {}, &adv) == MOSAIC_OK);
        MOSAIC_CHECK(adv == SessionAdvance::Yield);
        MOSAIC_CHECK(rw.evaluate_dense(0.5, &probe) == MOSAIC_INVALID_ARGUMENT);
    }
}

void test_negative_guards_zero_callbacks() {
    KapsCtx ctx{10.0};
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = 2;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1;
    sys.rhs = kaps_rhs;
    sys.jacobian_dense = kaps_jac_dense;

    const double y0[2]{1.0, 1.0};
    const double good_sched[3]{0.0, 0.5, 1.0};
    const double bad_sched[3]{0.0, 0.5, 0.5};
    AdaptiveStepConfig cfg{};
    Rodas5pWorkspace w;

    MOSAIC_CHECK(w.configure_schedule(
                     Rodas5pBackend::Dense, sys, &ctx, MOSAIC_DERIV_FORBIDDEN,
                     y0, good_sched, 3, cfg) == MOSAIC_PERMISSION_DENIED);
    MOSAIC_CHECK(w.configure_schedule(
                     Rodas5pBackend::Dense, sys, &ctx, MOSAIC_DERIV_PROVIDED_ONLY,
                     y0, bad_sched, 3, cfg) == MOSAIC_INVALID_ARGUMENT);
    MOSAIC_CHECK(w.configure_schedule(
                     Rodas5pBackend::Dense, sys, &ctx, MOSAIC_DERIV_PROVIDED_ONLY,
                     y0, good_sched, 1, cfg) == MOSAIC_INVALID_ARGUMENT);
    MOSAIC_CHECK(ctx.rhs_calls == 0 && ctx.jac_calls == 0);

    SessionEpochs ep{1, 0, 0, 0};
    MOSAIC_CHECK(w.configure_schedule(
                     Rodas5pBackend::Dense, sys, &ctx, MOSAIC_DERIV_PROVIDED_ONLY,
                     y0, good_sched, 3, cfg, nullptr, ep) == MOSAIC_OK);
    SessionAdvance adv{};
    MOSAIC_CHECK(w.advance_to(0.5, 100, SessionEpochs{2, 0, 0, 0}, &adv) == MOSAIC_INVALID_ARGUMENT);
    MOSAIC_CHECK(w.advance_to(0.25, 100, ep, &adv) == MOSAIC_INVALID_ARGUMENT);
    MOSAIC_CHECK(ctx.rhs_calls == 0 && ctx.jac_calls == 0);

    // Re-configuring with plain configure() must clear stale schedule/epoch state.
    MOSAIC_CHECK(w.configure(
                     Rodas5pBackend::Dense, sys, &ctx, MOSAIC_DERIV_PROVIDED_ONLY,
                     y0, 0.0, 1.0, cfg) == MOSAIC_OK);
    MOSAIC_CHECK(w.advance_to(0.5, 100, ep, &adv) == MOSAIC_INVALID_ARGUMENT);
    MOSAIC_CHECK(w.advance_to(0.5, 100, {}, &adv) == MOSAIC_INVALID_ARGUMENT);
    MOSAIC_CHECK(ctx.rhs_calls == 0 && ctx.jac_calls == 0);
}

}  // namespace

int main() {
    test_brusselator_persistent_schedule_vs_reconfigure();
    test_kaps_persistent_and_dense_order();
    test_negative_guards_zero_callbacks();
    std::printf("rodas5p_persistent_session passed\n");
    return 0;
}
