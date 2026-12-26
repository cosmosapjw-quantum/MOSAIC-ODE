#include "mosaic_ode/poly_backbone.hpp"
#include "mosaic_ode/poly_session.hpp"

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

constexpr double kPi = 3.14159265358979323846;

// Degree-4 polynomial ODE: y' = 4*t^3 + 3*t^2 - 2*t + 1, exact y(t) = t^4 + t^3 - t^2 + t + 0.5
mosaic_status poly4_rhs(void *ctx, double t, const double *, std::size_t, double *out) {
    if (ctx != nullptr) {
        ++(*static_cast<std::uint64_t *>(ctx));
    }
    out[0] = 4.0 * t * t * t + 3.0 * t * t - 2.0 * t + 1.0;
    return MOSAIC_OK;
}
double poly4_exact(double t) {
    return t * t * t * t + t * t * t - t * t + t + 0.5;
}

// Harmonic oscillator: y0' = y1, y1' = -y0; exact (sin(t), cos(t))
mosaic_status osc_rhs(void *ctx, double, const double *y, std::size_t, double *out) {
    if (ctx != nullptr) {
        ++(*static_cast<std::uint64_t *>(ctx));
    }
    out[0] = y[1];
    out[1] = -y[0];
    return MOSAIC_OK;
}
mosaic_status osc_jac_dense(void *, double, const double *, std::size_t, double *J) {
    J[0] = 0.0;
    J[1] = 1.0;
    J[2] = -1.0;
    J[3] = 0.0;
    return MOSAIC_OK;
}

// Scalar blow-up Riccati: y' = y^2, y(0) = 0.5, exact y(t) = 1 / (2 - t)
mosaic_status blowup_rhs(void *, double, const double *y, std::size_t, double *out) {
    out[0] = y[0] * y[0];
    return MOSAIC_OK;
}
mosaic_status blowup_jac(void *, double, const double *y, std::size_t, double *J) {
    J[0] = 2.0 * y[0];
    return MOSAIC_OK;
}

// Brusselator-1D (N=16 -> dim=32, lower_bw = upper_bw = 2)
struct BrusselatorCtx {
    std::size_t N{16};
    double alpha{0.02};
    double A{1.0};
    double B{3.0};
};
mosaic_status bruss_rhs(void *raw, double, const double *y, std::size_t, double *out) {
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
mosaic_status bruss_jac_dense(void *raw, double, const double *y, std::size_t dim, double *J) {
    const auto *c = static_cast<const BrusselatorCtx *>(raw);
    const std::size_t N = c->N;
    const double dx = 1.0 / static_cast<double>(N + 1);
    const double coeff = c->alpha / (dx * dx);
    std::memset(J, 0, dim * dim * sizeof(double));
    auto set = [&](std::size_t r, std::size_t col, double val) { J[r * dim + col] = val; };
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
mosaic_status bruss_jac_banded(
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

// Van der Pol oscillator (stiff when mu = 100, 1000)
mosaic_status vdp_rhs(void *raw, double, const double *y, std::size_t, double *out) {
    const double mu = *static_cast<const double *>(raw);
    out[0] = y[1];
    out[1] = mu * ((1.0 - y[0] * y[0]) * y[1] - y[0]);
    return MOSAIC_OK;
}
mosaic_status vdp_jac(void *raw, double, const double *y, std::size_t, double *J) {
    const double mu = *static_cast<const double *>(raw);
    J[0] = 0.0;
    J[1] = 1.0;
    J[2] = mu * (-2.0 * y[0] * y[1] - 1.0);
    J[3] = mu * (1.0 - y[0] * y[0]);
    return MOSAIC_OK;
}

// Smooth switching stiffness ODE: y' = -lambda(t) * (y - sin(t)) + cos(t)
// lambda(t) = 1.0 for t < 2.0, 200.0 for t >= 2.0 (exact solution y(t) = sin(t))
mosaic_status event_y0(void *, double, const double *y, std::size_t, double *out) {
    *out = y[0];
    return MOSAIC_OK;
}
mosaic_status event_blowup_2(void *, double, const double *y, std::size_t, double *out) {
    *out = y[0] - 2.0;
    return MOSAIC_OK;
}

mosaic_status synthetic_multi_root_dense(void *, double theta, double *y_out) noexcept {
    // y(t) = sin(2*pi*t) on [0, 1.75] -> strictly interior roots at t = 0.5 (-), 1.0 (+), 1.5 (-)
    const double t = theta * 1.75;
    y_out[0] = std::sin(2.0 * kPi * t);
    return MOSAIC_OK;
}

int fake_probe_stiff_always(void *, std::uint64_t, double *out_res) noexcept {
    *out_res = 0.0;
    return 1;  // Regime::Stiff
}

// Piecewise stiff->nonstiff ODE: y' = -lambda(t) * (y - sin(t)) + cos(t), exact y(t) = sin(t)
mosaic_status piecewise_stiff_rhs(void *, double t, const double *y, std::size_t, double *out) {
    const double lam = (t < 3.0) ? 200.0 : 1.0;
    out[0] = -lam * (y[0] - std::sin(t)) + std::cos(t);
    return MOSAIC_OK;
}
mosaic_status piecewise_stiff_jac(void *, double t, const double *, std::size_t, double *J) {
    J[0] = (t < 3.0) ? -200.0 : -1.0;
    return MOSAIC_OK;
}
mosaic_status piecewise_stiff_dt(void *, double t, const double *, std::size_t, double *out) {
    const double lam = (t < 3.0) ? 200.0 : 1.0;
    out[0] = lam * std::cos(t) - std::sin(t);
    return MOSAIC_OK;
}

mosaic_status event_tangent_dense(void *, double theta, double *y_out) noexcept {
    // g(t) = (t - 0.5)^2 on [0, 1.0]: tangential even-multiplicity zero at exact grid node theta=0.5
    y_out[0] = (theta - 0.5) * (theta - 0.5);
    return MOSAIC_OK;
}
mosaic_status event_endpoint_dense(void *, double theta, double *y_out) noexcept {
    // g(t) = theta - 1.0 on [0, 1.0]: exact rising root at theta = 1.0
    y_out[0] = theta - 1.0;
    return MOSAIC_OK;
}
mosaic_status event_nan(void *, double, const double *, std::size_t, double *out) {
    *out = std::numeric_limits<double>::quiet_NaN();
    return MOSAIC_OK;
}
mosaic_status event_term_at_10(void *, double t, const double *, std::size_t, double *out) {
    *out = t - 10.0;
    return MOSAIC_OK;
}
mosaic_status event_tiny_span_dense(void *, double theta, double *y_out) noexcept {
    // Linear from -1e-12 (theta=0) to +1e-8 (theta=1) -> smaller |f| is theta=0
    y_out[0] = -1.0e-12 + theta * (1.0e-8 + 1.0e-12);
    return MOSAIC_OK;
}

// ============================================================================
// Tests
// ============================================================================
void test_explicit_dense_output_dopri5_and_tsit5() {
    mosaic_system_vtable_v2 psys{};
    psys.abi_version = MOSAIC_ODE_ABI_VERSION;
    psys.dimension = 1;
    psys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    psys.is_autonomous = 0;
    psys.rhs = poly4_rhs;

    mosaic_system_vtable_v2 osys{};
    osys.abi_version = MOSAIC_ODE_ABI_VERSION;
    osys.dimension = 2;
    osys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    osys.is_autonomous = 1;
    osys.rhs = osc_rhs;

    for (ExplicitRkMethod method : {ExplicitRkMethod::Dopri5, ExplicitRkMethod::Tsit5}) {
        const char *name = (method == ExplicitRkMethod::Tsit5) ? "TSIT5" : "DOPRI5";

        // 1. Exact degree-4 polynomial accuracy + endpoint continuity + 0 extra RHS + 0 alloc
        std::uint64_t rhs_calls = 0;
        const double py0[1]{poly4_exact(0.0)};
        const double psched[2]{0.0, 1.0};
        AdaptiveStepConfig pcfg{};
        PersistentExplicitSession psess;
        MOSAIC_CHECK(psess.configure(method, psys, &rhs_calls, py0, psched, 2, pcfg) == MOSAIC_OK);
        double probe = 0.0;
        MOSAIC_CHECK(psess.evaluate_dense(0.5, &probe) == MOSAIC_INVALID_ARGUMENT);
        MOSAIC_CHECK(psess.step_fixed(1.0) == MOSAIC_OK);
        const std::uint64_t calls_after_step = rhs_calls;

        double max_poly_err = 0.0;
        {
            AllocGuard guard;
            double v0 = 0.0, v1 = 0.0;
            MOSAIC_CHECK(psess.evaluate_dense(0.0, &v0) == MOSAIC_OK);
            MOSAIC_CHECK(psess.evaluate_dense(1.0, &v1) == MOSAIC_OK);
            MOSAIC_CHECK(std::abs(v0 - poly4_exact(0.0)) <= 1.0e-15);
            MOSAIC_CHECK(std::abs(v1 - psess.current_state()[0]) <= 1.0e-15);
            for (int k = 1; k < 20; ++k) {
                const double th = static_cast<double>(k) / 20.0;
                double v = 0.0;
                MOSAIC_CHECK(psess.evaluate_dense(th, &v) == MOSAIC_OK);
                max_poly_err = std::max(max_poly_err, std::abs(v - poly4_exact(th)));
            }
#if !MOSAIC_HAS_ASAN
            MOSAIC_CHECK(guard.count() == 0);
#endif
        }
        MOSAIC_CHECK(rhs_calls == calls_after_step);
        std::printf("  [N01-A1] %s degree-4 dense max_err = %.3e\n", name, max_poly_err);
        MOSAIC_CHECK(max_poly_err <= 1.0e-13);

        // 2. Global order >= 4.0 on harmonic oscillator (cos(t), sin(t)) across interior points
        const double oy0[2]{0.0, 1.0};
        const double t_end = 2.0;
        double errs[3]{};
        const int nsteps[3]{8, 16, 32};
        for (int lvl = 0; lvl < 3; ++lvl) {
            PersistentExplicitSession osess;
            const double osched[2]{0.0, t_end};
            MOSAIC_CHECK(osess.configure(method, osys, nullptr, oy0, osched, 2, pcfg) == MOSAIC_OK);
            const double h = t_end / static_cast<double>(nsteps[lvl]);
            double max_e = 0.0;
            for (int s = 0; s < nsteps[lvl]; ++s) {
                const double t0 = osess.current_time();
                MOSAIC_CHECK(osess.step_fixed(h) == MOSAIC_OK);
                for (double th : {0.2, 0.37, 0.5, 0.73, 0.91}) {
                    double yo[2]{};
                    MOSAIC_CHECK(osess.evaluate_dense(th, yo) == MOSAIC_OK);
                    const double tq = t0 + th * h;
                    max_e = std::max(max_e, std::abs(yo[0] - std::sin(tq)));
                    max_e = std::max(max_e, std::abs(yo[1] - std::cos(tq)));
                }
            }
            errs[lvl] = max_e;
        }
        const double order = std::log2(errs[1] / errs[2]);
        std::printf("  [N01-A1] %s dense global order = %.3f (errs: %.3e, %.3e, %.3e)\n",
                    name, order, errs[0], errs[1], errs[2]);
        MOSAIC_CHECK(order >= 4.0);

        // 3. Rejected trial clears has_last_step_
        {
            AdaptiveStepConfig tight{};
            tight.rtol = 1.0e-12;
            tight.atol = 1.0e-14;
            tight.initial_step = 1.0;
            tight.unclipped_dense_schedule = true;
            PersistentExplicitSession rsess;
            const double rsched[3]{0.0, 1.0, 2.0};
            MOSAIC_CHECK(rsess.configure(method, osys, nullptr, oy0, rsched, 3, tight) == MOSAIC_OK);
            MOSAIC_CHECK(rsess.step_fixed(1.0e-2) == MOSAIC_OK);
            double yo[2]{};
            MOSAIC_CHECK(rsess.has_last_step());
            MOSAIC_CHECK(rsess.evaluate_dense(0.5, yo) == MOSAIC_OK);
            SessionAdvance adv{};
            MOSAIC_CHECK(rsess.advance_to(1.0, 1, {}, &adv) == MOSAIC_OK);
            MOSAIC_CHECK(adv == SessionAdvance::Yield);
            MOSAIC_CHECK(!rsess.has_last_step());
            MOSAIC_CHECK(rsess.evaluate_dense(0.5, yo) == MOSAIC_INVALID_ARGUMENT);
        }

        // 4. Unclipped schedule produces far fewer steps than clipped on smooth oscillator
        {
            std::vector<double> fine_sched(101);
            for (int k = 0; k <= 100; ++k) fine_sched[k] = static_cast<double>(k) * 0.05;
            AdaptiveStepConfig clipped_cfg{};
            clipped_cfg.rtol = 1.0e-5;
            clipped_cfg.atol = 1.0e-7;
            clipped_cfg.unclipped_dense_schedule = false;
            AdaptiveStepConfig unclipped_cfg = clipped_cfg;
            unclipped_cfg.unclipped_dense_schedule = true;

            PersistentExplicitSession c_sess, u_sess;
            MOSAIC_CHECK(c_sess.configure(method, osys, nullptr, oy0, fine_sched.data(), fine_sched.size(), clipped_cfg) == MOSAIC_OK);
            MOSAIC_CHECK(u_sess.configure(method, osys, nullptr, oy0, fine_sched.data(), fine_sched.size(), unclipped_cfg) == MOSAIC_OK);

            for (int k = 1; k <= 100; ++k) {
                SessionAdvance a{};
                MOSAIC_CHECK(c_sess.advance_to(fine_sched[k], 10000, {}, &a) == MOSAIC_OK);
            }
            std::size_t out_idx = 1;
            double max_dense_err = 0.0;
            {
                AllocGuard guard;
                while (!u_sess.is_complete()) {
                    SessionAdvance a{};
                    MOSAIC_CHECK(u_sess.advance_one_step(10000, {}, &a) == MOSAIC_OK);
                    while (out_idx < fine_sched.size() && fine_sched[out_idx] <= u_sess.last_step_t1()) {
                        double yo[2]{};
                        MOSAIC_CHECK(u_sess.next_output_via_dense(fine_sched[out_idx], yo) == MOSAIC_OK);
                        max_dense_err = std::max(max_dense_err, std::abs(yo[0] - std::sin(fine_sched[out_idx])));
                        max_dense_err = std::max(max_dense_err, std::abs(yo[1] - std::cos(fine_sched[out_idx])));
                        ++out_idx;
                    }
                }
#if !MOSAIC_HAS_ASAN
                MOSAIC_CHECK(guard.count() == 0);
#endif
            }
            MOSAIC_CHECK(out_idx == fine_sched.size());
            std::printf("  [N01-A1] %s clipped_rhs=%llu unclipped_rhs=%llu unclipped_max_err=%.3e\n",
                        name,
                        static_cast<unsigned long long>(c_sess.counters().rhs_evals),
                        static_cast<unsigned long long>(u_sess.counters().rhs_evals),
                        max_dense_err);
            MOSAIC_CHECK(u_sess.counters().rhs_evals < c_sess.counters().rhs_evals);
            MOSAIC_CHECK(max_dense_err < 1.0e-4);
        }
    }
}

void test_bdf_dense_output_orders_1_to_5() {
    mosaic_system_vtable_v2 osys{};
    osys.abi_version = MOSAIC_ODE_ABI_VERSION;
    osys.dimension = 2;
    osys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    osys.is_autonomous = 1;
    osys.rhs = osc_rhs;
    osys.jacobian_dense = osc_jac_dense;

    const double oy0[2]{0.0, 1.0};
    for (int q = 1; q <= 5; ++q) {
        double errs[2]{};
        const double hs[2]{0.08, 0.04};
        for (int lvl = 0; lvl < 2; ++lvl) {
            const double h = hs[lvl];
            BdfConfig cfg{};
            cfg.min_order = q;
            cfg.max_order = q;
            cfg.adaptive.rtol = 1.0e-12;
            cfg.adaptive.atol = 1.0e-14;
            BdfNordsieckWorkspace ws;
            MOSAIC_CHECK(ws.configure(osys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, oy0, 0.0, 1.0, cfg) == MOSAIC_OK);
            MOSAIC_CHECK(ws.bootstrap_fixed_order(q, h) == MOSAIC_OK);
            double probe[2]{};
            MOSAIC_CHECK(!ws.has_last_step());
            MOSAIC_CHECK(ws.evaluate_dense(0.5, probe) == MOSAIC_INVALID_ARGUMENT);
            const double t_before = ws.current_time();
            double y_before[2]{ws.current_state()[0], ws.current_state()[1]};
            MOSAIC_CHECK(ws.step_fixed_order(h) == MOSAIC_OK);

            double v0[2]{}, v1[2]{}, vm[2]{};
            {
                AllocGuard guard;
                MOSAIC_CHECK(ws.evaluate_dense(0.0, v0) == MOSAIC_OK);
                MOSAIC_CHECK(ws.evaluate_dense(0.37, vm) == MOSAIC_OK);
                MOSAIC_CHECK(ws.evaluate_dense(1.0, v1) == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
                MOSAIC_CHECK(guard.count() == 0);
#endif
            }
            MOSAIC_CHECK(std::abs(v0[0] - y_before[0]) < 1.0e-13);
            MOSAIC_CHECK(std::abs(v0[1] - y_before[1]) < 1.0e-13);
            MOSAIC_CHECK(std::abs(v1[0] - ws.current_state()[0]) <= 1.0e-15);
            MOSAIC_CHECK(std::abs(v1[1] - ws.current_state()[1]) <= 1.0e-15);
            const double tq = t_before + 0.37 * h;
            errs[lvl] = std::max(std::abs(vm[0] - std::sin(tq)), std::abs(vm[1] - std::cos(tq)));
        }
        const double local_order = std::log2(errs[0] / errs[1]);
        std::printf("  [N01-A1] BDF%d Nordsieck dense local order = %.3f (err1=%.3e err2=%.3e)\n",
                    q, local_order, errs[0], errs[1]);
        MOSAIC_CHECK(local_order >= static_cast<double>(q) + 0.7);

        // F6: Multi-step global order >= q across interior points on [0, 1.0]
        double g_errs[2]{};
        const int nsteps[2]{16, 32};
        for (int lvl = 0; lvl < 2; ++lvl) {
            const double h = 1.0 / static_cast<double>(nsteps[lvl]);
            BdfConfig cfg{};
            cfg.min_order = q;
            cfg.max_order = q;
            cfg.adaptive.rtol = 1.0e-12;
            cfg.adaptive.atol = 1.0e-14;
            BdfNordsieckWorkspace ws;
            MOSAIC_CHECK(ws.configure(osys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, oy0, 0.0, 2.0, cfg) == MOSAIC_OK);
            MOSAIC_CHECK(ws.bootstrap_fixed_order(q, h) == MOSAIC_OK);
            double max_ge = 0.0;
            for (int s = 0; s < nsteps[lvl]; ++s) {
                const double t0 = ws.current_time();
                MOSAIC_CHECK(ws.step_fixed_order(h) == MOSAIC_OK);
                for (double th : {0.2, 0.5, 0.8}) {
                    double ym[2]{};
                    MOSAIC_CHECK(ws.evaluate_dense(th, ym) == MOSAIC_OK);
                    const double tq = t0 + th * h;
                    max_ge = std::max(max_ge, std::abs(ym[0] - std::sin(tq)));
                    max_ge = std::max(max_ge, std::abs(ym[1] - std::cos(tq)));
                }
            }
            g_errs[lvl] = max_ge;
        }
        const double global_order = std::log2(g_errs[0] / g_errs[1]);
        std::printf("  [N01-A1] BDF%d Nordsieck dense global order = %.3f (g1=%.3e g2=%.3e)\n",
                    q, global_order, g_errs[0], g_errs[1]);
        MOSAIC_CHECK(global_order >= static_cast<double>(q) - 0.15);
    }

    // Also test BdfNordsieckWorkspace::configure_schedule + advance_to + unclipped dense output
    const double sched[6]{0.0, 0.5, 1.0, 1.5, 2.0, 2.5};
    BdfConfig bcfg{};
    bcfg.adaptive.rtol = 1.0e-7;
    bcfg.adaptive.atol = 1.0e-9;
    bcfg.adaptive.unclipped_dense_schedule = true;
    BdfNordsieckWorkspace ws;
    MOSAIC_CHECK(ws.configure_schedule(
                     osys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, oy0, sched, 6, bcfg) == MOSAIC_OK);
    std::size_t out_idx = 1;
    double max_e = 0.0;
    {
        AllocGuard guard;
        while (!ws.is_complete()) {
            SessionAdvance adv{};
            MOSAIC_CHECK(ws.advance_one_step(10000, {}, &adv) == MOSAIC_OK);
            while (out_idx < 6 && sched[out_idx] <= ws.last_step_t1()) {
                double yo[2]{};
                MOSAIC_CHECK(ws.next_output_via_dense(sched[out_idx], yo) == MOSAIC_OK);
                max_e = std::max(max_e, std::abs(yo[0] - std::sin(sched[out_idx])));
                max_e = std::max(max_e, std::abs(yo[1] - std::cos(sched[out_idx])));
                ++out_idx;
            }
        }
#if !MOSAIC_HAS_ASAN
        MOSAIC_CHECK(guard.count() == 0);
#endif
    }
    MOSAIC_CHECK(out_idx == 6 && max_e < 1.0e-5);

    // F6: AllocGuard around BdfNordsieckWorkspace::advance_to
    {
        BdfNordsieckWorkspace ws_adv;
        MOSAIC_CHECK(ws_adv.configure_schedule(
                         osys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, oy0, sched, 6, bcfg) == MOSAIC_OK);
        SessionAdvance adv{};
        AllocGuard guard;
        MOSAIC_CHECK(ws_adv.advance_to(2.5, 10000, {}, &adv) == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
        MOSAIC_CHECK(guard.count() == 0);
#endif
        MOSAIC_CHECK(adv == SessionAdvance::Complete);
    }
}

void test_rodas5p_backward_error_dense_and_banded() {
    BrusselatorCtx ctx{16, 0.02, 1.0, 3.0};
    constexpr std::size_t dim = 32;
    std::vector<double> y0(dim);
    for (std::size_t i = 0; i < ctx.N; ++i) {
        const double x = static_cast<double>(i + 1) / static_cast<double>(ctx.N + 1);
        y0[2 * i] = 1.0 + std::sin(2.0 * kPi * x);
        y0[2 * i + 1] = 3.0;
    }
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = dim;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1;
    sys.has_banded_structure = 1;
    sys.lower_bandwidth = 2;
    sys.upper_bandwidth = 2;
    sys.rhs = bruss_rhs;
    sys.jacobian_dense = bruss_jac_dense;
    sys.jacobian_banded = bruss_jac_banded;

    AdaptiveStepConfig cfg{};
    cfg.rtol = 1.0e-6;
    cfg.atol = 1.0e-8;
    for (Rodas5pBackend be : {Rodas5pBackend::Dense, Rodas5pBackend::Banded}) {
        Rodas5pWorkspace ws;
        MOSAIC_CHECK(ws.configure(be, sys, &ctx, MOSAIC_DERIV_PROVIDED_ONLY, y0.data(), 0.0, 1.0, cfg) == MOSAIC_OK);
        {
            AllocGuard guard;
            MOSAIC_CHECK(ws.solve_to_end() == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
            MOSAIC_CHECK(guard.count() == 0);
#endif
        }
        const double bwd = ws.last_backward_error();
        std::printf("  [N01-A1] RODAS5P backend=%d last_backward_error=%.3e\n",
                    static_cast<int>(be), bwd);
        MOSAIC_CHECK(bwd > 0.0 && bwd <= 1.0e-11);
    }
}

void test_brent_dekker_events_and_terminal_blowup() {
    // 1. Multiple roots in one step, directional filtering, chronological sorting, 0 alloc
    EventSpec multi_specs[2]{};
    multi_specs[0] = {event_y0, nullptr, +1, false, 1.0e-13};  // rising -> t = 1.0
    multi_specs[1] = {event_y0, nullptr, -1, false, 1.0e-13};  // falling -> t = 0.5, 1.5
    double scratch_a[1]{}, scratch_b[1]{};
    EventRecord recs[8]{};
    double states[8]{};
    std::size_t count = 0;
    bool term = false;
    double term_th = 1.0;
    {
        AllocGuard guard;
        MOSAIC_CHECK(find_step_events(
                         0.0, 1.75, 1, synthetic_multi_root_dense, nullptr,
                         multi_specs, 2, scratch_a, scratch_b,
                         recs, states, 8, &count, &term, &term_th, 8) == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
        MOSAIC_CHECK(guard.count() == 0);
#endif
    }
    MOSAIC_CHECK(!term && count == 3);
    MOSAIC_CHECK(recs[0].event_index == 1 && recs[0].direction_crossed == -1 && std::abs(recs[0].t - 0.5) <= 1.0e-13);
    MOSAIC_CHECK(recs[1].event_index == 0 && recs[1].direction_crossed == +1 && std::abs(recs[1].t - 1.0) <= 1.0e-13);
    MOSAIC_CHECK(recs[2].event_index == 1 && recs[2].direction_crossed == -1 && std::abs(recs[2].t - 1.5) <= 1.0e-13);

    // 2. Non-directional event + terminal truncation on blow-up Riccati y' = y^2, y(0) = 0.5
    //    Event y = 2.0 occurs at exact t = 1.5 (well before blow-up at t = 2.0).
    mosaic_system_vtable_v2 bsys{};
    bsys.abi_version = MOSAIC_ODE_ABI_VERSION;
    bsys.dimension = 1;
    bsys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    bsys.is_autonomous = 1;
    bsys.rhs = blowup_rhs;
    bsys.jacobian_dense = blowup_jac;

    EventSpec bspec{event_blowup_2, nullptr, +1, true, 1.0e-13};
    const double by0[1]{0.5};
    const double bsched[2]{0.0, 1.95};
    PolyAutoConfig bcfg{};
    bcfg.adaptive.rtol = 1.0e-12;
    bcfg.adaptive.atol = 1.0e-14;
    bcfg.regime_policy = MOSAIC_REGIME_AUTO;

    PolyAutoSession bsess;
    MOSAIC_CHECK(bsess.configure(
                     bsys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, by0, bsched, 2, bcfg, &bspec, 1) == MOSAIC_OK);
    SessionAdvance adv = SessionAdvance::Checkpoint;
    {
        AllocGuard guard;
        MOSAIC_CHECK(bsess.advance_to(1.95, 10000, {}, &adv) == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
        MOSAIC_CHECK(guard.count() == 0);
#endif
    }
    MOSAIC_CHECK(adv == SessionAdvance::Stopped);
    MOSAIC_CHECK(bsess.terminal_event_triggered());
    MOSAIC_CHECK(bsess.event_count() == 1);
    const double te_err = std::abs(bsess.checkpoint().t - 1.5);
    const double ye_err = std::abs(bsess.checkpoint().y[0] - 2.0);
    std::printf("  [N01-A2] Blow-up terminal event t=%.15f (err=%.3e) y=%.15f (err=%.3e)\n",
                bsess.checkpoint().t, te_err, bsess.checkpoint().y[0], ye_err);
    MOSAIC_CHECK(te_err <= 1.0e-10);
    MOSAIC_CHECK(ye_err <= 1.0e-10);
    double dummy = 0.0;
    MOSAIC_CHECK(bsess.evaluate_dense(0.5, &dummy) == MOSAIC_INVALID_ARGUMENT);

    // F5: Tangential even-multiplicity zero at exact grid node, exact endpoint root,
    // tiny-span endpoint pick, and non-finite EventSpec::eval refusal.
    {
        EventSpec tang_specs[3]{
            {event_y0, nullptr, +1, false, 1.0e-13},
            {event_y0, nullptr, -1, false, 1.0e-13},
            {event_y0, nullptr, 0, false, 1.0e-13},
        };
        MOSAIC_CHECK(find_step_events(
                         0.0, 1.0, 1, event_tangent_dense, nullptr,
                         tang_specs, 3, scratch_a, scratch_b,
                         recs, states, 8, &count, &term, &term_th, 8) == MOSAIC_OK);
        MOSAIC_CHECK(count == 0 && !term);

        EventSpec ep_spec{event_y0, nullptr, +1, false, 1.0e-13};
        MOSAIC_CHECK(find_step_events(
                         0.0, 1.0, 1, event_endpoint_dense, nullptr,
                         &ep_spec, 1, scratch_a, scratch_b,
                         recs, states, 8, &count, &term, &term_th, 8) == MOSAIC_OK);
        MOSAIC_CHECK(count == 1 && !term && recs[0].direction_crossed == +1 &&
                     std::abs(recs[0].t - 1.0) <= 1.0e-15);

        // Tiny bracket span = 1e-14 <= eff_t_tol picks smaller |f| endpoint (theta=0).
        MOSAIC_CHECK(find_step_events(
                         0.0, 1.0e-14, 1, event_tiny_span_dense, nullptr,
                         &ep_spec, 1, scratch_a, scratch_b,
                         recs, states, 8, &count, &term, &term_th, 1) == MOSAIC_OK);
        MOSAIC_CHECK(count == 1 && recs[0].t == 0.0 && std::abs(recs[0].g_val) <= 1.0e-12);

        EventSpec nan_spec{event_nan, nullptr, 0, false, 1.0e-13};
        MOSAIC_CHECK(find_step_events(
                         0.0, 1.0, 1, event_endpoint_dense, nullptr,
                         &nan_spec, 1, scratch_a, scratch_b,
                         recs, states, 8, &count, &term, &term_th, 4) == MOSAIC_NUMERICAL_FAILURE);
    }

    // F2: max_recorded_events=2 overflows with 3 non-terminal crossings, yet terminal event MUST fire!
    {
        mosaic_system_vtable_v2 osys{};
        osys.abi_version = MOSAIC_ODE_ABI_VERSION;
        osys.dimension = 2;
        osys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        osys.is_autonomous = 1;
        osys.rhs = osc_rhs;
        osys.jacobian_dense = osc_jac_dense;

        EventSpec evs[2]{
            {event_y0, nullptr, 0, false, 1.0e-13},
            {event_term_at_10, nullptr, +1, true, 1.0e-13},
        };
        const double oy0[2]{0.0, 1.0};
        const double osched[2]{0.0, 11.0};
        PolyAutoConfig ocfg{};
        ocfg.max_recorded_events = 2;
        ocfg.adaptive.rtol = 1.0e-7;
        ocfg.adaptive.atol = 1.0e-9;
        PolyAutoSession osess;
        MOSAIC_CHECK(osess.configure(
                         osys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, oy0, osched, 2, ocfg, evs, 2) == MOSAIC_OK);
        SessionAdvance oadv{};
        {
            AllocGuard guard;
            MOSAIC_CHECK(osess.advance_to(11.0, 10000, {}, &oadv) == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
            MOSAIC_CHECK(guard.count() == 0);
#endif
        }
        MOSAIC_CHECK(oadv == SessionAdvance::Stopped);
        MOSAIC_CHECK(osess.terminal_event_triggered());
        MOSAIC_CHECK(!osess.is_complete());
        MOSAIC_CHECK(osess.event_count() == 2);
        MOSAIC_CHECK(osess.dropped_event_count() >= 2);
        MOSAIC_CHECK(std::abs(osess.terminal_event().t - 10.0) <= 1.0e-12);
        MOSAIC_CHECK(std::abs(osess.checkpoint().t - 10.0) <= 1.0e-12);
    }

    // F4: truncate_to_event clears completed_ = false across all 3 sub-solvers.
    {
        mosaic_system_vtable_v2 osys{};
        osys.abi_version = MOSAIC_ODE_ABI_VERSION;
        osys.dimension = 2;
        osys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        osys.is_autonomous = 1;
        osys.rhs = osc_rhs;
        osys.jacobian_dense = osc_jac_dense;
        const double oy0[2]{0.0, 1.0};
        const double osched[2]{0.0, 0.5};
        const double y_mid[2]{std::sin(0.25), std::cos(0.25)};
        SessionAdvance adv_t{};

        PersistentExplicitSession es;
        AdaptiveStepConfig ecfg{};
        MOSAIC_CHECK(es.configure(ExplicitRkMethod::Dopri5, osys, nullptr, oy0, osched, 2, ecfg) == MOSAIC_OK);
        MOSAIC_CHECK(es.advance_to(0.5, 1000, {}, &adv_t) == MOSAIC_OK && es.is_complete());
        MOSAIC_CHECK(es.truncate_to_event(0.25, y_mid) == MOSAIC_OK);
        MOSAIC_CHECK(es.is_stopped() && !es.is_complete());
        MOSAIC_CHECK(es.advance_to(0.5, 1000, {}, &adv_t) == MOSAIC_OK && adv_t == SessionAdvance::Stopped);

        Rodas5pWorkspace rs;
        MOSAIC_CHECK(rs.configure_schedule(
                         Rodas5pBackend::Dense, osys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY,
                         oy0, osched, 2, ecfg) == MOSAIC_OK);
        MOSAIC_CHECK(rs.advance_to(0.5, 1000, {}, &adv_t) == MOSAIC_OK && rs.is_complete());
        MOSAIC_CHECK(rs.truncate_to_event(0.25, y_mid) == MOSAIC_OK);
        MOSAIC_CHECK(rs.is_stopped() && !rs.is_complete());
        MOSAIC_CHECK(rs.advance_to(0.5, 1000, {}, &adv_t) == MOSAIC_OK && adv_t == SessionAdvance::Stopped);

        BdfNordsieckWorkspace bs;
        BdfConfig bcfg_t{};
        bcfg_t.adaptive = ecfg;
        MOSAIC_CHECK(bs.configure_schedule(
                         osys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, oy0, osched, 2, bcfg_t) == MOSAIC_OK);
        MOSAIC_CHECK(bs.advance_to(0.5, 1000, {}, &adv_t) == MOSAIC_OK && bs.is_complete());
        MOSAIC_CHECK(bs.truncate_to_event(0.25, y_mid) == MOSAIC_OK);
        MOSAIC_CHECK(bs.is_stopped() && !bs.is_complete());
        MOSAIC_CHECK(bs.advance_to(0.5, 1000, {}, &adv_t) == MOSAIC_OK && adv_t == SessionAdvance::Stopped);
    }
}

void test_poly_auto_session_vdp_switch_and_probe() {
    for (double mu : {100.0, 1000.0}) {
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = 2;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1;
        sys.rhs = vdp_rhs;
        sys.jacobian_dense = vdp_jac;

        const double y0[2]{2.0, 0.0};
        const double t_end = 10.0;
        const double sched[2]{0.0, t_end};
        EventSpec zero_cross{event_y0, nullptr, 0, false, 1.0e-13};

        PolyAutoConfig cfg{};
        cfg.regime_policy = MOSAIC_REGIME_AUTO;
        cfg.initial_explicit = ExplicitRkMethod::Tsit5;
        cfg.max_recorded_events = 128;
        cfg.adaptive.rtol = 1.0e-6;
        cfg.adaptive.atol = 1.0e-9;
        cfg.adaptive.max_attempts = 200000;

        PolyAutoSession auto_sess;
        MOSAIC_CHECK(auto_sess.configure(
                         sys, &mu, MOSAIC_DERIV_PROVIDED_ONLY, y0, sched, 2, cfg, &zero_cross, 1) == MOSAIC_OK);
        SessionAdvance adv{};
        {
            AllocGuard guard;
            MOSAIC_CHECK(auto_sess.advance_to(t_end, 200000, {}, &adv) == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
            MOSAIC_CHECK(guard.count() == 0);
#endif
        }
        MOSAIC_CHECK(adv == SessionAdvance::Complete && auto_sess.is_complete());
        MOSAIC_CHECK(auto_sess.regime_switches() >= 1);
        MOSAIC_CHECK(auto_sess.active_method() == AutoActiveMethod::Rodas5pDense);

        // Compare against pure RODAS5P reference at tighter tolerance
        AdaptiveStepConfig ref_cfg{};
        ref_cfg.rtol = 1.0e-9;
        ref_cfg.atol = 1.0e-11;
        ref_cfg.max_attempts = 200000;
        Rodas5pWorkspace ref_ws;
        MOSAIC_CHECK(ref_ws.configure(Rodas5pBackend::Dense, sys, &mu, MOSAIC_DERIV_PROVIDED_ONLY,
                                      y0, 0.0, t_end, ref_cfg) == MOSAIC_OK);
        MOSAIC_CHECK(ref_ws.solve_to_end() == MOSAIC_OK);

        const double e0 = std::abs(auto_sess.current_state()[0] - ref_ws.current_state()[0]);
        const double e1 = std::abs(auto_sess.current_state()[1] - ref_ws.current_state()[1]);
        std::printf("  [N01-A3] VdP mu=%.0f switches=%llu method=%d steps=%llu rhs=%llu err=(%.3e,%.3e) events=%zu\n",
                    mu,
                    static_cast<unsigned long long>(auto_sess.regime_switches()),
                    static_cast<int>(auto_sess.active_method()),
                    static_cast<unsigned long long>(auto_sess.checkpoint().accepted_steps),
                    static_cast<unsigned long long>(auto_sess.counters().rhs_evals),
                    e0, e1, auto_sess.event_count());
        MOSAIC_CHECK(e0 < 1.0e-3 && e1 < 5.0e-3);
        MOSAIC_CHECK(auto_sess.counters().rhs_evals > 0 && auto_sess.counters().jacobian_evals > 0);
        MOSAIC_CHECK(auto_sess.checkpoint().accepted_steps > 0);
        for (std::size_t ei = 0; ei < auto_sess.event_count(); ++ei) {
            if (ei > 0) {
                MOSAIC_CHECK(auto_sess.event(ei).t > auto_sess.event(ei - 1).t);
            }
            MOSAIC_CHECK(std::abs(auto_sess.event_state(ei)[0]) <= 1.0e-9);
        }
        if (mu == 100.0) {
            MOSAIC_CHECK(auto_sess.event_count() == 10);
        } else {
            MOSAIC_CHECK(auto_sess.event_count() >= 1);
        }
    }

    // F1: Verify dense output remains valid on the exact regime-switch step [last_t0_, last_t1_]
    // and interior target_time queries succeed across the switch step.
    {
        double mu = 100.0;
        mosaic_system_vtable_v2 vsys{};
        vsys.abi_version = MOSAIC_ODE_ABI_VERSION;
        vsys.dimension = 2;
        vsys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        vsys.is_autonomous = 1;
        vsys.rhs = vdp_rhs;
        vsys.jacobian_dense = vdp_jac;
        const double vy0[2]{2.0, 0.0};
        const double vsched[2]{0.0, 2.0};
        PolyAutoConfig vcfg{};
        vcfg.regime_policy = MOSAIC_REGIME_AUTO;
        vcfg.initial_explicit = ExplicitRkMethod::Tsit5;
        vcfg.adaptive.rtol = 1.0e-6;
        vcfg.adaptive.atol = 1.0e-9;
        PolyAutoSession vsess;
        MOSAIC_CHECK(vsess.configure(
                         vsys, &mu, MOSAIC_DERIV_PROVIDED_ONLY, vy0, vsched, 2, vcfg) == MOSAIC_OK);
        bool saw_switch_dense_ok = false;
        while (!vsess.is_complete()) {
            const AutoActiveMethod before = vsess.active_method();
            SessionAdvance vadv{};
            MOSAIC_CHECK(vsess.advance_one_step(10000, {}, &vadv) == MOSAIC_OK);
            const AutoActiveMethod after = vsess.active_method();
            if (vsess.has_last_step() && after != before) {
                saw_switch_dense_ok = true;
            }
            if (vsess.has_last_step()) {
                double ym[2]{};
                const double tmid = 0.5 * (vsess.last_step_t0() + vsess.last_step_t1());
                MOSAIC_CHECK(vsess.next_output_via_dense(tmid, ym) == MOSAIC_OK);
            }
        }
        MOSAIC_CHECK(vsess.regime_switches() >= 1 && saw_switch_dense_ok);
    }

    // F3: Piecewise stiff -> nonstiff return transition (lambda=200 on [0,3), lambda=1 on [3,25]).
    {
        mosaic_system_vtable_v2 ps_sys{};
        ps_sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        ps_sys.dimension = 1;
        ps_sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        ps_sys.is_autonomous = 0;
        ps_sys.rhs = piecewise_stiff_rhs;
        ps_sys.jacobian_dense = piecewise_stiff_jac;
        ps_sys.time_derivative = piecewise_stiff_dt;
        const double psy0[1]{0.0};
        const double pssched[2]{0.0, 25.0};
        PolyAutoConfig pscfg{};
        pscfg.regime_policy = MOSAIC_REGIME_AUTO;
        pscfg.initial_explicit = ExplicitRkMethod::Tsit5;
        pscfg.adaptive.rtol = 1.0e-5;
        pscfg.adaptive.atol = 1.0e-7;
        pscfg.nonstiff_dwell_steps = 10;
        pscfg.min_switch_dwell = 3;
        PolyAutoSession pssess;
        MOSAIC_CHECK(pssess.configure(
                         ps_sys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, psy0, pssched, 2, pscfg) == MOSAIC_OK);
        SessionAdvance psadv{};
        {
            AllocGuard guard;
            MOSAIC_CHECK(pssess.advance_to(25.0, 50000, {}, &psadv) == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
            MOSAIC_CHECK(guard.count() == 0);
#endif
        }
        MOSAIC_CHECK(psadv == SessionAdvance::Complete);
        std::printf("  [N01-A3] Piecewise stiff->nonstiff switches=%llu final_method=%d err=%.3e\n",
                    static_cast<unsigned long long>(pssess.regime_switches()),
                    static_cast<int>(pssess.active_method()),
                    std::abs(pssess.current_state()[0] - std::sin(25.0)));
        MOSAIC_CHECK(pssess.regime_switches() >= 2);
        MOSAIC_CHECK(pssess.active_method() == AutoActiveMethod::Tsit5);
        MOSAIC_CHECK(std::abs(pssess.current_state()[0] - std::sin(25.0)) < 1.0e-3);
    }

    // Optional NdShadowProbe hook triggers switch to BDF when proxy >= 0.5 and prefer_bdf_for_stiff=true
    mosaic_system_vtable_v2 osys{};
    osys.abi_version = MOSAIC_ODE_ABI_VERSION;
    osys.dimension = 2;
    osys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    osys.is_autonomous = 1;
    osys.rhs = osc_rhs;
    osys.jacobian_dense = osc_jac_dense;
    RegimeProbeHook hook{fake_probe_stiff_always, nullptr};
    PolyAutoConfig pcfg{};
    pcfg.prefer_bdf_for_stiff = true;
    pcfg.min_switch_dwell = 1;
    pcfg.adaptive.rtol = 1.0e-4;
    pcfg.adaptive.atol = 1.0e-6;
    pcfg.adaptive.initial_step = 0.05;  // proxy ~ 0.05 < 0.5 initially -> must ignore probe until h grows
    const double oy0[2]{0.0, 1.0};
    const double osched[2]{0.0, 3.0};
    PolyAutoSession psess;
    MOSAIC_CHECK(psess.configure(
                     osys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, oy0, osched, 2,
                     pcfg, nullptr, 0, nullptr, {}, hook) == MOSAIC_OK);
    SessionAdvance padv{};
    {
        AllocGuard guard;
        MOSAIC_CHECK(psess.advance_to(3.0, 10000, {}, &padv) == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
        MOSAIC_CHECK(guard.count() == 0);
#endif
    }
    MOSAIC_CHECK(padv == SessionAdvance::Complete);
    MOSAIC_CHECK(psess.regime_switches() >= 1);
    MOSAIC_CHECK(std::abs(psess.current_state()[0] - std::sin(3.0)) < 1.0e-2);

    // Nonstiff harmonic oscillator stays explicit with 0 false regime switches.
    {
        PolyAutoConfig nscfg{};
        nscfg.regime_policy = MOSAIC_REGIME_AUTO;
        nscfg.adaptive.rtol = 1.0e-5;
        nscfg.adaptive.atol = 1.0e-8;
        const double nssched[2]{0.0, 10.0};
        PolyAutoSession nssess;
        MOSAIC_CHECK(nssess.configure(
                         osys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, oy0, nssched, 2, nscfg) == MOSAIC_OK);
        SessionAdvance nsadv{};
        {
            AllocGuard guard;
            MOSAIC_CHECK(nssess.advance_to(10.0, 10000, {}, &nsadv) == MOSAIC_OK);
#if !MOSAIC_HAS_ASAN
            MOSAIC_CHECK(guard.count() == 0);
#endif
        }
        MOSAIC_CHECK(nsadv == SessionAdvance::Complete);
        MOSAIC_CHECK(nssess.regime_switches() == 0);
        MOSAIC_CHECK(nssess.active_method() == AutoActiveMethod::Tsit5);
    }

    // Zero-callback refusal when StiffRodas5p requested with MOSAIC_DERIV_FORBIDDEN
    std::uint64_t cb = 0;
    osys.rhs = osc_rhs;
    PolyAutoConfig fcfg{};
    fcfg.regime_policy = SessionRegimePolicy::StiffRodas5p;
    PolyAutoSession fsess;
    MOSAIC_CHECK(fsess.configure(osys, &cb, MOSAIC_DERIV_FORBIDDEN, oy0, osched, 2, fcfg) ==
                 MOSAIC_PERMISSION_DENIED);
    MOSAIC_CHECK(cb == 0);
}

}  // namespace

int main() {
    test_explicit_dense_output_dopri5_and_tsit5();
    test_bdf_dense_output_orders_1_to_5();
    test_rodas5p_backward_error_dense_and_banded();
    test_brent_dekker_events_and_terminal_blowup();
    test_poly_auto_session_vdp_switch_and_probe();
    std::printf("dense_events_autoswitch passed\n");
    return 0;
}
