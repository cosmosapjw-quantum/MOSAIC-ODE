#include "mosaic_ode/poly_backbone.hpp"
#include "mosaic_ode/work_model.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

double max_abs_diff(const double *a, const double *b, std::size_t n) {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::abs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

// ----------------------------------------------------------------------------
// Problem 1: Smooth nonlinear non-autonomous 2D manufactured IVP
// Exact solution: y0(t) = sin(t), y1(t) = cos(t)
// ----------------------------------------------------------------------------
mosaic_status smooth2d_rhs(void *ctx, double t, const double *y, std::size_t, double *out) {
    if (ctx != nullptr) {
        auto *cnt = static_cast<std::uint64_t *>(ctx);
        ++(*cnt);
    }
    const double s = std::sin(t);
    const double c = std::cos(t);
    out[0] = -y[0] + s + c + 0.2 * (y[1] - c) * (y[1] - c);
    out[1] = -2.0 * y[1] + 2.0 * c - s + 0.1 * (y[0] - s) * (y[0] - s);
    return MOSAIC_OK;
}

// ----------------------------------------------------------------------------
// Problem 2: Kaps stiff nonlinear 2D ODE (autonomous), exact: (exp(-2t), exp(-t))
// y0' = -(lambda + 2)*y0 + lambda * y1^2
// y1' = y0 - y1 - y1^2
// ----------------------------------------------------------------------------
struct KapsCtx {
    double lambda{50.0};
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

mosaic_status kaps_jvp(void *raw, double, const double *y, const double *v, std::size_t, double *out) {
    auto *c = static_cast<KapsCtx *>(raw);
    out[0] = -(c->lambda + 2.0) * v[0] + 2.0 * c->lambda * y[1] * v[1];
    out[1] = v[0] + (-1.0 - 2.0 * y[1]) * v[1];
    return MOSAIC_OK;
}

mosaic_status kaps_jac_csc(void *raw, double, const double *y, std::size_t, std::size_t, double *val) {
    auto *c = static_cast<KapsCtx *>(raw);
    // CSC col 0: rows (0, 1); col 1: rows (0, 1)
    val[0] = -(c->lambda + 2.0);
    val[1] = 1.0;
    val[2] = 2.0 * c->lambda * y[1];
    val[3] = -1.0 - 2.0 * y[1];
    return MOSAIC_OK;
}

// ----------------------------------------------------------------------------
// Problem 3: Non-autonomous stiff forcing y' = -50*(y - sin(t)) + cos(t), exact: sin(t)
// ----------------------------------------------------------------------------
mosaic_status nonauto_stiff_rhs(void *, double t, const double *y, std::size_t, double *out) {
    out[0] = -50.0 * (y[0] - std::sin(t)) + std::cos(t);
    return MOSAIC_OK;
}
mosaic_status nonauto_stiff_jac(void *, double, const double *, std::size_t, double *J) {
    J[0] = -50.0;
    return MOSAIC_OK;
}
mosaic_status nonauto_stiff_dt(void *, double t, const double *, std::size_t, double *out) {
    out[0] = 50.0 * std::cos(t) - std::sin(t);
    return MOSAIC_OK;
}

// ----------------------------------------------------------------------------
// Problem 4: Robertson (n=3), HIRES (n=8), Van der Pol (n=2), Oregonator (n=3), Brusselator-1D (n=64)
// ----------------------------------------------------------------------------
mosaic_status robertson_rhs(void *, double, const double *y, std::size_t, double *out) {
    out[0] = -0.04 * y[0] + 1.0e4 * y[1] * y[2];
    out[1] = 0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1];
    out[2] = 3.0e7 * y[1] * y[1];
    return MOSAIC_OK;
}
mosaic_status robertson_jac(void *, double, const double *y, std::size_t, double *J) {
    J[0] = -0.04;
    J[1] = 1.0e4 * y[2];
    J[2] = 1.0e4 * y[1];
    J[3] = 0.04;
    J[4] = -1.0e4 * y[2] - 6.0e7 * y[1];
    J[5] = -1.0e4 * y[1];
    J[6] = 0.0;
    J[7] = 6.0e7 * y[1];
    J[8] = 0.0;
    return MOSAIC_OK;
}

mosaic_status hires_rhs(void *, double, const double *y, std::size_t, double *out) {
    const double q = 280.0 * y[5] * y[7];
    out[0] = -1.71 * y[0] + 0.43 * y[1] + 8.32 * y[2] + 0.0007;
    out[1] = 1.71 * y[0] - 8.75 * y[1];
    out[2] = -10.03 * y[2] + 0.43 * y[3] + 0.035 * y[4];
    out[3] = 8.32 * y[1] + 1.71 * y[2] - 1.12 * y[3];
    out[4] = -1.745 * y[4] + 0.43 * y[5] + 0.43 * y[6];
    out[5] = -q + 0.69 * y[3] + 1.71 * y[4] - 0.43 * y[5] + 0.69 * y[6];
    out[6] = q - 1.81 * y[6];
    out[7] = -q + 1.81 * y[6];
    return MOSAIC_OK;
}
mosaic_status hires_jac(void *, double, const double *y, std::size_t, double *J) {
    std::memset(J, 0, 64 * sizeof(double));
    auto set = [&](std::size_t r, std::size_t c, double v) { J[r * 8 + c] = v; };
    set(0, 0, -1.71); set(0, 1, 0.43); set(0, 2, 8.32);
    set(1, 0, 1.71);  set(1, 1, -8.75);
    set(2, 2, -10.03); set(2, 3, 0.43); set(2, 4, 0.035);
    set(3, 1, 8.32);  set(3, 2, 1.71); set(3, 3, -1.12);
    set(4, 4, -1.745); set(4, 5, 0.43); set(4, 6, 0.43);
    set(5, 3, 0.69); set(5, 4, 1.71); set(5, 5, -0.43 - 280.0 * y[7]); set(5, 6, 0.69); set(5, 7, -280.0 * y[5]);
    set(6, 5, 280.0 * y[7]); set(6, 6, -1.81); set(6, 7, 280.0 * y[5]);
    set(7, 5, -280.0 * y[7]); set(7, 6, 1.81); set(7, 7, -280.0 * y[5]);
    return MOSAIC_OK;
}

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

mosaic_status oregonator_rhs(void *, double, const double *y, std::size_t, double *out) {
    constexpr double S = 77.27;
    constexpr double Q = 8.375e-6;
    constexpr double W = 0.161;
    out[0] = S * (y[1] + y[0] * (1.0 - Q * y[0] - y[1]));
    out[1] = (y[2] - (1.0 + y[0]) * y[1]) / S;
    out[2] = W * (y[0] - y[2]);
    return MOSAIC_OK;
}
mosaic_status oregonator_jac(void *, double, const double *y, std::size_t, double *J) {
    constexpr double S = 77.27;
    constexpr double Q = 8.375e-6;
    constexpr double W = 0.161;
    J[0] = S * (1.0 - 2.0 * Q * y[0] - y[1]);
    J[1] = S * (1.0 - y[0]);
    J[2] = 0.0;
    J[3] = -y[1] / S;
    J[4] = -(1.0 + y[0]) / S;
    J[5] = 1.0 / S;
    J[6] = W;
    J[7] = 0.0;
    J[8] = -W;
    return MOSAIC_OK;
}

// Brusselator-1D (N grid points -> dim = 2*N, interleaved u_i, v_i, lower_bw = upper_bw = 2)
struct BrusselatorCtx {
    std::size_t N{32};
    double alpha{0.02};
    double A{1.0};
    double B{3.0};
};

mosaic_status brusselator_rhs(void *raw, double, const double *y, std::size_t dim, double *out) {
    const auto *c = static_cast<const BrusselatorCtx *>(raw);
    const std::size_t N = c->N;
    const double dx = 1.0 / static_cast<double>(N + 1);
    const double coeff = c->alpha / (dx * dx);
    (void)dim;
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
    void *raw, double, const double *y, std::size_t dim,
    std::size_t l, std::size_t u_bw, double *band) {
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

mosaic_status brusselator_jac_dense(void *raw, double, const double *y, std::size_t dim, double *J) {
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

// Periodic 1D heat equation u' = D * Delta_h u + c_lin * u (and mismatched Dirichlet variant)
struct PeriodicHeatCtx {
    std::size_t N{16};
    double D{0.05};
    double c_lin{-0.2};
    bool periodic{true};
};

mosaic_status heat1d_rhs(void *raw, double, const double *y, std::size_t dim, double *out) {
    const auto *c = static_cast<const PeriodicHeatCtx *>(raw);
    const double dx = 1.0 / static_cast<double>(c->N);
    const double sc = c->D / (dx * dx);
    for (std::size_t i = 0; i < dim; ++i) {
        const double ul = c->periodic ? y[(i + dim - 1) % dim] : (i == 0 ? 0.0 : y[i - 1]);
        const double ur = c->periodic ? y[(i + 1) % dim] : (i + 1 == dim ? 0.0 : y[i + 1]);
        out[i] = sc * (ul - 2.0 * y[i] + ur) + c->c_lin * y[i];
    }
    return MOSAIC_OK;
}

mosaic_status heat1d_jvp(
    void *raw, double, const double *, const double *v, std::size_t dim, double *out) {
    return heat1d_rhs(raw, 0.0, v, dim, out);
}

mosaic_status heat1d_jac_dense(void *raw, double, const double *, std::size_t dim, double *J) {
    const auto *c = static_cast<const PeriodicHeatCtx *>(raw);
    const double dx = 1.0 / static_cast<double>(c->N);
    const double sc = c->D / (dx * dx);
    std::memset(J, 0, dim * dim * sizeof(double));
    for (std::size_t i = 0; i < dim; ++i) {
        J[i * dim + i] = -2.0 * sc + c->c_lin;
        if (c->periodic) {
            J[i * dim + ((i + dim - 1) % dim)] = sc;
            J[i * dim + ((i + 1) % dim)] = sc;
        } else {
            if (i > 0) J[i * dim + (i - 1)] = sc;
            if (i + 1 < dim) J[i * dim + (i + 1)] = sc;
        }
    }
    return MOSAIC_OK;
}

// Lawson manufactured oscillatory ODE: y' = A y + N(t, y)
// A = [[-0.5, -25], [25, -0.5]], exact y(t) = (exp(-0.5t)*cos(25t) + 0.1*sin(2t), exp(-0.5t)*sin(25t) + 0.1*cos(2t))
// Let g(t) = (0.1*sin(2t), 0.1*cos(2t)), then y_exact' - A y_exact = g'(t) - A g(t)
mosaic_status lawson_rem_rhs(void *, double t, const double *y, std::size_t, double *out) {
    const double g0 = 0.1 * std::sin(2.0 * t);
    const double g1 = 0.1 * std::cos(2.0 * t);
    const double dg0 = 0.2 * std::cos(2.0 * t);
    const double dg1 = -0.2 * std::sin(2.0 * t);
    const double ag0 = -0.5 * g0 - 25.0 * g1;
    const double ag1 = 25.0 * g0 - 0.5 * g1;
    // Add smooth nonlinear perturbation that vanishes on exact trajectory + small coupling
    const double y0_ex = std::exp(-0.5 * t) * std::cos(25.0 * t) + g0;
    const double y1_ex = std::exp(-0.5 * t) * std::sin(25.0 * t) + g1;
    out[0] = (dg0 - ag0) + 0.15 * (y[1] - y1_ex) * (y[1] - y1_ex);
    out[1] = (dg1 - ag1) - 0.12 * (y[0] - y0_ex) * (y[0] - y0_ex);
    return MOSAIC_OK;
}

mosaic_status lawson_full_rhs_consistent(void *ctx, double t, const double *y, std::size_t dim, double *out) {
    double rem[2]{0.0, 0.0};
    (void)lawson_rem_rhs(ctx, t, y, dim, rem);
    out[0] = -0.5 * y[0] - 25.0 * y[1] + rem[0];
    out[1] = 25.0 * y[0] - 0.5 * y[1] + rem[1];
    return MOSAIC_OK;
}

mosaic_status lawson_full_rhs_mismatched(void *ctx, double t, const double *y, std::size_t dim, double *out) {
    (void)lawson_full_rhs_consistent(ctx, t, y, dim, out);
    out[0] += 5.0;  // Deliberate mismatch!
    return MOSAIC_OK;
}

// Non-commuting linear time-dependent operator A(t) for Magnus4
mosaic_status magnus_linop_mv(void *, double t, const double *v, std::size_t, double *out) {
    const double a00 = -0.3;
    const double a01 = 1.0 + 0.5 * t;
    const double a10 = -1.0 + 0.4 * std::sin(t);
    const double a11 = -0.2;
    out[0] = a00 * v[0] + a01 * v[1];
    out[1] = a10 * v[0] + a11 * v[1];
    return MOSAIC_OK;
}

mosaic_status magnus_ref_rhs(void *ctx, double t, const double *y, std::size_t dim, double *out) {
    return magnus_linop_mv(ctx, t, y, dim, out);
}

// Constant 2x2 operator for Krylov expm/phi1 exact check: [[-1, -2], [2, -1]]
mosaic_status const2x2_mv(void *, double, const double *v, std::size_t, double *out) {
    out[0] = -1.0 * v[0] - 2.0 * v[1];
    out[1] = 2.0 * v[0] - 1.0 * v[1];
    return MOSAIC_OK;
}

// ============================================================================
// Tests
// ============================================================================
void test_n02_a1_explicit_orders_and_a3_persistent_session() {
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = 2;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 0;
    sys.rhs = smooth2d_rhs;

    const double y0[2] = {0.0, 1.0};
    const double t_end = 2.0;
    const double exact[2] = {std::sin(t_end), std::cos(t_end)};

    for (ExplicitRkMethod method : {ExplicitRkMethod::Dopri5, ExplicitRkMethod::Tsit5}) {
        const char *name = method == ExplicitRkMethod::Tsit5 ? "TSIT5" : "DOPRI5";
        double errs[3]{};
        const int steps[3] = {16, 32, 64};
        for (int idx = 0; idx < 3; ++idx) {
            PersistentExplicitSession sess;
            const double sched[2] = {0.0, t_end};
            AdaptiveStepConfig cfg{};
            MOSAIC_CHECK(sess.configure(method, sys, nullptr, y0, sched, 2, cfg) == MOSAIC_OK);
            const double h = t_end / static_cast<double>(steps[idx]);
            AllocGuard allocs;
            for (int k = 0; k < steps[idx]; ++k) {
                MOSAIC_CHECK(sess.step_fixed(h) == MOSAIC_OK);
            }
            MOSAIC_CHECK(allocs.count() == 0);
            errs[idx] = max_abs_diff(sess.checkpoint().y, exact, 2);
        }
        const double order = std::log2(errs[1] / errs[2]);
        std::printf("  [N02-A1] %s fixed-step global order = %.4f (errs: %.3e, %.3e, %.3e)\n",
                    name, order, errs[0], errs[1], errs[2]);
        MOSAIC_CHECK(order >= 4.8);

        // Adaptive multi-tolerance ladder (1e-4, 1e-6, 1e-8) + zero alloc
        const double rtols[3] = {1.0e-4, 1.0e-6, 1.0e-8};
        double aerrs[3]{};
        for (int idx = 0; idx < 3; ++idx) {
            PersistentExplicitSession sess;
            const double sched[2] = {0.0, t_end};
            AdaptiveStepConfig cfg{};
            cfg.rtol = rtols[idx];
            cfg.atol = 1.0e-3 * rtols[idx];
            MOSAIC_CHECK(sess.configure(method, sys, nullptr, y0, sched, 2, cfg) == MOSAIC_OK);
            SessionAdvance adv{};
            AllocGuard allocs;
            MOSAIC_CHECK(sess.advance_to(t_end, cfg.max_attempts, {}, &adv) == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
            MOSAIC_CHECK(adv == SessionAdvance::Complete);
            aerrs[idx] = max_abs_diff(sess.checkpoint().y, exact, 2);
        }
        MOSAIC_CHECK(aerrs[2] < aerrs[1] && aerrs[1] < aerrs[0] && aerrs[2] < 5.0e-8);

        // N02-A3: Bit-identical persistent session (monolithic vs checkpointed vs quota=3 yields)
        const double sched5[5] = {0.0, 0.7, 1.9, 3.3, 5.0};
        AdaptiveStepConfig scfg{};
        scfg.rtol = 1.0e-7;
        scfg.atol = 1.0e-10;
        SessionEpochs ep{11, 22, 33, 44};

        PersistentExplicitSession mono;
        MOSAIC_CHECK(mono.configure(method, sys, nullptr, y0, sched5, 5, scfg, nullptr, ep) == MOSAIC_OK);
        SessionAdvance adv_m{};
        {
            AllocGuard allocs;
            MOSAIC_CHECK(mono.advance_to(5.0, scfg.max_attempts, ep, &adv_m) == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        MOSAIC_CHECK(adv_m == SessionAdvance::Complete);

        PersistentExplicitSession split;
        MOSAIC_CHECK(split.configure(method, sys, nullptr, y0, sched5, 5, scfg, nullptr, ep) == MOSAIC_OK);
        {
            AllocGuard allocs;
            for (std::size_t si = 1; si < 5; ++si) {
                SessionAdvance adv_s = SessionAdvance::Yield;
                while (adv_s == SessionAdvance::Yield) {
                    MOSAIC_CHECK(split.advance_to(sched5[si], 3, ep, &adv_s) == MOSAIC_OK);
                }
                if (si < 4) {
                    MOSAIC_CHECK(adv_s == SessionAdvance::Checkpoint);
                } else {
                    MOSAIC_CHECK(adv_s == SessionAdvance::Complete);
                }
            }
            MOSAIC_CHECK(allocs.count() == 0);
        }
        const auto vm = mono.checkpoint();
        const auto vs = split.checkpoint();
        MOSAIC_CHECK(std::memcmp(vm.y, vs.y, 2 * sizeof(double)) == 0);
        MOSAIC_CHECK(std::memcmp(&vm.proposed_h, &vs.proposed_h, sizeof(double)) == 0);
        MOSAIC_CHECK(vm.accepted_steps == vs.accepted_steps);
        MOSAIC_CHECK(vm.rejected_steps == vs.rejected_steps);
        MOSAIC_CHECK(vm.fsal_reuses == vs.fsal_reuses && vm.fsal_reuses > 0);
        MOSAIC_CHECK(vm.counters->rhs_evals == vs.counters->rhs_evals);

        // Epoch mutation mid-session refused with 0 callbacks
        std::uint64_t cb_count = 0;
        PersistentExplicitSession ep_sess;
        MOSAIC_CHECK(ep_sess.configure(method, sys, &cb_count, y0, sched5, 5, scfg, nullptr, ep) == MOSAIC_OK);
        SessionAdvance adv_e{};
        MOSAIC_CHECK(ep_sess.advance_to(0.7, scfg.max_attempts, ep, &adv_e) == MOSAIC_OK);
        const std::uint64_t calls_before = cb_count;
        SessionEpochs mutated = ep;
        mutated.model += 1;
        MOSAIC_CHECK(ep_sess.advance_to(1.9, scfg.max_attempts, mutated, &adv_e) == MOSAIC_INVALID_ARGUMENT);
        MOSAIC_CHECK(cb_count == calls_before);
    }
    std::printf("  [N02-A3] PersistentExplicitSession DOPRI5/TSIT5 bit-equivalence & 0-alloc PASSED\n");
}

void test_n02_a1_lawson_and_magnus_krylov() {
    // 1. LawsonDopri5 order >= 4.8 + 0 alloc + consistency verifier
    DampedRotationBlock blk{0.5, 25.0};
    DampedRotationFlow flow;
    MOSAIC_CHECK(flow.configure(&blk, 1) == MOSAIC_OK);

    mosaic_system_vtable_v2 rem_sys{};
    rem_sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    rem_sys.dimension = 2;
    rem_sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    rem_sys.rhs = lawson_rem_rhs;

    mosaic_system_vtable_v2 full_ok = rem_sys;
    full_ok.rhs = lawson_full_rhs_consistent;
    mosaic_system_vtable_v2 full_bad = rem_sys;
    full_bad.rhs = lawson_full_rhs_mismatched;

    const double y0[2] = {1.0, 0.1};
    const double t_end = 1.0;
    const double exact[2] = {
        std::exp(-0.5 * t_end) * std::cos(25.0 * t_end) + 0.1 * std::sin(2.0 * t_end),
        std::exp(-0.5 * t_end) * std::sin(25.0 * t_end) + 0.1 * std::cos(2.0 * t_end)};

    // N02-A4 negative carrier declarations
    DampedRotationBlock bad_blk{-0.1, 10.0};
    DampedRotationFlow bad_flow;
    MOSAIC_CHECK(bad_flow.configure(&bad_blk, 1) == MOSAIC_INVALID_ARGUMENT);
    LawsonDopri5Solver bad_lawson;
    AdaptiveStepConfig lcfg{};
    MOSAIC_CHECK(
        bad_lawson.configure(flow, rem_sys, nullptr, y0, 0.0, t_end, lcfg, &full_bad, nullptr, 1e-10) ==
        MOSAIC_UNSUPPORTED_CAPABILITY);

    double lerrs[3]{};
    const int lsteps[3] = {16, 32, 64};
    for (int idx = 0; idx < 3; ++idx) {
        LawsonDopri5Solver solver;
        MOSAIC_CHECK(
            solver.configure(flow, rem_sys, nullptr, y0, 0.0, t_end, lcfg, &full_ok, nullptr, 1e-10) ==
            MOSAIC_OK);
        const double h = t_end / static_cast<double>(lsteps[idx]);
        AllocGuard allocs;
        for (int k = 0; k < lsteps[idx]; ++k) {
            MOSAIC_CHECK(solver.step_fixed(h) == MOSAIC_OK);
        }
        MOSAIC_CHECK(allocs.count() == 0);
        lerrs[idx] = max_abs_diff(solver.current_state(), exact, 2);
    }
    const double lorder = std::log2(lerrs[1] / lerrs[2]);
    std::printf("  [N02-A1] LawsonDopri5 fixed-step global order = %.4f (errs: %.3e, %.3e, %.3e)\n",
                lorder, lerrs[0], lerrs[1], lerrs[2]);
    MOSAIC_CHECK(lorder >= 4.8);

    // 2. Krylov expm & phi1 exact check + Magnus4 order >= 3.85 + 0 alloc
    MagnusKrylovExpSolver mk;
    MOSAIC_CHECK(mk.configure(2, 8) == MOSAIC_OK);
    const double v0[2] = {1.0, -0.5};
    double ex_out[2]{}, phi1_out[2]{};
    mosaic_work_counters mk_cnt{};
    mosaic_work_counters_reset(&mk_cnt);
    {
        AllocGuard allocs;
        MOSAIC_CHECK(mk.expm_action(const2x2_mv, nullptr, 0.0, 0.5, v0, ex_out, 1e-12, &mk_cnt) == MOSAIC_OK);
        MOSAIC_CHECK(mk.phi1_action(const2x2_mv, nullptr, 0.0, 0.5, v0, phi1_out, 1e-12, &mk_cnt) == MOSAIC_OK);
        MOSAIC_CHECK(allocs.count() == 0);
    }
    // Exact exp(0.5 * [[-1,-2],[2,-1]]) * v0
    const double e = std::exp(-0.5);
    const double c1 = std::cos(1.0), s1 = std::sin(1.0);
    const double ex_exact[2] = {e * (c1 * v0[0] - s1 * v0[1]), e * (s1 * v0[0] + c1 * v0[1])};
    MOSAIC_CHECK(max_abs_diff(ex_out, ex_exact, 2) < 1.0e-12);
    // Exact dt * phi_1(dt * A) * v0 = A^{-1} * (exp(dt * A) - I) * v0, where A^{-1} = 1/5 * [[-1, 2], [-2, -1]]
    const double dv[2] = {ex_exact[0] - v0[0], ex_exact[1] - v0[1]};
    const double phi1_exact[2] = {0.2 * (-dv[0] + 2.0 * dv[1]), 0.2 * (-2.0 * dv[0] - dv[1])};
    MOSAIC_CHECK(max_abs_diff(phi1_out, phi1_exact, 2) < 1.0e-12);

    // Reference for non-commuting Magnus4 on [0, 1] using DOPRI5 at rtol=1e-13
    mosaic_system_vtable_v2 mref_sys{};
    mref_sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    mref_sys.dimension = 2;
    mref_sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    mref_sys.rhs = magnus_ref_rhs;
    PersistentExplicitSession mref;
    AdaptiveStepConfig mrcfg{};
    mrcfg.rtol = 1.0e-13;
    mrcfg.atol = 1.0e-15;
    const double msched[2] = {0.0, 1.0};
    MOSAIC_CHECK(mref.configure(ExplicitRkMethod::Dopri5, mref_sys, nullptr, v0, msched, 2, mrcfg) == MOSAIC_OK);
    SessionAdvance madv{};
    MOSAIC_CHECK(mref.advance_to(1.0, mrcfg.max_attempts, {}, &madv) == MOSAIC_OK);
    double m_exact[2] = {mref.checkpoint().y[0], mref.checkpoint().y[1]};

    double merrs[3]{};
    const int msteps[3] = {8, 16, 32};
    for (int idx = 0; idx < 3; ++idx) {
        double ycur[2] = {v0[0], v0[1]};
        double ynxt[2]{};
        const double h = 1.0 / static_cast<double>(msteps[idx]);
        AllocGuard allocs;
        for (int k = 0; k < msteps[idx]; ++k) {
            MOSAIC_CHECK(mk.step_magnus4(magnus_linop_mv, nullptr, k * h, h, ycur, ynxt, 1e-13, &mk_cnt) == MOSAIC_OK);
            ycur[0] = ynxt[0];
            ycur[1] = ynxt[1];
        }
        MOSAIC_CHECK(allocs.count() == 0);
        merrs[idx] = max_abs_diff(ycur, m_exact, 2);
    }
    const double morder = std::log2(merrs[1] / merrs[2]);
    std::printf("  [N02-A1] Magnus4 fixed-step global order = %.4f (errs: %.3e, %.3e, %.3e)\n",
                morder, merrs[0], merrs[1], merrs[2]);
    MOSAIC_CHECK(morder >= 3.85);
}

void test_n02_a1_a4_rodas5p_all_backends() {
    // 1. N02-A4: Strictly lower-triangular coefficient guard
    Rodas5pTableau bad_tab = frozen_rodas5p_tableau();
    bad_tab.A[2 * 8 + 2] = 1.0e-300;  // Non-zero diagonal!
    MOSAIC_CHECK(validate_strictly_lower_triangular_tableau(bad_tab.A.data(), bad_tab.C.data(), 8) ==
                 MOSAIC_INVALID_ARGUMENT);
    Rodas5pTableau bad_tab2 = frozen_rodas5p_tableau();
    bad_tab2.C[1 * 8 + 3] = 1.0e-12;  // Non-zero upper-triangular!
    MOSAIC_CHECK(validate_strictly_lower_triangular_tableau(bad_tab2.A.data(), bad_tab2.C.data(), 8) ==
                 MOSAIC_INVALID_ARGUMENT);

    // 2. Kaps classical order >= 4.8 (lambda=1.0) on Dense, SparseSym, CausalMF + 0 alloc
    //    (at lambda=50, h*lambda ~ 1 enters the stiff order-reduction transition; stiff Kaps lambda=1000 is checked below).
    KapsCtx kctx{1.0, 0, 0};
    mosaic_system_vtable_v2 ksys{};
    ksys.abi_version = MOSAIC_ODE_ABI_VERSION;
    ksys.dimension = 2;
    ksys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    ksys.is_autonomous = 1;
    ksys.has_sparse_pattern = 1;
    ksys.rhs = kaps_rhs;
    ksys.jacobian_dense = kaps_jac_dense;
    ksys.jvp = kaps_jvp;

    const double ky0[2] = {1.0, 1.0};
    const double kexact[2] = {std::exp(-2.0), std::exp(-1.0)};
    const std::size_t col_ptr[3] = {0, 2, 4};
    const std::size_t row_idx[4] = {0, 1, 0, 1};
    SparseCscPatternSpec sp_spec{col_ptr, row_idx, 4, kaps_jac_csc};
    CausalMfSpec mf_spec{2, 2, 1.0e-6, false};
    AdaptiveStepConfig rcfg{};

    // N02-A4: Unauthorized derivative policy refuses with 0 callbacks
    {
        KapsCtx zero_ctx{50.0, 0, 0};
        Rodas5pWorkspace ws;
        MOSAIC_CHECK(
            ws.configure(Rodas5pBackend::Dense, ksys, &zero_ctx, MOSAIC_DERIV_FORBIDDEN, ky0, 0.0, 1.0, rcfg) ==
            MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(zero_ctx.rhs_calls == 0 && zero_ctx.jac_calls == 0);
    }

    for (Rodas5pBackend be : {Rodas5pBackend::Dense, Rodas5pBackend::SparseSym, Rodas5pBackend::CausalMf}) {
        double errs[3]{};
        const int steps[3] = {16, 32, 64};
        for (int idx = 0; idx < 3; ++idx) {
            Rodas5pWorkspace ws;
            MOSAIC_CHECK(
                ws.configure(be, ksys, &kctx, MOSAIC_DERIV_PROVIDED_ONLY, ky0, 0.0, 1.0, rcfg,
                             nullptr, be == Rodas5pBackend::SparseSym ? &sp_spec : nullptr,
                             nullptr, be == Rodas5pBackend::CausalMf ? &mf_spec : nullptr) == MOSAIC_OK);
            const double h = 1.0 / static_cast<double>(steps[idx]);
            AllocGuard allocs;
            for (int k = 0; k < steps[idx]; ++k) {
                MOSAIC_CHECK(ws.step_fixed(h) == MOSAIC_OK);
            }
            MOSAIC_CHECK(allocs.count() == 0);
            errs[idx] = max_abs_diff(ws.current_state(), kexact, 2);
        }
        const double order = std::log2(errs[1] / errs[2]);
        std::printf("  [N02-A1] RODAS5P(backend=%d) Kaps global order = %.4f (errs: %.3e, %.3e, %.3e)\n",
                    static_cast<int>(be), order, errs[0], errs[1], errs[2]);
        MOSAIC_CHECK(order >= 4.8);
    }

    // Also verify stiff Kaps (lambda = 1000) adaptive L-stability and accuracy
    {
        KapsCtx stiff_kctx{1000.0, 0, 0};
        AdaptiveStepConfig scfg{};
        scfg.rtol = 1.0e-6;
        scfg.atol = 1.0e-9;
        Rodas5pWorkspace ws;
        MOSAIC_CHECK(ws.configure(Rodas5pBackend::Dense, ksys, &stiff_kctx,
                                  MOSAIC_DERIV_PROVIDED_ONLY, ky0, 0.0, 1.0, scfg) == MOSAIC_OK);
        AllocGuard allocs;
        MOSAIC_CHECK(ws.solve_to_end() == MOSAIC_OK);
        MOSAIC_CHECK(allocs.count() == 0);
        MOSAIC_CHECK(max_abs_diff(ws.current_state(), kexact, 2) < 1.0e-6);
    }

    // Non-autonomous stiff forcing with explicit time_derivative & missing df/dt refusal
    mosaic_system_vtable_v2 nasys{};
    nasys.abi_version = MOSAIC_ODE_ABI_VERSION;
    nasys.dimension = 1;
    nasys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    nasys.is_autonomous = 0;
    nasys.rhs = nonauto_stiff_rhs;
    nasys.jacobian_dense = nonauto_stiff_jac;
    nasys.time_derivative = nullptr;
    const double nay0[1] = {0.0};
    {
        Rodas5pWorkspace ws;
        MOSAIC_CHECK(ws.configure(Rodas5pBackend::Dense, nasys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY,
                                  nay0, 0.0, 1.0, rcfg) == MOSAIC_PERMISSION_DENIED);
    }
    nasys.time_derivative = nonauto_stiff_dt;
    {
        Rodas5pWorkspace ws;
        AdaptiveStepConfig nacfg{};
        nacfg.rtol = 1.0e-8;
        nacfg.atol = 1.0e-11;
        MOSAIC_CHECK(ws.configure(Rodas5pBackend::Dense, nasys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY,
                                  nay0, 0.0, 1.0, nacfg) == MOSAIC_OK);
        AllocGuard allocs;
        MOSAIC_CHECK(ws.solve_to_end() == MOSAIC_OK);
        MOSAIC_CHECK(allocs.count() == 0);
        MOSAIC_CHECK(std::abs(ws.current_state()[0] - std::sin(1.0)) < 1.0e-7);
    }

    // 3. SeparableFft (consistent periodic heat vs mismatched Dirichlet refusal + fallback)
    PeriodicHeatCtx h_per{16, 0.05, -0.2, true};
    mosaic_system_vtable_v2 hsys{};
    hsys.abi_version = MOSAIC_ODE_ABI_VERSION;
    hsys.dimension = 16;
    hsys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    hsys.is_autonomous = 1;
    hsys.has_separable_fft_declaration = 1;
    hsys.rhs = heat1d_rhs;
    hsys.jvp = heat1d_jvp;
    hsys.jacobian_dense = heat1d_jac_dense;

    std::vector<double> hy0(16), hexact(16);
    const double dx = 1.0 / 16.0;
    const double lam1 = -4.0 * h_per.D / (dx * dx) * std::sin(3.14159265358979323846 / 16.0) *
                        std::sin(3.14159265358979323846 / 16.0) +
                        h_per.c_lin;
    for (std::size_t i = 0; i < 16; ++i) {
        hy0[i] = std::cos(2.0 * 3.14159265358979323846 * static_cast<double>(i) / 16.0);
        hexact[i] = std::exp(lam1 * 0.5) * hy0[i];
    }
    SeparableFftSpec fspec{};
    fspec.nx = 16;
    fspec.ny = 1;
    fspec.lx = 1.0;
    fspec.diffusivity = h_per.D;
    fspec.linear_rate = h_per.c_lin;
    fspec.verified_mode = true;
    fspec.max_corrections = 4;
    fspec.backward_tol = 1.0e-10;
    fspec.allow_protected_fallback = false;

    double ferrs[3]{};
    const int fsteps[3] = {8, 16, 32};
    for (int idx = 0; idx < 3; ++idx) {
        Rodas5pWorkspace ws;
        MOSAIC_CHECK(ws.configure(Rodas5pBackend::SeparableFft, hsys, &h_per,
                                  MOSAIC_DERIV_PROVIDED_ONLY, hy0.data(), 0.0, 0.5, rcfg,
                                  nullptr, nullptr, &fspec) == MOSAIC_OK);
        const double h = 0.5 / static_cast<double>(fsteps[idx]);
        AllocGuard allocs;
        for (int k = 0; k < fsteps[idx]; ++k) {
            MOSAIC_CHECK(ws.step_fixed(h) == MOSAIC_OK);
        }
        MOSAIC_CHECK(allocs.count() == 0);
        ferrs[idx] = max_abs_diff(ws.current_state(), hexact.data(), 16);
    }
    const double forder = std::log2(ferrs[1] / ferrs[2]);
    std::printf("  [N02-A1] RODAS5P(SeparableFft) periodic heat global order = %.4f\n", forder);
    MOSAIC_CHECK(forder >= 4.8);

    // N02-A4: Mismatched Dirichlet operator MUST be 100% refused when allow_protected_fallback == false
    PeriodicHeatCtx h_dir{16, 0.05, -0.2, false};
    {
        Rodas5pWorkspace ws;
        MOSAIC_CHECK(ws.configure(Rodas5pBackend::SeparableFft, hsys, &h_dir,
                                  MOSAIC_DERIV_PROVIDED_ONLY, hy0.data(), 0.0, 0.5, rcfg,
                                  nullptr, nullptr, &fspec) == MOSAIC_OK);
        MOSAIC_CHECK(ws.step_fixed(0.05) == MOSAIC_UNSUPPORTED_CAPABILITY);
        MOSAIC_CHECK(ws.last_backward_error() > fspec.backward_tol);
    }
    // And with allow_protected_fallback == true, falls back cleanly and records counters.fallbacks >= 1
    {
        SeparableFftSpec fspec_fb = fspec;
        fspec_fb.allow_protected_fallback = true;
        Rodas5pWorkspace ws;
        MOSAIC_CHECK(ws.configure(Rodas5pBackend::SeparableFft, hsys, &h_dir,
                                  MOSAIC_DERIV_PROVIDED_ONLY, hy0.data(), 0.0, 0.5, rcfg,
                                  nullptr, nullptr, &fspec_fb) == MOSAIC_OK);
        MOSAIC_CHECK(ws.step_fixed(0.05) == MOSAIC_OK);
        MOSAIC_CHECK(ws.counters().fallbacks >= 1);
    }
    std::printf("  [N02-A4] Mismatched SeparableFFT refusal, fallback & lower-tri guard PASSED\n");
}

void test_n02_a1_bdf2_to_bdf5_orders() {
    KapsCtx kctx{20.0, 0, 0};
    mosaic_system_vtable_v2 ksys{};
    ksys.abi_version = MOSAIC_ODE_ABI_VERSION;
    ksys.dimension = 2;
    ksys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    ksys.is_autonomous = 1;
    ksys.rhs = kaps_rhs;
    ksys.jacobian_dense = kaps_jac_dense;

    const double ky0[2] = {1.0, 1.0};
    const double kexact[2] = {std::exp(-2.0), std::exp(-1.0)};
    const double min_orders[6] = {0.0, 0.9, 1.9, 2.85, 3.85, 4.8};

    // N02-A4: Forbidden policy refused with 0 callbacks
    {
        KapsCtx zctx{20.0, 0, 0};
        BdfNordsieckWorkspace ws;
        BdfConfig bc{};
        MOSAIC_CHECK(ws.configure(ksys, &zctx, MOSAIC_DERIV_FORBIDDEN, ky0, 0.0, 1.0, bc) ==
                     MOSAIC_PERMISSION_DENIED);
        MOSAIC_CHECK(zctx.rhs_calls == 0 && zctx.jac_calls == 0);
    }

    for (int q = 2; q <= 5; ++q) {
        double errs[3]{};
        const int steps[3] = {20, 40, 80};
        for (int idx = 0; idx < 3; ++idx) {
            BdfNordsieckWorkspace ws;
            BdfConfig bc{};
            bc.min_order = q;
            bc.max_order = q;
            bc.adaptive.rtol = 1.0e-12;
            bc.adaptive.atol = 1.0e-14;
            MOSAIC_CHECK(ws.configure(ksys, &kctx, MOSAIC_DERIV_PROVIDED_ONLY, ky0, 0.0, 1.0, bc) == MOSAIC_OK);
            const double h = 1.0 / static_cast<double>(steps[idx]);
            AllocGuard allocs;
            MOSAIC_CHECK(ws.bootstrap_fixed_order(q, h) == MOSAIC_OK);
            for (int k = q; k < steps[idx]; ++k) {
                MOSAIC_CHECK(ws.step_fixed_order(h) == MOSAIC_OK);
            }
            MOSAIC_CHECK(allocs.count() == 0);
            errs[idx] = max_abs_diff(ws.current_state(), kexact, 2);
        }
        const double slope = std::log2(errs[1] / errs[2]);
        std::printf("  [N02-A1] Nordsieck BDF%d global order = %.4f (errs: %.3e, %.3e, %.3e)\n",
                    q, slope, errs[0], errs[1], errs[2]);
        MOSAIC_CHECK(slope >= min_orders[q]);
    }
}

void test_n02_a2_canonical_stiff_suite() {
    // 1. Robertson (n=3, t in [0, 1000]): positivity & mass conservation
    {
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = 3;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1;
        sys.rhs = robertson_rhs;
        sys.jacobian_dense = robertson_jac;
        const double y0[3] = {1.0, 0.0, 0.0};

        AdaptiveStepConfig cfg{};
        cfg.rtol = 1.0e-6;
        cfg.atol = 1.0e-10;
        cfg.initial_step = 1.0e-6;
        cfg.enforce_nonnegativity = true;
        cfg.nonneg_tol = 1.0e-13;

        Rodas5pWorkspace rws;
        MOSAIC_CHECK(rws.configure(Rodas5pBackend::Dense, sys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY,
                                   y0, 0.0, 1.0e3, cfg) == MOSAIC_OK);
        {
            AllocGuard allocs;
            MOSAIC_CHECK(rws.solve_to_end() == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        const double *ry = rws.current_state();
        const double rmass = std::abs((ry[0] + ry[1] + ry[2]) - 1.0);
        MOSAIC_CHECK(ry[0] >= -1.0e-13 && ry[1] >= -1.0e-13 && ry[2] >= -1.0e-13);
        MOSAIC_CHECK(rmass <= 1.0e-10);

        BdfNordsieckWorkspace bws;
        BdfConfig bcfg{};
        bcfg.adaptive = cfg;
        MOSAIC_CHECK(bws.configure(sys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, y0, 0.0, 1.0e3, bcfg) == MOSAIC_OK);
        {
            AllocGuard allocs;
            MOSAIC_CHECK(bws.solve_to_end() == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        const double *by = bws.current_state();
        const double bmass = std::abs((by[0] + by[1] + by[2]) - 1.0);
        MOSAIC_CHECK(by[0] >= -1.0e-13 && by[1] >= -1.0e-13 && by[2] >= -1.0e-13);
        MOSAIC_CHECK(bmass <= 1.0e-10);
        MOSAIC_CHECK(max_abs_diff(ry, by, 3) < 2.0e-4);
        std::printf("  [N02-A2] Robertson [0,1e3]: RODAS5P steps=%llu mass_err=%.2e | BDF steps=%llu mass_err=%.2e diff=%.2e\n",
                    static_cast<unsigned long long>(rws.counters().accepted_steps), rmass,
                    static_cast<unsigned long long>(bws.counters().accepted_steps), bmass,
                    max_abs_diff(ry, by, 3));
    }

    // 2. HIRES (n=8, t in [0, 321.8122])
    {
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = 8;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1;
        sys.rhs = hires_rhs;
        sys.jacobian_dense = hires_jac;
        const double y0[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0057};

        AdaptiveStepConfig cfg{};
        cfg.rtol = 1.0e-6;
        cfg.atol = 1.0e-9;
        cfg.initial_step = 1.0e-4;

        Rodas5pWorkspace rws;
        MOSAIC_CHECK(rws.configure(Rodas5pBackend::Dense, sys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY,
                                   y0, 0.0, 321.8122, cfg) == MOSAIC_OK);
        {
            AllocGuard allocs;
            MOSAIC_CHECK(rws.solve_to_end() == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        BdfNordsieckWorkspace bws;
        BdfConfig bcfg{};
        bcfg.adaptive = cfg;
        MOSAIC_CHECK(bws.configure(sys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, y0, 0.0, 321.8122, bcfg) == MOSAIC_OK);
        {
            AllocGuard allocs;
            MOSAIC_CHECK(bws.solve_to_end() == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        const double diff = max_abs_diff(rws.current_state(), bws.current_state(), 8);
        MOSAIC_CHECK(diff < 5.0e-4);
        std::printf("  [N02-A2] HIRES [0,321.8122]: RODAS5P steps=%llu | BDF steps=%llu | diff=%.2e\n",
                    static_cast<unsigned long long>(rws.counters().accepted_steps),
                    static_cast<unsigned long long>(bws.counters().accepted_steps), diff);
    }

    // 3. Hairer-Wanner stiff VDPOL (mu = 100, 1000; t in [0, 2.0] = 1.24 relaxation limit cycles)
    //    verified against SciPy Radau (rtol=1e-12, atol=1e-14) references.
    struct VdpRef {
        double mu;
        double y0_ref;
        double y1_ref;
    };
    const VdpRef vdp_refs[2] = {
        {100.0, 1.93935853, -0.70081506},
        {1000.0, 1.76323454, -0.83568868},
    };
    for (const auto &vr : vdp_refs) {
        double mu = vr.mu;
        const double ref_y[2] = {vr.y0_ref, vr.y1_ref};
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = 2;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1;
        sys.rhs = vdp_rhs;
        sys.jacobian_dense = vdp_jac;
        const double y0[2] = {2.0, 0.0};
        const double t_end = 2.0;

        AdaptiveStepConfig cfg{};
        cfg.rtol = 1.0e-6;
        cfg.atol = 1.0e-9;
        cfg.initial_step = 1.0e-4;

        Rodas5pWorkspace rws;
        MOSAIC_CHECK(rws.configure(Rodas5pBackend::Dense, sys, &mu, MOSAIC_DERIV_PROVIDED_ONLY,
                                   y0, 0.0, t_end, cfg) == MOSAIC_OK);
        {
            AllocGuard allocs;
            MOSAIC_CHECK(rws.solve_to_end() == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        BdfNordsieckWorkspace bws;
        BdfConfig bcfg{};
        bcfg.adaptive = cfg;
        MOSAIC_CHECK(bws.configure(sys, &mu, MOSAIC_DERIV_PROVIDED_ONLY, y0, 0.0, t_end, bcfg) == MOSAIC_OK);
        {
            AllocGuard allocs;
            MOSAIC_CHECK(bws.solve_to_end() == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        const double rerr = max_abs_diff(rws.current_state(), ref_y, 2);
        const double berr = max_abs_diff(bws.current_state(), ref_y, 2);
        std::printf("  [N02-A2] Van der Pol mu=%.0f [0,2]: RODAS5P steps=%llu err=%.2e | BDF steps=%llu err=%.2e\n",
                    mu,
                    static_cast<unsigned long long>(rws.counters().accepted_steps), rerr,
                    static_cast<unsigned long long>(bws.counters().accepted_steps), berr);
        MOSAIC_CHECK(rerr < 5.0e-4);
        MOSAIC_CHECK(berr < 5.0e-4);
    }

    // 4. Oregonator (n=3, t in [0, 360])
    {
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = 3;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1;
        sys.rhs = oregonator_rhs;
        sys.jacobian_dense = oregonator_jac;
        const double y0[3] = {1.0, 2.0, 3.0};

        AdaptiveStepConfig cfg{};
        cfg.rtol = 1.0e-6;
        cfg.atol = 1.0e-9;
        cfg.initial_step = 1.0e-5;

        Rodas5pWorkspace rws;
        MOSAIC_CHECK(rws.configure(Rodas5pBackend::Dense, sys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY,
                                   y0, 0.0, 360.0, cfg) == MOSAIC_OK);
        {
            AllocGuard allocs;
            MOSAIC_CHECK(rws.solve_to_end() == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        BdfNordsieckWorkspace bws;
        BdfConfig bcfg{};
        bcfg.adaptive = cfg;
        MOSAIC_CHECK(bws.configure(sys, nullptr, MOSAIC_DERIV_PROVIDED_ONLY, y0, 0.0, 360.0, bcfg) == MOSAIC_OK);
        {
            AllocGuard allocs;
            MOSAIC_CHECK(bws.solve_to_end() == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        const double rel_diff = max_abs_diff(rws.current_state(), bws.current_state(), 3) /
                                (1.0 + std::abs(rws.current_state()[0]) + std::abs(rws.current_state()[1]) +
                                 std::abs(rws.current_state()[2]));
        MOSAIC_CHECK(rel_diff < 5.0e-2);
        std::printf("  [N02-A2] Oregonator [0,360]: RODAS5P steps=%llu | BDF steps=%llu (demotions=%llu) | rel_diff=%.2e\n",
                    static_cast<unsigned long long>(rws.counters().accepted_steps),
                    static_cast<unsigned long long>(bws.counters().accepted_steps),
                    static_cast<unsigned long long>(bws.order_demotions()), rel_diff);
    }

    // 5. Brusselator-1D (n=64, Banded lower=2, upper=2)
    {
        BrusselatorCtx bctx{32, 0.02, 1.0, 3.0};
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = 64;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1;
        sys.has_banded_structure = 1;
        sys.lower_bandwidth = 2;
        sys.upper_bandwidth = 2;
        sys.rhs = brusselator_rhs;
        sys.jacobian_banded = brusselator_jac_banded;
        sys.jacobian_dense = brusselator_jac_dense;

        std::vector<double> y0(64);
        for (std::size_t i = 0; i < 32; ++i) {
            const double x = static_cast<double>(i + 1) / 33.0;
            y0[2 * i] = 1.0 + std::sin(2.0 * 3.14159265358979323846 * x);
            y0[2 * i + 1] = 3.0;
        }
        AdaptiveStepConfig cfg{};
        cfg.rtol = 1.0e-6;
        cfg.atol = 1.0e-9;
        cfg.initial_step = 1.0e-3;

        Rodas5pWorkspace bws, dws;
        MOSAIC_CHECK(bws.configure(Rodas5pBackend::Banded, sys, &bctx, MOSAIC_DERIV_PROVIDED_ONLY,
                                   y0.data(), 0.0, 10.0, cfg) == MOSAIC_OK);
        {
            AllocGuard allocs;
            MOSAIC_CHECK(bws.solve_to_end() == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        MOSAIC_CHECK(dws.configure(Rodas5pBackend::Dense, sys, &bctx, MOSAIC_DERIV_PROVIDED_ONLY,
                                   y0.data(), 0.0, 10.0, cfg) == MOSAIC_OK);
        {
            AllocGuard allocs;
            MOSAIC_CHECK(dws.solve_to_end() == MOSAIC_OK);
            MOSAIC_CHECK(allocs.count() == 0);
        }
        const double diff = max_abs_diff(bws.current_state(), dws.current_state(), 64);
        MOSAIC_CHECK(diff < 1.0e-7);
        std::printf("  [N02-A2] Brusselator-1D (n=64 Banded vs Dense): steps=%llu | diff=%.2e\n",
                    static_cast<unsigned long long>(bws.counters().accepted_steps), diff);
    }
}

void test_work_model_cpu_exact_and_overflow() {
    mosaic_work_counters c{};
    mosaic_work_counters_reset(&c);
    c.rhs_evals = 100;
    c.jacobian_evals = 4;
    c.jvp_evals = 6;
    c.time_deriv_evals = 2;
    c.linear_factorizations = 4;
    c.linear_solves = 32;
    c.krylov_iterations = 10;

    const std::size_t dim = 16;
    const auto ir = WorkModelCpu::estimate_total_ir(c, dim, RhsCostSpec::cheap());
    MOSAIC_CHECK(ir.has_value());
    // Callback units: 4*16 + 100 + 6 + 2 = 172 -> 172 * 50 = 8600
    const u128 expected_num =
        u128{4} * (u128{43691} * 16 * 16 * 16) +
        u128{32} * (u128{6553600} + u128{65536} * 16) +
        u128{32} * (u128{131072} * 16 * 16) +
        u128{10} * (u128{655360} + u128{131072} * 16);
    const u128 expected = u128{8600} + expected_num / u128{WORK_MODEL_DENOMINATOR};
    MOSAIC_CHECK(*ir == expected);

    // Checked overflow safety
    const auto ovf = FROZEN_WORK_MODEL_WEIGHTS.direct_factorizations.eval_checked(
        std::numeric_limits<std::size_t>::max());
    MOSAIC_CHECK(!ovf.has_value());

    const auto be = WorkModelCpu::dense_fd_break_even_length(16);
    MOSAIC_CHECK(be.has_value() && *be == 12);
    MOSAIC_CHECK(!WorkModelCpu::dense_fd_break_even_length(0).has_value());
    std::printf("  [WorkModelCpu] exact checked u128 Ir & overflow safety PASSED\n");
}

void test_rounded_landing() {
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = 1;
    sys.rhs = [](void *, double, const double *, std::size_t, double *f) {
        f[0] = 0.0;
        return MOSAIC_OK;
    };
    AdaptiveStepConfig cfg;
    cfg.initial_step = std::nextafter(1.0, 0.0);
    const double times[]{1.0, 2.0, 3.0};
    const double initial[]{2.0};
    PersistentExplicitSession session;
    MOSAIC_CHECK(session.configure(ExplicitRkMethod::Dopri5, sys, nullptr, initial, times, 3, cfg) == MOSAIC_OK);
    SessionAdvance advance{};
    MOSAIC_CHECK(session.advance_to(2, 1, {}, &advance) == MOSAIC_OK);
    MOSAIC_CHECK(session.advance_to(3, 1, {}, &advance) == MOSAIC_OK);
    MOSAIC_CHECK(session.is_complete() && session.checkpoint().y[0] == 2.0);
}

}  // namespace

int main() {
    test_rounded_landing();
    std::printf("Running M10-N02 poly_cpu_backbone suite...\n");
    test_n02_a1_explicit_orders_and_a3_persistent_session();
    test_n02_a1_lawson_and_magnus_krylov();
    test_n02_a1_a4_rodas5p_all_backends();
    test_n02_a1_bdf2_to_bdf5_orders();
    test_n02_a2_canonical_stiff_suite();
    test_work_model_cpu_exact_and_overflow();
    std::printf("test_poly_cpu_backbone: ALL PASSED (0 hot-loop heap allocs, all N02-A1..A4 verified)\n");
    return 0;
}
