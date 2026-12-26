// M10P-N01 persistent multi-output CPU driver supporting unclipped dense output
// (DOPRI5_DENSE/TSIT5_DENSE), legacy clipped (DOPRI5/TSIT5), and RODAS5P_BANDED.
// Zero LibTorch / zero libcudart dependencies (links ONLY to weaveode_core).
// CLI: mosaic_cohort_cpu_v10p <cal|confirm> <case_id:0..3> <RODAS5P_BANDED|DOPRI5_DENSE|TSIT5_DENSE|DOPRI5|TSIT5> <rtol> <atol>
#include "mosaic_ode/poly_backbone.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace mosaic_ode;

namespace {

struct BrusselatorCtx {
    std::size_t N{32};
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

}  // namespace

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    const bool is_cal = std::strcmp(argv[1], "cal") == 0;
    const bool is_confirm = std::strcmp(argv[1], "confirm") == 0;
    if (!is_cal && !is_confirm) return 2;
    const int id = std::atoi(argv[2]);
    if (id < 0 || id > 3) return 2;
    const char *route = argv[3];
    char *end_r = nullptr;
    char *end_a = nullptr;
    const double rtol = std::strtod(argv[4], &end_r);
    const double atol = std::strtod(argv[5], &end_a);
    if (!end_r || *end_r != '\0' || !end_a || *end_a != '\0' ||
        !(rtol > 0.0) || !(atol > 0.0) || !std::isfinite(rtol) || !std::isfinite(atol)) {
        return 2;
    }

    const std::size_t n = is_cal
                              ? std::array<std::size_t, 4>{256, 1024, 512, 1024}[id]
                              : std::array<std::size_t, 4>{512, 2048, 2048, 4096}[id];
    const int side = is_cal
                         ? (id == 2 ? 16 : 32)
                         : (id == 2 ? 32 : 64);

    std::vector<double> y(101 * n), dy(n);
    if (std::fread(y.data(), sizeof(double), n, stdin) != n) return 2;

    double t[101];
    for (int j = 0; j <= 100; ++j) {
        t[j] = static_cast<double>(j) * (id == 2 ? 1.0 : 0.1);
    }

    BrusselatorCtx b{n / 2};
    int side_mut = side;
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = n;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1;
    sys.rhs = (id < 2) ? brusselator_rhs : rhs2;

    AdaptiveStepConfig cfg{};
    cfg.rtol = rtol;
    cfg.atol = atol;
    cfg.max_attempts = 100000;

    mosaic_work_counters work{};
    double last_bwd_err = 0.0;
    const auto start = std::chrono::steady_clock::now();

    if (std::strcmp(route, "RODAS5P_BANDED") == 0) {
        if (id >= 2) return 2;
        sys.has_banded_structure = 1;
        sys.lower_bandwidth = 2;
        sys.upper_bandwidth = 2;
        sys.jacobian_banded = brusselator_jac_banded;
        Rodas5pWorkspace w;
        if (w.configure_schedule(
                Rodas5pBackend::Banded, sys, &b, MOSAIC_DERIV_PROVIDED_ONLY,
                y.data(), t, 101, cfg) != MOSAIC_OK) {
            return 3;
        }
        for (int j = 1; j <= 100; ++j) {
            SessionAdvance adv{};
            if (w.advance_to(t[j], 100000, {}, &adv) != MOSAIC_OK ||
                w.checkpoint().t != t[j] ||
                adv != (j == 100 ? SessionAdvance::Complete : SessionAdvance::Checkpoint)) {
                return 3;
            }
            std::copy_n(w.checkpoint().y, n, y.data() + static_cast<std::size_t>(j) * n);
        }
        work = w.counters();
        last_bwd_err = w.last_backward_error();
    } else if (std::strcmp(route, "DOPRI5_DENSE") == 0 || std::strcmp(route, "TSIT5_DENSE") == 0) {
        const auto method = (std::strcmp(route, "TSIT5_DENSE") == 0)
                                ? ExplicitRkMethod::Tsit5
                                : ExplicitRkMethod::Dopri5;
        cfg.unclipped_dense_schedule = true;
        PersistentExplicitSession w;
        void *ctx = (id < 2) ? static_cast<void *>(&b) : static_cast<void *>(&side_mut);
        if (w.configure(method, sys, ctx, y.data(), t, 101, cfg) != MOSAIC_OK) {
            return 4;
        }
        int out_j = 1;
        while (!w.is_complete()) {
            SessionAdvance adv{};
            if (w.advance_one_step(100000, {}, &adv) != MOSAIC_OK ||
                (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                return 5;
            }
            while (out_j <= 100 && t[out_j] <= w.last_step_t1()) {
                if (w.next_output_via_dense(t[out_j], y.data() + static_cast<std::size_t>(out_j) * n) !=
                    MOSAIC_OK) {
                    return 5;
                }
                ++out_j;
            }
        }
        if (out_j != 101) return 5;
        work = w.counters();
    } else if (std::strcmp(route, "DOPRI5") == 0 || std::strcmp(route, "TSIT5") == 0) {
        const auto method = (std::strcmp(route, "TSIT5") == 0)
                                ? ExplicitRkMethod::Tsit5
                                : ExplicitRkMethod::Dopri5;
        PersistentExplicitSession w;
        void *ctx = (id < 2) ? static_cast<void *>(&b) : static_cast<void *>(&side_mut);
        if (w.configure(method, sys, ctx, y.data(), t, 101, cfg) != MOSAIC_OK) {
            return 4;
        }
        for (int j = 1; j <= 100; ++j) {
            SessionAdvance adv{};
            if (w.advance_to(t[j], 100000, {}, &adv) != MOSAIC_OK ||
                w.checkpoint().t != t[j] ||
                adv != (j == 100 ? SessionAdvance::Complete : SessionAdvance::Checkpoint)) {
                return 5;
            }
            std::copy_n(w.checkpoint().y, n, y.data() + static_cast<std::size_t>(j) * n);
        }
        work = w.counters();
    } else {
        return 2;
    }

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(
        stderr,
        "{\"solver_seconds\":%.9f,\"rhs_evals\":%llu,\"jacobian_evals\":%llu,"
        "\"linear_factorizations\":%llu,\"accepted_steps\":%llu,\"rejected_steps\":%llu,"
        "\"last_backward_error\":%.3e}\n",
        elapsed,
        static_cast<unsigned long long>(work.rhs_evals),
        static_cast<unsigned long long>(work.jacobian_evals),
        static_cast<unsigned long long>(work.linear_factorizations),
        static_cast<unsigned long long>(work.accepted_steps),
        static_cast<unsigned long long>(work.rejected_steps),
        last_bwd_err);

    sys.rhs((id < 2) ? static_cast<void *>(&b) : static_cast<void *>(&side_mut),
            0.0, y.data(), n, dy.data());
    return (std::fwrite(dy.data(), sizeof(double), n, stdout) == n &&
            std::fwrite(y.data(), sizeof(double), y.size(), stdout) == y.size())
               ? 0
               : 6;
}
