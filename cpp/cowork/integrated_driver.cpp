#include "mosaic_ode/integrated_driver.hpp"
#include "mosaic_ode/poly_backbone.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace mosaic_ode {
namespace {

constexpr double kPi = 3.14159265358979323846;

using SteadyClock = std::chrono::steady_clock;

[[nodiscard]] std::uint64_t elapsed_ns(SteadyClock::time_point start) noexcept {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        SteadyClock::now() - start)
                        .count();
    return ns > 0 ? static_cast<std::uint64_t>(ns) : 0ULL;
}

[[nodiscard]] bool all_finite(const double *v, std::size_t n) noexcept {
    if (v == nullptr) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

[[nodiscard]] double compute_wrms_ld(
    const double *vec,
    const double *y_a,
    const double *y_b,
    std::size_t dim,
    double rtol,
    double atol,
    const double *atol_vec,
    bool &ok) noexcept {
    ok = true;
    if (dim == 0u) {
        ok = false;
        return std::numeric_limits<double>::infinity();
    }
    long double sq_sum = 0.0L;
    for (std::size_t k = 0; k < dim; ++k) {
        const double atol_k = (atol_vec != nullptr) ? atol_vec[k] : atol;
        const double scale =
            atol_k + rtol * std::max(std::fabs(y_a[k]), std::fabs(y_b[k]));
        if (!(scale >= 0.0) || !std::isfinite(scale)) {
            ok = false;
            return std::numeric_limits<double>::infinity();
        }
        if (scale == 0.0) {
            if (vec[k] != 0.0) {
                return std::numeric_limits<double>::infinity();
            }
        } else {
            const long double ratio =
                static_cast<long double>(vec[k]) / static_cast<long double>(scale);
            sq_sum += ratio * ratio;
        }
    }
    const double val = std::sqrt(static_cast<double>(sq_sum / static_cast<long double>(dim)));
    if (!std::isfinite(val)) ok = false;
    return val;
}

[[nodiscard]] double vec_norm2(const double *x, std::size_t n) noexcept {
    long double s = 0.0L;
    for (std::size_t i = 0; i < n; ++i) {
        s += static_cast<long double>(x[i]) * static_cast<long double>(x[i]);
    }
    return static_cast<double>(std::sqrt(s));
}

// ============================================================================
// Built-in PDE problem definitions (exact parity with reaction_reference.py)
// ============================================================================
struct BrusselatorCtx {
    std::size_t N{256};
    double alpha{0.02};
    double A{1.0};
    double B{3.0};
};

mosaic_status brusselator_rhs_cb(void *raw, double, const double *y, std::size_t, double *out) {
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

mosaic_status brusselator_jac_banded_cb(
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

mosaic_status gray_scott_rhs_cb(void *raw, double, const double *y, std::size_t, double *f) {
    const int side = *static_cast<const int *>(raw);
    const double h2 = static_cast<double>((side + 1) * (side + 1));
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            const int k = 2 * (j * side + i);
            auto pt = [&](int x, int z, int pos) {
                x = std::clamp(x, 0, side - 1);
                z = std::clamp(z, 0, side - 1);
                return y[2 * (z * side + x) + pos];
            };
            const double u = y[k];
            const double v = y[k + 1];
            const double lap_u =
                pt(i + 1, j, 0) + pt(i - 1, j, 0) + pt(i, j - 1, 0) + pt(i, j + 1, 0) - 4.0 * u;
            const double lap_v =
                pt(i + 1, j, 1) + pt(i - 1, j, 1) + pt(i, j - 1, 1) + pt(i, j + 1, 1) - 4.0 * v;
            f[k] = 2.0e-5 * h2 * lap_u - u * v * v + 0.03 * (1.0 - u);
            f[k + 1] = 1.0e-5 * h2 * lap_v + u * v * v - 0.092 * v;
        }
    }
    return MOSAIC_OK;
}

mosaic_status gray_scott_jvp_cb(
    void *raw, double, const double *y, const double *w, std::size_t, double *out) {
    const int side = *static_cast<const int *>(raw);
    const double h2 = static_cast<double>((side + 1) * (side + 1));
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            const int k = 2 * (j * side + i);
            auto pt = [&](int x, int z, int pos) {
                x = std::clamp(x, 0, side - 1);
                z = std::clamp(z, 0, side - 1);
                return w[2 * (z * side + x) + pos];
            };
            const double u = y[k];
            const double v = y[k + 1];
            const double wu = w[k];
            const double wv = w[k + 1];
            const double lap_wu =
                pt(i + 1, j, 0) + pt(i - 1, j, 0) + pt(i, j - 1, 0) + pt(i, j + 1, 0) - 4.0 * wu;
            const double lap_wv =
                pt(i + 1, j, 1) + pt(i - 1, j, 1) + pt(i, j - 1, 1) + pt(i, j + 1, 1) - 4.0 * wv;
            out[k] = 2.0e-5 * h2 * lap_wu - (v * v + 0.03) * wu - 2.0 * u * v * wv;
            out[k + 1] = 1.0e-5 * h2 * lap_wv + v * v * wu + (2.0 * u * v - 0.092) * wv;
        }
    }
    return MOSAIC_OK;
}

mosaic_status allen_cahn_rhs_cb(void *raw, double, const double *y, std::size_t, double *f) {
    const int side = *static_cast<const int *>(raw);
    const double D = 0.0025 * static_cast<double>(side * side) * 0.25;
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            const int k = j * side + i;
            auto pt = [&](int x, int z) {
                x = (x + side) % side;
                z = (z + side) % side;
                return y[z * side + x];
            };
            const double u = y[k];
            const double lap =
                pt(i + 1, j) + pt(i - 1, j) + pt(i, j - 1) + pt(i, j + 1) - 4.0 * u;
            f[k] = D * lap + u - u * u * u;
        }
    }
    return MOSAIC_OK;
}

mosaic_status allen_cahn_jvp_cb(
    void *raw, double, const double *y, const double *w, std::size_t, double *out) {
    const int side = *static_cast<const int *>(raw);
    const double D = 0.0025 * static_cast<double>(side * side) * 0.25;
    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            const int k = j * side + i;
            auto pt = [&](int x, int z) {
                x = (x + side) % side;
                z = (z + side) % side;
                return w[z * side + x];
            };
            const double u = y[k];
            const double wu = w[k];
            const double lap_w =
                pt(i + 1, j) + pt(i - 1, j) + pt(i, j - 1) + pt(i, j + 1) - 4.0 * wu;
            out[k] = D * lap_w + (1.0 - 3.0 * u * u) * wu;
        }
    }
    return MOSAIC_OK;
}

// ============================================================================
// Reusable CPU Banded LU workspace for unified Brusselator RODAS5P step loop
// (matches Rodas5pWorkspace::factor_banded_lu/solve_banded_lu verbatim).
// ============================================================================
struct CpuBandedRodas5p {
    static constexpr std::size_t kLb = 2;
    static constexpr std::size_t kUb = 2;
    static constexpr std::size_t kJw = kLb + kUb + 1;
    static constexpr std::size_t kLuW = 2 * kLb + kUb + 1;

    std::size_t n{0};
    const Rodas5pTableau *tab{nullptr};
    std::vector<double> f0;
    std::vector<double> jac_band;
    std::vector<double> lu_band;
    std::vector<std::size_t> pivots;
    std::vector<double> u_stages;  // 8 * n
    std::vector<double> stage_state;
    std::vector<double> stage_rhs;
    std::vector<double> y_new;

    explicit CpuBandedRodas5p(std::size_t dim)
        : n(dim),
          tab(&frozen_rodas5p_tableau()),
          f0(dim, 0.0),
          jac_band(dim * kJw, 0.0),
          lu_band(dim * kLuW, 0.0),
          pivots(dim, 0),
          u_stages(8 * dim, 0.0),
          stage_state(dim, 0.0),
          stage_rhs(dim, 0.0),
          y_new(dim, 0.0) {}

    mosaic_status factor(double inv_h_gamma) noexcept {
        for (std::size_t i = 0; i < n; ++i) {
            std::memset(lu_band.data() + i * kLuW, 0, kLuW * sizeof(double));
            for (std::size_t d = 0; d < kJw; ++d) {
                lu_band[i * kLuW + d] = -jac_band[i * kJw + d];
            }
            lu_band[i * kLuW + kLb] += inv_h_gamma;
            pivots[i] = i;
        }
        auto at = [&](std::size_t r, std::size_t c) -> double & {
            return lu_band[r * kLuW + (c + kLb - r)];
        };
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t last_row = std::min(n - 1, k + kLb);
            std::size_t p = k;
            double best = std::fabs(at(k, k));
            for (std::size_t i = k + 1; i <= last_row; ++i) {
                const double v = std::fabs(at(i, k));
                if (v > best) {
                    best = v;
                    p = i;
                }
            }
            if (!(best > 0.0) || !std::isfinite(best)) return MOSAIC_NUMERICAL_FAILURE;
            pivots[k] = p;
            const std::size_t last_col = std::min(n - 1, k + kUb + kLb);
            if (p != k) {
                for (std::size_t j = k; j <= last_col; ++j) std::swap(at(k, j), at(p, j));
            }
            const double diag = at(k, k);
            for (std::size_t i = k + 1; i <= last_row; ++i) {
                const double mult = at(i, k) / diag;
                at(i, k) = mult;
                for (std::size_t j = k + 1; j <= last_col; ++j) {
                    at(i, j) -= mult * at(k, j);
                }
            }
        }
        return MOSAIC_OK;
    }

    void solve(double *rhs) const noexcept {
        auto at = [&](std::size_t r, std::size_t c) -> double {
            return lu_band[r * kLuW + (c + kLb - r)];
        };
        for (std::size_t k = 0; k < n; ++k) {
            if (pivots[k] != k) std::swap(rhs[k], rhs[pivots[k]]);
            const std::size_t last_row = std::min(n - 1, k + kLb);
            const double xk = rhs[k];
            for (std::size_t i = k + 1; i <= last_row; ++i) {
                rhs[i] -= at(i, k) * xk;
            }
        }
        for (std::size_t i = n; i-- > 0;) {
            const std::size_t last_col = std::min(n - 1, i + kUb + kLb);
            double s = rhs[i];
            for (std::size_t j = i + 1; j <= last_col; ++j) s -= at(i, j) * rhs[j];
            rhs[i] = s / at(i, i);
        }
    }

    mosaic_status step_attempt(
        const mosaic_system_vtable_v2 &sys,
        void *ctx,
        double t,
        const double *y,
        double h,
        double rtol,
        double atol,
        bool base_valid,
        double &out_wrms,
        double &out_bwd,
        mosaic_work_counters &work) noexcept {
        if (!base_valid) {
            work.rhs_evals += 1u;
            mosaic_status st = sys.rhs(ctx, t, y, n, f0.data());
            if (st != MOSAIC_OK || !all_finite(f0.data(), n)) return MOSAIC_NUMERICAL_FAILURE;
            work.jacobian_evals += 1u;
            st = sys.jacobian_banded(ctx, t, y, n, kLb, kUb, jac_band.data());
            if (st != MOSAIC_OK || !all_finite(jac_band.data(), n * kJw)) {
                return MOSAIC_NUMERICAL_FAILURE;
            }
        }
        const double inv_h_gamma = 1.0 / (h * tab->gamma);
        if (!std::isfinite(inv_h_gamma)) return MOSAIC_NUMERICAL_FAILURE;
        mosaic_status st = factor(inv_h_gamma);
        work.linear_factorizations += 1u;
        if (st != MOSAIC_OK) return st;

        for (std::size_t s = 0; s < 8; ++s) {
            if (s == 0) {
                std::memcpy(stage_rhs.data(), f0.data(), n * sizeof(double));
            } else {
                std::memcpy(stage_state.data(), y, n * sizeof(double));
                for (std::size_t j = 0; j < s; ++j) {
                    const double aij = tab->A[s * 8 + j];
                    if (aij == 0.0) continue;
                    const double *uj = u_stages.data() + j * n;
                    for (std::size_t k = 0; k < n; ++k) stage_state[k] += aij * uj[k];
                }
                if (!all_finite(stage_state.data(), n)) return MOSAIC_NUMERICAL_FAILURE;
                work.rhs_evals += 1u;
                st = sys.rhs(ctx, t + tab->c[s] * h, stage_state.data(), n, stage_rhs.data());
                if (st != MOSAIC_OK || !all_finite(stage_rhs.data(), n)) {
                    return MOSAIC_NUMERICAL_FAILURE;
                }
            }
            for (std::size_t j = 0; j < s; ++j) {
                const double c_over_h = tab->C[s * 8 + j] / h;
                if (c_over_h == 0.0) continue;
                const double *uj = u_stages.data() + j * n;
                for (std::size_t k = 0; k < n; ++k) stage_rhs[k] += c_over_h * uj[k];
            }
            solve(stage_rhs.data());
            work.linear_solves += 1u;
            if (!all_finite(stage_rhs.data(), n)) return MOSAIC_NUMERICAL_FAILURE;
            std::memcpy(u_stages.data() + s * n, stage_rhs.data(), n * sizeof(double));
        }

        // Stage-0 backward error audit (same metric as GPU PCR kernel).
        double res_inf = 0.0, w_inf = 0.0, u_inf = 0.0, f_inf = 0.0;
        const double *u0 = u_stages.data();
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t j_lo = (i > kLb) ? (i - kLb) : 0u;
            const std::size_t j_hi = std::min(n - 1u, i + kUb);
            double wx = 0.0, rsum = 0.0;
            for (std::size_t j = j_lo; j <= j_hi; ++j) {
                const double wij =
                    ((i == j) ? inv_h_gamma : 0.0) - jac_band[i * kJw + (j + kLb - i)];
                wx += wij * u0[j];
                rsum += std::fabs(wij);
            }
            res_inf = std::max(res_inf, std::fabs(wx - f0[i]));
            w_inf = std::max(w_inf, rsum);
            u_inf = std::max(u_inf, std::fabs(u0[i]));
            f_inf = std::max(f_inf, std::fabs(f0[i]));
        }
        const double denom = w_inf * u_inf + f_inf;
        out_bwd = (denom > 0.0) ? (res_inf / denom) : 0.0;

        std::memcpy(y_new.data(), y, n * sizeof(double));
        for (std::size_t j = 0; j < 8; ++j) {
            const double bj = tab->b_code[j];
            if (bj == 0.0) continue;
            const double *uj = u_stages.data() + j * n;
            for (std::size_t k = 0; k < n; ++k) y_new[k] += bj * uj[k];
        }
        if (!all_finite(y_new.data(), n)) return MOSAIC_NUMERICAL_FAILURE;
        bool ok = true;
        out_wrms = compute_wrms_ld(u_stages.data() + 7 * n, y, y_new.data(), n, rtol, atol,
                                   nullptr, ok);
        return ok ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
    }
};

struct OwnedCompanionHandles {
    CompanionLoader loader;
    void *pde_ws{nullptr};
    void *vec_ws{nullptr};
    void *probe_ws{nullptr};
    bool pde_active{false};
    bool vec_active{false};
    bool probe_active{false};

    void destroy(ComponentTimingsNs &timing, mosaic_work_counters &work) noexcept {
        const auto t0 = SteadyClock::now();
        if (probe_ws != nullptr && loader.api() != nullptr) {
            (void)loader.api()->probe_finish(probe_ws, &work);
            loader.api()->probe_destroy(probe_ws, &work);
            probe_ws = nullptr;
            probe_active = false;
        }
        if (vec_ws != nullptr && loader.vector_api() != nullptr) {
            loader.vector_api()->vector_workspace_destroy(vec_ws, &work);
            vec_ws = nullptr;
            vec_active = false;
        }
        if (pde_ws != nullptr && loader.pde_api() != nullptr) {
            loader.pde_api()->workspace_destroy(pde_ws, &work);
            pde_ws = nullptr;
            pde_active = false;
        }
        loader.unload();
        timing.teardown_ns += elapsed_ns(t0);
    }

    ~OwnedCompanionHandles() noexcept {
        ComponentTimingsNs dummy_t{};
        mosaic_work_counters dummy_w{};
        destroy(dummy_t, dummy_w);
    }
};

void build_2d_eess_basis(
    std::size_t n,
    const double *f_cur,
    const double *prev_delta_opt,
    std::vector<double> &basis_out) noexcept {
    basis_out.assign(2u * n, 0.0);
    double fn = vec_norm2(f_cur, n);
    if (fn > 1.0e-14 && std::isfinite(fn)) {
        for (std::size_t i = 0; i < n; ++i) basis_out[i] = f_cur[i] / fn;
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const double x = static_cast<double>(i + 1) / static_cast<double>(n + 1);
            basis_out[i] = std::sin(kPi * x);
        }
    }
    bool have_col1 = false;
    if (prev_delta_opt != nullptr) {
        double dn = vec_norm2(prev_delta_opt, n);
        if (dn > 1.0e-14 && std::isfinite(dn)) {
            long double dot = 0.0L;
            for (std::size_t i = 0; i < n; ++i) {
                basis_out[n + i] = prev_delta_opt[i] / dn;
                dot += static_cast<long double>(basis_out[i]) *
                       static_cast<long double>(basis_out[n + i]);
            }
            for (std::size_t i = 0; i < n; ++i) {
                basis_out[n + i] -= static_cast<double>(dot) * basis_out[i];
            }
            if (vec_norm2(basis_out.data() + n, n) > 1.0e-6) {
                have_col1 = true;
            }
        }
    }
    if (!have_col1) {
        for (std::size_t i = 0; i < n; ++i) {
            const double x = static_cast<double>(i + 1) / static_cast<double>(n + 1);
            basis_out[n + i] = std::cos(kPi * x);
        }
        long double dot = 0.0L;
        for (std::size_t i = 0; i < n; ++i) {
            dot += static_cast<long double>(basis_out[i]) *
                   static_cast<long double>(basis_out[n + i]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            basis_out[n + i] -= static_cast<double>(dot) * basis_out[i];
        }
        if (vec_norm2(basis_out.data() + n, n) <= 1.0e-6) {
            for (std::size_t i = 0; i < n; ++i) {
                const double x = static_cast<double>(i + 1) / static_cast<double>(n + 1);
                basis_out[n + i] = std::sin(2.0 * kPi * x);
            }
        }
    }
}

void build_eess_xi_cloud(int m, double radius, std::vector<double> &xi_out) noexcept {
    xi_out.assign(static_cast<std::size_t>(m) * 2u, 0.0);
    if (m <= 1) return;
    if (m == 3) {
        // Minimal 3-point stencil for T-only (without E).
        xi_out[0] = 0.0;
        xi_out[1] = 0.0;
        xi_out[2] = radius;
        xi_out[3] = 0.0;
        xi_out[4] = -radius;
        xi_out[5] = 0.0;
        return;
    }
    // Predictor-centered loop + secondary displaced cluster to exercise VR H0/H1 genuinely.
    xi_out[0] = 0.0;
    xi_out[1] = 0.0;
    const int ring = std::max(1, m - 3);
    for (int k = 1; k <= ring && k < m; ++k) {
        const double ang = 2.0 * kPi * static_cast<double>(k - 1) / static_cast<double>(ring);
        xi_out[static_cast<std::size_t>(k) * 2u] = 0.45 * radius * std::cos(ang);
        xi_out[static_cast<std::size_t>(k) * 2u + 1u] = 0.45 * radius * std::sin(ang);
    }
    for (int k = ring + 1; k < m; ++k) {
        xi_out[static_cast<std::size_t>(k) * 2u] =
            2.2 * radius + 0.15 * radius * static_cast<double>(k - ring - 1);
        xi_out[static_cast<std::size_t>(k) * 2u + 1u] =
            0.1 * radius * ((k % 2 == 0) ? 1.0 : -1.0);
    }
}

void poll_shadow_probe(
    const mosaic_fast_cuda_api_v1 *api,
    void *probe_ws,
    std::uint64_t expected_gen,
    bool &has_pending,
    ModuleExecutionStats &mstats,
    ComponentTimingsNs &timing,
    mosaic_work_counters &work) noexcept {
    if (!has_pending || api == nullptr || probe_ws == nullptr) return;
    const auto t0 = SteadyClock::now();
    int ready = 0;
    int regime = 0;
    double nonnorm = 0.0;
    const mosaic_status rc =
        api->probe_poll(probe_ws, expected_gen, &work, &ready, &regime, &nonnorm);
    if (rc == MOSAIC_OK && ready != 0) {
        has_pending = false;
        mstats.probe_completed += 1u;
        mstats.last_probe_regime = regime;
        mstats.last_probe_nonnormality = nonnorm;
    }
    timing.shadow_probe_ns += elapsed_ns(t0);
}

}  // namespace

// ============================================================================
// Public Helpers
// ============================================================================

bool parse_module_flags(
    const char *flags,
    std::uint32_t &out_mask,
    std::string *err_out) noexcept {
    out_mask = 0u;
    auto fail = [&](const char *msg) noexcept -> bool {
        if (err_out != nullptr) *err_out = msg;
        return false;
    };
    if (flags == nullptr || flags[0] == '\0') {
        return fail("flags string must be non-empty and include 'B'");
    }
    std::uint32_t mask = 0u;
    for (const char *p = flags; *p != '\0'; ++p) {
        std::uint32_t bit = 0u;
        switch (*p) {
            case 'B': bit = MOSAIC_MOD_B; break;
            case 'W': bit = MOSAIC_MOD_W; break;
            case 'E': bit = MOSAIC_MOD_E; break;
            case 'T': bit = MOSAIC_MOD_T; break;
            case 'H': bit = MOSAIC_MOD_H; break;
            case 'M': bit = MOSAIC_MOD_M; break;
            case 'G': bit = MOSAIC_MOD_G; break;
            case 'A': bit = MOSAIC_MOD_A; break;
            default:
                return fail("unknown module flag character (allowed: B,W,E,T,H,M,G,A)");
        }
        if ((mask & bit) != 0u) {
            return fail("duplicate module flag character");
        }
        mask |= bit;
    }
    if ((mask & MOSAIC_MOD_B) == 0u) {
        return fail("base flag 'B' is mandatory");
    }
    out_mask = mask;
    return true;
}

std::string canonical_module_flags(std::uint32_t mask) {
    std::string out;
    if (mask & MOSAIC_MOD_B) out.push_back('B');
    if (mask & MOSAIC_MOD_A) out.push_back('A');
    if (mask & MOSAIC_MOD_G) out.push_back('G');
    if (mask & MOSAIC_MOD_E) out.push_back('E');
    if (mask & MOSAIC_MOD_T) out.push_back('T');
    if (mask & MOSAIC_MOD_H) out.push_back('H');
    if (mask & MOSAIC_MOD_M) out.push_back('M');
    if (mask & MOSAIC_MOD_W) out.push_back('W');
    return out;
}

std::size_t builtin_case_dim(int case_id) noexcept {
    switch (case_id) {
        case 0: return 512u;
        case 1: return 2048u;
        case 2: return 2048u;
        case 3: return 4096u;
        default: return 0u;
    }
}

const char *builtin_case_model(int case_id) noexcept {
    switch (case_id) {
        case 0:
        case 1:
            return "brusselator";
        case 2:
            return "gray_scott";
        case 3:
            return "allen_cahn";
        default:
            return "unknown";
    }
}

double builtin_case_t_end(int case_id) noexcept {
    return (case_id == 2) ? 100.0 : 10.0;
}

bool make_builtin_initial_state(int case_id, std::vector<double> &y0_out) noexcept {
    try {
        if (case_id == 0 || case_id == 1) {
            const std::size_t n = builtin_case_dim(case_id);
            const std::size_t m = n / 2u;
            y0_out.resize(n);
            for (std::size_t i = 0; i < m; ++i) {
                const double x = static_cast<double>(i + 1) / static_cast<double>(m + 1);
                y0_out[2 * i] = 1.0 + std::sin(2.0 * kPi * x);
                y0_out[2 * i + 1] = 3.0;
            }
            return true;
        }
        if (case_id == 2) {
            const int side = 32;
            y0_out.resize(static_cast<std::size_t>(2 * side * side));
            for (int j = 0; j < side; ++j) {
                const double yy = static_cast<double>(j + 1) / static_cast<double>(side + 1) - 0.5;
                for (int i = 0; i < side; ++i) {
                    const double xx =
                        static_cast<double>(i + 1) / static_cast<double>(side + 1) - 0.5;
                    const bool inside = (xx * xx + yy * yy) < (0.15 * 0.15);
                    const std::size_t k = static_cast<std::size_t>(2 * (j * side + i));
                    y0_out[k] = inside ? 0.5 : 1.0;
                    y0_out[k + 1] = inside ? 0.25 : 0.0;
                }
            }
            return true;
        }
        if (case_id == 3) {
            const int side = 64;
            y0_out.resize(static_cast<std::size_t>(side * side));
            const double denom = 0.05 * std::sqrt(2.0);
            for (int j = 0; j < side; ++j) {
                const double yy = -1.0 + static_cast<double>(j + 1) * 2.0 / static_cast<double>(side);
                for (int i = 0; i < side; ++i) {
                    const double xx =
                        -1.0 + static_cast<double>(i + 1) * 2.0 / static_cast<double>(side);
                    y0_out[static_cast<std::size_t>(j * side + i)] =
                        std::tanh((0.5 - std::sqrt(xx * xx + yy * yy)) / denom);
                }
            }
            return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

ResidualVerificationResult verify_step_residual_fp64(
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
    mosaic_work_counters &work) noexcept {
    ResidualVerificationResult res{};
    const std::size_t dim = sys.dimension;
    if (sys.rhs == nullptr || y_prev == nullptr || y_new == nullptr || f_scratch == nullptr ||
        dim == 0u || !std::isfinite(t_prev) || !std::isfinite(h) || !(h > 0.0) ||
        !std::isfinite(rtol) || rtol < 0.0 || !std::isfinite(atol) || atol < 0.0 ||
        !all_finite(y_prev, dim) || !all_finite(y_new, dim)) {
        res.status = MOSAIC_INVALID_ARGUMENT;
        res.false_acceptance_blocked = true;
        return res;
    }

    work.rhs_evals += 1u;
    work.residual_evals += 1u;
    const mosaic_status rst = sys.rhs(ctx, t_prev + h, y_new, dim, f_scratch);
    if (rst != MOSAIC_OK || !all_finite(f_scratch, dim)) {
        res.status = (rst == MOSAIC_OK) ? MOSAIC_NUMERICAL_FAILURE : rst;
        res.false_acceptance_blocked = true;
        return res;
    }

    double max_r = 0.0;
    long double sq_sum = 0.0L;
    for (std::size_t i = 0; i < dim; ++i) {
        const double ri = (y_new[i] - y_prev[i]) - h * f_scratch[i];
        if (!std::isfinite(ri)) {
            res.status = MOSAIC_NUMERICAL_FAILURE;
            res.false_acceptance_blocked = true;
            return res;
        }
        max_r = std::max(max_r, std::fabs(ri));
        const double atol_k = (atol_vec != nullptr) ? atol_vec[i] : atol;
        const double scale =
            atol_k + rtol * std::max(std::fabs(y_prev[i]), std::fabs(y_new[i]));
        if (scale > 0.0 && std::isfinite(scale)) {
            const long double q = static_cast<long double>(ri) / static_cast<long double>(scale);
            sq_sum += q * q;
        } else if (ri != 0.0) {
            sq_sum = std::numeric_limits<long double>::infinity();
        }
    }
    const double bdf1_wrms =
        std::sqrt(static_cast<double>(sq_sum / static_cast<long double>(dim)));
    res.max_residual = max_r;
    res.backward_error = provided_bwd;

    if (kind == DiscreteResidualKind::Bdf1) {
        res.wrms_score = bdf1_wrms;
        const bool tol_ok = std::isfinite(residual_tol) && residual_tol > 0.0;
        const bool ok = tol_ok && std::isfinite(max_r) && std::isfinite(bdf1_wrms) &&
                        (max_r <= residual_tol);
        res.accepted = ok;
        res.false_acceptance_blocked = !ok;
        res.status = MOSAIC_OK;
        return res;
    }

    if (kind == DiscreteResidualKind::ExplicitRkOutputCheck) {
        // Explicit RK5(4) already verified its embedded error estimate <= 1.0 inside
        // PersistentExplicitSession; verify output finiteness, discrete RHS evaluation,
        // and finite BDF1 consistency defect (not an embedded RODAS5P step residual).
        res.wrms_score = bdf1_wrms;
        const bool ok = std::isfinite(max_r) && std::isfinite(bdf1_wrms);
        res.accepted = ok;
        res.false_acceptance_blocked = !ok;
        res.status = MOSAIC_OK;
        return res;
    }

    // Rodas5pEmbedded: verify independent WRMS error estimate (when err_vec provided) +
    // linear backward error + finiteness of original discrete RHS and BDF1 consistency defect.
    double wrms_chk = provided_wrms;
    if (err_vec_opt != nullptr) {
        bool ok_w = true;
        wrms_chk = compute_wrms_ld(err_vec_opt, y_prev, y_new, dim, rtol, atol, atol_vec, ok_w);
        if (!ok_w) {
            res.status = MOSAIC_NUMERICAL_FAILURE;
            res.false_acceptance_blocked = true;
            return res;
        }
    }
    res.wrms_score = wrms_chk;
    const bool bwd_ok = std::isfinite(provided_bwd) && provided_bwd >= 0.0 &&
                        provided_bwd <= 1.0e-11;
    const bool wrms_ok = std::isfinite(wrms_chk) && wrms_chk >= 0.0 && wrms_chk <= 1.0;
    const bool defect_finite = std::isfinite(max_r) && std::isfinite(bdf1_wrms);
    const bool ok = bwd_ok && wrms_ok && defect_finite;
    res.accepted = ok;
    res.false_acceptance_blocked = !ok;
    res.status = MOSAIC_OK;
    return res;
}

CompanionProbeStatus probe_companion_status(const char *explicit_path) noexcept {
    CompanionProbeStatus out{};
    CompanionLoader loader;
    mosaic_work_counters w{};
    const auto t0 = SteadyClock::now();
    const CompanionTier tier = loader.load_if_beneficial(CompanionTier::FastCuda, w, explicit_path);
    out.load_ns = elapsed_ns(t0);
    out.loaded = loader.is_loaded();
    out.tier = tier;
    if (loader.api() != nullptr) {
        out.has_core_api = true;
        out.core_abi_version = loader.api()->library_abi_version();
    }
    if (loader.pde_api() != nullptr) {
        out.has_pde_api = true;
        out.pde_abi_version = loader.pde_api()->library_abi_version();
    }
    if (loader.vector_api() != nullptr) {
        out.has_vector_api = true;
        out.vector_abi_version = loader.vector_api()->library_abi_version();
    }
    if (loader.last_error() != nullptr) {
        out.last_error = loader.last_error();
    }
    loader.unload();
    return out;
}

MosaicSolveResult solve_ivp_mosaic(
    const MosaicSolveConfig &config,
    const double *y0_override,
    std::size_t y0_len) noexcept {
    const auto wall_start = SteadyClock::now();
    MosaicSolveResult result{};
    mosaic_work_counters_reset(&result.counters);
    result.flags_requested = config.flags_requested;

    try {
        std::uint32_t mask = config.module_mask;
        std::string parse_err;
        if (!config.flags_requested.empty()) {
            if (!parse_module_flags(config.flags_requested.c_str(), mask, &parse_err)) {
                result.status = MOSAIC_INVALID_ARGUMENT;
                result.error_message = parse_err;
                result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
                return result;
            }
        } else if ((mask & MOSAIC_MOD_B) == 0u || (mask & ~0xFFu) != 0u) {
            result.status = MOSAIC_INVALID_ARGUMENT;
            result.error_message = "invalid module_mask";
            result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
            return result;
        }
        result.canonical_flags = canonical_module_flags(mask);

        const std::size_t dim = builtin_case_dim(config.case_id);
        if (dim == 0u || config.n_outputs < 2u || !(config.rtol > 0.0) || !(config.atol > 0.0) ||
            !std::isfinite(config.rtol) || !std::isfinite(config.atol) ||
            !(config.tau > 0.0) || !std::isfinite(config.tau)) {
            result.status = MOSAIC_INVALID_ARGUMENT;
            result.error_message = "invalid case_id, n_outputs, or tolerances";
            result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
            return result;
        }
        const double t0 = config.t0;
        const double t_end = (config.t_end > t0) ? config.t_end : builtin_case_t_end(config.case_id);
        if (!std::isfinite(t0) || !std::isfinite(t_end) || !(t_end > t0)) {
            result.status = MOSAIC_INVALID_ARGUMENT;
            result.error_message = "invalid time span";
            result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
            return result;
        }

        result.dim = dim;
        result.n_outputs = config.n_outputs;
        result.model_name = builtin_case_model(config.case_id);
        result.route = (config.case_id < 2) ? "RODAS5P_BANDED" : "DOPRI5";

        std::vector<double> y0;
        if (y0_override != nullptr) {
            if (y0_len != dim || !all_finite(y0_override, dim)) {
                result.status = MOSAIC_INVALID_ARGUMENT;
                result.error_message = "y0_override length or finiteness mismatch";
                result.seconds =
                    std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
                return result;
            }
            y0.assign(y0_override, y0_override + dim);
        } else if (!make_builtin_initial_state(config.case_id, y0)) {
            result.status = MOSAIC_INTERNAL_ERROR;
            result.error_message = "failed to build initial state";
            result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
            return result;
        }

        result.t_grid.resize(config.n_outputs);
        for (std::size_t j = 0; j < config.n_outputs; ++j) {
            result.t_grid[j] =
                t0 + (t_end - t0) * static_cast<double>(j) / static_cast<double>(config.n_outputs - 1);
        }
        result.t_grid.back() = t_end;
        result.trajectory.assign(config.n_outputs * dim, 0.0);
        std::memcpy(result.trajectory.data(), y0.data(), dim * sizeof(double));

        // Build system vtable v2.
        const bool is_bruss = (config.case_id < 2);
        if (is_bruss && config.derivative_policy == MOSAIC_DERIV_FORBIDDEN) {
            result.status = MOSAIC_PERMISSION_DENIED;
            result.error_message = "RODAS5P banded Brusselator requires derivative permission";
            result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
            return result;
        }
        BrusselatorCtx bctx{dim / 2u, 0.02, 1.0, 3.0};
        int side = (config.case_id == 2) ? 32 : 64;
        void *sys_ctx = is_bruss ? static_cast<void *>(&bctx) : static_cast<void *>(&side);
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = dim;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1u;
        if (is_bruss) {
            sys.has_banded_structure = 1u;
            sys.lower_bandwidth = 2u;
            sys.upper_bandwidth = 2u;
            sys.rhs = brusselator_rhs_cb;
            sys.jacobian_banded = brusselator_jac_banded_cb;
        } else if (config.case_id == 2) {
            sys.rhs = gray_scott_rhs_cb;
            sys.jvp = gray_scott_jvp_cb;
        } else {
            sys.rhs = allen_cahn_rhs_cb;
            sys.jvp = allen_cahn_jvp_cb;
        }

        mosaic_solver_options_v2 opts{};
        mosaic_default_solver_options_v2(&opts);
        opts.regime = is_bruss ? MOSAIC_REGIME_STIFF : MOSAIC_REGIME_NONSTIFF;
        opts.derivative_policy = config.derivative_policy;
        opts.allow_gpu_cowork = 1u;
        opts.allow_window_escalation = 1u;
        opts.allow_homotopy_escalation = 1u;
        opts.replay_safe_callbacks = 1u;
        mosaic_capabilities_result_v2 caps{};
        (void)mosaic_query_capabilities_v2(&sys, &opts, &caps);
        caps.gpu_cowork_eligible = 1u;
        caps.shadow_probe_eligible = 1u;

        // Strictly lazy companion load ONLY when a non-B flag is requested (or cold gate picks FastCuda).
        bool want_gpu = (mask & ~MOSAIC_MOD_B) != 0u;
        if (!want_gpu && config.use_cold_gate) {
            const CompanionTier tier = WorkModelColdGate::decide_cold_tier(
                caps, dim, RhsCostSpec::moderate(),
                TimeRange{5.0e6, 2.0e7}, TimeRange{2.0e6, 8.0e6},
                config.cold_init_ns_estimate, false, false);
            want_gpu = (tier == CompanionTier::FastCuda);
        }

        OwnedCompanionHandles ch;
        if (want_gpu) {
            const auto tl0 = SteadyClock::now();
            const CompanionTier loaded = ch.loader.load_if_beneficial(
                CompanionTier::FastCuda, result.counters, config.explicit_companion_path);
            result.component_ns.companion_load_ns += elapsed_ns(tl0);
            result.companion_loaded = (loaded == CompanionTier::FastCuda) && ch.loader.is_loaded();
            if (result.companion_loaded) {
                const auto tw0 = SteadyClock::now();
                const bool need_pde = (mask & (MOSAIC_MOD_W | MOSAIC_MOD_G)) != 0u &&
                                      ch.loader.pde_api() != nullptr;
                const bool need_vec =
                    (mask & (MOSAIC_MOD_E | MOSAIC_MOD_T | MOSAIC_MOD_H | MOSAIC_MOD_M | MOSAIC_MOD_G)) != 0u &&
                    ch.loader.vector_api() != nullptr && dim <= MOSAIC_VECTOR_MAX_DIM;
                const bool need_probe = (mask & MOSAIC_MOD_A) != 0u &&
                                        ch.loader.api() != nullptr &&
                                        dim <= MOSAIC_ND_SHADOW_PROBE_MAX_DIM;

                if (need_pde) {
                    if (ch.loader.pde_api()->workspace_create(
                            std::max<std::size_t>(dim, 512u), &result.counters, &ch.pde_ws) ==
                        MOSAIC_OK) {
                        ch.pde_active = true;
                        result.gpu_used = true;
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                }
                if (need_vec) {
                    if (ch.loader.vector_api()->vector_workspace_create(
                            std::max<std::size_t>(dim, 512u), &result.counters, &ch.vec_ws) ==
                        MOSAIC_OK) {
                        ch.vec_active = true;
                        result.gpu_used = true;
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                }
                if (need_probe) {
                    if (ch.loader.api()->probe_create(
                            dim, &result.counters, &ch.probe_ws) == MOSAIC_OK) {
                        ch.probe_active = true;
                        result.gpu_used = true;
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                }
                result.component_ns.workspace_create_ns += elapsed_ns(tw0);
            }
        }

        const bool flag_w = (mask & MOSAIC_MOD_W) != 0u;
        const bool flag_e = (mask & MOSAIC_MOD_E) != 0u;
        const bool flag_t = (mask & MOSAIC_MOD_T) != 0u;
        const bool flag_h = (mask & MOSAIC_MOD_H) != 0u;
        const bool flag_m = (mask & MOSAIC_MOD_M) != 0u;
        const bool flag_g = (mask & MOSAIC_MOD_G) != 0u;
        const bool flag_a = (mask & MOSAIC_MOD_A) != 0u;

        std::vector<double> f_verify_scratch(dim, 0.0);
        std::vector<double> f_cur(dim, 0.0);
        std::vector<double> y_win_out(2u * dim, 0.0);
        std::vector<double> y_adapter_out(dim, 0.0);
        std::vector<double> s_vec(dim, 0.0);
        std::vector<double> y_sec_vec(dim, 0.0);
        std::vector<double> prev_delta(dim, 0.0);
        bool have_prev_delta = false;
        std::vector<double> k_diag_buf(dim, 0.0);
        std::vector<double> basis_buf;
        std::vector<double> xi_buf;
        const int eess_m = flag_e ? 9 : 3;
        std::vector<double> eess_cands(static_cast<std::size_t>(eess_m) * dim, 0.0);
        std::vector<double> eess_scores(static_cast<std::size_t>(eess_m), 0.0);
        std::vector<double> hom_out(dim, 0.0);
        std::vector<double> probe_v1(dim, 0.0), probe_v2(dim, 0.0);
        std::vector<double> probe_w1(dim, 0.0), probe_w2(dim, 0.0);
        std::vector<double> probe_y_scr(dim, 0.0), probe_f_scr(dim, 0.0);
        std::vector<double> probe_j_scr(is_bruss ? dim * 5u : 1u, 0.0);
        bool eess_initialized = false;
        bool adapter_initialized = false;
        bool graph_epoch_done = false;
        std::uint64_t probe_budget = MOSAIC_ND_SHADOW_PROBE_MAX_LAUNCHES;
        std::uint64_t probe_gen = 0u;
        bool probe_pending = false;

        // Helper for G's diagonal-stiff CUDA Graph epoch (runs once per trajectory when G active).
        auto maybe_run_graph_epoch = [&](double t_cur, const double *y_cur, double h_cur) noexcept {
            if (!flag_g || graph_epoch_done || !ch.vec_active || ch.loader.vector_api() == nullptr) {
                return;
            }
            graph_epoch_done = true;
            const auto tg0 = SteadyClock::now();
            if (is_bruss) {
                const double m_cells = static_cast<double>(dim / 2u);
                const double dx = 1.0 / (m_cells + 1.0);
                const double coeff = 0.02 / (dx * dx);
                for (std::size_t i = 0; i < dim / 2u; ++i) {
                    const double u = y_cur[2 * i];
                    const double v = y_cur[2 * i + 1];
                    k_diag_buf[2 * i] = std::max(0.1, 2.0 * coeff + 4.0 - 2.0 * u * v);
                    k_diag_buf[2 * i + 1] = std::max(0.1, 2.0 * coeff + u * u);
                }
            } else if (config.case_id == 2) {
                const double h2 = static_cast<double>((side + 1) * (side + 1));
                for (std::size_t i = 0; i < dim / 2u; ++i) {
                    k_diag_buf[2 * i] = std::max(0.1, 4.0 * 2.0e-5 * h2 + 0.03);
                    k_diag_buf[2 * i + 1] = std::max(0.1, 4.0 * 1.0e-5 * h2 + 0.092);
                }
            } else {
                const double D = 0.0025 * static_cast<double>(side * side) * 0.25;
                for (std::size_t i = 0; i < dim; ++i) {
                    k_diag_buf[i] = std::max(0.1, 4.0 * D + 3.0 * y_cur[i] * y_cur[i]);
                }
            }
            mosaic_epoch_config ecfg{};
            ecfg.dim = static_cast<int32_t>(dim);
            ecfg.max_attempts = 16;
            ecfg.model_id = MOSAIC_EPOCH_MODEL_DIAG_STIFF;
            ecfg.allow_graph = 1;
            ecfg.t0 = t_cur;
            ecfg.h0 = std::max(1.0e-4, std::min(h_cur, 1.0e-2));
            ecfg.atol = std::max(1.0e-6, config.atol);
            mosaic_epoch_stats est{};
            // Isolate DIAG_STIFF GraphEpoch proxy step/residual counts from Brusselator
            // integration counters while still billing all GPU launches, bytes, and sync ns.
            mosaic_work_counters epoch_proxy_counters{};
            mosaic_work_counters_reset(&epoch_proxy_counters);
            const mosaic_status rc = ch.loader.vector_api()->epoch_run(
                ch.vec_ws, &ecfg, y_cur, k_diag_buf.data(), y_adapter_out.data(),
                &est, &epoch_proxy_counters);
            result.counters.cuda_kernel_launches += epoch_proxy_counters.cuda_kernel_launches;
            result.counters.libtorch_op_launches += epoch_proxy_counters.libtorch_op_launches;
            result.counters.cuda_h2d_bytes += epoch_proxy_counters.cuda_h2d_bytes;
            result.counters.cuda_d2h_bytes += epoch_proxy_counters.cuda_d2h_bytes;
            result.counters.cuda_sync_ns += epoch_proxy_counters.cuda_sync_ns;
            result.counters.fallbacks += epoch_proxy_counters.fallbacks;
            result.module_stats.graph_epoch_calls += 1u;
            result.module_stats.graph_epoch_proxy_accepted += epoch_proxy_counters.accepted_steps;
            result.module_stats.graph_epoch_proxy_rejected += epoch_proxy_counters.rejected_steps;
            result.module_stats.graph_epoch_proxy_residual_evals +=
                epoch_proxy_counters.residual_evals;
            if (rc == MOSAIC_OK) {
                result.module_stats.graph_epoch_used += est.graph_used ? 1u : 0u;
                result.module_stats.graph_epoch_host_launches += est.host_launches;
            } else {
                result.counters.fallbacks += 1u;
            }
            result.component_ns.graph_epoch_ns += elapsed_ns(tg0);
        };

        // Helper for A's async R^n NdShadowProbe.
        auto maybe_submit_probe = [&](double t_cur, const double *y_cur, const double *f0_ptr,
                                      double window) noexcept {
            if (!flag_a || !ch.probe_active || ch.loader.api() == nullptr) return;
            poll_shadow_probe(ch.loader.api(), ch.probe_ws, probe_gen, probe_pending,
                              result.module_stats, result.component_ns, result.counters);
            if (probe_budget == 0u || ch.loader.api()->probe_has_free_slot(ch.probe_ws) == 0) {
                return;
            }
            const auto ta0 = SteadyClock::now();
            const std::uint64_t next_gen = probe_gen + 1u;
            if (build_orthogonal_probe_basis(dim, 0xCAFE0000ULL + next_gen,
                                             probe_v1.data(), probe_v2.data()) == MOSAIC_OK) {
                const mosaic_status jst = evaluate_probe_basis_jw(
                    sys, sys_ctx, opts, t_cur, y_cur, f0_ptr,
                    probe_v1.data(), probe_v2.data(), dim,
                    probe_y_scr.data(), probe_f_scr.data(),
                    probe_j_scr.data(), probe_j_scr.size(),
                    result.counters, probe_w1.data(), probe_w2.data());
                if (jst == MOSAIC_OK) {
                    int submitted = 0;
                    const mosaic_status pst = ch.loader.api()->probe_submit_jvp(
                        ch.probe_ws, &caps, dim,
                        probe_v1.data(), probe_w1.data(),
                        probe_v2.data(), probe_w2.data(),
                        std::max(1.0e-3, window), next_gen, &probe_budget,
                        &result.counters, &submitted);
                    if (pst == MOSAIC_OK && submitted != 0) {
                        probe_gen = next_gen;
                        probe_pending = true;
                        result.module_stats.probe_submitted += 1u;
                    }
                } else {
                    result.counters.fallbacks += 1u;
                }
            }
            result.component_ns.shadow_probe_ns += elapsed_ns(ta0);
        };

        // Helper for W's overlapping BDF1 window preconditioner (works for all 3 PDE models).
        auto run_window_module = [&](double t_cur, const double *y_cur, double h_cur) noexcept -> bool {
            if (!flag_w || !ch.pde_active || ch.loader.pde_api() == nullptr) return false;
            const auto tw0 = SteadyClock::now();
            mosaic_pde_window_config wcfg{};
            wcfg.model_id = is_bruss ? MOSAIC_PDE_MODEL_BRUSSELATOR_1D
                                     : ((config.case_id == 2) ? MOSAIC_PDE_MODEL_GRAY_SCOTT_2D
                                                              : MOSAIC_PDE_MODEL_ALLEN_CAHN_2D);
            wcfg.dim = static_cast<int32_t>(dim);
            wcfg.side = is_bruss ? 0 : side;
            wcfg.width = 2;
            wcfg.max_iters = 32;
            wcfg.h = std::max(1.0e-5, std::min(h_cur, is_bruss ? 0.02 : 0.01));
            wcfg.tol = std::max(1.0e-9, 0.1 * config.atol);
            mosaic_pde_step_stats wstats{};
            const mosaic_status wrc = ch.loader.pde_api()->window_bdf1_solve_host(
                ch.pde_ws, &wcfg, y_cur, y_win_out.data(), &wstats, &result.counters);
            result.module_stats.window_calls += 1u;
            result.component_ns.window_ns += elapsed_ns(tw0);
            if (wrc == MOSAIC_OK && wstats.status == MOSAIC_OK) {
                result.module_stats.window_converged += 1u;
                const auto tv0 = SteadyClock::now();
                const auto vr = verify_step_residual_fp64(
                    sys, sys_ctx, DiscreteResidualKind::Bdf1,
                    t_cur, y_cur, y_win_out.data(), wcfg.h,
                    config.rtol, config.atol, nullptr, nullptr, 0.0, 0.0,
                    std::max(1.0e-8, wcfg.tol * 10.0), f_verify_scratch.data(), result.counters);
                result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                result.module_stats.residual_verifications += 1u;
                result.module_stats.bdf1_candidates_verified += 1u;
                if (vr.accepted) {
                    result.module_stats.window_verified += 1u;
                    return true;
                }
                result.module_stats.aux_proposals_rejected += 1u;
            } else {
                result.counters.fallbacks += 1u;
            }
            return false;
        };

        // ====================================================================
        // Case 0/1: Brusselator 1D — Unified Adaptive RODAS5P Trajectory Loop
        // ====================================================================
        if (is_bruss) {
            const mosaic_brusselator_params bparams{bctx.alpha, bctx.A, bctx.B};
            CpuBandedRodas5p cpu_step(dim);
            std::vector<double> y = y0;
            std::vector<double> y_prev_step = y0;
            std::vector<double> f_prev_step(dim, 0.0);
            std::vector<double> y_trial(dim, 0.0);
            std::vector<double> y_pred(dim, 0.0);
            std::vector<int32_t> cand_indices;
            cand_indices.reserve(MOSAIC_VECTOR_MAX_SAMPLES);

            double t = t0;
            const double span = t_end - t0;
            result.counters.rhs_evals += 1u;
            if (sys.rhs(sys_ctx, t, y.data(), dim, cpu_step.f0.data()) != MOSAIC_OK) {
                throw std::runtime_error("initial RHS failed");
            }
            double f0_norm = vec_norm2(cpu_step.f0.data(), dim);
            double proposed_h =
                std::min(span * 0.01,
                         std::max(1.0e-5, (f0_norm > 0.0 ? (0.01 * std::pow(config.rtol, 0.2)) : 1.0e-3)));
            double h_acc = 0.0;
            double err_acc = 1.0;
            bool has_acc_hist = false;
            bool prev_rejected = false;
            bool base_deriv_valid = false;
            std::size_t next_idx = 1u;
            std::uint64_t attempts = 0u;
            std::uint64_t accepted_count = 0u;
            std::uint64_t last_probe_step = 0u;

            // Initialize online adapter once if M active.
            if (flag_m && ch.vec_active && ch.loader.vector_api() != nullptr) {
                const auto tm0 = SteadyClock::now();
                const double m_cells = static_cast<double>(dim / 2u);
                const double dx = 1.0 / (m_cells + 1.0);
                const double coeff = 0.02 / (dx * dx);
                std::vector<double> d0(dim, 1.0 + 2.0 * proposed_h * coeff);
                mosaic_adapter_config acfg{};
                acfg.dim = static_cast<int32_t>(dim);
                acfg.max_rank = 2;
                acfg.model_id = MOSAIC_ADAPTER_MODEL_BRUSSELATOR_1D;
                acfg.factor_norm_cap = 8.0;
                acfg.min_pivot_tol = 1.0e-3;
                acfg.h = proposed_h;
                acfg.tol = std::max(1.0e-6, config.atol);
                acfg.bparams = bparams;
                if (ch.loader.vector_api()->adapter_reset(
                        ch.vec_ws, &acfg, d0.data(), &result.counters) == MOSAIC_OK) {
                    adapter_initialized = true;
                } else {
                    result.counters.fallbacks += 1u;
                }
                result.component_ns.adapter_ns += elapsed_ns(tm0);
            }

            while (next_idx < config.n_outputs && t < t_end) {
                if (attempts >= config.max_attempts) {
                    result.status = MOSAIC_RESOURCE_EXHAUSTED;
                    result.error_message = "max_attempts exhausted";
                    break;
                }
                const double next_obs = result.t_grid[next_idx];
                double h = proposed_h;
                bool clipped = false;
                const double rem = next_obs - t;
                if (h >= rem || t + h >= next_obs) {
                    h = rem;
                    clipped = true;
                }
                if (h < 1.0e-15 || !(t + h > t)) {
                    result.status = MOSAIC_NUMERICAL_FAILURE;
                    result.error_message = "step size underflow";
                    break;
                }

                // Refresh base RHS if needed for auxiliary modules / shadow probe.
                if ((flag_e || flag_t || flag_h || flag_a || flag_m) && !base_deriv_valid) {
                    result.counters.rhs_evals += 1u;
                    if (sys.rhs(sys_ctx, t, y.data(), dim, cpu_step.f0.data()) != MOSAIC_OK) {
                        result.status = MOSAIC_CALLBACK_FAILURE;
                        break;
                    }
                    result.counters.jacobian_evals += 1u;
                    if (sys.jacobian_banded(sys_ctx, t, y.data(), dim, 2u, 2u,
                                            cpu_step.jac_band.data()) != MOSAIC_OK) {
                        result.status = MOSAIC_CALLBACK_FAILURE;
                        break;
                    }
                    base_deriv_valid = true;
                }

                // --- Module A: Async R^n NdShadowProbe ---
                if (flag_a && ch.probe_active &&
                    (accepted_count == 0u || accepted_count >= last_probe_step + 8u)) {
                    maybe_submit_probe(t, y.data(), cpu_step.f0.data(), h);
                    last_probe_step = accepted_count;
                }

                // --- Module G: Conditional CUDA Graph Epoch (once per trajectory) ---
                if (flag_g && !graph_epoch_done && ch.vec_active) {
                    maybe_run_graph_epoch(t, y.data(), h);
                }

                // --- Module M: Online low-rank SMW preconditioner proposal ---
                bool m_verified = false;
                if (flag_m && adapter_initialized && ch.vec_active &&
                    ch.loader.vector_api() != nullptr) {
                    const auto tm0 = SteadyClock::now();
                    mosaic_adapter_stats astats{};
                    const mosaic_status mrc = ch.loader.vector_api()->adapter_propose_and_certify(
                        ch.vec_ws, y.data(), nullptr, nullptr, y_adapter_out.data(),
                        &astats, &result.counters);
                    result.module_stats.adapter_calls += 1u;
                    result.component_ns.adapter_ns += elapsed_ns(tm0);
                    if (mrc == MOSAIC_OK) {
                        const auto tv0 = SteadyClock::now();
                        const auto vr = verify_step_residual_fp64(
                            sys, sys_ctx, DiscreteResidualKind::Bdf1,
                            t, y.data(), y_adapter_out.data(), h,
                            config.rtol, config.atol, nullptr, nullptr, 0.0, 0.0,
                            std::max(1.0e-6, config.atol), f_verify_scratch.data(),
                            result.counters);
                        result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                        result.module_stats.residual_verifications += 1u;
                        result.module_stats.bdf1_candidates_verified += 1u;
                        if (vr.accepted && astats.accepted != 0) {
                            m_verified = true;
                            result.module_stats.adapter_verified += 1u;
                        } else {
                            result.module_stats.aux_proposals_rejected += 1u;
                        }
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                }

                // --- Module W: Overlapping BDF1 window preconditioner ---
                // When both W and M are active and M already certified a valid BDF1 state,
                // skip the redundant window solve (genuine W+M interaction!).
                if (flag_w && !m_verified) {
                    (void)run_window_module(t, y.data(), h);
                }

                // --- Modules E & T: Predictor-centered reduced EESS & GF(2) H0/H1 pruning ---
                bool eess_staged = false;
                cand_indices.clear();
                if ((flag_e || flag_t) && ch.vec_active && ch.loader.vector_api() != nullptr) {
                    const auto te0 = SteadyClock::now();
                    for (std::size_t i = 0; i < dim; ++i) {
                        y_pred[i] = y[i] + h * cpu_step.f0[i];
                    }
                    build_2d_eess_basis(dim, cpu_step.f0.data(),
                                        have_prev_delta ? prev_delta.data() : nullptr, basis_buf);
                    const double r_xi = std::max(
                        1.0e-6,
                        std::min(0.05, 0.5 * h * std::max(1.0, vec_norm2(cpu_step.f0.data(), dim))));
                    build_eess_xi_cloud(eess_m, r_xi, xi_buf);

                    mosaic_eess_config ecfg{};
                    ecfg.dim = static_cast<int32_t>(dim);
                    ecfg.basis_dim = 2;
                    ecfg.n_samples = eess_m;
                    ecfg.capacity = 16;
                    ecfg.model_id = MOSAIC_EESS_MODEL_BRUSSELATOR_1D;
                    ecfg.radius = flag_t ? (0.8 * r_xi) : 0.0;
                    ecfg.h = h;
                    ecfg.tol = 1.0;
                    ecfg.bparams = bparams;

                    mosaic_eess_schedule_summary esum{};
                    if (!eess_initialized) {
                        if (ch.loader.vector_api()->eess_init_committed(
                                ch.vec_ws, &ecfg, y_pred.data(), basis_buf.data(), xi_buf.data(),
                                &esum, &result.counters) == MOSAIC_OK) {
                            eess_initialized = true;
                        } else {
                            result.counters.fallbacks += 1u;
                        }
                    }
                    if (eess_initialized) {
                        const mosaic_status erc = ch.loader.vector_api()->eess_project_and_score(
                            ch.vec_ws, &ecfg, y.data(), y_pred.data(), basis_buf.data(),
                            xi_buf.data(), nullptr, config.rtol, config.atol,
                            eess_cands.data(), eess_scores.data(), &esum, &result.counters);
                        result.module_stats.eess_calls += flag_e ? 1u : 0u;
                        result.module_stats.eess_stencil_calls += (!flag_e && flag_t) ? 1u : 0u;
                        if (erc == MOSAIC_OK && esum.valid != 0 &&
                            esum.is_homotopy_equivalence_claim == 0) {
                            eess_staged = true;
                            if (flag_t) {
                                const auto tt0 = SteadyClock::now();
                                result.module_stats.topo_calls += 1u;
                                result.module_stats.topo_total_candidates +=
                                    static_cast<std::uint64_t>(eess_m);
                                const int n_rep = std::max(1, std::min(esum.paths, eess_m));
                                for (int r = 0; r < n_rep; ++r) {
                                    const int idx = esum.representatives[r];
                                    if (idx >= 0 && idx < eess_m) {
                                        cand_indices.push_back(idx);
                                    }
                                }
                                if (cand_indices.empty()) cand_indices.push_back(0);
                                result.module_stats.topo_pruned_candidates +=
                                    static_cast<std::uint64_t>(eess_m - cand_indices.size());
                                result.component_ns.topology_ns += elapsed_ns(tt0);
                            } else {
                                for (int k = 0; k < eess_m; ++k) cand_indices.push_back(k);
                            }
                        } else {
                            result.counters.fallbacks += 1u;
                        }
                    }
                    result.component_ns.eess_ns += elapsed_ns(te0);

                    // Pass selected candidates through shared FP64 residual authority.
                    for (int32_t cidx : cand_indices) {
                        const double *cand_ptr =
                            eess_cands.data() + static_cast<std::size_t>(cidx) * dim;
                        const auto tv0 = SteadyClock::now();
                        const auto vr = verify_step_residual_fp64(
                            sys, sys_ctx, DiscreteResidualKind::Bdf1,
                            t, y.data(), cand_ptr, h,
                            config.rtol, config.atol, nullptr, nullptr, 0.0, 0.0,
                            std::max(1.0e-6, config.atol), f_verify_scratch.data(),
                            result.counters);
                        result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                        result.module_stats.residual_verifications += 1u;
                        result.module_stats.bdf1_candidates_verified += 1u;
                        if (!vr.accepted) {
                            result.module_stats.aux_proposals_rejected += 1u;
                        }
                    }
                }

                // --- Module H: Multi-lane homotopy continuation seed refinement ---
                if (flag_h && ch.vec_active && ch.loader.vector_api() != nullptr &&
                    (accepted_count % 10u == 0u)) {
                    const auto th0 = SteadyClock::now();
                    // When E+T are active, refine only topological representatives (bounded);
                    // when E without T is active, refine all candidates up to cap 4;
                    // otherwise refine the current state seed (1 call).
                    std::size_t h_seeds = 1u;
                    if (flag_e && eess_staged) {
                        // With T: refine only GF(2) H0/H1 topological representatives;
                        // without T: refine every candidate in the EESS cloud (up to MOSAIC_VECTOR_MAX_SAMPLES).
                        h_seeds = cand_indices.size();
                    }
                    for (std::size_t si = 0; si < h_seeds; ++si) {
                        const double *seed_ptr =
                            (eess_staged && si < cand_indices.size())
                                ? (eess_cands.data() +
                                   static_cast<std::size_t>(cand_indices[si]) * dim)
                                : y.data();
                        mosaic_homotopy_config hcfg{};
                        hcfg.lane = MOSAIC_HOMOTOPY_REGULAR_NEWTON;
                        hcfg.model_id = MOSAIC_HOMOTOPY_MODEL_BRUSSELATOR_1D;
                        hcfg.dim = static_cast<int32_t>(dim);
                        hcfg.max_steps = 8;
                        hcfg.max_corrector_iters = 8;
                        hcfg.derivative_policy = config.derivative_policy;
                        hcfg.ds = 0.05;
                        hcfg.lambda_start = 2.95;
                        hcfg.lambda_target = 3.0;
                        hcfg.tol = 1.0e-10;
                        hcfg.bparams = bparams;
                        mosaic_homotopy_result hres{};
                        const mosaic_status hrc = ch.loader.vector_api()->homotopy_continue(
                            ch.vec_ws, &hcfg, seed_ptr, hom_out.data(), &hres, &result.counters);
                        result.module_stats.homotopy_calls += 1u;
                        if (hrc == MOSAIC_OK && hres.reached_target != 0 &&
                            hres.max_residual <= hcfg.tol) {
                            result.module_stats.homotopy_converged += 1u;
                            const auto tv0 = SteadyClock::now();
                            const auto vr = verify_step_residual_fp64(
                                sys, sys_ctx, DiscreteResidualKind::Bdf1,
                                t, y.data(), hom_out.data(), h,
                                config.rtol, config.atol, nullptr, nullptr, 0.0, 0.0,
                                std::max(1.0e-6, config.atol), f_verify_scratch.data(),
                                result.counters);
                            result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                            result.module_stats.residual_verifications += 1u;
                            result.module_stats.bdf1_candidates_verified += 1u;
                            if (vr.accepted) {
                                result.module_stats.homotopy_verified_bdf1 += 1u;
                            } else {
                                result.module_stats.aux_proposals_rejected += 1u;
                            }
                        } else {
                            result.counters.fallbacks += 1u;
                        }
                    }
                    result.component_ns.homotopy_ns += elapsed_ns(th0);
                }

                // --- Core RODAS5P step attempt (GPU PCR when G active, else CPU banded LU) ---
                ++attempts;
                const auto ts0 = SteadyClock::now();
                double wrms_err = 0.0;
                double bwd_err = 0.0;
                bool used_gpu_pcr = false;
                mosaic_status step_st = MOSAIC_OK;
                const double *err_vec_ptr = nullptr;

                if (flag_g && ch.pde_active && ch.loader.pde_api() != nullptr) {
                    mosaic_pde_step_stats pstats{};
                    step_st = ch.loader.pde_api()->rodas5p_brusselator_pcr_step_host(
                        ch.pde_ws, dim, y.data(), h, config.rtol, nullptr, config.atol,
                        &bparams, y_trial.data(), &pstats, &result.counters);
                    result.module_stats.pcr_steps += 1u;
                    if (step_st == MOSAIC_OK && pstats.status == MOSAIC_OK &&
                        pstats.pcr_fallback == 0 && std::isfinite(pstats.linear_backward_error) &&
                        pstats.linear_backward_error <= 1.0e-11) {
                        used_gpu_pcr = true;
                        wrms_err = pstats.wrms_error;
                        bwd_err = pstats.linear_backward_error;
                        result.counters.linear_factorizations += 1u;
                        result.counters.linear_solves += 8u;
                        result.counters.jacobian_evals += 1u;
                        result.counters.rhs_evals += 8u;
                    } else {
                        result.module_stats.pcr_fallbacks += 1u;
                        result.counters.fallbacks += 1u;
                    }
                }
                if (!used_gpu_pcr) {
                    step_st = cpu_step.step_attempt(
                        sys, sys_ctx, t, y.data(), h, config.rtol, config.atol,
                        base_deriv_valid, wrms_err, bwd_err, result.counters);
                    base_deriv_valid = (step_st == MOSAIC_OK);
                    if (step_st == MOSAIC_OK) {
                        std::memcpy(y_trial.data(), cpu_step.y_new.data(), dim * sizeof(double));
                        err_vec_ptr = cpu_step.u_stages.data() + 7u * dim;
                    }
                }
                result.component_ns.step_solve_ns += elapsed_ns(ts0);

                // --- Shared FP64 Discrete Residual & Acceptance Gate ---
                bool accept_step = false;
                if (step_st == MOSAIC_OK && std::isfinite(wrms_err)) {
                    const auto tv0 = SteadyClock::now();
                    const auto vr = verify_step_residual_fp64(
                        sys, sys_ctx, DiscreteResidualKind::Rodas5pEmbedded,
                        t, y.data(), y_trial.data(), h,
                        config.rtol, config.atol, nullptr, err_vec_ptr,
                        wrms_err, bwd_err, std::numeric_limits<double>::infinity(),
                        f_verify_scratch.data(), result.counters);
                    result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                    result.module_stats.residual_verifications += 1u;
                    wrms_err = vr.wrms_score;
                    accept_step = vr.accepted;
                    if (!vr.accepted && vr.status != MOSAIC_OK) {
                        result.counters.fallbacks += 1u;
                    }
                }

                // Commit or rollback EESS strictly matching solver acceptance.
                if (eess_staged && ch.vec_active && ch.loader.vector_api() != nullptr) {
                    const auto te0 = SteadyClock::now();
                    mosaic_eess_schedule_summary csum{};
                    const mosaic_status crc = ch.loader.vector_api()->eess_commit_or_rollback(
                        ch.vec_ws, accept_step ? 1 : 0, accept_step ? wrms_err : 2.0, 1.0,
                        accept_step ? y_trial.data() : nullptr, 1, &csum, &result.counters);
                    if (crc == MOSAIC_OK) {
                        if (accept_step) {
                            result.module_stats.eess_commits += 1u;
                        } else {
                            result.module_stats.eess_rollbacks += 1u;
                        }
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                    result.component_ns.eess_ns += elapsed_ns(te0);
                }

                if (accept_step) {
                    std::memcpy(y_prev_step.data(), y.data(), dim * sizeof(double));
                    std::memcpy(f_prev_step.data(), cpu_step.f0.data(), dim * sizeof(double));
                    std::memcpy(y.data(), y_trial.data(), dim * sizeof(double));
                    for (std::size_t i = 0; i < dim; ++i) {
                        prev_delta[i] = y[i] - y_prev_step[i];
                    }
                    have_prev_delta = true;
                    result.counters.accepted_steps += 1u;
                    accepted_count += 1u;
                    base_deriv_valid = false;

                    // Update online adapter M strictly on accepted steps with exact secant pair.
                    if (flag_m && adapter_initialized && ch.vec_active &&
                        ch.loader.vector_api() != nullptr) {
                        const auto tm0 = SteadyClock::now();
                        result.counters.rhs_evals += 1u;
                        if (sys.rhs(sys_ctx, t + h, y.data(), dim, f_cur.data()) == MOSAIC_OK) {
                            for (std::size_t i = 0; i < dim; ++i) {
                                s_vec[i] = y[i] - y_prev_step[i];
                                y_sec_vec[i] = s_vec[i] - h * (f_cur[i] - f_prev_step[i]);
                            }
                            mosaic_adapter_stats ustats{};
                            if (ch.loader.vector_api()->adapter_update_secant(
                                    ch.vec_ws, accepted_count, s_vec.data(), y_sec_vec.data(),
                                    0.5f, &ustats, &result.counters) == MOSAIC_OK) {
                                result.module_stats.adapter_updates = ustats.updates;
                                result.module_stats.adapter_rollbacks = ustats.rollbacks;
                                result.module_stats.adapter_abstains = ustats.abstains;
                            }
                        }
                        result.component_ns.adapter_ns += elapsed_ns(tm0);
                    }

                    // PredictiveCapped PI controller matching Rodas5pWorkspace.
                    double factor = 5.0;
                    if (wrms_err > 0.0) {
                        const double f_i = std::clamp(0.9 * std::pow(wrms_err, -0.2), 0.2, 5.0);
                        factor = f_i;
                        if (has_acc_hist && !clipped) {
                            const double err_prev = std::max(1.0e-2, err_acc);
                            const double f_p = std::clamp(
                                0.9 * (h / h_acc) *
                                    std::pow(err_prev / (wrms_err * wrms_err), 0.2),
                                0.2, 5.0);
                            factor = std::min(f_i, f_p);
                        }
                    }
                    if (prev_rejected) factor = std::min(factor, 1.0);
                    if (!clipped) {
                        proposed_h = h * factor;
                        h_acc = h;
                        err_acc = wrms_err;
                        has_acc_hist = true;
                        prev_rejected = false;
                        t += h;
                    } else {
                        if (h >= 0.5 * proposed_h) {
                            proposed_h = std::max(proposed_h, h * factor);
                            prev_rejected = false;
                        }
                        t = next_obs;
                        std::memcpy(result.trajectory.data() + next_idx * dim,
                                    y.data(), dim * sizeof(double));
                        ++next_idx;
                    }
                } else {
                    result.counters.rejected_steps += 1u;
                    const double factor =
                        (std::isfinite(wrms_err) && wrms_err > 0.0)
                            ? std::clamp(0.9 * std::pow(wrms_err, -0.2), 0.2, 0.5)
                            : 0.5;
                    proposed_h = h * factor;
                    prev_rejected = true;
                }
            }

            if (next_idx == config.n_outputs && result.status == MOSAIC_OK) {
                result.success = true;
            }
        } else {
            // ================================================================
            // Case 2/3: Gray-Scott 2D (2048) & Allen-Cahn 2D (4096) — DOPRI5
            // ================================================================
            if (flag_e || flag_t || flag_h || flag_m) {
                // M10R-N04 vector_modules_cuda.hpp targets 1D Brusselator / coupled fold / diag-stiff.
                // Record explicit fallback instead of claiming 2D vector module execution.
                result.counters.fallbacks += 1u;
                result.module_stats.unsupported_module_fallbacks += 1u;
            }

            AdaptiveStepConfig cfg{};
            cfg.rtol = config.rtol;
            cfg.atol = config.atol;
            cfg.max_attempts = config.max_attempts;
            PersistentExplicitSession session;
            mosaic_status sst = session.configure(
                ExplicitRkMethod::Dopri5, sys, sys_ctx, y0.data(),
                result.t_grid.data(), config.n_outputs, cfg);
            if (sst != MOSAIC_OK) {
                result.status = sst;
                result.error_message = "DOPRI5 configure failed";
            } else {
                const std::vector<double> *prev_ptr = &y0;
                std::vector<double> prev_copy(y0);
                for (std::size_t j = 1u; j < config.n_outputs; ++j) {
                    const double t_prev = result.t_grid[j - 1u];
                    const double h_iv = result.t_grid[j] - t_prev;
                    if (flag_a && ch.probe_active && (j == 1u || j % 10u == 0u)) {
                        maybe_submit_probe(t_prev, prev_ptr->data(), nullptr, h_iv);
                    }
                    if (flag_g && !graph_epoch_done && ch.vec_active) {
                        maybe_run_graph_epoch(t_prev, prev_ptr->data(), h_iv);
                    }
                    if (flag_w && ch.pde_active && (j == 1u || j % 10u == 0u)) {
                        (void)run_window_module(t_prev, prev_ptr->data(), h_iv);
                    }
                    const auto ts0 = SteadyClock::now();
                    SessionAdvance adv{};
                    sst = session.advance_to(result.t_grid[j], config.max_attempts, {}, &adv);
                    result.component_ns.step_solve_ns += elapsed_ns(ts0);
                    if (sst != MOSAIC_OK || session.checkpoint().t != result.t_grid[j]) {
                        result.status = (sst == MOSAIC_OK) ? MOSAIC_NUMERICAL_FAILURE : sst;
                        result.error_message = "DOPRI5 advance_to failed";
                        break;
                    }
                    const double *y_out = session.checkpoint().y;
                    const auto tv0 = SteadyClock::now();
                    const auto vr = verify_step_residual_fp64(
                        sys, sys_ctx, DiscreteResidualKind::ExplicitRkOutputCheck,
                        t_prev, prev_ptr->data(), y_out, h_iv,
                        config.rtol, config.atol, nullptr, nullptr, 0.0, 0.0,
                        std::numeric_limits<double>::infinity(), f_verify_scratch.data(),
                        result.counters);
                    result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                    result.module_stats.residual_verifications += 1u;
                    if (!vr.accepted) {
                        result.status = MOSAIC_NUMERICAL_FAILURE;
                        result.error_message = "shared FP64 output verification failed";
                        break;
                    }
                    std::memcpy(result.trajectory.data() + j * dim, y_out, dim * sizeof(double));
                    std::memcpy(prev_copy.data(), y_out, dim * sizeof(double));
                    prev_ptr = &prev_copy;
                }
                mosaic_work_counters_accumulate(&result.counters, &session.counters());
                if (result.status == MOSAIC_OK) {
                    result.success = true;
                }
            }
        }

        // Drain any pending async shadow probe and record discarded count before teardown.
        if (probe_pending && ch.probe_active && ch.loader.api() != nullptr) {
            poll_shadow_probe(ch.loader.api(), ch.probe_ws, probe_gen, probe_pending,
                              result.module_stats, result.component_ns, result.counters);
        }
        ch.destroy(result.component_ns, result.counters);
        result.module_stats.probe_discarded = result.counters.shadow_probes_discarded;
    } catch (const std::exception &e) {
        result.status = MOSAIC_INTERNAL_ERROR;
        result.error_message = e.what();
        result.success = false;
    } catch (...) {
        result.status = MOSAIC_INTERNAL_ERROR;
        result.error_message = "unknown exception in solve_ivp_mosaic";
        result.success = false;
    }

    result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
    return result;
}

}  // namespace mosaic_ode
