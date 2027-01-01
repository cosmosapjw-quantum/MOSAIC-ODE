#include "mosaic_ode/integrated_driver.hpp"
#include "mosaic_ode/poly_backbone.hpp"
#include "mosaic_ode/step_audit_jsonl.hpp"
#include "mosaic_ode/step_fingerprint.hpp"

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
    void *jfnk_ws{nullptr};
    bool pde_active{false};
    bool vec_active{false};
    bool probe_active{false};
    bool jfnk_active{false};

    void destroy(ComponentTimingsNs &timing, mosaic_work_counters &work) noexcept {
        const auto t0 = SteadyClock::now();
        if (probe_ws != nullptr && loader.api() != nullptr) {
            (void)loader.api()->probe_finish(probe_ws, &work);
            loader.api()->probe_destroy(probe_ws, &work);
            probe_ws = nullptr;
            probe_active = false;
        }
        if (jfnk_ws != nullptr && loader.traj_api() != nullptr &&
            loader.traj_api()->jfnk_workspace_destroy != nullptr) {
            loader.traj_api()->jfnk_workspace_destroy(jfnk_ws, &work);
            jfnk_ws = nullptr;
            jfnk_active = false;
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

// ============================================================================
// M10P-N04 Closed-Loop Adaptive BDF1/BDF2 Matrix-Free Newton-FGMRES/JFNK (CPU)
// Mirrors cuda/closed_loop_jfnk.cu verbatim (FP64 residual, FP32 SMW factors,
// FP64 capacitance guard & deterministic rollback to D0^-1).
// ============================================================================
namespace {

constexpr double kJfnkEpsF32 = 5.9604644775390625e-8;

bool cpu_invert_cap_4x4(
    int r,
    const double C_in[4][4],
    double C_inv[4][4],
    double &out_det,
    double &out_min_piv,
    double &out_frob_c,
    double &out_kappa_f) noexcept {
    double A[4][8]{};
    double frob2 = 0.0;
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            if (!std::isfinite(C_in[i][j])) return false;
            A[i][j] = C_in[i][j];
            A[i][r + j] = (i == j) ? 1.0 : 0.0;
            frob2 += C_in[i][j] * C_in[i][j];
        }
    }
    out_frob_c = std::sqrt(frob2);
    double det = 1.0;
    double min_piv = 1.0e300;
    for (int i = 0; i < r; ++i) {
        int piv = i;
        double pabs = std::fabs(A[i][i]);
        for (int k = i + 1; k < r; ++k) {
            if (std::fabs(A[k][i]) > pabs) {
                pabs = std::fabs(A[k][i]);
                piv = k;
            }
        }
        if (!std::isfinite(pabs) || pabs <= 0.0) {
            out_det = 0.0;
            out_min_piv = 0.0;
            out_kappa_f = std::numeric_limits<double>::infinity();
            return false;
        }
        min_piv = std::min(min_piv, pabs);
        if (piv != i) {
            det = -det;
            for (int j = 0; j < 2 * r; ++j) std::swap(A[i][j], A[piv][j]);
        }
        det *= A[i][i];
        const double inv_p = 1.0 / A[i][i];
        for (int j = 0; j < 2 * r; ++j) A[i][j] *= inv_p;
        for (int k = 0; k < r; ++k) {
            if (k == i) continue;
            const double f = A[k][i];
            for (int j = 0; j < 2 * r; ++j) A[k][j] -= f * A[i][j];
        }
    }
    double inv_frob2 = 0.0;
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            if (!std::isfinite(A[i][r + j])) return false;
            C_inv[i][j] = A[i][r + j];
            inv_frob2 += C_inv[i][j] * C_inv[i][j];
        }
    }
    out_det = det;
    out_min_piv = min_piv;
    out_kappa_f = out_frob_c * std::sqrt(inv_frob2);
    return std::isfinite(out_det) && std::isfinite(out_kappa_f);
}

struct CpuSmwAdapter {
    std::size_t dim{0};
    int max_rank{4};
    int active_rank{0};
    int slot_cursor{0};
    double last_gamma_ref{0.0};
    std::vector<float> u_comm;
    std::vector<float> v_comm;
    std::vector<float> u_cand;
    std::vector<float> v_cand;

    void init(std::size_t n, int r_max) {
        dim = n;
        max_rank = std::max(1, std::min(r_max, 4));
        active_rank = 0;
        slot_cursor = 0;
        last_gamma_ref = 0.0;
        u_comm.assign(dim * static_cast<std::size_t>(max_rank), 0.0f);
        v_comm.assign(dim * static_cast<std::size_t>(max_rank), 0.0f);
        u_cand.assign(dim * static_cast<std::size_t>(max_rank), 0.0f);
        v_cand.assign(dim * static_cast<std::size_t>(max_rank), 0.0f);
    }

    void maybe_reset_for_gamma(double eff_gamma) noexcept {
        if (last_gamma_ref > 0.0 &&
            std::fabs(eff_gamma - last_gamma_ref) > 0.35 * last_gamma_ref) {
            active_rank = 0;
            slot_cursor = 0;
            last_gamma_ref = eff_gamma;
        } else if (last_gamma_ref <= 0.0) {
            last_gamma_ref = eff_gamma;
        }
    }

    bool validate_and_factor(
        int r,
        double norm_cap,
        double min_piv_tol,
        const double *d0,
        const std::vector<float> &u,
        const std::vector<float> &v,
        double C_inv[4][4]) const noexcept {
        if (r <= 0) return false;
        for (int j = 0; j < r; ++j) {
            double u2 = 0.0, v2 = 0.0;
            for (std::size_t i = 0; i < dim; ++i) {
                const double uf = static_cast<double>(u[static_cast<std::size_t>(j) * dim + i]);
                const double vf = static_cast<double>(v[static_cast<std::size_t>(j) * dim + i]);
                if (!std::isfinite(uf) || !std::isfinite(vf)) return false;
                u2 += uf * uf;
                v2 += vf * vf;
            }
            if (!std::isfinite(u2) || !std::isfinite(v2) ||
                std::sqrt(u2) > norm_cap || std::sqrt(v2) > norm_cap) {
                return false;
            }
        }
        double C[4][4]{};
        double vu_frob2 = 0.0;
        for (int p = 0; p < r; ++p) {
            for (int q = 0; q < r; ++q) {
                double dot = 0.0;
                for (std::size_t i = 0; i < dim; ++i) {
                    const double vp = static_cast<double>(v[static_cast<std::size_t>(p) * dim + i]);
                    const double uq = static_cast<double>(u[static_cast<std::size_t>(q) * dim + i]);
                    dot += (vp * uq) / d0[i];
                }
                C[p][q] = ((p == q) ? 1.0 : 0.0) + dot;
                vu_frob2 += dot * dot;
            }
        }
        double det = 0.0, min_piv = 0.0, frob_c = 0.0, kappa_f = 0.0;
        if (!cpu_invert_cap_4x4(r, C, C_inv, det, min_piv, frob_c, kappa_f)) return false;
        const double min_det = std::pow(min_piv_tol, static_cast<double>(r));
        const double fp32_amp = kappa_f * (1.0 + std::sqrt(vu_frob2)) * kJfnkEpsF32;
        return min_piv >= min_piv_tol * std::max(1.0, frob_c) &&
               std::fabs(det) >= min_det &&
               kappa_f <= (1.0 / min_piv_tol) &&
               std::isfinite(fp32_amp) && fp32_amp <= 1.0e-2;
    }

    bool try_update(
        double norm_cap,
        double min_piv_tol,
        double eta,
        const double *d0,
        const double *s_vec,
        const double *y_sec) noexcept {
        if (!std::isfinite(eta) || eta <= 0.0 || eta > 1.0) return false;
        double ssq = 0.0, sy = 0.0, ysq = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            if (!std::isfinite(s_vec[i]) || !std::isfinite(y_sec[i]) ||
                !std::isfinite(d0[i]) || !(d0[i] > 0.0)) {
                return false;
            }
            ssq += s_vec[i] * s_vec[i];
            sy += s_vec[i] * y_sec[i];
            ysq += y_sec[i] * y_sec[i];
        }
        const double s_norm = std::sqrt(ssq);
        if (!std::isfinite(s_norm) || s_norm <= 1.0e-12 || !std::isfinite(sy) || !(sy > 0.0) ||
            !std::isfinite(ysq)) {
            return false;
        }
        u_cand = u_comm;
        v_cand = v_comm;
        if (max_rank < 2) return false;
        const int n_pairs = max_rank / 2;
        const int pair_slot = (active_rank + 2 <= max_rank) ? active_rank : ((slot_cursor % n_pairs) * 2);
        const int new_rank = (active_rank + 2 <= max_rank) ? (active_rank + 2) : max_rank;
        const bool replacing = (active_rank + 2 > max_rank);

        double vt_s[4]{};
        for (int j = 0; j < active_rank; ++j) {
            double dp = 0.0;
            for (std::size_t i = 0; i < dim; ++i) {
                dp += static_cast<double>(v_comm[static_cast<std::size_t>(j) * dim + i]) * s_vec[i];
            }
            vt_s[j] = dp;
        }
        double sms = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            double ms = d0[i] * s_vec[i];
            for (int j = 0; j < active_rank; ++j) {
                if (replacing && (j == pair_slot || j == pair_slot + 1)) continue;
                ms += static_cast<double>(u_comm[static_cast<std::size_t>(j) * dim + i]) * vt_s[j];
            }
            sms += s_vec[i] * ms;
        }
        if (!std::isfinite(sms) || !(sms > 1.0e-12) ||
            !(sy > 1.0e-12) || sy < 1.0e-4 * s_norm * std::sqrt(ysq)) {
            return false;
        }
        const double inv_sqrt_sy = 1.0 / std::sqrt(sy);
        const double inv_sqrt_sms = 1.0 / std::sqrt(sms);
        for (std::size_t i = 0; i < dim; ++i) {
            double ms = d0[i] * s_vec[i];
            for (int j = 0; j < active_rank; ++j) {
                if (replacing && (j == pair_slot || j == pair_slot + 1)) continue;
                ms += static_cast<double>(u_comm[static_cast<std::size_t>(j) * dim + i]) * vt_s[j];
            }
            const double a = y_sec[i] * inv_sqrt_sy;
            const double b = ms * inv_sqrt_sms;
            u_cand[static_cast<std::size_t>(pair_slot) * dim + i] = static_cast<float>(a);
            v_cand[static_cast<std::size_t>(pair_slot) * dim + i] = static_cast<float>(a);
            u_cand[static_cast<std::size_t>(pair_slot + 1) * dim + i] = static_cast<float>(-b);
            v_cand[static_cast<std::size_t>(pair_slot + 1) * dim + i] = static_cast<float>(b);
        }

        double C_new_inv[4][4]{};
        if (!validate_and_factor(new_rank, norm_cap, min_piv_tol, d0, u_cand, v_cand, C_new_inv)) {
            return false;
        }
        double C_old_inv[4][4]{};
        if (active_rank > 0 &&
            !validate_and_factor(active_rank, norm_cap, min_piv_tol, d0, u_comm, v_comm, C_old_inv)) {
            return false;
        }
        auto residual_norm = [&](int r, const std::vector<float> &u, const std::vector<float> &v,
                                 const double C_inv[4][4]) -> double {
            double vy[4]{}, alpha[4]{};
            for (int p = 0; p < r; ++p) {
                double dp = 0.0;
                for (std::size_t i = 0; i < dim; ++i) {
                    dp += (static_cast<double>(v[static_cast<std::size_t>(p) * dim + i]) * y_sec[i]) / d0[i];
                }
                vy[p] = dp;
            }
            for (int p = 0; p < r; ++p) {
                double a = 0.0;
                for (int q = 0; q < r; ++q) a += C_inv[p][q] * vy[q];
                alpha[p] = a;
            }
            double sq = 0.0;
            for (std::size_t i = 0; i < dim; ++i) {
                double ua = 0.0;
                for (int p = 0; p < r; ++p) {
                    ua += static_cast<double>(u[static_cast<std::size_t>(p) * dim + i]) * alpha[p];
                }
                const double diff = (y_sec[i] - ua) / d0[i] - s_vec[i];
                sq += diff * diff;
            }
            return std::sqrt(sq);
        };
        const double r_old = residual_norm(active_rank, u_comm, v_comm, C_old_inv);
        const double r_new = residual_norm(new_rank, u_cand, v_cand, C_new_inv);
        if (!std::isfinite(r_old) || !std::isfinite(r_new) ||
            !(r_new < r_old || r_new <= 1.0e-14 * s_norm)) {
            return false;
        }
        u_comm.swap(u_cand);
        v_comm.swap(v_cand);
        active_rank = new_rank;
        slot_cursor = (pair_slot / 2 + 1) % (max_rank / 2);
        return true;
    }

    bool apply(
        int r,
        const double C_inv[4][4],
        const double *d0,
        const double *v_in,
        double *w_out) const noexcept {
        double vy[4]{}, alpha[4]{};
        for (int p = 0; p < r; ++p) {
            double dp = 0.0;
            for (std::size_t i = 0; i < dim; ++i) {
                dp += (static_cast<double>(v_comm[static_cast<std::size_t>(p) * dim + i]) * v_in[i]) / d0[i];
            }
            vy[p] = dp;
        }
        for (int p = 0; p < r; ++p) {
            double a = 0.0;
            for (int q = 0; q < r; ++q) a += C_inv[p][q] * vy[q];
            alpha[p] = a;
        }
        for (std::size_t i = 0; i < dim; ++i) {
            double ua = 0.0;
            for (int p = 0; p < r; ++p) {
                ua += static_cast<double>(u_comm[static_cast<std::size_t>(p) * dim + i]) * alpha[p];
            }
            const double wi = (v_in[i] - ua) / d0[i];
            if (!std::isfinite(wi)) return false;
            w_out[i] = wi;
        }
        return true;
    }
};

void brusselator_jvp_w_cpu(
    const BrusselatorCtx &c,
    double eff_gamma,
    const double *y,
    const double *w,
    double *q) noexcept {
    const std::size_t nb = c.N;
    const double dx = 1.0 / static_cast<double>(nb + 1u);
    const double coeff = c.alpha / (dx * dx);
    for (std::size_t i = 0; i < nb; ++i) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        const double wu = w[2u * i];
        const double wv = w[2u * i + 1u];
        const double wul = (i == 0u) ? 0.0 : w[2u * (i - 1u)];
        const double wur = (i + 1u == nb) ? 0.0 : w[2u * (i + 1u)];
        const double wvl = (i == 0u) ? 0.0 : w[2u * (i - 1u) + 1u];
        const double wvr = (i + 1u == nb) ? 0.0 : w[2u * (i + 1u) + 1u];
        const double ju = (2.0 * u * v - (c.B + 1.0)) * wu + (u * u) * wv +
                          coeff * (wul - 2.0 * wu + wur);
        const double jv = (c.B - 2.0 * u * v) * wu - (u * u) * wv +
                          coeff * (wvl - 2.0 * wv + wvr);
        q[2u * i] = wu - eff_gamma * ju;
        q[2u * i + 1u] = wv - eff_gamma * jv;
    }
}

void brusselator_build_d0_cpu(
    const BrusselatorCtx &c,
    double eff_gamma,
    const double *y,
    double *d0) noexcept {
    const std::size_t nb = c.N;
    const double dx = 1.0 / static_cast<double>(nb + 1u);
    const double coeff = c.alpha / (dx * dx);
    for (std::size_t i = 0; i < nb; ++i) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        d0[2u * i] = std::max(1.0e-6, 1.0 - eff_gamma * (2.0 * u * v - (c.B + 1.0) - 2.0 * coeff));
        d0[2u * i + 1u] = std::max(1.0e-6, 1.0 - eff_gamma * (-u * u - 2.0 * coeff));
    }
}

double compute_bdf_res_metrics_cpu(
    std::size_t n,
    double eff_gamma,
    double rtol,
    double atol,
    const double *y,
    const double *psi,
    const double *f,
    double *res_out,
    double &out_l2,
    bool &out_ok) noexcept {
    long double sq_wrms = 0.0L;
    long double sq_l2 = 0.0L;
    out_ok = true;
    for (std::size_t i = 0; i < n; ++i) {
        const double ri = (y[i] - psi[i]) - eff_gamma * f[i];
        if (res_out != nullptr) res_out[i] = ri;
        const double sc = atol + rtol * std::max(std::fabs(psi[i]), std::fabs(y[i]));
        if (!std::isfinite(y[i]) || !std::isfinite(f[i]) || !std::isfinite(ri) ||
            !std::isfinite(sc) || !(sc > 0.0)) {
            out_ok = false;
            out_l2 = std::numeric_limits<double>::infinity();
            return std::numeric_limits<double>::infinity();
        }
        const long double q = static_cast<long double>(ri) / static_cast<long double>(sc);
        sq_wrms += q * q;
        sq_l2 += static_cast<long double>(ri) * static_cast<long double>(ri);
    }
    const double wrms = std::sqrt(static_cast<double>(sq_wrms / static_cast<long double>(n)));
    out_l2 = std::sqrt(static_cast<double>(sq_l2));
    if (!std::isfinite(wrms) || !std::isfinite(out_l2)) out_ok = false;
    return wrms;
}

struct CpuJfnkScratch {
    std::vector<double> y_cur, y_trial, f_cur, res_cur, res_trial, s_sec, y_sec, z_vec, w_tmp, q_tmp;
    std::vector<double> v_basis, w_basis;

    void resize(std::size_t n, std::size_t max_k) {
        y_cur.resize(n);
        y_trial.resize(n);
        f_cur.resize(n);
        res_cur.resize(n);
        res_trial.resize(n);
        s_sec.resize(n);
        y_sec.resize(n);
        z_vec.resize(n);
        w_tmp.resize(n);
        q_tmp.resize(n);
        v_basis.resize((max_k + 1u) * n);
        w_basis.resize(max_k * n);
    }
};

mosaic_status cpu_jfnk_bdf_solve(
    const BrusselatorCtx &bctx,
    const mosaic_jfnk_bdf_config &cfg,
    const double *psi,
    const double *y_init,
    const double *d0,
    CpuSmwAdapter *smw_opt,
    CpuJfnkScratch &scr,
    double *y_out,
    double *f_out_opt,
    mosaic_jfnk_bdf_stats &st,
    mosaic_work_counters &work) noexcept {
    st = mosaic_jfnk_bdf_stats{};
    const std::size_t n = cfg.dim;
    const double eff_gamma = cfg.gamma_s * cfg.lambda_scale;
    const bool allow_smw =
        smw_opt != nullptr &&
        cfg.precond_kind == MOSAIC_JFNK_PRECOND_SMW_RANKR &&
        (cfg.flags & MOSAIC_JFNK_FLAG_ALLOW_SMW) != 0u &&
        cfg.smw_max_rank > 0;
    if (allow_smw) smw_opt->maybe_reset_for_gamma(eff_gamma);

    std::memcpy(scr.y_cur.data(), y_init, n * sizeof(double));
    brusselator_rhs_cb(const_cast<BrusselatorCtx *>(&bctx), 0.0, scr.y_cur.data(), n, scr.f_cur.data());
    st.rhs_evals += 1u;
    double r_l2 = 0.0;
    bool r_ok = true;
    double r_wrms = compute_bdf_res_metrics_cpu(
        n, eff_gamma, cfg.rtol, cfg.atol, scr.y_cur.data(), psi, scr.f_cur.data(),
        scr.res_cur.data(), r_l2, r_ok);
    st.initial_res_wrms = r_wrms;

    bool smw_disabled = false;
    double H[MOSAIC_JFNK_MAX_KRYLOV + 1u][MOSAIC_JFNK_MAX_KRYLOV]{};
    double cs[MOSAIC_JFNK_MAX_KRYLOV]{};
    double sn[MOSAIC_JFNK_MAX_KRYLOV]{};
    double g[MOSAIC_JFNK_MAX_KRYLOV + 1u]{};
    double csol[MOSAIC_JFNK_MAX_KRYLOV]{};
    double C_inv[4][4]{};

    if (!r_ok) {
        st.status = MOSAIC_NUMERICAL_FAILURE;
    } else if (r_wrms <= cfg.newton_tol_wrms) {
        st.converged = 1;
        st.status = MOSAIC_OK;
    } else {
        for (int niter = 0; niter < cfg.max_newton_iters; ++niter) {
            st.newton_iters += 1u;
            bool retry_no_smw = false;
            do {
                retry_no_smw = false;
                bool smw_used = false;
                bool use_smw = allow_smw && !smw_disabled && smw_opt->active_rank > 0;
                if (use_smw && !smw_opt->validate_and_factor(
                                   smw_opt->active_rank, cfg.smw_factor_norm_cap,
                                   cfg.smw_min_pivot_tol, d0, smw_opt->u_comm, smw_opt->v_comm,
                                   C_inv)) {
                    use_smw = false;
                    smw_disabled = true;
                    smw_opt->active_rank = 0;
                    st.adapter_rollbacks += 1u;
                    st.smw_fallbacks += 1u;
                    st.adapter_abstains += 1u;
                }

                const double eta_ew = std::max(
                    cfg.gmres_forcing_min,
                    std::min(cfg.gmres_forcing_max, 0.25 * cfg.newton_tol_wrms / std::max(r_wrms, 1.0e-15)));
                const double lin_tol = eta_ew * r_l2;
                std::fill_n(scr.z_vec.data(), n, 0.0);
                double lin_res = r_l2;
                bool smw_fault = false;

                for (int restart = 0; restart <= cfg.max_gmres_restarts && lin_res > lin_tol; ++restart) {
                    double beta = 0.0;
                    if (restart == 0) {
                        for (std::size_t i = 0; i < n; ++i) scr.v_basis[i] = -scr.res_cur[i] / r_l2;
                        beta = r_l2;
                    } else {
                        brusselator_jvp_w_cpu(bctx, eff_gamma, scr.y_cur.data(), scr.z_vec.data(), scr.q_tmp.data());
                        st.jvp_evals += 1u;
                        double rsq = 0.0;
                        bool rok = true;
                        for (std::size_t i = 0; i < n; ++i) {
                            const double rv = -scr.res_cur[i] - scr.q_tmp[i];
                            scr.w_tmp[i] = rv;
                            if (!std::isfinite(rv)) rok = false;
                            rsq += rv * rv;
                        }
                        beta = std::sqrt(rsq);
                        if (!rok || !std::isfinite(beta)) {
                            lin_res = std::numeric_limits<double>::infinity();
                            break;
                        }
                        if (beta <= lin_tol) {
                            lin_res = beta;
                            break;
                        }
                        for (std::size_t i = 0; i < n; ++i) scr.v_basis[i] = scr.w_tmp[i] / beta;
                    }
                    g[0] = beta;
                    for (int k = 1; k <= cfg.gmres_m; ++k) g[k] = 0.0;

                    int k_done = 0;
                    for (int j = 0; j < cfg.gmres_m; ++j) {
                        st.krylov_iters += 1u;
                        const double *vj = scr.v_basis.data() + static_cast<std::size_t>(j) * n;
                        double *wj = scr.w_basis.data() + static_cast<std::size_t>(j) * n;
                        if (use_smw) {
                            if (!smw_opt->apply(smw_opt->active_rank, C_inv, d0, vj, wj)) {
                                smw_fault = true;
                                break;
                            }
                            st.adapter_precond_applies += 1u;
                            smw_used = true;
                        } else {
                            for (std::size_t i = 0; i < n; ++i) wj[i] = vj[i] / d0[i];
                        }
                        brusselator_jvp_w_cpu(bctx, eff_gamma, scr.y_cur.data(), wj, scr.q_tmp.data());
                        st.jvp_evals += 1u;
                        for (int ri = 0; ri <= cfg.gmres_m; ++ri) H[ri][j] = 0.0;
                        for (int pass = 0; pass < 2; ++pass) {
                            for (int ib = 0; ib <= j; ++ib) {
                                const double *vi = scr.v_basis.data() + static_cast<std::size_t>(ib) * n;
                                double dp = 0.0;
                                for (std::size_t i = 0; i < n; ++i) dp += vi[i] * scr.q_tmp[i];
                                H[ib][j] += dp;
                                for (std::size_t i = 0; i < n; ++i) scr.q_tmp[i] -= dp * vi[i];
                            }
                        }
                        double nsq = 0.0;
                        bool qok = true;
                        for (std::size_t i = 0; i < n; ++i) {
                            if (!std::isfinite(scr.q_tmp[i])) qok = false;
                            nsq += scr.q_tmp[i] * scr.q_tmp[i];
                        }
                        const double h_next = std::sqrt(nsq);
                        if (!qok || !std::isfinite(h_next)) {
                            if (use_smw) smw_fault = true;
                            break;
                        }
                        H[j + 1][j] = h_next;
                        if (h_next > 1.0e-15) {
                            double *vn = scr.v_basis.data() + static_cast<std::size_t>(j + 1) * n;
                            const double inv_h = 1.0 / h_next;
                            for (std::size_t i = 0; i < n; ++i) vn[i] = scr.q_tmp[i] * inv_h;
                        }
                        for (int ib = 0; ib < j; ++ib) {
                            const double h0 = H[ib][j], h1 = H[ib + 1][j];
                            H[ib][j] = cs[ib] * h0 + sn[ib] * h1;
                            H[ib + 1][j] = -sn[ib] * h0 + cs[ib] * h1;
                        }
                        const double a = H[j][j], b = H[j + 1][j];
                        const double denom = std::hypot(a, b);
                        cs[j] = (denom > 0.0 && std::isfinite(denom)) ? (a / denom) : 1.0;
                        sn[j] = (denom > 0.0 && std::isfinite(denom)) ? (b / denom) : 0.0;
                        H[j][j] = cs[j] * a + sn[j] * b;
                        H[j + 1][j] = 0.0;
                        const double g0 = g[j];
                        g[j] = cs[j] * g0;
                        g[j + 1] = -sn[j] * g0;
                        k_done = j + 1;
                        lin_res = std::fabs(g[j + 1]);
                        if (lin_res <= lin_tol || h_next <= 1.0e-15) break;
                    }
                    if (smw_fault) break;
                    if (k_done > 0) {
                        for (int ib = k_done - 1; ib >= 0; --ib) {
                            double s = g[ib];
                            for (int cb = ib + 1; cb < k_done; ++cb) s -= H[ib][cb] * csol[cb];
                            csol[ib] = (std::fabs(H[ib][ib]) > 1.0e-24 && std::isfinite(H[ib][ib]))
                                           ? (s / H[ib][ib])
                                           : 0.0;
                        }
                        for (std::size_t i = 0; i < n; ++i) {
                            double dz = 0.0;
                            for (int j = 0; j < k_done; ++j) {
                                dz += scr.w_basis[static_cast<std::size_t>(j) * n + i] * csol[j];
                            }
                            scr.z_vec[i] += dz;
                        }
                    }
                    if (lin_res <= lin_tol) break;
                }

                if (smw_fault) {
                    smw_disabled = true;
                    smw_opt->active_rank = 0;
                    st.adapter_rollbacks += 1u;
                    st.smw_fallbacks += 1u;
                    st.adapter_abstains += 1u;
                    retry_no_smw = true;
                    continue;
                }

                bool ls_ok = false;
                double acc_lam = 0.0;
                double t_wrms = r_wrms, t_l2 = r_l2;
                double lam = 1.0;
                for (int ls = 0; ls < 4; ++ls) {
                    for (std::size_t i = 0; i < n; ++i) {
                        scr.y_trial[i] = scr.y_cur[i] + lam * scr.z_vec[i];
                    }
                    brusselator_rhs_cb(const_cast<BrusselatorCtx *>(&bctx), 0.0, scr.y_trial.data(), n, scr.f_cur.data());
                    st.rhs_evals += 1u;
                    st.line_search_evals += 1u;
                    bool tok = true;
                    t_wrms = compute_bdf_res_metrics_cpu(
                        n, eff_gamma, cfg.rtol, cfg.atol, scr.y_trial.data(), psi, scr.f_cur.data(),
                        scr.res_trial.data(), t_l2, tok);
                    if (tok && (t_wrms <= cfg.newton_tol_wrms || t_wrms < 0.999 * r_wrms)) {
                        ls_ok = true;
                        acc_lam = lam;
                        break;
                    }
                    lam *= 0.5;
                }
                if (!ls_ok) {
                    if (smw_used) {
                        smw_disabled = true;
                        smw_opt->active_rank = 0;
                        st.adapter_rollbacks += 1u;
                        st.smw_fallbacks += 1u;
                        st.adapter_abstains += 1u;
                        retry_no_smw = true;
                        continue;
                    }
                    st.stagnated = 1;
                    break;
                }

                for (std::size_t i = 0; i < n; ++i) {
                    scr.s_sec[i] = scr.y_trial[i] - scr.y_cur[i];
                    scr.y_cur[i] = scr.y_trial[i];
                    scr.res_cur[i] = scr.res_trial[i];
                }
                r_wrms = t_wrms;
                r_l2 = t_l2;

                if (allow_smw && !smw_disabled && acc_lam >= 0.5 && niter == 0) {
                    brusselator_jvp_w_cpu(bctx, eff_gamma, scr.y_cur.data(), scr.s_sec.data(), scr.y_sec.data());
                    st.jvp_evals += 1u;
                    if (smw_opt->try_update(
                            cfg.smw_factor_norm_cap, cfg.smw_min_pivot_tol, cfg.smw_eta,
                            d0, scr.s_sec.data(), scr.y_sec.data())) {
                        st.adapter_updates += 1u;
                    } else {
                        st.adapter_rollbacks += 1u;
                    }
                }
            } while (retry_no_smw);

            if (st.stagnated != 0) break;
            if (r_wrms <= cfg.newton_tol_wrms) {
                st.converged = 1;
                st.status = MOSAIC_OK;
                break;
            }
        }
    }
    if (st.converged == 0) {
        st.stagnated = 1;
        st.status = MOSAIC_NUMERICAL_FAILURE;
    }
    st.final_res_wrms = r_wrms;
    st.smw_active_rank = (smw_opt != nullptr) ? static_cast<uint64_t>(smw_opt->active_rank) : 0u;
    std::memcpy(y_out, scr.y_cur.data(), n * sizeof(double));
    if (f_out_opt != nullptr) std::memcpy(f_out_opt, scr.f_cur.data(), n * sizeof(double));

    work.rhs_evals += st.rhs_evals;
    work.jvp_evals += st.jvp_evals;
    work.krylov_iterations += st.krylov_iters;
    work.newton_iterations += st.newton_iters;
    work.online_update_accepted += st.adapter_updates;
    work.online_update_rolled_back += st.adapter_rollbacks;
    work.fallbacks += st.smw_fallbacks;
    return st.status;
}

}  // namespace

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

std::size_t case_dim_for(int case_id, bool is_cal_case) noexcept {
    if (!is_cal_case) return builtin_case_dim(case_id);
    switch (case_id) {
        case 0: return 256u;
        case 1: return 1024u;
        case 2: return 512u;
        case 3: return 1024u;
        default: return 0u;
    }
}

int case_side_for(int case_id, bool is_cal_case) noexcept {
    if (case_id == 2) return is_cal_case ? 16 : 32;
    if (case_id == 3) return is_cal_case ? 32 : 64;
    return 0;
}

const char *fault_inject_name(FaultInjectKind kind) noexcept {
    switch (kind) {
        case FaultInjectKind::None: return "none";
        case FaultInjectKind::CapabilityDenied: return "capability_denied";
        case FaultInjectKind::SimulatedOom: return "oom";
        case FaultInjectKind::StaleCache: return "stale_cache";
        case FaultInjectKind::GpuKernelError: return "gpu_error";
    }
    return "unknown";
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

bool make_case_initial_state(int case_id, bool is_cal_case, std::vector<double> &y0_out) noexcept {
    try {
        if (case_id == 0 || case_id == 1) {
            const std::size_t n = case_dim_for(case_id, is_cal_case);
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
            const int side = case_side_for(case_id, is_cal_case);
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
            const int side = case_side_for(case_id, is_cal_case);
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

bool make_builtin_initial_state(int case_id, std::vector<double> &y0_out) noexcept {
    return make_case_initial_state(case_id, false, y0_out);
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

        const std::size_t dim = case_dim_for(config.case_id, config.is_cal_case);
        result.is_cal_case = config.is_cal_case;
        result.injected_fault = fault_inject_name(config.fault_inject);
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
        const bool is_bruss = (config.case_id < 2);
        const bool closed_loop = (config.coupling_mode == CouplingMode::ClosedLoopSolverCoupled) && is_bruss;
        result.coupling_mode = closed_loop ? "closed_loop_solver_coupled"
                                           : ((config.coupling_mode == CouplingMode::ClosedLoopSolverCoupled)
                                                  ? "closed_loop_fallback_dopri5"
                                                  : "shadow_sidecar_verified");
        result.route = is_bruss ? (closed_loop ? "BDF2_JFNK_CLOSED_LOOP" : "RODAS5P_BANDED") : "DOPRI5";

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
        } else if (!make_case_initial_state(config.case_id, config.is_cal_case, y0)) {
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
        if (is_bruss && config.derivative_policy == MOSAIC_DERIV_FORBIDDEN) {
            result.status = MOSAIC_PERMISSION_DENIED;
            result.error_message = "RODAS5P banded Brusselator requires derivative permission";
            result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
            return result;
        }
        BrusselatorCtx bctx{dim / 2u, 0.02, 1.0, 3.0};
        int side = case_side_for(config.case_id, config.is_cal_case);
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
        opts.allow_gpu_cowork = config.allow_gpu_cowork ? 1u : 0u;
        opts.allow_window_escalation = 1u;
        opts.allow_homotopy_escalation = 1u;
        opts.replay_safe_callbacks = 1u;
        mosaic_capabilities_result_v2 caps{};
        const mosaic_status caps_rc = mosaic_query_capabilities_v2(&sys, &opts, &caps);
        if (caps_rc != MOSAIC_OK) {
            caps.status = caps_rc;
            caps.gpu_cowork_eligible = 0u;
            caps.shadow_probe_eligible = 0u;
        }

        const bool inject_cap_denied = (config.fault_inject == FaultInjectKind::CapabilityDenied);
        const bool inject_oom = (config.fault_inject == FaultInjectKind::SimulatedOom);
        const bool inject_stale = (config.fault_inject == FaultInjectKind::StaleCache);
        const bool inject_gpu_err = (config.fault_inject == FaultInjectKind::GpuKernelError);

        // Strictly lazy companion load ONLY when authorized by mosaic_query_capabilities_v2
        // and (for cold-gate routing) exact R9 causal cost bounds. Never hardcode time bounds.
        bool want_gpu = (mask & ~MOSAIC_MOD_B) != 0u;
        bool r9_gate_admitted = false;
        if (want_gpu) {
            const bool need_probe_cap = (mask & MOSAIC_MOD_A) != 0u;
            const bool cap_ok = !inject_cap_denied &&
                                config.allow_gpu_cowork &&
                                (caps.status == MOSAIC_OK) &&
                                (caps.gpu_cowork_eligible != 0u) &&
                                (!need_probe_cap || caps.shadow_probe_eligible != 0u);
            if (!cap_ok) {
                want_gpu = false;
                result.gate_decision = "CapabilityDeniedAbstain";
                result.module_stats.unsupported_module_fallbacks += 1u;
                result.counters.fallbacks += 1u;
                if (config.require_gpu) {
                    result.success = false;
                    result.status = MOSAIC_PERMISSION_DENIED;
                    result.error_message = "GPU cowork denied by capability registry";
                    result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
                    return result;
                }
            } else {
                result.gate_decision = "ExplicitModuleGpu";
            }
        } else if (config.use_cold_gate) {
            if (!config.allow_gpu_cowork || inject_cap_denied ||
                caps.status != MOSAIC_OK || caps.gpu_cowork_eligible == 0u) {
                result.gate_decision = "CapabilityDeniedAbstain";
                if (inject_cap_denied) {
                    result.module_stats.unsupported_module_fallbacks += 1u;
                    result.counters.fallbacks += 1u;
                }
            } else if (!config.has_cost_bounds) {
                // Unknown or absent certified cost bounds abstain strictly BEFORE dlopen.
                result.gate_decision = "CpuAbstainUnknownCost";
            } else {
                const CompanionTier tier =
                    config.use_overlap_critical_path
                        ? WorkModelColdGate::decide_r9_overlap_tier(
                              caps, dim, RhsCostSpec::moderate(),
                              config.cpu_prefix_lower_ns,
                              config.cpu_residual_lower_ns,
                              config.overlap_critical_path_upper_ns,
                              false)
                        : WorkModelColdGate::decide_r9_serial_tier(
                              caps, dim, RhsCostSpec::moderate(),
                              config.cpu_prefix_lower_ns,
                              config.cpu_residual_lower_ns,
                              config.gpu_paid_prefix_ns,
                              config.gpu_total_upper_ns,
                              false);
                if (tier == CompanionTier::FastCuda) {
                    want_gpu = true;
                    r9_gate_admitted = true;
                    result.gate_decision = config.use_overlap_critical_path
                                               ? "R9OverlapFastCuda"
                                               : "R9SerialFastCuda";
                } else {
                    result.gate_decision = "CpuAbstainCausalGate";
                }
            }
        } else {
            result.gate_decision = "CpuOnly";
        }

        // Fast-path R9 causal-gate trajectory continuation using traj_api with exact PI history
        // handoff, rolling MOSAIC-STEP-FP-V1 fingerprint, and zero-duplicate CPU rollback.
        if (r9_gate_admitted && config.enable_traj_handoff && !closed_loop &&
            (mask == MOSAIC_MOD_B)) {
            StepFingerprintAuditBridge fp_bridge{};
            fp_bridge.reset(config.emit_step_fingerprint);
            AdaptiveStepConfig acfg{};
            acfg.rtol = config.rtol;
            acfg.atol = config.atol;
            acfg.max_attempts = config.max_attempts;
            acfg.unclipped_dense_schedule = !is_bruss;
            if (config.emit_step_fingerprint) {
                acfg.audit_cb = &StepFingerprintAuditBridge::callback;
                acfg.audit_ctx = &fp_bridge;
            }
            Rodas5pWorkspace rodas_ws;
            PersistentExplicitSession exp_ws;
            std::size_t out_j = 1u;
            bool cpu_ok = false;
            int prefix_k = 0;
            if (is_bruss) {
                cpu_ok = (rodas_ws.configure_schedule(
                              Rodas5pBackend::Banded, sys, sys_ctx, config.derivative_policy,
                              y0.data(), result.t_grid.data(), result.t_grid.size(), acfg) == MOSAIC_OK);
                while (cpu_ok && out_j < config.n_outputs && !rodas_ws.is_complete() && prefix_k < 4) {
                    SessionAdvance adv{};
                    if (rodas_ws.advance_one_step(config.max_attempts, {}, &adv, result.t_grid[out_j]) != MOSAIC_OK ||
                        (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                        cpu_ok = false;
                        break;
                    }
                    const auto ck = rodas_ws.checkpoint();
                    if (ck.t >= result.t_grid[out_j]) {
                        std::memcpy(result.trajectory.data() + out_j * dim, ck.y, dim * sizeof(double));
                        ++out_j;
                    }
                    ++prefix_k;
                }
            } else {
                cpu_ok = (exp_ws.configure(
                              ExplicitRkMethod::Dopri5, sys, sys_ctx,
                              y0.data(), result.t_grid.data(), result.t_grid.size(), acfg) == MOSAIC_OK);
                while (cpu_ok && out_j < config.n_outputs && !exp_ws.is_complete() && prefix_k < 4) {
                    SessionAdvance adv{};
                    if (exp_ws.advance_one_step(config.max_attempts, {}, &adv) != MOSAIC_OK ||
                        (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                        cpu_ok = false;
                        break;
                    }
                    while (out_j < config.n_outputs && result.t_grid[out_j] <= exp_ws.last_step_t1()) {
                        if (exp_ws.next_output_via_dense(
                                result.t_grid[out_j], result.trajectory.data() + out_j * dim) != MOSAIC_OK) {
                            cpu_ok = false;
                            break;
                        }
                        ++out_j;
                    }
                    ++prefix_k;
                }
            }

            if (!cpu_ok) {
                result.status = MOSAIC_NUMERICAL_FAILURE;
                result.error_message = "CPU prefix failed before R9 traj_api handoff";
                result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
                return result;
            }
            if (out_j == config.n_outputs) {
                result.counters = is_bruss ? rodas_ws.counters() : exp_ws.counters();
                result.gate_decision = "R9CpuCompleteBeforeHandoff";
                if (config.emit_step_fingerprint && fp_bridge.chain.is_valid()) {
                    result.step_fingerprint = fp_bridge.chain.hex_string();
                    result.fp_steps = fp_bridge.chain.step_count();
                }
                result.success = all_finite(result.trajectory.data(), result.trajectory.size());
                result.status = result.success ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
                result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
                return result;
            }

            // Snapshot exact CPU checkpoint and PI controller history before attempting dlopen/GPU.
            const auto ck = is_bruss ? rodas_ws.checkpoint() : exp_ws.checkpoint();
            result.counters = is_bruss ? rodas_ws.counters() : exp_ws.counters();
            const mosaic_work_counters cpu_prefix_wc = result.counters;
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

            result.handoff_t = hs.t_start;
            result.handoff_h_proposed = hs.proposed_h;
            result.handoff_pi_prev_err = hs.pi_prev_err;
            result.handoff_rejected_streak = hs.rejected_streak;
            result.handoff_next_output_idx = hs.next_output_idx;
            result.handoff_step_id_offset = hs.step_id_offset;

            OwnedCompanionHandles ch_ho;
            const auto tl0 = SteadyClock::now();
            const CompanionTier loaded = ch_ho.loader.load_if_beneficial(
                CompanionTier::FastCuda, result.counters, config.explicit_companion_path);
            result.component_ns.companion_load_ns += elapsed_ns(tl0);
            result.companion_loaded = (loaded == CompanionTier::FastCuda) && ch_ho.loader.is_loaded();
            bool gpu_ok = false;
            if (result.companion_loaded && ch_ho.loader.traj_api() != nullptr && !inject_oom) {
                const auto *tapi = ch_ho.loader.traj_api();
                void *tws = nullptr;
                const auto tw0 = SteadyClock::now();
                const mosaic_status wrc = tapi->workspace_create(
                    is_bruss ? dim : 0u, is_bruss ? 0u : dim, config.n_outputs,
                    &result.counters, &tws);
                result.component_ns.workspace_create_ns += elapsed_ns(tw0);
                if (wrc == MOSAIC_OK && tws != nullptr) {
                    std::vector<double> t_sub;
                    t_sub.reserve(1u + (config.n_outputs - out_j));
                    t_sub.push_back(ck.t);
                    for (std::size_t j = out_j; j < config.n_outputs; ++j) {
                        if (result.t_grid[j] > ck.t) t_sub.push_back(result.t_grid[j]);
                    }
                    std::vector<double> traj_sub(t_sub.size() * dim, 0.0);
                    mosaic_traj_stats tst{};
                    mosaic_work_counters gwc{};
                    mosaic_status grc = MOSAIC_INTERNAL_ERROR;
                    mosaic_status hrc = MOSAIC_UNSUPPORTED_CAPABILITY;
                    if (tapi->set_handoff_state_host != nullptr) {
                        hrc = tapi->set_handoff_state_host(tws, &hs);
                    } else {
                        result.error_message = "traj_api missing set_handoff_state_host";
                    }
                    if (hrc == MOSAIC_OK && !inject_gpu_err) {
                        if (is_bruss) {
                            mosaic_traj_rodas5p_config gcfg{};
                            gcfg.dim = dim;
                            gcfg.n_outputs = t_sub.size();
                            gcfg.alpha = bctx.alpha;
                            gcfg.A = bctx.A;
                            gcfg.B = bctx.B;
                            gcfg.rtol = config.rtol;
                            gcfg.atol = config.atol;
                            gcfg.initial_step = ck.proposed_h;
                            gcfg.min_step = 1.0e-15;
                            gcfg.max_step = 1.0e30;
                            gcfg.safety = 0.9;
                            gcfg.min_factor = 0.2;
                            gcfg.max_factor = 5.0;
                            gcfg.reject_max_factor = 0.5;
                            gcfg.max_attempts = config.max_attempts;
                            gcfg.controller_kind = MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED;
                            gcfg.flags = MOSAIC_TRAJ_FLAG_CLIP_OUTPUTS |
                                         (config.emit_step_fingerprint ? MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS : 0u);
                            grc = tapi->rodas5p_brusselator_trajectory_host(
                                tws, &gcfg, ck.y, t_sub.data(), traj_sub.data(), &tst, &gwc);
                        } else {
                            mosaic_traj_erk2d_config gcfg{};
                            gcfg.model_id = (config.case_id == 2) ? MOSAIC_TRAJ_MODEL_GRAY_SCOTT_2D
                                                                  : MOSAIC_TRAJ_MODEL_ALLEN_CAHN_2D;
                            gcfg.method_id = MOSAIC_TRAJ_METHOD_DOPRI5;
                            gcfg.side = side;
                            gcfg.controller_kind = MOSAIC_TRAJ_CTRL_PREDICTIVE_CAPPED;
                            gcfg.dim = dim;
                            gcfg.n_outputs = t_sub.size();
                            gcfg.rtol = config.rtol;
                            gcfg.atol = config.atol;
                            gcfg.initial_step = ck.proposed_h;
                            gcfg.min_step = 1.0e-15;
                            gcfg.max_step = 1.0e30;
                            gcfg.safety = 0.9;
                            gcfg.min_factor = 0.2;
                            gcfg.max_factor = 5.0;
                            gcfg.reject_max_factor = 0.5;
                            gcfg.max_attempts = config.max_attempts;
                            gcfg.flags = config.emit_step_fingerprint ? MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS : 0u;
                            grc = tapi->erk2d_trajectory_host(
                                tws, &gcfg, ck.y, t_sub.data(), traj_sub.data(), &tst, &gwc);
                        }
                    } else if (inject_gpu_err) {
                        grc = MOSAIC_NUMERICAL_FAILURE;
                        tst.fallback_triggered = 1;
                        tst.fallback_reason = MOSAIC_TRAJ_FALLBACK_INJECTED;
                    }
                    gpu_ok = (hrc == MOSAIC_OK) && (grc == MOSAIC_OK) &&
                             (tst.status == MOSAIC_OK) &&
                             (tst.fallback_triggered == 0) &&
                             (tst.fallback_reason == 0) &&
                             (tst.cpu_fallback_steps == 0u) &&
                             (gwc.fallbacks == 0u) &&
                             (t_sub.size() == 1u + config.n_outputs - out_j) &&
                             (tst.next_output_idx == t_sub.size()) &&
                             (tst.accepted_steps > 0u) &&
                             (!is_bruss || (std::isfinite(tst.max_backward_error) && tst.max_backward_error <= 1.0e-11)) &&
                             all_finite(traj_sub.data(), traj_sub.size());
                    if (gpu_ok && config.emit_step_fingerprint) {
                        if (tapi->get_step_fingerprint_host == nullptr) {
                            gpu_ok = false;
                            result.error_message = "traj_api missing get_step_fingerprint_host";
                        } else {
                            char hex65[65]{};
                            uint64_t fp_steps = 0u;
                            if (tapi->get_step_fingerprint_host(tws, hex65, &fp_steps) == MOSAIC_OK &&
                                fp_steps == hs.step_id_offset + tst.accepted_steps) {
                                result.step_fingerprint.assign(hex65, 64u);
                                result.fp_steps = fp_steps;
                            } else {
                                gpu_ok = false;
                                result.error_message = "GPU step fingerprint retrieval failed or step count mismatch";
                            }
                        }
                    }
                    if (gpu_ok) {
                        const std::size_t need = config.n_outputs - out_j;
                        std::memcpy(result.trajectory.data() + out_j * dim,
                                    traj_sub.data() + (t_sub.size() - need) * dim,
                                    need * dim * sizeof(double));
                        mosaic_work_counters_accumulate(&result.counters, &gwc);
                        result.gpu_used = true;
                        result.handoff_occurred = true;
                        result.success = true;
                        result.status = MOSAIC_OK;
                    } else {
                        // Discard aborted suffix outputs & fingerprint; do NOT count discarded steps.
                        mosaic_work_counters wasted = gwc;
                        wasted.accepted_steps = 0u;
                        mosaic_work_counters_accumulate(&result.counters, &wasted);
                        result.step_fingerprint.clear();
                        result.fp_steps = 0u;
                    }
                    tapi->workspace_destroy(tws, &result.counters);
                }
            } else if (!result.companion_loaded) {
                result.error_message = ch_ho.loader.last_error();
            }
            ch_ho.destroy(result.component_ns, result.counters);

            if (!gpu_ok) {
                // Clean rollback to exact saved CPU checkpoint with zero duplicate accepted steps.
                result.counters.fallbacks += 1u;
                result.gpu_used = false;
                result.handoff_occurred = false;
                fp_bridge.chain = saved_fp_chain;
                result.gate_decision = result.companion_loaded
                                           ? "TrajHandoffGpuRollbackCpu"
                                           : "CompanionUnavailableCpuAbstain";
                if (is_bruss) {
                    while (cpu_ok && out_j < config.n_outputs && !rodas_ws.is_complete()) {
                        SessionAdvance adv{};
                        if (rodas_ws.advance_one_step(config.max_attempts, {}, &adv, result.t_grid[out_j]) != MOSAIC_OK ||
                            (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                            cpu_ok = false;
                            break;
                        }
                        const auto c2 = rodas_ws.checkpoint();
                        if (c2.t >= result.t_grid[out_j]) {
                            std::memcpy(result.trajectory.data() + out_j * dim, c2.y, dim * sizeof(double));
                            ++out_j;
                        }
                    }
                } else {
                    while (cpu_ok && out_j < config.n_outputs && !exp_ws.is_complete()) {
                        SessionAdvance adv{};
                        if (exp_ws.advance_one_step(config.max_attempts, {}, &adv) != MOSAIC_OK ||
                            (adv != SessionAdvance::Checkpoint && adv != SessionAdvance::Complete)) {
                            cpu_ok = false;
                            break;
                        }
                        while (out_j < config.n_outputs && result.t_grid[out_j] <= exp_ws.last_step_t1()) {
                            if (exp_ws.next_output_via_dense(
                                    result.t_grid[out_j], result.trajectory.data() + out_j * dim) != MOSAIC_OK) {
                                cpu_ok = false;
                                break;
                            }
                            ++out_j;
                        }
                    }
                }
                const auto post = is_bruss ? rodas_ws.counters() : exp_ws.counters();
                result.counters.rhs_evals += (post.rhs_evals - cpu_prefix_wc.rhs_evals);
                result.counters.jacobian_evals += (post.jacobian_evals - cpu_prefix_wc.jacobian_evals);
                result.counters.linear_factorizations += (post.linear_factorizations - cpu_prefix_wc.linear_factorizations);
                result.counters.linear_solves += (post.linear_solves - cpu_prefix_wc.linear_solves);
                result.counters.accepted_steps += (post.accepted_steps - cpu_prefix_wc.accepted_steps);
                result.counters.rejected_steps += (post.rejected_steps - cpu_prefix_wc.rejected_steps);
                if (config.emit_step_fingerprint && fp_bridge.chain.is_valid()) {
                    result.step_fingerprint = fp_bridge.chain.hex_string();
                    result.fp_steps = fp_bridge.chain.step_count();
                }
                if (config.require_gpu) {
                    result.success = false;
                    result.status = MOSAIC_UNSUPPORTED_CAPABILITY;
                    if (result.error_message.empty()) {
                        result.error_message = "gpu='on' requested but traj_api handoff failed";
                    }
                } else {
                    result.success = cpu_ok && (out_j == config.n_outputs) &&
                                     all_finite(result.trajectory.data(), result.trajectory.size());
                    result.status = result.success ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
                }
            }
            result.seconds = std::chrono::duration<double>(SteadyClock::now() - wall_start).count();
            return result;
        }

        OwnedCompanionHandles ch;
        if (want_gpu) {
            const auto tl0 = SteadyClock::now();
            const CompanionTier loaded = ch.loader.load_if_beneficial(
                CompanionTier::FastCuda, result.counters, config.explicit_companion_path);
            result.component_ns.companion_load_ns += elapsed_ns(tl0);
            result.companion_loaded = (loaded == CompanionTier::FastCuda) && ch.loader.is_loaded();
            if (!result.companion_loaded) {
                result.error_message = ch.loader.last_error();
                if (r9_gate_admitted) {
                    result.gate_decision = "CompanionUnavailableCpuAbstain";
                }
            }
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
                const bool need_jfnk = closed_loop && (mask & MOSAIC_MOD_G) != 0u &&
                                       ch.loader.traj_api() != nullptr &&
                                       ch.loader.traj_api()->jfnk_workspace_create != nullptr &&
                                       ch.loader.traj_api()->jfnk_bdf_solve_host != nullptr &&
                                       dim <= MOSAIC_JFNK_MAX_DIM;

                if (need_pde) {
                    if (!inject_oom && ch.loader.pde_api()->workspace_create(
                            std::max<std::size_t>(dim, 512u), &result.counters, &ch.pde_ws) ==
                        MOSAIC_OK) {
                        ch.pde_active = true;
                        result.gpu_used = true;
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                }
                if (need_vec) {
                    if (!inject_oom && ch.loader.vector_api()->vector_workspace_create(
                            std::max<std::size_t>(dim, 512u), &result.counters, &ch.vec_ws) ==
                        MOSAIC_OK) {
                        ch.vec_active = true;
                        result.gpu_used = true;
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                }
                if (need_probe) {
                    if (!inject_oom && ch.loader.api()->probe_create(
                            dim, &result.counters, &ch.probe_ws) == MOSAIC_OK) {
                        ch.probe_active = true;
                        result.gpu_used = true;
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                }
                if (need_jfnk) {
                    if (!inject_oom && ch.loader.traj_api()->jfnk_workspace_create(
                            std::max<std::size_t>(dim, 512u), 32u, 4u,
                            &result.counters, &ch.jfnk_ws) == MOSAIC_OK) {
                        ch.jfnk_active = true;
                        result.gpu_used = true;
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                }
                result.component_ns.workspace_create_ns += elapsed_ns(tw0);
            }
        }
        if (config.require_gpu && !result.gpu_used) {
            result.success = false;
            result.status = MOSAIC_UNSUPPORTED_CAPABILITY;
            result.error_message = "gpu='on' requested but GPU companion/workspace unavailable";
            return result;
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
        // Case 0/1: Brusselator 1D — Closed-Loop BDF1/BDF2 Newton-GMRES/JFNK
        // ====================================================================
        if (closed_loop) {
            const mosaic_brusselator_params bparams{bctx.alpha, bctx.A, bctx.B};
            const double newton_tol = 0.05;
            const int32_t base_gmres_m = (config.gmres_m > 0) ? std::min<int32_t>(config.gmres_m, 32) : 20;
            const int32_t smw_rank = (config.smw_max_rank > 0) ? std::min<int32_t>(config.smw_max_rank, 4) : 4;
            const double base_rescue_trigger =
                (config.rescue_trigger_wrms > 0.0) ? config.rescue_trigger_wrms : 5.0;

            int32_t active_gmres_m = base_gmres_m;
            int32_t active_max_newton = 12;
            double active_rescue_trigger = base_rescue_trigger;
            double active_max_growth = 4.0;
            std::uint64_t last_seen_probes = 0u;

            std::vector<double> y_nm1 = y0;
            std::vector<double> y_nm2 = y0;
            std::vector<double> f_nm1(dim, 0.0);
            std::vector<double> f_new(dim, 0.0);
            std::vector<double> psi(dim, 0.0);
            std::vector<double> y_start(dim, 0.0);
            std::vector<double> y_new(dim, 0.0);
            std::vector<double> y_half(dim, 0.0);
            std::vector<double> d0_buf(dim, 0.0);
            std::vector<double> lte_buf(dim, 0.0);
            std::vector<double> res_tmp(dim, 0.0);
            std::vector<int32_t> cand_indices;
            cand_indices.reserve(MOSAIC_VECTOR_MAX_SAMPLES);

            CpuJfnkScratch cpu_scr;
            cpu_scr.resize(dim, 32u);
            CpuSmwAdapter cpu_smw;
            if (flag_m && !ch.jfnk_active) {
                cpu_smw.init(dim, smw_rank);
            }

            result.counters.rhs_evals += 1u;
            if (sys.rhs(sys_ctx, t0, y_nm1.data(), dim, f_nm1.data()) != MOSAIC_OK) {
                throw std::runtime_error("initial RHS failed");
            }

            // Initialize RankROnlineAdapter on GPU when M active & G off (audits secant pairs on GPU).
            if (flag_m && !ch.jfnk_active && ch.vec_active && ch.loader.vector_api() != nullptr) {
                const auto tm0 = SteadyClock::now();
                std::vector<double> d0_init(dim, 1.0);
                brusselator_build_d0_cpu(bctx, 1.0e-3, y_nm1.data(), d0_init.data());
                mosaic_adapter_config acfg{};
                acfg.dim = static_cast<int32_t>(dim);
                acfg.max_rank = smw_rank;
                acfg.model_id = MOSAIC_ADAPTER_MODEL_BRUSSELATOR_1D;
                acfg.factor_norm_cap = 1024.0;
                acfg.min_pivot_tol = 1.0e-3;
                acfg.h = 1.0e-3;
                acfg.tol = std::max(1.0e-6, config.atol);
                acfg.bparams = bparams;
                if (ch.loader.vector_api()->adapter_reset(
                        ch.vec_ws, &acfg, d0_init.data(), &result.counters) == MOSAIC_OK) {
                    adapter_initialized = true;
                } else {
                    result.counters.fallbacks += 1u;
                }
                result.component_ns.adapter_ns += elapsed_ns(tm0);
            }

            double t = t0;
            const double span = t_end - t0;
            double h_nm1 = 0.0;
            double proposed_h = std::min(span * 0.01, std::max(5.0e-4, 0.2 * std::sqrt(config.rtol)));
            bool has_bdf2_hist = false;
            bool prev_rejected = false;
            bool force_rescue_next = false;
            std::size_t next_idx = 1u;
            std::uint64_t attempts = 0u;
            std::uint64_t accepted_count = 0u;
            StepAuditJsonlWriter audit_writer;
            if (!config.audit_ledger_path.empty()) {
                if (!audit_writer.open(config.audit_ledger_path.c_str())) {
                    result.status = MOSAIC_INVALID_ARGUMENT;
                    result.error_message = "failed to open audit_ledger_path";
                    return result;
                }
            }
            // (shadow-sidecar path does not run closed-loop JFNK audit)
            std::uint64_t last_probe_step = 0u;
            bool eess_reset_needed = true;
            std::uint64_t last_rescue_step = 0u;
            bool have_rescued_this_step = false;
            bool stale_fault_injected_once = false;
            bool saw_homotopy_alignment = false;

            auto eval_bdf_wrms = [&](double t_eval_next, const double *y_cand, double gamma_s, const double *psi_v) noexcept -> double {
                result.counters.rhs_evals += 1u;
                result.counters.residual_evals += 1u;
                if (sys.rhs(sys_ctx, t_eval_next, y_cand, dim, f_verify_scratch.data()) != MOSAIC_OK) {
                    return std::numeric_limits<double>::infinity();
                }
                double dummy_l2 = 0.0;
                bool ok = true;
                const double w = compute_bdf_res_metrics_cpu(
                    dim, gamma_s, config.rtol, config.atol, y_cand, psi_v,
                    f_verify_scratch.data(), nullptr, dummy_l2, ok);
                return ok ? w : std::numeric_limits<double>::infinity();
            };

            auto apply_probe_routing = [&]() noexcept {
                if (!flag_a || result.module_stats.probe_completed <= last_seen_probes) return;
                last_seen_probes = result.module_stats.probe_completed;
                result.module_stats.probe_routing_decisions += 1u;
                const int reg = result.module_stats.last_probe_regime;
                const double nn = result.module_stats.last_probe_nonnormality;
                if (reg == static_cast<int>(Regime::Stiff) || nn > 1.0e-2) {
                    active_gmres_m = std::min<int32_t>(32, std::max<int32_t>(base_gmres_m, 28));
                    active_max_newton = 14;
                    active_rescue_trigger = 0.8 * base_rescue_trigger;
                    active_max_growth = 3.0;
                } else if (reg == static_cast<int>(Regime::Oscillatory)) {
                    active_gmres_m = base_gmres_m;
                    active_max_newton = 12;
                    active_rescue_trigger = base_rescue_trigger;
                    active_max_growth = 2.0;
                } else {
                    active_gmres_m = std::max<int32_t>(10, base_gmres_m - 6);
                    active_max_newton = 10;
                    active_rescue_trigger = 1.5 * base_rescue_trigger;
                    active_max_growth = 4.0;
                }
            };

            while (next_idx < config.n_outputs && t < t_end) {
                if (attempts >= config.max_attempts) {
                    result.status = MOSAIC_RESOURCE_EXHAUSTED;
                    result.error_message = "max_attempts exhausted";
                    break;
                }
                double h = std::min(proposed_h, t_end - t);
                h = std::min(h, 0.25);
                if (h < 1.0e-14 || !(t + h > t)) {
                    result.status = MOSAIC_NUMERICAL_FAILURE;
                    result.error_message = "step size underflow";
                    break;
                }

                const bool use_bdf2 = has_bdf2_hist && (h_nm1 > 0.0);
                double gamma_s = h;
                double omega = 1.0;
                if (!use_bdf2) {
                    std::memcpy(psi.data(), y_nm1.data(), dim * sizeof(double));
                } else {
                    omega = h / h_nm1;
                    const double denom = 1.0 + 2.0 * omega;
                    const double c1 = (1.0 + omega) * (1.0 + omega) / denom;
                    const double c2 = (omega * omega) / denom;
                    gamma_s = (1.0 + omega) * h / denom;
                    for (std::size_t i = 0; i < dim; ++i) {
                        psi[i] = c1 * y_nm1[i] - c2 * y_nm2[i];
                    }
                }

                // --- Module A: Async R^n NdShadowProbe driving live routing/budgets ---
                if (flag_a && ch.probe_active) {
                    poll_shadow_probe(ch.loader.api(), ch.probe_ws, probe_gen, probe_pending,
                                      result.module_stats, result.component_ns, result.counters);
                    apply_probe_routing();
                    if (accepted_count == 0u || accepted_count >= last_probe_step + 6u) {
                        maybe_submit_probe(t, y_nm1.data(), f_nm1.data(), h);
                        last_probe_step = accepted_count;
                    }
                }

                // --- Module G: Conditional CUDA Graph Epoch (once per trajectory, isolated proxy) ---
                if (flag_g && !graph_epoch_done && ch.vec_active) {
                    maybe_run_graph_epoch(t, y_nm1.data(), h);
                }

                // Base constant predictor y^(0) = y_{n-1} (strictly avoids explicit high-freq blow-up).
                std::memcpy(y_start.data(), y_nm1.data(), dim * sizeof(double));
                double dummy_l2 = 0.0;
                bool r0_ok = true;
                double r_start_wrms = compute_bdf_res_metrics_cpu(
                    dim, gamma_s, config.rtol, config.atol, y_start.data(), psi.data(),
                    f_nm1.data(), nullptr, dummy_l2, r0_ok);
                if (!r0_ok) r_start_wrms = std::numeric_limits<double>::infinity();

                // --- Module W: Overlapping BDF1 window solver genuinely warm-starts y^(0) ---
                if (flag_w && ch.pde_active && ch.loader.pde_api() != nullptr) {
                    const auto tw0 = SteadyClock::now();
                    mosaic_pde_window_config wcfg{};
                    wcfg.model_id = MOSAIC_PDE_MODEL_BRUSSELATOR_1D;
                    wcfg.dim = static_cast<int32_t>(dim);
                    wcfg.side = 0;
                    wcfg.width = 2;
                    wcfg.max_iters = 32;
                    wcfg.h = 0.5 * h;
                    wcfg.tol = std::max(1.0e-7, 0.05 * config.rtol);
                    mosaic_pde_step_stats wstats{};
                    const mosaic_status wrc = ch.loader.pde_api()->window_bdf1_solve_host(
                        ch.pde_ws, &wcfg, y_nm1.data(), y_win_out.data(), &wstats, &result.counters);
                    result.module_stats.window_calls += 1u;
                    result.component_ns.window_ns += elapsed_ns(tw0);
                    if (wrc == MOSAIC_OK && all_finite(y_win_out.data() + dim, dim)) {
                        if (wstats.status == MOSAIC_OK) result.module_stats.window_converged += 1u;
                        if (inject_stale && !stale_fault_injected_once) {
                            stale_fault_injected_once = true;
                            for (std::size_t i = 0; i < dim; ++i) y_win_out[dim + i] += 10.0;
                            result.counters.fallbacks += 1u;
                        }
                        const auto tv0 = SteadyClock::now();
                        const double w_res = eval_bdf_wrms(std::min(t_end, t + h), y_win_out.data() + dim, gamma_s, psi.data());
                        result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                        result.module_stats.residual_verifications += 1u;
                        result.module_stats.bdf1_candidates_verified += 1u;
                        if (std::isfinite(w_res) && w_res < r_start_wrms) {
                            std::memcpy(y_start.data(), y_win_out.data() + dim, dim * sizeof(double));
                            r_start_wrms = w_res;
                            result.module_stats.window_verified += 1u;
                            result.module_stats.window_warmstarts_used += 1u;
                        } else {
                            result.module_stats.aux_proposals_rejected += 1u;
                        }
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                }

                // --- Modules E, T, H: Closed-loop rescue on high predictor residual or stagnation ---
                const bool need_rescue =
                    (flag_e || flag_t || flag_h) &&
                    (force_rescue_next || r_start_wrms > active_rescue_trigger);
                bool eess_staged = false;
                cand_indices.clear();
                if (need_rescue && (!have_rescued_this_step || force_rescue_next ||
                                    accepted_count != last_rescue_step)) {
                    have_rescued_this_step = true;
                    last_rescue_step = accepted_count;
                    force_rescue_next = false;

                    if ((flag_e || flag_t) && ch.vec_active && ch.loader.vector_api() != nullptr) {
                        const auto te0 = SteadyClock::now();
                        build_2d_eess_basis(dim, f_nm1.data(),
                                            have_prev_delta ? prev_delta.data() : nullptr, basis_buf);
                        const double r_xi = std::max(
                            1.0e-5,
                            std::min(0.05, 0.25 * h * std::max(1.0, vec_norm2(f_nm1.data(), dim))));
                        build_eess_xi_cloud(eess_m, r_xi, xi_buf);

                        mosaic_eess_config ecfg{};
                        ecfg.dim = static_cast<int32_t>(dim);
                        ecfg.basis_dim = 2;
                        ecfg.n_samples = eess_m;
                        ecfg.capacity = 16;
                        ecfg.model_id = MOSAIC_EESS_MODEL_BRUSSELATOR_1D;
                        ecfg.radius = flag_t ? (0.8 * r_xi) : 0.0;
                        ecfg.h = gamma_s;
                        ecfg.tol = 1.0;
                        ecfg.bparams = bparams;

                        mosaic_eess_schedule_summary esum{};
                        if (!eess_initialized || eess_reset_needed) {
                            if (ch.loader.vector_api()->eess_init_committed(
                                    ch.vec_ws, &ecfg, y_start.data(), basis_buf.data(), xi_buf.data(),
                                    &esum, &result.counters) == MOSAIC_OK) {
                                eess_initialized = true;
                                eess_reset_needed = false;
                            } else {
                                result.counters.fallbacks += 1u;
                            }
                        }
                        if (eess_initialized) {
                            const mosaic_status erc = ch.loader.vector_api()->eess_project_and_score(
                                ch.vec_ws, &ecfg, y_nm1.data(), y_start.data(), basis_buf.data(),
                                xi_buf.data(), nullptr, config.rtol, config.atol,
                                eess_cands.data(), eess_scores.data(), &esum, &result.counters);
                            if (flag_e) {
                                result.module_stats.eess_calls += 1u;
                                result.module_stats.eess_rescues_attempted += 1u;
                            } else {
                                result.module_stats.eess_stencil_calls += 1u;
                            }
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
                                        if (idx >= 0 && idx < eess_m) cand_indices.push_back(idx);
                                    }
                                    if (cand_indices.empty()) cand_indices.push_back(0);
                                    const std::uint64_t pruned =
                                        static_cast<std::uint64_t>(eess_m - cand_indices.size());
                                    result.module_stats.topo_pruned_candidates += pruned;
                                    result.module_stats.topo_pruned_seeds += pruned;
                                    result.component_ns.topology_ns += elapsed_ns(tt0);
                                } else {
                                    for (int k = 0; k < eess_m; ++k) cand_indices.push_back(k);
                                }
                            } else {
                                result.counters.fallbacks += 1u;
                            }
                        }
                        result.component_ns.eess_ns += elapsed_ns(te0);

                        // Audit ONLY surviving representatives against the exact FP64 BDF residual.
                        double best_eess_res = r_start_wrms;
                        int32_t best_eess_idx = -1;
                        for (int32_t cidx : cand_indices) {
                            const double *cand_ptr =
                                eess_cands.data() + static_cast<std::size_t>(cidx) * dim;
                            const auto tv0 = SteadyClock::now();
                            const double c_res = eval_bdf_wrms(std::min(t_end, t + h), cand_ptr, gamma_s, psi.data());
                            result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                            result.module_stats.residual_verifications += 1u;
                            result.module_stats.bdf1_candidates_verified += 1u;
                            if (std::isfinite(c_res) && c_res < best_eess_res) {
                                best_eess_res = c_res;
                                best_eess_idx = cidx;
                            } else {
                                result.module_stats.aux_proposals_rejected += 1u;
                            }
                        }
                        if (best_eess_idx >= 0) {
                            std::memcpy(
                                y_start.data(),
                                eess_cands.data() + static_cast<std::size_t>(best_eess_idx) * dim,
                                dim * sizeof(double));
                            r_start_wrms = best_eess_res;
                            result.module_stats.eess_seeds_accepted += 1u;
                        }
                    }

                    if (flag_h) {
                        const auto th0 = SteadyClock::now();
                        bool h_seed_taken = false;
                        // 1. Run GPU VectorMultiLaneHomotopy on surviving E/T representatives (when vector_api active).
                        if (ch.vec_active && ch.loader.vector_api() != nullptr) {
                            const std::size_t h_seeds =
                                (flag_e && eess_staged && !cand_indices.empty())
                                    ? cand_indices.size()
                                    : 1u;
                            for (std::size_t si = 0; si < h_seeds; ++si) {
                                const double *seed_ptr =
                                    (flag_e && eess_staged && si < cand_indices.size())
                                        ? (eess_cands.data() +
                                           static_cast<std::size_t>(cand_indices[si]) * dim)
                                        : y_start.data();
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
                                if (hres.turning_point_detected != 0) {
                                    result.module_stats.homotopy_folds_detected += 1u;
                                }
                                if ((hres.dlambda_ds_initial * hres.dlambda_ds_final < 0.0) ||
                                    (hres.min_alignment < 0.0)) {
                                    result.module_stats.homotopy_branch_reversals += 1u;
                                }
                                if (std::isfinite(hres.max_residual)) {
                                    result.module_stats.homotopy_max_path_residual = std::max(
                                        result.module_stats.homotopy_max_path_residual,
                                        hres.max_residual);
                                }
                                if ((hrc == MOSAIC_OK || hres.steps_taken > 0) &&
                                    std::isfinite(hres.min_alignment)) {
                                    if (!saw_homotopy_alignment) {
                                        result.module_stats.homotopy_min_alignment = hres.min_alignment;
                                        saw_homotopy_alignment = true;
                                    } else {
                                        result.module_stats.homotopy_min_alignment = std::min(
                                            result.module_stats.homotopy_min_alignment,
                                            hres.min_alignment);
                                    }
                                }
                                if (hrc == MOSAIC_OK && hres.reached_target != 0 &&
                                    hres.max_residual <= hcfg.tol && all_finite(hom_out.data(), dim)) {
                                    result.module_stats.homotopy_converged += 1u;
                                    if (inject_stale && !stale_fault_injected_once) {
                                        stale_fault_injected_once = true;
                                        for (std::size_t i = 0; i < dim; ++i) hom_out[i] += 10.0;
                                        result.counters.fallbacks += 1u;
                                    }
                                    const auto tv0 = SteadyClock::now();
                                    const double h_res = eval_bdf_wrms(std::min(t_end, t + h), hom_out.data(), gamma_s, psi.data());
                                    result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                                    result.module_stats.residual_verifications += 1u;
                                    result.module_stats.bdf1_candidates_verified += 1u;
                                    if (std::isfinite(h_res) && h_res < r_start_wrms) {
                                        std::memcpy(y_start.data(), hom_out.data(), dim * sizeof(double));
                                        r_start_wrms = h_res;
                                        result.module_stats.homotopy_verified_bdf1 += 1u;
                                        result.module_stats.homotopy_seeds_accepted += 1u;
                                        h_seed_taken = true;
                                    } else {
                                        result.module_stats.aux_proposals_rejected += 1u;
                                    }
                                } else {
                                    result.counters.fallbacks += 1u;
                                }
                            }
                        }

                        // 2. Classic Newton-homotopy continuation:
                        //    H(y, s) = R_bdf(y) - (1 - s) * R_bdf(y_start) = 0 at s = 0.5
                        //    i.e., (y - psi_hom) - gamma_s * f(y) = 0, psi_hom = psi + 0.5 * R_bdf(y_start).
                        //    Strictly billed into counters.* AND module_stats.rescue_*!
                        if (!h_seed_taken && r_start_wrms > active_rescue_trigger) {
                            result.module_stats.homotopy_step_calls += 1u;
                            result.counters.rhs_evals += 1u;
                            (void)sys.rhs(sys_ctx, t, y_start.data(), dim, f_verify_scratch.data());
                            std::vector<double> psi_hom(dim, 0.0);
                            for (std::size_t i = 0; i < dim; ++i) {
                                const double r_bdf_i = (y_start[i] - psi[i]) - gamma_s * f_verify_scratch[i];
                                psi_hom[i] = psi[i] + 0.5 * r_bdf_i;
                            }
                            brusselator_build_d0_cpu(bctx, gamma_s, y_start.data(), d0_buf.data());
                            mosaic_jfnk_bdf_config hcfg{};
                            hcfg.dim = dim;
                            hcfg.model_id = MOSAIC_JFNK_MODEL_BRUSSELATOR_1D;
                            hcfg.max_newton_iters = 6;
                            hcfg.gmres_m = active_gmres_m;
                            hcfg.max_gmres_restarts = 1;
                            hcfg.smw_max_rank = flag_m ? smw_rank : 0;
                            hcfg.precond_kind = flag_m ? MOSAIC_JFNK_PRECOND_SMW_RANKR : MOSAIC_JFNK_PRECOND_DIAG;
                            hcfg.flags = flag_m ? MOSAIC_JFNK_FLAG_ALLOW_SMW : MOSAIC_JFNK_FLAG_NONE;
                            hcfg.gamma_s = gamma_s;
                            hcfg.lambda_scale = 1.0;
                            hcfg.rtol = config.rtol;
                            hcfg.atol = config.atol;
                            hcfg.newton_tol_wrms = std::max(0.2, 0.1 * r_start_wrms);
                            hcfg.gmres_forcing_min = 1.0e-5;
                            hcfg.gmres_forcing_max = 0.1;
                            hcfg.smw_eta = 0.85;
                            hcfg.smw_factor_norm_cap = 1024.0;
                            hcfg.smw_min_pivot_tol = 1.0e-3;
                            hcfg.alpha = bctx.alpha;
                            hcfg.A = bctx.A;
                            hcfg.B = bctx.B;
                            mosaic_jfnk_bdf_stats hst{};
                            mosaic_status hrc = MOSAIC_NUMERICAL_FAILURE;
                            if (flag_g && ch.jfnk_active && ch.loader.traj_api() != nullptr) {
                                hrc = ch.loader.traj_api()->jfnk_bdf_solve_host(
                                    ch.jfnk_ws, &hcfg, psi_hom.data(), y_start.data(), d0_buf.data(),
                                    nullptr, nullptr, y_half.data(), nullptr, &hst, &result.counters);
                                result.module_stats.jfnk_gpu_solves += 1u;
                            } else {
                                hrc = cpu_jfnk_bdf_solve(
                                    bctx, hcfg, psi_hom.data(), y_start.data(), d0_buf.data(),
                                    flag_m ? &cpu_smw : nullptr, cpu_scr, y_half.data(), nullptr,
                                    hst, result.counters);
                                result.module_stats.jfnk_cpu_solves += 1u;
                            }
                            result.module_stats.rescue_newton_iterations += hst.newton_iters;
                            result.module_stats.rescue_krylov_iterations += hst.krylov_iters;
                            result.module_stats.adapter_precond_applies += hst.adapter_precond_applies;
                            result.module_stats.adapter_updates += hst.adapter_updates;
                            result.module_stats.adapter_rollbacks += hst.adapter_rollbacks;
                            result.module_stats.adapter_abstains += hst.adapter_abstains;
                            result.module_stats.adapter_smw_fallbacks += hst.smw_fallbacks;
                            if (hrc == MOSAIC_OK && hst.converged != 0 && all_finite(y_half.data(), dim)) {
                                const auto tv0 = SteadyClock::now();
                                const double half_res = eval_bdf_wrms(std::min(t_end, t + h), y_half.data(), gamma_s, psi.data());
                                result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                                result.module_stats.residual_verifications += 1u;
                                result.module_stats.bdf1_candidates_verified += 1u;
                                if (std::isfinite(half_res) && half_res < r_start_wrms) {
                                    std::memcpy(y_start.data(), y_half.data(), dim * sizeof(double));
                                    r_start_wrms = half_res;
                                    result.module_stats.homotopy_seeds_accepted += 1u;
                                } else {
                                    result.module_stats.aux_proposals_rejected += 1u;
                                }
                            } else {
                                result.module_stats.aux_proposals_rejected += 1u;
                            }
                        }
                        result.component_ns.homotopy_ns += elapsed_ns(th0);
                    }
                }

                // --- Main Newton-GMRES/JFNK Solve for R(y) = y - psi - gamma_s * f(y) = 0 ---
                ++attempts;
                brusselator_build_d0_cpu(bctx, gamma_s, y_start.data(), d0_buf.data());
                mosaic_jfnk_bdf_config jcfg{};
                jcfg.dim = dim;
                jcfg.model_id = MOSAIC_JFNK_MODEL_BRUSSELATOR_1D;
                jcfg.max_newton_iters = active_max_newton;
                jcfg.gmres_m = active_gmres_m;
                jcfg.max_gmres_restarts = 2;
                jcfg.smw_max_rank = flag_m ? smw_rank : 0;
                jcfg.precond_kind = flag_m ? MOSAIC_JFNK_PRECOND_SMW_RANKR : MOSAIC_JFNK_PRECOND_DIAG;
                jcfg.flags = flag_m ? MOSAIC_JFNK_FLAG_ALLOW_SMW : MOSAIC_JFNK_FLAG_NONE;
                jcfg.gamma_s = gamma_s;
                jcfg.lambda_scale = 1.0;
                jcfg.rtol = config.rtol;
                jcfg.atol = config.atol;
                jcfg.newton_tol_wrms = newton_tol;
                jcfg.gmres_forcing_min = 1.0e-6;
                jcfg.gmres_forcing_max = 0.05;
                jcfg.smw_eta = 0.85;
                jcfg.smw_factor_norm_cap = 1024.0;
                jcfg.smw_min_pivot_tol = 1.0e-3;
                jcfg.alpha = bctx.alpha;
                jcfg.A = bctx.A;
                jcfg.B = bctx.B;

                const auto ts0 = SteadyClock::now();
                mosaic_jfnk_bdf_stats jst{};
                mosaic_status step_st = MOSAIC_NUMERICAL_FAILURE;
                bool used_gpu_jfnk = false;
                if (flag_g && ch.jfnk_active && ch.loader.traj_api() != nullptr) {
                    if (inject_gpu_err) {
                        step_st = MOSAIC_NUMERICAL_FAILURE;
                        jst.stagnated = 0;
                    } else {
                        step_st = ch.loader.traj_api()->jfnk_bdf_solve_host(
                            ch.jfnk_ws, &jcfg, psi.data(), y_start.data(), d0_buf.data(),
                            nullptr, nullptr, y_new.data(), f_new.data(), &jst, &result.counters);
                    }
                    if (step_st == MOSAIC_OK || jst.stagnated != 0) {
                        used_gpu_jfnk = true;
                        result.module_stats.jfnk_gpu_solves += 1u;
                    } else {
                        result.module_stats.jfnk_gpu_fallbacks += 1u;
                        result.counters.fallbacks += 1u;
                    }
                }
                if (inject_stale && !stale_fault_injected_once && !flag_w && !flag_h) {
                    stale_fault_injected_once = true;
                    std::vector<double> y_stale_cand(y_start.begin(), y_start.end());
                    for (std::size_t i = 0; i < dim; ++i) y_stale_cand[i] += 10.0;
                    const auto tv0 = SteadyClock::now();
                    const double stale_res = eval_bdf_wrms(
                        std::min(t_end, t + h), y_stale_cand.data(), gamma_s, psi.data());
                    result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                    result.module_stats.residual_verifications += 1u;
                    result.module_stats.bdf1_candidates_verified += 1u;
                    if (std::isfinite(stale_res) && stale_res < r_start_wrms) {
                        std::memcpy(y_start.data(), y_stale_cand.data(), dim * sizeof(double));
                        r_start_wrms = stale_res;
                    } else {
                        result.module_stats.aux_proposals_rejected += 1u;
                        result.module_stats.adapter_rollbacks += 1u;
                        result.counters.fallbacks += 1u;
                    }
                }
                if (!used_gpu_jfnk) {
                    step_st = cpu_jfnk_bdf_solve(
                        bctx, jcfg, psi.data(), y_start.data(), d0_buf.data(),
                        flag_m ? &cpu_smw : nullptr, cpu_scr, y_new.data(), f_new.data(),
                        jst, result.counters);
                    result.module_stats.jfnk_cpu_solves += 1u;
                }
                result.component_ns.step_solve_ns += elapsed_ns(ts0);
                result.module_stats.adapter_precond_applies += jst.adapter_precond_applies;
                result.module_stats.adapter_updates += jst.adapter_updates;
                result.module_stats.adapter_rollbacks += jst.adapter_rollbacks;
                result.module_stats.adapter_abstains += jst.adapter_abstains;
                result.module_stats.adapter_smw_fallbacks += jst.smw_fallbacks;

                // Mirror accepted secant updates into GPU RankROnlineAdapter when M is active with G off.
                if (flag_m && !used_gpu_jfnk && adapter_initialized && ch.vec_active &&
                    ch.loader.vector_api() != nullptr && step_st == MOSAIC_OK && jst.converged != 0) {
                    const auto tm0 = SteadyClock::now();
                    result.counters.rhs_evals += 1u;
                    if (sys.rhs(sys_ctx, t + h, y_new.data(), dim, f_verify_scratch.data()) == MOSAIC_OK) {
                        for (std::size_t i = 0; i < dim; ++i) {
                            s_vec[i] = y_new[i] - y_start[i];
                            y_sec_vec[i] = s_vec[i] - gamma_s * (f_verify_scratch[i] - f_nm1[i]);
                        }
                        mosaic_adapter_stats ustats{};
                        (void)ch.loader.vector_api()->adapter_update_secant(
                            ch.vec_ws, accepted_count + 1u, s_vec.data(), y_sec_vec.data(),
                            0.5f, &ustats, &result.counters);
                    }
                    result.component_ns.adapter_ns += elapsed_ns(tm0);
                }

                // --- Strict Independent FP64 Original Discrete Residual & LTE Gate ---
                bool accept_step = false;
                double lte_wrms = std::numeric_limits<double>::infinity();
                if (step_st == MOSAIC_OK && jst.converged != 0 && all_finite(y_new.data(), dim)) {
                    const auto tv0 = SteadyClock::now();
                    result.counters.rhs_evals += 1u;
                    result.counters.residual_evals += 1u;
                    const mosaic_status rst =
                        sys.rhs(sys_ctx, t + h, y_new.data(), dim, f_verify_scratch.data());
                    result.module_stats.residual_verifications += 1u;
                    if (rst == MOSAIC_OK && all_finite(f_verify_scratch.data(), dim)) {
                        double res_l2_chk = 0.0;
                        bool rok = true;
                        const double res_wrms_chk = compute_bdf_res_metrics_cpu(
                            dim, gamma_s, config.rtol, config.atol, y_new.data(), psi.data(),
                            f_verify_scratch.data(), res_tmp.data(), res_l2_chk, rok);
                        if (rok && res_wrms_chk <= newton_tol) {
                            if (!use_bdf2) {
                                for (std::size_t i = 0; i < dim; ++i) {
                                    const double yp = y_nm1[i] + h * f_nm1[i];
                                    lte_buf[i] = 0.5 * (y_new[i] - yp);
                                }
                            } else {
                                const double lte_c = (1.0 + omega) / (2.0 + 3.0 * omega);
                                const double om2 = omega * omega;
                                for (std::size_t i = 0; i < dim; ++i) {
                                    const double yp =
                                        y_nm1[i] + h * f_nm1[i] +
                                        om2 * (y_nm2[i] - y_nm1[i] + h_nm1 * f_nm1[i]);
                                    lte_buf[i] = lte_c * (y_new[i] - yp);
                                }
                            }
                            bool wok = true;
                            lte_wrms = compute_wrms_ld(
                                lte_buf.data(), y_nm1.data(), y_new.data(), dim,
                                config.rtol, config.atol, nullptr, wok);
                            if (wok && std::isfinite(lte_wrms) && lte_wrms <= 1.0) {
                                accept_step = true;
                            }
                        }
                    }
                    result.component_ns.residual_verify_ns += elapsed_ns(tv0);
                }

                // Commit or rollback EESS strictly matching solver acceptance.
                if (eess_staged && ch.vec_active && ch.loader.vector_api() != nullptr) {
                    const auto te0 = SteadyClock::now();
                    mosaic_eess_schedule_summary csum{};
                    if (ch.loader.vector_api()->eess_commit_or_rollback(
                            ch.vec_ws, accept_step ? 1 : 0, accept_step ? lte_wrms : 2.0, 1.0,
                            accept_step ? y_new.data() : nullptr, 1, &csum, &result.counters) ==
                        MOSAIC_OK) {
                        if (accept_step) result.module_stats.eess_commits += 1u;
                        else result.module_stats.eess_rollbacks += 1u;
                    } else {
                        result.counters.fallbacks += 1u;
                    }
                    result.component_ns.eess_ns += elapsed_ns(te0);
                }

                if (accept_step) {
                    const double t_prev = t;
                    const double t_next = std::min(t_end, t + h);
                    if (audit_writer.is_open()) {
                        audit_writer.write_jfnk(
                            dim, use_bdf2 ? 2 : 1, t_prev, t_next, h,
                            use_bdf2 ? h_nm1 : 0.0, use_bdf2,
                            config.rtol, config.atol, lte_wrms, newton_tol,
                            y_nm1.data(), y_nm2.data(), y_new.data(),
                            f_nm1.data(), f_verify_scratch.data(), lte_buf.data(),
                            (flag_h ? 1 : 0));
                    }
                    // Cubic Hermite dense output (O(h^4), zero output-grid clipping shocks).
                    while (next_idx < config.n_outputs && result.t_grid[next_idx] <= t_next + 1.0e-15 * std::max(1.0, t_end)) {
                        const double t_obs = result.t_grid[next_idx];
                        const double s = std::clamp((t_obs - t_prev) / h, 0.0, 1.0);
                        const double s2 = s * s;
                        const double s3 = s2 * s;
                        const double h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
                        const double h10 = s3 - 2.0 * s2 + s;
                        const double h01 = -2.0 * s3 + 3.0 * s2;
                        const double h11 = s3 - s2;
                        double *dst = result.trajectory.data() + next_idx * dim;
                        for (std::size_t i = 0; i < dim; ++i) {
                            dst[i] = h00 * y_nm1[i] + h10 * h * f_nm1[i] +
                                     h01 * y_new[i] + h11 * h * f_verify_scratch[i];
                        }
                        ++next_idx;
                    }

                    for (std::size_t i = 0; i < dim; ++i) prev_delta[i] = y_new[i] - y_nm1[i];
                    have_prev_delta = true;
                    y_nm2.swap(y_nm1);
                    std::memcpy(y_nm1.data(), y_new.data(), dim * sizeof(double));
                    std::memcpy(f_nm1.data(), f_verify_scratch.data(), dim * sizeof(double));
                    h_nm1 = h;
                    has_bdf2_hist = true;
                    t = t_next;
                    result.counters.accepted_steps += 1u;
                    accepted_count += 1u;
                    have_rescued_this_step = false;
                    if (use_bdf2) result.module_stats.bdf2_steps += 1u;
                    else result.module_stats.bdf1_steps += 1u;

                    const double order_exp = use_bdf2 ? (1.0 / 3.0) : 0.5;
                    double factor = active_max_growth;
                    if (lte_wrms > 0.0) {
                        factor = std::clamp(0.9 * std::pow(lte_wrms, -order_exp), 0.2, active_max_growth);
                    }
                    if (prev_rejected) factor = std::min(factor, 1.0);
                    proposed_h = h * factor;
                    prev_rejected = false;
                } else {
                    result.counters.rejected_steps += 1u;
                    if ((jst.stagnated != 0 || step_st != MOSAIC_OK) &&
                        (flag_e || flag_t || flag_h) && !have_rescued_this_step) {
                        // Retry at same step size with E/T/H rescue forced.
                        force_rescue_next = true;
                        proposed_h = h;
                    } else {
                        const double order_exp = use_bdf2 ? (1.0 / 3.0) : 0.5;
                        const double factor =
                            (std::isfinite(lte_wrms) && lte_wrms > 0.0)
                                ? std::clamp(0.9 * std::pow(lte_wrms, -order_exp), 0.2, 0.5)
                                : 0.5;
                        proposed_h = h * factor;
                        have_rescued_this_step = false;
                    }
                    prev_rejected = true;
                }
            }

            audit_writer.close();
            if (audit_writer.has_io_error()) {
                result.success = false;
                result.status = MOSAIC_NUMERICAL_FAILURE;
                result.error_message = "audit_ledger write failed";
            } else if (next_idx == config.n_outputs && result.status == MOSAIC_OK) {
                result.success = true;
            }
        } else if (is_bruss) {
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
            if (!config.audit_ledger_path.empty()) {
                result.status = MOSAIC_UNSUPPORTED_CAPABILITY;
                result.error_message = "audit_ledger_path is only supported in closed-loop JFNK mode";
                return result;
            }
            std::uint64_t last_probe_step = 0u;
            StepFingerprintChain bruss_fp_chain;
            if (config.emit_step_fingerprint) bruss_fp_chain.reset();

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
                        if (config.emit_step_fingerprint) {
                            (void)bruss_fp_chain.update(accepted_count - 1u, t, t + h, dim, y.data());
                        }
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
                        if (config.emit_step_fingerprint) {
                            (void)bruss_fp_chain.update(accepted_count - 1u, t, next_obs, dim, y.data());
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
                if (config.emit_step_fingerprint && bruss_fp_chain.is_valid()) {
                    result.step_fingerprint = bruss_fp_chain.hex_string();
                    result.fp_steps = bruss_fp_chain.step_count();
                }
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
            StepFingerprintAuditBridge erk_fp_bridge{};
            if (config.emit_step_fingerprint) {
                erk_fp_bridge.reset(true);
                cfg.audit_cb = &StepFingerprintAuditBridge::callback;
                cfg.audit_ctx = &erk_fp_bridge;
            }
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
                    if (config.emit_step_fingerprint && erk_fp_bridge.chain.is_valid()) {
                        result.step_fingerprint = erk_fp_bridge.chain.hex_string();
                        result.fp_steps = erk_fp_bridge.chain.step_count();
                    }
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
