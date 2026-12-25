#include "mosaic_ode/pde_cuda_kernels.hpp"
#include "mosaic_ode/poly_backbone.hpp"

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

uint64_t ordered_double_bits(double x) {
    uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (u & (1ULL << 63)) ? (0x8000000000000000ULL - u)
                              : (u + 0x8000000000000000ULL);
}

uint64_t ulp_distance(double a, double b) {
    if (a == b) return 0;
    if (!std::isfinite(a) || !std::isfinite(b)) return std::numeric_limits<uint64_t>::max();
    const uint64_t ua = ordered_double_bits(a);
    const uint64_t ub = ordered_double_bits(b);
    return (ua > ub) ? (ua - ub) : (ub - ua);
}

struct BrusselatorCtx {
    std::size_t N{32};
    double alpha{0.02};
    double A{1.0};
    double B{3.0};
};

void brusselator_rhs_cpu(
    const BrusselatorCtx &c, const double *y, double *out) {
    const std::size_t N = c.N;
    const double dx = 1.0 / static_cast<double>(N + 1);
    const double coeff = c.alpha / (dx * dx);
    for (std::size_t i = 0; i < N; ++i) {
        const double u = y[2 * i];
        const double v = y[2 * i + 1];
        const double ul = (i == 0) ? 1.0 : y[2 * (i - 1)];
        const double ur = (i + 1 == N) ? 1.0 : y[2 * (i + 1)];
        const double vl = (i == 0) ? 3.0 : y[2 * (i - 1) + 1];
        const double vr = (i + 1 == N) ? 3.0 : y[2 * (i + 1) + 1];
        out[2 * i] = c.A + u * u * v - (c.B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
        out[2 * i + 1] = c.B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
    }
}

mosaic_status brusselator_rhs_cb(void *raw, double, const double *y, std::size_t, double *out) {
    brusselator_rhs_cpu(*static_cast<const BrusselatorCtx *>(raw), y, out);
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

std::vector<double> make_brusselator_ic(std::size_t n) {
    const std::size_t m = n / 2;
    std::vector<double> y(n);
    for (std::size_t i = 0; i < m; ++i) {
        const double x = static_cast<double>(i + 1) / static_cast<double>(m + 1);
        y[2 * i] = 1.0 + std::sin(2.0 * kPi * x);
        y[2 * i + 1] = 3.0;
    }
    return y;
}

std::vector<double> make_gray_scott_ic(int side) {
    const std::size_t n = static_cast<std::size_t>(2 * side * side);
    std::vector<double> y(n);
    for (int j = 0; j < side; ++j) {
        const double yy = static_cast<double>(j + 1) / static_cast<double>(side + 1) - 0.5;
        for (int i = 0; i < side; ++i) {
            const double xx = static_cast<double>(i + 1) / static_cast<double>(side + 1) - 0.5;
            const bool inside = (xx * xx + yy * yy) < (0.15 * 0.15);
            const std::size_t k = static_cast<std::size_t>(2 * (j * side + i));
            y[k] = inside ? 0.5 : 1.0;
            y[k + 1] = inside ? 0.25 : 0.0;
        }
    }
    return y;
}

std::vector<double> make_allen_cahn_ic(int side) {
    const std::size_t n = static_cast<std::size_t>(side * side);
    std::vector<double> y(n);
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

void gray_scott_rhs_cpu(int side, const double *y, double *f) {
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
            const double lap_u = pt(i + 1, j, 0) + pt(i - 1, j, 0) +
                                 pt(i, j - 1, 0) + pt(i, j + 1, 0) - 4.0 * u;
            const double lap_v = pt(i + 1, j, 1) + pt(i - 1, j, 1) +
                                 pt(i, j - 1, 1) + pt(i, j + 1, 1) - 4.0 * v;
            f[k] = 2.0e-5 * h2 * lap_u - u * v * v + 0.03 * (1.0 - u);
            f[k + 1] = 1.0e-5 * h2 * lap_v + u * v * v - 0.092 * v;
        }
    }
}

void allen_cahn_rhs_cpu(int side, const double *y, double *f) {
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
            const double lap = pt(i + 1, j) + pt(i - 1, j) + pt(i, j - 1) + pt(i, j + 1) - 4.0 * u;
            f[k] = D * lap + u - u * u * u;
        }
    }
}

double cpu_wrms_ref(
    std::size_t n,
    const double *y,
    const double *y_new,
    const double *err,
    double rtol,
    const double *atol_vec,
    double atol_scalar) {
    long double sq_sum = 0.0L;
    for (std::size_t k = 0; k < n; ++k) {
        const double atol_k = atol_vec ? atol_vec[k] : atol_scalar;
        const double scale = atol_k + rtol * std::max(std::abs(y[k]), std::abs(y_new[k]));
        if (scale == 0.0) {
            if (err[k] != 0.0) return std::numeric_limits<double>::infinity();
        } else {
            const long double ratio = static_cast<long double>(err[k]) / static_cast<long double>(scale);
            sq_sum += ratio * ratio;
        }
    }
    return static_cast<double>(std::sqrt(sq_sum / static_cast<long double>(n)));
}

// Independent CPU banded LU solver for sequential BDF1 Brusselator reference.
void cpu_solve_brusselator_banded_lu(
    std::size_t n,
    const BrusselatorCtx &c,
    const double *y,
    double h,
    double *rhs_inout) {
    const std::size_t l = 2, u_bw = 2;
    const std::size_t jw = l + u_bw + 1;
    const std::size_t width = 2 * l + u_bw + 1;
    std::vector<double> jac(n * jw, 0.0);
    brusselator_jac_banded_cb(const_cast<BrusselatorCtx *>(&c), 0.0, y, n, l, u_bw, jac.data());
    std::vector<double> lu(n * width, 0.0);
    std::vector<std::size_t> piv(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t d = 0; d < jw; ++d) lu[i * width + d] = -h * jac[i * jw + d];
        lu[i * width + l] += 1.0;
        piv[i] = i;
    }
    auto at = [&](std::size_t r, std::size_t col) -> double & {
        return lu[r * width + (col + l - r)];
    };
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t last_row = std::min(n - 1, k + l);
        std::size_t p = k;
        double best = std::abs(at(k, k));
        for (std::size_t i = k + 1; i <= last_row; ++i) {
            const double v = std::abs(at(i, k));
            if (v > best) { best = v; p = i; }
        }
        CHECK(best > 0.0 && std::isfinite(best));
        piv[k] = p;
        const std::size_t last_col = std::min(n - 1, k + u_bw + l);
        if (p != k) {
            for (std::size_t j = k; j <= last_col; ++j) std::swap(at(k, j), at(p, j));
        }
        const double diag = at(k, k);
        for (std::size_t i = k + 1; i <= last_row; ++i) {
            const double mult = at(i, k) / diag;
            at(i, k) = mult;
            for (std::size_t j = k + 1; j <= last_col; ++j) at(i, j) -= mult * at(k, j);
        }
    }
    for (std::size_t k = 0; k < n; ++k) {
        if (piv[k] != k) std::swap(rhs_inout[k], rhs_inout[piv[k]]);
        const std::size_t last_row = std::min(n - 1, k + l);
        const double xk = rhs_inout[k];
        for (std::size_t i = k + 1; i <= last_row; ++i) rhs_inout[i] -= at(i, k) * xk;
    }
    for (std::size_t i = n; i-- > 0;) {
        const std::size_t last_col = std::min(n - 1, i + u_bw + l);
        double s = rhs_inout[i];
        for (std::size_t j = i + 1; j <= last_col; ++j) s -= at(i, j) * rhs_inout[j];
        rhs_inout[i] = s / at(i, i);
    }
}

std::vector<double> cpu_bdf1_seq_brusselator(
    std::size_t n, int width, const std::vector<double> &y0, double h, double tol) {
    BrusselatorCtx c{n / 2, 0.02, 1.0, 3.0};
    std::vector<double> out(static_cast<std::size_t>(width) * n);
    std::vector<double> prev = y0;
    std::vector<double> f(n), r(n);
    for (int k = 0; k < width; ++k) {
        std::vector<double> z = prev;
        bool ok = false;
        for (int it = 0; it < 50; ++it) {
            brusselator_rhs_cpu(c, z.data(), f.data());
            double maxr = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                r[i] = z[i] - prev[i] - h * f[i];
                maxr = std::max(maxr, std::abs(r[i]));
            }
            if (maxr <= tol) { ok = true; break; }
            cpu_solve_brusselator_banded_lu(n, c, z.data(), h, r.data());
            for (std::size_t i = 0; i < n; ++i) z[i] -= r[i];
        }
        CHECK(ok);
        std::copy(z.begin(), z.end(), out.begin() + static_cast<std::ptrdiff_t>(k * n));
        prev = z;
    }
    return out;
}

std::vector<double> cpu_bdf1_seq_gray_scott(
    int side, int width, const std::vector<double> &y0, double h, double tol) {
    const std::size_t n = static_cast<std::size_t>(2 * side * side);
    const double h2 = static_cast<double>((side + 1) * (side + 1));
    std::vector<double> out(static_cast<std::size_t>(width) * n);
    std::vector<double> prev = y0;
    std::vector<double> f(n);
    for (int k = 0; k < width; ++k) {
        std::vector<double> z = prev;
        bool ok = false;
        for (int it = 0; it < 200; ++it) {
            gray_scott_rhs_cpu(side, z.data(), f.data());
            double maxr = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                maxr = std::max(maxr, std::abs(z[i] - prev[i] - h * f[i]));
            }
            if (maxr <= tol) { ok = true; break; }
            for (int color = 0; color < 2; ++color) {
                for (int j = 0; j < side; ++j) {
                    for (int i = 0; i < side; ++i) {
                        if (((i + j) & 1) != color) continue;
                        const int idx = 2 * (j * side + i);
                        auto pt = [&](int x, int yv, int pos) {
                            x = std::clamp(x, 0, side - 1);
                            yv = std::clamp(yv, 0, side - 1);
                            return z[2 * (yv * side + x) + pos];
                        };
                        const double u = z[idx];
                        const double v = z[idx + 1];
                        const double deg = static_cast<double>(
                            (i > 0) + (i + 1 < side) + (j > 0) + (j + 1 < side));
                        const double lap_u = pt(i + 1, j, 0) + pt(i - 1, j, 0) +
                                             pt(i, j - 1, 0) + pt(i, j + 1, 0) - 4.0 * u;
                        const double lap_v = pt(i + 1, j, 1) + pt(i - 1, j, 1) +
                                             pt(i, j - 1, 1) + pt(i, j + 1, 1) - 4.0 * v;
                        const double fu = 2.0e-5 * h2 * lap_u - u * v * v + 0.03 * (1.0 - u);
                        const double fv = 1.0e-5 * h2 * lap_v + u * v * v - 0.092 * v;
                        const double r0 = u - prev[idx] - h * fu;
                        const double r1 = v - prev[idx + 1] - h * fv;
                        const double m00 = 1.0 - h * (-2.0e-5 * h2 * deg - v * v - 0.03);
                        const double m01 = -h * (-2.0 * u * v);
                        const double m10 = -h * (v * v);
                        const double m11 = 1.0 - h * (-1.0e-5 * h2 * deg + 2.0 * u * v - 0.092);
                        const double det = m00 * m11 - m01 * m10;
                        z[idx] -= (m11 * r0 - m01 * r1) / det;
                        z[idx + 1] -= (-m10 * r0 + m00 * r1) / det;
                    }
                }
            }
        }
        CHECK(ok);
        std::copy(z.begin(), z.end(), out.begin() + static_cast<std::ptrdiff_t>(k * n));
        prev = z;
    }
    return out;
}

std::vector<double> cpu_bdf1_seq_allen_cahn(
    int side, int width, const std::vector<double> &y0, double h, double tol) {
    const std::size_t n = static_cast<std::size_t>(side * side);
    const double D = 0.0025 * static_cast<double>(side * side) * 0.25;
    std::vector<double> out(static_cast<std::size_t>(width) * n);
    std::vector<double> prev = y0;
    std::vector<double> f(n), z_next(n);
    for (int k = 0; k < width; ++k) {
        std::vector<double> z = prev;
        bool ok = false;
        for (int it = 0; it < 300; ++it) {
            allen_cahn_rhs_cpu(side, z.data(), f.data());
            double maxr = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                maxr = std::max(maxr, std::abs(z[i] - prev[i] - h * f[i]));
            }
            if (maxr <= tol) { ok = true; break; }
            if ((side & 1) == 0) {
                for (int color = 0; color < 2; ++color) {
                    for (int j = 0; j < side; ++j) {
                        for (int i = 0; i < side; ++i) {
                            if (((i + j) & 1) != color) continue;
                            const int idx = j * side + i;
                            auto pt = [&](int x, int yv) {
                                x = (x + side) % side;
                                yv = (yv + side) % side;
                                return z[yv * side + x];
                            };
                            const double u = z[idx];
                            const double lap = pt(i + 1, j) + pt(i - 1, j) +
                                               pt(i, j - 1) + pt(i, j + 1) - 4.0 * u;
                            const double fu = D * lap + u - u * u * u;
                            const double r = u - prev[idx] - h * fu;
                            const double denom = 1.0 - h * (1.0 - 3.0 * u * u - 4.0 * D);
                            z[idx] -= r / denom;
                        }
                    }
                }
            } else {
                for (int j = 0; j < side; ++j) {
                    for (int i = 0; i < side; ++i) {
                        const int idx = j * side + i;
                        auto pt = [&](int x, int yv) {
                            x = (x + side) % side;
                            yv = (yv + side) % side;
                            return z[yv * side + x];
                        };
                        const double u = z[idx];
                        const double lap = pt(i + 1, j) + pt(i - 1, j) +
                                           pt(i, j - 1) + pt(i, j + 1) - 4.0 * u;
                        const double fu = D * lap + u - u * u * u;
                        const double r = u - prev[idx] - h * fu;
                        const double denom = 1.0 - h * (1.0 - 3.0 * u * u - 4.0 * D);
                        z_next[idx] = u - r / denom;
                    }
                }
                z.swap(z_next);
            }
        }
        CHECK(ok);
        std::copy(z.begin(), z.end(), out.begin() + static_cast<std::ptrdiff_t>(k * n));
        prev = z;
    }
    return out;
}

double max_window_residual_cpu(
    const mosaic_pde_window_config &cfg,
    const std::vector<double> &y0,
    const std::vector<double> &z) {
    const std::size_t n = static_cast<std::size_t>(cfg.dim);
    std::vector<double> f(n);
    const double *prev = y0.data();
    double max_res = 0.0;
    BrusselatorCtx b{n / 2, 0.02, 1.0, 3.0};
    for (int k = 0; k < cfg.width; ++k) {
        const double *zk = z.data() + static_cast<std::size_t>(k) * n;
        if (cfg.model_id == MOSAIC_PDE_MODEL_BRUSSELATOR_1D) {
            brusselator_rhs_cpu(b, zk, f.data());
        } else if (cfg.model_id == MOSAIC_PDE_MODEL_GRAY_SCOTT_2D) {
            gray_scott_rhs_cpu(cfg.side, zk, f.data());
        } else {
            allen_cahn_rhs_cpu(cfg.side, zk, f.data());
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double rk = zk[i] - prev[i] - cfg.h * f[i];
            if (!std::isfinite(rk)) return std::numeric_limits<double>::infinity();
            max_res = std::max(max_res, std::abs(rk));
        }
        prev = zk;
    }
    return max_res;
}

double cpu_rodas5p_step_ref(
    std::size_t n,
    const mosaic_brusselator_params &p,
    const std::vector<double> &y0,
    double h,
    double rtol,
    double atol,
    std::vector<double> &y_out,
    double *wrms_out = nullptr,
    const double *atol_vec = nullptr,
    double *bwd0_out = nullptr) {
    BrusselatorCtx c{n / 2, p.alpha, p.A, p.B};
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = n;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1;
    sys.has_banded_structure = 1;
    sys.lower_bandwidth = 2;
    sys.upper_bandwidth = 2;
    sys.rhs = brusselator_rhs_cb;
    sys.jacobian_banded = brusselator_jac_banded_cb;

    AdaptiveStepConfig cfg{};
    cfg.rtol = rtol;
    cfg.atol = atol;
    cfg.max_attempts = 1000;

    Rodas5pWorkspace ws;
    CHECK(ws.configure(Rodas5pBackend::Banded, sys, &c, MOSAIC_DERIV_PROVIDED_ONLY,
                       y0.data(), 0.0, std::max(1.0, 2.0 * h), cfg, atol_vec) == MOSAIC_OK);
    CHECK(ws.step_fixed(h) == MOSAIC_OK);
    y_out.assign(ws.current_state(), ws.current_state() + n);

    double bwd0 = ws.last_backward_error();
    if (wrms_out != nullptr || bwd0_out != nullptr) {
        // Compute independent CPU 8-stage RODAS5P stage-0 backward error and u_7 WRMS parity.
        const auto &tab = frozen_rodas5p_tableau();
        const double inv_h_gamma = 1.0 / (h * tab.gamma);
        const std::size_t l = 2, u_bw = 2;
        const std::size_t jw = l + u_bw + 1;
        const std::size_t width = 2 * l + u_bw + 1;
        std::vector<double> jac(n * jw, 0.0), lu(n * width, 0.0), f0(n);
        std::vector<std::size_t> piv(n, 0);
        brusselator_rhs_cpu(c, y0.data(), f0.data());
        brusselator_jac_banded_cb(&c, 0.0, y0.data(), n, l, u_bw, jac.data());
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t d = 0; d < jw; ++d) lu[i * width + d] = -jac[i * jw + d];
            lu[i * width + l] += inv_h_gamma;
            piv[i] = i;
        }
        auto at = [&](std::size_t r, std::size_t col) -> double & {
            return lu[r * width + (col + l - r)];
        };
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t last_row = std::min(n - 1, k + l);
            std::size_t pp = k;
            double best = std::abs(at(k, k));
            for (std::size_t i = k + 1; i <= last_row; ++i) {
                const double v = std::abs(at(i, k));
                if (v > best) { best = v; pp = i; }
            }
            CHECK(best > 0.0);
            piv[k] = pp;
            const std::size_t last_col = std::min(n - 1, k + u_bw + l);
            if (pp != k) {
                for (std::size_t j = k; j <= last_col; ++j) std::swap(at(k, j), at(pp, j));
            }
            const double diag = at(k, k);
            for (std::size_t i = k + 1; i <= last_row; ++i) {
                const double mult = at(i, k) / diag;
                at(i, k) = mult;
                for (std::size_t j = k + 1; j <= last_col; ++j) at(i, j) -= mult * at(k, j);
            }
        }
        std::vector<double> u_stages(8 * n, 0.0), st_y(n), rhs(n);
        for (std::size_t s = 0; s < 8; ++s) {
            if (s == 0) {
                rhs = f0;
            } else {
                st_y = y0;
                for (std::size_t j = 0; j < s; ++j) {
                    const double aij = tab.A[s * 8 + j];
                    if (aij == 0.0) continue;
                    for (std::size_t k = 0; k < n; ++k) st_y[k] += aij * u_stages[j * n + k];
                }
                brusselator_rhs_cpu(c, st_y.data(), rhs.data());
            }
            for (std::size_t j = 0; j < s; ++j) {
                const double c_over_h = tab.C[s * 8 + j] / h;
                if (c_over_h == 0.0) continue;
                for (std::size_t k = 0; k < n; ++k) rhs[k] += c_over_h * u_stages[j * n + k];
            }
            for (std::size_t k = 0; k < n; ++k) {
                if (piv[k] != k) std::swap(rhs[k], rhs[piv[k]]);
                const std::size_t last_row = std::min(n - 1, k + l);
                const double xk = rhs[k];
                for (std::size_t i = k + 1; i <= last_row; ++i) rhs[i] -= at(i, k) * xk;
            }
            for (std::size_t i = n; i-- > 0;) {
                const std::size_t last_col = std::min(n - 1, i + u_bw + l);
                double sum = rhs[i];
                for (std::size_t j = i + 1; j <= last_col; ++j) sum -= at(i, j) * rhs[j];
                rhs[i] = sum / at(i, i);
            }
            std::copy(rhs.begin(), rhs.end(), u_stages.begin() + static_cast<std::ptrdiff_t>(s * n));
        }
        double res_inf = 0.0, w_inf = 0.0, u_inf = 0.0, f_inf = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t j_lo = (i > l) ? (i - l) : 0u;
            const std::size_t j_hi = std::min(n - 1u, i + u_bw);
            double wxi = 0.0, row_sum = 0.0;
            for (std::size_t j = j_lo; j <= j_hi; ++j) {
                const double wij = (i == j ? inv_h_gamma : 0.0) - jac[i * jw + (j + l - i)];
                wxi += wij * u_stages[j];
                row_sum += std::abs(wij);
            }
            res_inf = std::max(res_inf, std::abs(wxi - f0[i]));
            w_inf = std::max(w_inf, row_sum);
            u_inf = std::max(u_inf, std::abs(u_stages[i]));
            f_inf = std::max(f_inf, std::abs(f0[i]));
        }
        bwd0 = (w_inf * u_inf + f_inf > 0.0) ? (res_inf / (w_inf * u_inf + f_inf)) : 0.0;
        if (bwd0_out != nullptr) *bwd0_out = bwd0;
        if (wrms_out != nullptr) {
            *wrms_out = cpu_wrms_ref(n, y0.data(), y_out.data(), u_stages.data() + 7 * n,
                                     rtol, atol_vec, atol);
        }
    }
    return bwd0;
}

}  // namespace

int main(int argc, char **argv) try {
    const char *lib_path = (argc > 1) ? argv[1] : std::getenv("MOSAIC_CUDA_FAST_LIB");
    CHECK(lib_path != nullptr && lib_path[0] != '\0');

    void *raw = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (raw == nullptr) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    void *sym = dlsym(raw, "mosaic_get_fast_cuda_pde_api_v1");
    CHECK(sym != nullptr);
    mosaic_get_fast_cuda_pde_api_v1_fn get_api = nullptr;
    std::memcpy(&get_api, &sym, sizeof(get_api));

    // 0. Caller-header ABI validation negative tests.
    {
        CHECK(get_api(nullptr) == MOSAIC_INVALID_ARGUMENT);
        mosaic_fast_cuda_pde_api_v1 bad{};
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
        bad.abi_version = 99u;
        bad.struct_size = static_cast<uint32_t>(sizeof(bad));
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
        bad.abi_version = MOSAIC_FAST_CUDA_PDE_ABI_VERSION;
        bad.struct_size = 8u;
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
    }

    mosaic_fast_cuda_pde_api_v1 api{};
    api.abi_version = MOSAIC_FAST_CUDA_PDE_ABI_VERSION;
    api.struct_size = static_cast<uint32_t>(sizeof(api));
    CHECK(get_api(&api) == MOSAIC_OK);
    CHECK(api.library_abi_version() == MOSAIC_FAST_CUDA_PDE_ABI_VERSION);

    mosaic_work_counters create_work{};
    void *ws = nullptr;
    CHECK(api.workspace_create(MOSAIC_PDE_MAX_DIM, &create_work, &ws) == MOSAIC_OK);
    CHECK(ws != nullptr);
    CHECK(create_work.cuda_sync_ns > 0);
    const uint64_t fp0 = api.workspace_arena_fingerprint(ws);
    CHECK(fp0 != 0);
    CHECK(api.workspace_is_pointer_stable(ws) == 1);
    std::printf("[init] create_sync_ns=%llu arena_fp=0x%llx cupti=not_linked_pointer_stability_active\n",
                static_cast<unsigned long long>(create_work.cuda_sync_ns),
                static_cast<unsigned long long>(fp0));

    const mosaic_brusselator_params bparams{0.02, 1.0, 3.0};

    // 1. Brusselator RHS parity <= 4 ULP across n = 2, 258, 512, 514, 2048, 4096.
    for (std::size_t n : {std::size_t{2}, std::size_t{258}, std::size_t{512},
                          std::size_t{514}, std::size_t{2048}, std::size_t{4096}}) {
        const auto y = make_brusselator_ic(n);
        std::vector<double> f_gpu(n, 0.0), f_cpu(n, 0.0);
        BrusselatorCtx ctx{n / 2, bparams.alpha, bparams.A, bparams.B};
        brusselator_rhs_cpu(ctx, y.data(), f_cpu.data());
        mosaic_work_counters w{};
        CHECK(api.brusselator_rhs_host(ws, n, y.data(), &bparams, f_gpu.data(), &w) == MOSAIC_OK);
        CHECK(w.cuda_h2d_bytes == n * sizeof(double));
        CHECK(w.cuda_d2h_bytes == n * sizeof(double));
        CHECK(w.cuda_kernel_launches >= 1);
        uint64_t max_ulp = 0;
        for (std::size_t i = 0; i < n; ++i) {
            max_ulp = std::max(max_ulp, ulp_distance(f_gpu[i], f_cpu[i]));
        }
        std::printf("[rhs_parity] n=%zu max_ulp=%llu launches=%llu\n",
                    n, static_cast<unsigned long long>(max_ulp),
                    static_cast<unsigned long long>(w.cuda_kernel_launches));
        CHECK(max_ulp <= 4);
    }

    // 2. WRMS exact <= 4 ULP parity on identical (y, y_new, err) inputs (including huge dynamic range).
    {
        for (std::size_t n : {std::size_t{512}, std::size_t{514}, std::size_t{2048}, std::size_t{4096}}) {
            std::vector<double> y(n), yn(n), err(n), atol_vec(n);
            for (std::size_t i = 0; i < n; ++i) {
                y[i] = 1.0 + 0.5 * std::sin(0.1 * static_cast<double>(i));
                yn[i] = y[i] + 1.0e-4 * std::cos(0.3 * static_cast<double>(i));
                err[i] = (i % 97 == 0) ? 1.0e-4 : 1.0e-12 * (1.0 + static_cast<double>(i % 13));
                atol_vec[i] = (i % 2 == 0) ? 1.0e-10 : 1.0e-12;
            }
            double wrms_gpu = 0.0;
            mosaic_work_counters w{};
            CHECK(api.rodas5p_wrms_host(ws, n, y.data(), yn.data(), err.data(),
                                        1.0e-8, atol_vec.data(), 1.0e-10, &wrms_gpu, &w) == MOSAIC_OK);
            const double wrms_cpu = cpu_wrms_ref(n, y.data(), yn.data(), err.data(),
                                                 1.0e-8, atol_vec.data(), 1.0e-10);
            const uint64_t ulp = ulp_distance(wrms_gpu, wrms_cpu);
            std::printf("[wrms_parity] n=%zu gpu=%.17g cpu=%.17g ulp=%llu\n",
                        n, wrms_gpu, wrms_cpu, static_cast<unsigned long long>(ulp));
            CHECK(ulp <= 4);
        }
        // Extreme max-scaled WRMS cases (F5): 1e160, 1e-160, and scale==0 with err!=0 -> +Inf.
        {
            const std::size_t n = 512;
            std::vector<double> y(n, 0.0), yn(n, 0.0), err_hi(n, 1.0e160), err_lo(n, 1.0e-160);
            double w_hi = 0.0, w_lo = 0.0, w_inf = 0.0;
            mosaic_work_counters w{};
            CHECK(api.rodas5p_wrms_host(ws, n, y.data(), yn.data(), err_hi.data(),
                                        0.0, nullptr, 1.0, &w_hi, &w) == MOSAIC_OK);
            const double cpu_hi = cpu_wrms_ref(n, y.data(), yn.data(), err_hi.data(),
                                               0.0, nullptr, 1.0);
            CHECK(std::isfinite(w_hi) && ulp_distance(w_hi, cpu_hi) <= 4);
            CHECK(api.rodas5p_wrms_host(ws, n, y.data(), yn.data(), err_lo.data(),
                                        0.0, nullptr, 1.0, &w_lo, &w) == MOSAIC_OK);
            const double cpu_lo = cpu_wrms_ref(n, y.data(), yn.data(), err_lo.data(),
                                               0.0, nullptr, 1.0);
            CHECK(w_lo > 0.0 && std::isfinite(w_lo) && ulp_distance(w_lo, cpu_lo) <= 4);
            std::vector<double> err_one(n, 0.0);
            err_one[3] = 1.0;
            CHECK(api.rodas5p_wrms_host(ws, n, y.data(), yn.data(), err_one.data(),
                                        0.0, nullptr, 0.0, &w_inf, &w) == MOSAIC_OK);
            CHECK(std::isinf(w_inf) && w_inf > 0.0);
            std::printf("[wrms_extreme] hi_ulp=%llu lo_ulp=%llu zero_scale_inf=%d\n",
                        static_cast<unsigned long long>(ulp_distance(w_hi, cpu_hi)),
                        static_cast<unsigned long long>(ulp_distance(w_lo, cpu_lo)),
                        std::isinf(w_inf) ? 1 : 0);
        }
    }

    // 3. Full 8-stage RODAS5P PCR step parity for n = 2, 258, 512, 514, 2048, 4096, 16384.
    for (std::size_t n : {std::size_t{2}, std::size_t{258}, std::size_t{512},
                          std::size_t{514}, std::size_t{2048}, std::size_t{4096},
                          std::size_t{16384}}) {
        const auto y0 = make_brusselator_ic(n);
        const double h = 1.0e-3;
        const double rtol = 1.0e-8;
        const double atol = 1.0e-10;
        std::vector<double> y_cpu(n), y_gpu(n);
        double wrms_cpu = 0.0;
        double cpu_bwd = 0.0;
        (void)cpu_rodas5p_step_ref(n, bparams, y0, h, rtol, atol, y_cpu, &wrms_cpu, nullptr, &cpu_bwd);

        mosaic_pde_step_stats stats{};
        stats.max_residual = 999.0;  // Sentinel to prove kernel writes all PdeStepStats fields (F1).
        stats.window_iters = 777;
        mosaic_work_counters w{};
        CHECK(api.rodas5p_brusselator_pcr_step_host(
                  ws, n, y0.data(), h, rtol, nullptr, atol, &bparams,
                  y_gpu.data(), &stats, &w) == MOSAIC_OK);
        CHECK(stats.status == MOSAIC_OK);
        CHECK(stats.pcr_fallback == 0);
        CHECK(stats.max_residual == 0.0);
        CHECK(stats.window_iters == 0);
        CHECK(w.fallbacks == 0);
        CHECK(w.cuda_kernel_launches > 0);
        CHECK(w.cuda_h2d_bytes >= n * sizeof(double));
        CHECK(w.cuda_d2h_bytes >= n * sizeof(double));

        double max_diff = 0.0;
        uint64_t max_ulp = 0;
        for (std::size_t i = 0; i < n; ++i) {
            max_diff = std::max(max_diff, std::abs(y_gpu[i] - y_cpu[i]));
            max_ulp = std::max(max_ulp, ulp_distance(y_gpu[i], y_cpu[i]));
        }
        const double wrms_diff = std::abs(stats.wrms_error - wrms_cpu);
        const double wrms_rel = wrms_diff / std::max(1.0e-30, std::abs(wrms_cpu));
        std::printf("[rodas5p_pcr] n=%zu gpu_bwd=%.3e cpu_bwd=%.3e max_diff=%.3e max_ulp=%llu wrms=%.6e wrms_diff=%.3e wrms_rel=%.3e launches=%llu sync_ns=%llu\n",
                    n, stats.linear_backward_error, cpu_bwd, max_diff,
                    static_cast<unsigned long long>(max_ulp), stats.wrms_error, wrms_diff, wrms_rel,
                    static_cast<unsigned long long>(w.cuda_kernel_launches),
                    static_cast<unsigned long long>(w.cuda_sync_ns));
        CHECK(std::isfinite(stats.linear_backward_error) && stats.linear_backward_error <= 1.0e-13);
        CHECK(std::isfinite(cpu_bwd) && cpu_bwd <= 1.0e-13);
        CHECK(max_diff <= 1.0e-11);
        CHECK(std::isfinite(stats.wrms_error) && stats.wrms_error >= 0.0);
        // End-to-end WRMS compares PCR vs banded-LU stages after division by atol+rtol*|y|~1e-8
        // and C[7,j]/h~1e5 amplification of ~1e-16 elimination rounding; verify < 1e-6 rel / < 1e-9 abs
        // (identical-input WRMS kernel parity is verified above at <= 4 ULP).
        CHECK(wrms_diff < 1.0e-9 && wrms_rel < 1.0e-6);
    }

    // 3b. Vector atol_vec != nullptr path on RODAS5P PCR (F4).
    for (std::size_t n : {std::size_t{512}, std::size_t{514}}) {
        const auto y0 = make_brusselator_ic(n);
        std::vector<double> atol_vec(n), y_cpu(n), y_gpu(n);
        for (std::size_t i = 0; i < n; ++i) atol_vec[i] = (i % 2 == 0) ? 1.0e-10 : 1.0e-12;
        double wrms_cpu = 0.0, cpu_bwd = 0.0;
        (void)cpu_rodas5p_step_ref(n, bparams, y0, 1.0e-3, 1.0e-8, 0.0, y_cpu, &wrms_cpu,
                                   atol_vec.data(), &cpu_bwd);
        mosaic_pde_step_stats stats{};
        mosaic_work_counters w{};
        CHECK(api.rodas5p_brusselator_pcr_step_host(
                  ws, n, y0.data(), 1.0e-3, 1.0e-8, atol_vec.data(), 0.0, &bparams,
                  y_gpu.data(), &stats, &w) == MOSAIC_OK);
        CHECK(stats.pcr_fallback == 0 && stats.max_residual == 0.0 && stats.window_iters == 0);
        CHECK(stats.linear_backward_error <= 1.0e-13 && cpu_bwd <= 1.0e-13);
        const double wrms_diff = std::abs(stats.wrms_error - wrms_cpu);
        const double wrms_rel = wrms_diff / std::max(1.0e-30, std::abs(wrms_cpu));
        CHECK(wrms_diff < 1.0e-9 && wrms_rel < 1.0e-6);
        std::printf("[rodas5p_atol_vec] n=%zu bwd=%.3e wrms_diff=%.3e wrms_rel=%.3e\n",
                    n, stats.linear_backward_error, wrms_diff, wrms_rel);
    }

    // 4. Multi-step Brusselator trajectory (10 steps at n = 2048) + 100+ warmed pointer stability.
    {
        const std::size_t n = 2048;
        const double h = 1.0e-3;
        std::vector<double> y_gpu = make_brusselator_ic(n);
        std::vector<double> y_cpu = y_gpu;
        std::vector<double> y_next_gpu(n), y_next_cpu(n);
        mosaic_work_counters w_traj{};
        for (int step = 0; step < 10; ++step) {
            mosaic_pde_step_stats stats{};
            CHECK(api.rodas5p_brusselator_pcr_step_host(
                      ws, n, y_gpu.data(), h, 1.0e-8, nullptr, 1.0e-10, &bparams,
                      y_next_gpu.data(), &stats, &w_traj) == MOSAIC_OK);
            CHECK(stats.pcr_fallback == 0);
            CHECK(stats.linear_backward_error <= 1.0e-13);
            (void)cpu_rodas5p_step_ref(n, bparams, y_cpu, h, 1.0e-8, 1.0e-10, y_next_cpu);
            y_gpu.swap(y_next_gpu);
            y_cpu.swap(y_next_cpu);
        }
        double max_traj_diff = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            max_traj_diff = std::max(max_traj_diff, std::abs(y_gpu[i] - y_cpu[i]));
        }
        CHECK(max_traj_diff <= 1.0e-10);
        CHECK(w_traj.cuda_sync_ns > 0);
        CHECK(w_traj.cuda_h2d_bytes > 0);
        CHECK(w_traj.cuda_d2h_bytes > 0);
        CHECK(w_traj.cuda_kernel_launches > 0);
        CHECK(api.workspace_arena_fingerprint(ws) == fp0);
        CHECK(api.workspace_is_pointer_stable(ws) == 1);

        // 100 warmed steps checking zero reallocation (pointer stability).
        for (int iter = 0; iter < 100; ++iter) {
            mosaic_pde_step_stats stats{};
            mosaic_work_counters wi{};
            CHECK(api.rodas5p_brusselator_pcr_step_host(
                      ws, 512, y_cpu.data(), h, 1.0e-8, nullptr, 1.0e-10, &bparams,
                      y_next_gpu.data(), &stats, &wi) == MOSAIC_OK);
            CHECK(api.workspace_arena_fingerprint(ws) == fp0);
            CHECK(api.workspace_is_pointer_stable(ws) == 1);
        }
        std::printf("[traj_10_and_100warm] n=2048 max_diff=%.3e sync_ns=%llu h2d=%llu d2h=%llu launches=%llu fp_stable=1\n",
                    max_traj_diff,
                    static_cast<unsigned long long>(w_traj.cuda_sync_ns),
                    static_cast<unsigned long long>(w_traj.cuda_h2d_bytes),
                    static_cast<unsigned long long>(w_traj.cuda_d2h_bytes),
                    static_cast<unsigned long long>(w_traj.cuda_kernel_launches));
    }

    // 5. Invalid args & singular/ill-conditioned shift fallback guard.
    {
        const std::size_t n = 512;
        const auto y0 = make_brusselator_ic(n);
        std::vector<double> y_out(n, 42.0);
        mosaic_pde_step_stats stats{};
        mosaic_work_counters w{};

        for (double bad_h : {0.0, -1.0e-3, std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()}) {
            CHECK(api.rodas5p_brusselator_pcr_step_host(
                      ws, n, y0.data(), bad_h, 1.0e-8, nullptr, 1.0e-10, &bparams,
                      y_out.data(), &stats, &w) == MOSAIC_INVALID_ARGUMENT);
        }
        // Odd n rejected.
        CHECK(api.rodas5p_brusselator_pcr_step_host(
                  ws, 513, y0.data(), 1.0e-3, 1.0e-8, nullptr, 1.0e-10, &bparams,
                  y_out.data(), &stats, &w) == MOSAIC_INVALID_ARGUMENT);

        // Exact singular 2x2 diagonal block (alpha = 0, u = 1, v = 3, h = 1/gamma, B = 2.0 -> det = 0).
        std::vector<double> y_sing(n);
        for (std::size_t i = 0; i < n / 2; ++i) {
            y_sing[2 * i] = 1.0;
            y_sing[2 * i + 1] = 3.0;
        }
        const double gamma = frozen_rodas5p_tableau().gamma;
        const mosaic_brusselator_params sing_params{0.0, 1.0, 2.0};
        std::fill(y_out.begin(), y_out.end(), 123.0);
        mosaic_work_counters w_sing{};
        const mosaic_status st_sing = api.rodas5p_brusselator_pcr_step_host(
            ws, n, y_sing.data(), 1.0 / gamma, 1.0e-8, nullptr, 1.0e-10, &sing_params,
            y_out.data(), &stats, &w_sing);
        const int exact_fb = stats.pcr_fallback;
        CHECK(exact_fb == 1);
        CHECK(w_sing.fallbacks >= 1);
        CHECK(st_sing == MOSAIC_NUMERICAL_FAILURE || st_sing == MOSAIC_OK);
        for (double val : y_out) CHECK(std::isfinite(val));

        // Near-singular diagonal block with alpha = 0.02 (PCR flags fallback, CPU banded LU runs!).
        const double dx = 1.0 / static_cast<double>(n / 2 + 1);
        const double coeff = 0.02 / (dx * dx);
        const double z = 1.0;
        const double u = 1.0, v = 3.0;
        // det([[z+1+2c+x, -u^2], [-x, z+u^2+2c]]) = (z+1+2c)(z+u^2+2c) + x*(z+2c) = 0, x = B - 2uv.
        const double B_crit = 2.0 * u * v - ((z + 1.0 + 2.0 * coeff) * (z + u * u + 2.0 * coeff)) /
                                                (z + 2.0 * coeff);
        const mosaic_brusselator_params near_sing_params{0.02, 1.0, B_crit};
        mosaic_work_counters w_near{};
        std::fill(y_out.begin(), y_out.end(), 123.0);
        const mosaic_status st_near = api.rodas5p_brusselator_pcr_step_host(
            ws, n, y_sing.data(), 1.0 / gamma, 1.0e-8, nullptr, 1.0e-10, &near_sing_params,
            y_out.data(), &stats, &w_near);
        CHECK(stats.pcr_fallback == 1);
        CHECK(w_near.fallbacks >= 1);
        CHECK(st_near == MOSAIC_OK || st_near == MOSAIC_NUMERICAL_FAILURE);
        for (double val : y_out) CHECK(std::isfinite(val));
        std::printf("[fallback_guard] exact_sing_st=%d exact_fb=%d near_sing_st=%d near_fb=%d fallbacks=%llu\n",
                    static_cast<int>(st_sing), exact_fb,
                    static_cast<int>(st_near), stats.pcr_fallback,
                    static_cast<unsigned long long>(w_sing.fallbacks + w_near.fallbacks));

        // Global PCR (N > 256) singular/fallback paths: n = 514 (N = 257) and n = 2048 (N = 1024) (F4).
        for (std::size_t gn : {std::size_t{514}, std::size_t{2048}}) {
            std::vector<double> gy_sing(gn), gy_out(gn, 77.0);
            for (std::size_t i = 0; i < gn / 2; ++i) {
                gy_sing[2 * i] = 1.0;
                gy_sing[2 * i + 1] = 3.0;
            }
            mosaic_work_counters gw{};
            const mosaic_status gst = api.rodas5p_brusselator_pcr_step_host(
                ws, gn, gy_sing.data(), 1.0 / gamma, 1.0e-8, nullptr, 1.0e-10, &sing_params,
                gy_out.data(), &stats, &gw);
            CHECK(stats.pcr_fallback == 1 && gw.fallbacks >= 1);
            CHECK(gst == MOSAIC_NUMERICAL_FAILURE || gst == MOSAIC_OK);
            for (double val : gy_out) CHECK(std::isfinite(val));

            const double gdx = 1.0 / static_cast<double>(gn / 2 + 1);
            const double gc = 0.02 / (gdx * gdx);
            const double gB_crit = 2.0 * u * v - ((z + 1.0 + 2.0 * gc) * (z + u * u + 2.0 * gc)) /
                                                     (z + 2.0 * gc);
            const mosaic_brusselator_params gnear{0.02, 1.0, gB_crit};
            mosaic_work_counters gwn{};
            std::fill(gy_out.begin(), gy_out.end(), 77.0);
            const mosaic_status gst_n = api.rodas5p_brusselator_pcr_step_host(
                ws, gn, gy_sing.data(), 1.0 / gamma, 1.0e-8, nullptr, 1.0e-10, &gnear,
                gy_out.data(), &stats, &gwn);
            CHECK(stats.pcr_fallback == 1 && gwn.fallbacks >= 1);
            CHECK(gst_n == MOSAIC_OK || gst_n == MOSAIC_NUMERICAL_FAILURE);
            for (double val : gy_out) CHECK(std::isfinite(val));
            std::printf("[fallback_guard_global] n=%zu exact_st=%d near_st=%d\n",
                        gn, static_cast<int>(gst), static_cast<int>(gst_n));
        }
    }

    // 6. Overlapping W in {1, 2, 4} BDF1 window preconditioner across all 3 PDE models.
    auto run_window_case = [&](const char *label, int model_id, int side, std::size_t n,
                               double h, int max_iters, const std::vector<double> &y0,
                               const std::vector<double> &z_ref_w4) {
        for (int width : {1, 2, 4}) {
            mosaic_pde_window_config cfg{};
            cfg.model_id = model_id;
            cfg.dim = static_cast<int32_t>(n);
            cfg.side = side;
            cfg.width = width;
            cfg.max_iters = max_iters;
            cfg.h = h;
            cfg.tol = 1.0e-11;

            std::vector<double> z_gpu(static_cast<std::size_t>(width) * n, 0.0);
            mosaic_pde_step_stats stats{};
            mosaic_work_counters w{};
            CHECK(api.window_bdf1_solve_host(ws, &cfg, y0.data(), z_gpu.data(), &stats, &w) ==
                  MOSAIC_OK);
            CHECK(stats.status == MOSAIC_OK);
            CHECK(stats.max_residual <= 1.0e-11);
            CHECK(w.cuda_kernel_launches > 0);
            const double cpu_res = max_window_residual_cpu(cfg, y0, z_gpu);
            CHECK(cpu_res <= 1.0e-11);
            double max_diff = 0.0;
            for (std::size_t i = 0; i < static_cast<std::size_t>(width) * n; ++i) {
                CHECK(std::isfinite(z_gpu[i]));
                max_diff = std::max(max_diff, std::abs(z_gpu[i] - z_ref_w4[i]));
            }
            std::printf("[window] %s W=%d n=%zu h=%.3g iters=%d gpu_res=%.3e cpu_res=%.3e seq_diff=%.3e\n",
                        label, width, n, h, stats.window_iters, stats.max_residual, cpu_res, max_diff);
            CHECK(max_diff <= 1.0e-10);
        }
    };

    for (std::size_t n : {std::size_t{512}, std::size_t{514}, std::size_t{2048}}) {
        const auto y0 = make_brusselator_ic(n);
        const auto ref = cpu_bdf1_seq_brusselator(n, 4, y0, 1.0e-2, 1.0e-12);
        run_window_case("brusselator1d", MOSAIC_PDE_MODEL_BRUSSELATOR_1D, 0, n, 1.0e-2, 64, y0, ref);
    }
    for (int side : {17, 32}) {
        const std::size_t n = static_cast<std::size_t>(2 * side * side);
        const auto y0 = make_gray_scott_ic(side);
        const auto ref = cpu_bdf1_seq_gray_scott(side, 4, y0, 0.5, 1.0e-13);
        const char *lbl = (side == 17) ? "gray_scott2d_17" : "gray_scott2d";
        run_window_case(lbl, MOSAIC_PDE_MODEL_GRAY_SCOTT_2D, side, n, 0.5, 64, y0, ref);
    }
    for (int side : {17, 18, 33, 64}) {
        const std::size_t n = static_cast<std::size_t>(side * side);
        const auto y0 = make_allen_cahn_ic(side);
        const auto ref = cpu_bdf1_seq_allen_cahn(side, 4, y0, 0.05, 1.0e-13);
        const char *lbl = (side == 17) ? "allen_cahn2d_17_odd"
                        : (side == 18) ? "allen_cahn2d_18"
                        : (side == 33) ? "allen_cahn2d_33_odd"
                                       : "allen_cahn2d_64";
        run_window_case(lbl, MOSAIC_PDE_MODEL_ALLEN_CAHN_2D, side, n, 0.05, 64, y0, ref);
    }
    {
        const int side = 128;
        const std::size_t n = static_cast<std::size_t>(side * side);
        const auto y0 = make_allen_cahn_ic(side);
        const auto ref = cpu_bdf1_seq_allen_cahn(side, 4, y0, 0.02, 1.0e-13);
        run_window_case("allen_cahn2d_128", MOSAIC_PDE_MODEL_ALLEN_CAHN_2D, side, n, 0.02, 64, y0, ref);
    }

    // 6b. Warmed pointer stability across repeated window_bdf1_solve_host calls (F4).
    {
        const auto y_b = make_brusselator_ic(512);
        const auto y_gs = make_gray_scott_ic(17);
        const auto y_ac = make_allen_cahn_ic(17);
        std::vector<double> z_tmp(4 * 578, 0.0);
        mosaic_pde_step_stats ws_st{};
        mosaic_work_counters ws_w{};
        for (int it = 0; it < 20; ++it) {
            mosaic_pde_window_config c0{MOSAIC_PDE_MODEL_BRUSSELATOR_1D, 512, 0, 4, 64, 0, 1.0e-2, 1.0e-11};
            CHECK(api.window_bdf1_solve_host(ws, &c0, y_b.data(), z_tmp.data(), &ws_st, &ws_w) == MOSAIC_OK);
            mosaic_pde_window_config c1{MOSAIC_PDE_MODEL_GRAY_SCOTT_2D, 578, 17, 4, 64, 0, 0.5, 1.0e-11};
            CHECK(api.window_bdf1_solve_host(ws, &c1, y_gs.data(), z_tmp.data(), &ws_st, &ws_w) == MOSAIC_OK);
            mosaic_pde_window_config c2{MOSAIC_PDE_MODEL_ALLEN_CAHN_2D, 289, 17, 4, 64, 0, 0.05, 1.0e-11};
            CHECK(api.window_bdf1_solve_host(ws, &c2, y_ac.data(), z_tmp.data(), &ws_st, &ws_w) == MOSAIC_OK);
            CHECK(api.workspace_arena_fingerprint(ws) == fp0);
            CHECK(api.workspace_is_pointer_stable(ws) == 1);
        }
        std::printf("[window_warm_stability] calls=60 fp_stable=1\n");
    }

    // 7. Budget-exhausted window returns MOSAIC_NUMERICAL_FAILURE (zero false acceptance).
    {
        const std::size_t n = 512;
        const auto y0 = make_brusselator_ic(n);
        for (int max_iters : {0, 1}) {
            mosaic_pde_window_config cfg{};
            cfg.model_id = MOSAIC_PDE_MODEL_BRUSSELATOR_1D;
            cfg.dim = static_cast<int32_t>(n);
            cfg.width = 4;
            cfg.max_iters = max_iters;
            cfg.h = 1.0e-1;
            cfg.tol = 1.0e-12;
            std::vector<double> z_gpu(4 * n, -7.0);
            mosaic_pde_step_stats stats{};
            mosaic_work_counters w{};
            CHECK(api.window_bdf1_solve_host(ws, &cfg, y0.data(), z_gpu.data(), &stats, &w) ==
                  MOSAIC_NUMERICAL_FAILURE);
            CHECK(stats.status == MOSAIC_NUMERICAL_FAILURE);
            CHECK(stats.max_residual > cfg.tol);
            // Output buffer must not be overwritten with unaccepted guesses.
            CHECK(z_gpu[0] == -7.0);
        }
        // Invalid width and non-zero side for Brusselator 1D rejected (F6).
        mosaic_pde_window_config bad_cfg{};
        bad_cfg.model_id = MOSAIC_PDE_MODEL_BRUSSELATOR_1D;
        bad_cfg.dim = 512;
        bad_cfg.width = 3;
        bad_cfg.max_iters = 16;
        bad_cfg.h = 1.0e-3;
        bad_cfg.tol = 1.0e-11;
        std::vector<double> z_bad(4 * n, 0.0);
        mosaic_pde_step_stats stats{};
        mosaic_work_counters w{};
        CHECK(api.window_bdf1_solve_host(ws, &bad_cfg, y0.data(), z_bad.data(), &stats, &w) ==
              MOSAIC_INVALID_ARGUMENT);
        bad_cfg.width = 2;
        bad_cfg.side = -5;
        CHECK(api.window_bdf1_solve_host(ws, &bad_cfg, y0.data(), z_bad.data(), &stats, &w) ==
              MOSAIC_INVALID_ARGUMENT);
        bad_cfg.side = 16;
        CHECK(api.window_bdf1_solve_host(ws, &bad_cfg, y0.data(), z_bad.data(), &stats, &w) ==
              MOSAIC_INVALID_ARGUMENT);
    }

    // 8. Informational diagnostic_only warm throughput (NOT a qualification claim).
    for (std::size_t n : {std::size_t{2048}, std::size_t{4096}}) {
        const auto y0 = make_brusselator_ic(n);
        std::vector<double> y_gpu(n), y_cpu(n);
        mosaic_pde_step_stats stats{};
        mosaic_work_counters w{};
        // Warmup
        CHECK(api.rodas5p_brusselator_pcr_step_host(
                  ws, n, y0.data(), 1.0e-3, 1.0e-8, nullptr, 1.0e-10, &bparams,
                  y_gpu.data(), &stats, &w) == MOSAIC_OK);
        const int reps = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            CHECK(api.rodas5p_brusselator_pcr_step_host(
                      ws, n, y0.data(), 1.0e-3, 1.0e-8, nullptr, 1.0e-10, &bparams,
                      y_gpu.data(), &stats, &w) == MOSAIC_OK);
        }
        const double gpu_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;

        BrusselatorCtx c{n / 2, bparams.alpha, bparams.A, bparams.B};
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = n;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1;
        sys.has_banded_structure = 1;
        sys.lower_bandwidth = 2;
        sys.upper_bandwidth = 2;
        sys.rhs = brusselator_rhs_cb;
        sys.jacobian_banded = brusselator_jac_banded_cb;
        AdaptiveStepConfig cfg{};
        cfg.rtol = 1.0e-8;
        cfg.atol = 1.0e-10;
        Rodas5pWorkspace cpu_ws;
        CHECK(cpu_ws.configure(Rodas5pBackend::Banded, sys, &c, MOSAIC_DERIV_PROVIDED_ONLY,
                               y0.data(), 0.0, 1.0, cfg) == MOSAIC_OK);
        CHECK(cpu_ws.step_fixed(1.0e-3) == MOSAIC_OK);
        const auto tc0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            CHECK(cpu_ws.step_fixed(1.0e-3) == MOSAIC_OK);
        }
        const double cpu_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc0).count() / reps;
        std::printf("[diagnostic_only_throughput] n=%zu gpu_pcr_step_us=%.2f cpu_banded_step_us=%.2f\n",
                    n, gpu_us, cpu_us);
    }

    CHECK(api.workspace_arena_fingerprint(ws) == fp0);
    CHECK(api.workspace_is_pointer_stable(ws) == 1);

    mosaic_work_counters destroy_work{};
    api.workspace_destroy(ws, &destroy_work);
    CHECK(destroy_work.cuda_sync_ns > 0);
    dlclose(raw);
    std::printf("full_dim_pde_kernels tests PASSED (destroy_sync_ns=%llu)\n",
                static_cast<unsigned long long>(destroy_work.cuda_sync_ns));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
