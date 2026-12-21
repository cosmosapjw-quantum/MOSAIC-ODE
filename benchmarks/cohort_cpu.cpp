// N11 diagnostic only. Read the independently generated initial vector and
// write the initial derivative followed by the complete 101-point trajectory.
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

mosaic_status brusselator_rhs(void *raw, double, const double *y,
                              std::size_t dim, double *out) {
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
    out[2 * i] =
        c->A + u * u * v - (c->B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
    out[2 * i + 1] = c->B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
  }
  return MOSAIC_OK;
}

mosaic_status brusselator_jac_banded(void *raw, double, const double *y,
                                     std::size_t dim, std::size_t l,
                                     std::size_t u_bw, double *band) {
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
mosaic_status rhs2(void *raw, double, const double *y, size_t n, double *f) {
  const auto side = *static_cast<int *>(raw);
  const bool periodic = n == size_t(side * side);
  int stride = periodic ? 1 : 2;
  for (int j = 0; j < side; j++)
    for (int i = 0; i < side; i++) {
      int k = (i + side * j) * stride;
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
               point(i, j + 1) - 4 * y[k + pos];
      };
      double u = y[k];
      if (periodic)
        f[k] = .0025 * side * side * .25 * lap(0) + u - u * u * u;
      else {
        double v = y[k + 1], h2 = (side + 1) * (side + 1);
        f[k] = 2e-5 * h2 * lap(0) - u * v * v + .03 * (1 - u);
        f[k + 1] = 1e-5 * h2 * lap(1) + u * v * v - .092 * v;
      }
    }
  return MOSAIC_OK;
}
} // namespace
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  int id = std::atoi(argv[1]);
  if (id < 0 || id > 3)
    return 2;
  size_t n = std::array<size_t, 4>{512, 2048, 2048, 4096}[id];
  std::vector<double> y(101 * n), dy(n);
  if (fread(y.data(), sizeof(double), n, stdin) != n)
    return 2;
  double t[101];
  for (int j = 0; j <= 100; j++)
    t[j] = j * (id == 2 ? 1. : .1);
  int side = id == 2 ? 32 : 64;
  BrusselatorCtx b{n / 2};
  auto start = std::chrono::steady_clock::now();
  AdaptiveStepConfig cfg{};
  cfg.rtol = std::atof(argv[2]);
  cfg.atol = .01 * cfg.rtol;
  mosaic_system_vtable_v2 sys{};
  sys.abi_version = MOSAIC_ODE_ABI_VERSION;
  sys.dimension = n;
  sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
  sys.is_autonomous = 1;
  sys.rhs = id < 2 ? brusselator_rhs : rhs2;
  if (id < 2) {
    sys.has_banded_structure = 1;
    sys.lower_bandwidth = sys.upper_bandwidth = 2;
    sys.jacobian_banded = brusselator_jac_banded;
    Rodas5pWorkspace w;
    for (int j = 1; j <= 100; j++) {
      if (!cfg.max_attempts ||
          w.configure(Rodas5pBackend::Banded, sys, &b,
                      MOSAIC_DERIV_PROVIDED_ONLY, y.data() + (j - 1) * n,
                      t[j - 1], t[j], cfg) != MOSAIC_OK ||
          w.solve_to_end() != MOSAIC_OK || w.current_time() != t[j])
        return 3;
      std::copy_n(w.current_state(), n, y.data() + j * n);
      cfg.max_attempts -=
          w.counters().accepted_steps + w.counters().rejected_steps;
    }
  } else {
    PersistentExplicitSession w;
    if (w.configure(ExplicitRkMethod::Dopri5, sys, &side, y.data(), t, 101,
                    cfg) != MOSAIC_OK)
      return 4;
    for (int j = 1; j <= 100; j++) {
      SessionAdvance a{};
      if (w.advance_to(t[j], 100000, {}, &a) != MOSAIC_OK ||
          w.checkpoint().t != t[j])
        return 5;
      std::copy_n(w.checkpoint().y, n, y.data() + j * n);
    }
  }
  fprintf(
      stderr, "%.9f\n",
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count());
  sys.rhs(id < 2 ? (void *)&b : (void *)&side, 0, y.data(), n, dy.data());
  return fwrite(dy.data(), sizeof(double), n, stdout) == n &&
                 fwrite(y.data(), sizeof(double), y.size(), stdout) == y.size()
             ? 0
             : 6;
}
