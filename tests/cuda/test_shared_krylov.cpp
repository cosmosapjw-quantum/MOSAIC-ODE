#include "gpu_test.hpp"
#include "mosaic_ode/shared_krylov.hpp"
using namespace mosaic_ode::gpu;
int main() {
  DeviceBuffer<System> in(4);
  DeviceBuffer<Solution> out(4);
  for (int dim : {1, 2, 0}) {
    constexpr int n = 8;
    System s[4]{};
    for (int j = 0; j < 4; j++) {
      for (int i = 0; i < n; i++) {
        auto &a = s[j].a[i];
        a[i] = 1;
        if (dim) {
          // I-hJ at Brusselator (u,v)=(1,3), h=.025, D/dx^2=1.
          a[i] -= .025 * (i % 2 ? -1 : 2);
          a[i ^ 1] -= .025 * (i % 2 ? -3 : 1);
          for (int axis = 0; axis < dim; axis++) {
            int other = dim == 1 ? (i + 2) % n : i ^ (2 << axis);
            int prev = dim == 1 ? (i + n - 2) % n : other;
            a[i] += .05;
            a[other] -= .025;
            a[prev] -= .025;
          }
        } else if (i + 1 < n)
          a[i + 1] = -.4;
        s[j].b[i] = (j + 1) * sin(1 + i);
      }
    }
    auto run = [&](bool shared, int d) {
      in.put(s);
      CUDA(block_minresidual(in.data, out.data, n, 4, d, shared, 0));
      auto v = out.get();
      for (int j = 0; j < 4; j++) {
        CHECK(v[j].converged);
        for (int i = 0; i < n; i++) {
          long double err = -s[j].b[i];
          for (int k = 0; k < n; k++)
            err += (long double)s[j].a[i][k] * v[j].x[k];
          CHECK(fabsl(err) < 1e-11);
        }
      }
      return v;
    };
    auto a = run(false, 0), b = run(true, 0), p = run(true, 4);
    int calls = 0;
    for (int j = 0; j < 4; j++) {
      calls += a[j].applications;
      for (int i = 0; i < n; i++)
        CHECK(fabs(a[j].x[i] - b[j].x[i]) < 1e-10);
    }
    printf("dim=%d independent=%d shared=%d polynomial=%d basis_vectors=%d->%d "
           "defect_bound=%.6g\n",
           dim, calls, b[0].applications, p[0].applications, b[0].iterations,
           p[0].iterations, p[0].defect);
    CHECK(b[0].applications < calls && p[0].iterations < b[0].iterations);
    s[1].b[1] += 1;
    run(true, 0);
    s[1].component = 1;
    s[2].a[0][0] = 2.5;
    auto split = run(true, 4);
    CHECK(split[1].group == 1 && split[2].group == 2 && split[2].abstained);
  }
}
