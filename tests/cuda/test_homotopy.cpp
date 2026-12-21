#include "gpu_test.hpp"
#include "mosaic_ode/homotopy.hpp"
using namespace mosaic_ode::gpu;
int main() {
  DeviceBuffer<Path> path(8);
  for (bool lift : {false, true}) {
    CUDA(fold(path.data, 8, lift, .05, 64, 0));
    auto good = path.get();
    CUDA(fold(path.data, 8, lift, .05, 3, 0));
    auto partial = path.get();
    for (int i = 0; i < 8; i++) {
      auto p = good[i];
      CHECK(p.reached && p.min_alignment > 0 &&
            fabs(p.x * p.x - p.lambda) < 1e-13 && (!lift || p.y == p.x));
      CHECK(!partial[i].reached && partial[i].nodes == 3 &&
            partial[i].work.fallbacks == 1);
      auto cpu = resume_fold(partial[i], lift, .05, 61);
      CHECK(cpu.reached && fabs(cpu.x - p.x) < 1e-12);
    }
    CUDA(fold(path.data, 8, lift, -.05, 64, 0));
    auto rejected = path.get()[0];
    CHECK(rejected.nodes == 0 && rejected.x == -.5 &&
          resume_fold(rejected, lift, .05, 64).reached);
  }
  DeviceBuffer<Cloud> c(1);
  DeviceBuffer<Schedule> p(1);
  DeviceBuffer<Roots> out(1);
  for (double l : {1., 1e-4, 1e-12}) {
    Cloud seeds{};
    seeds.dim = 2;
    seeds.n = 4;
    for (int i = 0; i < 4; i++)
      seeds.x[i][0] = (i == 3 ? 1.1 : i - 1 + .05) * sqrt(l);
    c.put(&seeds);
    CUDA(observe(c.data, .01 * sqrt(l), 5, p.data, 0));
    CUDA(pitchfork(c.data, p.data, l, out.data, 0));
    auto r = out.get()[0];
    CHECK(r.count == 3 && r.work.rhs_evals > 0 && !r.work.jacobian_evals &&
          !r.work.jvp_evals && !r.work.fd_rhs_evals);
    for (int i = 0; i < 3; i++)
      CHECK(fabs(r.x[i] - (i - 1) * sqrt(l)) < 1e-13);
    printf("lambda=%g recovered=%d rhs=%lu jac=0 jvp=0 fd=0\n", l, r.count,
           r.work.rhs_evals);
  }
}
