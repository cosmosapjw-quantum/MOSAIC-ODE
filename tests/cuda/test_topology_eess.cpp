#include "gpu_test.hpp"
#include "mosaic_ode/topology.hpp"
#include "weaveode/c_api.h"
#include <cstring>
#include <numbers>
using namespace mosaic_ode::gpu;
int main() {
  DeviceBuffer<Cloud> old(1), trial(1);
  DeviceBuffer<Schedule> plan(1);
  Cloud c{}, initial{};
  old.put(&initial);
  c.n = 8;
  c.dim = 2;
  c.generation = 1;
  for (int i = 0; i < 8; i++) {
    // Chirp phase t^2 sampled at equally spaced phases.
    double t = sqrt(std::numbers::pi * i / 4);
    c.x[i][0] = cos(t * t);
    c.x[i][1] = sin(t * t);
    c.score[i] = 7 - i;
  }
  auto run = [&](double r, int cap) {
    trial.put(&c);
    CUDA(observe(trial.data, r, cap, plan.data, 0));
    return plan.get()[0];
  };
  auto ring = run(1, 8);
  CHECK(ring.valid && ring.components == 1 && ring.paths == 2 &&
        ring.representatives[0] == 7);
  CHECK(fabs(ring.birth - sqrt(2 - sqrt(2.))) < 1e-12 &&
        fabs(ring.death - sqrt(2 + sqrt(2.))) < 1e-12);
  CHECK(run(2, 8).paths == 1);
  CHECK(!run(.1, 7).valid);
  for (int d = 2; d <= 4; d++) {
    c.dim = d;
    for (int i = 0; i < 8; i++)
      c.x[i][0] += i >= 4 ? 4 : 0;
    for (double r : {0., .5, 1., 2., 10.}) {
      auto s = run(r, 11);
      CHECK(s.valid);
      if (r == 1)
        CHECK(s.components == 2 && s.paths == 2);
      double a[44];
      int64_t labels[11];
      for (int i = 0; i < 8; i++)
        std::copy_n(c.x[i], d, a + i * d);
      CHECK(weaveode_radius_components(a, 8, d, r, labels) == WEAVEODE_OK);
      auto x = trial.get()[0];
      CHECK(std::equal(labels, labels + 8, x.label));
    }
  }
  for (int k = 0; k < 1000; k++)
    CUDA(publish(old.data, trial.data, plan.data, k % 3 != 0,
                 k % 3 == 1   ? NAN
                 : k % 3 == 2 ? 2
                              : 0,
                 0));
  auto x = old.get()[0];
  CHECK(!memcmp(&x, &initial, sizeof x));
  CUDA(publish(old.data, trial.data, plan.data, true, .5, 0));
  CHECK(old.get()[0].generation == 1);
  printf("h0_cases=15 h1=[%.16g,%.16g) paths=2 rollback=1000\n", ring.birth,
         ring.death);
}
