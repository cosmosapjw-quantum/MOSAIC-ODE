#include "gpu_test.hpp"
#include "mosaic_ode/libtorch_runtime.hpp"
#include "mosaic_ode/online_adapter.hpp"
#include <chrono>
using namespace mosaic_ode::gpu;
using Clock = std::chrono::steady_clock;
int main() {
  constexpr int n = 4096;
  DeviceArena arena(1, n);
  auto learn = arena.stream(Lane::Learn), spec = arena.stream(Lane::Spec);
  CHECK(learn != spec);
  DeviceBuffer<Adapter> s(1), snapshot(1);
  DeviceBuffer<Trial> in(n);
  DeviceBuffer<Decision> out(n);
  std::vector<Trial> cases(n);
  for (int i = 0; i < n; i++) {
    auto &t = cases[i];
    t = {1. + .01 * (i % 20), 100., .8, 1e-12, true, true};
    switch (i % 8) {
    case 1:
      t.local_error = 1.1;
      break;
    case 2:
      t.continuous = false;
      break;
    case 3:
      t.constraints = false;
      break;
    case 4:
      t.tolerance = NAN;
      break;
    case 5:
      t.previous = NAN;
      break;
    case 6:
      t.local_error = -1;
      break;
    }
  }
  in.put(cases.data());
  Adapter zero{};
  s.put(&zero);
  snapshot.put(&zero);
  auto check = [&](bool cold, bool corrupted) {
    CUDA(predict(s.data, in.data, out.data, n, spec));
    CUDA(cudaStreamSynchronize(spec));
    auto results = out.get();
    for (int i = 0; i < n; i++) {
      auto t = cases[i];
      auto r = results[i];
      if (cold && std::isfinite(t.previous))
        CHECK(r.proposal == 0);
      bool cpu = !corrupted && t.constraints && t.continuous &&
                 t.local_error >= 0 && t.local_error <= 1 &&
                 fabs((r.corrected - t.previous) +
                      t.stiffness_h * r.corrected) <= t.tolerance;
      CHECK(cpu == r.eligible);
      if (r.eligible)
        CHECK(fabs(r.corrected - t.previous / 101) < 1e-14);
    }
  };
  check(true, false);
  // A stale immutable snapshot permits simultaneous speculative reads.
  CUDA(adapt(s.data, 1, 1, -100.f / 101, 1, learn));
  CUDA(predict(snapshot.data, in.data, out.data, n, spec));
  arena.handoff(Lane::Learn, Lane::Spec);
  check(false, false);
  auto good = s.get()[0];
  CHECK(good.weight < 0 && good.updates == 1);
  CUDA(adapt(s.data, 1, 1, 1, 1, learn));
  CUDA(adapt(s.data, 2, 1, NAN, 1, learn));
  CUDA(adapt(s.data, 3, 1, 0, 5, learn));
  CUDA(adapt(s.data, 4, 1, INFINITY, 1, learn));
  CUDA(adapt(s.data, 5, 1, 0, 1, learn));
  CUDA(cudaStreamSynchronize(learn));
  auto bad = s.get()[0];
  CHECK(bad.weight == good.weight && bad.rollbacks == 3 && bad.updates == 1 &&
        bad.last_step == 4);
  for (float poison : {NAN, 1e30f}) {
    bad.weight = poison;
    s.put(&bad);
    check(false, true);
  }
  // Fixed accepted sequence, analytic scalar targets, transfers included for
  // GPU. Compare proposal errors and wall times, including state updates.
  for (int j = 0; j < 20; j++)
    cases[j] = {1 + .01 * j, 100, .8, 1e-12, true, true};
  in.put(cases.data());
  for (int mode = 0; mode < 4; mode++) {
    s.put(&zero);
    auto begin = Clock::now();
    double total = 0, prev = 0, inv = .005;
    for (int step = 1; step <= 128; step++) {
      double x = 1 + .01 * (step % 20), target = x / 101, r = 100 * x,
             delta = prev;
      if (mode == 1) {
        delta = -inv * r;
        inv = (x - target) / r;
      } else if (mode == 2) {
        double z = x - .005 * r, rz = 101 * z - x;
        delta = (z - x) * r / (r - rz);
      } else if (mode == 3) {
        CUDA(predict(s.data, in.data + step % 20, out.data, 1, spec));
        Decision d{};
        CUDA(cudaMemcpyAsync(&d, out.data, sizeof d, cudaMemcpyDeviceToHost,
                             spec));
        CUDA(cudaStreamSynchronize(spec));
        delta = d.proposal;
        CUDA(adapt(s.data, step, x, target - x, 1, spec));
      } else
        prev = target - x;
      double y = x + delta;
      y -= (101*y-x)/101;
      CHECK(fabs(101*y-x)<1e-12);
      total += fabs(x + delta - target);
    }
    CUDA(cudaStreamSynchronize(spec));
    CHECK(std::isfinite(total));
    printf("mode=%s steps=128 mean_abs_proposal_error=%.8g us=%.3f\n",
           std::vector<const char *>{"extrapolation", "Broyden", "Anderson1",
                                     "rank1"}[mode],
           total / 128,
           std::chrono::duration<double, std::micro>(Clock::now() - begin)
               .count());
  }
}
