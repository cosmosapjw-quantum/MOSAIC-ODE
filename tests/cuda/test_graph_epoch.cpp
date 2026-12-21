#include "gpu_test.hpp"
#include "mosaic_ode/graph_epoch.hpp"
#include <chrono>
#include <cstring>
using namespace mosaic_ode::gpu;
int main() {
  DeviceBuffer<Epoch> state(1), other(1);
  GraphEpoch g(state.data, 16);
  CHECK(g.available());
  unsigned calls = 0;
  for (double tol : {1e-3, 0.}) {
    Epoch init{0, 1, .01, 100, tol};
    state.put(&init);
    other.put(&init);
    CUDA(g.run(state.data, true, 0, calls));
    CHECK(calls == 1);
    CUDA(g.run(other.data, true, 0, calls));
    CHECK(calls == 16);
    auto x = state.get()[0], y = other.get()[0];
    CHECK(x.attempts == 16 && x.t == y.t && x.y == y.y && x.h == y.h &&
          x.mask == y.mask && x.accepted == y.accepted);
    if (tol)
      CHECK(x.accepted > 0 && x.accepted < 16);
    else
      CHECK(!x.accepted && x.t == 0 && x.y == 1);
    printf("tol=%g accepted=%u mask=%x\n", tol, x.accepted, x.mask);
  }
  using Clock = std::chrono::steady_clock;
  double times[2][15];
  int wins = 0;
  for (int i = 0; i < 15; i++) {
    for (int j = 0; j < 2; j++) {
      int mode = (i + j) % 2;
      Epoch init{0, 1, .01, 100, 1e-3};
      state.put(&init);
      auto t = Clock::now();
      CUDA(g.run(state.data, mode, 0, calls));
      times[mode][i] =
          std::chrono::duration<double, std::micro>(Clock::now() - t).count();
      CUDA(cudaDeviceSynchronize());
      CHECK(calls == (mode ? 1 : 16));
    }
    wins += times[1][i] < times[0][i];
    printf("pair=%d stream_submit_us=%.3f graph_submit_us=%.3f\n", i,
           times[0][i], times[1][i]);
  }
  for (auto &t : times)
    std::sort(t, t + 15);
  printf("host_launches=16->1 median_us=%.3f->%.3f wins=%d/15\n", times[0][7],
         times[1][7], wins);
}
