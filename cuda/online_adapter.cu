#include "mosaic_ode/online_adapter.hpp"
#include <cuda_runtime.h>
namespace mosaic_ode::gpu {
namespace {
__global__ void update(Adapter *state, unsigned long long step, float x,
                       float y, float eta) {
  if (step <= state->last_step || state->streak >= 3)
    return;
  state->last_step = step;
  float error = state->weight * x - y;
  float w = state->weight - eta * x * error / (1 + x * x);
  float next = w * x - y;
  if (!(isfinite(error) && isfinite(w) && fabsf(w) <= 2 && isfinite(next) &&
        fabsf(next) <= fabsf(error))) {
    ++state->rollbacks;
    ++state->streak;
    return;
  }
  state->weight = w;
  ++state->updates;
  state->streak = 0;
}
__global__ void certify(const Adapter *s, const Trial *in, Decision *out,
                        int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  Trial t = in[i];
  float delta = s->weight * float(t.previous);
  double a = 1 + t.stiffness_h, x = t.previous + delta;
  double y = x - (a * x - t.previous) / a;
  double residual = fabs((y - t.previous) + t.stiffness_h * y);
  bool ok = isfinite(delta) && fabsf(s->weight) <= 2 && isfinite(y) &&
            isfinite(residual) && t.stiffness_h >= 0 && t.tolerance > 0 &&
            isfinite(t.tolerance) && residual <= t.tolerance &&
            t.local_error >= 0 && t.local_error <= 1 && t.constraints &&
            t.continuous;
  out[i] = {delta, y, residual, ok};
}
} // namespace
cudaError_t adapt(Adapter *state, unsigned long long step, float x, float y,
                  float rate, cudaStream_t stream) {
  if (!state || !(rate > 0))
    return cudaErrorInvalidValue;
  update<<<1, 1, 0, stream>>>(state, step, x, y, rate);
  return cudaGetLastError();
}
cudaError_t predict(const Adapter *s, const Trial *in, Decision *out, int n,
                    cudaStream_t stream) {
  if (!s || !in || !out || n < 1 || n > 65536)
    return cudaErrorInvalidValue;
  certify<<<(n + 127) / 128, 128, 0, stream>>>(s, in, out, n);
  return cudaGetLastError();
}
} // namespace mosaic_ode::gpu
