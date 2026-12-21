#include "mosaic_ode/homotopy.hpp"
#include <cuda_runtime.h>
namespace mosaic_ode::gpu {
namespace {
__host__ __device__ Path track(Path p, bool lift, double ds, int budget) {
  double metric = lift ? 2 : 1;
  for (int i = 0; i < budget && !p.reached; i++) {
    double tx = 1 / sqrt(metric + 4 * p.x * p.x), tl = 2 * p.x * tx;
    double x = p.x + ds * tx, l = p.lambda + ds * tl;
    for (int k = 0; k < 25; k++) {
      ++p.work.residual_evals;
      double f = x * x - l,
             g = metric * (x - p.x) * tx + (l - p.lambda) * tl - ds;
      if (fabs(f) < 1e-13 && fabs(g) < 1e-13)
        break;
      double det = 2 * x * tl + metric * tx;
      if (fabs(det) < 1e-14)
        break;
      ++p.work.jacobian_evals;
      ++p.work.linear_solves;
      double dx = (tl * f + g) / det;
      l -= (2 * x * g - metric * tx * f) / det;
      x -= dx;
    }
    double alignment = (metric * tx + 2 * x * tl) / sqrt(metric + 4 * x * x);
    if (!(alignment > 0 && x > p.x && fabs(x * x - l) < 1e-13 &&
          fabs(metric * (x - p.x) * tx + (l - p.lambda) * tl - ds) < 1e-13))
      break;
    p.x = x;
    p.y = lift ? x : 0;
    p.lambda = l;
    p.nodes++;
    p.reached = x >= .5;
    p.min_alignment = fmin(p.min_alignment, alignment);
  }
  if (!p.reached)
    ++p.work.fallbacks;
  return p;
}
__global__ void continue_paths(Path *out, int count, bool lift, double ds,
                               int budget) {
  int i = threadIdx.x;
  if (i < count) {
    double x = -.5 - .01 * i;
    out[i] = track({x, lift ? x : 0, x * x, 1}, lift, ds, budget);
  }
}
__device__ double eval(double x, double lambda, Roots &r) {
  ++r.work.rhs_evals;
  return x * (x * x - lambda);
}
__global__ void endgame(const Cloud *cloud, const Schedule *plan, double l,
                        Roots *out) {
  Roots r{};
  *out = r;
  if (!plan->valid || plan->components < 1 || plan->components > 11 ||
      cloud->n < 1 || cloud->n > 11)
    return;
  for (int i = 0; i < plan->components && r.count < 3; i++) {
    int j = plan->representatives[i];
    if (j < 0 || j >= cloud->n)
      return;
    double seed = cloud->x[j][0], w = .4 * sqrt(l);
    double a = seed - w, b = seed + w, fa = eval(a, l, r), fb = eval(b, l, r);
    if (!isfinite(fa) || !isfinite(fb) || (fa > 0) == (fb > 0))
      continue;
    for (int k = 0; k < 56; k++) {
      double x = (a + b) * .5, fx = eval(x, l, r);
      if (fx == 0) {
        a = b = x;
        break;
      }
      if ((fx > 0) == (fa > 0))
        a = x;
      else
        b = x;
    }
    double x = (a + b) * .5;
    bool unique = true;
    for (int k = 0; k < r.count; k++)
      if (fabs(r.x[k] - x) < w)
        unique = false;
    if (unique && fabs(eval(x, l, r)) <= 1e-12 * l * sqrt(l))
      r.x[r.count++] = x;
  }
  *out = r;
}
} // namespace
Path resume_fold(Path p, bool lift, double ds, int budget) {
  if (p.nodes < 0 || p.nodes > 64 || budget < 1 || budget > 64 - p.nodes ||
      !(ds > 0 && ds <= 1) || !(fabs(p.x * p.x - p.lambda) < 1e-13) ||
      (lift && p.x != p.y))
    return p;
  return track(p, lift, ds, budget);
}
cudaError_t fold(Path *out, int count, bool lift, double ds, int budget,
                 cudaStream_t stream) {
  if (!out || count < 1 || count > 32 || budget < 1 || budget > 64 ||
      !(fabs(ds) > 0 && fabs(ds) <= 1))
    return cudaErrorInvalidValue;
  continue_paths<<<1, 32, 0, stream>>>(out, count, lift, ds, budget);
  return cudaGetLastError();
}
cudaError_t pitchfork(const Cloud *c, const Schedule *p, double l, Roots *out,
                      cudaStream_t s) {
  if (!out || !c || !p || !(l >= 1e-16 && l <= 1))
    return cudaErrorInvalidValue;
  endgame<<<1, 1, 0, s>>>(c, p, l, out);
  return cudaGetLastError();
}
} // namespace mosaic_ode::gpu
