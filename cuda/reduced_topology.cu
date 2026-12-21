#include "mosaic_ode/topology.hpp"
#include <cuda_runtime.h>
#include <limits.h>
namespace mosaic_ode::gpu {
namespace {
struct Edge {
  double length;
  int a, b;
};
__global__ void analyze(Cloud *c, double radius, int capacity, Schedule *out) {
  __shared__ Edge edges[55];
  int i = threadIdx.x, n = c->n, d = c->dim;
  if (!i)
    *out = {};
  if (n < 1 || n > 11 || d < 2 || d > 4)
    return;
  if (i < n) {
    for (int j = 0; j < i; j++) {
      double length = 0;
      for (int k = 0; k < d; k++)
        length = hypot(length, c->x[i][k] - c->x[j][k]);
      edges[i * (i - 1) / 2 + j] = {length, i, j};
    }
  }
  __syncthreads();
  if (i)
    return;
  Schedule s{};
  int m = n * (n - 1) / 2, order[11][11] = {};
  for (int j = 0; j < n; j++) {
    if (!isfinite(c->score[j]))
      return;
    for (int k = 0; k < d; k++)
      if (!isfinite(c->x[j][k]))
        return;
    c->label[j] = j;
  }
  for (int e = 0; e < m; e++) {
    Edge p = edges[e];
    if (!isfinite(p.length))
      return;
    int k = e;
    while (k && edges[k - 1].length > p.length) {
      edges[k] = edges[k - 1];
      --k;
    }
    edges[k] = p;
  }
  // Each triangle enters with its longest edge. Reduce boundaries over GF(2).
  unsigned long long pivots[55] = {};
  for (int e = 0; e < m; e++) {
    auto [len, a, b] = edges[e];
    order[a][b] = order[b][a] = e + 1;
    if (len <= radius) {
      int from = c->label[b], to = c->label[a];
      for (int j = 0; j < n; j++)
        if (c->label[j] == from)
          c->label[j] = to;
    }
    for (int j = 0; j < n; j++)
      if (order[a][j] && order[b][j]) {
        auto mask = (1ULL << e) | (1ULL << (order[a][j] - 1)) |
                    (1ULL << (order[b][j] - 1));
        while (mask) {
          int p = 63 - __clzll(mask);
          if (!pivots[p]) {
            pivots[p] = mask;
            if (len - edges[p].length > s.death - s.birth) {
              s.birth = edges[p].length;
              s.death = len;
            }
            break;
          }
          mask ^= pivots[p];
        }
      }
  }
  int map[11] = {};
  for (int j = 0; j < n; j++) {
    int &id = map[c->label[j]];
    if (!id) {
      id = ++s.components;
      s.representatives[id - 1] = j;
    }
    int &r = s.representatives[id - 1];
    if (c->score[j] < c->score[r])
      r = j;
    c->label[j] = id - 1;
  }
  s.paths = s.components + (s.birth <= radius && radius < s.death);
  s.valid = s.paths <= capacity;
  *out = s;
}
__global__ void commit(Cloud *live, const Cloud *trial, const Schedule *plan,
                       bool ok, double residual) {
  if (ok && plan->valid && residual >= 0 && residual <= 1 &&
      live->generation >= 0 && live->generation < INT_MAX &&
      trial->generation == live->generation + 1)
    *live = *trial;
}
} // namespace
cudaError_t observe(Cloud *trial, double radius, int capacity, Schedule *out,
                    cudaStream_t stream) {
  if (!trial || !out || !std::isfinite(radius) || radius < 0 || capacity < 1 ||
      capacity > 32)
    return cudaErrorInvalidValue;
  analyze<<<1, 32, 0, stream>>>(trial, radius, capacity, out);
  return cudaGetLastError();
}
cudaError_t publish(Cloud *live, const Cloud *trial, const Schedule *plan,
                    bool ok, double residual, cudaStream_t stream) {
  if (!live || !trial || live == trial || !plan)
    return cudaErrorInvalidValue;
  commit<<<1, 1, 0, stream>>>(live, trial, plan, ok, residual);
  return cudaGetLastError();
}
} // namespace mosaic_ode::gpu
