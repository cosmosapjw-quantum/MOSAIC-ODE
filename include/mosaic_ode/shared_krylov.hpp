#pragma once
#include <cuda_runtime_api.h>
namespace mosaic_ode::gpu {
constexpr int max_dim = 16, max_rhs = 4;
struct System {
  double a[max_dim][max_dim], b[max_dim];
  int component;
};
struct Solution {
  double x[max_dim], residual, defect;
  int applications, iterations, group;
  bool converged, abstained;
};
// K independent systems, all of size n. degree=0 disables the polynomial.
// applications counts column products, charged to the group leader.
cudaError_t block_minresidual(const System *systems, Solution *out, int n,
                              int k, int degree, bool share,
                              cudaStream_t stream);
} // namespace mosaic_ode::gpu
