#include "mosaic_ode/shared_krylov.hpp"
#include <cuda_runtime.h>
namespace mosaic_ode::gpu {
namespace {
__device__ bool compatible(const System &a, const System &b, int n) {
  if (a.component != b.component || a.component < 0)
    return false;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      if (a.a[i][j] != b.a[i][j])
        return false;
  return true;
}
__device__ void apply(const System &s, int n, const double *v, double *w,
                      int &calls) {
  ++calls;
  for (int i = 0; i < n; i++) {
    w[i] = 0;
    for (int j = 0; j < n; j++)
      w[i] += s.a[i][j] * v[j];
  }
}
// q(t)=t^d, q(1)=1. Conservatively bound ||I-A p(I-A)||_inf by ||I-A||_inf^d.
__device__ double bound(const System &s, int n, int degree) {
  double norm = 0;
  for (int i = 0; i < n; i++) {
    double row = 0;
    for (int j = 0; j < n; j++)
      row += fabs((i == j) - s.a[i][j]);
    if (!isfinite(row))
      return INFINITY;
    norm = fmax(norm, row);
  }
  double result = 1;
  for (int i = 0; i < degree; i++)
    result *= norm;
  return result;
}
__device__ double dot(const double *a, const double *b, int n) {
  double r = 0;
  for (int i = 0; i < n; i++)
    r += a[i] * b[i];
  return r;
}
// Incremental QR of A times the block search basis. Store Z with A Z = Q.
// Project every column onto the same image basis, deflating dependent RHS.
__global__ void solve(const System *systems, Solution *out, int n, int k,
                      int degree, bool share) {
  int lead = threadIdx.x;
  if (lead >= k)
    return;
  auto &op = systems[lead];
  int members[max_rhs], count = 0;
  for (int j = 0; j < k; j++)
    if (j == lead || (share && compatible(op, systems[j], n))) {
      if (j < lead)
        return;
      members[count++] = j;
    }
  double z[max_dim][max_dim], q[max_dim][max_dim], r[max_rhs][max_dim],
      tmp[max_dim];
  double defect = bound(op, n, degree);
  bool poly = degree && defect < 1;
  for (int t = 0; t < count; t++) {
    int j = members[t];
    out[j] = {};
    out[j].group = lead;
    out[j].defect = defect;
    out[j].abstained = degree && !poly;
    for (int i = 0; i < n; i++)
      r[t][i] = systems[j].b[i];
  }
  auto &calls = out[lead].applications;
  int rank = 0;
  for (int step = 0; step < n && rank < n; step++) {
    int old = rank;
    for (int t = 0; t < count && rank < n; t++) {
      if (dot(r[t], r[t], n) <= 1e-24)
        continue;
      double *v = z[rank], *w = q[rank];
      for (int i = 0; i < n; i++)
        v[i] = r[t][i];
      if (poly)
        for (int d = 1; d < degree; d++) {
          apply(op, n, v, tmp, calls);
          for (int i = 0; i < n; i++)
            v[i] = r[t][i] + (v[i] - tmp[i]);
        }
      apply(op, n, v, w, calls);
      for (int pass = 0; pass < 2; pass++)
        for (int j = 0; j < rank; j++) {
          double a = dot(q[j], w, n);
          for (int i = 0; i < n; i++) {
            w[i] -= a * q[j][i];
            v[i] -= a * z[j][i];
          }
        }
      double norm = sqrt(dot(w, w, n));
      if (!(norm > 1e-15 && isfinite(norm)))
        continue;
      for (int i = 0; i < n; i++) {
        w[i] /= norm;
        v[i] /= norm;
      }
      rank++;
      for (int j = 0; j < count; j++) {
        double a = dot(w, r[j], n);
        for (int i = 0; i < n; i++) {
          out[members[j]].x[i] += a * v[i];
          r[j][i] -= a * w[i];
        }
      }
    }
    if (rank == old)
      break;
    out[lead].iterations = rank;
  }
  for (int t = 0; t < count; t++) {
    int j = members[t];
    apply(systems[j], n, out[j].x, tmp, calls);
    double norm = 0;
    for (int i = 0; i < n; i++)
      norm = hypot(norm, tmp[i] - systems[j].b[i]);
    out[j].residual = norm;
    out[j].converged = norm <= 1e-11;
  }
}
} // namespace
cudaError_t block_minresidual(const System *s, Solution *out, int n, int k,
                              int d, bool share, cudaStream_t stream) {
  if (!s || !out || n < 1 || n > max_dim || k < 1 || k > max_rhs || d < 0 ||
      d > 8)
    return cudaErrorInvalidValue;
  solve<<<1, 32, 0, stream>>>(s, out, n, k, d, share);
  return cudaGetLastError();
}
} // namespace mosaic_ode::gpu
