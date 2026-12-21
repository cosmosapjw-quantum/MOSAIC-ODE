#pragma once
#include "mosaic_ode/c_api.h"
#include "mosaic_ode/topology.hpp"
namespace mosaic_ode::gpu {
struct Path {
  double x, y, lambda, min_alignment;
  int nodes;
  bool reached;
  mosaic_work_counters work;
};
// H=(x^2-lambda, y-x). Eliminate y exactly for the lifted fold.
cudaError_t fold(Path *out, int count, bool lift, double ds, int budget,
                 cudaStream_t stream);
Path resume_fold(Path partial, bool lift, double ds, int budget);
struct Roots {
  double x[3];
  int count;
  mosaic_work_counters work;
};
// Reduced equation x(x^2-lambda)=0. EESS representatives supply isolating
// intervals.
cudaError_t pitchfork(const Cloud *cloud, const Schedule *plan, double lambda,
                      Roots *out, cudaStream_t stream);
} // namespace mosaic_ode::gpu
