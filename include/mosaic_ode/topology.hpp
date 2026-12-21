#pragma once
#include <cuda_runtime_api.h>
namespace mosaic_ode::gpu {
struct Cloud {
  int n, dim, generation, label[11];
  double x[11][4], score[11];
};
struct Schedule {
  int components, paths, representatives[11], valid;
  double birth, death;
};
// Observe an independent trial. Only the external solver can authorize
// publication.
cudaError_t observe(Cloud *trial, double radius, int capacity, Schedule *out,
                    cudaStream_t stream);
cudaError_t publish(Cloud *committed, const Cloud *trial, const Schedule *plan,
                    bool solver_accepted, double scaled_original_residual,
                    cudaStream_t stream);
} // namespace mosaic_ode::gpu
