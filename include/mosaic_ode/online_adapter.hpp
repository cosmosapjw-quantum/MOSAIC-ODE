#pragma once
#include <cuda_runtime_api.h>
namespace mosaic_ode::gpu {
struct Adapter {
  float weight;
  unsigned long long last_step;
  unsigned rollbacks, streak, updates;
};
struct Trial {
  double previous, stiffness_h, local_error, tolerance;
  bool constraints, continuous;
};
struct Decision {
  float proposal;
  double corrected, residual;
  bool eligible;
};
// Train only from an externally accepted correction. Serialize writes on Learn,
// publish a snapshot or order readers with DeviceArena::handoff.
cudaError_t adapt(Adapter *state, unsigned long long accepted_step,
                  float feature, float correction, float rate,
                  cudaStream_t stream);
// Proposal and one FP64 correction for backward Euler y'=-k y, k>=0.
cudaError_t predict(const Adapter *state, const Trial *in, Decision *out, int n,
                    cudaStream_t stream);
} // namespace mosaic_ode::gpu
