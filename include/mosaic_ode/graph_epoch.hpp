#pragma once
#include <cuda_runtime_api.h>
namespace mosaic_ode::gpu {
struct Epoch {
  double t, y, h, rate, atol;
  unsigned attempts, accepted, mask;
};
// Fixed device address for the lifetime of the graph. Submit serially and
// synchronize before destroying the graph or freeing the binding.
class GraphEpoch {
  Epoch *bound;
  cudaGraphExec_t exec{};
  unsigned limit;

public:
  GraphEpoch(Epoch *state, unsigned budget);
  ~GraphEpoch();
  GraphEpoch(const GraphEpoch &) = delete;
  GraphEpoch &operator=(const GraphEpoch &) = delete;
  bool available() const { return exec != nullptr; }
  cudaError_t run(Epoch *state, bool allow_graph, cudaStream_t stream,
                  unsigned &launches);
};
} // namespace mosaic_ode::gpu
