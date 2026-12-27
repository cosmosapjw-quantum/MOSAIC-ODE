#include "mosaic_ode/graph_epoch.hpp"
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <stdexcept>
namespace mosaic_ode::gpu {
namespace {
bool cuda_graph_env_disabled() noexcept {
  const char *v = std::getenv("MOSAIC_DISABLE_CUDA_GRAPH");
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}
#if CUDART_VERSION >= 12040
using EpochHandle = cudaGraphConditionalHandle;
#else
using EpochHandle = unsigned long long;
#endif
__global__ void advance(Epoch *state, unsigned limit, EpochHandle handle,
                        bool graph) {
  Epoch &e = *state;
  if (e.attempts < limit) {
    double z = e.h * e.rate, full = e.y / (1 + z), mid = e.y / (1 + .5 * z),
           end = mid / (1 + .5 * z);
    double r1 = (mid - e.y) + .5 * z * mid, r2 = (end - mid) + .5 * z * end;
    double next = e.t + e.h;
    if (e.h > 0 && e.rate >= 0 && isfinite(next) && next > e.t &&
        isfinite(e.atol) && e.atol > 0 && fabs(full - end) <= e.atol &&
        fabs(r1) <= e.atol && fabs(r2) <= e.atol) {
      e.y = end;
      e.t = next;
      ++e.accepted;
      e.mask |= 1u << e.attempts;
    } else
      e.h *= .5;
    ++e.attempts;
  }
#if CUDART_VERSION >= 12040
  if (graph)
    cudaGraphSetConditional(handle, e.attempts < limit);
#endif
}
} // namespace
GraphEpoch::GraphEpoch(Epoch *s, unsigned budget) : bound(s), limit(budget) {
  if (!s || limit < 1 || limit > 16)
    throw std::invalid_argument("epoch limits");
  if (cuda_graph_env_disabled())
    return;
#if CUDART_VERSION >= 12040
  cudaGraph_t graph{};
  if (cudaGraphCreate(&graph, 0) != cudaSuccess)
    return;
  cudaGraphConditionalHandle h{};
  cudaGraphNode_t loop{}, step{};
  cudaGraphNodeParams p{};
  p.type = cudaGraphNodeTypeConditional;
  p.conditional.type = cudaGraphCondTypeWhile;
  p.conditional.size = 1;
  bool use = true;
  void *args[] = {&bound, &limit, &h, &use};
  cudaKernelNodeParams body{};
  body.func = reinterpret_cast<void *>(advance);
  body.gridDim = dim3(1);
  body.blockDim = dim3(1);
  body.kernelParams = args;
  if (cudaGraphConditionalHandleCreate(
          &h, graph, 1, cudaGraphCondAssignDefault) == cudaSuccess) {
    p.conditional.handle = h;
    if (cudaGraphAddNode(&loop, graph, nullptr, nullptr, 0, &p) ==
            cudaSuccess &&
        cudaGraphAddKernelNode(&step, p.conditional.phGraph_out[0], nullptr, 0,
                               &body) == cudaSuccess) {
      if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess)
        exec = nullptr;
    }
  }
  cudaGraphDestroy(graph);
#endif
}
GraphEpoch::~GraphEpoch() {
  if (exec)
    cudaGraphExecDestroy(exec);
}
cudaError_t GraphEpoch::run(Epoch *s, bool allowed, cudaStream_t stream,
                            unsigned &calls) {
  calls = 0;
  if (!s)
    return cudaErrorInvalidValue;
  if (allowed && !cuda_graph_env_disabled() && s == bound && exec) {
    calls = 1;
    return cudaGraphLaunch(exec, stream);
  }
  for (unsigned i = 0; i < limit; i++) {
    advance<<<1, 1, 0, stream>>>(s, limit, 0, false);
    ++calls;
    auto err = cudaGetLastError();
    if (err != cudaSuccess)
      return err;
  }
  return cudaSuccess;
}
} // namespace mosaic_ode::gpu
