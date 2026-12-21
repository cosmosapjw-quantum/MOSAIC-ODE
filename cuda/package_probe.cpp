#include "mosaic_ode/libtorch_runtime.hpp"

// Optional diagnostic symbol for the installed C++ companion. No context or
// allocation is needed to import the Python facade or use its CPU path.
extern "C" int mosaic_gpu_arena_probe() noexcept {
    using namespace mosaic_ode::gpu;
    try {
        DeviceArena arena(1, 1);
        auto view = arena.view(1, 1);
        if (!view || !arena.aliases_tensors(*view)) return 1;
        auto stream = arena.stream(Lane::Commit);
        if (cudaMemsetAsync(view->state, 0, sizeof(double), stream) != cudaSuccess) return 2;
        double scalar = 1;
        if (cudaMemcpyAsync(&scalar, view->state, sizeof scalar, cudaMemcpyDeviceToHost,
                            stream) != cudaSuccess) return 3;
        return cudaStreamSynchronize(stream) == cudaSuccess && scalar == 0 ? 0 : 4;
    } catch (...) {
        return 5;
    }
}
