#include "mosaic_ode/libtorch_runtime.hpp"
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <array>
#include <chrono>
#include <stdexcept>

namespace mosaic_ode::gpu {
namespace {
struct Event {
    cudaEvent_t handle{};
    Event() { C10_CUDA_CHECK(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming)); }
    ~Event() { cudaEventDestroy(handle); }
};
}

struct DeviceArena::Impl {
    std::size_t pitch, dim;
    std::array<c10::cuda::CUDAStream, 3> streams{
        c10::cuda::getStreamFromPool(), c10::cuda::getStreamFromPool(), c10::cuda::getStreamFromPool()};
    std::array<Event, 3> ready;
    at::Tensor state, residual, score, prev, atol, mask;

    Impl(int64_t n, int64_t d) : pitch(n), dim(d) {
        const auto opts = at::TensorOptions().device(at::kCUDA).dtype(at::kDouble);
        state = at::empty({d, n}, opts);
        residual = at::empty({d, n}, opts);
        score = at::empty({n}, opts);
        prev = at::empty({d}, opts);
        atol = at::empty({d}, opts);
        mask = at::empty({n}, opts.dtype(at::kByte));
        // Protect reuse of cached allocations from the allocating stream.
        const auto origin = c10::cuda::getCurrentCUDAStream();
        C10_CUDA_CHECK(cudaEventRecord(ready[0].handle, origin));
        for (auto stream : streams) C10_CUDA_CHECK(cudaStreamWaitEvent(stream, ready[0].handle, 0));
    }

    ~Impl() {
        for (auto stream : streams) cudaStreamSynchronize(stream);
    }
};

DeviceArena::DeviceArena(std::size_t n, std::size_t d) {
    if (!n || !d || n > 256 || d > 4096) throw std::invalid_argument("arena dimensions");
    impl_ = std::make_unique<Impl>(n, d);
}
DeviceArena::~DeviceArena() = default;

std::optional<StridedCandidateView> DeviceArena::view(std::size_t n, std::size_t d) const noexcept {
    auto &a = *impl_;
    if (!n || !d || n > a.pitch || d > a.dim) return {};
    return StridedCandidateView{a.state.data_ptr<double>(), a.residual.data_ptr<double>(),
        a.score.data_ptr<double>(), a.prev.data_ptr<double>(), a.atol.data_ptr<double>(),
        a.mask.data_ptr<unsigned char>(), n, d, a.pitch};
}
bool DeviceArena::aliases_tensors(const StridedCandidateView &v) const {
    const auto own = view(v.count, v.dimension);
    return own && own->state == v.state && own->residual == v.residual && own->score == v.score &&
        own->previous == v.previous && own->atol == v.atol && own->active == v.active &&
        v.pitch == static_cast<std::size_t>(impl_->state.stride(0));
}
cudaStream_t DeviceArena::stream(Lane lane) const {
    return impl_->streams.at(static_cast<unsigned>(lane)).stream();
}
void DeviceArena::handoff(Lane src, Lane dst) {
    const auto event = impl_->ready.at(static_cast<unsigned>(src)).handle;
    C10_CUDA_CHECK(cudaEventRecord(event, stream(src)));
    C10_CUDA_CHECK(cudaStreamWaitEvent(stream(dst), event, 0));
}
void DeviceArena::synchronize(Lane lane, mosaic_work_counters &work) {
    using namespace std::chrono;
    const auto start = steady_clock::now();
    const auto err = cudaStreamSynchronize(stream(lane));
    work.cuda_sync_ns += duration_cast<nanoseconds>(steady_clock::now() - start).count();
    C10_CUDA_CHECK(err);
}
} // namespace mosaic_ode::gpu
