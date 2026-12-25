#include "mosaic_ode/nd_shadow_probe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mosaic_ode::gpu {
namespace {

constexpr int kBlockSize = 256;
constexpr int kMaxBlocks = 256;
constexpr int kNumPartials = 9;

void check_cuda(cudaError_t rc) {
    if (rc != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(rc));
    }
}

__device__ __forceinline__ double warp_reduce_sum(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Coalesced 9-component FP64 Rayleigh + orthonormality reduction over [v1, w1, v2, w2].
// Compiled with --fmad=false for strict FP64 parity with host reference.
__global__ void nd_rayleigh_reduce_kernel(
    const double *__restrict__ packed,
    std::size_t dim,
    int blocks,
    double *__restrict__ partials) {
    const double *v1 = packed;
    const double *w1 = packed + dim;
    const double *v2 = packed + 2u * dim;
    const double *w2 = packed + 3u * dim;

    double s0 = 0.0;  // <v1, w1>
    double s1 = 0.0;  // <v2, w1>
    double s2 = 0.0;  // <v1, w2>
    double s3 = 0.0;  // <v2, w2>
    double s4 = 0.0;  // ||w1||^2
    double s5 = 0.0;  // ||w2||^2
    double s6 = 0.0;  // <v1, v1>
    double s7 = 0.0;  // <v2, v2>
    double s8 = 0.0;  // <v1, v2>

    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < dim;
         i += stride) {
        const double x1 = v1[i];
        const double y1 = w1[i];
        const double x2 = v2[i];
        const double y2 = w2[i];
        if (!isfinite(x1) || !isfinite(y1) || !isfinite(x2) || !isfinite(y2)) {
            s0 = __longlong_as_double(0x7ff8000000000000LL);
        } else {
            s0 += x1 * y1;
            s1 += x2 * y1;
            s2 += x1 * y2;
            s3 += x2 * y2;
            s4 += y1 * y1;
            s5 += y2 * y2;
            s6 += x1 * x1;
            s7 += x2 * x2;
            s8 += x1 * x2;
        }
    }

    s0 = warp_reduce_sum(s0);
    s1 = warp_reduce_sum(s1);
    s2 = warp_reduce_sum(s2);
    s3 = warp_reduce_sum(s3);
    s4 = warp_reduce_sum(s4);
    s5 = warp_reduce_sum(s5);
    s6 = warp_reduce_sum(s6);
    s7 = warp_reduce_sum(s7);
    s8 = warp_reduce_sum(s8);

    __shared__ double smem[kNumPartials][kBlockSize / 32];
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    if (lane == 0) {
        smem[0][warp] = s0;
        smem[1][warp] = s1;
        smem[2][warp] = s2;
        smem[3][warp] = s3;
        smem[4][warp] = s4;
        smem[5][warp] = s5;
        smem[6][warp] = s6;
        smem[7][warp] = s7;
        smem[8][warp] = s8;
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int kNumWarps = kBlockSize / 32;
        s0 = (lane < kNumWarps) ? smem[0][lane] : 0.0;
        s1 = (lane < kNumWarps) ? smem[1][lane] : 0.0;
        s2 = (lane < kNumWarps) ? smem[2][lane] : 0.0;
        s3 = (lane < kNumWarps) ? smem[3][lane] : 0.0;
        s4 = (lane < kNumWarps) ? smem[4][lane] : 0.0;
        s5 = (lane < kNumWarps) ? smem[5][lane] : 0.0;
        s6 = (lane < kNumWarps) ? smem[6][lane] : 0.0;
        s7 = (lane < kNumWarps) ? smem[7][lane] : 0.0;
        s8 = (lane < kNumWarps) ? smem[8][lane] : 0.0;

        s0 = warp_reduce_sum(s0);
        s1 = warp_reduce_sum(s1);
        s2 = warp_reduce_sum(s2);
        s3 = warp_reduce_sum(s3);
        s4 = warp_reduce_sum(s4);
        s5 = warp_reduce_sum(s5);
        s6 = warp_reduce_sum(s6);
        s7 = warp_reduce_sum(s7);
        s8 = warp_reduce_sum(s8);

        if (lane == 0) {
            const int b = static_cast<int>(blockIdx.x);
            partials[0 * blocks + b] = s0;
            partials[1 * blocks + b] = s1;
            partials[2 * blocks + b] = s2;
            partials[3 * blocks + b] = s3;
            partials[4 * blocks + b] = s4;
            partials[5 * blocks + b] = s5;
            partials[6 * blocks + b] = s6;
            partials[7 * blocks + b] = s7;
            partials[8 * blocks + b] = s8;
        }
    }
}

__global__ void nd_rayleigh_classify_kernel(
    const double *__restrict__ partials,
    int blocks,
    std::size_t dim,
    double window,
    NdProbeOutput *__restrict__ out) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    double b00 = 0.0, b10 = 0.0, b01 = 0.0, b11 = 0.0;
    double n1_sq = 0.0, n2_sq = 0.0;
    double g00 = 0.0, g11 = 0.0, g01 = 0.0;
    for (int b = lane; b < blocks; b += 32) {
        b00 += partials[0 * blocks + b];
        b10 += partials[1 * blocks + b];
        b01 += partials[2 * blocks + b];
        b11 += partials[3 * blocks + b];
        n1_sq += partials[4 * blocks + b];
        n2_sq += partials[5 * blocks + b];
        g00 += partials[6 * blocks + b];
        g11 += partials[7 * blocks + b];
        g01 += partials[8 * blocks + b];
    }
    b00 = warp_reduce_sum(b00);
    b10 = warp_reduce_sum(b10);
    b01 = warp_reduce_sum(b01);
    b11 = warp_reduce_sum(b11);
    n1_sq = warp_reduce_sum(n1_sq);
    n2_sq = warp_reduce_sum(n2_sq);
    g00 = warp_reduce_sum(g00);
    g11 = warp_reduce_sum(g11);
    g01 = warp_reduce_sum(g01);

    if (lane != 0) return;

    const double qnan = __longlong_as_double(0x7ff8000000000000LL);
    out->reserved = 0;
    if (!(window > 0.0) || !isfinite(window) ||
        !isfinite(b00) || !isfinite(b10) || !isfinite(b01) ||
        !isfinite(b11) || !isfinite(n1_sq) || !isfinite(n2_sq) ||
        !isfinite(g00) || !isfinite(g11) || !isfinite(g01)) {
        out->nonnorm_res = qnan;
        out->regime = static_cast<int>(Regime::Invalid);
        return;
    }

    // Reject unnormalized or non-orthogonal probe vectors on device.
    if (dim == 1u) {
        if (fabs(g00 - 1.0) > 1.0e-6 || fabs(g11) > 1.0e-12) {
            out->nonnorm_res = qnan;
            out->regime = static_cast<int>(Regime::Invalid);
            return;
        }
        const double nr = sqrt(fmax(0.0, n1_sq - b00 * b00));
        const double decay = -b00;
        out->nonnorm_res = nr;
        out->regime = static_cast<int>(
            (decay * window > 24.0 || nr * window > 24.0) ? Regime::Stiff : Regime::Nonstiff);
        return;
    }

    if (fabs(g00 - 1.0) > 1.0e-6 || fabs(g11 - 1.0) > 1.0e-6 || fabs(g01) > 1.0e-6) {
        out->nonnorm_res = qnan;
        out->regime = static_cast<int>(Regime::Invalid);
        return;
    }

    const double nr = sqrt(fmax(
        0.0, (n1_sq - b00 * b00 - b10 * b10) + (n2_sq - b01 * b01 - b11 * b11)));
    out->nonnorm_res = nr;

    // Conservative orthogonal-residual gate before Oscillatory classification
    // so a coupled oscillatory + strongly stiff orthogonal mode is not masked.
    if (nr * window > 24.0) {
        out->regime = static_cast<int>(Regime::Stiff);
        return;
    }

    const double scale =
        fmax(fmax(fabs(b00), fabs(b01)), fmax(fabs(b10), fabs(b11)));
    if (scale == 0.0) {
        out->regime = static_cast<int>(Regime::Nonstiff);
        return;
    }

    const double trace = (b00 / scale + b11 / scale) * 0.5;
    const double diff = (b00 / scale - b11 / scale) * 0.5;
    const double discr = diff * diff + (b01 / scale) * (b10 / scale);
    if (discr < 0.0 && -discr > trace * trace) {
        out->regime = static_cast<int>(Regime::Oscillatory);
        return;
    }

    // Match shadow_regime_probe.cu sign convention (-lambda_min * window > 24).
    const double decay = (sqrt(fmax(0.0, discr)) - trace) * scale;
    out->regime = static_cast<int>(
        (decay * window > 24.0) ? Regime::Stiff : Regime::Nonstiff);
}

struct NdSlot {
    double *host_in{};
    double *device_in{};
    double *device_partials{};
    NdProbeOutput *host_out{};
    NdProbeOutput *device_out{};
    cudaEvent_t event{};
    uint64_t generation{};
    bool pending{};

    ~NdSlot() {
        if (event != nullptr) cudaEventDestroy(event);
        if (device_out != nullptr) cudaFree(device_out);
        if (host_out != nullptr) cudaFreeHost(host_out);
        if (device_partials != nullptr) cudaFree(device_partials);
        if (device_in != nullptr) cudaFree(device_in);
        if (host_in != nullptr) cudaFreeHost(host_in);
    }
};

void add_elapsed_ns(std::chrono::steady_clock::time_point start, mosaic_work_counters &work) noexcept {
    const auto end = std::chrono::steady_clock::now();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    if (ns > 0) {
        work.cuda_sync_ns += static_cast<std::uint64_t>(ns);
    }
}

}  // namespace

struct NdShadowProbe::Impl {
    std::size_t max_dim{};
    int max_blocks{};
    cudaStream_t stream{};
    bool owns_stream{};
    NdSlot slots[MOSAIC_ND_SHADOW_PROBE_MAX_SLOTS]{};
    int attempts{};

    ~Impl() {
        for (auto &s : slots) {
            if (s.pending && s.event != nullptr) {
                cudaEventSynchronize(s.event);
                s.pending = false;
            }
        }
        if (owns_stream && stream != nullptr) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

NdShadowProbe::NdShadowProbe(std::size_t max_dim, cudaStream_t external_stream)
    : impl_(new Impl) {
    if (max_dim == 0u || max_dim > MOSAIC_ND_SHADOW_PROBE_MAX_DIM) {
        throw std::invalid_argument("NdShadowProbe max_dim must be in [1, 65536]");
    }
    impl_->max_dim = max_dim;
    impl_->max_blocks = static_cast<int>(
        std::min<std::size_t>(kMaxBlocks, (max_dim + kBlockSize - 1u) / kBlockSize));
    if (external_stream == nullptr) {
        check_cuda(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));
        impl_->owns_stream = true;
    } else {
        impl_->stream = external_stream;
        impl_->owns_stream = false;
    }

    const std::size_t vec_bytes = 4u * max_dim * sizeof(double);
    const std::size_t part_bytes =
        static_cast<std::size_t>(impl_->max_blocks) * kNumPartials * sizeof(double);
    for (auto &s : impl_->slots) {
        check_cuda(cudaMallocHost(reinterpret_cast<void **>(&s.host_in), vec_bytes));
        check_cuda(cudaMalloc(reinterpret_cast<void **>(&s.device_in), vec_bytes));
        check_cuda(cudaMalloc(reinterpret_cast<void **>(&s.device_partials), part_bytes));
        check_cuda(cudaMallocHost(reinterpret_cast<void **>(&s.host_out), sizeof(NdProbeOutput)));
        check_cuda(cudaMalloc(reinterpret_cast<void **>(&s.device_out), sizeof(NdProbeOutput)));
        check_cuda(cudaEventCreateWithFlags(&s.event, cudaEventDisableTiming));
    }
}

NdShadowProbe::~NdShadowProbe() = default;

std::size_t NdShadowProbe::max_dim() const noexcept {
    return impl_->max_dim;
}

cudaStream_t NdShadowProbe::stream() const noexcept {
    return impl_->stream;
}

bool NdShadowProbe::has_free_slot() const noexcept {
    if (impl_->attempts >= static_cast<int>(MOSAIC_ND_SHADOW_PROBE_MAX_LAUNCHES)) {
        return false;
    }
    for (const auto &s : impl_->slots) {
        if (!s.pending) return true;
    }
    return false;
}

mosaic_status NdShadowProbe::submit_jvp_sample(
    const mosaic_capabilities_result_v2 &caps,
    std::size_t dim,
    const double *v1,
    const double *w1,
    const double *v2,
    const double *w2,
    double window,
    uint64_t generation,
    uint64_t &remaining_attempts,
    mosaic_work_counters &work,
    bool &out_submitted) noexcept {
    out_submitted = false;
    if (dim == 0u || dim > impl_->max_dim ||
        v1 == nullptr || w1 == nullptr || v2 == nullptr || w2 == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (caps.status != MOSAIC_OK || !caps.shadow_probe_eligible || !caps.gpu_cowork_eligible ||
        caps.eligible_route_mask == 0u || remaining_attempts == 0u ||
        impl_->attempts >= static_cast<int>(MOSAIC_ND_SHADOW_PROBE_MAX_LAUNCHES)) {
        return MOSAIC_OK;
    }

    for (auto &s : impl_->slots) {
        if (s.pending) continue;

        const std::size_t slice_bytes = dim * sizeof(double);
        std::memcpy(s.host_in, v1, slice_bytes);
        std::memcpy(s.host_in + dim, w1, slice_bytes);
        std::memcpy(s.host_in + 2u * dim, v2, slice_bytes);
        std::memcpy(s.host_in + 3u * dim, w2, slice_bytes);

        const std::size_t h2d_bytes = 4u * slice_bytes;
        const int blocks = static_cast<int>(
            std::min<std::size_t>(impl_->max_blocks, (dim + kBlockSize - 1u) / kBlockSize));

        bool started_async = false;
        bool launched_kernel = false;
        auto drain_on_error = [&]() noexcept {
            if (started_async) {
                const auto sync_start = std::chrono::steady_clock::now();
                (void)cudaStreamSynchronize(impl_->stream);
                add_elapsed_ns(sync_start, work);
            }
            if (launched_kernel) {
                ++impl_->attempts;
                --remaining_attempts;
            }
            s.pending = false;
        };

        started_async = true;
        cudaError_t rc = cudaMemcpyAsync(
            s.device_in, s.host_in, h2d_bytes, cudaMemcpyHostToDevice, impl_->stream);
        if (rc != cudaSuccess) {
            drain_on_error();
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_h2d_bytes += static_cast<std::uint64_t>(h2d_bytes);

        nd_rayleigh_reduce_kernel<<<blocks, kBlockSize, 0, impl_->stream>>>(
            s.device_in, dim, blocks, s.device_partials);
        launched_kernel = true;
        work.cuda_kernel_launches += 1u;
        rc = cudaGetLastError();
        if (rc != cudaSuccess) {
            drain_on_error();
            return MOSAIC_INTERNAL_ERROR;
        }

        nd_rayleigh_classify_kernel<<<1, 32, 0, impl_->stream>>>(
            s.device_partials, blocks, dim, window, s.device_out);
        work.cuda_kernel_launches += 1u;
        rc = cudaGetLastError();
        if (rc != cudaSuccess) {
            drain_on_error();
            return MOSAIC_INTERNAL_ERROR;
        }

        rc = cudaMemcpyAsync(
            s.host_out, s.device_out, sizeof(NdProbeOutput), cudaMemcpyDeviceToHost, impl_->stream);
        if (rc != cudaSuccess) {
            drain_on_error();
            return MOSAIC_INTERNAL_ERROR;
        }
        work.cuda_d2h_bytes += static_cast<std::uint64_t>(sizeof(NdProbeOutput));

        rc = cudaEventRecord(s.event, impl_->stream);
        if (rc != cudaSuccess) {
            drain_on_error();
            return MOSAIC_INTERNAL_ERROR;
        }

        s.generation = generation;
        s.pending = true;
        ++impl_->attempts;
        --remaining_attempts;
        out_submitted = true;
        return MOSAIC_OK;
    }
    return MOSAIC_OK;
}

mosaic_status NdShadowProbe::poll(
    uint64_t generation,
    mosaic_work_counters &work,
    std::optional<NdProbeResult> &out_result) noexcept {
    out_result.reset();
    for (auto &s : impl_->slots) {
        if (!s.pending) continue;
        const cudaError_t rc = cudaEventQuery(s.event);
        if (rc == cudaErrorNotReady) continue;
        if (rc != cudaSuccess) return MOSAIC_INTERNAL_ERROR;
        s.pending = false;

        if (s.generation != generation) {
            ++work.shadow_probes_discarded;
            continue;
        }
        const int r = s.host_out->regime;
        const Regime reg = (r >= static_cast<int>(Regime::Invalid) &&
                            r <= static_cast<int>(Regime::Oscillatory))
                               ? static_cast<Regime>(r)
                               : Regime::Invalid;
        if (reg == Regime::Invalid) {
            ++work.shadow_probes_discarded;
        }
        out_result = NdProbeResult{reg, s.host_out->nonnorm_res};
        return MOSAIC_OK;
    }
    return MOSAIC_OK;
}

mosaic_status NdShadowProbe::finish(mosaic_work_counters &work) noexcept {
    mosaic_status first_err = MOSAIC_OK;
    for (auto &s : impl_->slots) {
        if (!s.pending) continue;
        const auto start = std::chrono::steady_clock::now();
        const cudaError_t rc = cudaEventSynchronize(s.event);
        add_elapsed_ns(start, work);
        s.pending = false;
        ++work.shadow_probes_discarded;
        if (rc != cudaSuccess && first_err == MOSAIC_OK) {
            first_err = MOSAIC_INTERNAL_ERROR;
        }
    }
    return first_err;
}

}  // namespace mosaic_ode::gpu
