// Negative control. No MOSAIC, cudart, kernel modules or solver allocation.
// c++ -std=c++20 -O3 -I/usr/local/cuda/include benchmarks/s06_primary_context.cpp -lcuda -o context
#include <cuda.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

using Clock = std::chrono::steady_clock;

static void check(CUresult code, const char *where) {
    if (code != CUDA_SUCCESS) {
        std::fprintf(stderr, "%s returned %d\n", where, static_cast<int>(code));
        std::exit(1);
    }
}

static long long ns(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
}

int main() {
    CUdevice dev{};
    CUcontext ctx{};
    CUstream stream{};
    unsigned flags = 0;
    int active = -1;
    auto t0 = Clock::now();
    check(cuInit(0), "cuInit");
    auto t1 = Clock::now();
    check(cuDeviceGet(&dev, 0), "get");
    check(cuDevicePrimaryCtxGetState(dev, &flags, &active), "state");
    auto t2 = Clock::now();
    if (active != 0) return 2;
    check(cuDevicePrimaryCtxRetain(&ctx, dev), "retain");
    auto t3 = Clock::now();
    check(cuCtxSetCurrent(ctx), "bind");
    auto t4 = Clock::now();
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "stream");
    auto t5 = Clock::now();
    check(cuStreamDestroy(stream), "destroy");
    check(cuCtxSetCurrent(nullptr), "unbind");
    check(cuDevicePrimaryCtxRelease(dev), "release");
    auto t6 = Clock::now();
    std::printf("{\"active_before\":%d,\"flags\":%u,\"init\":%lld,\"get\":%lld,"
                "\"retain\":%lld,\"bind\":%lld,\"stream\":%lld,\"release\":%lld,"
                "\"to_stream\":%lld}\n", active, flags, ns(t0,t1), ns(t1,t2),
                ns(t2,t3), ns(t3,t4), ns(t4,t5), ns(t5,t6), ns(t0,t5));
}
