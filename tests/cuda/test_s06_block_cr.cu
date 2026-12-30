// Standalone CUDA test, no companion library or timing claims.
// nvcc -std=c++20 --fmad=false -arch=sm_86 -Icuda -Iinclude tests/cuda/test_s06_block_cr.cu -o /tmp/s06_cr
#include <cuda_runtime.h>
#include "pde_workspace_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef MOSAIC_S06_HYBRID
#define MOSAIC_S06_HYBRID 1
#endif
namespace mosaic_ode::gpu {
namespace {
#include "s06_block_cr.cuh"

using s06_cr::Pair;
constexpr int max_rows = 512;
constexpr int solves = 8;

struct Data {
    Mat2 l[max_rows], d[max_rows], u[max_rows];
    Pair f[solves*max_rows], out[solves*max_rows];
    int vote[max_rows];
};

__device__ __forceinline__ void exercise(
    int n, Data *data, Mat2 *a, Mat2 *b, Mat2 *mem, double *x, double *y) {
    const int i = static_cast<int>(threadIdx.x);
    const bool live = i < n;
    Mat2 di{};
    int invalid = !s06_cr::selected(n) || (live && !mat2_invert(data->d[i], di));
    if (__syncthreads_or(invalid)) {
        data->vote[i] = -1;  // must not count an invalid input as a Schur rejection
        return;
    }
    const int failed = s06_cr::factor(i, n,
        live ? data->l[i] : Mat2{}, live ? data->d[i] : Mat2{},
        live ? data->u[i] : Mat2{}, di, mem, mem+n, mem+2*n, a, b);
    data->vote[i] = failed ? 1 : 0;
    if (failed) return;
    for (int j = 0; j < solves; ++j) {
        const int k = j*n + i;
        const Pair v = live ? data->f[k] : Pair{};
        const Pair z = s06_cr::solve(i, n, v, x, y, mem+2*n, a, b);
        if (live) data->out[k] = z;
        __syncthreads();  // every row consumed before the next RHS
    }
}

__global__ void static_cr(Data *data, Mat2 *a, Mat2 *b) {
    __shared__ Mat2 mem[3*128];
    __shared__ double x[128], y[128];
    exercise(128, data, a, b, mem, x, y);
}

__launch_bounds__(512, 1)
__global__ void dynamic_cr(Data *data, Mat2 *a, Mat2 *b) {
    extern __shared__ Mat2 arena[];
    // Same aliasing as the dynamic production kernel. The inverse array survives.
    exercise(512, data, a, b, arena, reinterpret_cast<double *>(arena),
             reinterpret_cast<double *>(arena+512));
}

void check(cudaError_t status, const char *call) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(call) + " " + cudaGetErrorString(status));
}
#define S06_CHECK(call) check((call), #call)

// Build each row in extended precision independently of the device helpers.
Pair product(const Data &s, const Pair *v, int i, int n) {
    long double p = 0, q = 0;
    const auto accum = [&](const Mat2 &m, Pair z) {
        p += static_cast<long double>(m.a00)*z.x + static_cast<long double>(m.a01)*z.y;
        q += static_cast<long double>(m.a10)*z.x + static_cast<long double>(m.a11)*z.y;
    };
    if (i > 0) accum(s.l[i], v[i-1]);
    accum(s.d[i], v[i]);
    if (i+1 < n) accum(s.u[i], v[i+1]);
    return {static_cast<double>(p), static_cast<double>(q)};
}

void run(int n, bool singular) {
    const int width = n == 128 ? 256 : 512;
    auto host = std::make_unique<Data>();
    Data &s = *host;
    std::fill_n(s.vote, max_rows, -2);
    std::vector<Pair> exact(solves*n);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < n; ++i) {
        // Strictly diagonally dominant, noncommuting 2x2 couplings.
        const double r = (i%19)/32.;
        s.l[i] = i == 0 ? Mat2{} : Mat2{-.34, .19+r, -.22, .17};
        s.d[i] = {4.+r, -.45, .29+r, 5.-r};
        s.u[i] = i+1 == n ? Mat2{} : Mat2{.26-r, -.33, .15, -.23};
    }
    if (singular) {
        // Row 1 equals 49 times row 0. Every original diagonal is invertible.
        s.d[0] = s.d[1] = {49.,0.,0.,49.};
        s.u[0] = {1.,0.,0.,1.};
        s.l[1] = {2401.,0.,0.,2401.};
        s.l[2] = s.u[1] = Mat2{};
    }
    for (int k = 0; k < solves*n; ++k) {
        exact[k] = {std::sin(.37*(k+1)), std::cos(.73*(k+2))};
        s.out[k] = {nan, nan};
    }
    for (int j = 0; j < solves; ++j) {
        for (int i = 0; i < n; ++i)
            s.f[j*n+i] = product(s, exact.data()+j*n, i, n);
        if (singular) {
            s.f[j*n] = {1.,0.};
            s.f[j*n+1] = {0.,0.};
        }
    }
    Data *dev = nullptr;
    Mat2 *factors = nullptr;
    const int count = n*(n == 128 ? 7 : 9);
    S06_CHECK(cudaMalloc(&dev, sizeof(Data)));
    try {
        S06_CHECK(cudaMalloc(&factors, 2*count*sizeof(Mat2)));
        S06_CHECK(cudaMemcpy(dev, host.get(), sizeof(Data), cudaMemcpyHostToDevice));
        if (n == 128) {
            static_cr<<<1,256>>>(dev, factors, factors+count);
        } else {
            constexpr int bytes = 3*512*sizeof(Mat2);
            S06_CHECK(cudaFuncSetAttribute(dynamic_cr, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
            dynamic_cr<<<1,512,bytes>>>(dev, factors, factors+count);
        }
        S06_CHECK(cudaGetLastError());
        S06_CHECK(cudaDeviceSynchronize());
        S06_CHECK(cudaMemcpy(host.get(), dev, sizeof(Data), cudaMemcpyDeviceToHost));
    } catch (...) {
        if (factors) (void)cudaFree(factors);
        (void)cudaFree(dev);
        throw;
    }
    const auto fc = cudaFree(factors);
    const auto dc = cudaFree(dev);
    S06_CHECK(fc);
    S06_CHECK(dc);
    for (int i = 0; i < width; ++i)
        if (s.vote[i] != static_cast<int>(singular)) throw std::runtime_error("unexpected pivot vote");
    if (singular) {
        for (int k = 0; k < n*solves; ++k)
            if (!std::isnan(s.out[k].x) || !std::isnan(s.out[k].y))
                throw std::runtime_error("failed pivot published a solution");
        std::printf("nb=%d cancellation_rejected=yes participants=%d\n", n, width);
        return;
    }
    double error = 0., residual = 0.;
    for (int k = 0; k < n*solves; ++k) {
        const Pair v = s.out[k];
        const Pair q = product(s, s.out+(k/n)*n, k%n, n);
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(q.x) || !std::isfinite(q.y))
            throw std::runtime_error("nonfinite output or residual");
        error = std::max({error, std::abs(v.x-exact[k].x), std::abs(v.y-exact[k].y)});
        residual = std::max({residual, std::abs(q.x-s.f[k].x), std::abs(q.y-s.f[k].y)});
    }
    std::printf("nb=%d rhs=%d max_abs_error=%.17g max_abs_residual=%.17g\n", n, solves, error, residual);
    if (error > 1.e-12 || residual > 1.e-11) throw std::runtime_error("solution outside tolerance");
}
}  // namespace
}  // namespace mosaic_ode::gpu

int main() {
    try {
        for (int n : {128, 512}) {
            mosaic_ode::gpu::run(n, false);
            mosaic_ode::gpu::run(n, true);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "S06 CUDA fixture failed: %s\n", e.what());
        return 1;
    }
}
