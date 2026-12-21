#pragma once
#include "mosaic_ode/libtorch_runtime.hpp"

namespace mosaic_ode::gpu {
enum class Preconditioner { Jacobi, Overlap, Triangular };
struct WindowInfo {
    int width, iterations;
    double max_residual;
    mosaic_status status;
};

// All pointers are device-resident. Output is scratch until the caller's
// independent LTE, constraint and branch tests pass. Input cannot alias output.
mosaic_status window_bdf1(Equation eq, int dim, int width, bool allow_full,
    Preconditioner preconditioner, const double *initial, double h, double tolerance,
    int budget, double *output, WindowInfo *info, cudaStream_t stream);

// Directional derivative of the frozen initial-value BDF1 factors.
// directions[-1] is identically zero. Supplied Jacobian access is mandatory.
mosaic_status window_jvp(Equation eq, int dim, int width, double h,
    const double *states, const double *directions, double *out,
    mosaic_derivative_policy permission, cudaStream_t stream);

// One autonomous scalar Riccati ODE per block, f(y)=a*y+b*y*y.
// A and C are the 8x8 strictly lower triangular RODAS5P tables in row-major order.
mosaic_status causal_sweep(const double *A, const double *C, double gamma, double a, double b,
    const double *states, int count, double h, double *stages, cudaStream_t stream);
}
