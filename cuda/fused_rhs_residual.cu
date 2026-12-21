// NVRTC source fragment. The host prepends one dimension-checked rhs().
R"cuda(
struct Pair {
    double m, ss;
    __device__ void combine(double other, double sum) {
        double peak = fmax(m, other);
        if (peak == 0.) return;
        double a = m / peak, b = other / peak;
        ss = ss*a*a + sum*b*b;
        m = peak;
    }
};

extern "C" __global__ void nvrtc_fused_rhs_residual_wrms_kernel(
    const double *state, double *residual, double *score, const double *prev,
    const double *atol, const unsigned char *active, int dim, int pitch,
    double h, double rtol, double parameter) {
    const int i = blockIdx.x, lane = threadIdx.x;
    if (!active[i]) return;
    Pair p{0.,0.};
    bool invalid = false;
    for (int j=lane; j<dim; j+=32) {
        const int k = j*pitch+i;
        const double y = state[k];
        const double f = rhs(state+i, pitch, j, parameter);
        const double r = (y-prev[j])-h*f;
        residual[k] = r;
        const double s = atol[j] + rtol*fmax(fabs(prev[j]),fabs(y));
        if (!(s>0.) || !isfinite(s) || !(atol[j]>=0.) || !isfinite(r)) {
            invalid = true;
            continue;
        }
        const double z = fabs(r/s);
        if (!isfinite(z)) invalid = true;
        else p.combine(z,1.);
    }
    const bool failed = __any_sync(0xffffffff, invalid);
    for (int stride=16; stride>0; stride>>=1) {
        double m = __shfl_down_sync(0xffffffff,p.m,stride);
        double ss = __shfl_down_sync(0xffffffff,p.ss,stride);
        if (lane < stride) p.combine(m,ss);
    }
    if (!lane) {
        const double norm = p.m*sqrt(p.ss/dim);
        score[i] = failed || !isfinite(norm) ? __longlong_as_double(0x7ff0000000000000LL) : norm;
    }
}
)cuda"
