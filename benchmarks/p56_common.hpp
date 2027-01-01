#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#define P56_HD __host__ __device__
#else
#define P56_HD
#endif

namespace p56 {
// Same autonomous RODAS5P tableau as benchmarks/step_oracle.py.
inline constexpr double gamma_r = 0.21193756319429014 ;
inline constexpr double B[8] = {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1.0, 1.0, 1.0};
inline constexpr double A[8][8] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {2.849394379747939, 0.45842242204463923, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {-6.954028509809101, 2.489845061869568, -10.358996098473584, 0.0, 0.0, 0.0, 0.0, 0.0},
    {2.8029986275628964, 0.5072464736228206, -0.3988312541770524, -0.04721187230404641, 0.0, 0.0, 0.0, 0.0},
    {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 0.0, 0.0, 0.0},
    {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1.0, 0.0, 0.0},
    {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1.0, 1.0, 0.0}
};
inline constexpr double C[8][8] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {-14.155112264123755, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {-17.97296035885952, -2.859693295451294, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {147.12150275711716, -1.41221402718213, 71.68940251302358, 0.0, 0.0, 0.0, 0.0, 0.0},
    {165.43517024871676, -0.4592823456491126, 42.90938336958603, -5.961986721573306, 0.0, 0.0, 0.0, 0.0},
    {24.854864614690072, -3.0009227002832186, 47.4931110020768, 5.5814197821558125, -0.6610691825249471, 0.0, 0.0, 0.0},
    {30.91273214028599, -3.1208243349937974, 77.79954646070892, 34.28646028294783, -19.097331116725623, -28.087943162872662, 0.0, 0.0},
    {37.80277123390563, -3.2571969029072276, 112.26918849496327, 66.9347231244047, -40.06618937091002, -54.66780262877968, -9.48861652309627, 0.0}
};

struct State {
    double t, h, prev, rtol, atol, max_eta;
    int next, attempts, accepted, rejected, prev_rejected, status, fail;
    unsigned long long hash;
};
struct Trace {
    double t, h, err, eta, prev;
    int accept;
    int reserved = 0;
};
P56_HD inline unsigned long long bits(double x) {
#ifdef __CUDA_ARCH__
    return static_cast<unsigned long long>(__double_as_longlong(x));
#else
    unsigned long long u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}
P56_HD inline unsigned long long packet(const State& s) {
    unsigned long long v = s.hash;
    const double fields[] = {s.t, s.h, s.prev, s.rtol, s.atol, s.max_eta};
    for (double a : fields)
        v = (v ^ bits(a))*1099511628211ull;
    v = (v ^ static_cast<unsigned>(s.rejected))*1099511628211ull;
    v = (v ^ static_cast<unsigned>(s.accepted))*1099511628211ull;
    return (v ^ static_cast<unsigned>(s.next*2+s.prev_rejected))*1099511628211ull;
}
// Rolling equality diagnostic. Never a substitute for the raw ledger.
P56_HD inline void advance(State &s, double h, double target, bool clipped,
                           double err, double eta) {
    constexpr auto prime = 1099511628211ull;
    s.hash = (s.hash ^ bits(s.t)) * prime;
    s.hash = (s.hash ^ bits(h)) * prime;
    s.hash = (s.hash ^ bits(s.prev)) * prime;
    s.hash = (s.hash ^ bits(err)) * prime;
    s.hash = (s.hash ^ bits(eta)) * prime;
    s.hash = (s.hash ^ static_cast<unsigned>(s.prev_rejected + 2*clipped)) * prime;
    ++s.attempts;
    s.max_eta = fmax(s.max_eta, eta);
    if (err > 1.) {
        ++s.rejected;
        s.h = h * fmin(.5, fmax(.2, .9 * pow(err, -.2)));
        s.prev_rejected = 1;
        return;
    }
    double f = 5.;
    if (err > 0.) {
        f = s.prev < 0. ? .9 * pow(err, -.2)
                        : .9 * pow(err, -.14) * pow(fmax(1e-4, s.prev), .08);
        f = fmin(5., fmax(.2, f));
    }
    if (s.prev_rejected) f = fmin(f, 1.);
    ++s.accepted;
    if (clipped) {
        if (h >= .5 * s.h) {
            s.h = fmin(1.e30, fmax(s.h, h*f));
            s.prev_rejected = 0;
        }
        s.t = target;
        ++s.next;
    } else {
        s.t += h;
        s.h = fmin(1.e30, h*f);
        s.prev = err;
        s.prev_rejected = 0;
    }
}
} // namespace p56
#undef P56_HD
