// Standalone host tests, including Release builds where assert is disabled.
#include "../../benchmarks/p56_cpu.hpp"
#include <cstdio>

namespace {
using p56::State;
using p56::Trace;
using p56::Cpu;
constexpr int cap = 1024;
constexpr double pi = 3.14159265358979323846;

void check(bool condition, const char *reason) {
    if (!condition) throw std::runtime_error(reason);
}

State initial(double rtol) {
    State s{};
    s.h = .001;
    s.prev = -1.;
    s.rtol = rtol;
    s.atol = .01 * rtol;
    s.next = 1;
    return s;
}

std::vector<double> initial_y(int n) {
    std::vector<double> y(2*n);
    for (int i = 0; i < n; ++i) {
        y[2*i] = 1. + std::sin(2.*pi*(i+1)/(n+1));
        y[2*i+1] = 3.;
    }
    return y;
}

void controller() {
    auto s = initial(1.e-6);
    p56::advance(s, .001, .1, false, .125, 1.e-16);
    check(std::abs(s.h - .0009*std::pow(.125, -.2)) < 1.e-17, "first I proposal");
    const double old = s.h;
    p56::advance(s, old, .1, false, .25, 5.e-16);
    const double expected = old*.9*std::pow(.25, -.14)*std::pow(.125, .08);
    check(std::abs(s.h-expected) < 1.e-17 && s.prev == .25, "PI history");
    const double before = s.t;
    p56::advance(s, s.h, .1, false, 2., 0.);
    check(s.t == before && s.prev == .25 && s.prev_rejected == 1 && s.rejected == 1,
          "rejection altered persistent history");
    const double proposal = s.h;
    p56::advance(s, .25*proposal, s.t+.25*proposal, true, 0., 0.);
    check(s.h == proposal && s.prev == .25 && s.prev_rejected && s.next == 2,
          "clipped sliver erased history");
    p56::advance(s, s.h, .2, false, .0001, 0.);
    check(s.h == proposal && s.prev == .0001 && !s.prev_rejected,
          "growth after rejection");
    p56::advance(s, .75*proposal, s.t+.75*proposal, true, 0., 0.);
    check(s.h > proposal && s.prev == .0001 && s.next == 3, "clipped history");
}

void round_trip(int n, double rtol, const double *sched) {
    auto s = initial(rtol);
    auto y = initial_y(n);
    std::vector<double> ref(202*n), out(202*n);
    std::vector<Trace> tr(cap);
    Cpu cpu(n);
    check(cpu.advance(s, y.data(), sched, ref.data(), 0, tr.data(), nullptr, cap) == 0,
          "baseline failed");
    check(s.next == 101 && s.t == sched[100] && s.max_eta <= 1.e-11 &&
          s.accepted+s.rejected == s.attempts && s.accepted >= 100 && !cpu.pivot_retries,
          "invalid completion");
    for (double z : ref) check(std::isfinite(z), "nonfinite trajectory");

    // Discard the CPU workspace across the split. State and y suffice.
    auto a = initial(rtol);
    auto v = initial_y(n);
    check(cpu.advance(a, v.data(), sched, out.data(), 4, nullptr, nullptr, cap) == 0 &&
          a.accepted == 4 && a.next < 101, "prefix failed");
    Cpu resumed(n);
    check(resumed.advance(a, v.data(), sched, out.data(), 0, nullptr, nullptr, cap) == 0 &&
          v == y && out == ref && a.hash == s.hash && a.h == s.h && a.prev == s.prev,
          "accepted-step split changed solver");
    if (n == 128 && rtol == 1.e-6) check(s.rejected > 0, "missing reject control");
    if (s.rejected == 0) return;
    int stop = 0;
    while (stop < s.attempts && tr[stop].accept) ++stop;
    check(stop < s.attempts, "missing rejected trace");
    auto b = initial(rtol);
    v = initial_y(n);
    std::vector<double> ledger(std::size_t(2*n) * s.attempts);
    check(cpu.advance(b, v.data(), sched, out.data(), 0, nullptr, ledger.data(), stop+1) == 1 &&
          b.prev_rejected && b.attempts == stop+1 && b.status == 0, "quota stop");
    check(std::equal(v.begin(), v.end(), ledger.begin()+2*n*stop), "rejected step committed");
    check(resumed.advance(b, v.data(), sched, out.data(), 0, nullptr, ledger.data(), cap) == 0 &&
          v == y && out == ref && b.hash == s.hash && b.rejected == s.rejected,
          "rejected-step split changed solver");
}

void forced_pivot() {
    // Tune the first 2x2 diagonal block to determinant zero at shift=2.
    // The full system is nevertheless invertible through diffusion.
    constexpr int n = 31;
    Cpu cpu(n);
    State s = initial(1.e-6);
    s.h = 1./(2.*p56::gamma_r);
    const double x = 2. + 2.*.02*(n+1)*(n+1);
    double y[2*n];
    for (int i=0; i<n; ++i) { y[2*i] = 1.; y[2*i+1] = 3.; }
    y[1] = ((x+4.)*(x+1.)-3.)/(2.*x);
    double sched[101]{}, out[202*n]{};
    for (int i = 0; i <= 100; ++i) sched[i] = i*3.;
    check(cpu.advance(s, y, sched, out, 0, nullptr, nullptr, 1) == 1 &&
          cpu.pivot_retries == 1 && s.max_eta <= 1.e-11 && s.attempts == 1,
          "singular first block should recover by global row pivoting");
    s.prev = std::numeric_limits<double>::quiet_NaN();
    check(cpu.advance(s, y, sched, out, 0, nullptr, nullptr, cap) == 2 && s.attempts == 1,
          "invalid PI history accepted");
}
} // namespace

int main() {
    try {
        controller();
        forced_pivot();
        double schedule[101];
        for (int i = 0; i <= 100; ++i) schedule[i] = i*.1;
        for (int n : {1, 2, 3, 31, 32, 33, 128, 512})
            for (double tol : {1.e-4, 1.e-6, 1.e-9}) round_trip(n, tol, schedule);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "p56 CPU regression: %s\n", e.what());
        return 1;
    }
    return 0;
}
