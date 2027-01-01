// Native cold PI qualification arm for one Dirichlet Brusselator IVP.
#include "p56_api.hpp"
#include "p56_cpu.hpp"
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>

namespace {
using namespace p56;
struct Budget {
    long long cpu_lo = 0, gpu_hi = 0;
    bool admit(const char* path, int n, const State& checkpoint, long long& paid, Clock::time_point t0) {
        // A local calibration artifact supplied by the paired harness. It
        // validates digests and machine identity *before* admitting the run.
        std::ifstream in(path);
        std::string version, trailing;
        int cells, train;
        double rt, at;
        unsigned long long prefix;
        if (!(in >> version >> cells >> rt >> at >> train >> prefix >> cpu_lo >> gpu_hi)
            || (in >> trailing) || version != "p56v1" || cells != n || rt != checkpoint.rtol
            || at != checkpoint.atol || train < 3 || checkpoint.hash != prefix
            || cpu_lo <= 0 || gpu_hi <= 0 || cpu_lo > 120000000000LL || gpu_hi > 120000000000LL)
            return false;
        in.close();
        paid = elapsed(t0);
        return paid >= 0 && paid <= 120000000000LL && 5*(paid + gpu_hi) <= 4*cpu_lo;
    }
};

int run(int argc, char **argv) {
    // MODE N RTOL ATOL LIB PROFILE HISTORY_PATH. Use "-" for no audit.
    if (argc != 8) return 2;
    const std::string mode = argv[1];
    const bool audit = std::string(argv[7]) != "-";
    const bool automatic = mode == "auto", cpu_only = mode == "cpu";
    const bool reject = mode == "reject-test", discard = mode == "discard-test";
    if (!automatic && !cpu_only && !reject && !discard && mode != "train") return 2;
    size_t len = 0;
    const int n = std::stoi(argv[2], &len);
    if (len != std::strlen(argv[2]) || n < 16 || n > 16384) return 2;
    State s{};
    s.rtol = std::stod(argv[3], &len);
    if (len != std::strlen(argv[3])) return 2;
    s.atol = std::stod(argv[4], &len);
    if (len != std::strlen(argv[4]) || !std::isfinite(s.rtol) || !std::isfinite(s.atol) ||
        !(s.rtol > 0. && s.atol > 0.)) return 2;
    s.h = reject ? .1 : .001;
    s.prev = -1.;
    s.next = 1;
    s.hash = 14695981039346656037ull;
    const size_t m = 2*n;
    std::vector<double> y(m);
    if (std::fread(y.data(),sizeof(double),m,stdin) != m || std::fgetc(stdin)!=EOF) return 2;
    for (double v:y) if (!std::isfinite(v)) return 2;
    double times[101];
    for (int j=0; j<=100; ++j) times[j] = .1*j;
    // The exact same input and schedule are ready. Include all solver setup,
    // lazy library load, CUDA setup, transfers, synchronization and teardown.
    // Shadow-only ledger reservation precedes routing so it cannot bias it.
    std::vector<Trace> log(audit ? limit : 0);
    std::vector<double> states(audit ? limit*m : 0);
    Trace *trace = audit ? log.data() : nullptr;
    double *history = audit ? states.data() : nullptr;
    const auto start = Clock::now();
    std::vector<double> out(101*m);
    Stats stats{};
    Budget policy;
    long long prefix_ns=0, paid=0, dl=0, close=0;
    int code=0, pivots=0;
    bool selected=false, gpu=false;
    State ck{};
    {
        Cpu cpu(n);
        const int rc = cpu.advance(s,y.data(),times,out.data(),cpu_only ? 0 : 4,trace,history,
                                   reject ? 1 : limit);
        if (rc && !(reject && rc==1)) return 3;
        if (!cpu_only && s.next < 101) {
            ck = s;
            prefix_ns = elapsed(start);
            selected = !automatic || policy.admit(argv[6],n,ck,paid,start);
            if (selected) {
                const auto load_start = Clock::now();
                void* lib = dlopen(argv[5], RTLD_NOW | RTLD_LOCAL);
                Suffix fn = lib ? reinterpret_cast<Suffix>(dlsym(lib, "p56_suffix_v1")) : nullptr;
                dl = elapsed(load_start);
                State candidate = ck;
                code = fn ? fn(&candidate,n,y.data(),times,out.data(),trace,history,&stats) : -90;
                const auto end = Clock::now();
                if (lib && dlclose(lib) != 0) code = -91;
                close = elapsed(end);
                if (discard && !code) code = -92;
                if (code == 0 && stats.code == 0 && stats.launches == 1 &&
                    stats.checkpoint == packet(ck) && candidate.attempts > ck.attempts &&
                    candidate.attempts <= limit && candidate.accepted > ck.accepted &&
                    candidate.accepted <= candidate.attempts && candidate.rejected >= ck.rejected &&
                    candidate.attempts-candidate.accepted == candidate.rejected &&
                    candidate.rtol == ck.rtol && candidate.atol == ck.atol &&
                    candidate.max_eta >= ck.max_eta &&
                    std::all_of(out.begin()+ck.next*m, out.end(), [](double z){ return std::isfinite(z); }) &&
                    !candidate.status && !candidate.fail && candidate.next == 101 &&
                    candidate.t == 10. && candidate.max_eta <= 1.e-11) {
                    s = candidate;
                    gpu = true;
                }
            }
            // GPU writes only the uncommitted tail. On failure regenerate it
            // from the unchanged checkpoint, with no double-counted accepts.
            if (!gpu && cpu.advance(s,y.data(),times,out.data(),0,trace,history,limit)) return 4;
        }
        pivots = cpu.pivot_retries;
    }
    if (s.next != 101 || s.t != 10. || s.status || s.fail || s.attempts!=s.accepted+s.rejected ||
        s.max_eta > 1.e-11 || !std::all_of(out.begin(),out.end(),[](double z){return std::isfinite(z);}))
        return 5;
    const auto total = elapsed(start);
    if (audit) {
        std::ofstream f(argv[7],std::ios::binary);
        static_assert(sizeof(Trace)==48);
        f.write(reinterpret_cast<const char*>(trace),sizeof(Trace)*s.attempts);
        f.write(reinterpret_cast<const char*>(history),sizeof(double)*m*s.attempts);
        f.close();
        if (!f) return 6;
    }
    std::cerr << std::setprecision(17) << "{\"mode\":\"" << mode << "\",\"cells\":" << n
              << ",\"ns\":" << total << ",\"prefix_ns\":" << prefix_ns << ",\"paid_ns\":" << paid
              << ",\"cpu_lo\":" << policy.cpu_lo << ",\"gpu_hi\":" << policy.gpu_hi
              << ",\"selected\":" << selected << ",\"gpu\":" << gpu << ",\"code\":" << code
              << ",\"fallback\":" << (selected && !gpu) << ",\"pivots_fallback\":" << pivots
              << ",\"blocks\":" << stats.blocks << ",\"capacity\":" << stats.capacity
              << ",\"launches\":" << stats.launches << ",\"dl_ns\":" << dl
              << ",\"setup_ns\":" << stats.setup << ",\"h2d_ns\":" << stats.h2d
              << ",\"kernel_ns\":" << stats.kernel << ",\"d2h_ns\":" << stats.d2h
              << ",\"release_ns\":" << stats.release << ",\"close_ns\":" << close
              << ",\"accepted\":" << s.accepted << ",\"rejected\":" << s.rejected
              << ",\"max_eta\":" << s.max_eta << ",\"hash\":" << s.hash
              << ",\"packet\":" << packet(ck) << ",\"echo\":" << stats.checkpoint
              << ",\"prefix_hash\":" << ck.hash << ",\"prefix_accepted\":" << ck.accepted
              << ",\"prefix_rejected\":" << ck.rejected << ",\"prefix_t\":" << ck.t
              << ",\"prefix_h\":" << ck.h << ",\"prefix_prev\":" << ck.prev
              << ",\"prefix_prev_rejected\":" << ck.prev_rejected << ",\"prefix_next\":" << ck.next
              << ",\"gpu_accepted\":" << (gpu ? s.accepted-ck.accepted : 0) << "}\n";
    return std::fwrite(out.data(),sizeof(double),out.size(),stdout)==out.size() ? 0 : 7;
}
}

int main(int argc, char **argv) {
    try { return run(argc,argv); }
    catch (const std::exception &e) { std::cerr << e.what() << "\n"; return 8; }
}
