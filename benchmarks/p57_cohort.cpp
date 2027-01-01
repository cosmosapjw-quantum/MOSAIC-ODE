// Native cold PI qualification arm for one Dirichlet Brusselator IVP.
#include "p56_api.hpp"
#include "p56_cpu.hpp"
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <future>
#include <system_error>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>

namespace {
using namespace p56;
#ifdef MOSAIC_P58
#include "p58_budget.hpp"
#else
// P57: charge startup and shutdown in calibration. Profiles are generated
// offline and checked against the campaign manifest before dispatch.
struct Budget {
    long long cpu_lo = 0, gpu_hi = 0;
    int join = 4, numerator = 5;
    bool admit(const char* path, int n, const State& checkpoint, long long& paid, Clock::time_point start) {
        std::ifstream in(path);
        std::string version, trailing;
        int cells, count, stop, num;
        long long lo, hi;
        double rt, at;
        unsigned long long prefix;
        if (!(in >> version >> cells >> rt >> at >> count >> prefix >> stop >> num >> lo >> hi)
            || (in >> trailing) || version != "p57v1" || cells != n || rt != checkpoint.rtol
            || at != checkpoint.atol || count != 3 || prefix != checkpoint.hash
            || stop < 4 || stop > 160 || (num != 4 && num != 5)
            || lo <= 0 || hi <= 0 || lo > 120000000000LL || hi > 120000000000LL)
            return false;
        in.close();
        const auto p = elapsed(start);
        if (p < 0 || p > 120000000000LL) return false;
        paid = p;
        cpu_lo = lo;
        gpu_hi = hi;
        numerator = num;
        join = stop;
        return 5*(paid + hi) <= num*lo;
    }
};

#endif

struct Boot {
    void* lib = nullptr;
    Suffix fn = nullptr;
    int error = -90;
    long long begin = 0, loaded = 0, ready = 0;
};
Boot prepare(const char* name, int n, Clock::time_point start) {
    Boot b;
    b.begin = elapsed(start);
    b.lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    using Init = int (*)(int);
    if (b.lib) {
        b.fn = reinterpret_cast<Suffix>(dlsym(b.lib,"p56_suffix_v1"));
        const auto init = reinterpret_cast<Init>(dlsym(b.lib,"p57_prepare"));
        b.loaded = elapsed(start);
        if (b.fn && init) b.error = init(n);
    } else b.loaded = elapsed(start);
    b.ready = elapsed(start);
    return b;
}

int run(int argc, char **argv) {
    // MODE N RTOL ATOL LIB PROFILE HISTORY_PATH. Use "-" for no audit.
    if (argc != 9) return 2; // last argument is an offline train-only join count
    const std::string mode = argv[1];
    const bool audit = std::string(argv[7]) != "-";
    const bool automatic = mode == "auto", cpu_only = mode == "cpu";
    const bool reject = mode == "reject-test", discard = mode == "discard-test";
    if (!automatic && !cpu_only && !reject && !discard && mode != "train") return 2;
    size_t len = 0;
    const int target = std::stoi(argv[8], &len);
    if (len != std::strlen(argv[8]) || target < 4 || target > 160 ||
        (mode != "train" && target != 4)) return 2;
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
    Boot boot{};
    unsigned long long gate_hash=0;
    long long cpu_start=0, cpu_end=0, overlap=0, joined=0;
    {
        Cpu cpu(n);
        const int rc = cpu.advance(s,y.data(),times,out.data(),cpu_only ? 0 : 4,trace,history,
                                   reject ? 1 : limit);
        if (rc && !(reject && rc==1)) return 3;
        if (!cpu_only && s.next < 101) {
            ck = s;
            gate_hash = s.hash;
            prefix_ns = elapsed(start);
            selected = !automatic || policy.admit(argv[6],n,ck,paid,start);
            if (selected) {
                const int stop = automatic ? policy.join : target;
                // No CUDA work until admission. The worker never reads the
                // integrator or trajectory. No buffer crosses the join early.
                int bridge = 0;
                if (stop > 4) {
                    try {
                        auto worker = std::async(std::launch::async,prepare,argv[5],n,start);
                        cpu_start = elapsed(start);
                        bridge = cpu.advance(s,y.data(),times,out.data(),stop,trace,history,limit);
                        cpu_end = elapsed(start);
                        boot = worker.get();
                    } catch (const std::system_error&) { boot.error = -93; }
                    ck = s;
                } else {
                    boot = prepare(argv[5],n,start);
                }
                joined = elapsed(start);
                overlap = std::max(0LL,std::min(cpu_end,boot.ready)-std::max(cpu_start,boot.loaded));
                dl = boot.loaded - boot.begin;
                State candidate = ck;
                code = boot.error;
                if (!code && !bridge && s.next < 101)
                    code = boot.fn(&candidate,n,y.data(),times,out.data(),trace,history,&stats);
                else if (!code) code = -94;
                const auto end = Clock::now();
                if (boot.lib && dlclose(boot.lib) != 0) code = -91;
                if (bridge) return 4;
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
              << ",\"gate_hash\":" << gate_hash << ",\"gate_num\":" << policy.numerator
              << ",\"gate_den\":5,\"join_after\":" << ck.accepted
              << ",\"boot_start\":" << boot.begin << ",\"boot_loaded\":" << boot.loaded
              << ",\"boot_ready\":" << boot.ready << ",\"joined_ns\":" << joined
              << ",\"work_start\":" << cpu_start << ",\"work_end\":" << cpu_end
              << ",\"overlap_ns\":" << overlap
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
