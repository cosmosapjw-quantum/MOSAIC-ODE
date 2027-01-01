// Included inside the private namespace of the native PI cohort.
// P58 Linux research target. Fixed calibration key is verified by the driver.
// Only earlier forced-GPU and CPU pairs are allowed to change the profile.
struct Budget {
    long long cpu_lo = 0, gpu_hi = 0;
    int join = 4, numerator = 5;
    bool admit(const char* path, int n, const State& checkpoint, long long& paid, Clock::time_point start) {
        std::ifstream in(path);
        std::string version, trailing;
        int cells, count, stop, num;
        long long lo, bridge, rest, sn, sd;
        double rt, at;
        unsigned long long prefix;
        constexpr long long cap = 120000000000LL;
        if (!(in >> version >> cells >> rt >> at >> count >> prefix >> stop >> num
                 >> lo >> bridge >> rest >> sn >> sd)
            || (in >> trailing) || version != "p58v1" || cells != n || rt != checkpoint.rtol
            || at != checkpoint.atol || count < 4 || count > 8 || prefix != checkpoint.hash
            || stop != std::min(160, 4+1000000/n) || (num != 4 && num != 5)
            || lo <= 0 || lo > cap || bridge <= 0 || bridge > cap || rest <= 0 || rest > cap
            || sn <= 0 || sn > bridge || sd <= 0 || sd > cap)
            return false;
        in.close();
        const auto p = elapsed(start);
        if (p <= 0 || p > cap) return false;
        // Include profile I/O, avoid overflow even for ns-scale ratios.
        const auto forecast = (static_cast<__int128>(p)*sn + sd-1)/sd;
        const auto u = std::max<__int128>(bridge, forecast) + rest;
        if (u > cap) return false;
        paid = p;
        cpu_lo = lo;
        gpu_hi = static_cast<long long>(u);
        numerator = num;
        join = stop;
        return 5*(paid + gpu_hi) <= num*lo;
    }
};
