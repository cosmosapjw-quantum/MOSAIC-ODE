// P58 secondary fixed transfer. Only the 4096 calibration determines rt.
// Use P03's exact private CPU callback and schedule path on extended grid sizes.
// Compile as a separate opt-in executable. The frozen qualification CLI, cases,
// and routing have no option to reach the extension.
#define main p58_unused_recovery_cohort_entry
#include "cohort_cowork_v10p.cpp"
#undef main

int main(int argc, char** argv) {
    int sites=0;
    if (argc!=2 || !parse_int(argv[1],sites) ||
        (sites!=8192 && sites!=12288)) return 2;
    const std::size_t dim=2u*sites;
    std::vector<double> y(dim);
    if (std::fread(y.data(),sizeof(double),dim,stdin)!=dim || std::fgetc(stdin)!=EOF ||
        !all_finite(y.data(),dim)) return 2;
    std::array<double,kOutputs> t{};
    build_schedule(0,t);
    BrusselatorCtx ctx{};
    int side=0;
    mosaic_system_vtable_v2 sys{};
    build_system_v2(0,dim,ctx,side,sys);
    const auto start=SteadyClock::now();
    std::vector<double> out(dim*kOutputs);
    Rodas5pWorkspace solver;
    PersistentExplicitSession explicit_ws;
    mosaic_work_counters counters{};
    double eta=0.;
    std::string error;
    constexpr double rt=4.2774058320230893e-10;
    if (!run_cpu_solve(0,dim,"RODAS5P_BANDED",rt,0.01*rt,y.data(),t,ctx,side,
                       sys,solver,explicit_ws,out.data(),counters,eta,error)) {
        std::fprintf(stderr,"%s\n",error.c_str());
        return 3;
    }
    if (!std::isfinite(eta) || eta<0 || counters.cuda_kernel_launches ||
        counters.cuda_h2d_bytes || counters.cuda_d2h_bytes || counters.fallbacks ||
        counters.accepted_steps<kOutputs-1) return 4;
    std::fprintf(stderr,
        "{\"rtol\":%.17g,\"atol\":%.17g,\"ns\":%llu,\"accepted\":%llu,\"rejected\":%llu,\"endpoint_eta\":%.17g}\n",
        rt,0.01*rt,static_cast<unsigned long long>(elapsed_ns(start)),
        static_cast<unsigned long long>(counters.accepted_steps),
        static_cast<unsigned long long>(counters.rejected_steps),eta);
    return std::fwrite(out.data(),sizeof(double),out.size(),stdout)==out.size()?0:5;
}
