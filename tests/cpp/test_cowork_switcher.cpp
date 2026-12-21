#include "mosaic_ode/cowork.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace mosaic_ode;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while(false)
namespace {
mosaic_status vdp(void *p,double,const double *y,size_t,double *out) {
    out[0]=y[1]; out[1]=*static_cast<double*>(p)*(1-y[0]*y[0])*y[1]-y[0];
    return MOSAIC_OK;
}
mosaic_status jac(void *p,double,const double *y,size_t,double *out) {
    double mu=*static_cast<double*>(p);
    out[0]=0; out[1]=1; out[2]=-2*mu*y[0]*y[1]-1; out[3]=mu*(1-y[0]*y[0]);
    return MOSAIC_OK;
}
mosaic_status decay(void *,double,const double *y,size_t n,double *out) {
    for(size_t i=0;i<n;++i) out[i]=-y[i];
    return MOSAIC_OK;
}
void benchmark(mosaic_system_vtable_v2 sys,mosaic_solver_options_v2 opts,Crossover cost) {
    using namespace std::chrono;
    sys.rhs=decay;
    sys.jacobian_dense=nullptr;
    cost.rhs=RhsCostSpec::cheap();
    AdaptiveStepConfig cfg;
    for(int dim:{1,2,8}) {
        sys.dimension=dim;
        double times[]{0.,10.};
        std::vector<double> y(dim*2,1.);
        auto measure=[&](bool hybrid){
            auto start=steady_clock::now();
            for(int j=0;j<50;++j) {
                if(hybrid) {
                    auto r=solve_windows(sys,nullptr,opts,cfg,cost,times,y);
                    CHECK(r.status==MOSAIC_OK && r.work.cuda_kernel_launches==0);
                } else {
                    PersistentExplicitSession session;
                    CHECK(session.configure(ExplicitRkMethod::Dopri5,sys,nullptr,y.data(),times,2,cfg)==MOSAIC_OK);
                    SessionAdvance advance;
                    CHECK(session.advance_to(10.,cfg.max_attempts,{},&advance)==MOSAIC_OK);
                    std::copy_n(session.checkpoint().y,dim,y.data()+dim);
                }
                CHECK(std::abs(y[dim]-std::exp(-10.))<1e-8);
            }
            return duration<double,std::nano>(steady_clock::now()-start).count()/50.;
        };
        measure(true); measure(false);
        std::array<double,15> ratios{};
        for(int i=0;i<15;++i) {
            auto a=measure(i%2), b=measure(!(i%2));
            ratios[i]=i%2?a/b:b/a;
        }
        std::sort(ratios.begin(),ratios.end());
        std::printf("dim=%d fast_lane_median_ratio=%.6f\n",dim,ratios[7]);
    }
}
}
int main(int argc,char **) try {
    mosaic_system_vtable_v2 sys{};
    sys.abi_version=2; sys.dimension=2; sys.is_autonomous=1; sys.rhs=vdp; sys.jacobian_dense=jac;
    mosaic_solver_options_v2 opts{};
    mosaic_default_solver_options_v2(&opts);
    opts.replay_safe_callbacks=1; opts.allow_gpu_cowork=1; opts.allow_window_escalation=1;
    opts.derivative_policy=MOSAIC_DERIV_PROVIDED_ONLY;
    mosaic_capabilities_result_v2 caps{};
    CHECK(mosaic_query_capabilities_v2(&sys,&opts,&caps)==MOSAIC_OK);
    Crossover cost{RhsCostSpec::moderate(),{100000,120000},{5000,10000},{1000,1500},0};
    CHECK(CoworkScheduler::decide(caps,2,cost.rhs,cost.explicit_ns,cost.probe_ns,1e7)==Dispatch::Cpu);
    CHECK(CoworkScheduler::decide(caps,2,cost.rhs,cost.explicit_ns,cost.probe_ns,0)==Dispatch::Shadow);
    gpu::DeviceArena arena(1,2);
    ShadowProbe probe(arena);
    mosaic_work_counters w{};
    uint64_t remaining=16;
    auto denied=caps;
    denied.shadow_probe_eligible=0;
    CHECK(!probe.submit(denied,{0,-1,1,0,1},1,remaining,w) && remaining==16);
    CoworkScheduler policy;
    for(int i=0;i<12;++i) {
        double omega=1e3*(i+1);
        CHECK(probe.submit(caps,{0,-omega,omega,0,1},i,remaining,w));
        arena.synchronize(gpu::Lane::Spec,w); // fixture barrier only, outside scheduler
        auto hint=probe.poll(i,w);
        CHECK(hint && *hint==Regime::Oscillatory);
        CHECK(policy.select(MOSAIC_ROUTE_DOPRI5_RHS,*hint,i,caps,{100,110},{1,2})==MOSAIC_ROUTE_DOPRI5_RHS);
    }
    CHECK(probe.submit(caps,{0,1,-1,-1e3,1},20,remaining,w));
    arena.synchronize(gpu::Lane::Spec,w);
    CHECK(!probe.poll(21,w) && w.shadow_probes_discarded==1 && remaining==3);
    CHECK(policy.select(MOSAIC_ROUTE_DOPRI5_RHS,Regime::Stiff,2,caps,{100,110},{79,81})==MOSAIC_ROUTE_DOPRI5_RHS);
    CHECK(policy.select(MOSAIC_ROUTE_DOPRI5_RHS,Regime::Stiff,2,caps,{100,110},{79,80})==MOSAIC_ROUTE_RODAS5P_DENSE);
    CHECK(policy.select(MOSAIC_ROUTE_RODAS5P_DENSE,Regime::Nonstiff,5,caps,{100,110},{1,2})==MOSAIC_ROUTE_RODAS5P_DENSE);
    CHECK(policy.select(MOSAIC_ROUTE_RODAS5P_DENSE,Regime::Nonstiff,6,caps,{100,110},{1,2})==MOSAIC_ROUTE_DOPRI5_RHS);
    AdaptiveStepConfig cfg;
    cfg.rtol=1e-8;cfg.atol=1e-11;
    for(double mu:{100.,1000.}) {
        std::array<double,9> times{0,1,2,3,4,5,6,7,8};
        std::array<double,18> states{2.,0.}, reference{2.,0.};
        auto baseline=opts;
        baseline.replay_safe_callbacks=0;
        auto b=solve_windows(sys,&mu,baseline,cfg,cost,times,reference);
        std::printf("baseline status=%d outputs=%zu rhs=%lu jac=%lu launches=%lu\n",b.status,b.outputs,b.work.rhs_evals,b.work.jacobian_evals,b.work.cuda_kernel_launches);
        CHECK(b.status==MOSAIC_OK && b.work.jacobian_evals==0 && !b.work.cuda_kernel_launches);
        auto r=solve_windows(sys,&mu,opts,cfg,cost,times,states);
        CHECK(r.status==MOSAIC_OK && r.outputs==times.size());
        double error=0;
        for(size_t i=0;i<states.size();++i) error=std::max(error,std::abs(states[i]-reference[i]));
        std::printf("mu=%g transitions=%u probes=%lu discarded=%lu error=%.10g\n",
            mu,r.transitions,r.work.cuda_kernel_launches,r.work.shadow_probes_discarded,error);
        CHECK(error<1e-6 && r.work.cuda_kernel_launches>0 && r.work.cuda_kernel_launches<=8);
        // A late probe is discarded. Both pinned slots can be occupied.
        CHECK(r.work.cuda_kernel_launches==r.work.shadow_probes_discarded+r.transitions);
        CHECK(r.transitions<=1);
        if (argc==1) CHECK(r.transitions==1);
        CHECK(r.work.cuda_h2d_bytes==r.work.cuda_kernel_launches*sizeof(ProbeInput) &&
              r.work.cuda_d2h_bytes==r.work.cuda_kernel_launches*sizeof(Regime));
    }
    benchmark(sys,opts,cost);
    return 0;
} catch(const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
