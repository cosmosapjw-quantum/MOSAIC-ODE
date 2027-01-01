#include "mosaic_ode/cowork.hpp"
#include <cuda_runtime_api.h>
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
// Test-only barrier. The 2D scheduler calls the Jacobian before submitting
// its hint, then evaluates the RHS before polling. Make both opening
// windows ready, including window 2 (the first eligible transition).
struct ReadyVdp {
    double mu;
    bool pending{};
    unsigned barriers{};
    bool ok{true};
};
mosaic_status ready_jac(void *p,double t,const double *y,size_t n,double *out) {
    auto &v=*static_cast<ReadyVdp *>(p);
    v.pending = v.barriers < 2;
    return jac(&v.mu,t,y,n,out);
}
mosaic_status ready_vdp(void *p,double t,const double *y,size_t n,double *out) {
    auto &v=*static_cast<ReadyVdp *>(p);
    if (v.pending) {
        v.pending=false;
        ++v.barriers;
        if (cudaDeviceSynchronize()!=cudaSuccess) v.ok=false;
    }
    return vdp(&v.mu,t,y,n,out);
}
mosaic_status decay(void *,double,const double *y,size_t n,double *out) {
    for(size_t i=0;i<n;++i) out[i]=-y[i];
    return MOSAIC_OK;
}
struct Stiff16Spy {
    int jvp_calls{};
    int jac_calls{};
};
mosaic_status stiff16_rhs(void *, double, const double *y, size_t n, double *out) {
    for (size_t i = 0; i < n; ++i) out[i] = -200.0 * y[i];
    return MOSAIC_OK;
}
mosaic_status stiff16_jvp(void *p, double, const double *, const double *v, size_t n, double *out) {
    ++static_cast<Stiff16Spy *>(p)->jvp_calls;
    for (size_t i = 0; i < n; ++i) out[i] = -200.0 * v[i];
    return MOSAIC_OK;
}
mosaic_status stiff16_jac(void *p, double, const double *, size_t n, double *jac) {
    ++static_cast<Stiff16Spy *>(p)->jac_calls;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) jac[i * n + j] = (i == j) ? -200.0 : 0.0;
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
int main() try {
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
        for(size_t i=0;i<states.size();++i) {
            CHECK(std::isfinite(states[i]) && std::isfinite(reference[i]));
            error=std::max(error,std::abs(states[i]-reference[i]));
        }
        std::printf("mu=%g transitions=%u probes=%lu discarded=%lu error=%.10g\n",
            mu,r.transitions,r.work.cuda_kernel_launches,r.work.shadow_probes_discarded,error);
        CHECK(error<1e-6 && r.work.cuda_kernel_launches>0 && r.work.cuda_kernel_launches<=8);
        // A late probe is discarded. Both pinned slots can be occupied.
        CHECK(r.work.cuda_kernel_launches==r.work.shadow_probes_discarded+r.transitions);
        CHECK(r.transitions<=1);
        CHECK(r.work.fallbacks==0);
        if (!r.transitions) {
            CHECK(r.last_route==MOSAIC_ROUTE_DOPRI5_RHS);
            CHECK(states==reference && r.work.rhs_evals==b.work.rhs_evals);
        }
        auto ready_sys=sys;
        ready_sys.rhs=ready_vdp;
        ready_sys.jacobian_dense=ready_jac;
        ReadyVdp ready{mu};
        std::array<double,18> controlled{2.,0.};
        auto ontime=solve_windows(ready_sys,&ready,opts,cfg,cost,times,controlled);
        CHECK(ready.ok && ready.barriers==2);
        CHECK(ontime.status==MOSAIC_OK && ontime.outputs==times.size());
        CHECK(ontime.work.fallbacks==0 && ontime.transitions==1);
        CHECK(ontime.last_route==MOSAIC_ROUTE_RODAS5P_DENSE);
        CHECK(ontime.work.cuda_kernel_launches==ontime.work.shadow_probes_discarded+1);
        for (size_t i=0;i<controlled.size();++i)
            CHECK(std::abs(controlled[i]-reference[i])<1e-6);
        CHECK(r.work.cuda_h2d_bytes==r.work.cuda_kernel_launches*sizeof(ProbeInput) &&
              r.work.cuda_d2h_bytes==r.work.cuda_kernel_launches*sizeof(Regime));
    }
    // dim > 2 FastCuda lazy-load path via solve_windows (and FORBIDDEN permission gate).
    {
        Stiff16Spy spy{};
        mosaic_system_vtable_v2 sys16{};
        sys16.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys16.dimension = 16;
        sys16.is_autonomous = 1;
        sys16.rhs = stiff16_rhs;
        sys16.jvp = stiff16_jvp;
        sys16.jacobian_dense = stiff16_jac;

        mosaic_solver_options_v2 opts16{};
        mosaic_default_solver_options_v2(&opts16);
        opts16.replay_safe_callbacks = 1;
        opts16.allow_gpu_cowork = 1;
        opts16.allow_window_escalation = 1;
        opts16.max_dense_dimension = 64;

        Crossover cost16{RhsCostSpec::moderate(), {1.0e6, 1.2e6}, {1.0e4, 2.0e4}, {1.0e3, 2.0e3}, 0.0};
        AdaptiveStepConfig cfg16{};
        cfg16.rtol = 1.0e-6;
        cfg16.atol = 1.0e-9;
        std::array<double, 5> times16{0.0, 0.25, 0.5, 0.75, 1.0};

        // FORBIDDEN -> 0 derivative callbacks, 0 GPU launches.
        opts16.derivative_policy = MOSAIC_DERIV_FORBIDDEN;
        std::vector<double> states_f(16 * times16.size(), 1.0);
        auto rf = solve_windows(sys16, &spy, opts16, cfg16, cost16, times16, states_f);
        CHECK(rf.status == MOSAIC_OK);
        CHECK(spy.jvp_calls == 0 && spy.jac_calls == 0);
        CHECK(rf.work.jvp_evals == 0 && rf.work.jacobian_evals == 0 &&
              rf.work.cuda_kernel_launches == 0);

        // PROVIDED_ONLY -> lazy-loads libmosaic_cuda_fast.so, uses JVP for probe, bills sync ns.
        spy = {};
        opts16.derivative_policy = MOSAIC_DERIV_PROVIDED_ONLY;
        std::vector<double> states_p(16 * times16.size(), 1.0);
        auto rp = solve_windows(sys16, &spy, opts16, cfg16, cost16, times16, states_p);
        CHECK(rp.status == MOSAIC_OK && rp.outputs == times16.size());
        CHECK(spy.jvp_calls > 0 && rp.work.jvp_evals > 0);
        CHECK(rp.work.cuda_kernel_launches > 0 && rp.work.cuda_sync_ns > 0);
        std::printf("dim16 fast_cuda transitions=%u jvp=%lu launches=%lu sync_ns=%llu\n",
                    rp.transitions, rp.work.jvp_evals, rp.work.cuda_kernel_launches,
                    static_cast<unsigned long long>(rp.work.cuda_sync_ns));
    }
    benchmark(sys,opts,cost);
    return 0;
} catch(const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
