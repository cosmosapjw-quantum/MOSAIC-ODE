#include "mosaic_ode/cowork.hpp"
#include <cmath>
#include <algorithm>
#include <limits>

namespace mosaic_ode {
namespace {
bool valid(TimeRange c) {
    return c.lower_ns>0 && c.lower_ns<=c.upper_ns && std::isfinite(c.upper_ns);
}
}

TimeRange CoworkScheduler::cpu_interval(const mosaic_work_counters &work, size_t n,
    RhsCostSpec rhs, TimeRange rate) {
    auto ir=WorkModelCpu::estimate_total_ir(work,n,rhs);
    if (!ir || !valid(rate)) return {};
    const auto amount=static_cast<double>(*ir);
    return {amount*rate.lower_ns,amount*rate.upper_ns};
}
Dispatch CoworkScheduler::decide(const mosaic_capabilities_result_v2 &caps, size_t n,
    RhsCostSpec rhs, TimeRange cpu, TimeRange gpu, double setup) {
    if (caps.status!=MOSAIC_OK || !caps.gpu_cowork_eligible || n==0 ||
        (n<=8 && rhs.ir_per_eval<=RhsCostSpec::cheap().ir_per_eval) ||
        !valid(cpu) || !valid(gpu) || !(setup>=0) ||
        gpu.upper_ns+setup>0.8*cpu.lower_ns) return Dispatch::Cpu;
    return caps.shadow_probe_eligible ? Dispatch::Shadow : Dispatch::Device;
}
mosaic_route_id CoworkScheduler::select(mosaic_route_id current, Regime hint,
    unsigned long long window, const mosaic_capabilities_result_v2 &caps, TimeRange cpu,
    TimeRange alternative) {
    if (caps.status!=MOSAIC_OK || !caps.shadow_probe_eligible || hint==Regime::Invalid ||
        !valid(cpu) || !valid(alternative) || alternative.upper_ns>0.8*cpu.lower_ns ||
        window<2 || window<last_switch_ || (last_switch_ && window-last_switch_<4))
        return current;
    auto allows=[&](mosaic_route_id r){return (caps.eligible_route_mask & (1u<<r))!=0;};
    auto next=MOSAIC_ROUTE_DOPRI5_RHS;
    if (hint==Regime::Stiff) next=MOSAIC_ROUTE_RODAS5P_DENSE;
    if (hint==Regime::Oscillatory && allows(MOSAIC_ROUTE_LAWSON_DOPRI5))
        next=MOSAIC_ROUTE_LAWSON_DOPRI5;
    if (next==current || !allows(next)) return current;
    last_switch_=window;
    return next;
}

HybridResult solve_windows(const mosaic_system_vtable_v2 &sys, void *ctx,
    const mosaic_solver_options_v2 &opts, const AdaptiveStepConfig &cfg, const Crossover &cost,
    std::span<const double> times, std::span<double> states) {
    HybridResult result;
    auto &status=result.status;
    mosaic_capabilities_result_v2 caps{};
    status=mosaic_query_capabilities_v2(&sys,&opts,&caps);
    if (status!=MOSAIC_OK) return result;
    if (times.size()<2 || states.size()/sys.dimension!=times.size() ||
        states.size()%sys.dimension || !std::isfinite(times.front())) {
        status=MOSAIC_INVALID_ARGUMENT; return result;
    }
    for (size_t k=1;k<times.size();++k)
        if (!(times[k]>times[k-1]) || !std::isfinite(times[k])) {
            status=MOSAIC_INVALID_ARGUMENT; return result;
        }
    if (sys.system_scope!=MOSAIC_SYSTEM_ODE_IDENTITY_MASS || sys.has_events ||
        caps.primary_route!=MOSAIC_ROUTE_DOPRI5_RHS || opts.has_vector_atol) {
        status=MOSAIC_UNSUPPORTED_CAPABILITY; return result;
    }

    auto &w=result.work;
    std::unique_ptr<gpu::DeviceArena> arena;
    std::unique_ptr<ShadowProbe> probe;
    CompanionLoader companion;
    struct NdProbeGuard {
        CompanionLoader &loader;
        mosaic_work_counters &work;
        void *handle{nullptr};
        void reset() noexcept {
            if (handle != nullptr && loader.is_loaded()) {
                (void)loader.api()->probe_finish(handle, &work);
                loader.api()->probe_destroy(handle, &work);
            }
            handle = nullptr;
        }
        ~NdProbeGuard() noexcept { reset(); }
    } nd_guard{companion, w};
    std::vector<double> nd_v1, nd_v2, nd_w1, nd_w2, nd_y_scratch, nd_f_scratch, nd_jac_scratch;
    const bool want_shadow =
        CoworkScheduler::decide(caps,sys.dimension,cost.rhs,cost.explicit_ns,cost.probe_ns,
                                cost.setup_ns)==Dispatch::Shadow;
    const bool dense_implicit_eligible =
        (caps.eligible_route_mask & (1u<<MOSAIC_ROUTE_RODAS5P_DENSE))!=0u;
    if (want_shadow && sys.dimension==2 && sys.jacobian_dense && sys.is_autonomous &&
        opts.derivative_policy!=MOSAIC_DERIV_FORBIDDEN && dense_implicit_eligible &&
        WorkModelColdGate::decide_cold_tier(caps,2,cost.rhs,cost.explicit_ns,cost.probe_ns,
                                            cost.setup_ns,false,true)==CompanionTier::LibTorchCuda) {
        try {
            arena=std::make_unique<gpu::DeviceArena>(1,2);
            probe=std::make_unique<ShadowProbe>(*arena);
        } catch(const std::runtime_error &) { ++w.fallbacks; }
    } else if (want_shadow && sys.dimension>2 && sys.dimension<=MOSAIC_ND_SHADOW_PROBE_MAX_DIM &&
               sys.is_autonomous && opts.derivative_policy!=MOSAIC_DERIV_FORBIDDEN &&
               dense_implicit_eligible &&
               WorkModelColdGate::decide_cold_tier(caps,sys.dimension,cost.rhs,cost.explicit_ns,
                                                   cost.probe_ns,cost.setup_ns,false,false)==
                   CompanionTier::FastCuda) {
        if (companion.load_if_beneficial(CompanionTier::FastCuda, w)==CompanionTier::FastCuda) {
            const auto *api=companion.api();
            if (api->probe_create(sys.dimension, &w, &nd_guard.handle)==MOSAIC_OK &&
                nd_guard.handle!=nullptr) {
                bool scratch_ok = true;
                try {
                    nd_v1.resize(sys.dimension);
                    nd_v2.resize(sys.dimension);
                    nd_w1.resize(sys.dimension);
                    nd_w2.resize(sys.dimension);
                    nd_y_scratch.resize(sys.dimension);
                    nd_f_scratch.resize(sys.dimension);
                    const std::size_t max_dense =
                        opts.max_dense_dimension>0 ? opts.max_dense_dimension : 64u;
                    if (sys.jvp==nullptr) {
                        if (sys.has_banded_structure && sys.jacobian_banded) {
                            const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
                            if (sys.lower_bandwidth>max_sz-sys.upper_bandwidth ||
                                sys.lower_bandwidth+sys.upper_bandwidth==max_sz) {
                                scratch_ok = false;
                            } else {
                                const std::size_t jw = sys.lower_bandwidth+sys.upper_bandwidth+1u;
                                if (jw!=0u && sys.dimension>max_sz/jw) scratch_ok = false;
                                else nd_jac_scratch.resize(jw*sys.dimension);
                            }
                        } else if (sys.jacobian_dense && sys.dimension<=max_dense) {
                            const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
                            if (sys.dimension>max_sz/sys.dimension) scratch_ok = false;
                            else nd_jac_scratch.resize(sys.dimension*sys.dimension);
                        }
                    }
                } catch (const std::bad_alloc &) {
                    scratch_ok = false;
                }
                if (!scratch_ok) {
                    nd_guard.reset();
                    ++w.fallbacks;
                }
            } else {
                ++w.fallbacks;
            }
        }
    }
    CoworkScheduler scheduler;
    PersistentExplicitSession rk;
    Rodas5pWorkspace stiff;
    auto budget=cfg.max_attempts;
    auto &route=result.last_route;
    bool restart=true;
    result.outputs=1;
    for (size_t k=1;k<times.size();++k) {
        if (!budget) { status=MOSAIC_RESOURCE_EXHAUSTED; break; }
        auto y=states.data()+(k-1)*sys.dimension;
        const double *completed=nullptr;
        if (probe && budget>1 && w.cuda_kernel_launches<16) {
            double J[4]{};
            ++w.jacobian_evals;
            status=sys.jacobian_dense(ctx,times[k-1],y,2,J);
            if (status!=MOSAIC_OK) break;
            try {
                probe->submit(caps,{J[0],J[1],J[2],J[3],times[k]-times[k-1]},k,budget,w);
            } catch(const std::runtime_error &) { probe.reset(); ++w.fallbacks; }
        } else if (nd_guard.handle && budget>1 && w.cuda_kernel_launches<32 &&
                   companion.api()->probe_has_free_slot(nd_guard.handle)) {
            if (build_orthogonal_probe_basis(sys.dimension, 0x9e3779b97f4a7c15ULL + k,
                                             nd_v1.data(), nd_v2.data())==MOSAIC_OK) {
                const auto jst = evaluate_probe_basis_jw(
                    sys, ctx, opts, times[k-1], y, nullptr, nd_v1.data(), nd_v2.data(),
                    sys.dimension, nd_y_scratch.data(), nd_f_scratch.data(),
                    nd_jac_scratch.empty() ? nullptr : nd_jac_scratch.data(),
                    nd_jac_scratch.size(), w, nd_w1.data(), nd_w2.data());
                if (jst==MOSAIC_OK) {
                    int submitted=0;
                    if (companion.api()->probe_submit_jvp(
                            nd_guard.handle, &caps, sys.dimension, nd_v1.data(), nd_w1.data(),
                            nd_v2.data(), nd_w2.data(), times[k]-times[k-1], k, &budget, &w,
                            &submitted)!=MOSAIC_OK) {
                        nd_guard.reset();
                        ++w.fallbacks;
                    }
                } else {
                    nd_guard.reset();
                    ++w.fallbacks;
                }
            }
        }
        AdaptiveStepConfig local=cfg;
        local.max_attempts=budget;
        if (route==MOSAIC_ROUTE_DOPRI5_RHS) {
            if (restart) {
                status=rk.configure(ExplicitRkMethod::Dopri5,sys,ctx,y,times.data()+k-1,
                                    times.size()-k+1,local);
                if(status!=MOSAIC_OK) break;
                restart=false;
            }
            auto before=rk.counters();
            SessionAdvance advance{};
            status=rk.advance_to(times[k],budget,{},&advance);
            auto delta=rk.counters();
            delta.rhs_evals-=before.rhs_evals;
            delta.accepted_steps-=before.accepted_steps;
            delta.rejected_steps-=before.rejected_steps;
            mosaic_work_counters_accumulate(&w,&delta);
            budget-=delta.accepted_steps+delta.rejected_steps;
            if(status==MOSAIC_OK && rk.checkpoint().t!=times[k]) status=MOSAIC_RESOURCE_EXHAUSTED;
            completed=rk.checkpoint().y;
        } else {
            status=stiff.configure(Rodas5pBackend::Dense,sys,ctx,opts.derivative_policy,
                                   y,times[k-1],times[k],local);
            if(status!=MOSAIC_OK) break;
            status=stiff.solve_to_end();
            const auto &delta=stiff.counters();
            mosaic_work_counters_accumulate(&w,&delta);
            budget-=delta.accepted_steps+delta.rejected_steps;
            completed=stiff.current_state();
        }
        if(status!=MOSAIC_OK) break;
        // Poll the hint for this interval only. Computed trajectories are
        // committed exclusively by the native integration driver.
        if (probe) {
            try {
                auto hint=probe->poll(k,w);
                if (hint && k+1<times.size()) {
                    const bool implicit=route==MOSAIC_ROUTE_RODAS5P_DENSE;
                    const auto next=scheduler.select(route,*hint,k,caps,
                        implicit?cost.implicit_ns:cost.explicit_ns,
                        implicit?cost.explicit_ns:cost.implicit_ns);
                    if(next!=route) {
                        route=next;
                        restart=true;
                        ++result.transitions;
                    } else ++w.shadow_probes_discarded;
                } else if(hint) ++w.shadow_probes_discarded;
            } catch(const std::runtime_error &) { probe.reset(); ++w.fallbacks; }
        } else if (nd_guard.handle) {
            int ready=0, regime_raw=0;
            if (companion.api()->probe_poll(nd_guard.handle, k, &w, &ready, &regime_raw, nullptr)!=MOSAIC_OK) {
                nd_guard.reset();
                ++w.fallbacks;
            } else if (ready) {
                const auto hint=static_cast<Regime>(regime_raw);
                if (hint!=Regime::Invalid && k+1<times.size()) {
                    const bool implicit=route==MOSAIC_ROUTE_RODAS5P_DENSE;
                    const auto next=scheduler.select(route,hint,k,caps,
                        implicit?cost.implicit_ns:cost.explicit_ns,
                        implicit?cost.explicit_ns:cost.implicit_ns);
                    if (next!=route && (next==MOSAIC_ROUTE_DOPRI5_RHS ||
                                        next==MOSAIC_ROUTE_RODAS5P_DENSE)) {
                        route=next;
                        restart=true;
                        ++result.transitions;
                    } else ++w.shadow_probes_discarded;
                } else if (hint!=Regime::Invalid) {
                    ++w.shadow_probes_discarded;
                }
            }
        }
        std::copy_n(completed,sys.dimension,y+sys.dimension);
        ++result.outputs;
    }
    if(probe) try { probe->finish(w); } catch(const std::runtime_error &) { ++w.fallbacks; }
    nd_guard.reset();
    return result;
}
} // namespace mosaic_ode
