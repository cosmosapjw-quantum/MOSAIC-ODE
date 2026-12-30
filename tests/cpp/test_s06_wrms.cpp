#include "mosaic_ode/poly_backbone.hpp"
#include <cassert>
#include <cstdio>
using namespace mosaic_ode;
int main() {
    PersistentExplicitSession s;
    for(int mode : {1,0,2}) {
        const double y[]={1.,0.}, t[]={0.,1.};
        AdaptiveStepConfig c{};
        c.rtol=0.; c.atol=4.4e-4; c.initial_step=1.;
        mosaic_system_vtable_v2 sys{};
        sys.abi_version=MOSAIC_ODE_ABI_VERSION;
        sys.dimension=2;
        sys.system_scope=MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.rhs=[](void*,double,const double* y,std::size_t,double* f){f[0]=y[0]; f[1]=0.; return MOSAIC_OK;};
        assert(s.configure(ExplicitRkMethod::Dopri5,sys,nullptr,y,t,2,c)==MOSAIC_OK);
        SessionAdvance adv{};
        assert(s.advance_one_orbit_step(1,{},&adv,{8,0},8)==MOSAIC_INVALID_ARGUMENT);
        assert(s.advance_one_orbit_step(1,{},&adv,{8,1},8)==MOSAIC_INVALID_ARGUMENT);
        auto status=mode==0 ? s.advance_one_step(1,{},&adv) :
          (mode==1 ? s.advance_one_orbit_step(1,{},&adv,{8,1},9) : s.advance_one_orbit_step(1,{},&adv,{1,8},9));
        assert(status==MOSAIC_OK);
        printf("mode %d accepted=%lu rejected=%lu\n",mode,s.counters().accepted_steps,s.counters().rejected_steps);
        assert(s.counters().accepted_steps==unsigned(mode!=1));
        assert(s.counters().rejected_steps==unsigned(mode==1));
    }
}
