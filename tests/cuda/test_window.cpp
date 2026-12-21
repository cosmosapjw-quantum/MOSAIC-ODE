#include "gpu_test.hpp"
#include "mosaic_ode/window.hpp"
#include "mosaic_ode/poly_backbone.hpp"
using namespace mosaic_ode::gpu;
using P=Preconditioner;

void windows(Equation eq,int n,std::vector<double> initial,double h) {
    DeviceBuffer<double> start(n),out(n*64);
    DeviceBuffer<WindowInfo> info(1);
    start.put(initial.data());
    auto run=[&](int width,P pre,int budget=16,bool full=false) {
        CHECK(window_bdf1(eq,n,width,full,pre,start.data,h,1e-13,budget,out.data,info.data,0)==MOSAIC_OK);
        auto r=info.get()[0];
        CHECK(r.status==MOSAIC_OK && r.max_residual<=1e-13);
        return r;
    };
    CHECK(window_bdf1(eq,n,64,false,P::Jacobi,start.data,h,1e-13,16,out.data,info.data,0)==MOSAIC_INVALID_ARGUMENT);
    for(int width:{1,2,4,8}) {
        auto x=initial;
        std::vector<double> seq;
        for(int i=0;i<width;i++) {
            start.put(x.data()); run(1,P::Triangular);
            auto tmp=out.get();
            std::copy_n(tmp.begin(),n,x.begin());
            seq.insert(seq.end(),x.begin(),x.end());
        }
        start.put(initial.data());
        int iterations[3]{};
        double diff=0;
        for(auto pre:{P::Jacobi,P::Overlap,P::Triangular}) {
            auto r=run(width,pre);
            CHECK(r.width==width);
            iterations[static_cast<int>(pre)]=r.iterations;
            auto y=out.get();
            for(int i=0;i<width;i++) {
                double *v=y.data()+n*i;
                auto old=i? v-n : initial.data();
                double f[3]{};
                if(eq.model==Model::Linear) f[0]=eq.parameter*v[0];
                if(eq.model==Model::VanDerPol) {
                    f[0]=v[1]; f[1]=eq.parameter*(1-v[0]*v[0])*v[1]-v[0];
                }
                if(eq.model==Model::Robertson) {
                    f[0]=-.04*v[0]+1e4*v[1]*v[2]; f[2]=3e7*v[1]*v[1]; f[1]=-f[0]-f[2];
                }
                for(int j=0;j<n;j++) {
                    CHECK(std::abs(v[j]-old[j]-h*f[j])<=1.01e-13);
                    diff=std::max(diff,std::abs(v[j]-seq[i*n+j]));
                }
            }
        }
        std::printf("n=%d W=%d jacobi=%d overlap=%d triangular=%d diff=%.3g\n",
                    n,width,iterations[0],iterations[1],iterations[2],diff);
        CHECK(diff<=1e-12);
        if(width>=4) CHECK(iterations[2]<iterations[0] && iterations[1]<iterations[0]);
    }
    CHECK(run(8,P::Overlap,0).width==1);
    CHECK(start.get()==initial);
    CHECK(run(64,P::Triangular,16,true).width==64);
}
int main() try {
    windows({Model::Linear,-5},1,{1},.02);
    windows({Model::Robertson,0},3,{1,0,0},1e-5);
    windows({Model::VanDerPol,100},2,{2,0},1e-4);
    DeviceBuffer<double> x(4),v(4),z(4);
    const double dir[]{1,2,3,4};
    x.put(dir);v.put(dir);
    CHECK(window_jvp({Model::Linear,-2},1,4,.5,x.data,v.data,z.data,MOSAIC_DERIV_FORBIDDEN,0)==MOSAIC_PERMISSION_DENIED);
    CHECK(window_jvp({Model::Linear,-2},1,4,.5,x.data,v.data,z.data,MOSAIC_DERIV_PROVIDED_ONLY,0)==MOSAIC_OK);
    CHECK(z.get()==std::vector<double>({2,3,4,5}));
    const auto &t=mosaic_ode::frozen_rodas5p_tableau();
    DeviceBuffer<double> A(64),C(64),input(4),stages(32);
    A.put(t.A.data());C.put(t.C.data());
    const double y[]{0.25,0.5,1.,1.5};
    input.put(y);
    constexpr double h=.01,a=-3,b=.125;
    CHECK(causal_sweep(A.data,C.data,t.gamma,a,b,input.data,4,h,stages.data,0)==MOSAIC_OK);
    auto gpu=stages.get();
    for(int k=0;k<4;k++) {
        double u[8]{};
        for(int i=0;i<8;i++) {
            double s=y[k];
            for(int j=0;j<i;j++) s+=t.A[8*i+j]*u[j];
            double r=a*s+b*s*s;
            for(int j=0;j<i;j++) r+=(t.C[8*i+j]/h)*u[j];
            u[i]=r/(1./(h*t.gamma)-(a+2*b*y[k]));
            CHECK(u[i]==gpu[8*k+i]);
        }
    }
    std::puts("causal 32/32 stages bitwise equal");
    return 0;
} catch(const std::exception &e){std::fprintf(stderr,"%s\n",e.what());return 1;}
