// Cached vs uncached cooperative-grid check. The right sides are manufactured on
// the host from the physical row stencil. Check the original system after
// every solve and require actual row swaps, including at a CTA separator.
// nvcc -O3 --fmad=false -std=c++17 -arch=sm_86 tests/cuda/test_p58_small.cu -o test_p58
#include "../../benchmarks/p58_small_schur.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
constexpr int nrhs = 8;
constexpr int t = p56::TILE;

#define CK(call) do { auto rc_ = (call); if (rc_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s at line %d\n", cudaGetErrorString(rc_), __LINE__); \
    std::exit(2); } } while (false)

template<bool Cached>
__global__ void linear(int n, double shift, double q, const double* y,
                       const double* b, double* x, p56::Node* a, int* flag, double* mail) {
    p56::factor(n,y,shift,q,a,flag);
    if (*flag) return;
    if constexpr (Cached) {
#ifdef MOSAIC_P58_REGISTER
        p56::small::Cache cache;
#else
        __shared__ p56::small::Cache cache;
#endif
        p56::small::gather(n,a,cache);
        for (int r=0; r<nrhs; ++r) {
            p56::small::solve(n,b+2*n*r,x+2*n*r,mail,flag,cache);
            if (*flag) return;
        }
    } else {
        for (int r=0; r<nrhs; ++r) {
            p56::solve(n,b+2*n*r,x+2*n*r,a,flag);
            if (*flag) return;
        }
    }
}

enum class Mode { regular, local_swap, interface_swap, singular, near, bad_interface,
                  bad_y, bad_rhs };

double max_error=0., max_eta=0.;
int solved=0, veto=0;

bool trial(int n, Mode mode, int side=0) {
    const int m=(n+t-1)/t, dim=2*n;
    if (m > p56::small::limit_tiles) return false;
    const bool standard=mode==Mode::regular || mode==Mode::bad_y || mode==Mode::bad_rhs;
    const bool cross=mode==Mode::interface_swap || mode==Mode::bad_interface;
    const bool reject=mode==Mode::singular || mode==Mode::near || mode==Mode::bad_interface ||
                      mode==Mode::bad_y || mode==Mode::bad_rhs;
    double shift=standard ? 50. : cross ? 3. : 1.;
    double q=standard ? .02*(n+1.)*(n+1.) : cross ? 0. : 1.;
    std::vector<double> y(dim), truth(nrhs*dim), b(nrhs*dim), x(nrhs*dim);
    for (int i=0; i<n; ++i) {
        y[2*i]=standard ? 1.+.85*std::sin(.14*i) : 1.;
        y[2*i+1]=standard ? 3.+.12*std::cos(.09*i) : 3.;
    }
    // For n=3, q=shift=1, middle v=25/6, the eliminated diagonal is
    // singular while det(W)=-182/3. The partition must be rejected.
    if (mode==Mode::singular || mode==Mode::near)
        y[3]=25./6.+(mode==Mode::near ? std::ldexp(double(side),-40) : 0.);
    if (mode==Mode::bad_interface) y[2*t+1]=25./6.+std::ldexp(double(side),-40);
    for (int j=0; j<nrhs*dim; ++j)
        truth[j]=std::sin(.013*j+.3)+.5*std::cos(.27*j+.5);
    auto stencil=[&](const double* src, int i, int c) {
        const long double u=y[2*i], v=y[2*i+1];
        const long double p=src[2*i], z=src[2*i+1];
        long double jac=c==0 ? (2*u*v-4)*p+u*u*z : (3-2*u*v)*p-u*u*z;
        const int j=2*i+c;
        const long double center=src[j], left=i ? src[j-2] : 0., right=i+1<n ? src[j+2] : 0.;
        return shift*center - jac - q*(left-2*center+right);
    };
    for (int r=0;r<nrhs;++r)
        for (int j=0;j<dim;++j)
            b[r*dim+j]=static_cast<double>(stencil(truth.data()+r*dim,j/2,j%2));
    if (mode==Mode::bad_y) y.back()=std::numeric_limits<double>::quiet_NaN();
    if (mode==Mode::bad_rhs) b.back()=std::numeric_limits<double>::infinity();

    double *dy, *db, *dx, *mail;
    CK(cudaMalloc(&mail,128*sizeof(double)));
    int *df, fail=-1, swapped=0;
    p56::Node* da;
    CK(cudaMalloc(&dy,sizeof(double)*dim));
    CK(cudaMalloc(&db,sizeof(double)*b.size()));
    CK(cudaMalloc(&dx,sizeof(double)*b.size()));
    CK(cudaMalloc(&da,sizeof(p56::Node)*m*t));
    CK(cudaMalloc(&df,sizeof(int)));
    CK(cudaMemcpy(dy,y.data(),sizeof(double)*dim,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db,b.data(),sizeof(double)*b.size(),cudaMemcpyHostToDevice));
    std::vector<double> control(x.size());
    int ref_fail=-1;
    void* args[]={&n,&shift,&q,&dy,&db,&dx,&da,&df,&mail};
    for (bool cached : {false,true}) {
        CK(cudaMemset(df,0,sizeof(int)));
        CK(cudaMemset(dx,0xff,sizeof(double)*b.size()));
        // Poison unused slots differently. A stale factor cannot gain
        // agreement by inheriting global memory from the previous arm.
        CK(cudaMemset(da,cached ? 0xff : 0x00,sizeof(p56::Node)*m*t));
        const auto kernel=cached ? linear<true> : linear<false>;
        CK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(kernel),dim3(m),dim3(t),args,0,0));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&fail,df,sizeof(int),cudaMemcpyDeviceToHost));
        if (!cached) ref_fail=fail;
        if (!fail)
            CK(cudaMemcpy(cached ? x.data() : control.data(),dx,sizeof(double)*b.size(),
                          cudaMemcpyDeviceToHost));
    }
    if (fail==0) {
        if (mode==Mode::local_swap || mode==Mode::interface_swap) {
            p56::Node observed{};
            CK(cudaMemcpy(&observed,da+(cross ? t : 1),sizeof(observed),cudaMemcpyDeviceToHost));
            swapped=observed.lu.flip;
        }
    }
    CK(cudaFree(mail)); CK(cudaFree(dy)); CK(cudaFree(db)); CK(cudaFree(dx)); CK(cudaFree(da)); CK(cudaFree(df));
    if (ref_fail!=fail || (!fail && std::memcmp(control.data(),x.data(),sizeof(double)*x.size()))) {
        std::fprintf(stderr,"P56/P58 Schur disagreement n=%d side=%d\n",n,side);
        return false;
    }
    if (reject) {
        if (fail==1) ++veto;
        return fail==1;
    }
    if (fail || ((mode==Mode::local_swap || mode==Mode::interface_swap) && swapped!=1)) return false;
    for (int r=0;r<nrhs;++r) {
        double norm=0., rhs=0., sol=0., res=0., err=0.;
        for (int j=0;j<dim;++j) {
            const int i=j/2, k=dim*r+j;
            const double u=y[2*i], v=y[2*i+1];
            const double row=j%2==0 ? std::abs(shift+2*q+4-2*u*v)+u*u :
                std::abs(2*u*v-3)+std::abs(shift+2*q+u*u);
            if (!std::isfinite(x[k])) return false;
            norm=std::max(norm,row+q*((i>0)+(i+1<n)));
            rhs=std::max(rhs,std::abs(b[k]));
            sol=std::max(sol,std::abs(x[k]));
            err=std::max(err,std::abs(truth[k]-x[k]));
            const long double residual=stencil(x.data()+dim*r,i,j%2)-b[k];
            res=std::max(res,static_cast<double>(std::abs(residual)));
        }
        const double eta=res/(norm*sol+rhs);
        max_error=std::max(max_error,err);
        max_eta=std::max(max_eta,eta);
        if (!(err<=1.e-11 && eta<=1.e-11)) return false;
        ++solved;
    }
    return true;
}
} // namespace

int main() {
    int dev=0, ok=0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&ok,cudaDevAttrCooperativeLaunch,dev));
    if (!ok) { std::fprintf(stderr,"No cooperative launch support\n"); return 2; }
    for (int n:{1,2,3,31,32,33,127,128,129,255,256,257,384,513,1024,1025,1921,2048,2049,3072,3841,3968,3969,4095,4096}) {
        if (!trial(n,Mode::regular)) {
            std::fprintf(stderr,"solve failed n=%d max_error=%g max_eta=%g\n",n,max_error,max_eta);
            return 1;
        }
    }
    if (!trial(3,Mode::local_swap) || !trial(129,Mode::interface_swap)) {
        std::fprintf(stderr,"local or interface pivot not used\n");
        return 1;
    }
    for (int side : {-1,0,1}) {
        if (!trial(3,side ? Mode::near : Mode::singular,side) ||
            !trial(129,Mode::bad_interface,side)) {
            std::fprintf(stderr,"pivot veto failed side=%d\n",side);
            return 1;
        }
    }
    if (!trial(257,Mode::bad_y) || !trial(129,Mode::bad_rhs)) {
        std::fprintf(stderr,"veto failed after %d guards\n",veto);
        return 1;
    }
    std::printf("{\"solves\":%d,\"veto\":%d,\"max_error\":%.17g,\"max_eta\":%.17g}\n",
                solved,veto,max_error,max_eta);
}
