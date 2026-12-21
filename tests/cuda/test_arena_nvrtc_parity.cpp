#include "mosaic_ode/libtorch_runtime.hpp"
#include "weaveode/c_api.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <unistd.h>
#ifdef MOSAIC_CUPTI
#include <cupti.h>
#include <atomic>
#endif

using namespace mosaic_ode::gpu;
namespace fs = std::filesystem;
#define CHECK(e) do { if(!(e)) throw std::runtime_error(#e); } while(false)
#define CUDA(e) CHECK((e)==cudaSuccess)
static mosaic_work_counters work{};
static long long max_score=0, max_residual=0;
static unsigned long tested=0;
#ifdef MOSAIC_CUPTI
static std::atomic<bool> monitor{false};
static std::atomic<int> allocations{0}, callbacks{0};
static void CUPTIAPI trace(void *, CUpti_CallbackDomain, CUpti_CallbackId, const void *data) {
    auto *info = static_cast<const CUpti_CallbackData *>(data);
    if (monitor) ++callbacks;
    if (monitor && info->callbackSite==CUPTI_API_ENTER &&
        (std::strncmp(info->functionName,"cudaMalloc",10)==0 ||
         std::strncmp(info->functionName,"cudaFree",8)==0)) ++allocations;
}
#endif
static long long ulp(double a, double b) {
    if(a==b) return 0;
    CHECK(std::isfinite(a) && std::isfinite(b) && std::signbit(a)==std::signbit(b));
    return std::abs(std::bit_cast<long long>(a)-std::bit_cast<long long>(b));
}
template<class T>
void upload(T *dst, const std::vector<T> &data, cudaStream_t stream) {
    CUDA(cudaMemcpyAsync(dst,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice,stream));
    work.cuda_h2d_bytes+=data.size()*sizeof(T);
}
template<class T>
void download(std::vector<T> &data, T *src, cudaStream_t stream) {
    CUDA(cudaMemcpyAsync(data.data(),src,data.size()*sizeof(T),cudaMemcpyDeviceToHost,stream));
    work.cuda_d2h_bytes+=data.size()*sizeof(T);
}

static void run(FusedResidual &kernel, Equation eq, int pitch, int count, int dim, bool profile) {
    DeviceArena arena(pitch,dim);
    auto v = arena.view(count,dim).value();
    CHECK(arena.aliases_tensors(v) && !arena.view(pitch+1,dim) && !arena.view(count,dim+1));
    CHECK(!arena.view(0,dim) && !arena.view(count,0));
    auto commit=arena.stream(Lane::Commit), spec=arena.stream(Lane::Spec), learn=arena.stream(Lane::Learn);
    CHECK(commit!=spec && spec!=learn && learn!=commit);
    std::vector<double> states(pitch*dim,-77), prev(dim,0.125), atol(dim,0.5);
    std::vector<double> residuals(pitch*dim,-42), scores(pitch,-43), y(dim), rhs(dim);
    std::vector<unsigned char> active(pitch,1);
    if (count==3) active[1]=0;
    if (count==33) active.at(0)=active.at(32)=0;
    for(int j=0;j<dim;++j) for(int i=0;i<count;++i)
        states[j*pitch+i]=(i+1)+(j+1)/8192.;
    upload(v.state,states,commit); upload(v.residual,residuals,commit);
    upload(v.score,scores,commit); upload(v.active,active,commit);
    upload(v.atol,atol,commit); upload(v.previous,prev,commit);
    arena.handoff(Lane::Commit,Lane::Spec);
    const double h=1./1024, rtol=0.125;
    auto launch=[&]() {
        CHECK(kernel.launch(v,h,rtol,spec,work)==MOSAIC_OK);
    };
    auto invalid=v;
    invalid.pitch=0;
    CHECK(kernel.launch(invalid,h,rtol,spec,work)==MOSAIC_INVALID_ARGUMENT);
    CHECK(kernel.launch(v,NAN,rtol,spec,work)==MOSAIC_INVALID_ARGUMENT);
    launch();
    arena.synchronize(Lane::Spec,work);
#ifdef MOSAIC_CUPTI
    if(profile) monitor=true;
#endif
    for(int epoch=0;epoch<8;++epoch) {
        launch();
        arena.handoff(Lane::Spec,Lane::Learn);
        arena.handoff(Lane::Learn,Lane::Spec);
    }
    arena.handoff(Lane::Spec,Lane::Commit);
    arena.synchronize(Lane::Commit,work);
#ifdef MOSAIC_CUPTI
    monitor=false;
#endif
    download(scores,v.score,commit);download(residuals,v.residual,commit);
    arena.synchronize(Lane::Commit,work);
    for(int i=0;i<pitch;++i) {
        if(i>=count || !active[i]) {
            CHECK(scores[i]==-43);
            for(int j=0;j<dim;++j) CHECK(residuals[j*pitch+i]==-42);
            continue;
        }
        for(int j=0;j<dim;++j) y[j]=states[j*pitch+i];
        if(eq.model==Model::Linear) {
            for(int j=0;j<dim;++j) rhs[j]=eq.parameter*y[j];
        } else if(eq.model==Model::Robertson) {
            rhs[0]=-0.04*y[0]+1e4*y[1]*y[2]; rhs[2]=3e7*y[1]*y[1]; rhs[1]=-rhs[0]-rhs[2];
        } else {
            rhs[0]=y[1]; rhs[1]=eq.parameter*(1.-y[0]*y[0])*y[1]-y[0];
        }
        double cpu;
        CHECK(weaveode_vector_bdf1_scores_from_rhs(y.data(),rhs.data(),1,dim,prev.data(),h,
              atol.data(),rtol,&cpu)==WEAVEODE_OK);
        long double sum=0;
        for(int j=0;j<dim;++j) {
            const long double r=(long double)y[j]-prev[j]-(long double)h*rhs[j];
            max_residual=std::max(max_residual,ulp(residuals[j*pitch+i],static_cast<double>(r)));
            long double z=r/(atol[j]+rtol*std::max(std::abs(y[j]),std::abs(prev[j])));
            sum+=z*z;
            ++tested;
        }
        max_score=std::max({max_score,ulp(cpu,scores[i]),ulp(scores[i],std::sqrt(sum/dim))});
    }
    std::printf("count=%d dim=%d score_ulp=%lld residual_ulp=%lld\n",count,dim,max_score,max_residual);
    CHECK(max_score<=4 && max_residual<=4);
}

static void extremes(FusedResidual &zero) {
    DeviceArena arena(1,1);
    auto v=*arena.view(1,1);
    auto stream=arena.stream(Lane::Commit);
    upload(v.active,std::vector<unsigned char>{1},stream);
    upload(v.previous,std::vector<double>{0},stream);
    auto check=[&](double x,double atol,double rtol,double expected) {
        upload(v.state,std::vector<double>{x},stream);
        upload(v.atol,std::vector<double>{atol},stream);
        CHECK(zero.launch(v,1.,rtol,stream,work)==MOSAIC_OK);
        std::vector<double> score(1);
        download(score,v.score,stream); arena.synchronize(Lane::Commit,work);
        CHECK(score[0]==expected);
    };
    check(1e308,1e308,1,INFINITY);
    check(0,0,1,INFINITY);
    check(1e308,1,0,1e308);
    check(1e-200,1,0,1e-200);
    check(NAN,1,0,INFINITY);
    check(INFINITY,1,1,INFINITY);
    check(1,-0.1,1,INFINITY);
}
int main(int argc,char **argv) try {
    bool profile=argc>1 && std::strcmp(argv[1],"--profile")==0;
#ifdef MOSAIC_CUPTI
    CUpti_SubscriberHandle subscriber{};
    if(profile) {
        CHECK(cuptiSubscribe(&subscriber,trace,nullptr)==CUPTI_SUCCESS);
        CHECK(cuptiEnableDomain(1,subscriber,CUPTI_CB_DOMAIN_RUNTIME_API)==CUPTI_SUCCESS);
    }
#else
    CHECK(!profile);
#endif
    const auto cache=fs::temp_directory_path()/("mosaic-parity-"+std::to_string(getpid()));
    CHECK(fs::create_directory(cache));
    struct Cleanup {fs::path path; ~Cleanup(){std::error_code ec; fs::remove_all(path,ec);}} cleanup{cache};
    const Equation linear{Model::Linear,-2.};
    double y=1., prev=0., f=0., atol=1., score=-1.;
    auto cpu=[&]() {
        return weaveode_vector_bdf1_scores_from_rhs(&y,&f,1,1,&prev,1.,&atol,1.,&score)
            ==WEAVEODE_OK ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
    };
    auto unavailable=[]() { return MOSAIC_RESOURCE_EXHAUSTED; };
    CHECK(device_or_cpu({Model::Opaque,0},true,work,[](){return MOSAIC_INVALID_ARGUMENT;},cpu)==MOSAIC_OK);
    CHECK(score==0.5 && device_or_cpu(linear,true,work,unavailable,cpu)==MOSAIC_OK);
    CHECK(device_or_cpu(linear,true,work,[&](){
        FusedResidual bad(linear,"/dev/null/no-cache",work);
        return MOSAIC_OK;
    },cpu)==MOSAIC_OK);
    CHECK(device_or_cpu(linear,true,work,[](){return MOSAIC_NUMERICAL_FAILURE;},cpu)==MOSAIC_NUMERICAL_FAILURE);
    CHECK(work.fallbacks==3);
    FusedResidual k(linear,cache,work);
    CHECK(!k.cache_hit() && work.nvrtc_compile_ns);
    auto cold=work.nvrtc_compile_ns;
    FusedResidual zero({Model::Linear,0.},cache,work);
    CHECK(zero.cache_hit() && work.nvrtc_compile_ns==cold);
    extremes(zero);
    run(k,linear,8,3,5,profile);run(k,linear,64,33,257,profile);
    run(k,linear,256,256,4096,profile);
    std::ofstream(fs::directory_iterator(cache)->path())<<"damaged";
    FusedResidual repaired(linear,cache,work);
    CHECK(!repaired.cache_hit());
    for(auto eq : {Equation{Model::Robertson,0},Equation{Model::VanDerPol,100},Equation{Model::VanDerPol,1000}}) {
        FusedResidual other(eq,cache,work);
        CHECK(other.cache_hit()==(eq.parameter==1000));
        run(other,eq,8,5,eq.model==Model::Robertson?3:2,profile);
    }
#ifdef MOSAIC_CUPTI
    if (profile) {
        CHECK(cuptiUnsubscribe(subscriber)==CUPTI_SUCCESS);
        std::printf("cupti_malloc_free=%d\n",allocations.load());
        CHECK(allocations==0 && callbacks>0);
    }
#endif
    std::printf("tested=%lu first_compile_ns=%lu compile_ns=%lu launches=%lu h2d=%lu d2h=%lu sync_ns=%lu\n",
        tested,cold,work.nvrtc_compile_ns,work.cuda_kernel_launches,work.cuda_h2d_bytes,
        work.cuda_d2h_bytes,work.cuda_sync_ns);
    return 0;
} catch(const std::exception &e) {
    std::fprintf(stderr,"%s\n",e.what()); return 1;
}
