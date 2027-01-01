// Chebyshev history of a symmetric generator. Independent native binaries.
// stdin: three int32 (n, degree of graph, modes), kappa, u, index[d,n], rate[d,n].
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>
#include <cblas.h>
#ifdef __CUDACC__
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#define CUDA(call) do { auto rc=(call); if(rc!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(rc));return 5;} } while(0)

__global__ void evolve(int n,int d,int m,const int* ix,const double* w,double* q) {
    auto grid=cooperative_groups::this_grid();
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    for (int k=1;k<m;++k) {
        if (i<n) {
            auto* a=q+(k-1)*n;
            double u=a[i],v=u;
            for (int j=i;j<d*n;j+=n) v+=w[j]*(a[ix[j]]-u);
            a[n+i]=(k==1)?v:2*v-a[i-n];
        }
        grid.sync();
    }
}

__global__ void sample(int n,int m,const double* q,const double* b,double* out,double mean) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int t=blockIdx.y;
    if(i<n) {
        double z=0;
        for(int k=0;k<m;++k) z+=b[t*m+k]*q[k*n+i];
        out[t*n+i]=mean+z;
    }
}
#endif

template<class T> bool read_all(std::vector<T>& x) {
    return std::fread(x.data(),sizeof(T),x.size(),stdin)==x.size();
}

int main() {
    int hdr[3];
    double kap;
    if(std::fread(hdr,4,3,stdin)!=3 || std::fread(&kap,8,1,stdin)!=1) return 2;
    int n=hdr[0],d=hdr[1],m=hdr[2];
    if(n<2 || n>4096 || d<1 || d>6 || m<2 || m>1024 ||
       !(kap>=0 && std::isfinite(kap))) return 2;
    std::vector<double> u(n),w(n*d),out(101*n);
    std::vector<int> ix(n*d);
    if(!read_all(u) || !read_all(ix) || !read_all(w) || std::fgetc(stdin)!=EOF) return 2;
    using Clock=std::chrono::steady_clock;
    const auto t0=Clock::now();
    double r=0;
    for(int i=0;i<n;++i) {
        if(!std::isfinite(u[i])) return 3;
        double s=0;
        for(int j=i;j<n*d;j+=n) {
            int h=ix[j];
            if(h<0 || h>=n || !(w[j]>=0)) return 3;
            if(!w[j]) continue;
            if(i==h) return 3;
            for(int l=i;l<j;l+=n) if(ix[l]==h && w[l]) return 3;
            bool symmetric=false;
            for(int l=h;l<n*d;l+=n) if(ix[l]==i && w[l]==w[j]) symmetric=true;
            if(!symmetric) return 3;
            s+=w[j];
        }
        r=std::max(r,s);
    }
    if(!(r>0 && std::isfinite(r))) return 3;
    const double mean=std::accumulate(u.begin(),u.end(),0.)/n;
    double norm=0;
    for(double& x:u) { x-=mean; norm=std::hypot(norm,x); }
    if(!(std::isfinite(norm) &&
         4*norm*std::exp(std::hypot(r,double(m))-r-m*std::asinh(m/r))<=1.00001e-12))
        return 3;
    for(double& x:w) x/=r;
    // Gauss-Chebyshev interpolation. Cosines reduced to 4m entries.
    std::vector<double> cs(4*m),t(m*m),e(101*m),b(101*m);
    for(int j=0;j<4*m;++j) cs[j]=std::cos(std::acos(-1.)*j/(2*m));
    for(int j=0;j<m;++j) {
        for(int k=0;k<m;++k)
            t[j*m+k]=cs[((2*j+1)*k)%(4*m)]*((k?2.:1.)/m);
        for(int a=0;a<=100;++a)
            e[a*m+j]=std::exp((a*.01)*(r*(cs[2*j+1]-1)-kap));
    }
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,101,m,m,1.,e.data(),m,
                t.data(),m,0.,b.data(),m);
    std::fill_n(b.data(),m,0.);
    b[0]=1.;
#ifdef __CUDACC__
    constexpr int gpu=1;
    int *di=nullptr,cap=0;
    double *dw=nullptr,*q=nullptr,*db=nullptr,*y=nullptr;
    cudaDeviceProp props{};
    CUDA(cudaGetDeviceProperties(&props,0));
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&cap,evolve,128,0));
    int blocks=(n+127)/128;
    if(!props.cooperativeLaunch || blocks>cap*props.multiProcessorCount) return 4;
    CUDA(cudaMalloc(&di,4*n*d));
    CUDA(cudaMalloc(&dw,8*n*d));
    CUDA(cudaMalloc(&q,8*n*m));
    CUDA(cudaMalloc(&db,8*101*m));
    CUDA(cudaMalloc(&y,8*101*n));
    CUDA(cudaMemcpy(di,ix.data(),4*n*d,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(dw,w.data(),8*n*d,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(db,b.data(),8*101*m,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(q,u.data(),8*n,cudaMemcpyHostToDevice));
    void* args[]={&n,&d,&m,&di,&dw,&q};
    CUDA(cudaLaunchCooperativeKernel((void*)evolve,blocks,128,args));
    sample<<<dim3(blocks,101),128>>>(n,m,q,db,y,mean);
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(out.data(),y,8*101*n,cudaMemcpyDeviceToHost));
    for(void* p:{(void*)di,(void*)dw,(void*)q,(void*)db,(void*)y}) CUDA(cudaFree(p));
#else
    constexpr int gpu=0;
    std::vector<double> q(n*m);
    std::copy(u.begin(),u.end(),q.begin());
    for(int k=1;k<m;++k) {
        const auto* a=q.data()+(k-1)*n;
        auto* z=q.data()+k*n;
        std::copy_n(a,n,z);
        for(int j=0;j<n*d;j+=n) {
            for(int i=0;i<n;++i) z[i]+=w[j+i]*(a[ix[j+i]]-a[i]);
        }
        if(k!=1) for(int i=0;i<n;++i) z[i]=2*z[i]-a[i-n];
    }
    std::fill(out.begin(),out.end(),mean);
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,101,n,m,1.,b.data(),m,
                q.data(),n,1.,out.data(),n);
#endif
    if(!std::all_of(out.begin(),out.end(),[](double x){return std::isfinite(x);})) return 6;
    auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t0).count();
    std::fprintf(stderr,"{\"gpu\":%d,\"core_ns\":%lld,\"m\":%d,\"r\":%.17g}\n",gpu,
                 static_cast<long long>(ns),m,r);
    return std::fwrite(out.data(),8,out.size(),stdout)==out.size()?0:7;
}
