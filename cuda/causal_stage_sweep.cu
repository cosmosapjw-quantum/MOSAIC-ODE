#include "mosaic_ode/window.hpp"
#include <cmath>

namespace mosaic_ode::gpu {
namespace {
__global__ void causal_rosenbrock_stage_sweep_kernel(const double *A, const double *C,
    double gamma, double a, double b, const double *states, double h, double *out) {
    __shared__ double u[8];
    const int i=threadIdx.x;
    const double y=states[blockIdx.x];
    const double shifted=1./(h*gamma)-(a+2*b*y);
    u[i]=(a*y+b*y*y)/shifted;
    for(int pass=1;pass<=7;pass++) {
        __syncthreads();
        double z=y;
        for(int j=0;j<i;++j) z+=A[8*i+j]*u[j];
        double f=a*z+b*z*z;
        for(int j=0;j<i;++j) f+=(C[8*i+j]/h)*u[j];
        __syncthreads();
        u[i]=f/shifted;
    }
    out[blockIdx.x*8+i]=u[i];
}

// The diagonal time block is I-hJ. A two-time-block overlap uses the
// previous block's independent correction, not a concurrent partial write.
__device__ void evaluate(Equation eq,const double *x,int n,double *f,double J[3][3]) {
    if(eq.model==Model::Linear) {
        for(int j=0;j<n;++j) { f[j]=eq.parameter*x[j]; J[j][j]=eq.parameter; }
    } else if(eq.model==Model::VanDerPol) {
        f[0]=x[1]; f[1]=eq.parameter*(1.-x[0]*x[0])*x[1]-x[0];
        J[0][1]=1; J[1][0]=-2*eq.parameter*x[0]*x[1]-1;
        J[1][1]=eq.parameter*(1.-x[0]*x[0]);
    } else {
        f[0]=-.04*x[0]+1e4*x[1]*x[2]; f[2]=3e7*x[1]*x[1]; f[1]=-f[0]-f[2];
        J[0][0]=-.04; J[0][1]=1e4*x[2]; J[0][2]=1e4*x[1];
        J[2][1]=6e7*x[1];
        for(int j=0;j<3;++j) J[1][j]=-J[0][j]-J[2][j];
    }
}
__device__ bool solve(int n, const double *matrix, const double *rhs, double *dst) {
    double a[3][4]{};
    for(int i=0;i<n;i++) {
        for(int j=0;j<n;j++) a[i][j]=matrix[i*3+j];
        a[i][n]=rhs[i];
    }
    for(int i=0;i<n;i++) {
        int p=i;
        for(int j=i+1;j<n;j++) if(fabs(a[j][i])>fabs(a[p][i])) p=j;
        if(!isfinite(a[p][i]) || a[p][i]==0) return false;
        for(int k=i;k<=n;k++) { double z=a[i][k]; a[i][k]=a[p][k]; a[p][k]=z; }
        for(int j=i+1;j<n;j++) {
            const double ratio=a[j][i]/a[i][i];
            for(int k=i+1;k<=n;k++) a[j][k]-=ratio*a[i][k];
        }
    }
    for(int i=n-1;i>=0;i--) {
        double v=a[i][n];
        for(int j=i+1;j<n;j++) v-=a[i][j]*dst[j];
        dst[i]=v/a[i][i];
        if(!isfinite(dst[i])) return false;
    }
    return true;
}

__global__ void window_block_schwarz_kernel(Equation eq,int n,int requested,
    Preconditioner pre,const double *initial,double h,double tol,int budget,double *out,WindowInfo *info) {
    __shared__ double z[64][3], diag[64][9], rhs[64][3], delta[64][3], norm[64];
    __shared__ int failed, done;
    int i=threadIdx.x;
    for(int attempt=0;attempt<2;attempt++) {
        const int width=attempt?1:requested;
        if(i==0) { done=0; failed=0; }
        if(i<width) for(int j=0;j<n;j++) z[i][j]=initial[j];
        __syncthreads();
        for(int iter=0;iter<=(attempt?16:budget);iter++) {
            if(i<width) {
                double f[3]{}, J[3][3]{};
                evaluate(eq,z[i],n,f,J);
                norm[i]=0;
                for(int j=0;j<n;j++) {
                    const double prev=i?z[i-1][j]:initial[j];
                    rhs[i][j]=h*f[j]-(z[i][j]-prev);
                    if (!isfinite(rhs[i][j])) atomicExch(&failed,1);
                    norm[i]=fmax(norm[i],fabs(rhs[i][j]));
                    for(int k=0;k<n;k++) diag[i][3*j+k]=(j==k)-h*J[j][k];
                }
            }
            __syncthreads();
            if(i==0) {
                double error=0;
                for(int k=0;k<width;k++) error=fmax(error,norm[k]);
                done=!failed && error<=tol;
                *info={width,iter,error,done?MOSAIC_OK:MOSAIC_NUMERICAL_FAILURE};
            }
            __syncthreads();
            if(done) {
                if(i<width) for(int j=0;j<n;j++) out[i*n+j]=z[i][j];
                return;
            }
            if(__syncthreads_or(failed) || iter==(attempt?16:budget)) break;
            if(pre==Preconditioner::Triangular) {
                if(i==0) for(int k=0;k<width;k++) {
                    if(k) for(int j=0;j<n;j++) rhs[k][j]+=delta[k-1][j];
                    if(!solve(n,diag[k],rhs[k],delta[k])) { atomicExch(&failed,1); break; }
                }
            } else if(i<width) {
                if(i && pre==Preconditioner::Overlap) {
                    double prev[3]{};
                    if(!solve(n,diag[i-1],rhs[i-1],prev)) atomicExch(&failed,1);
                    for(int j=0;j<n;j++) delta[i][j]=rhs[i][j]+prev[j];
                } else for(int j=0;j<n;j++) delta[i][j]=rhs[i][j];
                if(!solve(n,diag[i],delta[i],delta[i])) atomicExch(&failed,1);
            }
            __syncthreads();
            if(__syncthreads_or(failed)) break;
            if(i<width) for(int j=0;j<n;j++) z[i][j]+=delta[i][j];
            __syncthreads();
        }
        __syncthreads();
        if(requested==1) return;
    }
}
}
mosaic_status window_bdf1(Equation eq,int dim,int width,bool allow_full,Preconditioner p,
    const double *initial,double h,double tol,int budget,double *out,WindowInfo *info,cudaStream_t stream) {
    if((p!=Preconditioner::Jacobi && p!=Preconditioner::Overlap && p!=Preconditioner::Triangular) ||
       !initial || !out || initial==out || !info || dim<1 || dim>3 ||
       !(h>0) || !std::isfinite(h) || !(tol>0) || !std::isfinite(tol) ||
       !std::isfinite(eq.parameter) || width<1 || width>64 || budget<0 || budget>64 ||
       (!allow_full && width!=1 && width!=2 && width!=4 && width!=8) ||
       !(eq.model==Model::Linear || (eq.model==Model::Robertson && dim==3) ||
         (eq.model==Model::VanDerPol && dim==2))) return MOSAIC_INVALID_ARGUMENT;
    window_block_schwarz_kernel<<<1,width,0,stream>>>(eq,dim,width,p,initial,h,tol,budget,out,info);
    return cudaGetLastError()==cudaSuccess?MOSAIC_OK:MOSAIC_INTERNAL_ERROR;
}
__global__ void factor_jvp(Equation eq,int n,double h,const double *states,
                           const double *directions,double *out) {
    const int i=threadIdx.x;
    double rhs[3]{}, J[3][3]{};
    evaluate(eq,states+i*n,n,rhs,J);
    for(int j=0;j<n;j++) {
        double v=directions[i*n+j]-(i?directions[(i-1)*n+j]:0.);
        for(int k=0;k<n;k++) v-=h*J[j][k]*directions[i*n+k];
        out[i*n+j]=v;
    }
}
mosaic_status window_jvp(Equation eq,int n,int width,double h,const double *x,
    const double *v,double *out,mosaic_derivative_policy permission,cudaStream_t stream) {
    if(permission!=MOSAIC_DERIV_PROVIDED_ONLY && permission!=MOSAIC_DERIV_ALLOW_FD)
        return MOSAIC_PERMISSION_DENIED;
    if(!x || !v || !out || out==v || out==x || width<1 || width>64 || n<1 || n>3 ||
       !std::isfinite(h) || !(h>0) || !std::isfinite(eq.parameter) ||
       !(eq.model==Model::Linear || (eq.model==Model::Robertson && n==3) ||
         (eq.model==Model::VanDerPol && n==2))) return MOSAIC_INVALID_ARGUMENT;
    factor_jvp<<<1,width,0,stream>>>(eq,n,h,x,v,out);
    return cudaGetLastError()==cudaSuccess?MOSAIC_OK:MOSAIC_INTERNAL_ERROR;
}

mosaic_status causal_sweep(const double *A,const double *C,double gamma,double a,double b,
    const double *states,int count,double h,double *stages,cudaStream_t stream) {
    if(!A || !C || !states || !stages || count<1 || count>256 || !(h>0) || !(gamma>0) ||
       !std::isfinite(gamma) || !std::isfinite(h) || !std::isfinite(a) || !std::isfinite(b))
        return MOSAIC_INVALID_ARGUMENT;
    causal_rosenbrock_stage_sweep_kernel<<<count,8,0,stream>>>(A,C,gamma,a,b,states,h,stages);
    return cudaGetLastError()==cudaSuccess?MOSAIC_OK:MOSAIC_INTERNAL_ERROR;
}
}
