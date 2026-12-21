#include "mosaic_ode/libtorch_runtime.hpp"
#include "runtime_rhs_nvrtc.hpp"
#include <cuda.h>
#include <nvrtc.h>
#include <openssl/sha.h>
#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace mosaic_ode::gpu {
namespace {
using namespace std::chrono;
namespace fs = std::filesystem;
std::string digest(const std::string &data) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(data.data()), data.size(), hash);
    std::string key;
    constexpr char hex[] = "0123456789abcdef";
    for (auto b : hash) {
        key += hex[b >> 4];
        key += hex[b & 15];
    }
    return key;
}

// Closed expression set, no source interpolation from the caller.
std::string emit(Model model) {
    std::string src = "__device__ double rhs(const double *x,int s,int j,double a){";
    switch (model) {
    case Model::Linear:
        src += "return a*x[j*s];";
        break;
    case Model::Robertson:
        src += R"(double r1=-0.04*x[0]+1e4*x[s]*x[2*s], r3=3e7*x[s]*x[s];
                  return j==0?r1:(j==1?-r1-r3:r3);)";
        break;
    case Model::VanDerPol:
        src += "return j==0?x[s]:a*(1.-x[0]*x[0])*x[s]-x[0];";
        break;
    default:
        throw std::invalid_argument("unsupported RHS");
    }
    return src + "}"
#include "fused_rhs_residual.cu"
    ;
}

void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char *message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(message ? message : "CUDA driver error");
    }
}
} // namespace

struct FusedResidual::Impl {
    CUmodule module{};
    CUfunction fn{};
    Equation eq{};
    bool hit = false;
    ~Impl() { if (module) cuModuleUnload(module); }
};

FusedResidual::FusedResidual(Equation eq, const fs::path &cache, mosaic_work_counters &work)
    : impl_(std::make_unique<Impl>()) {
    if (!std::isfinite(eq.parameter)) throw std::invalid_argument("nonfinite RHS parameter");
    impl_->eq = eq;
    auto source = emit(eq.model);
    int device, major, minor;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop,device) != cudaSuccess ||
        cudaFree(nullptr) != cudaSuccess || nvrtcVersion(&major,&minor) != NVRTC_SUCCESS)
        throw std::runtime_error("CUDA or NVRTC unavailable");
    std::vector<std::string> options{
        "--gpu-architecture=compute_" + std::to_string(prop.major) + std::to_string(prop.minor),
        "--std=c++17", "--fmad=false"};
    auto key = "soa-v1/f64/abi" + std::to_string(MOSAIC_ODE_ABI_VERSION) + "/" +
        std::to_string(major) + "." + std::to_string(minor);
    for (const auto &o : options) key += "/" + o;
    key = digest(key + "/" + source);
    fs::create_directories(cache);
    const auto file = cache / (key + ".ptx");
    std::ifstream input(file, std::ios::binary);
    if (input) {
        std::string data{std::istreambuf_iterator<char>(input), {}};
        if (data.size()>65 && data.back()=='\0' && data.substr(0,64)==digest(key+data.substr(64)) &&
            cuModuleLoadData(&impl_->module,data.data()+64)==CUDA_SUCCESS) impl_->hit = true;
    }
    if (!impl_->hit) {
        auto start = steady_clock::now();
        weaveode::cuda_jit::PtxResult result;
        try {
            result = weaveode::cuda_jit::compile_to_ptx(source,"mosaic.cu",options);
        } catch (...) {
            work.nvrtc_compile_ns += duration_cast<nanoseconds>(steady_clock::now()-start).count();
            throw;
        }
        work.nvrtc_compile_ns += duration_cast<nanoseconds>(steady_clock::now()-start).count();
        check(cuModuleLoadData(&impl_->module,result.PTX.c_str()));
        // Publish only a full, successfully loaded cache entry.
        auto tmp = file.string() + "." + std::to_string(getpid()) + "." +
            std::to_string(reinterpret_cast<uintptr_t>(impl_.get()));
        std::ofstream out(tmp, std::ios::binary);
        out << digest(key+result.PTX) << result.PTX;
        out.close();
        std::error_code error;
        if (out) fs::rename(tmp,file,error);
        if (!out || error) fs::remove(tmp,error);
    }
    check(cuModuleGetFunction(&impl_->fn,impl_->module,"nvrtc_fused_rhs_residual_wrms_kernel"));
}

FusedResidual::~FusedResidual() = default;
bool FusedResidual::cache_hit() const { return impl_->hit; }

mosaic_status FusedResidual::launch(const StridedCandidateView &v, double h, double rtol,
                                   cudaStream_t stream, mosaic_work_counters &work) const noexcept {
    if (!v.count || v.count>v.pitch || v.pitch>256 || !v.dimension || v.dimension>4096 ||
        !v.state || !v.previous || !v.atol || !v.residual || !v.active || !v.score ||
        !(h>0) || !std::isfinite(h) || !(rtol>=0) || !std::isfinite(rtol) ||
        (impl_->eq.model==Model::Robertson && v.dimension!=3) ||
        (impl_->eq.model==Model::VanDerPol && v.dimension!=2)) return MOSAIC_INVALID_ARGUMENT;
    auto x = v;
    int dim = v.dimension, pitch = v.pitch;
    void *args[]{&x.state,&x.residual,&x.score,&x.previous,&x.atol,&x.active,
                 &dim,&pitch,&h,&rtol,&impl_->eq.parameter};
    ++work.cuda_kernel_launches;
    if (cuLaunchKernel(impl_->fn,v.count,1,1,32,1,1,0,stream,args,nullptr)!=CUDA_SUCCESS)
        return MOSAIC_INTERNAL_ERROR;
    return MOSAIC_OK; // completion is asynchronous, invalid candidates have +Inf score
}
} // namespace mosaic_ode::gpu
