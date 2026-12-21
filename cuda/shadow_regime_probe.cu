#include "mosaic_ode/cowork.hpp"
#include <cmath>
#include <stdexcept>

namespace mosaic_ode {
namespace {
void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
__global__ void shadow_regime_probe_kernel(const ProbeInput *input, Regime *result) {
    const auto x=*input;
    double scale=fmax(fmax(fabs(x.a),fabs(x.b)),fmax(fabs(x.c),fabs(x.d)));
    if (!(x.window>0) || !isfinite(x.window) || !isfinite(x.a) || !isfinite(x.b)
        || !isfinite(x.c) || !isfinite(x.d)) { *result=Regime::Invalid; return; }
    if (!scale) { *result=Regime::Nonstiff; return; }
    const double trace=(x.a/scale+x.d/scale)*0.5;
    const double diff=(x.a/scale-x.d/scale)*0.5;
    const double discr=diff*diff+(x.b/scale)*(x.c/scale);
    // A large imaginary part alone is not a reason to use an implicit method.
    if (discr<0 && -discr>trace*trace) *result=Regime::Oscillatory;
    else {
        double decay=(sqrt(fmax(0.,discr))-trace)*scale;
        *result=decay*x.window>24 ? Regime::Stiff : Regime::Nonstiff;
    }
}

struct Packet { ProbeInput input; Regime result; };
struct Slot {
    Packet *host{}, *device{};
    cudaEvent_t event{};
    uint64_t generation{};
    bool pending{};
    ~Slot() {
        if(event) cudaEventDestroy(event);
        if(device) cudaFree(device);
        if(host) cudaFreeHost(host);
    }
};
}

struct ShadowProbe::Impl {
    Slot slots[2];
    cudaStream_t stream{};
    int attempts{};
    ~Impl() { if(stream) cudaStreamSynchronize(stream); }
};
ShadowProbe::ShadowProbe(gpu::DeviceArena &arena) : data_(new Impl) {
    data_->stream=arena.stream(gpu::Lane::Spec);
    for(auto &s:data_->slots) {
        check(cudaMallocHost(&s.host,sizeof(Packet)));
        check(cudaMalloc(&s.device,sizeof(Packet)));
        check(cudaEventCreateWithFlags(&s.event,cudaEventDisableTiming));
    }
}
ShadowProbe::~ShadowProbe()=default;
bool ShadowProbe::submit(const mosaic_capabilities_result_v2 &caps,const ProbeInput &in,
    uint64_t gen,uint64_t &budget,mosaic_work_counters &w) {
    if (caps.status!=MOSAIC_OK || !caps.shadow_probe_eligible || !caps.gpu_cowork_eligible ||
        !(caps.eligible_route_mask & (1u<<MOSAIC_ROUTE_RODAS5P_DENSE)) ||
        !budget || data_->attempts>=16) return false;
    for(auto &s:data_->slots) if(!s.pending) {
        ++data_->attempts;
        --budget;
        auto stream=data_->stream;
        s.generation=gen;
        s.host->input=in;
        check(cudaMemcpyAsync(&s.device->input,&s.host->input,sizeof(in),cudaMemcpyHostToDevice,stream));
        w.cuda_h2d_bytes+=sizeof(in);
        shadow_regime_probe_kernel<<<1,1,0,stream>>>(&s.device->input,&s.device->result);
        ++w.cuda_kernel_launches;
        check(cudaGetLastError());
        check(cudaMemcpyAsync(&s.host->result,&s.device->result,sizeof(Regime),cudaMemcpyDeviceToHost,stream));
        w.cuda_d2h_bytes+=sizeof(Regime);
        check(cudaEventRecord(s.event,stream));
        s.pending=true;
        return true;
    }
    return false;
}
std::optional<Regime> ShadowProbe::poll(uint64_t gen,mosaic_work_counters &w) {
    for(auto &s:data_->slots) if(s.pending) {
        auto status=cudaEventQuery(s.event);
        if(status==cudaErrorNotReady) continue;
        check(status);
        s.pending=false;
        if (s.generation==gen && s.host->result!=Regime::Invalid) return s.host->result;
        ++w.shadow_probes_discarded;
    }
    return {};
}
void ShadowProbe::finish(mosaic_work_counters &w) {
    for(auto &s:data_->slots) if(s.pending) {
        check(cudaEventSynchronize(s.event));
        ++w.shadow_probes_discarded;
        s.pending=false;
    }
}
} // namespace mosaic_ode
