// Re-encode accepted states from the independently replayed P58 shadow.
// Exercise P06's real snapshot/restore path. Never use this packet to
// resume a different controller. The P58 attempt digest remains separate.
#include "p56_api.hpp"
#include "mosaic_ode/step_fingerprint.hpp"
#include "mosaic_ode/trajectory_cuda_kernels.hpp"
#include <cstdio>
#include <vector>

int main() {
    static_assert(sizeof(p56::Trace)==48);
    int hdr[3];
    if (std::fread(hdr,sizeof(int),3,stdin)!=3) return 2;
    int n=hdr[0],k=hdr[1],split=hdr[2];
    if(n<32 || n>32768 || n%2 || k<1 || k>p56::limit || split<0 || split>k) return 2;
    std::vector<p56::Trace> trace(k);
    std::vector<double> y(n);
    if(std::fread(trace.data(),sizeof(p56::Trace),k,stdin)!=size_t(k)) return 3;
    mosaic_ode::StepFingerprintChain chain;
    std::string prefix=chain.hex_string();
    // Transfer only chain state and offset. In particular handoff_active=0.
    mosaic_traj_handoff_state packet{};
    packet.struct_size=sizeof(packet);
    auto resume=[&](){
        chain.snapshot_state(packet.rolling_fp_state);
        packet.step_id_offset=chain.step_count();
        prefix=chain.hex_string();
        chain.reset();
        chain.restore_state(packet.rolling_fp_state,packet.step_id_offset);
    };
    if(!split) resume();
    int accepted=0;
    double next=0.;
    for(int i=0;i<k;++i) {
        const auto& a=trace[i];
        if(std::fread(y.data(),sizeof(double),n,stdin)!=size_t(n) || a.t!=next ||
           a.reserved || (a.accept!=0 && a.accept!=1) || !(a.h>0.) ||
           !std::isfinite(a.err) || a.err<0. || (a.err<=1.)!=bool(a.accept)) return 4;
        if(!a.accept) continue;
        next=i+1==k?10.:trace[i+1].t;
        if(std::abs((a.t+a.h)-next)>4e-15 || !chain.update(accepted,a.t,next,n,y.data())) return 5;
        if(++accepted==split) resume();
    }
    if(accepted<split || next!=10. || std::fgetc(stdin)!=EOF) return 6;
    std::printf("{\"prefix\":\"%s\",\"chain\":\"%s\",\"count\":%d,\"split\":%d,\"abi_size\":%zu}\n",
                prefix.c_str(),chain.hex_string().c_str(),accepted,split,sizeof(packet));
}
