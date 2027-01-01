// Opt-in, lazily opened by the native calibration runner. No process-wide reset.
#include "p56_api.hpp"
#include "p58_small_device.cuh"
#include <cmath>
#include <cstddef>

namespace p56 {
// This entry runs only after the measured four-step gate, in the same
// process as the solve. It never dereferences a solver-owned pointer.
// The device's primary context is shared by the host threads.
extern "C" int p57_prepare(int cells) {
    if (cells < 16 || cells > TILE*TILE) return -1;
    int device = 0;
    cudaError_t rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return int(rc);
    rc = cudaSetDevice(device);
    if (rc != cudaSuccess) return int(rc);
    cudaFuncAttributes attr{};
    return int(cudaFuncGetAttributes(&attr,
        cells <= TILE*small::limit_tiles ? integrate_small :
        (cells <= TILE*cached::limit_tiles ? integrate_cached : integrate)));
}
extern "C" int p56_suffix_v1(State *host, int cells, const double *input,
        const double *times, double *out, Trace *ledger, double *history, Stats *stats) {
    const auto start = Clock::now();
    if (!host || !input || !times || !out || !stats || cells < 16 || cells > TILE*TILE ||
        host->next < 1 || host->next > 100 || host->fail || host->status ||
        host->attempts < 0 || host->attempts >= limit || host->accepted < 0 ||
        host->rejected < 0 || host->attempts-host->accepted != host->rejected ||
        !std::isfinite(host->prev) || (host->prev != -1. && host->prev < 0.) ||
        host->prev > 1. || unsigned(host->prev_rejected) > 1u ||
        !(host->t >= times[host->next-1] && host->t < times[host->next]) ||
        !(host->h > 0.) || !std::isfinite(host->h) || !(host->max_eta >= 0. && host->max_eta <= 1e-11) ||
        (!!ledger != !!history)) return -1;
    for (int j=0; j<101; ++j) if (times[j] != .1*j) return -1;
    if (host->attempts == 0 || host->attempts >= limit) return -1;
    *stats = {};
    const int blocks = stats->blocks = (cells+TILE-1)/TILE;
    const size_t m = 2*cells;
    int sm = 0, coop = 0, active = 0, device = 0;
    void *ptr = nullptr;
    auto finish = [&](int code) {
        const auto a = Clock::now();
        if (ptr) {
            const int rc = cudaFree(ptr);
            if (!code) code = rc;
        }
        stats->release = elapsed(a);
        return stats->code = code;
    };
#define P56_TRY(expr) do { cudaError_t rc = (expr); if (rc != cudaSuccess) return finish(int(rc)); } while (0)
    P56_TRY(cudaGetDevice(&device));
    P56_TRY(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device));
    P56_TRY(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
    // A cooperative grid must fit simultaneously. Keep P56 on grids
    // beyond the two-level shared cache's physical separator capacity.
    const auto kernel = blocks <= small::limit_tiles ? integrate_small :
        (blocks <= cached::limit_tiles ? integrate_cached : integrate);
    P56_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, TILE, 0));
    stats->capacity = active * sm;
    if (!coop || blocks > stats->capacity) return finish(-2);
    const size_t doubles = 101 + m + 101*m + 12*m + 4*blocks + 128;
    const size_t nodes = size_t(blocks)*TILE*sizeof(Node);
    const size_t audit = history ? limit*(sizeof(Trace) + m*sizeof(double)) : 0;
    static_assert(sizeof(State)%8 == 0 && sizeof(Node)%8 == 0 && sizeof(Trace)%8 == 0);
    P56_TRY(cudaMalloc(&ptr, sizeof(State)+nodes+doubles*sizeof(double)+audit+sizeof(unsigned long long)));
    auto *s = static_cast<State*>(ptr);
    auto *echo = reinterpret_cast<unsigned long long*>(static_cast<char*>(ptr)+sizeof(State)+nodes+doubles*sizeof(double)+audit);
    void *tree = s+1;
    auto *y = reinterpret_cast<double*>(static_cast<char*>(tree)+nodes);
    auto *sched = y+m, *outputs = sched+101, *scratch = outputs+101*m;
    Trace *trace = ledger ? reinterpret_cast<Trace*>(y+doubles) : nullptr;
    double *ys = trace ? reinterpret_cast<double*>(trace+limit) : nullptr;
    stats->setup = elapsed(start);
    auto t = Clock::now();
    P56_TRY(cudaMemcpy(s,host,sizeof(State),cudaMemcpyHostToDevice));
    P56_TRY(cudaMemcpy(y,input,m*sizeof(double),cudaMemcpyHostToDevice));
    P56_TRY(cudaMemcpy(sched,times,101*sizeof(double),cudaMemcpyHostToDevice));
    stats->h2d = elapsed(t);
    int cap = limit;
    void *args[] = {&s,&cells,&y,&sched,&outputs,&scratch,&trace,&ys,&cap,&tree,&echo};
    t = Clock::now();
    P56_TRY(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(kernel),
                                       dim3(blocks),dim3(TILE),args,0,nullptr));
    ++stats->launches;
    P56_TRY(cudaStreamSynchronize(nullptr));
    stats->kernel = elapsed(t);
    t = Clock::now();
    State result{};
    P56_TRY(cudaMemcpy(&result,s,sizeof(State),cudaMemcpyDeviceToHost));
    P56_TRY(cudaMemcpy(&stats->checkpoint,echo,sizeof(*echo),cudaMemcpyDeviceToHost));
    if (stats->checkpoint != packet(*host)) return finish(-4);
    if (result.status || result.fail || result.next != 101 || result.t != times[100] ||
        result.attempts <= host->attempts || result.attempts > limit ||
        result.accepted <= host->accepted || result.rejected < host->rejected ||
        result.attempts-result.accepted != result.rejected ||
        !(result.max_eta >= host->max_eta && result.max_eta <= 1e-11)) {
        return finish(-10-result.status);
    }
    const int j = host->attempts;
    if (history) {
        P56_TRY(cudaMemcpy(ledger+j,trace+j,(result.attempts-j)*sizeof(Trace),cudaMemcpyDeviceToHost));
        P56_TRY(cudaMemcpy(history+j*m,ys+j*m,(result.attempts-j)*m*sizeof(double),cudaMemcpyDeviceToHost));
    }
    const size_t offset = host->next*m;
    P56_TRY(cudaMemcpy(out+offset, outputs+offset, (101*m-offset)*sizeof(double),cudaMemcpyDeviceToHost));
    stats->d2h = elapsed(t);
    for (size_t i=offset; i<101*m; ++i)
        if (!std::isfinite(out[i])) return finish(-3);
    const int done = finish(0);
    if (!done) *host = result;
    return done;
#undef P56_TRY
}
} // namespace p56
