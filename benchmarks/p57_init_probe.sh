#!/usr/bin/env bash
# Run in an empty directory with CUDA development headers and a C++ compiler.
# Each row gives variant, cuInit, cuDeviceGet, primary retain, bind, alloc, free, outer (ms).
set -euo pipefail
py=${PYTHON:-python3}
mkdir bin tmp
cat >tmp/split.cpp <<'CPP'
#include <cuda.h>
#include <chrono>
#include <cstdio>
using C=std::chrono::steady_clock;
int main(){
C::time_point a=C::now(),b;void* unused=nullptr;
#define TIME(x) {auto rc=(x);if(rc){fprintf(stderr,#x " rc=%d\n",int(rc));return 1;}b=C::now();printf("%.4lf ",std::chrono::duration<double,std::milli>(b-a).count());a=b;}
CUdevice d;CUcontext c;CUdeviceptr p;
TIME(cuInit(0));TIME(cuDeviceGet(&d,0));TIME(cuDevicePrimaryCtxRetain(&c,d));TIME(cuCtxSetCurrent(c));TIME(cuMemAlloc(&p,30000000));TIME(cuMemFree(p));puts("");
}
CPP
g++ -I/usr/local/cuda/include tmp/split.cpp -lcuda -o bin/split && "$py" - <<'PY'
import os,subprocess,time
for i in (0,1,2,3,4,4,3,2,1,0):
 d=[{},dict(CUDA_FORCE_PRELOAD_LIBRARIES='0'),dict(CUDA_DISABLE_JIT='1'),dict(CUDA_DISABLE_JIT='1',CUDA_DEVICE_MAX_CONNECTIONS='1'),dict(CUDA_DISABLE_JIT='1',CUDA_DEVICE_MAX_CONNECTIONS='1',CUDA_MODULE_LOADING='EAGER')][i]
 t=time.monotonic_ns()
 p=subprocess.run(['bin/split'],env={**os.environ,**d},stdout=subprocess.PIPE)
 print(i,p.stdout.decode().strip(),(time.monotonic_ns()-t)/1e6)
PY
"$py" - <<'PY'
import os,subprocess,time
for i in (0,1,2,3,3,2,1,0,1,0,3,2,2,3,0,1):
 d=[{},dict(CUDA_DEVICE_MAX_CONNECTIONS='1'),dict(CUDA_DEVICE_MAX_CONNECTIONS='1',CUDA_SCALE_LAUNCH_QUEUES='0.25x'),dict(CUDA_DEVICE_MAX_CONNECTIONS='1',CUDA_SCALE_LAUNCH_QUEUES='0.25x',CUDA_DEVICE_MAX_COPY_CONNECTIONS='1',CUDA_DISABLE_JIT='1')][i]
 t=time.monotonic_ns()
 p=subprocess.run(['bin/split'],env={**os.environ,**d},stdout=subprocess.PIPE)
 print(i,p.stdout.decode().strip(),(time.monotonic_ns()-t)/1e6)
PY
