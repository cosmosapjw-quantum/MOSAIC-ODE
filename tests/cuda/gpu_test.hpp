#pragma once
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <vector>
#include <cstdio>
#include <cmath>
#include <algorithm>
#define CHECK(x) do { if(!(x)) throw std::runtime_error(#x); } while(false)
#define CUDA(x) CHECK((x)==cudaSuccess)
template<class T>
struct DeviceBuffer {
    T* data{};
    size_t n;
    explicit DeviceBuffer(size_t size) : n(size) { CUDA(cudaMalloc(reinterpret_cast<void **>(&data),n*sizeof(T))); }
    DeviceBuffer(const DeviceBuffer &)=delete;
    DeviceBuffer &operator=(const DeviceBuffer &)=delete;
    ~DeviceBuffer(){cudaFree(data);}
    void put(const T *in){CUDA(cudaMemcpy(data,in,n*sizeof(T),cudaMemcpyHostToDevice));}
    std::vector<T> get() const {
        std::vector<T> out(n);
        CUDA(cudaMemcpy(out.data(),data,n*sizeof(T),cudaMemcpyDeviceToHost));
        return out;
    }
};
