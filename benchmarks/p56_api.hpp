#pragma once
#include "p56_common.hpp"
#include <chrono>

namespace p56 {
using Clock = std::chrono::steady_clock;
inline long long elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
struct Stats {
    long long setup, h2d, kernel, d2h, release;
    int blocks, capacity, launches, code;
    unsigned long long checkpoint;
};
constexpr int limit = 2048;
using Suffix = int (*)(State*, int, const double*, const double*, double*,
                      Trace*, double*, Stats*);
}  // namespace p56
