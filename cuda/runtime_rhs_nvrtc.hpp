#pragma once
#include <string>
#include <vector>
namespace weaveode::cuda_jit {
struct PtxResult {
    std::string PTX;
    std::string log;
};
PtxResult compile_to_ptx(const std::string &, const std::string &, const std::vector<std::string> &);
}
