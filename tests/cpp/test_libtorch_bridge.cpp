#include "weaveode/c_api.h"
#include "weaveode/candidate_bundle.hpp"

#include <torch/torch.h>
#if defined(WEAVEODE_LIBTORCH_HAS_CUDA)
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    constexpr std::size_t n_candidates = 4;
    constexpr std::size_t dimension = 3;

    weaveode::CandidateBundle bundle(n_candidates, dimension);
    for (std::size_t i = 0; i < n_candidates; ++i) {
        for (std::size_t j = 0; j < dimension; ++j) {
            const std::size_t idx = i * dimension + j;
            bundle.states()[idx] = 0.25 * static_cast<double>(i + 1) + 0.1 * static_cast<double>(j);
            bundle.residuals()[idx] = 1e-4 * static_cast<double>(i + 1) * static_cast<double>(j + 1);
        }
    }
    const std::vector<double> scales{1e-3, 2e-3, 4e-3};
    std::vector<double> c_scores(n_candidates, 0.0);
    if (weaveode_wrms_scores(
            bundle.residuals().data(), n_candidates, dimension, scales.data(), c_scores.data()) !=
        WEAVEODE_OK) {
        std::cerr << "weaveode_wrms_scores failed\n";
        return 1;
    }

    auto host_opts = torch::TensorOptions().dtype(torch::kFloat64);
    torch::Tensor states_view = torch::from_blob(
        bundle.states().data(),
        {static_cast<int64_t>(n_candidates), static_cast<int64_t>(dimension)},
        host_opts);
    torch::Tensor residuals_view = torch::from_blob(
        bundle.residuals().data(),
        {static_cast<int64_t>(n_candidates), static_cast<int64_t>(dimension)},
        host_opts);
    if (states_view.data_ptr<double>() != bundle.states().data() ||
        residuals_view.data_ptr<double>() != bundle.residuals().data()) {
        std::cerr << "LibTorch zero-copy blob pointer mismatch\n";
        return 2;
    }

    torch::Tensor scales_t = torch::tensor(scales, host_opts);
    torch::Tensor host_wrms =
        torch::sqrt(torch::mean(torch::square(residuals_view / scales_t), /*dim=*/1));
    for (std::size_t i = 0; i < n_candidates; ++i) {
        const double diff = std::abs(host_wrms[static_cast<int64_t>(i)].item<double>() - c_scores[i]);
        if (!std::isfinite(diff) || diff > 1e-15) {
            std::cerr << "CPU LibTorch WRMS mismatch at " << i << ": diff=" << diff << "\n";
            return 3;
        }
    }

    bool cuda_verified = false;
    if (torch::cuda::is_available()) {
#if defined(WEAVEODE_LIBTORCH_HAS_CUDA)
        auto spec_stream = c10::cuda::getStreamFromPool(/*isHighPriority=*/false);
        c10::cuda::CUDAStreamGuard guard(spec_stream);
#endif
        auto dev_res = residuals_view.to(torch::kCUDA, torch::kFloat64);
        auto dev_scales = scales_t.to(torch::kCUDA, torch::kFloat64);
        auto dev_wrms =
            torch::sqrt(torch::mean(torch::square(dev_res / dev_scales), /*dim=*/1)).to(torch::kCPU);

        // Verify mixed-precision FP32 proposal path stays finite and bounded before FP64 gate.
        auto dev_states_f32 = states_view.to(torch::kCUDA, torch::kFloat32);
        auto encoder = torch::eye(static_cast<int64_t>(dimension),
                                  torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        auto proposal_f32 = 0.25f * torch::tanh(torch::matmul(dev_states_f32, encoder));
        auto proposal_f64 = proposal_f32.to(torch::kCPU, torch::kFloat64);
        if (!torch::all(torch::isfinite(proposal_f64)).item<bool>()) {
            std::cerr << "CUDA LibTorch proposal returned non-finite values\n";
            return 4;
        }
        for (std::size_t i = 0; i < n_candidates; ++i) {
            const double diff =
                std::abs(dev_wrms[static_cast<int64_t>(i)].item<double>() - c_scores[i]);
            if (!std::isfinite(diff) || diff > 1e-14) {
                std::cerr << "CUDA LibTorch FP64 WRMS mismatch at " << i << ": diff=" << diff << "\n";
                return 5;
            }
        }
        cuda_verified = true;
    }

    std::cout << "libtorch_bridge_smoke: OK (cuda_verified=" << (cuda_verified ? "true" : "false")
              << ")\n";
    return 0;
}
