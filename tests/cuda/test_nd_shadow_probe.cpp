#include "mosaic_ode/companion_loader.hpp"

#include <dlfcn.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace mosaic_ode;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

namespace {

struct CpuRayleigh {
    Regime regime{Regime::Invalid};
    double nonnorm_res{0.0};
};

CpuRayleigh cpu_rayleigh_reference(
    size_t dim,
    const std::vector<double> &v1,
    const std::vector<double> &w1,
    const std::vector<double> &v2,
    const std::vector<double> &w2,
    double window) {
    if (!(window > 0.0) || !std::isfinite(window)) {
        return {Regime::Invalid, std::numeric_limits<double>::quiet_NaN()};
    }
    double b00 = 0.0, b10 = 0.0, b01 = 0.0, b11 = 0.0;
    double n1_sq = 0.0, n2_sq = 0.0;
    double g00 = 0.0, g11 = 0.0, g01 = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        if (!std::isfinite(v1[i]) || !std::isfinite(w1[i]) ||
            !std::isfinite(v2[i]) || !std::isfinite(w2[i])) {
            return {Regime::Invalid, std::numeric_limits<double>::quiet_NaN()};
        }
        b00 += v1[i] * w1[i];
        b10 += v2[i] * w1[i];
        b01 += v1[i] * w2[i];
        b11 += v2[i] * w2[i];
        n1_sq += w1[i] * w1[i];
        n2_sq += w2[i] * w2[i];
        g00 += v1[i] * v1[i];
        g11 += v2[i] * v2[i];
        g01 += v1[i] * v2[i];
    }
    if (!std::isfinite(b00) || !std::isfinite(b10) || !std::isfinite(b01) ||
        !std::isfinite(b11) || !std::isfinite(n1_sq) || !std::isfinite(n2_sq) ||
        !std::isfinite(g00) || !std::isfinite(g11) || !std::isfinite(g01)) {
        return {Regime::Invalid, std::numeric_limits<double>::quiet_NaN()};
    }
    if (dim == 1) {
        if (std::fabs(g00 - 1.0) > 1.0e-6 || std::fabs(g11) > 1.0e-12) {
            return {Regime::Invalid, std::numeric_limits<double>::quiet_NaN()};
        }
        const double nr = std::sqrt(std::fmax(0.0, n1_sq - b00 * b00));
        const double decay = -b00;
        const Regime reg = (decay * window > 24.0 || nr * window > 24.0)
                               ? Regime::Stiff
                               : Regime::Nonstiff;
        return {reg, nr};
    }
    if (std::fabs(g00 - 1.0) > 1.0e-6 || std::fabs(g11 - 1.0) > 1.0e-6 ||
        std::fabs(g01) > 1.0e-6) {
        return {Regime::Invalid, std::numeric_limits<double>::quiet_NaN()};
    }
    const double nr = std::sqrt(std::fmax(
        0.0, (n1_sq - b00 * b00 - b10 * b10) + (n2_sq - b01 * b01 - b11 * b11)));
    if (nr * window > 24.0) {
        return {Regime::Stiff, nr};
    }
    const double scale =
        std::fmax(std::fmax(std::fabs(b00), std::fabs(b01)),
                  std::fmax(std::fabs(b10), std::fabs(b11)));
    if (scale == 0.0) {
        return {Regime::Nonstiff, nr};
    }
    const double trace = (b00 / scale + b11 / scale) * 0.5;
    const double diff = (b00 / scale - b11 / scale) * 0.5;
    const double discr = diff * diff + (b01 / scale) * (b10 / scale);
    if (discr < 0.0 && -discr > trace * trace) {
        return {Regime::Oscillatory, nr};
    }
    const double decay = (std::sqrt(std::fmax(0.0, discr)) - trace) * scale;
    return {(decay * window > 24.0) ? Regime::Stiff : Regime::Nonstiff, nr};
}

void apply_laplacian_1d(const std::vector<double> &v, std::vector<double> &w, double alpha) {
    const size_t n = v.size();
    for (size_t i = 0; i < n; ++i) {
        const double left = (i > 0) ? v[i - 1] : 0.0;
        const double right = (i + 1 < n) ? v[i + 1] : 0.0;
        w[i] = alpha * (left - 2.0 * v[i] + right);
    }
}

void apply_oscillatory(const std::vector<double> &v, std::vector<double> &w, double omega) {
    const size_t n = v.size();
    for (size_t i = 0; i + 1 < n; i += 2) {
        w[i] = -omega * v[i + 1];
        w[i + 1] = omega * v[i] - 0.01 * v[i + 1];
    }
    if (n % 2 == 1) w[n - 1] = -0.01 * v[n - 1];
}

void apply_jordan(const std::vector<double> &v, std::vector<double> &w, double offdiag) {
    const size_t n = v.size();
    for (size_t i = 0; i + 1 < n; i += 2) {
        w[i] = -0.5 * v[i] + offdiag * v[i + 1];
        w[i + 1] = -0.5 * v[i + 1];
    }
    if (n % 2 == 1) w[n - 1] = -0.5 * v[n - 1];
}

void apply_scaled_identity(const std::vector<double> &v, std::vector<double> &w, double lambda) {
    for (size_t i = 0; i < v.size(); ++i) w[i] = lambda * v[i];
}

CpuRayleigh wait_poll(
    const mosaic_fast_cuda_api_v1 *api,
    void *handle,
    uint64_t generation,
    mosaic_work_counters &work) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline) {
        int ready = 0;
        int regime = 0;
        double nonnorm = 0.0;
        CHECK(api->probe_poll(handle, generation, &work, &ready, &regime, &nonnorm) == MOSAIC_OK);
        if (ready) {
            return {static_cast<Regime>(regime), nonnorm};
        }
        std::this_thread::yield();
    }
    throw std::runtime_error("probe_poll timed out");
}

}  // namespace

int main(int argc, char **argv) try {
    const char *explicit_path = (argc > 1) ? argv[1] : nullptr;

    // 0. Negative caller-header validation check against mosaic_get_fast_cuda_api_v1.
    {
        const char *lib_path = explicit_path ? explicit_path : std::getenv("MOSAIC_CUDA_FAST_LIB");
        CHECK(lib_path != nullptr && lib_path[0] != '\0');
        void *raw = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
        CHECK(raw != nullptr);
        void *sym = dlsym(raw, "mosaic_get_fast_cuda_api_v1");
        CHECK(sym != nullptr);
        mosaic_get_fast_cuda_api_v1_fn get_api = nullptr;
        std::memcpy(&get_api, &sym, sizeof(get_api));

        mosaic_fast_cuda_api_v1 bad{};
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
        bad.abi_version = 99u;
        bad.struct_size = static_cast<uint32_t>(sizeof(bad));
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
        bad.abi_version = MOSAIC_FAST_CUDA_ABI_VERSION;
        bad.struct_size = 8u;
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
        CHECK(get_api(nullptr) == MOSAIC_INVALID_ARGUMENT);
        dlclose(raw);
    }

    mosaic_work_counters load_work{};
    CompanionLoader loader;
    CHECK(loader.load_if_beneficial(CompanionTier::FastCuda, load_work, explicit_path) ==
          CompanionTier::FastCuda);
    CHECK(loader.is_loaded());
    CHECK(load_work.cuda_sync_ns > 0);
    CHECK(load_work.fallbacks == 0);

    const mosaic_fast_cuda_api_v1 *api = loader.api();
    CHECK(api != nullptr);
    CHECK(api->abi_version == MOSAIC_FAST_CUDA_ABI_VERSION);
    CHECK(api->struct_size >= sizeof(mosaic_fast_cuda_api_v1));
    CHECK(api->library_abi_version() == MOSAIC_FAST_CUDA_ABI_VERSION);

    mosaic_capabilities_result_v2 caps{};
    caps.status = MOSAIC_OK;
    caps.gpu_cowork_eligible = 1;
    caps.shadow_probe_eligible = 1;
    caps.eligible_route_mask = 1u << MOSAIC_ROUTE_RODAS5P_BANDED;

    // 1. Verify probe_create bills CUDA init ns into work.cuda_sync_ns.
    mosaic_work_counters create_work{};
    void *handle = nullptr;
    CHECK(api->probe_create(MOSAIC_ND_SHADOW_PROBE_MAX_DIM, &create_work, &handle) == MOSAIC_OK);
    CHECK(handle != nullptr);
    CHECK(create_work.cuda_sync_ns > 0);
    CHECK(api->probe_has_free_slot(handle) == 1);

    // Dimensions spanning [512, 65536] plus edge cases dim = 1 and odd dim = 513.
    const std::vector<size_t> dims{1, 512, 513, 2048, 4096, 65536};
    uint64_t next_gen = 1;

    for (size_t dim : dims) {
        std::vector<double> v1(dim), v2(dim), w1(dim), w2(dim);
        CHECK(build_orthogonal_probe_basis(dim, 0xA5A50000ULL + dim, v1.data(), v2.data()) ==
              MOSAIC_OK);

        auto run_case = [&](const char *label, double window,
                            const std::vector<double> &bv1, const std::vector<double> &bw1,
                            const std::vector<double> &bv2, const std::vector<double> &bw2,
                            Regime expected_mode, bool check_exact_regime,
                            bool require_nonnorm_pos) {
            mosaic_work_counters w{};
            uint64_t budget = 16;
            int submitted = 0;
            const uint64_t gen = next_gen++;
            CHECK(api->probe_submit_jvp(handle, &caps, dim, bv1.data(), bw1.data(), bv2.data(),
                                        bw2.data(), window, gen, &budget, &w, &submitted) ==
                  MOSAIC_OK);
            CHECK(submitted == 1);
            CHECK(budget == 15);
            CHECK(w.cuda_h2d_bytes == 4ULL * dim * sizeof(double));
            CHECK(w.cuda_d2h_bytes == MOSAIC_ND_SHADOW_PROBE_OUTPUT_BYTES);
            CHECK(w.cuda_kernel_launches == 2);

            const auto got = wait_poll(api, handle, gen, w);
            const auto ref = cpu_rayleigh_reference(dim, bv1, bw1, bv2, bw2, window);
            if (ref.regime == Regime::Invalid) {
                CHECK(got.regime == Regime::Invalid);
                CHECK(w.shadow_probes_discarded == 1);
            } else {
                double w_norm_sq = 0.0;
                for (size_t i = 0; i < dim; ++i) {
                    w_norm_sq += bw1[i] * bw1[i] + bw2[i] * bw2[i];
                }
                const double sq_tol = 1.0e-12 * std::fmax(1.0, w_norm_sq);
                const double sq_diff = std::fabs(
                    got.nonnorm_res * got.nonnorm_res - ref.nonnorm_res * ref.nonnorm_res);
                if (sq_diff > sq_tol) {
                    std::fprintf(stderr, "dim=%zu %s nonnorm_sq gpu=%.16g ref=%.16g w2=%.16g\n",
                                 dim, label, got.nonnorm_res * got.nonnorm_res,
                                 ref.nonnorm_res * ref.nonnorm_res, w_norm_sq);
                    throw std::runtime_error("nonnormality residual squared parity mismatch");
                }
                if (ref.nonnorm_res * ref.nonnorm_res > 1.0e-8 * std::fmax(1.0, w_norm_sq)) {
                    const double tol = 1.0e-12 * std::fmax(1.0, ref.nonnorm_res);
                    if (std::fabs(got.nonnorm_res - ref.nonnorm_res) > tol) {
                        std::fprintf(stderr, "dim=%zu %s nonnorm gpu=%.16g ref=%.16g\n",
                                     dim, label, got.nonnorm_res, ref.nonnorm_res);
                        throw std::runtime_error("nonnormality residual parity mismatch");
                    }
                }
                CHECK(got.regime == ref.regime);
                if (check_exact_regime && got.regime != expected_mode) {
                    std::fprintf(stderr, "dim=%zu %s regime got=%d expected=%d\n",
                                 dim, label, static_cast<int>(got.regime),
                                 static_cast<int>(expected_mode));
                    throw std::runtime_error("unexpected regime");
                }
                if (require_nonnorm_pos) {
                    CHECK(got.nonnorm_res > 0.0);
                }
            }
        };

        // 1. Stiff dissipative (-500 * x) and 1D Laplacian for dim >= 512.
        apply_scaled_identity(v1, w1, -500.0);
        apply_scaled_identity(v2, w2, -500.0);
        run_case("stiff_diag", 1.0, v1, w1, v2, w2, Regime::Stiff, true, false);
        if (dim >= 512) {
            apply_laplacian_1d(v1, w1, 250.0);
            apply_laplacian_1d(v2, w2, 250.0);
            run_case("stiff_laplacian", 1.0, v1, w1, v2, w2, Regime::Stiff, true, false);
        }

        // 2. Oscillatory invariant 2D block (nr == 0) + coupled oscillatory+stiff orthogonal mode.
        if (dim >= 512) {
            std::vector<double> ov1(dim, 0.0), ov2(dim, 0.0), ow1(dim, 0.0), ow2(dim, 0.0);
            ov1[0] = 1.0;
            ov2[1] = 1.0;
            apply_oscillatory(ov1, ow1, 1000.0);
            apply_oscillatory(ov2, ow2, 1000.0);
            run_case("oscillatory_invariant", 1.0, ov1, ow1, ov2, ow2,
                     Regime::Oscillatory, true, false);

            // Coupled mild oscillatory + orthogonal stiff mode -> Stiff (not masked by Oscillatory).
            apply_oscillatory(ov1, ow1, 10.0);
            apply_oscillatory(ov2, ow2, 10.0);
            ow1[2] = -500.0;
            run_case("oscillatory_plus_stiff_orth", 1.0, ov1, ow1, ov2, ow2,
                     Regime::Stiff, true, true);

            // Mild random-subspace oscillatory (omega=10, window=1 -> nr ~ 14.1 < 24).
            apply_oscillatory(v1, w1, 10.0);
            apply_oscillatory(v2, w2, 10.0);
            run_case("oscillatory_mild_random", 1.0, v1, w1, v2, w2,
                     Regime::Oscillatory, false, true);
        }

        // 3. Nonstiff mild (-0.1 * x)
        apply_scaled_identity(v1, w1, -0.1);
        apply_scaled_identity(v2, w2, -0.1);
        run_case("nonstiff", 1.0, v1, w1, v2, w2, Regime::Nonstiff, true, false);

        // 4. Non-normal Jordan-like (dim >= 512)
        if (dim >= 512) {
            apply_jordan(v1, w1, 500.0);
            apply_jordan(v2, w2, 500.0);
            run_case("jordan", 1.0, v1, w1, v2, w2, Regime::Stiff, true, true);

            // Adversarial basis hiding eigenvalues while nonnorm_res > 500.
            std::vector<double> av1(dim, 0.0), av2(dim, 0.0), aw1(dim, 0.0), aw2(dim, 0.0);
            av1[1] = 1.0;
            av2[3] = 1.0;
            apply_jordan(av1, aw1, 500.0);
            apply_jordan(av2, aw2, 500.0);
            run_case("jordan_hidden_eig", 1.0, av1, aw1, av2, aw2, Regime::Stiff, true, true);
        }

        // 5. dim = 65536 NaN rejection.
        if (dim == 65536) {
            w1[dim - 1] = std::numeric_limits<double>::quiet_NaN();
            run_case("nan_65536", 1.0, v1, w1, v2, w2, Regime::Invalid, true, false);
        }

        // 6. dim == 1 non-zero v2 rejection (|v2|^2 = 1e-10 > 1e-12).
        if (dim == 1) {
            std::vector<double> bad_v2{1.0e-5};
            run_case("dim1_bad_v2", 1.0, v1, w1, bad_v2, w2, Regime::Invalid, true, false);
        }

        mosaic_work_counters teardown_work{};
        CHECK(api->probe_finish(handle, &teardown_work) == MOSAIC_OK);
        api->probe_destroy(handle, &teardown_work);
        CHECK(teardown_work.cuda_sync_ns > 0);
        CHECK(api->probe_create(MOSAIC_ND_SHADOW_PROBE_MAX_DIM, &teardown_work, &handle) ==
              MOSAIC_OK);
    }

    // 5. Threshold boundaries, invalid windows, non-orthogonal/unnormalized inputs,
    //    NaN/Inf, and generation mismatch discard.
    {
        const size_t dim = 512;
        std::vector<double> v1(dim), v2(dim), w1(dim), w2(dim), v1_scaled(dim);
        CHECK(build_orthogonal_probe_basis(dim, 77, v1.data(), v2.data()) == MOSAIC_OK);
        for (size_t i = 0; i < dim; ++i) v1_scaled[i] = 2.0 * v1[i];
        mosaic_work_counters w{};
        uint64_t budget = 16;
        int submitted = 0;

        apply_scaled_identity(v1, w1, -23.9);
        apply_scaled_identity(v2, w2, -23.9);
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, 100, &budget, &w, &submitted) == MOSAIC_OK);
        CHECK(wait_poll(api, handle, 100, w).regime == Regime::Nonstiff);

        apply_scaled_identity(v1, w1, -24.1);
        apply_scaled_identity(v2, w2, -24.1);
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, 101, &budget, &w, &submitted) == MOSAIC_OK);
        CHECK(wait_poll(api, handle, 101, w).regime == Regime::Stiff);

        // Invalid windows: 0.0, -1.0, NaN, -Inf.
        uint64_t gen = 102;
        uint64_t expected_discards = 0;
        for (double bad_win : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                               -std::numeric_limits<double>::infinity()}) {
            CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(),
                                        w2.data(), bad_win, gen, &budget, &w, &submitted) ==
                  MOSAIC_OK);
            CHECK(wait_poll(api, handle, gen, w).regime == Regime::Invalid);
            ++expected_discards;
            CHECK(w.shadow_probes_discarded == expected_discards);
            ++gen;
        }

        // Non-orthogonal (v1, v1) and unnormalized (2*v1, v2) -> Regime::Invalid.
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v1.data(), w1.data(),
                                    1.0, gen, &budget, &w, &submitted) == MOSAIC_OK);
        CHECK(wait_poll(api, handle, gen, w).regime == Regime::Invalid);
        CHECK(w.shadow_probes_discarded == ++expected_discards);
        ++gen;

        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1_scaled.data(), w1.data(), v2.data(),
                                    w2.data(), 1.0, gen, &budget, &w, &submitted) == MOSAIC_OK);
        CHECK(wait_poll(api, handle, gen, w).regime == Regime::Invalid);
        CHECK(w.shadow_probes_discarded == ++expected_discards);
        ++gen;

        // NaN and Inf data values -> Regime::Invalid.
        w1[dim - 1] = std::numeric_limits<double>::quiet_NaN();
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, gen, &budget, &w, &submitted) == MOSAIC_OK);
        CHECK(wait_poll(api, handle, gen, w).regime == Regime::Invalid);
        CHECK(w.shadow_probes_discarded == ++expected_discards);
        ++gen;

        w1[dim - 1] = std::numeric_limits<double>::infinity();
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, gen, &budget, &w, &submitted) == MOSAIC_OK);
        CHECK(wait_poll(api, handle, gen, w).regime == Regime::Invalid);
        CHECK(w.shadow_probes_discarded == ++expected_discards);
        ++gen;

        // Finish on pending slot bills cuda_sync_ns > 0 and discards slot.
        apply_scaled_identity(v1, w1, -500.0);
        apply_scaled_identity(v2, w2, -500.0);
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, 200, &budget, &w, &submitted) == MOSAIC_OK);
        CHECK(submitted == 1);
        mosaic_work_counters finish_work{};
        CHECK(api->probe_finish(handle, &finish_work) == MOSAIC_OK);
        CHECK(finish_work.shadow_probes_discarded == 1);
        CHECK(finish_work.cuda_sync_ns > 0);

        // Explicit wrong-gen poll check.
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, 201, &budget, &w, &submitted) == MOSAIC_OK);
        bool saw_discard = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (std::chrono::steady_clock::now() < deadline) {
            int ready = 0, regime = 0;
            const auto before = w.shadow_probes_discarded;
            CHECK(api->probe_poll(handle, 999, &w, &ready, &regime, nullptr) == MOSAIC_OK);
            CHECK(ready == 0);
            if (w.shadow_probes_discarded > before) {
                saw_discard = true;
                break;
            }
            std::this_thread::yield();
        }
        CHECK(saw_discard);
    }

    // 6. Double-buffering: 2 simultaneously pending slots + 3rd submit rejected (submitted == 0).
    {
        mosaic_work_counters dw{};
        CHECK(api->probe_finish(handle, &dw) == MOSAIC_OK);
        api->probe_destroy(handle, &dw);
        CHECK(api->probe_create(MOSAIC_ND_SHADOW_PROBE_MAX_DIM, &dw, &handle) == MOSAIC_OK);

        const size_t dim = 65536;
        std::vector<double> v1(dim), v2(dim), w1(dim), w2(dim);
        CHECK(build_orthogonal_probe_basis(dim, 123, v1.data(), v2.data()) == MOSAIC_OK);
        apply_scaled_identity(v1, w1, -500.0);
        apply_scaled_identity(v2, w2, -10.0);

        mosaic_work_counters w{};
        uint64_t budget = 16;
        int s1 = 0, s2 = 0, s3 = 1;
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, 301, &budget, &w, &s1) == MOSAIC_OK);
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, 302, &budget, &w, &s2) == MOSAIC_OK);
        CHECK(s1 == 1 && s2 == 1);
        CHECK(api->probe_has_free_slot(handle) == 0);
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, 303, &budget, &w, &s3) == MOSAIC_OK);
        CHECK(s3 == 0);
        CHECK(budget == 14);
        CHECK(w.cuda_kernel_launches == 4);

        mosaic_work_counters fw{};
        CHECK(api->probe_finish(handle, &fw) == MOSAIC_OK);
        CHECK(fw.shadow_probes_discarded == 2);
        CHECK(fw.cuda_sync_ns > 0);
        CHECK(api->probe_has_free_slot(handle) == 1);
    }

    // 7. Attempt budget exhaustion & max 16 launch cap & permission denial.
    {
        mosaic_work_counters dw{};
        CHECK(api->probe_finish(handle, &dw) == MOSAIC_OK);
        api->probe_destroy(handle, &dw);
        CHECK(api->probe_create(512, &dw, &handle) == MOSAIC_OK);

        const size_t dim = 512;
        std::vector<double> v1(dim), v2(dim), w1(dim), w2(dim);
        CHECK(build_orthogonal_probe_basis(dim, 99, v1.data(), v2.data()) == MOSAIC_OK);
        apply_scaled_identity(v1, w1, -1.0);
        apply_scaled_identity(v2, w2, -1.0);

        mosaic_work_counters w{};
        auto denied = caps;
        denied.shadow_probe_eligible = 0;
        uint64_t budget = 100;
        int submitted = 1;
        CHECK(api->probe_submit_jvp(handle, &denied, dim, v1.data(), w1.data(), v2.data(),
                                    w2.data(), 1.0, 1, &budget, &w, &submitted) == MOSAIC_OK);
        CHECK(submitted == 0 && budget == 100 && w.cuda_kernel_launches == 0);

        // Zero budget
        uint64_t zero_budget = 0;
        CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, 1, &zero_budget, &w, &submitted) == MOSAIC_OK);
        CHECK(submitted == 0 && zero_budget == 0);

        // Dimension above handle max_dim -> MOSAIC_INVALID_ARGUMENT.
        CHECK(api->probe_submit_jvp(handle, &caps, 513, v1.data(), w1.data(), v2.data(), w2.data(),
                                    1.0, 1, &budget, &w, &submitted) == MOSAIC_INVALID_ARGUMENT);

        // Max 16 launches (double-buffered + polled).
        int total_submitted = 0;
        for (int i = 0; i < 20; ++i) {
            submitted = 0;
            CHECK(api->probe_submit_jvp(handle, &caps, dim, v1.data(), w1.data(), v2.data(),
                                        w2.data(), 1.0, static_cast<uint64_t>(i + 1), &budget, &w,
                                        &submitted) == MOSAIC_OK);
            if (submitted) {
                ++total_submitted;
                (void)wait_poll(api, handle, static_cast<uint64_t>(i + 1), w);
            }
        }
        CHECK(total_submitted == MOSAIC_ND_SHADOW_PROBE_MAX_LAUNCHES);
        CHECK(api->probe_has_free_slot(handle) == 0);
        CHECK(budget == 100 - MOSAIC_ND_SHADOW_PROBE_MAX_LAUNCHES);
        CHECK(w.cuda_kernel_launches == 2ULL * MOSAIC_ND_SHADOW_PROBE_MAX_LAUNCHES);
        CHECK(w.cuda_h2d_bytes ==
              static_cast<uint64_t>(MOSAIC_ND_SHADOW_PROBE_MAX_LAUNCHES) * 4ULL * dim * sizeof(double));
        CHECK(w.cuda_d2h_bytes ==
              static_cast<uint64_t>(MOSAIC_ND_SHADOW_PROBE_MAX_LAUNCHES) *
                  MOSAIC_ND_SHADOW_PROBE_OUTPUT_BYTES);
    }

    mosaic_work_counters destroy_work{};
    CHECK(api->probe_finish(handle, &destroy_work) == MOSAIC_OK);
    api->probe_destroy(handle, &destroy_work);
    CHECK(destroy_work.cuda_sync_ns > 0);
    std::printf("nd_shadow_probe tests PASSED (load_sync_ns=%llu create_sync_ns=%llu destroy_sync_ns=%llu)\n",
                static_cast<unsigned long long>(load_work.cuda_sync_ns),
                static_cast<unsigned long long>(create_work.cuda_sync_ns),
                static_cast<unsigned long long>(destroy_work.cuda_sync_ns));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
