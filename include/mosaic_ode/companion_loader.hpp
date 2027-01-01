#ifndef MOSAIC_ODE_COMPANION_LOADER_HPP
#define MOSAIC_ODE_COMPANION_LOADER_HPP

#include "mosaic_ode/c_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include "mosaic_ode/nvrtc_fast_api.hpp"
#include "mosaic_ode/pde_cuda_kernels.hpp"
#include "mosaic_ode/trajectory_cuda_kernels.hpp"
#include "mosaic_ode/vector_modules_cuda.hpp"
#include "mosaic_ode/work_model.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#endif

#define MOSAIC_FAST_CUDA_ABI_VERSION 1u
#define MOSAIC_ND_SHADOW_PROBE_MAX_DIM 65536u
#define MOSAIC_ND_SHADOW_PROBE_MAX_SLOTS 2u
#define MOSAIC_ND_SHADOW_PROBE_MAX_LAUNCHES 16u
#define MOSAIC_ND_SHADOW_PROBE_OUTPUT_BYTES 16u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mosaic_fast_cuda_api_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t (*library_abi_version)(void);
    mosaic_status (*probe_create)(
        size_t max_dim,
        mosaic_work_counters *work,
        void **out_handle);
    void (*probe_destroy)(
        void *handle,
        mosaic_work_counters *work);
    int (*probe_has_free_slot)(void *handle);
    mosaic_status (*probe_submit_jvp)(
        void *handle,
        const mosaic_capabilities_result_v2 *caps,
        size_t dim,
        const double *v1,
        const double *w1,
        const double *v2,
        const double *w2,
        double window,
        uint64_t generation,
        uint64_t *remaining_attempts,
        mosaic_work_counters *work,
        int *out_submitted);
    mosaic_status (*probe_poll)(
        void *handle,
        uint64_t generation,
        mosaic_work_counters *work,
        int *out_ready,
        int *out_regime,
        double *out_nonnormality_residual);
    mosaic_status (*probe_finish)(
        void *handle,
        mosaic_work_counters *work);
    void *reserved[7];
} mosaic_fast_cuda_api_v1;

typedef mosaic_status (*mosaic_get_fast_cuda_api_v1_fn)(mosaic_fast_cuda_api_v1 *out);

/* Caller must initialize out->abi_version = MOSAIC_FAST_CUDA_ABI_VERSION
 * and out->struct_size = sizeof(mosaic_fast_cuda_api_v1). */
MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_api_v1(mosaic_fast_cuda_api_v1 *out);

#ifdef __cplusplus
}

namespace mosaic_ode {

struct TimeRange {
    double lower_ns{0.0};
    double upper_ns{0.0};
};

[[nodiscard]] inline bool valid_time_range(TimeRange c) noexcept {
    return c.lower_ns > 0.0 && c.lower_ns <= c.upper_ns && std::isfinite(c.upper_ns);
}

enum class Regime : int { Invalid = 0, Nonstiff = 1, Stiff = 2, Oscillatory = 3 };

enum class CompanionTier : std::uint8_t {
    CpuOnly = 0,
    FastCuda = 1,
    LibTorchCuda = 2
};

struct WorkModelColdGate {
    [[nodiscard]] static CompanionTier decide_cold_tier(
        const mosaic_capabilities_result_v2 &caps,
        std::size_t dim,
        RhsCostSpec rhs_cost,
        TimeRange cpu_ns,
        TimeRange gpu_ns,
        double cold_init_ns,
        bool companion_already_loaded,
        bool prefer_libtorch = false) noexcept;

    /* Exact R9 causal cost gate for serial handoff (conservative integer-ns u128 arithmetic):
     *   5 * (ceil(P_B) + ceil(U)) <= 4 * (floor(P_A) + floor(R))
     * where U includes dlopen + CUDA init + arena + H2D/D2H + body + teardown + unattributed.
     * Any absent, non-finite, negative, non-positive (R/U), or out-of-range bound abstains. */
    [[nodiscard]] static CompanionTier decide_r9_serial_tier(
        const mosaic_capabilities_result_v2 &caps,
        std::size_t dim,
        RhsCostSpec rhs_cost,
        double cpu_prefix_lower_ns,
        double cpu_residual_lower_ns,
        double gpu_paid_prefix_ns,
        double gpu_total_upper_ns,
        bool prefer_libtorch = false) noexcept;

    /* Exact R9 causal cost gate for overlap cowork using full critical-path upper bound:
     *   5 * ceil(T_crit_upper) <= 4 * (floor(P_A) + floor(R)). */
    [[nodiscard]] static CompanionTier decide_r9_overlap_tier(
        const mosaic_capabilities_result_v2 &caps,
        std::size_t dim,
        RhsCostSpec rhs_cost,
        double cpu_prefix_lower_ns,
        double cpu_residual_lower_ns,
        double overlap_critical_path_upper_ns,
        bool prefer_libtorch = false) noexcept;
};

class CompanionLoader {
public:
    // On POSIX, loaded candidate libraries are opened with RTLD_NODELETE so repeated
    // dlopen/dlclose cycles against CUDA-runtime plugins do not crash on fatbin/TLS teardown.
    // Tradeoff: an invalid-ABI .so mapping remains resident until process exit.
    CompanionLoader() noexcept = default;
    ~CompanionLoader() noexcept;

    CompanionLoader(const CompanionLoader &) = delete;
    CompanionLoader &operator=(const CompanionLoader &) = delete;
    CompanionLoader(CompanionLoader &&other) noexcept;
    CompanionLoader &operator=(CompanionLoader &&other) noexcept;

    [[nodiscard]] CompanionTier load_if_beneficial(
        CompanionTier requested,
        mosaic_work_counters &work,
        const char *explicit_path = nullptr) noexcept;

    void unload() noexcept;

    [[nodiscard]] bool is_loaded() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] CompanionTier loaded_tier() const noexcept { return loaded_tier_; }
    [[nodiscard]] const mosaic_fast_cuda_api_v1 *api() const noexcept {
        return is_loaded() ? &api_ : nullptr;
    }
    [[nodiscard]] const mosaic_fast_cuda_pde_api_v1 *pde_api() const noexcept {
        return (is_loaded() && has_pde_api_) ? &pde_api_ : nullptr;
    }
    [[nodiscard]] const mosaic_fast_cuda_vector_api_v1 *vector_api() const noexcept {
        return (is_loaded() && has_vector_api_) ? &vector_api_ : nullptr;
    }
    [[nodiscard]] const mosaic_fast_cuda_traj_api_v1 *traj_api() const noexcept {
        return (is_loaded() && has_traj_api_) ? &traj_api_ : nullptr;
    }
    /* Optional lazy loader for zero-LibTorch 1-symbol libmosaic_nvrtc_fast.so.
     * Single-owner synchronized like load_if_beneficial(); reset by unload().
     * Checks MOSAIC_CUDA_NVRTC_LIB fail-closed if set, else <origin_dir>/libmosaic_nvrtc_fast.so
     * and <origin_dir>/../mosaic_ode/libmosaic_nvrtc_fast.so. */
    [[nodiscard]] bool load_nvrtc(
        mosaic_work_counters &work,
        const char *explicit_path = nullptr) noexcept;
    [[nodiscard]] const mosaic_fast_cuda_nvrtc_api_v1 *nvrtc_api() const noexcept;
    [[nodiscard]] const char *nvrtc_last_error() const noexcept { return nvrtc_last_error_; }
    [[nodiscard]] const char *last_error() const noexcept { return last_error_; }

private:
    bool try_lazy_load_nvrtc(
        mosaic_work_counters *work,
        const char *explicit_path) const noexcept;

    void *handle_{nullptr};
    mosaic_fast_cuda_api_v1 api_{};
    mosaic_fast_cuda_pde_api_v1 pde_api_{};
    mosaic_fast_cuda_vector_api_v1 vector_api_{};
    mosaic_fast_cuda_traj_api_v1 traj_api_{};
    bool has_pde_api_{false};
    bool has_vector_api_{false};
    bool has_traj_api_{false};
    CompanionTier loaded_tier_{CompanionTier::CpuOnly};
    char last_error_[256]{};

    mutable void *nvrtc_handle_{nullptr};
    mutable mosaic_fast_cuda_nvrtc_api_v1 nvrtc_api_{};
    mutable bool has_nvrtc_api_{false};
    mutable bool nvrtc_attempted_{false};
    mutable char nvrtc_last_error_[256]{};
};

// Pure-host deterministic double-reorthogonalized MGS probe basis builder.
// For dim == 1, sets v1[0] = 1.0 and v2[0] = 0.0.
mosaic_status build_orthogonal_probe_basis(
    std::size_t dim,
    std::uint64_t seed,
    double *v1,
    double *v2) noexcept;

// Strictly guarded JVP evaluation helper enforcing mosaic_derivative_policy
// and replay_safe_callbacks without hidden callbacks or unbilled work.
mosaic_status evaluate_probe_jw(
    const mosaic_system_vtable_v2 &sys,
    void *ctx,
    const mosaic_solver_options_v2 &opts,
    double t,
    const double *y,
    const double *f0,
    const double *v,
    std::size_t dim,
    double *y_scratch,
    double *f_scratch,
    double *jac_scratch,
    std::size_t jac_scratch_len,
    mosaic_work_counters &work,
    double *out_w) noexcept;

// Pairwise helper sharing a single banded/dense Jacobian callback when JVP is absent.
mosaic_status evaluate_probe_basis_jw(
    const mosaic_system_vtable_v2 &sys,
    void *ctx,
    const mosaic_solver_options_v2 &opts,
    double t,
    const double *y,
    const double *f0,
    const double *v1,
    const double *v2,
    std::size_t dim,
    double *y_scratch,
    double *f_scratch,
    double *jac_scratch,
    std::size_t jac_scratch_len,
    mosaic_work_counters &work,
    double *out_w1,
    double *out_w2) noexcept;

}  // namespace mosaic_ode

#endif

#endif
