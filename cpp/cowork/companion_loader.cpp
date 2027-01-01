#include "mosaic_ode/companion_loader.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace mosaic_ode {
namespace {

void mosaic_companion_dladdr_anchor() noexcept {}

void set_error(char (&buf)[256], const char *msg) noexcept {
    if (msg == nullptr) {
        buf[0] = '\0';
        return;
    }
    std::snprintf(buf, sizeof(buf), "%s", msg);
}

bool all_finite(const double *values, std::size_t count) noexcept {
    if (values == nullptr) return false;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) return false;
    }
    return true;
}

std::uint64_t splitmix64(std::uint64_t &state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

double uniform_signed(std::uint64_t &state) noexcept {
    const std::uint64_t bits = splitmix64(state) >> 11u;
    constexpr double inv_2_53 = 1.0 / 9007199254740992.0;
    return static_cast<double>(bits) * inv_2_53 * 2.0 - 1.0;
}

double scaled_norm2(const double *x, std::size_t dim) noexcept {
    long double peak = 0.0L;
    long double sum_sq = 0.0L;
    for (std::size_t i = 0; i < dim; ++i) {
        const long double a = std::abs(static_cast<long double>(x[i]));
        if (a == 0.0L) continue;
        if (a > peak) {
            const long double ratio = peak / a;
            sum_sq = 1.0L + sum_sq * ratio * ratio;
            peak = a;
        } else {
            const long double ratio = a / peak;
            sum_sq += ratio * ratio;
        }
    }
    return static_cast<double>(peak * std::sqrt(sum_sq));
}

long double dot_ld(const double *a, const double *b, std::size_t dim) noexcept {
    long double acc = 0.0L;
    for (std::size_t i = 0; i < dim; ++i) {
        acc += static_cast<long double>(a[i]) * static_cast<long double>(b[i]);
    }
    return acc;
}

bool normalize_in_place(double *x, std::size_t dim) noexcept {
    const double n = scaled_norm2(x, dim);
    if (!(n > 0.0) || !std::isfinite(n)) return false;
    for (std::size_t i = 0; i < dim; ++i) {
        x[i] = static_cast<double>(static_cast<long double>(x[i]) / static_cast<long double>(n));
    }
    return true;
}

void add_elapsed_ns(std::chrono::steady_clock::time_point start, mosaic_work_counters &work) noexcept {
    const auto end = std::chrono::steady_clock::now();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    if (ns > 0) {
        work.cuda_sync_ns += static_cast<std::uint64_t>(ns);
    }
}

bool api_valid(const mosaic_fast_cuda_api_v1 &api) noexcept {
    if (api.abi_version != MOSAIC_FAST_CUDA_ABI_VERSION) return false;
    if (api.struct_size < sizeof(mosaic_fast_cuda_api_v1)) return false;
    if (api.library_abi_version == nullptr ||
        api.probe_create == nullptr ||
        api.probe_destroy == nullptr ||
        api.probe_has_free_slot == nullptr ||
        api.probe_submit_jvp == nullptr ||
        api.probe_poll == nullptr ||
        api.probe_finish == nullptr) {
        return false;
    }
    return api.library_abi_version() == MOSAIC_FAST_CUDA_ABI_VERSION;
}

bool pde_api_valid(const mosaic_fast_cuda_pde_api_v1 &api) noexcept {
    if (api.abi_version != MOSAIC_FAST_CUDA_PDE_ABI_VERSION) return false;
    if (api.struct_size < sizeof(mosaic_fast_cuda_pde_api_v1)) return false;
    if (api.library_abi_version == nullptr ||
        api.workspace_create == nullptr ||
        api.workspace_destroy == nullptr ||
        api.workspace_arena_fingerprint == nullptr ||
        api.workspace_is_pointer_stable == nullptr ||
        api.brusselator_rhs_host == nullptr ||
        api.rodas5p_brusselator_pcr_step_host == nullptr ||
        api.rodas5p_wrms_host == nullptr ||
        api.window_bdf1_solve_host == nullptr) {
        return false;
    }
    return api.library_abi_version() == MOSAIC_FAST_CUDA_PDE_ABI_VERSION;
}

bool vector_api_valid(const mosaic_fast_cuda_vector_api_v1 &api) noexcept {
    if (api.abi_version != MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION) return false;
    if (api.struct_size < sizeof(mosaic_fast_cuda_vector_api_v1)) return false;
    if (api.library_abi_version == nullptr ||
        api.vector_workspace_create == nullptr ||
        api.vector_workspace_destroy == nullptr ||
        api.vector_arena_fingerprint == nullptr ||
        api.vector_is_pointer_stable == nullptr ||
        api.eess_init_committed == nullptr ||
        api.eess_project_and_score == nullptr ||
        api.eess_project_vectors == nullptr ||
        api.eess_commit_or_rollback == nullptr ||
        api.eess_get_committed_snapshot == nullptr ||
        api.homotopy_continue == nullptr ||
        api.adapter_reset == nullptr ||
        api.adapter_update_secant == nullptr ||
        api.adapter_propose_and_certify == nullptr ||
        api.epoch_run == nullptr) {
        return false;
    }
    return api.library_abi_version() == MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION;
}

bool traj_api_valid(const mosaic_fast_cuda_traj_api_v1 &api) noexcept {
    if (api.abi_version != MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION) return false;
    if (api.struct_size < sizeof(mosaic_fast_cuda_traj_api_v1)) return false;
    if (api.library_abi_version == nullptr ||
        api.workspace_create == nullptr ||
        api.workspace_destroy == nullptr ||
        api.workspace_arena_fingerprint == nullptr ||
        api.workspace_is_pointer_stable == nullptr ||
        api.rodas5p_brusselator_trajectory_host == nullptr ||
        api.erk2d_trajectory_host == nullptr) {
        return false;
    }
    return api.library_abi_version() == MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION;
}

bool nvrtc_api_valid(const mosaic_fast_cuda_nvrtc_api_v1 &api) noexcept {
    if (api.abi_version != MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION) return false;
    if (api.struct_size < sizeof(mosaic_fast_cuda_nvrtc_api_v1)) return false;
    if (api.library_abi_version == nullptr ||
        api.program_compile == nullptr ||
        api.program_destroy == nullptr ||
        api.eval_rhs_host == nullptr ||
        api.eval_jvp_host == nullptr ||
        api.trajectory_host == nullptr) {
        return false;
    }
    return api.library_abi_version() == MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION;
}

bool try_load_nvrtc_candidate(
    const char *path,
    void *&out_handle,
    mosaic_fast_cuda_nvrtc_api_v1 &out_api,
    char (&err_buf)[256]) noexcept {
    out_api = mosaic_fast_cuda_nvrtc_api_v1{};
    if (path == nullptr || path[0] == '\0') return false;
    (void)dlerror();
#ifdef RTLD_NODELETE
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
#else
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
    if (h == nullptr) {
        if (err_buf[0] == '\0') {
            const char *e = dlerror();
            set_error(err_buf, e != nullptr ? e : "dlopen failed");
        }
        return false;
    }
    (void)dlerror();
    void *sym = dlsym(h, "mosaic_get_fast_cuda_nvrtc_api_v1");
    const char *sym_err = dlerror();
    if (sym == nullptr || sym_err != nullptr) {
        if (err_buf[0] == '\0') {
            set_error(err_buf, sym_err != nullptr ? sym_err : "missing mosaic_get_fast_cuda_nvrtc_api_v1");
        }
        dlclose(h);
        return false;
    }
    mosaic_get_fast_cuda_nvrtc_api_v1_fn get_api = nullptr;
    std::memcpy(&get_api, &sym, sizeof(get_api));
    mosaic_fast_cuda_nvrtc_api_v1 api{};
    api.abi_version = MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION;
    api.struct_size = static_cast<uint32_t>(sizeof(api));
    if (get_api(&api) != MOSAIC_OK || !nvrtc_api_valid(api)) {
        if (err_buf[0] == '\0') {
            set_error(err_buf, "fast CUDA NVRTC companion ABI validation failed");
        }
        dlclose(h);
        return false;
    }
    out_handle = h;
    out_api = api;
    set_error(err_buf, "");
    return true;
}

bool try_load_candidate(
    const char *path,
    void *&out_handle,
    mosaic_fast_cuda_api_v1 &out_api,
    mosaic_fast_cuda_pde_api_v1 &out_pde_api,
    bool &out_has_pde,
    mosaic_fast_cuda_vector_api_v1 &out_vec_api,
    bool &out_has_vec,
    mosaic_fast_cuda_traj_api_v1 &out_traj_api,
    bool &out_has_traj,
    char (&err_buf)[256]) noexcept {
    out_has_pde = false;
    out_has_vec = false;
    out_has_traj = false;
    out_pde_api = mosaic_fast_cuda_pde_api_v1{};
    out_vec_api = mosaic_fast_cuda_vector_api_v1{};
    out_traj_api = mosaic_fast_cuda_traj_api_v1{};
    if (path == nullptr || path[0] == '\0') return false;
    (void)dlerror();
    // RTLD_NODELETE prevents CUDA runtime fatbin/TLS teardown crashes when a host
    // process probes or invokes the FastCuda companion multiple times via dlopen/dlclose.
#ifdef RTLD_NODELETE
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
#else
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
    if (h == nullptr) {
        if (err_buf[0] == '\0') {
            const char *e = dlerror();
            set_error(err_buf, e != nullptr ? e : "dlopen failed");
        }
        return false;
    }
    (void)dlerror();
    void *sym = dlsym(h, "mosaic_get_fast_cuda_api_v1");
    const char *sym_err = dlerror();
    if (sym == nullptr || sym_err != nullptr) {
        if (err_buf[0] == '\0') {
            set_error(err_buf, sym_err != nullptr ? sym_err : "missing mosaic_get_fast_cuda_api_v1");
        }
        dlclose(h);
        return false;
    }
    mosaic_get_fast_cuda_api_v1_fn get_api = nullptr;
    std::memcpy(&get_api, &sym, sizeof(get_api));
    mosaic_fast_cuda_api_v1 api{};
    api.abi_version = MOSAIC_FAST_CUDA_ABI_VERSION;
    api.struct_size = static_cast<uint32_t>(sizeof(api));
    if (get_api(&api) != MOSAIC_OK || !api_valid(api)) {
        if (err_buf[0] == '\0') {
            set_error(err_buf, "fast CUDA companion ABI validation failed");
        }
        dlclose(h);
        return false;
    }

    // Optional PDE extension ABI v1 (backward-compatible if absent).
    (void)dlerror();
    void *pde_sym = dlsym(h, "mosaic_get_fast_cuda_pde_api_v1");
    if (pde_sym != nullptr && dlerror() == nullptr) {
        mosaic_get_fast_cuda_pde_api_v1_fn get_pde_api = nullptr;
        std::memcpy(&get_pde_api, &pde_sym, sizeof(get_pde_api));
        mosaic_fast_cuda_pde_api_v1 pde_api{};
        pde_api.abi_version = MOSAIC_FAST_CUDA_PDE_ABI_VERSION;
        pde_api.struct_size = static_cast<uint32_t>(sizeof(pde_api));
        if (get_pde_api(&pde_api) == MOSAIC_OK && pde_api_valid(pde_api)) {
            out_pde_api = pde_api;
            out_has_pde = true;
        }
    }

    // Optional full-vector module extension ABI v1 (backward-compatible if absent).
    (void)dlerror();
    void *vec_sym = dlsym(h, "mosaic_get_fast_cuda_vector_api_v1");
    if (vec_sym != nullptr && dlerror() == nullptr) {
        mosaic_get_fast_cuda_vector_api_v1_fn get_vec_api = nullptr;
        std::memcpy(&get_vec_api, &vec_sym, sizeof(get_vec_api));
        mosaic_fast_cuda_vector_api_v1 vec_api{};
        vec_api.abi_version = MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION;
        vec_api.struct_size = static_cast<uint32_t>(sizeof(vec_api));
        if (get_vec_api(&vec_api) == MOSAIC_OK && vector_api_valid(vec_api)) {
            out_vec_api = vec_api;
            out_has_vec = true;
        }
    }

    // Optional device-resident trajectory extension ABI v1 (backward-compatible if absent).
    (void)dlerror();
    void *traj_sym = dlsym(h, "mosaic_get_fast_cuda_traj_api_v1");
    if (traj_sym != nullptr && dlerror() == nullptr) {
        mosaic_get_fast_cuda_traj_api_v1_fn get_traj_api = nullptr;
        std::memcpy(&get_traj_api, &traj_sym, sizeof(get_traj_api));
        mosaic_fast_cuda_traj_api_v1 traj_api{};
        traj_api.abi_version = MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION;
        traj_api.struct_size = static_cast<uint32_t>(sizeof(traj_api));
        if (get_traj_api(&traj_api) == MOSAIC_OK && traj_api_valid(traj_api)) {
            out_traj_api = traj_api;
            out_has_traj = true;
        }
    }
    (void)dlerror();

    out_handle = h;
    out_api = api;
    set_error(err_buf, "");
    return true;
}

bool build_origin_relative_path(const char *rel_suffix, char (&buf)[1024]) noexcept {
    if (rel_suffix == nullptr) return false;
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void *>(&mosaic_companion_dladdr_anchor), &info) == 0 ||
        info.dli_fname == nullptr) {
        return false;
    }
    const char *slash = std::strrchr(info.dli_fname, '/');
    if (slash == nullptr) return false;
    const std::size_t dir_len = static_cast<std::size_t>(slash - info.dli_fname);
    const std::size_t name_len = std::strlen(rel_suffix);
    if (dir_len + name_len + 1u > sizeof(buf)) return false;
    std::memcpy(buf, info.dli_fname, dir_len);
    std::memcpy(buf + dir_len, rel_suffix, name_len + 1u);
    return true;
}

bool build_origin_path(char (&buf)[1024]) noexcept {
    return build_origin_relative_path("/libmosaic_cuda_fast.so", buf);
}

bool build_origin_wheel_path(char (&buf)[1024]) noexcept {
    return build_origin_relative_path("/../mosaic_ode/libmosaic_cuda_fast.so", buf);
}

bool build_origin_nvrtc_path(char (&buf)[1024]) noexcept {
    return build_origin_relative_path("/libmosaic_nvrtc_fast.so", buf);
}

bool build_origin_nvrtc_wheel_path(char (&buf)[1024]) noexcept {
    return build_origin_relative_path("/../mosaic_ode/libmosaic_nvrtc_fast.so", buf);
}

bool checked_mul(std::size_t a, std::size_t b, std::size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) return false;
    out = a * b;
    return true;
}

void matvec_banded(
    const double *band,
    std::size_t dim,
    std::size_t lb,
    std::size_t ub,
    const double *v,
    double *out) noexcept {
    const std::size_t jw = lb + ub + 1u;
    for (std::size_t i = 0; i < dim; ++i) {
        const std::size_t j_lo = (i > lb) ? (i - lb) : 0u;
        const std::size_t j_hi = std::min(dim - 1u, i + ub);
        long double acc = 0.0L;
        for (std::size_t j = j_lo; j <= j_hi; ++j) {
            acc += static_cast<long double>(band[i * jw + (j + lb - i)]) *
                   static_cast<long double>(v[j]);
        }
        out[i] = static_cast<double>(acc);
    }
}

void matvec_dense(const double *jac, std::size_t dim, const double *v, double *out) noexcept {
    for (std::size_t i = 0; i < dim; ++i) {
        long double acc = 0.0L;
        const double *row = jac + i * dim;
        for (std::size_t j = 0; j < dim; ++j) {
            acc += static_cast<long double>(row[j]) * static_cast<long double>(v[j]);
        }
        out[i] = static_cast<double>(acc);
    }
}

mosaic_status eval_fd_jvp(
    const mosaic_system_vtable_v2 &sys,
    void *ctx,
    double t,
    const double *y,
    const double *f0,
    const double *v,
    std::size_t dim,
    double *y_scratch,
    double *f_scratch,
    mosaic_work_counters &work,
    double *out_w) noexcept {
    if (sys.rhs == nullptr || y_scratch == nullptr || f_scratch == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const double v_norm = scaled_norm2(v, dim);
    if (v_norm == 0.0) {
        std::fill_n(out_w, dim, 0.0);
        return MOSAIC_OK;
    }
    if (!std::isfinite(v_norm)) return MOSAIC_NUMERICAL_FAILURE;

    const double *base_f = f0;
    if (base_f == nullptr) {
        work.rhs_evals += 1u;
        const mosaic_status st0 = sys.rhs(ctx, t, y, dim, out_w);
        if (st0 != MOSAIC_OK) return st0;
        if (!all_finite(out_w, dim)) return MOSAIC_NUMERICAL_FAILURE;
        base_f = out_w;
    }

    const double y_norm = scaled_norm2(y, dim);
    if (!std::isfinite(y_norm)) return MOSAIC_NUMERICAL_FAILURE;
    const double eps = std::sqrt(std::numeric_limits<double>::epsilon()) *
                       std::max(1.0, y_norm) / v_norm;
    if (!(eps > 0.0) || !std::isfinite(eps)) return MOSAIC_NUMERICAL_FAILURE;

    for (std::size_t i = 0; i < dim; ++i) {
        y_scratch[i] = y[i] + eps * v[i];
    }
    if (!all_finite(y_scratch, dim)) return MOSAIC_NUMERICAL_FAILURE;

    work.fd_rhs_evals += 1u;
    work.rhs_evals += 1u;
    const mosaic_status st1 = sys.rhs(ctx, t, y_scratch, dim, f_scratch);
    if (st1 != MOSAIC_OK) return st1;
    if (!all_finite(f_scratch, dim)) return MOSAIC_NUMERICAL_FAILURE;

    for (std::size_t i = 0; i < dim; ++i) {
        out_w[i] = (f_scratch[i] - base_f[i]) / eps;
    }
    return all_finite(out_w, dim) ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status eval_basis_impl(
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
    double *out_w2) noexcept {
    const bool has_pair = (v2 != nullptr && out_w2 != nullptr);
    if ((v2 == nullptr) != (out_w2 == nullptr)) return MOSAIC_INVALID_ARGUMENT;
    if (dim == 0u || sys.dimension != dim || y == nullptr || v1 == nullptr || out_w1 == nullptr ||
        !std::isfinite(t) || !all_finite(y, dim) || !all_finite(v1, dim) ||
        (has_pair && !all_finite(v2, dim))) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (f0 != nullptr && !all_finite(f0, dim)) {
        return MOSAIC_INVALID_ARGUMENT;
    }

    // Derivative permission gate precedes every callback.
    if (opts.derivative_policy == MOSAIC_DERIV_FORBIDDEN) {
        return MOSAIC_PERMISSION_DENIED;
    }
    if (opts.derivative_policy != MOSAIC_DERIV_PROVIDED_ONLY &&
        opts.derivative_policy != MOSAIC_DERIV_ALLOW_FD) {
        return MOSAIC_INVALID_ARGUMENT;
    }

    const std::size_t max_dense =
        opts.max_dense_dimension > 0u ? opts.max_dense_dimension : 64u;

    // 1. Prefer JVP if provided.
    if (sys.jvp != nullptr) {
        work.jvp_evals += 1u;
        mosaic_status st = sys.jvp(ctx, t, y, v1, dim, out_w1);
        if (st != MOSAIC_OK) return st;
        if (!all_finite(out_w1, dim)) return MOSAIC_NUMERICAL_FAILURE;
        if (has_pair) {
            work.jvp_evals += 1u;
            st = sys.jvp(ctx, t, y, v2, dim, out_w2);
            if (st != MOSAIC_OK) return st;
            if (!all_finite(out_w2, dim)) return MOSAIC_NUMERICAL_FAILURE;
        }
        return MOSAIC_OK;
    }

    // 2. Banded Jacobian fallback (evaluated once for both vectors).
    if (sys.has_banded_structure != 0u && sys.jacobian_banded != nullptr) {
        if (sys.lower_bandwidth > std::numeric_limits<std::size_t>::max() - sys.upper_bandwidth) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        const std::size_t bw_sum = sys.lower_bandwidth + sys.upper_bandwidth;
        if (bw_sum == std::numeric_limits<std::size_t>::max()) return MOSAIC_INVALID_ARGUMENT;
        std::size_t band_len = 0u;
        if (!checked_mul(bw_sum + 1u, dim, band_len)) return MOSAIC_INVALID_ARGUMENT;
        if (jac_scratch == nullptr || jac_scratch_len < band_len) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        work.jacobian_evals += 1u;
        const mosaic_status st = sys.jacobian_banded(
            ctx, t, y, dim, sys.lower_bandwidth, sys.upper_bandwidth, jac_scratch);
        if (st != MOSAIC_OK) return st;
        if (!all_finite(jac_scratch, band_len)) return MOSAIC_NUMERICAL_FAILURE;
        matvec_banded(jac_scratch, dim, sys.lower_bandwidth, sys.upper_bandwidth, v1, out_w1);
        if (!all_finite(out_w1, dim)) return MOSAIC_NUMERICAL_FAILURE;
        if (has_pair) {
            matvec_banded(jac_scratch, dim, sys.lower_bandwidth, sys.upper_bandwidth, v2, out_w2);
            if (!all_finite(out_w2, dim)) return MOSAIC_NUMERICAL_FAILURE;
        }
        return MOSAIC_OK;
    }

    // 3. Dense Jacobian fallback within max_dense_dimension (evaluated once).
    if (sys.jacobian_dense != nullptr && dim <= max_dense) {
        std::size_t dense_len = 0u;
        if (!checked_mul(dim, dim, dense_len)) return MOSAIC_INVALID_ARGUMENT;
        if (jac_scratch == nullptr || jac_scratch_len < dense_len) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        work.jacobian_evals += 1u;
        const mosaic_status st = sys.jacobian_dense(ctx, t, y, dim, jac_scratch);
        if (st != MOSAIC_OK) return st;
        if (!all_finite(jac_scratch, dense_len)) return MOSAIC_NUMERICAL_FAILURE;
        matvec_dense(jac_scratch, dim, v1, out_w1);
        if (!all_finite(out_w1, dim)) return MOSAIC_NUMERICAL_FAILURE;
        if (has_pair) {
            matvec_dense(jac_scratch, dim, v2, out_w2);
            if (!all_finite(out_w2, dim)) return MOSAIC_NUMERICAL_FAILURE;
        }
        return MOSAIC_OK;
    }

    // 4. Directional finite difference (strictly gated by ALLOW_FD + replay_safe_callbacks).
    if (opts.derivative_policy == MOSAIC_DERIV_ALLOW_FD && opts.replay_safe_callbacks != 0u) {
        if (!has_pair) {
            return eval_fd_jvp(sys, ctx, t, y, f0, v1, dim, y_scratch, f_scratch, work, out_w1);
        }
        // Compute f0 once if caller did not supply it, storing temporarily in out_w2.
        const double *base_f = f0;
        if (base_f == nullptr) {
            if (sys.rhs == nullptr) return MOSAIC_INVALID_ARGUMENT;
            work.rhs_evals += 1u;
            const mosaic_status st0 = sys.rhs(ctx, t, y, dim, out_w2);
            if (st0 != MOSAIC_OK) return st0;
            if (!all_finite(out_w2, dim)) return MOSAIC_NUMERICAL_FAILURE;
            base_f = out_w2;
        }
        mosaic_status st =
            eval_fd_jvp(sys, ctx, t, y, base_f, v1, dim, y_scratch, f_scratch, work, out_w1);
        if (st != MOSAIC_OK) return st;
        // If base_f aliases out_w2, we still need base_f intact while writing out_w2;
        // eval_fd_jvp computes f_scratch and overwrites out_w2 elementwise after reading base_f[i].
        return eval_fd_jvp(sys, ctx, t, y, base_f, v2, dim, y_scratch, f_scratch, work, out_w2);
    }

    return MOSAIC_PERMISSION_DENIED;
}

}  // namespace

CompanionTier WorkModelColdGate::decide_cold_tier(
    const mosaic_capabilities_result_v2 &caps,
    std::size_t dim,
    RhsCostSpec rhs_cost,
    TimeRange cpu_ns,
    TimeRange gpu_ns,
    double cold_init_ns,
    bool companion_already_loaded,
    bool prefer_libtorch) noexcept {
    if (caps.status != MOSAIC_OK || !caps.gpu_cowork_eligible || dim == 0u ||
        (dim <= 8u && rhs_cost.ir_per_eval <= RhsCostSpec::cheap().ir_per_eval) ||
        !valid_time_range(cpu_ns) || !valid_time_range(gpu_ns) ||
        !(cold_init_ns >= 0.0) || !std::isfinite(cold_init_ns) ||
        (gpu_ns.upper_ns + (companion_already_loaded ? 0.0 : cold_init_ns) >
         0.8 * cpu_ns.lower_ns)) {
        return CompanionTier::CpuOnly;
    }
    return prefer_libtorch ? CompanionTier::LibTorchCuda : CompanionTier::FastCuda;
}

namespace {

constexpr double kR9MaxNs = 4503599627370496.0;  // 2^52 ns (~52 days), exact in IEEE-754 double.

[[nodiscard]] bool to_ns_floor(double v, u128 &out) noexcept {
    if (!std::isfinite(v) || v < 0.0 || v > kR9MaxNs) return false;
    out = static_cast<u128>(std::floor(v));
    return true;
}

[[nodiscard]] bool to_ns_ceil(double v, u128 &out) noexcept {
    if (!std::isfinite(v) || v < 0.0 || v > kR9MaxNs) return false;
    out = static_cast<u128>(std::ceil(v));
    return true;
}

}  // namespace

CompanionTier WorkModelColdGate::decide_r9_serial_tier(
    const mosaic_capabilities_result_v2 &caps,
    std::size_t dim,
    RhsCostSpec rhs_cost,
    double cpu_prefix_lower_ns,
    double cpu_residual_lower_ns,
    double gpu_paid_prefix_ns,
    double gpu_total_upper_ns,
    bool prefer_libtorch) noexcept {
    if (caps.status != MOSAIC_OK || caps.gpu_cowork_eligible == 0u || dim == 0u ||
        (dim <= 8u && rhs_cost.ir_per_eval <= RhsCostSpec::cheap().ir_per_eval) ||
        !(cpu_residual_lower_ns > 0.0) || !(gpu_total_upper_ns > 0.0)) {
        return CompanionTier::CpuOnly;
    }
    u128 pa = 0u, r = 0u, pb = 0u, u = 0u;
    if (!to_ns_floor(cpu_prefix_lower_ns, pa) ||
        !to_ns_floor(cpu_residual_lower_ns, r) ||
        !to_ns_ceil(gpu_paid_prefix_ns, pb) ||
        !to_ns_ceil(gpu_total_upper_ns, u) ||
        r == 0u || u == 0u) {
        return CompanionTier::CpuOnly;
    }
    if (static_cast<u128>(5u) * (pb + u) > static_cast<u128>(4u) * (pa + r)) {
        return CompanionTier::CpuOnly;
    }
    return prefer_libtorch ? CompanionTier::LibTorchCuda : CompanionTier::FastCuda;
}

CompanionTier WorkModelColdGate::decide_r9_overlap_tier(
    const mosaic_capabilities_result_v2 &caps,
    std::size_t dim,
    RhsCostSpec rhs_cost,
    double cpu_prefix_lower_ns,
    double cpu_residual_lower_ns,
    double overlap_critical_path_upper_ns,
    bool prefer_libtorch) noexcept {
    if (caps.status != MOSAIC_OK || caps.gpu_cowork_eligible == 0u || dim == 0u ||
        (dim <= 8u && rhs_cost.ir_per_eval <= RhsCostSpec::cheap().ir_per_eval) ||
        !(cpu_residual_lower_ns > 0.0) || !(overlap_critical_path_upper_ns > 0.0)) {
        return CompanionTier::CpuOnly;
    }
    u128 pa = 0u, r = 0u, crit = 0u;
    if (!to_ns_floor(cpu_prefix_lower_ns, pa) ||
        !to_ns_floor(cpu_residual_lower_ns, r) ||
        !to_ns_ceil(overlap_critical_path_upper_ns, crit) ||
        r == 0u || crit == 0u) {
        return CompanionTier::CpuOnly;
    }
    if (static_cast<u128>(5u) * crit > static_cast<u128>(4u) * (pa + r)) {
        return CompanionTier::CpuOnly;
    }
    return prefer_libtorch ? CompanionTier::LibTorchCuda : CompanionTier::FastCuda;
}

CompanionLoader::~CompanionLoader() noexcept {
    unload();
}

CompanionLoader::CompanionLoader(CompanionLoader &&other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      api_(std::exchange(other.api_, mosaic_fast_cuda_api_v1{})),
      pde_api_(std::exchange(other.pde_api_, mosaic_fast_cuda_pde_api_v1{})),
      vector_api_(std::exchange(other.vector_api_, mosaic_fast_cuda_vector_api_v1{})),
      traj_api_(std::exchange(other.traj_api_, mosaic_fast_cuda_traj_api_v1{})),
      has_pde_api_(std::exchange(other.has_pde_api_, false)),
      has_vector_api_(std::exchange(other.has_vector_api_, false)),
      has_traj_api_(std::exchange(other.has_traj_api_, false)),
      loaded_tier_(std::exchange(other.loaded_tier_, CompanionTier::CpuOnly)),
      nvrtc_handle_(std::exchange(other.nvrtc_handle_, nullptr)),
      nvrtc_api_(std::exchange(other.nvrtc_api_, mosaic_fast_cuda_nvrtc_api_v1{})),
      has_nvrtc_api_(std::exchange(other.has_nvrtc_api_, false)),
      nvrtc_attempted_(std::exchange(other.nvrtc_attempted_, false)) {
    std::memcpy(last_error_, other.last_error_, sizeof(last_error_));
    other.last_error_[0] = '\0';
    std::memcpy(nvrtc_last_error_, other.nvrtc_last_error_, sizeof(nvrtc_last_error_));
    other.nvrtc_last_error_[0] = '\0';
}

CompanionLoader &CompanionLoader::operator=(CompanionLoader &&other) noexcept {
    if (this != &other) {
        unload();
        handle_ = std::exchange(other.handle_, nullptr);
        api_ = std::exchange(other.api_, mosaic_fast_cuda_api_v1{});
        pde_api_ = std::exchange(other.pde_api_, mosaic_fast_cuda_pde_api_v1{});
        vector_api_ = std::exchange(other.vector_api_, mosaic_fast_cuda_vector_api_v1{});
        traj_api_ = std::exchange(other.traj_api_, mosaic_fast_cuda_traj_api_v1{});
        has_pde_api_ = std::exchange(other.has_pde_api_, false);
        has_vector_api_ = std::exchange(other.has_vector_api_, false);
        has_traj_api_ = std::exchange(other.has_traj_api_, false);
        loaded_tier_ = std::exchange(other.loaded_tier_, CompanionTier::CpuOnly);
        std::memcpy(last_error_, other.last_error_, sizeof(last_error_));
        other.last_error_[0] = '\0';
        nvrtc_handle_ = std::exchange(other.nvrtc_handle_, nullptr);
        nvrtc_api_ = std::exchange(other.nvrtc_api_, mosaic_fast_cuda_nvrtc_api_v1{});
        has_nvrtc_api_ = std::exchange(other.has_nvrtc_api_, false);
        nvrtc_attempted_ = std::exchange(other.nvrtc_attempted_, false);
        std::memcpy(nvrtc_last_error_, other.nvrtc_last_error_, sizeof(nvrtc_last_error_));
        other.nvrtc_last_error_[0] = '\0';
    }
    return *this;
}

void CompanionLoader::unload() noexcept {
    if (handle_ != nullptr) {
        dlclose(handle_);
        handle_ = nullptr;
    }
    api_ = mosaic_fast_cuda_api_v1{};
    pde_api_ = mosaic_fast_cuda_pde_api_v1{};
    vector_api_ = mosaic_fast_cuda_vector_api_v1{};
    traj_api_ = mosaic_fast_cuda_traj_api_v1{};
    has_pde_api_ = false;
    has_vector_api_ = false;
    has_traj_api_ = false;
    loaded_tier_ = CompanionTier::CpuOnly;

    if (nvrtc_handle_ != nullptr) {
        dlclose(nvrtc_handle_);
        nvrtc_handle_ = nullptr;
    }
    nvrtc_api_ = mosaic_fast_cuda_nvrtc_api_v1{};
    has_nvrtc_api_ = false;
    nvrtc_attempted_ = false;
    set_error(nvrtc_last_error_, "");
}

bool CompanionLoader::try_lazy_load_nvrtc(
    mosaic_work_counters *work,
    const char *explicit_path) const noexcept {
    if (has_nvrtc_api_ && nvrtc_handle_ != nullptr) {
        return true;
    }
    if (nvrtc_attempted_ && explicit_path == nullptr) {
        return false;
    }
    nvrtc_attempted_ = true;
    const auto start = std::chrono::steady_clock::now();
    void *new_handle = nullptr;
    mosaic_fast_cuda_nvrtc_api_v1 new_api{};
    bool loaded = false;
    set_error(nvrtc_last_error_, "");

    if (explicit_path != nullptr && explicit_path[0] != '\0') {
        loaded = try_load_nvrtc_candidate(explicit_path, new_handle, new_api, nvrtc_last_error_);
    } else if (const char *env_path = std::getenv("MOSAIC_CUDA_NVRTC_LIB");
               env_path != nullptr && env_path[0] != '\0') {
        /* Explicit override fails closed rather than searching fallback paths. */
        loaded = try_load_nvrtc_candidate(env_path, new_handle, new_api, nvrtc_last_error_);
    } else {
        char origin_buf[1024]{};
        char wheel_buf[1024]{};
        const bool has_origin = build_origin_nvrtc_path(origin_buf);
        const bool has_wheel = build_origin_nvrtc_wheel_path(wheel_buf);
        const std::array<const char *, 2> candidates{
            has_origin ? origin_buf : nullptr,
            has_wheel ? wheel_buf : nullptr};
        for (const char *candidate : candidates) {
            if (candidate == nullptr) continue;
            if (try_load_nvrtc_candidate(candidate, new_handle, new_api, nvrtc_last_error_)) {
                loaded = true;
                break;
            }
        }
        if (!loaded && nvrtc_last_error_[0] == '\0') {
            set_error(nvrtc_last_error_, "libmosaic_nvrtc_fast.so not found in origin search paths");
        }
    }

    if (work != nullptr) {
        add_elapsed_ns(start, *work);
        if (!loaded) {
            ++work->fallbacks;
        }
    }
    if (!loaded) {
        return false;
    }
    nvrtc_handle_ = new_handle;
    nvrtc_api_ = new_api;
    has_nvrtc_api_ = true;
    return true;
}

bool CompanionLoader::load_nvrtc(
    mosaic_work_counters &work,
    const char *explicit_path) noexcept {
    return try_lazy_load_nvrtc(&work, explicit_path);
}

const mosaic_fast_cuda_nvrtc_api_v1 *CompanionLoader::nvrtc_api() const noexcept {
    if (!has_nvrtc_api_ && !nvrtc_attempted_) {
        (void)try_lazy_load_nvrtc(nullptr, nullptr);
    }
    return has_nvrtc_api_ ? &nvrtc_api_ : nullptr;
}

CompanionTier CompanionLoader::load_if_beneficial(
    CompanionTier requested,
    mosaic_work_counters &work,
    const char *explicit_path) noexcept {
    if (requested == CompanionTier::CpuOnly) {
        return CompanionTier::CpuOnly;
    }
    if (requested == CompanionTier::LibTorchCuda) {
        // M10R-N02 isolates the lightweight FastCuda companion C ABI v1;
        // LibTorch companion lazy-load is deferred to M10R-N04/N05.
        set_error(last_error_, "LibTorchCuda companion deferred to M10R-N04/N05");
        ++work.fallbacks;
        return CompanionTier::CpuOnly;
    }
    if (is_loaded() && loaded_tier_ == CompanionTier::FastCuda) {
        return loaded_tier_;
    }

    const auto start = std::chrono::steady_clock::now();
    void *new_handle = nullptr;
    mosaic_fast_cuda_api_v1 new_api{};
    mosaic_fast_cuda_pde_api_v1 new_pde_api{};
    mosaic_fast_cuda_vector_api_v1 new_vec_api{};
    mosaic_fast_cuda_traj_api_v1 new_traj_api{};
    bool new_has_pde = false;
    bool new_has_vec = false;
    bool new_has_traj = false;
    bool loaded = false;
    set_error(last_error_, "");

    if (explicit_path != nullptr && explicit_path[0] != '\0') {
        loaded = try_load_candidate(
            explicit_path, new_handle, new_api, new_pde_api, new_has_pde,
            new_vec_api, new_has_vec, new_traj_api, new_has_traj, last_error_);
    } else if (const char *env_path = std::getenv("MOSAIC_CUDA_FAST_LIB");
               env_path != nullptr && env_path[0] != '\0') {
        // Explicit env override fails closed rather than silently searching fallback paths.
        loaded = try_load_candidate(
            env_path, new_handle, new_api, new_pde_api, new_has_pde,
            new_vec_api, new_has_vec, new_traj_api, new_has_traj, last_error_);
    } else {
        char origin_buf[1024]{};
        char wheel_buf[1024]{};
        const bool has_origin = build_origin_path(origin_buf);
        const bool has_wheel = build_origin_wheel_path(wheel_buf);
        const std::array<const char *, 3> candidates{
            has_origin ? origin_buf : nullptr,
            has_wheel ? wheel_buf : nullptr,
            "libmosaic_cuda_fast.so"};
        for (const char *candidate : candidates) {
            if (candidate == nullptr) continue;
            if (try_load_candidate(
                    candidate, new_handle, new_api, new_pde_api, new_has_pde,
                    new_vec_api, new_has_vec, new_traj_api, new_has_traj, last_error_)) {
                loaded = true;
                break;
            }
        }
        if (!loaded && last_error_[0] == '\0') {
            set_error(last_error_, "libmosaic_cuda_fast.so not found in search paths");
        }
    }

    add_elapsed_ns(start, work);
    if (!loaded) {
        ++work.fallbacks;
        return CompanionTier::CpuOnly;
    }
    handle_ = new_handle;
    api_ = new_api;
    pde_api_ = new_pde_api;
    vector_api_ = new_vec_api;
    traj_api_ = new_traj_api;
    has_pde_api_ = new_has_pde;
    has_vector_api_ = new_has_vec;
    has_traj_api_ = new_has_traj;
    loaded_tier_ = CompanionTier::FastCuda;
    return loaded_tier_;
}

mosaic_status build_orthogonal_probe_basis(
    std::size_t dim,
    std::uint64_t seed,
    double *v1,
    double *v2) noexcept {
    if (dim == 0u || v1 == nullptr || v2 == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (dim == 1u) {
        v1[0] = 1.0;
        v2[0] = 0.0;
        return MOSAIC_OK;
    }

    std::uint64_t s1 = seed ^ 0x9e3779b97f4a7c15ULL;
    std::uint64_t s2 = seed ^ 0xd1b54a32d192ed03ULL;
    for (std::size_t i = 0; i < dim; ++i) {
        v1[i] = uniform_signed(s1);
        v2[i] = uniform_signed(s2);
    }
    if (!normalize_in_place(v1, dim)) {
        std::fill_n(v1, dim, 0.0);
        v1[0] = 1.0;
    }

    auto orthogonalize_twice = [&]() noexcept {
        for (int pass = 0; pass < 2; ++pass) {
            const long double proj = dot_ld(v1, v2, dim);
            for (std::size_t i = 0; i < dim; ++i) {
                v2[i] = static_cast<double>(
                    static_cast<long double>(v2[i]) - proj * static_cast<long double>(v1[i]));
            }
        }
    };

    orthogonalize_twice();
    if (scaled_norm2(v2, dim) < 1.0e-12) {
        // Canonical fallback aligned with the smallest-magnitude component of v1.
        std::size_t min_idx = 0u;
        double min_abs = std::fabs(v1[0]);
        for (std::size_t i = 1u; i < dim; ++i) {
            const double a = std::fabs(v1[i]);
            if (a < min_abs) {
                min_abs = a;
                min_idx = i;
            }
        }
        std::fill_n(v2, dim, 0.0);
        v2[min_idx] = 1.0;
        orthogonalize_twice();
    }
    if (!normalize_in_place(v2, dim)) {
        return MOSAIC_NUMERICAL_FAILURE;
    }
    return MOSAIC_OK;
}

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
    double *out_w) noexcept {
    return eval_basis_impl(sys, ctx, opts, t, y, f0, v, nullptr, dim, y_scratch, f_scratch,
                           jac_scratch, jac_scratch_len, work, out_w, nullptr);
}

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
    double *out_w2) noexcept {
    return eval_basis_impl(sys, ctx, opts, t, y, f0, v1, v2, dim, y_scratch, f_scratch,
                           jac_scratch, jac_scratch_len, work, out_w1, out_w2);
}

}  // namespace mosaic_ode
