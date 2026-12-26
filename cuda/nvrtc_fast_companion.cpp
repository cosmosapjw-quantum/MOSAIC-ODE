#include "mosaic_ode/nvrtc_fast_api.hpp"
#include "mosaic_ode/rhs_ast.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>
#include <openssl/evp.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace std::chrono;
namespace fs = std::filesystem;
using mosaic_ode::ast::DomainMode;
using mosaic_ode::ast::RhsAstProgram;
using mosaic_ode::ast::RhsAstSpec;
using mosaic_ode::ast::StencilBoundary;

constexpr std::size_t kMaxCachePtxBytes = 16u * 1024u * 1024u;
constexpr const char *kCacheMagic = "MPTX1\n";
constexpr std::size_t kCacheHeaderBytes = 6u + 64u + 1u + 64u + 1u; /* MPTX1\n + key + \n + ptx_sha + \n */
constexpr std::size_t kSummaryBytes = 64u;

struct DeviceTrajSummary {
    double last_t;
    double last_h;
    double last_wrms;
    unsigned long long accepted_steps;
    unsigned long long rejected_steps;
    unsigned long long rhs_evals;
    unsigned long long next_output_idx;
    int status_code;
    int reserved;
};

static_assert(sizeof(DeviceTrajSummary) == kSummaryBytes,
              "DeviceTrajSummary must match emitted CUDA struct layout");

std::atomic<std::uint64_t> g_tmp_seq{0u};

void set_err(char *buf, std::size_t len, const std::string &msg) noexcept {
    if (buf == nullptr || len == 0u) return;
    std::snprintf(buf, len, "%s", msg.c_str());
}

void add_sync_ns(steady_clock::time_point start, mosaic_work_counters *work) noexcept {
    if (work == nullptr) return;
    const auto ns = duration_cast<nanoseconds>(steady_clock::now() - start).count();
    if (ns > 0) {
        work->cuda_sync_ns += static_cast<std::uint64_t>(ns);
    }
}

bool all_finite(const double *ptr, std::size_t n) noexcept {
    if (n == 0u) return true;
    if (ptr == nullptr) return false;
    for (std::size_t i = 0u; i < n; ++i) {
        if (!std::isfinite(ptr[i])) return false;
    }
    return true;
}

bool checked_mul(std::size_t a, std::size_t b, std::size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) return false;
    out = a * b;
    return true;
}

std::string sha256_hex(const void *data, std::size_t len) {
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int hash_len = 0u;
    if (EVP_Digest(data, len, hash, &hash_len, EVP_sha256(), nullptr) != 1 || hash_len != 32u) {
        throw std::runtime_error("OpenSSL EVP_Digest(SHA-256) failed");
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (unsigned int i = 0u; i < 32u; ++i) {
        out[2u * i] = kHex[hash[i] >> 4u];
        out[2u * i + 1u] = kHex[hash[i] & 0x0Fu];
    }
    return out;
}

std::string sha256_hex(const std::string &s) {
    return sha256_hex(s.data(), s.size());
}

bool write_all(int fd, const char *data, std::size_t len) noexcept {
    std::size_t written = 0u;
    while (written < len) {
        const ssize_t rc = ::write(fd, data + written, len - written);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        written += static_cast<std::size_t>(rc);
    }
    return true;
}

void fsync_parent_dir(const fs::path &dir) noexcept {
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        (void)::close(dfd);
    }
}

bool atomic_write_cache(
    const fs::path &cache_dir,
    const fs::path &final_path,
    const std::string &key_hex,
    const std::string &ptx_sha_hex,
    const std::string &ptx) noexcept {
    try {
        std::error_code ec;
        fs::create_directories(cache_dir, ec);
        if (ec) return false;

        const std::uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
        const fs::path tmp_path = cache_dir / (
            key_hex + ".ptx.tmp." + std::to_string(::getpid()) + "." + std::to_string(seq));
        const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0) return false;

        const std::string header = std::string(kCacheMagic) + key_hex + "\n" + ptx_sha_hex + "\n";
        const bool ok = write_all(fd, header.data(), header.size()) &&
                        write_all(fd, ptx.data(), ptx.size()) &&
                        (::fsync(fd) == 0);
        const int close_rc = ::close(fd);
        if (!ok || close_rc != 0) {
            (void)::unlink(tmp_path.c_str());
            return false;
        }
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            (void)::unlink(tmp_path.c_str());
            return false;
        }
        fsync_parent_dir(cache_dir);
        return true;
    } catch (...) {
        return false;
    }
}

bool try_read_cache(
    const fs::path &file,
    const std::string &expected_key_hex,
    std::string &out_ptx,
    std::string &out_ptx_sha_hex) noexcept {
    int fd = -1;
    try {
        fd = ::open(file.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            (void)::close(fd);
            return false;
        }
        const auto fsize = static_cast<std::uint64_t>(st.st_size);
        if (fsize <= kCacheHeaderBytes + 1u || fsize > kCacheHeaderBytes + kMaxCachePtxBytes) {
            (void)::close(fd);
            return false;
        }
        std::string raw(static_cast<std::size_t>(fsize), '\0');
        std::size_t off = 0u;
        while (off < raw.size()) {
            const ssize_t rc = ::read(fd, raw.data() + off, raw.size() - off);
            if (rc < 0) {
                if (errno == EINTR) continue;
                (void)::close(fd);
                return false;
            }
            if (rc == 0) {
                (void)::close(fd);
                return false;
            }
            off += static_cast<std::size_t>(rc);
        }
        /* Reject if file grew concurrently after fstat. */
        char extra = '\0';
        ssize_t extra_rc = 0;
        do {
            extra_rc = ::read(fd, &extra, 1u);
        } while (extra_rc < 0 && errno == EINTR);
        (void)::close(fd);
        fd = -1;
        if (extra_rc != 0) return false;

        if (raw.compare(0u, 6u, kCacheMagic) != 0) return false;
        if (raw[6u + 64u] != '\n' || raw[6u + 64u + 1u + 64u] != '\n') return false;
        const std::string file_key = raw.substr(6u, 64u);
        const std::string file_ptx_sha = raw.substr(6u + 64u + 1u, 64u);
        if (file_key != expected_key_hex) return false;
        std::string ptx = raw.substr(kCacheHeaderBytes);
        if (ptx.empty() || ptx.back() != '\0') return false;
        if (sha256_hex(ptx) != file_ptx_sha) return false;
        out_ptx = std::move(ptx);
        out_ptx_sha_hex = file_ptx_sha;
        return true;
    } catch (...) {
        if (fd >= 0) (void)::close(fd);
        return false;
    }
}

bool compile_ptx_nvrtc(
    const std::string &cuda_source,
    const std::vector<std::string> &options,
    std::string &out_ptx,
    std::string &err_out) {
    nvrtcProgram prog{};
    nvrtcResult st = nvrtcCreateProgram(&prog, cuda_source.c_str(), "mosaic_ast_generated.cu", 0, nullptr, nullptr);
    if (st != NVRTC_SUCCESS) {
        err_out = "nvrtcCreateProgram failed: " + std::string(nvrtcGetErrorString(st));
        return false;
    }
    std::vector<const char *> raw_opts;
    raw_opts.reserve(options.size());
    for (const auto &o : options) raw_opts.push_back(o.c_str());
    st = nvrtcCompileProgram(prog, static_cast<int>(raw_opts.size()), raw_opts.data());
    std::size_t log_size = 0u;
    (void)nvrtcGetProgramLogSize(prog, &log_size);
    std::string log;
    if (log_size > 1u) {
        log.resize(log_size, '\0');
        (void)nvrtcGetProgramLog(prog, log.data());
    }
    if (st != NVRTC_SUCCESS) {
        (void)nvrtcDestroyProgram(&prog);
        err_out = "nvrtcCompileProgram failed: " + log;
        return false;
    }
    std::size_t ptx_size = 0u;
    if (nvrtcGetPTXSize(prog, &ptx_size) != NVRTC_SUCCESS || ptx_size == 0u ||
        ptx_size > kMaxCachePtxBytes) {
        (void)nvrtcDestroyProgram(&prog);
        err_out = "invalid NVRTC PTX size";
        return false;
    }
    std::string ptx(ptx_size, '\0');
    st = nvrtcGetPTX(prog, ptx.data());
    (void)nvrtcDestroyProgram(&prog);
    if (st != NVRTC_SUCCESS || ptx.back() != '\0') {
        err_out = "nvrtcGetPTX failed";
        return false;
    }
    out_ptx = std::move(ptx);
    return true;
}

bool load_module_functions(
    const char *ptx_cstr,
    CUmodule &out_mod,
    CUfunction &out_rhs,
    CUfunction &out_jvp,
    CUfunction &out_traj,
    std::string &err_out) noexcept {
    CUmodule mod = nullptr;
    CUresult r = cuModuleLoadData(&mod, ptx_cstr);
    if (r != CUDA_SUCCESS) {
        const char *msg = nullptr;
        (void)cuGetErrorString(r, &msg);
        err_out = std::string("cuModuleLoadData failed: ") + (msg ? msg : "unknown");
        return false;
    }
    CUfunction f_rhs = nullptr;
    CUfunction f_jvp = nullptr;
    CUfunction f_traj = nullptr;
    if (cuModuleGetFunction(&f_rhs, mod, "mosaic_nvrtc_rhs_kernel") != CUDA_SUCCESS ||
        cuModuleGetFunction(&f_jvp, mod, "mosaic_nvrtc_jvp_kernel") != CUDA_SUCCESS ||
        cuModuleGetFunction(&f_traj, mod, "mosaic_nvrtc_erk_traj_single_kernel") != CUDA_SUCCESS) {
        (void)cuModuleUnload(mod);
        err_out = "cuModuleGetFunction failed for required AST kernels";
        return false;
    }
    out_mod = mod;
    out_rhs = f_rhs;
    out_jvp = f_jvp;
    out_traj = f_traj;
    return true;
}

struct NvrtcProgramHandle {
    std::mutex mu;
    DomainMode domain_mode{DomainMode::Ode};
    std::size_t num_components{0u};
    std::size_t num_params{0u};
    std::size_t grid_nx{1u};
    std::size_t grid_ny{1u};
    std::size_t dim{0u};
    std::uint64_t canonical_digest64{0u};
    int device_id{0};

    CUmodule module{nullptr};
    CUfunction fn_rhs{nullptr};
    CUfunction fn_jvp{nullptr};
    CUfunction fn_traj{nullptr};
    cudaStream_t stream{nullptr};

    /* Reusable device buffers (freed on program_destroy). */
    double *d_y{nullptr};
    double *d_v{nullptr};
    double *d_p{nullptr};
    double *d_f{nullptr};
    double *d_jv{nullptr};
    std::size_t cap_params{0u};

    /* Reusable trajectory arena buffers (grown on demand, kept until destroy). */
    double *d_y_buf{nullptr};      /* 2 * dim */
    double *d_k_buf{nullptr};      /* 7 * dim */
    double *d_y_stage{nullptr};    /* dim */
    double *d_t_sched{nullptr};    /* cap_outputs */
    double *d_traj_out{nullptr};   /* cap_outputs * dim */
    DeviceTrajSummary *d_summary{nullptr};
    std::size_t cap_outputs{0u};

    ~NvrtcProgramHandle() {
        (void)cudaSetDevice(device_id);
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaStreamDestroy(stream);
        }
        if (d_y) (void)cudaFree(d_y);
        if (d_v) (void)cudaFree(d_v);
        if (d_p) (void)cudaFree(d_p);
        if (d_f) (void)cudaFree(d_f);
        if (d_jv) (void)cudaFree(d_jv);
        if (d_y_buf) (void)cudaFree(d_y_buf);
        if (d_k_buf) (void)cudaFree(d_k_buf);
        if (d_y_stage) (void)cudaFree(d_y_stage);
        if (d_t_sched) (void)cudaFree(d_t_sched);
        if (d_traj_out) (void)cudaFree(d_traj_out);
        if (d_summary) (void)cudaFree(d_summary);
        if (module != nullptr) (void)cuModuleUnload(module);
    }

    void free_point_buffers() noexcept {
        if (d_y) { (void)cudaFree(d_y); d_y = nullptr; }
        if (d_v) { (void)cudaFree(d_v); d_v = nullptr; }
        if (d_p) { (void)cudaFree(d_p); d_p = nullptr; }
        if (d_f) { (void)cudaFree(d_f); d_f = nullptr; }
        if (d_jv) { (void)cudaFree(d_jv); d_jv = nullptr; }
        cap_params = 0u;
    }

    void free_traj_core_buffers() noexcept {
        if (d_y_buf) { (void)cudaFree(d_y_buf); d_y_buf = nullptr; }
        if (d_k_buf) { (void)cudaFree(d_k_buf); d_k_buf = nullptr; }
        if (d_y_stage) { (void)cudaFree(d_y_stage); d_y_stage = nullptr; }
        if (d_summary) { (void)cudaFree(d_summary); d_summary = nullptr; }
    }

    bool ensure_point_buffers() noexcept {
        const std::size_t p_count = std::max<std::size_t>(1u, num_params);
        if (d_y != nullptr && d_v != nullptr && d_p != nullptr &&
            d_f != nullptr && d_jv != nullptr && cap_params >= p_count) {
            return true;
        }
        free_point_buffers();
        if (cudaMalloc(&d_y, dim * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_v, dim * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_p, p_count * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_f, dim * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_jv, dim * sizeof(double)) != cudaSuccess) {
            free_point_buffers();
            return false;
        }
        cap_params = p_count;
        return true;
    }

    bool ensure_traj_buffers(std::size_t n_outputs) noexcept {
        if (!ensure_point_buffers()) return false;
        if (d_y_buf == nullptr || d_k_buf == nullptr ||
            d_y_stage == nullptr || d_summary == nullptr) {
            free_traj_core_buffers();
            if (cudaMalloc(&d_y_buf, 2u * dim * sizeof(double)) != cudaSuccess ||
                cudaMalloc(&d_k_buf, 7u * dim * sizeof(double)) != cudaSuccess ||
                cudaMalloc(&d_y_stage, dim * sizeof(double)) != cudaSuccess ||
                cudaMalloc(&d_summary, sizeof(DeviceTrajSummary)) != cudaSuccess) {
                free_traj_core_buffers();
                return false;
            }
        }
        if (n_outputs > cap_outputs || d_t_sched == nullptr || d_traj_out == nullptr) {
            std::size_t traj_elems = 0u;
            if (!checked_mul(n_outputs, dim, traj_elems)) return false;
            double *new_sched = nullptr;
            double *new_traj = nullptr;
            if (cudaMalloc(&new_sched, n_outputs * sizeof(double)) != cudaSuccess) return false;
            if (cudaMalloc(&new_traj, traj_elems * sizeof(double)) != cudaSuccess) {
                (void)cudaFree(new_sched);
                return false;
            }
            if (d_t_sched) (void)cudaFree(d_t_sched);
            if (d_traj_out) (void)cudaFree(d_traj_out);
            d_t_sched = new_sched;
            d_traj_out = new_traj;
            cap_outputs = n_outputs;
        }
        return true;
    }
};

uint32_t nvrtc_fast_library_abi_version(void) {
    return MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION;
}

mosaic_status nvrtc_fast_program_compile(
    const mosaic_nvrtc_ast_spec *spec,
    mosaic_nvrtc_compile_info *info_out,
    mosaic_work_counters *work,
    char *err_buf,
    size_t err_buf_len,
    void **out_handle) {
    if (out_handle == nullptr) return MOSAIC_INVALID_ARGUMENT;
    *out_handle = nullptr;
    if (info_out != nullptr) *info_out = mosaic_nvrtc_compile_info{};
    if (spec == nullptr || spec->expressions == nullptr) {
        set_err(err_buf, err_buf_len, "null AST spec or expressions pointer");
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (spec->domain_mode != MOSAIC_NVRTC_DOMAIN_ODE &&
        spec->domain_mode != MOSAIC_NVRTC_DOMAIN_STENCIL_1D &&
        spec->domain_mode != MOSAIC_NVRTC_DOMAIN_STENCIL_2D) {
        set_err(err_buf, err_buf_len, "invalid domain_mode");
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (spec->lap1d_boundary != MOSAIC_NVRTC_BC_ZERO_NEUMANN &&
        spec->lap1d_boundary != MOSAIC_NVRTC_BC_PERIODIC) {
        set_err(err_buf, err_buf_len, "invalid lap1d_boundary");
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (spec->num_components == 0u || spec->num_components > MOSAIC_NVRTC_MAX_COMPONENTS) {
        set_err(err_buf, err_buf_len, "num_components out of range [1, 256]");
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (spec->num_params > MOSAIC_NVRTC_MAX_PARAMS) {
        set_err(err_buf, err_buf_len, "num_params out of range [0, 256]");
        return MOSAIC_INVALID_ARGUMENT;
    }

    try {
        RhsAstSpec cpp_spec{};
        cpp_spec.domain_mode = static_cast<DomainMode>(spec->domain_mode);
        cpp_spec.lap1d_boundary = static_cast<StencilBoundary>(spec->lap1d_boundary);
        cpp_spec.num_components = spec->num_components;
        cpp_spec.num_params = spec->num_params;
        cpp_spec.grid_nx = spec->grid_nx;
        cpp_spec.grid_ny = spec->grid_ny;
        cpp_spec.expressions.reserve(spec->num_components);
        for (std::size_t c = 0u; c < spec->num_components; ++c) {
            if (spec->expressions[c] == nullptr) {
                set_err(err_buf, err_buf_len, "null expression string pointer");
                return MOSAIC_INVALID_ARGUMENT;
            }
            const std::size_t slen =
                ::strnlen(spec->expressions[c], mosaic_ode::ast::kMaxExpressionBytes + 1u);
            if (slen > mosaic_ode::ast::kMaxExpressionBytes) {
                set_err(err_buf, err_buf_len, "expression exceeds maximum byte length");
                return MOSAIC_INVALID_ARGUMENT;
            }
            cpp_spec.expressions.emplace_back(spec->expressions[c], slen);
        }

        RhsAstProgram ast_prog{};
        std::string parse_err;
        const mosaic_status pst = mosaic_ode::ast::parse_and_validate(cpp_spec, ast_prog, parse_err);
        if (pst != MOSAIC_OK) {
            set_err(err_buf, err_buf_len, parse_err);
            return pst;
        }
        std::size_t total_dim = 0u;
        if (!mosaic_ode::ast::validate_domain_dims(
                ast_prog.domain_mode, ast_prog.num_components, spec->grid_nx, spec->grid_ny, total_dim)) {
            set_err(err_buf, err_buf_len, "invalid grid dimensions for domain mode");
            return MOSAIC_INVALID_ARGUMENT;
        }

        const std::string cuda_src = mosaic_ode::ast::emit_cuda_kernel_unit(ast_prog);
        const std::string src_sha = sha256_hex(cuda_src);

        int dev = 0;
        cudaDeviceProp prop{};
        int nvrtc_major = 0;
        int nvrtc_minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaGetDeviceProperties(&prop, dev) != cudaSuccess ||
            cudaFree(nullptr) != cudaSuccess ||
            nvrtcVersion(&nvrtc_major, &nvrtc_minor) != NVRTC_SUCCESS) {
            if (work != nullptr) ++work->fallbacks;
            set_err(err_buf, err_buf_len, "CUDA or NVRTC runtime unavailable");
            return MOSAIC_UNSUPPORTED_CAPABILITY;
        }

        const std::string arch_opt =
            "--gpu-architecture=compute_" + std::to_string(prop.major) + std::to_string(prop.minor);
        const std::vector<std::string> options{arch_opt, "--std=c++17", "--fmad=false"};

        std::string key_material =
            "mosaic-nvrtc-fast-v1/f64/abi" + std::to_string(MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION) +
            "/capi" + std::to_string(MOSAIC_ODE_ABI_VERSION) +
            "/arch=sm_" + std::to_string(prop.major) + std::to_string(prop.minor) +
            "/nvrtc=" + std::to_string(nvrtc_major) + "." + std::to_string(nvrtc_minor);
        for (const auto &o : options) {
            key_material += "/opt=" + o;
        }
        key_material += "/src_sha256=" + src_sha;
        const std::string key_hex = sha256_hex(key_material);

        const bool use_cache = (spec->cache_dir != nullptr && spec->cache_dir[0] != '\0');
        const fs::path cache_dir = use_cache ? fs::path(spec->cache_dir) : fs::path{};
        const fs::path cache_file = use_cache ? (cache_dir / (key_hex + ".ptx")) : fs::path{};

        CUmodule mod = nullptr;
        CUfunction f_rhs = nullptr;
        CUfunction f_jvp = nullptr;
        CUfunction f_traj = nullptr;
        std::string ptx_sha_hex;
        bool cache_hit = false;
        std::uint64_t compile_ns = 0u;
        std::string load_err;

        if (use_cache) {
            std::string cached_ptx;
            std::string cached_sha;
            if (try_read_cache(cache_file, key_hex, cached_ptx, cached_sha)) {
                if (load_module_functions(cached_ptx.c_str(), mod, f_rhs, f_jvp, f_traj, load_err)) {
                    ptx_sha_hex = std::move(cached_sha);
                    cache_hit = true;
                }
            }
        }

        if (!cache_hit) {
            std::string ptx;
            std::string comp_err;
            const auto t0 = steady_clock::now();
            const bool ok = compile_ptx_nvrtc(cuda_src, options, ptx, comp_err);
            const auto dt = duration_cast<nanoseconds>(steady_clock::now() - t0).count();
            compile_ns = (dt > 0) ? static_cast<std::uint64_t>(dt) : 1u;
            if (work != nullptr) work->nvrtc_compile_ns += compile_ns;
            if (!ok) {
                if (work != nullptr) ++work->fallbacks;
                set_err(err_buf, err_buf_len, comp_err);
                return MOSAIC_INTERNAL_ERROR;
            }
            if (!load_module_functions(ptx.c_str(), mod, f_rhs, f_jvp, f_traj, load_err)) {
                if (work != nullptr) ++work->fallbacks;
                set_err(err_buf, err_buf_len, load_err);
                return MOSAIC_INTERNAL_ERROR;
            }
            ptx_sha_hex = sha256_hex(ptx);
            if (use_cache) {
                (void)atomic_write_cache(cache_dir, cache_file, key_hex, ptx_sha_hex, ptx);
            }
        }

        /* Allocate RAII handle first and take ownership of mod before stream creation. */
        std::unique_ptr<NvrtcProgramHandle> h;
        try {
            h = std::make_unique<NvrtcProgramHandle>();
        } catch (...) {
            (void)cuModuleUnload(mod);
            throw;
        }
        h->domain_mode = ast_prog.domain_mode;
        h->num_components = ast_prog.num_components;
        h->num_params = ast_prog.num_params;
        h->grid_nx = spec->grid_nx;
        h->grid_ny = spec->grid_ny;
        h->dim = total_dim;
        h->canonical_digest64 = ast_prog.canonical_digest64;
        h->device_id = dev;
        h->module = mod;
        h->fn_rhs = f_rhs;
        h->fn_jvp = f_jvp;
        h->fn_traj = f_traj;

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            set_err(err_buf, err_buf_len, "cudaStreamCreateWithFlags failed");
            return MOSAIC_INTERNAL_ERROR;
        }
        h->stream = stream;

        if (info_out != nullptr) {
            info_out->canonical_digest64 = h->canonical_digest64;
            info_out->nvrtc_compile_ns = cache_hit ? 0u : compile_ns;
            info_out->cache_hit = cache_hit ? 1 : 0;
            info_out->reserved = 0;
            std::memcpy(info_out->ptx_sha256_hex, ptx_sha_hex.c_str(), 65u);
            std::memcpy(info_out->key_sha256_hex, key_hex.c_str(), 65u);
        }
        set_err(err_buf, err_buf_len, "");
        *out_handle = h.release();
        return MOSAIC_OK;
    } catch (const std::bad_alloc &) {
        set_err(err_buf, err_buf_len, "out of memory during NVRTC compile");
        return MOSAIC_RESOURCE_EXHAUSTED;
    } catch (const std::exception &e) {
        if (work != nullptr) ++work->fallbacks;
        set_err(err_buf, err_buf_len, e.what());
        return MOSAIC_INTERNAL_ERROR;
    } catch (...) {
        if (work != nullptr) ++work->fallbacks;
        set_err(err_buf, err_buf_len, "unknown error during NVRTC compile");
        return MOSAIC_INTERNAL_ERROR;
    }
}

void nvrtc_fast_program_destroy(void *handle, mosaic_work_counters *work) {
    if (handle == nullptr) return;
    const auto t0 = steady_clock::now();
    delete static_cast<NvrtcProgramHandle *>(handle);
    add_sync_ns(t0, work);
}

mosaic_status nvrtc_fast_eval_rhs_host(
    void *handle,
    double t,
    const double *y_in,
    size_t y_len,
    const double *params_in,
    size_t params_len,
    double *f_out,
    mosaic_work_counters *work) {
    if (handle == nullptr || y_in == nullptr || f_out == nullptr) return MOSAIC_INVALID_ARGUMENT;
    auto *h = static_cast<NvrtcProgramHandle *>(handle);
    std::lock_guard<std::mutex> lock(h->mu);
    if (y_len != h->dim || params_len != h->num_params ||
        (params_len > 0u && params_in == nullptr) ||
        !std::isfinite(t) || !all_finite(y_in, y_len) || !all_finite(params_in, params_len)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const auto t0 = steady_clock::now();
    if (cudaSetDevice(h->device_id) != cudaSuccess || !h->ensure_point_buffers()) {
        add_sync_ns(t0, work);
        return MOSAIC_RESOURCE_EXHAUSTED;
    }
    const std::size_t y_bytes = h->dim * sizeof(double);
    const std::size_t p_bytes = params_len * sizeof(double);
    if (cudaMemcpyAsync(h->d_y, y_in, y_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(h->stream);
        add_sync_ns(t0, work);
        return MOSAIC_INTERNAL_ERROR;
    }
    if (params_len > 0u) {
        if (cudaMemcpyAsync(h->d_p, params_in, p_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(h->stream);
            add_sync_ns(t0, work);
            return MOSAIC_INTERNAL_ERROR;
        }
    }
    if (work != nullptr) work->cuda_h2d_bytes += y_bytes + p_bytes;

    unsigned long long nx = static_cast<unsigned long long>(h->grid_nx);
    unsigned long long ny = static_cast<unsigned long long>(h->grid_ny);
    unsigned long long nc = static_cast<unsigned long long>(h->num_components);
    const double *p_arg = (params_len > 0u) ? h->d_p : nullptr;
    void *args[]{&t, &h->d_y, &p_arg, &nx, &ny, &nc, &h->d_f};
    const unsigned int block = 256u;
    const unsigned int grid = static_cast<unsigned int>((h->dim + block - 1u) / block);
    if (cuLaunchKernel(h->fn_rhs, grid, 1u, 1u, block, 1u, 1u, 0u,
                       reinterpret_cast<CUstream>(h->stream), args, nullptr) != CUDA_SUCCESS) {
        (void)cudaStreamSynchronize(h->stream);
        add_sync_ns(t0, work);
        return MOSAIC_INTERNAL_ERROR;
    }
    if (work != nullptr) {
        ++work->cuda_kernel_launches;
        ++work->rhs_evals;
    }
    if (cudaMemcpyAsync(f_out, h->d_f, y_bytes, cudaMemcpyDeviceToHost, h->stream) != cudaSuccess ||
        cudaStreamSynchronize(h->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(h->stream);
        add_sync_ns(t0, work);
        return MOSAIC_INTERNAL_ERROR;
    }
    if (work != nullptr) work->cuda_d2h_bytes += y_bytes;
    add_sync_ns(t0, work);
    return all_finite(f_out, h->dim) ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status nvrtc_fast_eval_jvp_host(
    void *handle,
    double t,
    const double *y_in,
    const double *v_in,
    size_t y_len,
    const double *params_in,
    size_t params_len,
    double *f_out_opt,
    double *jv_out,
    mosaic_work_counters *work) {
    if (handle == nullptr || y_in == nullptr || v_in == nullptr || jv_out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    auto *h = static_cast<NvrtcProgramHandle *>(handle);
    std::lock_guard<std::mutex> lock(h->mu);
    if (y_len != h->dim || params_len != h->num_params ||
        (params_len > 0u && params_in == nullptr) ||
        !std::isfinite(t) || !all_finite(y_in, y_len) ||
        !all_finite(v_in, y_len) || !all_finite(params_in, params_len)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const auto t0 = steady_clock::now();
    if (cudaSetDevice(h->device_id) != cudaSuccess || !h->ensure_point_buffers()) {
        add_sync_ns(t0, work);
        return MOSAIC_RESOURCE_EXHAUSTED;
    }
    const std::size_t y_bytes = h->dim * sizeof(double);
    const std::size_t p_bytes = params_len * sizeof(double);
    if (cudaMemcpyAsync(h->d_y, y_in, y_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_v, v_in, y_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(h->stream);
        add_sync_ns(t0, work);
        return MOSAIC_INTERNAL_ERROR;
    }
    if (params_len > 0u) {
        if (cudaMemcpyAsync(h->d_p, params_in, p_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(h->stream);
            add_sync_ns(t0, work);
            return MOSAIC_INTERNAL_ERROR;
        }
    }
    if (work != nullptr) work->cuda_h2d_bytes += 2u * y_bytes + p_bytes;

    unsigned long long nx = static_cast<unsigned long long>(h->grid_nx);
    unsigned long long ny = static_cast<unsigned long long>(h->grid_ny);
    unsigned long long nc = static_cast<unsigned long long>(h->num_components);
    const double *p_arg = (params_len > 0u) ? h->d_p : nullptr;
    double *f_arg = (f_out_opt != nullptr) ? h->d_f : nullptr;
    void *args[]{&t, &h->d_y, &h->d_v, &p_arg, &nx, &ny, &nc, &f_arg, &h->d_jv};
    const unsigned int block = 256u;
    const unsigned int grid = static_cast<unsigned int>((h->dim + block - 1u) / block);
    if (cuLaunchKernel(h->fn_jvp, grid, 1u, 1u, block, 1u, 1u, 0u,
                       reinterpret_cast<CUstream>(h->stream), args, nullptr) != CUDA_SUCCESS) {
        (void)cudaStreamSynchronize(h->stream);
        add_sync_ns(t0, work);
        return MOSAIC_INTERNAL_ERROR;
    }
    if (work != nullptr) {
        ++work->cuda_kernel_launches;
        ++work->jvp_evals;
    }
    if (f_out_opt != nullptr) {
        if (cudaMemcpyAsync(f_out_opt, h->d_f, y_bytes, cudaMemcpyDeviceToHost, h->stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(h->stream);
            add_sync_ns(t0, work);
            return MOSAIC_INTERNAL_ERROR;
        }
        if (work != nullptr) work->cuda_d2h_bytes += y_bytes;
    }
    if (cudaMemcpyAsync(jv_out, h->d_jv, y_bytes, cudaMemcpyDeviceToHost, h->stream) != cudaSuccess ||
        cudaStreamSynchronize(h->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(h->stream);
        add_sync_ns(t0, work);
        return MOSAIC_INTERNAL_ERROR;
    }
    if (work != nullptr) work->cuda_d2h_bytes += y_bytes;
    add_sync_ns(t0, work);
    const bool ok = all_finite(jv_out, h->dim) && (f_out_opt == nullptr || all_finite(f_out_opt, h->dim));
    return ok ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status nvrtc_fast_trajectory_host(
    void *handle,
    const mosaic_nvrtc_traj_config *cfg,
    const double *y0_in,
    size_t y_len,
    const double *params_in,
    size_t params_len,
    const double *t_schedule_in,
    double *traj_out,
    mosaic_nvrtc_traj_stats *stats_out,
    mosaic_work_counters *work) {
    if (stats_out != nullptr) *stats_out = mosaic_nvrtc_traj_stats{};
    if (handle == nullptr || cfg == nullptr || y0_in == nullptr ||
        t_schedule_in == nullptr || traj_out == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    auto *h = static_cast<NvrtcProgramHandle *>(handle);
    std::lock_guard<std::mutex> lock(h->mu);
    if (y_len != h->dim || params_len != h->num_params ||
        (params_len > 0u && params_in == nullptr) ||
        cfg->n_outputs < 2u || cfg->n_outputs > MOSAIC_NVRTC_MAX_OUTPUTS ||
        (cfg->method_id != MOSAIC_NVRTC_METHOD_DOPRI5 &&
         cfg->method_id != MOSAIC_NVRTC_METHOD_TSIT5) ||
        (cfg->controller_kind != MOSAIC_NVRTC_CTRL_INTEGRAL &&
         cfg->controller_kind != MOSAIC_NVRTC_CTRL_PI &&
         cfg->controller_kind != MOSAIC_NVRTC_CTRL_PREDICTIVE_CAPPED) ||
        !all_finite(y0_in, h->dim) || !all_finite(params_in, params_len)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!std::isfinite(cfg->rtol) || cfg->rtol < 0.0 ||
        !std::isfinite(cfg->atol) || cfg->atol < 0.0 ||
        !std::isfinite(cfg->initial_step) || cfg->initial_step < 0.0 ||
        !std::isfinite(cfg->min_step) || cfg->min_step <= 0.0 ||
        !std::isfinite(cfg->max_step) || cfg->max_step <= 0.0 ||
        !std::isfinite(cfg->safety) || cfg->safety <= 0.0 || cfg->safety >= 1.0 ||
        !std::isfinite(cfg->min_factor) || cfg->min_factor <= 0.0 ||
        !std::isfinite(cfg->max_factor) || cfg->max_factor < cfg->min_factor ||
        !std::isfinite(cfg->reject_max_factor) || cfg->reject_max_factor <= 0.0 ||
        cfg->reject_max_factor > 1.0 || cfg->max_attempts == 0u ||
        ((cfg->flags & MOSAIC_NVRTC_FLAG_FIXED_STEP) != 0u && !(cfg->initial_step > 0.0))) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t k = 0u; k < cfg->n_outputs; ++k) {
        if (!std::isfinite(t_schedule_in[k]) ||
            (k > 0u && !(t_schedule_in[k] > t_schedule_in[k - 1u]))) {
            return MOSAIC_INVALID_ARGUMENT;
        }
    }

    const auto t0 = steady_clock::now();
    if (cudaSetDevice(h->device_id) != cudaSuccess || !h->ensure_traj_buffers(cfg->n_outputs)) {
        add_sync_ns(t0, work);
        return MOSAIC_RESOURCE_EXHAUSTED;
    }
    const std::size_t y_bytes = h->dim * sizeof(double);
    const std::size_t p_bytes = params_len * sizeof(double);
    const std::size_t sched_bytes = cfg->n_outputs * sizeof(double);
    const std::size_t traj_bytes = cfg->n_outputs * h->dim * sizeof(double);

    if (cudaMemcpyAsync(h->d_y_buf, y0_in, y_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_t_sched, t_schedule_in, sched_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        (params_len > 0u &&
         cudaMemcpyAsync(h->d_p, params_in, p_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess)) {
        (void)cudaStreamSynchronize(h->stream);
        add_sync_ns(t0, work);
        return MOSAIC_INTERNAL_ERROR;
    }
    if (work != nullptr) work->cuda_h2d_bytes += y_bytes + sched_bytes + p_bytes;

    int method_id = cfg->method_id;
    int controller_kind = cfg->controller_kind;
    int fixed_step = ((cfg->flags & MOSAIC_NVRTC_FLAG_FIXED_STEP) != 0u) ? 1 : 0;
    unsigned long long nx = static_cast<unsigned long long>(h->grid_nx);
    unsigned long long ny = static_cast<unsigned long long>(h->grid_ny);
    unsigned long long nc = static_cast<unsigned long long>(h->num_components);
    unsigned long long n_out = static_cast<unsigned long long>(cfg->n_outputs);
    double rtol = cfg->rtol;
    double atol = cfg->atol;
    double initial_step = cfg->initial_step;
    double min_step = cfg->min_step;
    double max_step = cfg->max_step;
    double safety = cfg->safety;
    double min_factor = cfg->min_factor;
    double max_factor = cfg->max_factor;
    double reject_max_factor = cfg->reject_max_factor;
    unsigned long long max_attempts = static_cast<unsigned long long>(cfg->max_attempts);
    const double *p_arg = (params_len > 0u) ? h->d_p : nullptr;

    void *args[]{
        &method_id, &controller_kind, &fixed_step,
        &nx, &ny, &nc, &n_out,
        &rtol, &atol, &initial_step, &min_step, &max_step,
        &safety, &min_factor, &max_factor, &reject_max_factor,
        &max_attempts,
        &p_arg, &h->d_t_sched, &h->d_y_buf, &h->d_k_buf, &h->d_y_stage,
        &h->d_traj_out, &h->d_summary};

    if (cuLaunchKernel(h->fn_traj, 1u, 1u, 1u, 256u, 1u, 1u, 0u,
                       reinterpret_cast<CUstream>(h->stream), args, nullptr) != CUDA_SUCCESS) {
        (void)cudaStreamSynchronize(h->stream);
        add_sync_ns(t0, work);
        return MOSAIC_INTERNAL_ERROR;
    }
    DeviceTrajSummary sum{};
    if (cudaMemcpyAsync(traj_out, h->d_traj_out, traj_bytes, cudaMemcpyDeviceToHost, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(&sum, h->d_summary, sizeof(sum), cudaMemcpyDeviceToHost, h->stream) != cudaSuccess ||
        cudaStreamSynchronize(h->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(h->stream);
        add_sync_ns(t0, work);
        return MOSAIC_INTERNAL_ERROR;
    }
    add_sync_ns(t0, work);

    mosaic_status st = static_cast<mosaic_status>(sum.status_code);
    if (st == MOSAIC_OK && !all_finite(traj_out, cfg->n_outputs * h->dim)) {
        st = MOSAIC_NUMERICAL_FAILURE;
    }
    if (work != nullptr) {
        work->cuda_kernel_launches += 1u;
        work->cuda_d2h_bytes += traj_bytes + sizeof(sum);
        work->accepted_steps += static_cast<std::uint64_t>(sum.accepted_steps);
        work->rejected_steps += static_cast<std::uint64_t>(sum.rejected_steps);
        work->rhs_evals += static_cast<std::uint64_t>(sum.rhs_evals);
    }
    if (stats_out != nullptr) {
        stats_out->last_t = sum.last_t;
        stats_out->last_h = sum.last_h;
        stats_out->last_wrms = sum.last_wrms;
        stats_out->h2d_count = 1u;
        stats_out->d2h_count = 1u;
        stats_out->launch_count = 1u;
        stats_out->accepted_steps = static_cast<std::uint64_t>(sum.accepted_steps);
        stats_out->rejected_steps = static_cast<std::uint64_t>(sum.rejected_steps);
        stats_out->rhs_evals = static_cast<std::uint64_t>(sum.rhs_evals);
        stats_out->next_output_idx = static_cast<std::uint64_t>(sum.next_output_idx);
        stats_out->cooperative_launch = 0;
        stats_out->grid_blocks = 1;
        stats_out->status = st;
        stats_out->reserved = 0;
    }
    return st;
}

}  // namespace

extern "C" MOSAIC_ODE_API mosaic_status mosaic_get_fast_cuda_nvrtc_api_v1(
    mosaic_fast_cuda_nvrtc_api_v1 *out) {
    if (out == nullptr ||
        out->abi_version != MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION ||
        out->struct_size < sizeof(mosaic_fast_cuda_nvrtc_api_v1)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    *out = mosaic_fast_cuda_nvrtc_api_v1{};
    out->abi_version = MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION;
    out->struct_size = static_cast<uint32_t>(sizeof(mosaic_fast_cuda_nvrtc_api_v1));
    out->library_abi_version = &nvrtc_fast_library_abi_version;
    out->program_compile = &nvrtc_fast_program_compile;
    out->program_destroy = &nvrtc_fast_program_destroy;
    out->eval_rhs_host = &nvrtc_fast_eval_rhs_host;
    out->eval_jvp_host = &nvrtc_fast_eval_jvp_host;
    out->trajectory_host = &nvrtc_fast_trajectory_host;
    return MOSAIC_OK;
}
