#ifndef MOSAIC_ODE_STEP_AUDIT_JSONL_HPP
#define MOSAIC_ODE_STEP_AUDIT_JSONL_HPP

#include "mosaic_ode/poly_backbone.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace mosaic_ode {
namespace detail_sha256 {

inline std::uint32_t rotr(std::uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline std::string sha256_hex(const void *data, std::size_t len) {
    static constexpr std::uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    std::array<std::uint32_t, 8> h{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const auto *bytes = static_cast<const std::uint8_t *>(data);
    const std::uint64_t bit_len = static_cast<std::uint64_t>(len) * 8ULL;

    auto process_block = [&](const std::uint8_t block[64]) noexcept {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[4 * i]) << 24u) |
                   (static_cast<std::uint32_t>(block[4 * i + 1]) << 16u) |
                   (static_cast<std::uint32_t>(block[4 * i + 2]) << 8u) |
                   static_cast<std::uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const std::uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const std::uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    std::size_t off = 0u;
    while (off + 64u <= len) {
        process_block(bytes + off);
        off += 64u;
    }
    std::uint8_t tail[128]{};
    const std::size_t rem = len - off;
    if (rem > 0u) std::memcpy(tail, bytes + off, rem);
    tail[rem] = 0x80u;
    const std::size_t pad_len = (rem < 56u) ? 64u : 128u;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 1u - static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>((bit_len >> (8u * i)) & 0xffu);
    }
    process_block(tail);
    if (pad_len == 128u) process_block(tail + 64u);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[static_cast<std::size_t>(i * 8 + j)] =
                kHex[(h[static_cast<std::size_t>(i)] >> (28u - 4u * static_cast<unsigned>(j))) & 0xfu];
        }
    }
    return out;
}

inline std::string compute_traj_sha256(
    std::size_t dim,
    std::size_t n_outputs,
    std::uint64_t accepted_steps,
    const double *traj_out) {
    // Hash header metadata + raw IEEE-754 trajectory bytes for deterministic 1-to-1 replay join.
    std::uint64_t hdr[3]{
        static_cast<std::uint64_t>(dim),
        static_cast<std::uint64_t>(n_outputs),
        accepted_steps,
    };
    const std::size_t traj_bytes = dim * n_outputs * sizeof(double);
    std::string buf;
    buf.resize(sizeof(hdr) + traj_bytes);
    std::memcpy(buf.data(), hdr, sizeof(hdr));
    if (traj_out != nullptr && traj_bytes > 0u) {
        std::memcpy(buf.data() + sizeof(hdr), traj_out, traj_bytes);
    }
    return sha256_hex(buf.data(), buf.size());
}

}  // namespace detail_sha256

class StepAuditJsonlWriter {
public:
    StepAuditJsonlWriter() = default;
    ~StepAuditJsonlWriter() noexcept { close(); }

    StepAuditJsonlWriter(const StepAuditJsonlWriter &) = delete;
    StepAuditJsonlWriter &operator=(const StepAuditJsonlWriter &) = delete;

    bool open(const char *path) noexcept {
        close();
        io_error_ = false;
        if (path == nullptr || path[0] == '\0') return false;
        fp_ = std::fopen(path, "wb");
        count_ = 0u;
        return fp_ != nullptr;
    }

    void close() noexcept {
        if (fp_ != nullptr) {
            if (std::fflush(fp_) != 0 || std::ferror(fp_) != 0) io_error_ = true;
            if (std::fclose(fp_) != 0) io_error_ = true;
            fp_ = nullptr;
        }
    }

    [[nodiscard]] bool is_open() const noexcept { return fp_ != nullptr; }
    [[nodiscard]] bool has_io_error() const noexcept { return io_error_; }
    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }

    static void callback(void *user_ctx, const StepAuditRecord &rec) noexcept {
        if (user_ctx == nullptr) return;
        static_cast<StepAuditJsonlWriter *>(user_ctx)->write(rec);
    }

    void write(const StepAuditRecord &rec) noexcept {
        if (fp_ == nullptr) return;
        if (rec.dim == 0u || rec.y0 == nullptr || rec.y1 == nullptr) {
            io_error_ = true;
            return;
        }
        auto write_double = [&](double x) noexcept {
            if (!std::isfinite(x)) {
                io_error_ = true;
                std::fputs("null", fp_);
                return;
            }
            if (std::fprintf(fp_, "%.17g", x) < 0) io_error_ = true;
        };
        auto write_vec = [&](const char *key, const double *v, std::size_t len) noexcept {
            if (std::fprintf(fp_, ",\"%s\":[", key) < 0) io_error_ = true;
            for (std::size_t i = 0u; i < len; ++i) {
                if (i > 0u && std::fputc(',', fp_) == EOF) io_error_ = true;
                write_double(v[i]);
            }
            if (std::fputc(']', fp_) == EOF) io_error_ = true;
        };

        std::fprintf(
            fp_,
            "{\"step_id\":%llu,\"method\":\"%s\",\"dim\":%zu,\"order\":%d,\"t0\":",
            static_cast<unsigned long long>(rec.step_index),
            rec.method ? rec.method : "UNKNOWN",
            rec.dim,
            rec.order);
        write_double(rec.t0);
        std::fputs(",\"t1\":", fp_); write_double(rec.t1);
        std::fputs(",\"h\":", fp_); write_double(rec.h);
        std::fputs(",\"rtol\":", fp_); write_double(rec.rtol);
        std::fputs(",\"atol\":", fp_); write_double(rec.atol);
        std::fputs(",\"wrms_reported\":", fp_); write_double(rec.wrms_reported);
        std::fputs(",\"backward_error_reported\":", fp_); write_double(rec.backward_error_reported);
        std::fprintf(fp_, ",\"enforce_nonnegativity\":%s,\"nonneg_tol\":", rec.enforce_nonnegativity ? "true" : "false");
        write_double(rec.nonneg_tol);

        if (rec.atol_vec != nullptr) {
            bool uniform = true;
            for (std::size_t i = 0u; i < rec.dim; ++i) {
                if (rec.atol_vec[i] != rec.atol) {
                    uniform = false;
                    break;
                }
            }
            if (!uniform) write_vec("atol_vec", rec.atol_vec, rec.dim);
        }
        write_vec("y0", rec.y0, rec.dim);
        write_vec("y1", rec.y1, rec.dim);
        if (rec.f0 != nullptr) write_vec("f0", rec.f0, rec.dim);
        if (rec.err_or_delta != nullptr) write_vec("err_or_delta", rec.err_or_delta, rec.dim);

        if (rec.stages != nullptr) {
            std::size_t stage_mult = 0u;
            const bool is_bdf = (rec.method != nullptr && std::strcmp(rec.method, "BDF") == 0);
            if (rec.method != nullptr && std::strcmp(rec.method, "RODAS5P") == 0) {
                stage_mult = 8u;
            } else if (rec.method != nullptr &&
                       (std::strcmp(rec.method, "DOPRI5") == 0 || std::strcmp(rec.method, "TSIT5") == 0)) {
                stage_mult = 7u;
            } else if (is_bdf && rec.order >= 1) {
                stage_mult = static_cast<std::size_t>(rec.order + 1);
            }
            if (is_bdf && rec.order >= 1) {
                // Always emit y_pred (Z_pred[0]) and z1_post (Z_post[1] = h*y'_1) for all dims
                // so the independent oracle checks the original ODE collocation residual at dim > 64 too.
                write_vec("z1_post", rec.stages + rec.dim, rec.dim);
                if (rec.aux != nullptr) {
                    write_vec("y_pred", rec.aux, rec.dim);
                }
            }
            if (stage_mult > 0u) {
                const std::size_t total = stage_mult * rec.dim;
                if (rec.dim <= 64u) {
                    write_vec("stages", rec.stages, total);
                    if (rec.aux != nullptr && is_bdf) {
                        write_vec("aux", rec.aux, total);
                    }
                } else {
                    for (std::size_t si = 0u; si < total; ++si) {
                        if (!std::isfinite(rec.stages[si])) {
                            io_error_ = true;
                            break;
                        }
                    }
                    const std::string sh =
                        detail_sha256::sha256_hex(rec.stages, total * sizeof(double));
                    std::fprintf(fp_, ",\"stages_sha256\":\"%s\"", sh.c_str());
                }
            }
        }
        if (std::fputs("}\n", fp_) == EOF || std::ferror(fp_) != 0) io_error_ = true;
        ++count_;
    }

    void write_jfnk(
        std::size_t dim,
        int order,
        double t0,
        double t1,
        double h,
        double h_prev,
        bool use_bdf2,
        double rtol,
        double atol,
        double wrms_reported,
        double newton_tol,
        const double *y0,
        const double *y_prev,
        const double *y1,
        const double *f0,
        const double *f1,
        const double *lte,
        int homotopy_active) noexcept {
        if (fp_ == nullptr) return;
        if (dim == 0u || y0 == nullptr || y1 == nullptr) {
            io_error_ = true;
            return;
        }
        auto write_double = [&](double x) noexcept {
            if (!std::isfinite(x)) {
                io_error_ = true;
                std::fputs("null", fp_);
                return;
            }
            if (std::fprintf(fp_, "%.17g", x) < 0) io_error_ = true;
        };
        auto write_vec = [&](const char *key, const double *v) noexcept {
            if (std::fprintf(fp_, ",\"%s\":[", key) < 0) io_error_ = true;
            for (std::size_t i = 0u; i < dim; ++i) {
                if (i > 0u && std::fputc(',', fp_) == EOF) io_error_ = true;
                write_double(v[i]);
            }
            if (std::fputc(']', fp_) == EOF) io_error_ = true;
        };
        std::fprintf(
            fp_,
            "{\"step_id\":%llu,\"method\":\"JFNK\",\"dim\":%zu,\"order\":%d,\"t0\":",
            static_cast<unsigned long long>(count_),
            dim,
            order);
        write_double(t0);
        std::fputs(",\"t1\":", fp_); write_double(t1);
        std::fputs(",\"h\":", fp_); write_double(h);
        std::fputs(",\"h_prev\":", fp_); write_double(h_prev);
        std::fprintf(fp_, ",\"use_bdf2\":%s,\"rtol\":", use_bdf2 ? "true" : "false");
        write_double(rtol);
        std::fputs(",\"atol\":", fp_); write_double(atol);
        std::fputs(",\"wrms_reported\":", fp_); write_double(wrms_reported);
        std::fputs(",\"newton_tol\":", fp_); write_double(newton_tol);
        std::fprintf(fp_, ",\"enforce_nonnegativity\":false,\"nonneg_tol\":0,\"homotopy_active\":%d", homotopy_active);
        write_vec("y0", y0);
        if (use_bdf2 && y_prev != nullptr) write_vec("y_prev", y_prev);
        write_vec("y1", y1);
        if (f0 != nullptr) write_vec("f0", f0);
        if (f1 != nullptr) write_vec("f1", f1);
        if (lte != nullptr) write_vec("err_or_delta", lte);
        if (std::fputs("}\n", fp_) == EOF || std::ferror(fp_) != 0) io_error_ = true;
        ++count_;
    }

    void write_minimal_step(
        const char *method,
        std::uint64_t step_id,
        std::size_t dim,
        double t0,
        double t1,
        double h,
        double rtol,
        double atol,
        double wrms_reported,
        double bwd_reported,
        const double *y0,
        const double *y1,
        int order = 5) noexcept {
        if (fp_ == nullptr) return;
        if (dim == 0u || y0 == nullptr || y1 == nullptr) {
            io_error_ = true;
            return;
        }
        auto write_double = [&](double x) noexcept {
            if (!std::isfinite(x)) {
                io_error_ = true;
                std::fputs("null", fp_);
                return;
            }
            if (std::fprintf(fp_, "%.17g", x) < 0) io_error_ = true;
        };
        auto write_vec = [&](const char *key, const double *v) noexcept {
            if (std::fprintf(fp_, ",\"%s\":[", key) < 0) io_error_ = true;
            for (std::size_t i = 0u; i < dim; ++i) {
                if (i > 0u && std::fputc(',', fp_) == EOF) io_error_ = true;
                write_double(v[i]);
            }
            if (std::fputc(']', fp_) == EOF) io_error_ = true;
        };
        std::fprintf(
            fp_,
            "{\"step_id\":%llu,\"method\":\"%s\",\"dim\":%zu,\"order\":%d,\"t0\":",
            static_cast<unsigned long long>(step_id),
            method ? method : "UNKNOWN",
            dim,
            order);
        write_double(t0);
        std::fputs(",\"t1\":", fp_); write_double(t1);
        std::fputs(",\"h\":", fp_); write_double(h);
        std::fputs(",\"rtol\":", fp_); write_double(rtol);
        std::fputs(",\"atol\":", fp_); write_double(atol);
        std::fputs(",\"wrms_reported\":", fp_); write_double(wrms_reported);
        std::fputs(",\"backward_error_reported\":", fp_); write_double(bwd_reported);
        std::fputs(",\"enforce_nonnegativity\":false,\"nonneg_tol\":0", fp_);
        write_vec("y0", y0);
        write_vec("y1", y1);
        if (std::fputs("}\n", fp_) == EOF || std::ferror(fp_) != 0) io_error_ = true;
        ++count_;
    }

private:
    FILE *fp_{nullptr};
    std::uint64_t count_{0u};
    bool io_error_{false};
};

}  // namespace mosaic_ode

#endif
