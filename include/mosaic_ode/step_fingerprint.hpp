#ifndef MOSAIC_ODE_STEP_FINGERPRINT_HPP
#define MOSAIC_ODE_STEP_FINGERPRINT_HPP

#include "mosaic_ode/poly_backbone.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace mosaic_ode {

namespace detail_step_fp {

inline constexpr std::uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline constexpr std::uint32_t rotr32(std::uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline void write_u64_le(std::uint8_t out[8], std::uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<std::uint8_t>((v >> (8u * static_cast<unsigned>(i))) & 0xffu);
    }
}

inline void write_f64_le(std::uint8_t out[8], double v) noexcept {
    std::uint64_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    write_u64_le(out, bits);
}

inline void digest_to_hex(const std::uint8_t digest[32], char out_hex65[65]) noexcept {
    static constexpr char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex65[2 * i] = kHex[(digest[i] >> 4u) & 0xfu];
        out_hex65[2 * i + 1] = kHex[digest[i] & 0xfu];
    }
    out_hex65[64] = '\0';
}

// Streaming FIPS 180-4 SHA-256 context (zero heap allocation).
class Sha256Stream {
public:
    Sha256Stream() noexcept { reset(); }

    void reset() noexcept {
        h_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        total_bytes_ = 0u;
        buf_len_ = 0u;
    }

    void update(const void *data, std::size_t len) noexcept {
        if (len == 0u) return;
        const auto *src = static_cast<const std::uint8_t *>(data);
        total_bytes_ += static_cast<std::uint64_t>(len);
        if (buf_len_ > 0u) {
            const std::size_t take = (len < (64u - buf_len_)) ? len : (64u - buf_len_);
            std::memcpy(buf_ + buf_len_, src, take);
            buf_len_ += take;
            src += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
        while (len >= 64u) {
            compress(src);
            src += 64u;
            len -= 64u;
        }
        if (len > 0u) {
            std::memcpy(buf_, src, len);
            buf_len_ = len;
        }
    }

    void finalize(std::uint8_t out[32]) noexcept {
        const std::uint64_t bit_len = total_bytes_ * 8ULL;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            while (buf_len_ < 64u) buf_[buf_len_++] = 0u;
            compress(buf_);
            buf_len_ = 0u;
        }
        while (buf_len_ < 56u) buf_[buf_len_++] = 0u;
        for (int i = 0; i < 8; ++i) {
            buf_[63 - i] = static_cast<std::uint8_t>((bit_len >> (8u * static_cast<unsigned>(i))) & 0xffu);
        }
        compress(buf_);
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t word = h_[static_cast<std::size_t>(i)];
            out[4 * i] = static_cast<std::uint8_t>((word >> 24u) & 0xffu);
            out[4 * i + 1] = static_cast<std::uint8_t>((word >> 16u) & 0xffu);
            out[4 * i + 2] = static_cast<std::uint8_t>((word >> 8u) & 0xffu);
            out[4 * i + 3] = static_cast<std::uint8_t>(word & 0xffu);
        }
    }

private:
    void compress(const std::uint8_t block[64]) noexcept {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[4 * i]) << 24u) |
                   (static_cast<std::uint32_t>(block[4 * i + 1]) << 16u) |
                   (static_cast<std::uint32_t>(block[4 * i + 2]) << 8u) |
                   static_cast<std::uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const std::uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        std::uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
            const std::uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    std::array<std::uint32_t, 8> h_{};
    std::uint64_t total_bytes_{0u};
    std::uint8_t buf_[64]{};
    std::size_t buf_len_{0u};
};

}  // namespace detail_step_fp

// Canonical MOSAIC-STEP-FP-V1 rolling SHA-256 chain (zero dependencies, zero heap alloc):
//   h_0     = SHA256("MOSAIC-STEP-FP-V1\0")
//   h_{k+1} = SHA256(h_k || u64_le(step_id) || f64_le(t0) || f64_le(t1) || u64_le(dim) || f64_le[dim](y1))
// Bit-exact with tools/replay_recovery_evidence.py::compute_step_fingerprint.
class StepFingerprintChain {
public:
    StepFingerprintChain() noexcept { reset(); }

    void reset() noexcept {
        static constexpr char kTag[] = "MOSAIC-STEP-FP-V1";
        detail_step_fp::Sha256Stream s;
        s.update(kTag, sizeof(kTag));  // includes trailing '\0' (18 bytes)
        s.finalize(digest_.data());
        steps_ = 0u;
        ok_ = true;
    }

    void restore_state(const std::uint8_t state32[32], std::uint64_t step_count) noexcept {
        std::memcpy(digest_.data(), state32, 32u);
        steps_ = step_count;
        ok_ = true;
    }

    void snapshot_state(std::uint8_t out32[32]) const noexcept {
        std::memcpy(out32, digest_.data(), 32u);
    }

    bool update(
        std::uint64_t step_id,
        double t0,
        double t1,
        std::size_t dim,
        const double *y1) noexcept {
        if (!ok_ || y1 == nullptr || dim == 0u ||
            !std::isfinite(t0) || !std::isfinite(t1) || !(t1 > t0)) {
            ok_ = false;
            return false;
        }
        std::uint8_t hdr[32];
        detail_step_fp::write_u64_le(hdr + 0, step_id);
        detail_step_fp::write_f64_le(hdr + 8, t0);
        detail_step_fp::write_f64_le(hdr + 16, t1);
        detail_step_fp::write_u64_le(hdr + 24, static_cast<std::uint64_t>(dim));

        detail_step_fp::Sha256Stream s;
        s.update(digest_.data(), 32u);
        s.update(hdr, 32u);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        for (std::size_t i = 0u; i < dim; ++i) {
            if (!std::isfinite(y1[i])) {
                ok_ = false;
                return false;
            }
        }
        s.update(y1, dim * sizeof(double));
#else
        std::uint8_t elem[8];
        for (std::size_t i = 0u; i < dim; ++i) {
            if (!std::isfinite(y1[i])) {
                ok_ = false;
                return false;
            }
            detail_step_fp::write_f64_le(elem, y1[i]);
            s.update(elem, 8u);
        }
#endif
        s.finalize(digest_.data());
        steps_ += 1u;
        return true;
    }

    [[nodiscard]] bool is_valid() const noexcept { return ok_; }
    [[nodiscard]] std::uint64_t step_count() const noexcept { return steps_; }

    void hex(char out_hex65[65]) const noexcept {
        detail_step_fp::digest_to_hex(digest_.data(), out_hex65);
    }

    [[nodiscard]] std::string hex_string() const {
        char buf[65];
        hex(buf);
        return std::string(buf, 64u);
    }

    void invalidate() noexcept { ok_ = false; }

private:
    std::array<std::uint8_t, 32> digest_{};
    std::uint64_t steps_{0u};
    bool ok_{true};
};

// Lightweight forwarding callback bridging StepAuditCallback to StepFingerprintChain
// (and optionally chaining to an underlying StepAuditCallback such as StepAuditJsonlWriter).
struct StepFingerprintAuditBridge {
    StepFingerprintChain chain;
    StepAuditCallback inner_cb{nullptr};
    void *inner_ctx{nullptr};
    std::uint64_t step_id_offset{0u};
    std::uint64_t overhead_ns{0u};
    bool emit_fp{false};

    void reset(bool enable_fp, StepAuditCallback cb = nullptr, void *ctx = nullptr,
               std::uint64_t offset = 0u) noexcept {
        chain.reset();
        inner_cb = cb;
        inner_ctx = ctx;
        step_id_offset = offset;
        overhead_ns = 0u;
        emit_fp = enable_fp;
    }

    static void callback(void *user_ctx, const StepAuditRecord &rec) noexcept {
        if (user_ctx == nullptr) return;
        auto *self = static_cast<StepFingerprintAuditBridge *>(user_ctx);
        if (self->emit_fp) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)self->chain.update(
                self->step_id_offset + rec.step_index, rec.t0, rec.t1, rec.dim, rec.y1);
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
            if (ns > 0) self->overhead_ns += static_cast<std::uint64_t>(ns);
        }
        if (self->inner_cb != nullptr) {
            self->inner_cb(self->inner_ctx, rec);
        }
    }
};

}  // namespace mosaic_ode

#endif  // MOSAIC_ODE_STEP_FINGERPRINT_HPP
