#pragma once

#include "mosaic_ode/step_audit_jsonl.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

namespace mosaic_ode::s06 {

// Native-endian binary64 for local replay only. Identical record schema for
// full and reduced RK. File opening and writing never occur in a timed arm.
struct StageLog {
    std::FILE *fp{nullptr};
    bool good{true};
    StageLog() = default;
    StageLog(const StageLog &) = delete;
    StageLog &operator=(const StageLog &) = delete;
    ~StageLog() { close(); }
    void close() noexcept {
        if (fp && std::fclose(fp) != 0) good = false;
        fp = nullptr;
    }
    static void audit(void *ctx, const StepAuditRecord &r) noexcept {
        auto &log = *static_cast<StageLog *>(ctx);
        const double head[] = {6.25, static_cast<double>(r.step_index),
            static_cast<double>(r.dim), std::strcmp(r.method,"TSIT5")==0 ? 2. : 1.,
            r.t0, r.t1, r.h, r.rtol, r.atol, r.wrms_reported};
        auto append = [&](const double *data, std::size_t n) {
            if (log.good && std::fwrite(data, sizeof(double), n, log.fp) != n)
                log.good = false;
        };
        append(head, 10);
        append(r.y0, r.dim);
        append(r.y1, r.dim);
        append(r.stages, 7*r.dim);
    }
};

// Only the two fixed, homogeneous five-point stencils in the cohort driver.
// Do not infer equivariance of an arbitrary callback from its initial state.
struct SquareOrbits {
    using Neighbors = std::array<int, 4>;
    int side = 0, stride = 0;
    std::vector<int> lift;
    std::vector<unsigned> counts;
    std::vector<Neighbors> neighbors;
    std::vector<double> initial, dense, audit_buffer;
    StepAuditJsonlWriter *writer = nullptr;

    int orbit(int x, int y) const noexcept {
        auto radius = [this](int u) {
            return stride == 1 ? std::abs(u + 1 - side / 2) : std::min(u, side - 1 - u);
        };
        const int a = radius(x), b = radius(y), h = std::max(a,b);
        return h * (h + 1) / 2 + std::min(a,b);
    }

    bool prepare(int cid, int width, const double *y, std::size_t n, StepAuditJsonlWriter *sink) {
        if (!y || (cid != 2 && cid != 3) || width < 2 || width > 64 || width % 2) return false;
        side = width;
        stride = cid == 3 ? 1 : 2;
        if (n != static_cast<std::size_t>(stride * side * side)) return false;
        const int levels = side / 2 + (stride == 1);
        const int groups = levels * (levels + 1) / 2;
        lift.resize(n);
        counts.assign(groups * stride, 0);
        initial.resize(counts.size());
        neighbors.resize(groups);
        auto boundary = [this](int k) {
            return stride == 1 ? (k + side) % side : std::clamp(k, 0, side - 1);
        };
        for (int j = 0; j < side; ++j) {
            for (int i = 0; i < side; ++i) {
                const int r = orbit(i, j);
                Neighbors a{orbit(boundary(i+1), j), orbit(boundary(i-1), j),
                            orbit(i, boundary(j-1)), orbit(i, boundary(j+1))};
                std::sort(a.begin(), a.end());  // Preserve repeated neighbors.
                if (counts[stride*r] && neighbors[r] != a) return false;
                neighbors[r] = a;
                for (int c = 0; c < stride; ++c) {
                    const int k = stride*(i + side*j) + c, p = stride*r + c;
                    if (!std::isfinite(y[k]) ||
                        (counts[p] && std::memcmp(&initial[p], y+k, sizeof(double)))) return false;
                    lift[k] = p;
                    initial[p] = y[k];
                    ++counts[p];
                }
            }
        }
        if (std::find(counts.begin(), counts.end(), 0u) != counts.end()) return false;
        dense.resize(initial.size());
        writer = sink;
        if (writer) audit_buffer.resize(10 * n);
        return true;
    }

    void expand(const double *src, double *dst) const noexcept {
        for (std::size_t i = 0; i < lift.size(); ++i) dst[i] = src[lift[i]];
    }

    static mosaic_status rhs(void *ctx, double, const double *y, std::size_t n, double *f) noexcept {
        const auto &q = *static_cast<SquareOrbits *>(ctx);
        if (n != q.initial.size()) return MOSAIC_INVALID_ARGUMENT;
        const double h2 = (q.side+1)*(q.side+1);
        const double d = .0025 * (q.side*q.side) * .25;
        const int s = q.stride;
        for (std::size_t r = 0; r < q.neighbors.size(); ++r) {
            const auto &a = q.neighbors[r];
            const auto k = s*r;
            auto lap = [&](int c) {
                return y[s*a[0]+c]+y[s*a[1]+c]+y[s*a[2]+c]+y[s*a[3]+c]-4.*y[k+c];
            };
            const double u = y[k];
            if (s == 1) {
                f[k] = d*lap(0) + u - u*u*u;
            } else {
                const double v = y[k+1];
                f[k] = 2e-5*h2*lap(0) - u*v*v + .03*(1.-u);
                f[k+1] = 1e-5*h2*lap(1) + u*v*v - .092*v;
            }
        }
        return MOSAIC_OK;
    }

    static void audit(void *ctx, const StepAuditRecord &rec) noexcept {
        auto &q = *static_cast<SquareOrbits *>(ctx);
        StepAuditRecord full = rec;
        full.dim = q.lift.size();
        full.atol_vec = nullptr;  // scalar tolerances only
        auto copy = [&](const double *v, int column) {
            double *out = q.audit_buffer.data() + column*full.dim;
            q.expand(v, out);
            return out;
        };
        full.y0 = copy(rec.y0, 0);
        full.y1 = copy(rec.y1, 1);
        full.err_or_delta = copy(rec.err_or_delta, 2);
        full.stages = full.f0 = copy(rec.stages, 3);
        for (int a = 1; a < 7; ++a) copy(rec.stages + a*rec.dim, 3+a);
        q.writer->write(full);
    }
};
}  // namespace mosaic_ode::s06
