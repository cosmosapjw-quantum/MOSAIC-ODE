#pragma once

// Dimension-specialized two-species Brusselator CPU comparator. One workspace
// per IVP. Only State and y are persistent solver state at an attempt boundary.
#include "p56_common.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace p56 {

class Cpu {
    struct Mat { double a, b, c, d; };
    int n, m;
    double q, wnorm{};
    std::vector<Mat> diag, inv;
    std::vector<double> stages, stage_y, rhs;
    std::vector<std::array<double, 7>> lu;
    std::vector<int> piv;
    bool band{};

    static int dimension(int sites) {
        if (sites < 1 || sites > std::numeric_limits<int>::max() / 16)
            throw std::invalid_argument("invalid site count");
        return 2 * sites;
    }

    bool build(const double *y, double h) {
        const double shift = 1. / (gamma_r * h);
        wnorm = 0.;
        for (int i = 0; i < n; ++i) {
            const double u = y[2*i], v = y[2*i+1];
            const double uv = 2.*u*v, uu = u*u;
            const Mat d{shift - (uv - 4. - 2.*q), -uu, uv - 3., shift - (-uu - 2.*q)};
            diag[i] = d;
            const double off = q * ((i > 0) + (i+1 < n));
            const double r = std::abs(d.a) + std::abs(d.b) + off;
            const double s = std::abs(d.c) + std::abs(d.d) + off;
            if (!std::isfinite(r) || !std::isfinite(s)) return false;
            wnorm = std::max(wnorm, std::max(r, s));
        }
        return wnorm > 0.;
    }

    // Scalar partial pivoting across block boundaries. A band (2,2)
    // acquires up to four upper diagonals. Swap the active portion only,
    // replaying the same swaps before each RHS elimination.
    double &at(int i, int j) { return lu[i][2+j-i]; }

    bool pivoted() {
        ++pivot_retries;
        band = true;
        for (int i = 0; i < m; ++i) {
            lu[i].fill(0.);
            if (i >= 2) at(i, i-2) = -q;
            if (i+2 < m) at(i, i+2) = -q;
            const Mat d = diag[i/2];
            at(i,i) = (i&1) ? d.d : d.a;
            at(i,i^1) = (i&1) ? d.c : d.b;
        }
        for (int k = 0; k < m; ++k) {
            const int end = std::min(k+3, m), last = std::min(k+5, m);
            int p = k;
            for (int i = k+1; i < end; ++i)
                if (std::abs(at(i,k)) > std::abs(at(p,k))) p = i;
            if (!std::isfinite(at(p,k)) ||
                std::abs(at(p,k)) <= std::numeric_limits<double>::epsilon()*wnorm) return false;
            piv[k] = p;
            if (p != k)
                for (int j = k; j < last; ++j) std::swap(at(k,j), at(p,j));
            for (int i = k+1; i < end; ++i) {
                at(i,k) /= at(k,k);
                for (int j = k+1; j < last; ++j) at(i,j) -= at(i,k)*at(k,j);
            }
        }
        return true;
    }

    bool factor() {
        band = false;
        const double qq = q*q;
        Mat last{};
        // S_i = D_i - q^2 S_{i-1}^{-1}. Guard against ill conditioned
        // blocks relative to the *original* scale before taking reciprocals.
        const double threshold = std::sqrt(std::numeric_limits<double>::epsilon())*wnorm;
        for (int i = 0; i < n; ++i) {
            const Mat d = diag[i];
            const Mat s{d.a-qq*last.a, d.b-qq*last.b, d.c-qq*last.c, d.d-qq*last.d};
            const double det = s.a*s.d - s.b*s.c;
            const double adj_norm = std::max(std::abs(s.d)+std::abs(s.b),
                                             std::abs(s.c)+std::abs(s.a));
            if (!std::isfinite(det) || !(std::abs(det) > threshold*adj_norm))
                return pivoted();
            const double f = 1./det;
            last = inv[i] = Mat{s.d*f, -s.b*f, -s.c*f, s.a*f};
        }
        return true;
    }

    void solve(double *x) {
        if (band) {
            std::copy_n(rhs.data(), m, x);
            for (int k = 0; k < m; ++k) {
                std::swap(x[k], x[piv[k]]);
                for (int i = k+1; i < std::min(m,k+3); ++i) x[i] -= at(i,k)*x[k];
            }
            for (int k = m-1; k >= 0; --k) {
                for (int j = k+1; j < std::min(m,k+5); ++j) x[k] -= at(k,j)*x[j];
                x[k] /= at(k,k);
            }
            return;
        }
        double u = 0., v = 0.;
        for (int i = 0; i < n; ++i) {
            const Mat s = inv[i];
            const double a = rhs[2*i]+q*u, b = rhs[2*i+1]+q*v;
            x[2*i] = u = s.a*a + s.b*b;
            x[2*i+1] = v = s.c*a + s.d*b;
        }
        for (int i = n-2; i >= 0; --i) {
            const Mat s = inv[i];
            const double a = q*u, b = q*v;
            u = (x[2*i] += s.a*a + s.b*b);
            v = (x[2*i+1] += s.c*a + s.d*b);
        }
    }

    double backward(const double *x) const {
        constexpr double invalid = std::numeric_limits<double>::infinity();
        double xm = 0., bm = 0., rm = 0.;
        for (int i = 0; i < n; ++i) {
            const int j = 2*i;
            const Mat d = diag[i];
            const double u = x[j], v = x[j+1];
            const double a = rhs[j], b = rhs[j+1];
            const double ru = d.a*u + d.b*v - a - q*((i ? x[j-2] : 0.)+(i+1<n ? x[j+2] : 0.));
            const double rv = d.c*u + d.d*v - b - q*((i ? x[j-1] : 0.)+(i+1<n ? x[j+3] : 0.));
            if (!std::isfinite(ru) || !std::isfinite(rv)) return invalid;
            xm = std::max(xm, std::max(std::abs(u), std::abs(v)));
            bm = std::max(bm, std::max(std::abs(a), std::abs(b)));
            rm = std::max(rm, std::max(std::abs(ru), std::abs(rv)));
        }
        const double den = wnorm*xm + bm;
        if (!std::isfinite(den)) return invalid;
        if (den == 0.) return xm == 0. && bm == 0. && rm == 0. ? 0. : invalid;
        return rm/den;
    }

    template<int S>
    bool stage(const double *y, double h, double &eta) {
        const double *z = y;
        if constexpr (S > 0) {
            double coeff[S];
            for (int k = 0; k < S; ++k) coeff[k] = C[S][k]/h;
            for (int j = 0; j < m; ++j) {
                double yz = 0., wz = 0.;
                for (int k = 0; k < S; ++k) {
                    const double x = stages[k*m+j];
                    yz += A[S][k]*x;
                    wz += coeff[k]*x;
                }
                stage_y[j] = y[j]+yz;
                rhs[j] = wz;
            }
            z = stage_y.data();
        }
        for (int j = 0; j < m; j += 2) {
            const double u = z[j], v = z[j+1], uuv = u*u*v;
            const double a = 1. + uuv - 4.*u + q*((j ? z[j-2] : 1.)-2.*u+(j+2<m ? z[j+2] : 1.));
            const double b = 3.*u - uuv + q*((j ? z[j-1] : 3.)-2.*v+(j+2<m ? z[j+3] : 3.));
            rhs[j] = S ? a + rhs[j] : a;
            rhs[j+1] = S ? b + rhs[j+1] : b;
        }
        double *x = stages.data()+S*m;
        solve(x);
        double residual = backward(x);
        if (!(residual <= 1.e-11)) {
            if (band || !pivoted()) return false;
            solve(x);
            residual = backward(x);
            if (!(residual <= 1.e-11)) return false;
        }
        eta = std::max(eta, residual);
        if constexpr (S < 7) return stage<S+1>(y, h, eta);
        return true;
    }

public:
    int pivot_retries{};
    explicit Cpu(int sites) : n(sites), m(dimension(n)), q(0.),
        diag(n), inv(n), stages(8*m), stage_y(m), rhs(m), lu(m), piv(m) {
        const double dx = 1./(n+1);
        q = .02/(dx*dx);
    }

    // stop_accepted and max_attempts are absolute. A quota stop (1) preserves
    // even a rejected trial's PI state. A numerical failure (2) never commits y.
    int advance(State &s, double *y, const double *schedule, double *outputs,
                int stop_accepted, Trace *trace, double *audit_ys, int max_attempts) {
        const auto fail = [&]() { s.status = 2; return 2; };
        if (!y || !schedule || !outputs || s.status || s.fail ||
            s.next < 1 || s.next > 101 || s.attempts < 0 || s.rejected < 0 || s.accepted < 0 ||
            s.attempts-s.accepted != s.rejected || !std::isfinite(s.prev) ||
            (s.prev < 0. && s.prev != -1.) || s.prev > 1. ||
            (s.prev_rejected != 0 && s.prev_rejected != 1) || !std::isfinite(s.t) ||
            !(s.h > 0.) || !std::isfinite(s.h) || !(s.rtol > 0.) || !(s.atol > 0.) ||
            !std::isfinite(s.rtol) || !std::isfinite(s.atol)) return fail();
        if (!s.attempts && s.next == 1) std::copy_n(y, m, outputs);
        while (s.next <= 100 && (stop_accepted <= 0 || s.accepted < stop_accepted)) {
            const int index = s.attempts;
            if (index >= max_attempts) return 1;
            const double target = schedule[s.next];
            const double rem = target-s.t;
            const bool clipped = s.h >= rem || s.t+s.h >= target;
            const double h = clipped ? rem : s.h;
            double eta = 0.;
            if (!std::isfinite(target) || !(h >= 1.e-15) || !(s.t+h > s.t) ||
                !build(y, h) || !factor() || !stage<0>(y, h, eta)) return fail();
            double sum = 0.;
            for (int j = 0; j < m; ++j) {
                double change = 0.;
                for (int k = 0; k < 8; ++k) change += B[k]*stages[k*m+j];
                const double u = stage_y[j] = y[j]+change;
                const double scale = s.atol+s.rtol*std::max(std::abs(y[j]), std::abs(u));
                if (!std::isfinite(u) || !std::isfinite(scale)) return fail();
                const double z = stages[7*m+j]/scale;
                sum += z*z;
            }
            const double err = std::sqrt(sum/m);
            if (!std::isfinite(err)) return fail();
            const bool accept = err <= 1.;
            if (trace) trace[index] = Trace{s.t,h,err,eta,s.prev,int(accept)};
            if (accept) {
                std::copy_n(stage_y.data(), m, y);
                if (clipped) std::copy_n(y, m, outputs+std::size_t(s.next)*m);
            }
            if (audit_ys) std::copy_n(y, m, audit_ys+std::size_t(index)*m);
            p56::advance(s, h, target, clipped, err, eta);
        }
        return 0;
    }
};

} // namespace p56
