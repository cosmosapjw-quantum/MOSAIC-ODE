#include "mosaic_ode/poly_backbone.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mosaic_ode {
namespace {

constexpr double kPi = 3.14159265358979323846;

[[nodiscard]] bool all_finite(const double *v, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

[[nodiscard]] bool is_power_of_two(std::size_t n) noexcept {
    return n > 0 && (n & (n - 1)) == 0;
}

[[nodiscard]] Rodas5pTableau build_frozen_rodas5p_tableau() noexcept {
    // Frozen VigilODE RODAS5P snapshot (SHA-256 211255f6125b648c6955833c3da537d9c031ec78168b2918563c29fa88c8bce6)
    Rodas5pTableau t{};
    t.gamma = 0.21193756319429014;
    t.c = {0.0, 0.6358126895828704, 0.4095798393397535, 0.9769306725060716,
           0.4288403609558664, 1.0, 1.0, 1.0};
    t.b_code = {-7.502846399306121, 2.561846144803919, -11.627539656261098,
                -0.18268767659942256, 0.030198172008377946, 1.0, 1.0, 1.0};

    t.A.fill(0.0);
    auto setA = [&](std::size_t i, std::size_t j, double v) { t.A[i * 8 + j] = v; };
    setA(1, 0, 3.0);
    setA(2, 0, 2.849394379747939);
    setA(2, 1, 0.45842242204463923);
    setA(3, 0, -6.954028509809101);
    setA(3, 1, 2.489845061869568);
    setA(3, 2, -10.358996098473584);
    setA(4, 0, 2.8029986275628964);
    setA(4, 1, 0.5072464736228206);
    setA(4, 2, -0.3988312541770524);
    setA(4, 3, -0.04721187230404641);
    for (std::size_t r = 5; r <= 7; ++r) {
        setA(r, 0, -7.502846399306121);
        setA(r, 1, 2.561846144803919);
        setA(r, 2, -11.627539656261098);
        setA(r, 3, -0.18268767659942256);
        setA(r, 4, 0.030198172008377946);
    }
    setA(6, 5, 1.0);
    setA(7, 5, 1.0);
    setA(7, 6, 1.0);

    t.C.fill(0.0);
    auto setC = [&](std::size_t i, std::size_t j, double v) { t.C[i * 8 + j] = v; };
    setC(1, 0, -14.155112264123755);
    setC(2, 0, -17.97296035885952);
    setC(2, 1, -2.859693295451294);
    setC(3, 0, 147.12150275711716);
    setC(3, 1, -1.41221402718213);
    setC(3, 2, 71.68940251302358);
    setC(4, 0, 165.43517024871676);
    setC(4, 1, -0.4592823456491126);
    setC(4, 2, 42.90938336958603);
    setC(4, 3, -5.961986721573306);
    setC(5, 0, 24.854864614690072);
    setC(5, 1, -3.0009227002832186);
    setC(5, 2, 47.4931110020768);
    setC(5, 3, 5.5814197821558125);
    setC(5, 4, -0.6610691825249471);
    setC(6, 0, 30.91273214028599);
    setC(6, 1, -3.1208243349937974);
    setC(6, 2, 77.79954646070892);
    setC(6, 3, 34.28646028294783);
    setC(6, 4, -19.097331116725623);
    setC(6, 5, -28.087943162872662);
    setC(7, 0, 37.80277123390563);
    setC(7, 1, -3.2571969029072276);
    setC(7, 2, 112.26918849496327);
    setC(7, 3, 66.9347231244047);
    setC(7, 4, -40.06618937091002);
    setC(7, 5, -54.66780262877968);
    setC(7, 6, -9.48861652309627);

    t.dense_H = {
        25.948786856663858, -2.5579724845846235, 10.433815404888879, -2.3679251022685204,
        0.524948541321073, 1.1241088310450404, 0.4272876194431874, -0.17202221070155493,
        -9.91568850695171, -0.9689944594115154, 3.0438037242978453, -24.495224566215796,
        20.176138334709044, 15.98066361424651, -6.789040303419874, -6.710236069923372,
        11.419903575922262, 2.8879645146136994, 72.92137995996029, 80.12511834622643,
        -52.072871366152654, -59.78993625266729, -0.15582684282751913, 4.883087185713722,
    };

    // Exact lower-triangular inversion: Gamma = ((1/gamma) I - C)^(-1)
    std::array<double, 64> Gamma{};
    Gamma.fill(0.0);
    for (std::size_t j = 0; j < 8; ++j) {
        Gamma[j * 8 + j] = t.gamma;
        for (std::size_t i = j + 1; i < 8; ++i) {
            double s = 0.0;
            for (std::size_t k = j; k < i; ++k) {
                s += t.C[i * 8 + k] * Gamma[k * 8 + j];
            }
            Gamma[i * 8 + j] = t.gamma * s;
        }
    }
    for (std::size_t i = 0; i < 8; ++i) {
        double rs = 0.0;
        for (std::size_t j = 0; j <= i; ++j) rs += Gamma[i * 8 + j];
        t.gamma_rows[i] = rs;
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 8; ++c) {
            double s = 0.0;
            for (std::size_t k = c; k < 8; ++k) {
                s += t.dense_H[r * 8 + k] * Gamma[k * 8 + c];
            }
            t.dense_D[r * 8 + c] = s;
        }
    }
    return t;
}

void fft_radix2_inplace(
    std::complex<double> *data,
    std::size_t n,
    const std::complex<double> *twiddles,
    bool inverse) noexcept {
    // Bit-reversal permutation
    std::size_t j = 0;
    for (std::size_t i = 1; i < n; ++i) {
        std::size_t bit = n >> 1;
        while ((j & bit) != 0) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const std::size_t half = len >> 1;
        const std::size_t stride = n / len;
        for (std::size_t i = 0; i < n; i += len) {
            for (std::size_t k = 0; k < half; ++k) {
                std::complex<double> w = twiddles[k * stride];
                if (inverse) w = std::conj(w);
                const std::complex<double> u = data[i + k];
                const std::complex<double> v = data[i + k + half] * w;
                data[i + k] = u + v;
                data[i + k + half] = u - v;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (std::size_t i = 0; i < n; ++i) {
            data[i] *= inv_n;
        }
    }
}

[[nodiscard]] mosaic_status small_lu_factor(double *A, std::size_t *pivots, std::size_t m) noexcept {
    for (std::size_t i = 0; i < m; ++i) pivots[i] = i;
    for (std::size_t k = 0; k < m; ++k) {
        std::size_t p = k;
        double best = std::abs(A[k * m + k]);
        for (std::size_t i = k + 1; i < m; ++i) {
            const double v = std::abs(A[i * m + k]);
            if (v > best) {
                best = v;
                p = i;
            }
        }
        if (!(best > 0.0) || !std::isfinite(best)) return MOSAIC_NUMERICAL_FAILURE;
        pivots[k] = p;
        if (p != k) {
            for (std::size_t j = 0; j < m; ++j) {
                std::swap(A[k * m + j], A[p * m + j]);
            }
        }
        const double diag = A[k * m + k];
        for (std::size_t i = k + 1; i < m; ++i) {
            const double mult = A[i * m + k] / diag;
            A[i * m + k] = mult;
            if (mult != 0.0) {
                for (std::size_t j = k + 1; j < m; ++j) {
                    A[i * m + j] -= mult * A[k * m + j];
                }
            }
        }
    }
    return MOSAIC_OK;
}

void small_lu_solve(
    const double *LU, const std::size_t *pivots, std::size_t m, double *rhs_inout) noexcept {
    for (std::size_t k = 0; k < m; ++k) {
        const std::size_t p = pivots[k];
        if (p != k) std::swap(rhs_inout[k], rhs_inout[p]);
    }
    for (std::size_t i = 1; i < m; ++i) {
        double s = rhs_inout[i];
        for (std::size_t j = 0; j < i; ++j) s -= LU[i * m + j] * rhs_inout[j];
        rhs_inout[i] = s;
    }
    for (std::size_t i = m; i-- > 0;) {
        double s = rhs_inout[i];
        for (std::size_t j = i + 1; j < m; ++j) s -= LU[i * m + j] * rhs_inout[j];
        rhs_inout[i] = s / LU[i * m + i];
    }
}

}  // namespace

const Rodas5pTableau &frozen_rodas5p_tableau() noexcept {
    static const Rodas5pTableau kTableau = build_frozen_rodas5p_tableau();
    return kTableau;
}

mosaic_status validate_strictly_lower_triangular_tableau(
    const double *A_row_major,
    const double *C_row_major,
    std::size_t stages) noexcept {
    if (A_row_major == nullptr || C_row_major == nullptr || stages == 0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0; i < stages; ++i) {
        for (std::size_t j = 0; j < stages; ++j) {
            const double aij = A_row_major[i * stages + j];
            const double cij = C_row_major[i * stages + j];
            if (!std::isfinite(aij) || !std::isfinite(cij)) {
                return MOSAIC_INVALID_ARGUMENT;
            }
            if (j >= i && (aij != 0.0 || cij != 0.0)) {
                return MOSAIC_INVALID_ARGUMENT;
            }
        }
    }
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::set_tableau_checked(const Rodas5pTableau &tableau) noexcept {
    if (!std::isfinite(tableau.gamma) || tableau.gamma <= 0.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const mosaic_status st = validate_strictly_lower_triangular_tableau(
        tableau.A.data(), tableau.C.data(), 8);
    if (st != MOSAIC_OK) return st;
    tableau_ = tableau;
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::configure(
    Rodas5pBackend backend,
    const mosaic_system_vtable_v2 &system,
    void *ctx,
    mosaic_derivative_policy derivative_policy,
    const double *y0,
    double t0,
    double t_final,
    const AdaptiveStepConfig &config,
    const double *atol_vector,
    const SparseCscPatternSpec *sparse_spec,
    const SeparableFftSpec *fft_spec,
    const CausalMfSpec *causal_spec) {
    initialized_ = false;
    if (system.abi_version != MOSAIC_ODE_ABI_VERSION || system.dimension == 0 ||
        system.rhs == nullptr || y0 == nullptr || !std::isfinite(t0) || !std::isfinite(t_final) ||
        !(t_final > t0) || !all_finite(y0, system.dimension)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (system.system_scope != MOSAIC_SYSTEM_ODE_IDENTITY_MASS) {
        return MOSAIC_UNSUPPORTED_CAPABILITY;
    }
    // Zero-callback derivative permission gate BEFORE any allocation or user callback (N02-A4).
    if (derivative_policy == MOSAIC_DERIV_FORBIDDEN) {
        return MOSAIC_PERMISSION_DENIED;
    }
    if (derivative_policy == MOSAIC_DERIV_PROVIDED_ONLY) {
        if (!system.is_autonomous && system.time_derivative == nullptr) {
            return MOSAIC_PERMISSION_DENIED;
        }
        if (backend == Rodas5pBackend::Dense && system.jacobian_dense == nullptr) {
            return MOSAIC_PERMISSION_DENIED;
        }
        if (backend == Rodas5pBackend::Banded && system.jacobian_banded == nullptr &&
            system.jacobian_dense == nullptr) {
            return MOSAIC_PERMISSION_DENIED;
        }
        if (backend == Rodas5pBackend::SparseSym &&
            (sparse_spec == nullptr || sparse_spec->fill_values == nullptr)) {
            return MOSAIC_PERMISSION_DENIED;
        }
        if (backend == Rodas5pBackend::CausalMf && system.jvp == nullptr &&
            system.jacobian_dense == nullptr) {
            return MOSAIC_PERMISSION_DENIED;
        }
        if (backend == Rodas5pBackend::SeparableFft && fft_spec != nullptr &&
            fft_spec->verified_mode && system.jvp == nullptr && system.jacobian_dense == nullptr) {
            return MOSAIC_PERMISSION_DENIED;
        }
    }

    tableau_ = frozen_rodas5p_tableau();
    if (validate_strictly_lower_triangular_tableau(tableau_.A.data(), tableau_.C.data(), 8) !=
        MOSAIC_OK) {
        return MOSAIC_INTERNAL_ERROR;
    }

    backend_ = backend;
    active_backend_ = backend;
    system_ = system;
    ctx_ = ctx;
    deriv_policy_ = derivative_policy;
    config_ = config;
    dim_ = system.dimension;
    lower_bw_ = system.lower_bandwidth;
    upper_bw_ = system.upper_bandwidth;

    if (atol_vector != nullptr) {
        atol_vec_.assign(atol_vector, atol_vector + dim_);
    } else {
        atol_vec_.assign(dim_, config_.atol);
    }
    y_.assign(y0, y0 + dim_);
    y_step_base_.assign(y0, y0 + dim_);
    y_new_.assign(dim_, 0.0);
    f0_.assign(dim_, 0.0);
    ft_.assign(dim_, 0.0);
    stage_state_.assign(dim_, 0.0);
    stage_rhs_.assign(dim_, 0.0);
    u_stages_.assign(8 * dim_, 0.0);
    fd_y_buf_.assign(dim_, 0.0);
    fd_f_buf_.assign(dim_, 0.0);
    pivots_.assign(dim_, 0);

    // Pre-allocate backend-specific workspaces (plus protected fallback if enabled).
    const bool need_dense =
        backend == Rodas5pBackend::Dense || backend == Rodas5pBackend::SparseSym ||
        (backend == Rodas5pBackend::CausalMf &&
         (causal_spec == nullptr || causal_spec->allow_protected_fallback) &&
         !system.has_banded_structure) ||
        (backend == Rodas5pBackend::SeparableFft && fft_spec != nullptr &&
         fft_spec->allow_protected_fallback && !system.has_banded_structure);
    if (need_dense) {
        jac_dense_.assign(dim_ * dim_, 0.0);
        lu_dense_.assign(dim_ * dim_, 0.0);
        row_end_.assign(dim_, dim_);
        l_start_.assign(dim_, dim_);
    }

    const bool need_banded =
        backend == Rodas5pBackend::Banded ||
        (system.has_banded_structure &&
         ((backend == Rodas5pBackend::CausalMf &&
           (causal_spec == nullptr || causal_spec->allow_protected_fallback)) ||
          (backend == Rodas5pBackend::SeparableFft && fft_spec != nullptr &&
           fft_spec->allow_protected_fallback)));
    if (need_banded) {
        if (!system.has_banded_structure && backend == Rodas5pBackend::Banded) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        jac_band_.assign(dim_ * (lower_bw_ + upper_bw_ + 1), 0.0);
        lu_band_.assign(dim_ * (2 * lower_bw_ + upper_bw_ + 1), 0.0);
    }

    if (backend == Rodas5pBackend::SparseSym) {
        if (sparse_spec == nullptr || sparse_spec->col_ptr == nullptr ||
            sparse_spec->row_idx == nullptr || sparse_spec->fill_values == nullptr) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        if (sparse_spec->col_ptr[0] != 0 || sparse_spec->col_ptr[dim_] != sparse_spec->nnz) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        for (std::size_t col = 0; col < dim_; ++col) {
            const std::size_t start = sparse_spec->col_ptr[col];
            const std::size_t end = sparse_spec->col_ptr[col + 1];
            if (start > end) return MOSAIC_INVALID_ARGUMENT;
            for (std::size_t p = start; p < end; ++p) {
                if (sparse_spec->row_idx[p] >= dim_) return MOSAIC_INVALID_ARGUMENT;
                if (p > start && sparse_spec->row_idx[p] <= sparse_spec->row_idx[p - 1]) {
                    return MOSAIC_INVALID_ARGUMENT;
                }
            }
        }
        csc_col_ptr_.assign(sparse_spec->col_ptr, sparse_spec->col_ptr + dim_ + 1);
        csc_row_idx_.assign(sparse_spec->row_idx, sparse_spec->row_idx + sparse_spec->nnz);
        csc_values_.assign(sparse_spec->nnz, 0.0);
        sparse_fill_ = sparse_spec->fill_values;

        // Symbolic envelope reuse computed once during configure().
        sym_row_start_.assign(dim_, dim_);
        sym_row_end_.assign(dim_, 0);
        for (std::size_t i = 0; i < dim_; ++i) {
            sym_row_start_[i] = i;
            sym_row_end_[i] = i + 1;
        }
        for (std::size_t col = 0; col < dim_; ++col) {
            for (std::size_t p = csc_col_ptr_[col]; p < csc_col_ptr_[col + 1]; ++p) {
                const std::size_t r = csc_row_idx_[p];
                sym_row_start_[r] = std::min(sym_row_start_[r], col);
                sym_row_end_[r] = std::max(sym_row_end_[r], col + 1);
            }
        }
    }

    if (backend == Rodas5pBackend::SeparableFft) {
        if (fft_spec == nullptr || !is_power_of_two(fft_spec->nx) ||
            !is_power_of_two(fft_spec->ny) || fft_spec->nx * fft_spec->ny != dim_ ||
            !std::isfinite(fft_spec->lx) || fft_spec->lx <= 0.0 ||
            !std::isfinite(fft_spec->ly) || fft_spec->ly <= 0.0 ||
            !std::isfinite(fft_spec->diffusivity) || fft_spec->diffusivity < 0.0 ||
            !std::isfinite(fft_spec->linear_rate)) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        fft_spec_ = *fft_spec;
        fft_eigvals_.assign(dim_, 0.0);
        fft_buf_.assign(dim_, std::complex<double>{0.0, 0.0});
        fft_line_.assign(std::max(fft_spec_.nx, fft_spec_.ny), std::complex<double>{0.0, 0.0});
        twiddle_x_.resize(fft_spec_.nx);
        for (std::size_t k = 0; k < fft_spec_.nx; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(fft_spec_.nx);
            twiddle_x_[k] = {std::cos(ang), std::sin(ang)};
        }
        twiddle_y_.resize(fft_spec_.ny);
        for (std::size_t k = 0; k < fft_spec_.ny; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(fft_spec_.ny);
            twiddle_y_[k] = {std::cos(ang), std::sin(ang)};
        }
        const double dx = fft_spec_.lx / static_cast<double>(fft_spec_.nx);
        const double dy = fft_spec_.ly / static_cast<double>(fft_spec_.ny);
        const double sx = -4.0 * fft_spec_.diffusivity / (dx * dx);
        const double sy = fft_spec_.ny > 1 ? (-4.0 * fft_spec_.diffusivity / (dy * dy)) : 0.0;
        for (std::size_t iy = 0; iy < fft_spec_.ny; ++iy) {
            const double sy_k =
                fft_spec_.ny > 1
                    ? std::sin(kPi * static_cast<double>(iy) / static_cast<double>(fft_spec_.ny))
                    : 0.0;
            for (std::size_t ix = 0; ix < fft_spec_.nx; ++ix) {
                const double sx_k =
                    std::sin(kPi * static_cast<double>(ix) / static_cast<double>(fft_spec_.nx));
                fft_eigvals_[iy * fft_spec_.nx + ix] =
                    sx * sx_k * sx_k + sy * sy_k * sy_k + fft_spec_.linear_rate;
            }
        }
        fft_x_.assign(dim_, 0.0);
        fft_r_.assign(dim_, 0.0);
        fft_jv_.assign(dim_, 0.0);
        fft_corr_.assign(dim_, 0.0);
    }

    if (backend == Rodas5pBackend::CausalMf) {
        causal_spec_ = causal_spec != nullptr ? *causal_spec : CausalMfSpec{};
        if (causal_spec_.initial_basis_dim == 0 || causal_spec_.max_basis_dim == 0) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        const std::size_t mmax = std::min(causal_spec_.max_basis_dim, dim_);
        causal_spec_.max_basis_dim = mmax;
        causal_spec_.initial_basis_dim = std::min(causal_spec_.initial_basis_dim, mmax);
        Q_basis_.assign(mmax * dim_, 0.0);
        JQ_basis_.assign(mmax * dim_, 0.0);
        B_proj_.assign(mmax * mmax, 0.0);
        Wm_lu_.assign(mmax * mmax, 0.0);
        Wm_pivots_.assign(mmax, 0);
        z_stages_.assign(8 * mmax, 0.0);
        q_rhs_.assign(mmax, 0.0);
        q_f0_.assign(mmax, 0.0);
        q_ft_.assign(mmax, 0.0);
        mf_tmp_.assign(dim_, 0.0);
    }

    t_ = t0;
    t_final_ = t_final;
    last_t0_ = t0;
    last_t1_ = t0;
    last_h_ = 0.0;
    const double span = t_final_ - t_;
    double h0 = config_.initial_step > 0.0 ? config_.initial_step : std::min(1.0e-3, 0.05 * span);
    proposed_h_ = std::min(std::min(h0, config_.max_step), span);
    h_acc_ = 0.0;
    err_acc_ = 1.0;
    has_acc_history_ = false;
    prev_rejected_ = false;
    rejected_streak_ = 0u;
    base_deriv_valid_ = false;
    attempts_ = 0;
    last_backward_error_ = 0.0;
    last_causal_leakage_ = 0.0;
    last_jac_inf_norm_ = 0.0;
    has_jac_inf_norm_ = false;
    mosaic_work_counters_reset(&counters_);
    schedule_.clear();
    epochs_ = {};
    next_schedule_idx_ = 1;
    has_last_step_ = false;
    completed_ = false;
    stopped_ = false;
    stop_status_ = MOSAIC_OK;
    initialized_ = true;
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::configure_schedule(
    Rodas5pBackend backend,
    const mosaic_system_vtable_v2 &system,
    void *ctx,
    mosaic_derivative_policy derivative_policy,
    const double *y0,
    const double *schedule,
    std::size_t schedule_len,
    const AdaptiveStepConfig &config,
    const double *atol_vector,
    SessionEpochs epochs,
    const SparseCscPatternSpec *sparse_spec,
    const SeparableFftSpec *fft_spec,
    const CausalMfSpec *causal_spec) {
    initialized_ = false;
    if (schedule == nullptr || schedule_len < 2) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0; i < schedule_len; ++i) {
        if (!std::isfinite(schedule[i])) {
            return MOSAIC_INVALID_ARGUMENT;
        }
        if (i > 0 && !(schedule[i] > schedule[i - 1])) {
            return MOSAIC_INVALID_ARGUMENT;
        }
    }
    const mosaic_status st = configure(
        backend, system, ctx, derivative_policy, y0,
        schedule[0], schedule[schedule_len - 1], config,
        atol_vector, sparse_spec, fft_spec, causal_spec);
    if (st != MOSAIC_OK) return st;
    schedule_.assign(schedule, schedule + schedule_len);
    epochs_ = epochs;
    next_schedule_idx_ = 1;
    completed_ = false;
    stopped_ = false;
    stop_status_ = MOSAIC_OK;
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::eval_base_derivatives(
    double t, const double *y, GuardedSystemInvoker &invoker) noexcept {
    mosaic_status st = invoker.eval_rhs(t, y, f0_.data());
    if (st != MOSAIC_OK) return st;
    if (!all_finite(f0_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;

    if (!system_.is_autonomous) {
        if (system_.time_derivative != nullptr) {
            st = invoker.eval_time_derivative(t, y, ft_.data());
            if (st != MOSAIC_OK) return st;
        } else if (deriv_policy_ == MOSAIC_DERIV_ALLOW_FD) {
            const double dt = 1.4901161193847656e-8 * std::max(1.0, std::abs(t));
            st = invoker.eval_rhs(t + dt, y, fd_f_buf_.data());
            counters_.fd_rhs_evals += 1;
            if (st != MOSAIC_OK) return st;
            for (std::size_t i = 0; i < dim_; ++i) {
                ft_[i] = (fd_f_buf_[i] - f0_[i]) / dt;
            }
        } else {
            return MOSAIC_PERMISSION_DENIED;
        }
        if (!all_finite(ft_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;
    }

    if (active_backend_ == Rodas5pBackend::Dense) {
        if (system_.jacobian_dense != nullptr) {
            st = invoker.eval_jacobian_dense(t, y, jac_dense_.data());
        } else if (deriv_policy_ == MOSAIC_DERIV_ALLOW_FD) {
            st = invoker.eval_fd_jacobian_dense(
                t, y, f0_.data(), fd_y_buf_.data(), fd_f_buf_.data(), jac_dense_.data());
        } else {
            return MOSAIC_PERMISSION_DENIED;
        }
        if (st != MOSAIC_OK) return st;
        if (!all_finite(jac_dense_.data(), dim_ * dim_)) return MOSAIC_NUMERICAL_FAILURE;
    } else if (active_backend_ == Rodas5pBackend::Banded) {
        std::fill(jac_band_.begin(), jac_band_.end(), 0.0);
        if (system_.jacobian_banded != nullptr) {
            st = invoker.eval_jacobian_banded(t, y, jac_band_.data());
            if (st != MOSAIC_OK) return st;
        } else if (system_.jacobian_dense != nullptr) {
            if (jac_dense_.size() != dim_ * dim_) return MOSAIC_INTERNAL_ERROR;
            st = invoker.eval_jacobian_dense(t, y, jac_dense_.data());
            if (st != MOSAIC_OK) return st;
            const std::size_t jw = lower_bw_ + upper_bw_ + 1;
            for (std::size_t i = 0; i < dim_; ++i) {
                const std::size_t j_lo = (i > lower_bw_) ? (i - lower_bw_) : 0;
                const std::size_t j_hi = std::min(dim_ - 1, i + upper_bw_);
                for (std::size_t j = j_lo; j <= j_hi; ++j) {
                    jac_band_[i * jw + (j + lower_bw_ - i)] = jac_dense_[i * dim_ + j];
                }
            }
        } else {
            return MOSAIC_PERMISSION_DENIED;
        }
        if (!all_finite(jac_band_.data(), jac_band_.size())) return MOSAIC_NUMERICAL_FAILURE;
    } else if (active_backend_ == Rodas5pBackend::SparseSym) {
        std::fill(csc_values_.begin(), csc_values_.end(), 0.0);
        st = sparse_fill_(ctx_, t, y, dim_, csc_values_.size(), csc_values_.data());
        if (st != MOSAIC_OK) return st;
        if (!all_finite(csc_values_.data(), csc_values_.size())) return MOSAIC_NUMERICAL_FAILURE;
    }
    base_deriv_valid_ = true;
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::factor_dense_lu(double inv_h_gamma) noexcept {
    for (std::size_t i = 0; i < dim_; ++i) {
        std::size_t last_nz = i + 1;
        for (std::size_t j = 0; j < dim_; ++j) {
            const double v = (i == j ? inv_h_gamma : 0.0) - jac_dense_[i * dim_ + j];
            lu_dense_[i * dim_ + j] = v;
            if (v != 0.0 && j + 1 > last_nz) last_nz = j + 1;
        }
        row_end_[i] = last_nz;
        l_start_[i] = dim_;
        pivots_[i] = i;
    }
    for (std::size_t k = 0; k < dim_; ++k) {
        std::size_t p = k;
        double best = std::abs(lu_dense_[k * dim_ + k]);
        for (std::size_t i = k + 1; i < dim_; ++i) {
            const double v = std::abs(lu_dense_[i * dim_ + k]);
            if (v > best) {
                best = v;
                p = i;
            }
        }
        if (!(best > 0.0) || !std::isfinite(best)) return MOSAIC_NUMERICAL_FAILURE;
        pivots_[k] = p;
        if (p != k) {
            const std::size_t swap_end = std::max(row_end_[k], row_end_[p]);
            for (std::size_t j = 0; j < swap_end; ++j) {
                std::swap(lu_dense_[k * dim_ + j], lu_dense_[p * dim_ + j]);
            }
            std::swap(row_end_[k], row_end_[p]);
            std::swap(l_start_[k], l_start_[p]);
        }
        const double diag = lu_dense_[k * dim_ + k];
        const std::size_t k_end = row_end_[k];
        for (std::size_t i = k + 1; i < dim_; ++i) {
            const double aik = lu_dense_[i * dim_ + k];
            if (aik == 0.0) continue;
            const double mult = aik / diag;
            lu_dense_[i * dim_ + k] = mult;
            if (k < l_start_[i]) l_start_[i] = k;
            if (k_end > row_end_[i]) row_end_[i] = k_end;
            for (std::size_t j = k + 1; j < k_end; ++j) {
                lu_dense_[i * dim_ + j] -= mult * lu_dense_[k * dim_ + j];
            }
        }
    }
    return MOSAIC_OK;
}

void Rodas5pWorkspace::solve_dense_lu(double *rhs_inout) noexcept {
    for (std::size_t k = 0; k < dim_; ++k) {
        const std::size_t p = pivots_[k];
        if (p != k) std::swap(rhs_inout[k], rhs_inout[p]);
    }
    for (std::size_t i = 1; i < dim_; ++i) {
        double s = rhs_inout[i];
        const std::size_t start = l_start_[i];
        for (std::size_t j = start; j < i; ++j) {
            s -= lu_dense_[i * dim_ + j] * rhs_inout[j];
        }
        rhs_inout[i] = s;
    }
    for (std::size_t i = dim_; i-- > 0;) {
        double s = rhs_inout[i];
        const std::size_t end = row_end_[i];
        for (std::size_t j = i + 1; j < end; ++j) {
            s -= lu_dense_[i * dim_ + j] * rhs_inout[j];
        }
        rhs_inout[i] = s / lu_dense_[i * dim_ + i];
    }
}

mosaic_status Rodas5pWorkspace::factor_banded_lu(double inv_h_gamma) noexcept {
    const std::size_t l = lower_bw_;
    const std::size_t u = upper_bw_;
    const std::size_t jw = l + u + 1;
    const std::size_t width = 2 * l + u + 1;
    std::fill(lu_band_.begin(), lu_band_.end(), 0.0);
    for (std::size_t i = 0; i < dim_; ++i) {
        for (std::size_t d = 0; d < jw; ++d) {
            lu_band_[i * width + d] = -jac_band_[i * jw + d];
        }
        lu_band_[i * width + l] += inv_h_gamma;
        pivots_[i] = i;
    }
    auto at = [&](std::size_t r, std::size_t c) -> double & {
        return lu_band_[r * width + (c + l - r)];
    };
    for (std::size_t k = 0; k < dim_; ++k) {
        const std::size_t last_row = std::min(dim_ - 1, k + l);
        std::size_t p = k;
        double best = std::abs(at(k, k));
        for (std::size_t i = k + 1; i <= last_row; ++i) {
            const double v = std::abs(at(i, k));
            if (v > best) {
                best = v;
                p = i;
            }
        }
        if (!(best > 0.0) || !std::isfinite(best)) return MOSAIC_NUMERICAL_FAILURE;
        pivots_[k] = p;
        const std::size_t last_col = std::min(dim_ - 1, k + u + l);
        if (p != k) {
            for (std::size_t j = k; j <= last_col; ++j) {
                std::swap(at(k, j), at(p, j));
            }
        }
        const double diag = at(k, k);
        for (std::size_t i = k + 1; i <= last_row; ++i) {
            const double mult = at(i, k) / diag;
            at(i, k) = mult;
            if (mult != 0.0) {
                for (std::size_t j = k + 1; j <= last_col; ++j) {
                    at(i, j) -= mult * at(k, j);
                }
            }
        }
    }
    return MOSAIC_OK;
}

void Rodas5pWorkspace::solve_banded_lu(double *rhs_inout) noexcept {
    const std::size_t l = lower_bw_;
    const std::size_t u = upper_bw_;
    const std::size_t width = 2 * l + u + 1;
    auto at = [&](std::size_t r, std::size_t c) -> double {
        return lu_band_[r * width + (c + l - r)];
    };
    for (std::size_t k = 0; k < dim_; ++k) {
        const std::size_t p = pivots_[k];
        if (p != k) std::swap(rhs_inout[k], rhs_inout[p]);
        const std::size_t last_row = std::min(dim_ - 1, k + l);
        const double xk = rhs_inout[k];
        for (std::size_t i = k + 1; i <= last_row; ++i) {
            rhs_inout[i] -= at(i, k) * xk;
        }
    }
    for (std::size_t i = dim_; i-- > 0;) {
        const std::size_t last_col = std::min(dim_ - 1, i + u + l);
        double s = rhs_inout[i];
        for (std::size_t j = i + 1; j <= last_col; ++j) {
            s -= at(i, j) * rhs_inout[j];
        }
        rhs_inout[i] = s / at(i, i);
    }
}

mosaic_status Rodas5pWorkspace::factor_sparse_sym(double inv_h_gamma) noexcept {
    // Zero-alloc numeric scatter using pre-validated CSC symbolic pattern + envelope LU reuse.
    std::fill(lu_dense_.begin(), lu_dense_.end(), 0.0);
    for (std::size_t i = 0; i < dim_; ++i) {
        lu_dense_[i * dim_ + i] = inv_h_gamma;
        row_end_[i] = sym_row_end_[i];
        l_start_[i] = dim_;
        pivots_[i] = i;
    }
    for (std::size_t col = 0; col < dim_; ++col) {
        for (std::size_t p = csc_col_ptr_[col]; p < csc_col_ptr_[col + 1]; ++p) {
            const std::size_t r = csc_row_idx_[p];
            lu_dense_[r * dim_ + col] -= csc_values_[p];
        }
    }
    for (std::size_t k = 0; k < dim_; ++k) {
        std::size_t p = k;
        double best = std::abs(lu_dense_[k * dim_ + k]);
        for (std::size_t i = k + 1; i < dim_; ++i) {
            const double v = std::abs(lu_dense_[i * dim_ + k]);
            if (v > best) {
                best = v;
                p = i;
            }
        }
        if (!(best > 0.0) || !std::isfinite(best)) return MOSAIC_NUMERICAL_FAILURE;
        pivots_[k] = p;
        if (p != k) {
            const std::size_t swap_end = std::max(row_end_[k], row_end_[p]);
            for (std::size_t j = 0; j < swap_end; ++j) {
                std::swap(lu_dense_[k * dim_ + j], lu_dense_[p * dim_ + j]);
            }
            std::swap(row_end_[k], row_end_[p]);
            std::swap(l_start_[k], l_start_[p]);
        }
        const double diag = lu_dense_[k * dim_ + k];
        const std::size_t k_end = row_end_[k];
        for (std::size_t i = k + 1; i < dim_; ++i) {
            const double aik = lu_dense_[i * dim_ + k];
            if (aik == 0.0) continue;
            const double mult = aik / diag;
            lu_dense_[i * dim_ + k] = mult;
            if (k < l_start_[i]) l_start_[i] = k;
            if (k_end > row_end_[i]) row_end_[i] = k_end;
            for (std::size_t j = k + 1; j < k_end; ++j) {
                lu_dense_[i * dim_ + j] -= mult * lu_dense_[k * dim_ + j];
            }
        }
    }
    return MOSAIC_OK;
}

void Rodas5pWorkspace::solve_sparse_sym(double *rhs_inout) noexcept {
    solve_dense_lu(rhs_inout);
}

mosaic_status Rodas5pWorkspace::apply_separable_fft_solve(
    double z, const double *b, double *x) noexcept {
    if (!std::isfinite(z) || z <= 0.0) return MOSAIC_NUMERICAL_FAILURE;
    for (std::size_t i = 0; i < dim_; ++i) {
        if (std::abs(z - fft_eigvals_[i]) <= 1.0e-15 * std::max(1.0, std::abs(z))) {
            return MOSAIC_NUMERICAL_FAILURE;
        }
        fft_buf_[i] = {b[i], 0.0};
    }

    const std::size_t nx = fft_spec_.nx;
    const std::size_t ny = fft_spec_.ny;
    // Forward 2D/1D FFT
    for (std::size_t iy = 0; iy < ny; ++iy) {
        fft_radix2_inplace(fft_buf_.data() + iy * nx, nx, twiddle_x_.data(), false);
    }
    if (ny > 1) {
        for (std::size_t ix = 0; ix < nx; ++ix) {
            for (std::size_t iy = 0; iy < ny; ++iy) fft_line_[iy] = fft_buf_[iy * nx + ix];
            fft_radix2_inplace(fft_line_.data(), ny, twiddle_y_.data(), false);
            for (std::size_t iy = 0; iy < ny; ++iy) fft_buf_[iy * nx + ix] = fft_line_[iy];
        }
    }
    // Spectral diagonal division by (z - lambda_k)
    for (std::size_t i = 0; i < dim_; ++i) {
        fft_buf_[i] /= (z - fft_eigvals_[i]);
    }
    // Inverse 2D/1D FFT
    if (ny > 1) {
        for (std::size_t ix = 0; ix < nx; ++ix) {
            for (std::size_t iy = 0; iy < ny; ++iy) fft_line_[iy] = fft_buf_[iy * nx + ix];
            fft_radix2_inplace(fft_line_.data(), ny, twiddle_y_.data(), true);
            for (std::size_t iy = 0; iy < ny; ++iy) fft_buf_[iy * nx + ix] = fft_line_[iy];
        }
    }
    for (std::size_t iy = 0; iy < ny; ++iy) {
        fft_radix2_inplace(fft_buf_.data() + iy * nx, nx, twiddle_x_.data(), true);
    }
    for (std::size_t i = 0; i < dim_; ++i) {
        x[i] = fft_buf_[i].real();
    }
    return all_finite(x, dim_) ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status Rodas5pWorkspace::eval_actual_jvp(
    double t, const double *v, double *out, GuardedSystemInvoker &invoker) noexcept {
    if (system_.jvp != nullptr) {
        return invoker.eval_jvp(t, y_.data(), v, out);
    }
    if (system_.jacobian_dense != nullptr && jac_dense_.size() == dim_ * dim_) {
        for (std::size_t i = 0; i < dim_; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < dim_; ++j) s += jac_dense_[i * dim_ + j] * v[j];
            out[i] = s;
        }
        return MOSAIC_OK;
    }
    if (deriv_policy_ == MOSAIC_DERIV_ALLOW_FD) {
        double vnorm_sq = 0.0;
        for (std::size_t i = 0; i < dim_; ++i) vnorm_sq += v[i] * v[i];
        const double vnorm = std::sqrt(vnorm_sq);
        if (vnorm == 0.0) {
            std::fill(out, out + dim_, 0.0);
            return MOSAIC_OK;
        }
        const double eps = 1.4901161193847656e-8 / vnorm;
        for (std::size_t i = 0; i < dim_; ++i) fd_y_buf_[i] = y_[i] + eps * v[i];
        const mosaic_status st = invoker.eval_rhs(t, fd_y_buf_.data(), fd_f_buf_.data());
        counters_.fd_rhs_evals += 1;
        if (st != MOSAIC_OK) return st;
        for (std::size_t i = 0; i < dim_; ++i) out[i] = (fd_f_buf_[i] - f0_[i]) / eps;
        return MOSAIC_OK;
    }
    return MOSAIC_PERMISSION_DENIED;
}

mosaic_status Rodas5pWorkspace::factor_backend(
    double t, double h, GuardedSystemInvoker &invoker) noexcept {
    const double inv_h_gamma = 1.0 / (h * tableau_.gamma);
    if (!std::isfinite(inv_h_gamma)) return MOSAIC_NUMERICAL_FAILURE;
    if (active_backend_ == Rodas5pBackend::Dense) {
        return factor_dense_lu(inv_h_gamma);
    }
    if (active_backend_ == Rodas5pBackend::Banded) {
        return factor_banded_lu(inv_h_gamma);
    }
    if (active_backend_ == Rodas5pBackend::SparseSym) {
        return factor_sparse_sym(inv_h_gamma);
    }
    if (active_backend_ == Rodas5pBackend::SeparableFft) {
        // Coercivity / non-singularity check of (z - eigval_k)
        for (std::size_t i = 0; i < dim_; ++i) {
            if (std::abs(inv_h_gamma - fft_eigvals_[i]) <=
                1.0e-15 * std::max(1.0, std::abs(inv_h_gamma))) {
                return MOSAIC_NUMERICAL_FAILURE;
            }
        }
        // If verified_mode needs dense J when no JVP provided, evaluate once.
        if (fft_spec_.verified_mode && system_.jvp == nullptr &&
            system_.jacobian_dense != nullptr && jac_dense_.size() == dim_ * dim_) {
            return invoker.eval_jacobian_dense(t, y_.data(), jac_dense_.data());
        }
        return MOSAIC_OK;
    }
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::solve_backend(
    double t, double h, double *rhs_inout, GuardedSystemInvoker &invoker) noexcept {
    if (active_backend_ == Rodas5pBackend::Dense) {
        solve_dense_lu(rhs_inout);
        return MOSAIC_OK;
    }
    if (active_backend_ == Rodas5pBackend::Banded) {
        solve_banded_lu(rhs_inout);
        return MOSAIC_OK;
    }
    if (active_backend_ == Rodas5pBackend::SparseSym) {
        solve_sparse_sym(rhs_inout);
        return MOSAIC_OK;
    }
    if (active_backend_ == Rodas5pBackend::SeparableFft) {
        const double z = 1.0 / (h * tableau_.gamma);
        mosaic_status st = apply_separable_fft_solve(z, rhs_inout, fft_x_.data());
        if (st != MOSAIC_OK) return st;

        if (fft_spec_.verified_mode) {
            double b_inf = 0.0;
            for (std::size_t i = 0; i < dim_; ++i) b_inf = std::max(b_inf, std::abs(rhs_inout[i]));
            double bwd = 0.0;
            bool ok = false;
            for (std::size_t corr = 0; corr <= fft_spec_.max_corrections; ++corr) {
                st = eval_actual_jvp(t, fft_x_.data(), fft_jv_.data(), invoker);
                if (st != MOSAIC_OK) return st;
                double r_inf = 0.0;
                double x_inf = 0.0;
                double jv_inf = 0.0;
                for (std::size_t i = 0; i < dim_; ++i) {
                    const double ri = rhs_inout[i] - (z * fft_x_[i] - fft_jv_[i]);
                    fft_r_[i] = ri;
                    r_inf = std::max(r_inf, std::abs(ri));
                    x_inf = std::max(x_inf, std::abs(fft_x_[i]));
                    jv_inf = std::max(jv_inf, std::abs(fft_jv_[i]));
                }
                const double denom = z * x_inf + jv_inf + b_inf + 1.0e-300;
                bwd = r_inf / denom;
                last_backward_error_ = bwd;
                if (std::isfinite(bwd) && bwd <= fft_spec_.backward_tol) {
                    ok = true;
                    break;
                }
                if (corr < fft_spec_.max_corrections) {
                    st = apply_separable_fft_solve(z, fft_r_.data(), fft_corr_.data());
                    if (st != MOSAIC_OK) return st;
                    for (std::size_t i = 0; i < dim_; ++i) fft_x_[i] += fft_corr_[i];
                }
            }
            if (!ok) {
                return MOSAIC_UNSUPPORTED_CAPABILITY;
            }
        }
        std::memcpy(rhs_inout, fft_x_.data(), dim_ * sizeof(double));
        return MOSAIC_OK;
    }
    return MOSAIC_INTERNAL_ERROR;
}

mosaic_status Rodas5pWorkspace::run_causal_mf_attempt(
    double t, double h, GuardedSystemInvoker &invoker, double *out_wrms) noexcept {
    // Proposition C1: shared orthonormal basis Q (Q^T Q = I_m) via double-reorthogonalized Arnoldi,
    // B = Q^T (J_0 Q), W_m = (1/(h*gamma)) I_m - B, 1 factorization + 8 causal triangular stage solves,
    // followed by exact full-space stage-7 residual leakage audit (using J_0 u_7 = (J_0 Q) z_7).
    const double inv_h_gamma = 1.0 / (h * tableau_.gamma);
    if (!std::isfinite(inv_h_gamma)) return MOSAIC_NUMERICAL_FAILURE;

    // Seed Arnoldi with f0_
    double f0_norm_sq = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) f0_norm_sq += f0_[i] * f0_[i];
    const double f0_norm = std::sqrt(f0_norm_sq);

    std::size_t target_m = causal_spec_.initial_basis_dim;
    std::size_t built_m = 0;

    auto ensure_basis = [&](std::size_t m_want) noexcept -> mosaic_status {
        while (built_m < m_want) {
            double *q_new = Q_basis_.data() + built_m * dim_;
            if (built_m == 0) {
                if (f0_norm > 0.0) {
                    for (std::size_t k = 0; k < dim_; ++k) q_new[k] = f0_[k] / f0_norm;
                } else {
                    std::fill(q_new, q_new + dim_, 0.0);
                    q_new[0] = 1.0;
                }
            } else if (built_m == 1 && !system_.is_autonomous) {
                std::memcpy(q_new, ft_.data(), dim_ * sizeof(double));
                for (int pass = 0; pass < 2; ++pass) {
                    const double *q0 = Q_basis_.data();
                    double dot = 0.0;
                    for (std::size_t k = 0; k < dim_; ++k) dot += q0[k] * q_new[k];
                    for (std::size_t k = 0; k < dim_; ++k) q_new[k] -= dot * q0[k];
                }
                double n2 = 0.0;
                for (std::size_t k = 0; k < dim_; ++k) n2 += q_new[k] * q_new[k];
                if (n2 > 1.0e-28) {
                    const double inv = 1.0 / std::sqrt(n2);
                    for (std::size_t k = 0; k < dim_; ++k) q_new[k] *= inv;
                } else {
                    // Use previous JQ column instead
                    std::memcpy(q_new, JQ_basis_.data(), dim_ * sizeof(double));
                }
            } else {
                std::memcpy(q_new, JQ_basis_.data() + (built_m - 1) * dim_, dim_ * sizeof(double));
            }
            // Double-reorthogonalized MGS against existing columns 0..built_m-1
            if (built_m > 0) {
                for (int pass = 0; pass < 2; ++pass) {
                    for (std::size_t i = 0; i < built_m; ++i) {
                        const double *qi = Q_basis_.data() + i * dim_;
                        double dot = 0.0;
                        for (std::size_t k = 0; k < dim_; ++k) dot += qi[k] * q_new[k];
                        for (std::size_t k = 0; k < dim_; ++k) q_new[k] -= dot * qi[k];
                    }
                }
                double n2 = 0.0;
                for (std::size_t k = 0; k < dim_; ++k) n2 += q_new[k] * q_new[k];
                if (n2 <= 1.0e-28) {
                    // Invariant Krylov subspace reached; stop expanding!
                    return MOSAIC_OK;
                }
                const double inv = 1.0 / std::sqrt(n2);
                for (std::size_t k = 0; k < dim_; ++k) q_new[k] *= inv;
            }
            // Compute J_0 * q_new via matrix-free JVP
            const mosaic_status st = eval_actual_jvp(
                t, q_new, JQ_basis_.data() + built_m * dim_, invoker);
            if (st != MOSAIC_OK) return st;
            ++built_m;
        }
        return MOSAIC_OK;
    };

    while (true) {
        mosaic_status st = ensure_basis(target_m);
        if (st != MOSAIC_OK) return st;
        const std::size_t m = built_m;
        if (m == 0) return MOSAIC_NUMERICAL_FAILURE;

        // Form B = Q^T (J_0 Q) and W_m = (1/(h*gamma)) I_m - B
        for (std::size_t i = 0; i < m; ++i) {
            const double *qi = Q_basis_.data() + i * dim_;
            for (std::size_t j = 0; j < m; ++j) {
                const double *jqj = JQ_basis_.data() + j * dim_;
                double dot = 0.0;
                for (std::size_t k = 0; k < dim_; ++k) dot += qi[k] * jqj[k];
                B_proj_[i * m + j] = dot;
                Wm_lu_[i * m + j] = (i == j ? inv_h_gamma : 0.0) - dot;
            }
        }
        st = small_lu_factor(Wm_lu_.data(), Wm_pivots_.data(), m);
        if (st != MOSAIC_OK) return st;

        // Project f0_ and ft_ onto Q
        for (std::size_t i = 0; i < m; ++i) {
            const double *qi = Q_basis_.data() + i * dim_;
            double d0 = 0.0;
            double dt_dot = 0.0;
            for (std::size_t k = 0; k < dim_; ++k) {
                d0 += qi[k] * f0_[k];
                if (!system_.is_autonomous) dt_dot += qi[k] * ft_[k];
            }
            q_f0_[i] = d0;
            q_ft_[i] = dt_dot;
        }

        // Sweep 8 causal reduced stages z_0..z_7 (Proposition C1)
        for (std::size_t s = 0; s < 8; ++s) {
            if (s == 0) {
                std::memcpy(q_rhs_.data(), q_f0_.data(), m * sizeof(double));
                std::memcpy(stage_rhs_.data(), f0_.data(), dim_ * sizeof(double));
            } else {
                // Accumulate reduced coordinates sum_{j<s} A_{sj} z_j, then lift once via Q
                std::fill(q_rhs_.begin(), q_rhs_.begin() + m, 0.0);
                for (std::size_t j = 0; j < s; ++j) {
                    const double aij = tableau_.A[s * 8 + j];
                    if (aij == 0.0) continue;
                    const double *zj = z_stages_.data() + j * m;
                    for (std::size_t r = 0; r < m; ++r) q_rhs_[r] += aij * zj[r];
                }
                std::memcpy(stage_state_.data(), y_.data(), dim_ * sizeof(double));
                for (std::size_t r = 0; r < m; ++r) {
                    const double coeff = q_rhs_[r];
                    const double *qr = Q_basis_.data() + r * dim_;
                    for (std::size_t k = 0; k < dim_; ++k) stage_state_[k] += coeff * qr[k];
                }
                if (!all_finite(stage_state_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;
                st = invoker.eval_rhs(t + tableau_.c[s] * h, stage_state_.data(), stage_rhs_.data());
                if (st != MOSAIC_OK) return st;
                if (!all_finite(stage_rhs_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;
                for (std::size_t r = 0; r < m; ++r) {
                    const double *qr = Q_basis_.data() + r * dim_;
                    double dot = 0.0;
                    for (std::size_t k = 0; k < dim_; ++k) dot += qr[k] * stage_rhs_[k];
                    q_rhs_[r] = dot;
                }
            }
            for (std::size_t j = 0; j < s; ++j) {
                const double c_over_h = tableau_.C[s * 8 + j] / h;
                if (c_over_h == 0.0) continue;
                const double *zj = z_stages_.data() + j * m;
                for (std::size_t r = 0; r < m; ++r) q_rhs_[r] += c_over_h * zj[r];
            }
            if (!system_.is_autonomous) {
                const double g = tableau_.gamma_rows[s] * h;
                for (std::size_t r = 0; r < m; ++r) q_rhs_[r] += g * q_ft_[r];
            }
            small_lu_solve(Wm_lu_.data(), Wm_pivots_.data(), m, q_rhs_.data());
            std::memcpy(z_stages_.data() + s * m, q_rhs_.data(), m * sizeof(double));
        }

        // Exact full-space projection leakage audit on stage 7:
        // full_rhs_7 = f(t + c_7 h, y + sum A_{7j} u_j) + Q * (sum (C_{7j}/h) z_j) + g_7 * f_t
        // W * u_7 = inv_h_gamma * Q z_7 - (J_0 Q) z_7
        std::fill(mf_tmp_.begin(), mf_tmp_.end(), 0.0);
        // Add C_{7j}/h * Q z_j and g_7 * ft_ to stage_rhs_ (which already holds f(stage 7))
        std::fill(q_rhs_.begin(), q_rhs_.begin() + m, 0.0);
        for (std::size_t j = 0; j < 7; ++j) {
            const double c_over_h = tableau_.C[7 * 8 + j] / h;
            const double *zj = z_stages_.data() + j * m;
            for (std::size_t r = 0; r < m; ++r) q_rhs_[r] += c_over_h * zj[r];
        }
        for (std::size_t r = 0; r < m; ++r) {
            const double cr = q_rhs_[r];
            const double z7r = z_stages_[7 * m + r];
            const double *qr = Q_basis_.data() + r * dim_;
            const double *jqr = JQ_basis_.data() + r * dim_;
            for (std::size_t k = 0; k < dim_; ++k) {
                stage_rhs_[k] += cr * qr[k];
                mf_tmp_[k] += (inv_h_gamma * qr[k] - jqr[k]) * z7r;
            }
        }
        if (!system_.is_autonomous) {
            const double g7 = tableau_.gamma_rows[7] * h;
            for (std::size_t k = 0; k < dim_; ++k) stage_rhs_[k] += g7 * ft_[k];
        }

        double leak_inf = 0.0;
        double rhs_inf = 0.0;
        for (std::size_t k = 0; k < dim_; ++k) {
            leak_inf = std::max(leak_inf, std::abs(mf_tmp_[k] - stage_rhs_[k]));
            rhs_inf = std::max(rhs_inf, std::abs(stage_rhs_[k]));
        }
        last_causal_leakage_ = leak_inf / (rhs_inf + 1.0e-15);

        if (last_causal_leakage_ <= causal_spec_.leakage_tol || m >= causal_spec_.max_basis_dim) {
            if (last_causal_leakage_ > causal_spec_.leakage_tol &&
                causal_spec_.allow_protected_fallback) {
                return MOSAIC_UNSUPPORTED_CAPABILITY;  // Signal caller to fall back cleanly
            }
            // Lift y_new = y + Q * (sum_j b_code[j] z_j) and error e = Q * z_7
            std::fill(q_rhs_.begin(), q_rhs_.begin() + m, 0.0);
            for (std::size_t j = 0; j < 8; ++j) {
                const double bj = tableau_.b_code[j];
                const double *zj = z_stages_.data() + j * m;
                for (std::size_t r = 0; r < m; ++r) q_rhs_[r] += bj * zj[r];
            }
            std::memcpy(y_new_.data(), y_.data(), dim_ * sizeof(double));
            std::fill(mf_tmp_.begin(), mf_tmp_.end(), 0.0);
            for (std::size_t r = 0; r < m; ++r) {
                const double coeff = q_rhs_[r];
                const double z7r = z_stages_[7 * m + r];
                const double *qr = Q_basis_.data() + r * dim_;
                for (std::size_t k = 0; k < dim_; ++k) {
                    y_new_[k] += coeff * qr[k];
                    mf_tmp_[k] += z7r * qr[k];
                }
            }
            if (!all_finite(y_new_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;
            long double sq_sum = 0.0L;
            for (std::size_t k = 0; k < dim_; ++k) {
                const double scale =
                    atol_vec_[k] + config_.rtol * std::max(std::abs(y_[k]), std::abs(y_new_[k]));
                const long double ratio =
                    static_cast<long double>(mf_tmp_[k]) / static_cast<long double>(scale);
                sq_sum += ratio * ratio;
            }
            *out_wrms = std::sqrt(static_cast<double>(sq_sum / static_cast<long double>(dim_)));
            return MOSAIC_OK;
        }
        // Expand basis up to max_basis_dim and retry
        target_m = std::min(causal_spec_.max_basis_dim, m * 2);
        if (target_m <= built_m) break;
    }
    return MOSAIC_UNSUPPORTED_CAPABILITY;
}

mosaic_status Rodas5pWorkspace::run_stage_attempt(
    double t, double h, GuardedSystemInvoker &invoker, double *out_wrms) noexcept {
    // Invalidate prior dense-output snapshot before trial stages mutate u_stages_.
    has_last_step_ = false;
    if (!base_deriv_valid_) {
        const mosaic_status st = eval_base_derivatives(t, y_.data(), invoker);
        if (st != MOSAIC_OK) return st;
    }

    if (active_backend_ == Rodas5pBackend::CausalMf) {
        const mosaic_status st = run_causal_mf_attempt(t, h, invoker, out_wrms);
        if (st == MOSAIC_OK) return MOSAIC_OK;
        if (st == MOSAIC_UNSUPPORTED_CAPABILITY && causal_spec_.allow_protected_fallback) {
            counters_.fallbacks += 1;
            active_backend_ =
                system_.has_banded_structure ? Rodas5pBackend::Banded : Rodas5pBackend::Dense;
            base_deriv_valid_ = false;
            const mosaic_status fst = eval_base_derivatives(t, y_.data(), invoker);
            if (fst != MOSAIC_OK) return fst;
        } else {
            return st;
        }
    }

    mosaic_status st = factor_backend(t, h, invoker);
    if (st != MOSAIC_OK) return st;
    // Charge factorization for direct backends
    if (active_backend_ != Rodas5pBackend::SeparableFft) {
        // Tracked inside attempt transaction by caller via counters_.linear_factorizations
    }

    for (std::size_t i = 0; i < 8; ++i) {
        if (i == 0) {
            std::memcpy(stage_rhs_.data(), f0_.data(), dim_ * sizeof(double));
        } else {
            std::memcpy(stage_state_.data(), y_.data(), dim_ * sizeof(double));
            for (std::size_t j = 0; j < i; ++j) {
                const double aij = tableau_.A[i * 8 + j];
                if (aij == 0.0) continue;
                const double *uj = u_stages_.data() + j * dim_;
                for (std::size_t k = 0; k < dim_; ++k) stage_state_[k] += aij * uj[k];
            }
            if (!all_finite(stage_state_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;
            st = invoker.eval_rhs(t + tableau_.c[i] * h, stage_state_.data(), stage_rhs_.data());
            if (st != MOSAIC_OK) return st;
            if (!all_finite(stage_rhs_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;
        }
        for (std::size_t j = 0; j < i; ++j) {
            const double c_over_h = tableau_.C[i * 8 + j] / h;
            if (c_over_h == 0.0) continue;
            const double *uj = u_stages_.data() + j * dim_;
            for (std::size_t k = 0; k < dim_; ++k) stage_rhs_[k] += c_over_h * uj[k];
        }
        if (!system_.is_autonomous) {
            const double g = tableau_.gamma_rows[i] * h;
            for (std::size_t k = 0; k < dim_; ++k) stage_rhs_[k] += g * ft_[k];
        }
        if (i == 0 && (active_backend_ == Rodas5pBackend::Dense ||
                       active_backend_ == Rodas5pBackend::Banded)) {
            std::memcpy(fd_f_buf_.data(), stage_rhs_.data(), dim_ * sizeof(double));
        }
        st = solve_backend(t, h, stage_rhs_.data(), invoker);
        if (st == MOSAIC_UNSUPPORTED_CAPABILITY &&
            active_backend_ == Rodas5pBackend::SeparableFft &&
            fft_spec_.allow_protected_fallback) {
            counters_.fallbacks += 1;
            active_backend_ =
                system_.has_banded_structure ? Rodas5pBackend::Banded : Rodas5pBackend::Dense;
            base_deriv_valid_ = false;
            return run_stage_attempt(t, h, invoker, out_wrms);
        }
        if (st != MOSAIC_OK) return st;
        if (i == 0 && (active_backend_ == Rodas5pBackend::Dense ||
                       active_backend_ == Rodas5pBackend::Banded)) {
            const double inv_h_gamma = 1.0 / (h * tableau_.gamma);
            double w_inf = 0.0;
            double j_inf = 0.0;
            double res_inf = 0.0;
            double u_inf = 0.0;
            double b_inf = 0.0;
            if (active_backend_ == Rodas5pBackend::Dense) {
                for (std::size_t r = 0; r < dim_; ++r) {
                    double row_sum = 0.0;
                    double j_row_sum = 0.0;
                    double wu = 0.0;
                    const double *jrow = jac_dense_.data() + r * dim_;
                    for (std::size_t c = 0; c < dim_; ++c) {
                        j_row_sum += std::abs(jrow[c]);
                        const double wrc = (r == c ? inv_h_gamma : 0.0) - jrow[c];
                        row_sum += std::abs(wrc);
                        wu += wrc * stage_rhs_[c];
                    }
                    w_inf = std::max(w_inf, row_sum);
                    j_inf = std::max(j_inf, j_row_sum);
                    res_inf = std::max(res_inf, std::abs(wu - fd_f_buf_[r]));
                    u_inf = std::max(u_inf, std::abs(stage_rhs_[r]));
                    b_inf = std::max(b_inf, std::abs(fd_f_buf_[r]));
                }
            } else {
                const std::size_t l = lower_bw_;
                const std::size_t u = upper_bw_;
                const std::size_t jw = l + u + 1;
                for (std::size_t r = 0; r < dim_; ++r) {
                    const std::size_t j_lo = (r > l) ? (r - l) : 0;
                    const std::size_t j_hi = std::min(dim_ - 1, r + u);
                    const double *jrow = jac_band_.data() + r * jw;
                    double row_sum = 0.0;
                    double j_row_sum = 0.0;
                    double wu = 0.0;
                    for (std::size_t c = j_lo; c <= j_hi; ++c) {
                        const double jval = jrow[c + l - r];
                        j_row_sum += std::abs(jval);
                        const double wrc = (r == c ? inv_h_gamma : 0.0) - jval;
                        row_sum += std::abs(wrc);
                        wu += wrc * stage_rhs_[c];
                    }
                    w_inf = std::max(w_inf, row_sum);
                    j_inf = std::max(j_inf, j_row_sum);
                    res_inf = std::max(res_inf, std::abs(wu - fd_f_buf_[r]));
                    u_inf = std::max(u_inf, std::abs(stage_rhs_[r]));
                    b_inf = std::max(b_inf, std::abs(fd_f_buf_[r]));
                }
            }
            const double denom = w_inf * u_inf + b_inf;
            last_backward_error_ = (denom > 0.0) ? (res_inf / denom) : 0.0;
            last_jac_inf_norm_ = j_inf;
            has_jac_inf_norm_ = true;
        }
        std::memcpy(u_stages_.data() + i * dim_, stage_rhs_.data(), dim_ * sizeof(double));
    }

    std::memcpy(y_new_.data(), y_.data(), dim_ * sizeof(double));
    for (std::size_t j = 0; j < 8; ++j) {
        const double bj = tableau_.b_code[j];
        if (bj == 0.0) continue;
        const double *uj = u_stages_.data() + j * dim_;
        for (std::size_t k = 0; k < dim_; ++k) y_new_[k] += bj * uj[k];
    }
    if (!all_finite(y_new_.data(), dim_)) return MOSAIC_NUMERICAL_FAILURE;

    if (config_.enforce_nonnegativity) {
        for (std::size_t k = 0; k < dim_; ++k) {
            if (y_new_[k] < -config_.nonneg_tol) {
                *out_wrms = 1.0e6;  // Reject trial and shrink step
                return MOSAIC_OK;
            }
        }
    }

    const double *err = u_stages_.data() + 7 * dim_;
    long double sq_sum = 0.0L;
    for (std::size_t k = 0; k < dim_; ++k) {
        const double scale =
            atol_vec_[k] + config_.rtol * std::max(std::abs(y_[k]), std::abs(y_new_[k]));
        if (!(scale >= 0.0) || !std::isfinite(scale)) return MOSAIC_NUMERICAL_FAILURE;
        if (scale == 0.0) {
            if (err[k] != 0.0) {
                *out_wrms = std::numeric_limits<double>::infinity();
                return MOSAIC_OK;
            }
        } else {
            const long double ratio = static_cast<long double>(err[k]) / static_cast<long double>(scale);
            sq_sum += ratio * ratio;
        }
    }
    *out_wrms = std::sqrt(static_cast<double>(sq_sum / static_cast<long double>(dim_)));
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::step_fixed(double h) noexcept {
    if (!initialized_ || !std::isfinite(h) || h <= 0.0 || !(t_ + h > t_)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    AttemptWorkTransaction tx(&counters_);
    const mosaic_derivative_mode mode =
        (active_backend_ == Rodas5pBackend::CausalMf)
            ? MOSAIC_DERIV_MODE_MATRIX_FREE_JV
            : ((system_.jacobian_dense != nullptr || system_.jacobian_banded != nullptr ||
                sparse_fill_ != nullptr)
                   ? MOSAIC_DERIV_MODE_EXPLICIT_J
                   : MOSAIC_DERIV_MODE_FD_J);
    GuardedSystemInvoker invoker(&system_, ctx_, deriv_policy_, mode, &tx.local());
    ++attempts_;
    double wrms_val = 0.0;
    const mosaic_status st = run_stage_attempt(t_, h, invoker, &wrms_val);
    if (active_backend_ != Rodas5pBackend::SeparableFft) {
        tx.local().linear_factorizations += 1;
    }
    tx.local().linear_solves += 8;
    if (st != MOSAIC_OK) {
        tx.abort_failure();
        return st;
    }
    std::memcpy(y_step_base_.data(), y_.data(), dim_ * sizeof(double));
    std::memcpy(y_.data(), y_new_.data(), dim_ * sizeof(double));
    last_t0_ = t_;
    last_t1_ = t_ + h;
    last_h_ = h;
    has_last_step_ = true;
    t_ += h;
    base_deriv_valid_ = false;
    tx.commit_accepted();
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::evaluate_dense(double theta, double *y_out) const noexcept {
    if (!initialized_ || !has_last_step_ || y_out == nullptr ||
        !std::isfinite(theta) || theta < 0.0 || theta > 1.0) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (active_backend_ == Rodas5pBackend::CausalMf) {
        return MOSAIC_UNSUPPORTED_CAPABILITY;
    }
    if (theta == 0.0) {
        std::memcpy(y_out, y_step_base_.data(), dim_ * sizeof(double));
        return MOSAIC_OK;
    }
    if (theta == 1.0) {
        std::memcpy(y_out, y_.data(), dim_ * sizeof(double));
        return MOSAIC_OK;
    }
    const double th1m = theta * (1.0 - theta);
    for (std::size_t k = 0; k < dim_; ++k) {
        const double y0k = y_step_base_[k];
        const double y1k = y_[k];
        double r0 = 0.0, r1 = 0.0, r2 = 0.0;
        for (std::size_t j = 0; j < 8; ++j) {
            const double uj = u_stages_[j * dim_ + k];
            r0 += tableau_.dense_H[j] * uj;
            r1 += tableau_.dense_H[8 + j] * uj;
            r2 += tableau_.dense_H[16 + j] * uj;
        }
        y_out[k] = y0k + theta * (y1k - y0k) + th1m * (r0 + theta * (r1 + theta * r2));
    }
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::next_output_via_dense(
    double t_query, double *y_out) const noexcept {
    if (!initialized_ || !has_last_step_ || y_out == nullptr || !std::isfinite(t_query)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (t_query < last_t0_ || t_query > last_t1_) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (t_query == last_t0_) {
        return evaluate_dense(0.0, y_out);
    }
    if (t_query == last_t1_ || !(last_h_ > 0.0)) {
        return evaluate_dense(1.0, y_out);
    }
    const double theta = std::clamp((t_query - last_t0_) / last_h_, 0.0, 1.0);
    return evaluate_dense(theta, y_out);
}

mosaic_status Rodas5pWorkspace::truncate_to_event(
    double t_event, const double *y_event) noexcept {
    if (!initialized_ || y_event == nullptr || !std::isfinite(t_event) ||
        !all_finite(y_event, dim_)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    t_ = t_event;
    std::memcpy(y_.data(), y_event, dim_ * sizeof(double));
    base_deriv_valid_ = false;
    has_last_step_ = false;
    completed_ = false;
    stopped_ = true;
    stop_status_ = MOSAIC_OK;
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::advance_one_step(
    std::uint64_t attempt_quota,
    SessionEpochs epochs,
    SessionAdvance *out_advance,
    double max_target) noexcept {
    if (!initialized_ || out_advance == nullptr) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!(epochs == epochs_)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (completed_) {
        *out_advance = SessionAdvance::Complete;
        return MOSAIC_OK;
    }
    if (stopped_) {
        *out_advance = SessionAdvance::Stopped;
        return stop_status_;
    }
    double clip_target = t_final_;
    if (std::isfinite(max_target)) {
        if (max_target < t_) return MOSAIC_INVALID_ARGUMENT;
        if (max_target == t_) {
            *out_advance = (t_ >= t_final_) ? SessionAdvance::Complete : SessionAdvance::Checkpoint;
            return MOSAIC_OK;
        }
        clip_target = std::min(clip_target, max_target);
    }

    std::uint64_t quota_used = 0;
    while (t_ < clip_target) {
        if (quota_used >= attempt_quota) {
            *out_advance = SessionAdvance::Yield;
            return MOSAIC_OK;
        }
        if (attempts_ >= config_.max_attempts) {
            stopped_ = true;
            stop_status_ = MOSAIC_RESOURCE_EXHAUSTED;
            *out_advance = SessionAdvance::Stopped;
            return stop_status_;
        }
        double h = proposed_h_;
        bool clipped = false;
        const double rem = clip_target - t_;
        if (h >= rem || t_ + h >= clip_target) {
            h = rem;
            clipped = true;
        }
        if (h < config_.min_step || !(t_ + h > t_)) {
            stopped_ = true;
            stop_status_ = MOSAIC_NUMERICAL_FAILURE;
            *out_advance = SessionAdvance::Stopped;
            return stop_status_;
        }
        ++attempts_;
        ++quota_used;
        AttemptWorkTransaction tx(&counters_);
        const mosaic_derivative_mode mode =
            (active_backend_ == Rodas5pBackend::CausalMf)
                ? MOSAIC_DERIV_MODE_MATRIX_FREE_JV
                : ((system_.jacobian_dense != nullptr || system_.jacobian_banded != nullptr ||
                    sparse_fill_ != nullptr)
                       ? MOSAIC_DERIV_MODE_EXPLICIT_J
                       : MOSAIC_DERIV_MODE_FD_J);
        GuardedSystemInvoker invoker(&system_, ctx_, deriv_policy_, mode, &tx.local());
        double err_norm = 0.0;
        const mosaic_status st = run_stage_attempt(t_, h, invoker, &err_norm);
        if (active_backend_ != Rodas5pBackend::SeparableFft) {
            tx.local().linear_factorizations += 1;
        }
        tx.local().linear_solves += 8;
        if (st == MOSAIC_PERMISSION_DENIED || st == MOSAIC_UNSUPPORTED_CAPABILITY ||
            st == MOSAIC_CALLBACK_FAILURE || st == MOSAIC_INVALID_ARGUMENT) {
            tx.abort_failure();
            stopped_ = true;
            stop_status_ = st;
            *out_advance = SessionAdvance::Stopped;
            return stop_status_;
        }
        if (st != MOSAIC_OK || !std::isfinite(err_norm)) {
            tx.abort_rejected();
            proposed_h_ = h * config_.reject_max_factor;
            prev_rejected_ = true;
            ++rejected_streak_;
            continue;
        }
        if (err_norm <= 1.0) {
            tx.commit_accepted();
            const double t_new = clipped ? clip_target : (t_ + h);
            std::memcpy(y_step_base_.data(), y_.data(), dim_ * sizeof(double));
            std::memcpy(y_.data(), y_new_.data(), dim_ * sizeof(double));
            last_t0_ = t_;
            last_t1_ = t_new;
            last_h_ = t_new - t_;
            has_last_step_ = true;
            base_deriv_valid_ = false;

            if (config_.audit_cb != nullptr) {
                StepAuditRecord rec{};
                rec.method = "RODAS5P";
                rec.step_index = counters_.accepted_steps - 1u;
                rec.dim = dim_;
                rec.order = 5;
                rec.t0 = last_t0_;
                rec.t1 = last_t1_;
                rec.h = h;
                rec.rtol = config_.rtol;
                rec.atol = config_.atol;
                rec.wrms_reported = err_norm;
                rec.backward_error_reported = last_backward_error_;
                rec.enforce_nonnegativity = config_.enforce_nonnegativity;
                rec.nonneg_tol = config_.nonneg_tol;
                rec.atol_vec = atol_vec_.data();
                rec.y0 = y_step_base_.data();
                rec.y1 = y_.data();
                rec.f0 = f0_.data();
                rec.stages = u_stages_.data();
                rec.err_or_delta = u_stages_.data() + 7 * dim_;
                config_.audit_cb(config_.audit_ctx, rec);
            }

            double factor = config_.max_factor;
            if (err_norm > 0.0) {
                const double f_i = std::clamp(
                    config_.safety * std::pow(err_norm, -0.2),
                    config_.min_factor,
                    config_.max_factor);
                factor = f_i;
                if (config_.controller == StepControllerKind::PredictiveCapped &&
                    has_acc_history_ && !clipped) {
                    const double err_prev = std::max(1.0e-2, err_acc_);
                    const double f_p = std::clamp(
                        config_.safety * (h / h_acc_) *
                            std::pow(err_prev / (err_norm * err_norm), 0.2),
                        config_.min_factor,
                        config_.max_factor);
                    factor = std::min(f_i, f_p);
                }
            }
            if (prev_rejected_) factor = std::min(factor, 1.0);
            if (!clipped) {
                proposed_h_ = std::min(config_.max_step, h * factor);
                h_acc_ = h;
                err_acc_ = err_norm;
                has_acc_history_ = true;
                prev_rejected_ = false;
                rejected_streak_ = 0u;
                t_ += h;
            } else {
                if (h >= 0.5 * proposed_h_) {
                    proposed_h_ = std::min(config_.max_step, std::max(proposed_h_, h * factor));
                    prev_rejected_ = false;
                }
                rejected_streak_ = 0u;
                t_ = clip_target;
            }
            while (next_schedule_idx_ < schedule_.size() && schedule_[next_schedule_idx_] <= t_) {
                ++next_schedule_idx_;
            }
            if (t_ >= t_final_) {
                completed_ = true;
                *out_advance = SessionAdvance::Complete;
            } else {
                *out_advance = SessionAdvance::Checkpoint;
            }
            return MOSAIC_OK;
        }
        tx.abort_rejected();
        const double factor = std::clamp(
            config_.safety * std::pow(err_norm, -0.2),
            config_.min_factor,
            config_.reject_max_factor);
        proposed_h_ = h * factor;
        prev_rejected_ = true;
        ++rejected_streak_;
    }
    if (t_ >= t_final_) {
        completed_ = true;
        *out_advance = SessionAdvance::Complete;
    } else {
        *out_advance = SessionAdvance::Checkpoint;
    }
    return MOSAIC_OK;
}

mosaic_status Rodas5pWorkspace::advance_to(
    double target_time,
    std::uint64_t attempt_quota,
    SessionEpochs epochs,
    SessionAdvance *out_advance) noexcept {
    if (!initialized_ || out_advance == nullptr || schedule_.size() < 2) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (!(epochs == epochs_)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (completed_) {
        *out_advance = SessionAdvance::Complete;
        return MOSAIC_OK;
    }
    if (stopped_) {
        *out_advance = SessionAdvance::Stopped;
        return stop_status_;
    }
    if (!std::isfinite(target_time)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (target_time == t_) {
        *out_advance = (t_ >= t_final_) ? SessionAdvance::Complete : SessionAdvance::Checkpoint;
        return MOSAIC_OK;
    }
    bool valid_target = false;
    if (config_.unclipped_dense_schedule) {
        if (target_time < t_) {
            if (has_last_step_ && target_time >= last_t0_) {
                *out_advance = (t_ >= t_final_) ? SessionAdvance::Complete : SessionAdvance::Checkpoint;
                return MOSAIC_OK;
            }
            return MOSAIC_INVALID_ARGUMENT;
        }
        for (std::size_t idx = 1; idx < schedule_.size(); ++idx) {
            if (schedule_[idx] == target_time) {
                valid_target = true;
                break;
            }
        }
    } else {
        for (std::size_t idx = next_schedule_idx_; idx < schedule_.size(); ++idx) {
            if (schedule_[idx] == target_time) {
                valid_target = true;
                break;
            }
        }
    }
    if (!valid_target) {
        return MOSAIC_INVALID_ARGUMENT;
    }

    std::uint64_t quota_used = 0;
    while (t_ < target_time) {
        if (quota_used >= attempt_quota) {
            *out_advance = SessionAdvance::Yield;
            return MOSAIC_OK;
        }
        if (attempts_ >= config_.max_attempts) {
            stopped_ = true;
            stop_status_ = MOSAIC_RESOURCE_EXHAUSTED;
            *out_advance = SessionAdvance::Stopped;
            return stop_status_;
        }
        const double next_obs =
            config_.unclipped_dense_schedule ? t_final_ : schedule_[next_schedule_idx_];
        double h = proposed_h_;
        bool clipped = false;
        const double rem = next_obs - t_;
        if (h >= rem || t_ + h >= next_obs) {
            h = rem;
            clipped = true;
        }
        if (h < config_.min_step || !(t_ + h > t_)) {
            stopped_ = true;
            stop_status_ = MOSAIC_NUMERICAL_FAILURE;
            *out_advance = SessionAdvance::Stopped;
            return stop_status_;
        }

        ++attempts_;
        ++quota_used;
        AttemptWorkTransaction tx(&counters_);
        const mosaic_derivative_mode mode =
            (active_backend_ == Rodas5pBackend::CausalMf)
                ? MOSAIC_DERIV_MODE_MATRIX_FREE_JV
                : ((system_.jacobian_dense != nullptr || system_.jacobian_banded != nullptr ||
                    sparse_fill_ != nullptr)
                       ? MOSAIC_DERIV_MODE_EXPLICIT_J
                       : MOSAIC_DERIV_MODE_FD_J);
        GuardedSystemInvoker invoker(&system_, ctx_, deriv_policy_, mode, &tx.local());

        double err_norm = 0.0;
        const mosaic_status st = run_stage_attempt(t_, h, invoker, &err_norm);
        if (active_backend_ != Rodas5pBackend::SeparableFft) {
            tx.local().linear_factorizations += 1;
        }
        tx.local().linear_solves += 8;
        if (st == MOSAIC_PERMISSION_DENIED || st == MOSAIC_UNSUPPORTED_CAPABILITY ||
            st == MOSAIC_CALLBACK_FAILURE || st == MOSAIC_INVALID_ARGUMENT) {
            tx.abort_failure();
            stopped_ = true;
            stop_status_ = st;
            *out_advance = SessionAdvance::Stopped;
            return stop_status_;
        }
        if (st != MOSAIC_OK || !std::isfinite(err_norm)) {
            tx.abort_rejected();
            proposed_h_ = h * config_.reject_max_factor;
            prev_rejected_ = true;
            ++rejected_streak_;
            continue;
        }
        if (err_norm <= 1.0) {
            tx.commit_accepted();
            const double t_new = clipped ? next_obs : (t_ + h);
            std::memcpy(y_step_base_.data(), y_.data(), dim_ * sizeof(double));
            std::memcpy(y_.data(), y_new_.data(), dim_ * sizeof(double));
            last_t0_ = t_;
            last_t1_ = t_new;
            last_h_ = t_new - t_;
            has_last_step_ = true;
            base_deriv_valid_ = false;

            if (config_.audit_cb != nullptr) {
                StepAuditRecord rec{};
                rec.method = "RODAS5P";
                rec.step_index = counters_.accepted_steps - 1u;
                rec.dim = dim_;
                rec.order = 5;
                rec.t0 = last_t0_;
                rec.t1 = last_t1_;
                rec.h = h;
                rec.rtol = config_.rtol;
                rec.atol = config_.atol;
                rec.wrms_reported = err_norm;
                rec.backward_error_reported = last_backward_error_;
                rec.enforce_nonnegativity = config_.enforce_nonnegativity;
                rec.nonneg_tol = config_.nonneg_tol;
                rec.atol_vec = atol_vec_.data();
                rec.y0 = y_step_base_.data();
                rec.y1 = y_.data();
                rec.f0 = f0_.data();
                rec.stages = u_stages_.data();
                rec.err_or_delta = u_stages_.data() + 7 * dim_;
                config_.audit_cb(config_.audit_ctx, rec);
            }

            double factor = config_.max_factor;
            if (err_norm > 0.0) {
                const double f_i = std::clamp(
                    config_.safety * std::pow(err_norm, -0.2),
                    config_.min_factor,
                    config_.max_factor);
                factor = f_i;
                if (config_.controller == StepControllerKind::PredictiveCapped &&
                    has_acc_history_ && !clipped) {
                    const double err_prev = std::max(1.0e-2, err_acc_);
                    const double f_p = std::clamp(
                        config_.safety * (h / h_acc_) *
                            std::pow(err_prev / (err_norm * err_norm), 0.2),
                        config_.min_factor,
                        config_.max_factor);
                    factor = std::min(f_i, f_p);
                }
            }
            if (prev_rejected_) factor = std::min(factor, 1.0);
            if (!clipped) {
                proposed_h_ = std::min(config_.max_step, h * factor);
                h_acc_ = h;
                err_acc_ = err_norm;
                has_acc_history_ = true;
                prev_rejected_ = false;
                rejected_streak_ = 0u;
                t_ += h;
            } else {
                // Preserve step-size history across clipped/sliver checkpoint landings.
                if (h >= 0.5 * proposed_h_) {
                    proposed_h_ = std::min(config_.max_step, std::max(proposed_h_, h * factor));
                    prev_rejected_ = false;
                }
                rejected_streak_ = 0u;
                t_ = next_obs;
                if (!config_.unclipped_dense_schedule) {
                    ++next_schedule_idx_;
                }
            }
            if (config_.unclipped_dense_schedule) {
                while (next_schedule_idx_ < schedule_.size() &&
                       schedule_[next_schedule_idx_] <= t_) {
                    ++next_schedule_idx_;
                }
            }
        } else {
            tx.abort_rejected();
            const double factor = std::clamp(
                config_.safety * std::pow(err_norm, -0.2),
                config_.min_factor,
                config_.reject_max_factor);
            proposed_h_ = h * factor;
            prev_rejected_ = true;
            ++rejected_streak_;
        }
    }

    if (t_ >= t_final_) {
        completed_ = true;
        *out_advance = SessionAdvance::Complete;
    } else {
        *out_advance = SessionAdvance::Checkpoint;
    }
    return MOSAIC_OK;
}

SessionCheckpointView Rodas5pWorkspace::checkpoint() const noexcept {
    SessionCheckpointView view{};
    view.t = t_;
    view.y = y_.data();
    view.dimension = dim_;
    view.proposed_h = proposed_h_;
    view.attempts = attempts_;
    view.accepted_steps = counters_.accepted_steps;
    view.rejected_steps = counters_.rejected_steps;
    view.fsal_reuses = 0;
    view.stop_status = stop_status_;
    view.counters = &counters_;
    return view;
}

mosaic_status Rodas5pWorkspace::solve_to_end() noexcept {
    if (!initialized_) return MOSAIC_INVALID_ARGUMENT;
    while (t_ < t_final_) {
        if (attempts_ >= config_.max_attempts) return MOSAIC_RESOURCE_EXHAUSTED;
        double h = proposed_h_;
        bool clipped = false;
        if (h >= t_final_ - t_) {
            h = t_final_ - t_;
            clipped = true;
        }
        if (h < config_.min_step || !(t_ + h > t_)) return MOSAIC_NUMERICAL_FAILURE;

        ++attempts_;
        AttemptWorkTransaction tx(&counters_);
        const mosaic_derivative_mode mode =
            (active_backend_ == Rodas5pBackend::CausalMf)
                ? MOSAIC_DERIV_MODE_MATRIX_FREE_JV
                : ((system_.jacobian_dense != nullptr || system_.jacobian_banded != nullptr ||
                    sparse_fill_ != nullptr)
                       ? MOSAIC_DERIV_MODE_EXPLICIT_J
                       : MOSAIC_DERIV_MODE_FD_J);
        GuardedSystemInvoker invoker(&system_, ctx_, deriv_policy_, mode, &tx.local());

        double err_norm = 0.0;
        const mosaic_status st = run_stage_attempt(t_, h, invoker, &err_norm);
        if (active_backend_ != Rodas5pBackend::SeparableFft) {
            tx.local().linear_factorizations += 1;
        }
        tx.local().linear_solves += 8;
        if (st == MOSAIC_PERMISSION_DENIED || st == MOSAIC_UNSUPPORTED_CAPABILITY ||
            st == MOSAIC_CALLBACK_FAILURE || st == MOSAIC_INVALID_ARGUMENT) {
            tx.abort_failure();
            return st;
        }
        if (st != MOSAIC_OK || !std::isfinite(err_norm)) {
            tx.abort_rejected();
            proposed_h_ = h * config_.reject_max_factor;
            prev_rejected_ = true;
            ++rejected_streak_;
            continue;
        }
        if (err_norm <= 1.0) {
            tx.commit_accepted();
            const double t_new = clipped ? t_final_ : (t_ + h);
            std::memcpy(y_step_base_.data(), y_.data(), dim_ * sizeof(double));
            std::memcpy(y_.data(), y_new_.data(), dim_ * sizeof(double));
            last_t0_ = t_;
            last_t1_ = t_new;
            last_h_ = t_new - t_;
            has_last_step_ = true;
            base_deriv_valid_ = false;

            if (config_.audit_cb != nullptr) {
                StepAuditRecord rec{};
                rec.method = "RODAS5P";
                rec.step_index = counters_.accepted_steps - 1u;
                rec.dim = dim_;
                rec.order = 5;
                rec.t0 = last_t0_;
                rec.t1 = last_t1_;
                rec.h = h;
                rec.rtol = config_.rtol;
                rec.atol = config_.atol;
                rec.wrms_reported = err_norm;
                rec.backward_error_reported = last_backward_error_;
                rec.enforce_nonnegativity = config_.enforce_nonnegativity;
                rec.nonneg_tol = config_.nonneg_tol;
                rec.atol_vec = atol_vec_.data();
                rec.y0 = y_step_base_.data();
                rec.y1 = y_.data();
                rec.f0 = f0_.data();
                rec.stages = u_stages_.data();
                rec.err_or_delta = u_stages_.data() + 7 * dim_;
                config_.audit_cb(config_.audit_ctx, rec);
            }

            double factor = config_.max_factor;
            if (err_norm > 0.0) {
                const double f_i = std::clamp(
                    config_.safety * std::pow(err_norm, -0.2), config_.min_factor, config_.max_factor);
                factor = f_i;
                if (config_.controller == StepControllerKind::PredictiveCapped &&
                    has_acc_history_ && !clipped) {
                    const double err_prev = std::max(1.0e-2, err_acc_);
                    const double f_p = std::clamp(
                        config_.safety * (h / h_acc_) *
                            std::pow(err_prev / (err_norm * err_norm), 0.2),
                        config_.min_factor, config_.max_factor);
                    factor = std::min(f_i, f_p);
                }
            }
            if (prev_rejected_) factor = std::min(factor, 1.0);
            if (!clipped) {
                proposed_h_ = std::min(config_.max_step, h * factor);
                h_acc_ = h;
                err_acc_ = err_norm;
                has_acc_history_ = true;
                prev_rejected_ = false;
                rejected_streak_ = 0u;
                t_ += h;
            } else {
                rejected_streak_ = 0u;
                t_ = t_final_;
            }
        } else {
            tx.abort_rejected();
            // Reuse f0_, ft_, and Jacobian at unchanged base state y_ (base_deriv_valid_ remains true).
            const double factor = std::clamp(
                config_.safety * std::pow(err_norm, -0.2),
                config_.min_factor,
                config_.reject_max_factor);
            proposed_h_ = h * factor;
            prev_rejected_ = true;
            ++rejected_streak_;
        }
    }
    return MOSAIC_OK;
}

}  // namespace mosaic_ode
