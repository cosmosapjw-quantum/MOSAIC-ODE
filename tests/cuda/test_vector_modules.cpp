#include "mosaic_ode/companion_loader.hpp"
#include "mosaic_ode/vector_modules_cuda.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mosaic_ode;

#define CHECK(x)                                                                   \
    do {                                                                           \
        if (!(x)) {                                                                \
            std::fprintf(stderr, "CHECK FAILED at line %d: %s\n", __LINE__, #x);   \
            throw std::runtime_error(#x);                                          \
        }                                                                          \
    } while (false)

namespace {

constexpr double kPi = 3.14159265358979323846;

std::vector<double> make_brusselator_ic(std::size_t n, double A, double B) {
    const std::size_t m = n / 2;
    const double v0 = B / A;
    std::vector<double> y(n);
    for (std::size_t i = 0; i < m; ++i) {
        const double x = static_cast<double>(i + 1) / static_cast<double>(m + 1);
        y[2 * i] = A + 0.1 * std::sin(kPi * x);
        y[2 * i + 1] = v0 - 0.05 * std::sin(2.0 * kPi * x);
    }
    return y;
}

void brusselator_rhs_cpu(
    std::size_t n, const double *y, const mosaic_brusselator_params &p, double *f) {
    const std::size_t m = n / 2;
    const double dx = 1.0 / static_cast<double>(m + 1);
    const double coeff = p.alpha / (dx * dx);
    const double u_bc = p.A;
    const double v_bc = p.B / p.A;
    for (std::size_t i = 0; i < m; ++i) {
        const double u = y[2 * i];
        const double v = y[2 * i + 1];
        const double ul = (i == 0) ? u_bc : y[2 * (i - 1)];
        const double ur = (i + 1 == m) ? u_bc : y[2 * (i + 1)];
        const double vl = (i == 0) ? v_bc : y[2 * (i - 1) + 1];
        const double vr = (i + 1 == m) ? v_bc : y[2 * (i + 1) + 1];
        f[2 * i] = p.A + u * u * v - (p.B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
        f[2 * i + 1] = p.B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
    }
}

void coupled_fold_rhs_cpu(
    std::size_t n, const double *y, double lambda, double eps, double *f) {
    for (std::size_t i = 0; i < n; ++i) {
        const double yl = (i == 0) ? y[0] : y[i - 1];
        const double yr = (i + 1 == n) ? y[n - 1] : y[i + 1];
        f[i] = (y[i] * y[i] - lambda) + eps * (yl - 2.0 * y[i] + yr);
    }
}

std::vector<double> make_basis_raw(std::size_t n, std::size_t d) {
    // Non-orthogonal trigonometric columns (intentionally unnormalized so GPU MGS must fix them).
    std::vector<double> B(n * d, 0.0);
    for (std::size_t j = 0; j < d; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            const double x = static_cast<double>(i + 1) / static_cast<double>(n + 1);
            const double base = std::sin(static_cast<double>(j + 1) * kPi * x);
            const double mix = (j > 0) ? 0.35 * std::sin(kPi * x) : 0.0;
            B[j * n + i] = 1.7 * base + mix;
        }
    }
    return B;
}

double check_orthonormality(const std::vector<double> &Q, std::size_t n, std::size_t d) {
    double max_err = 0.0;
    for (std::size_t p = 0; p < d; ++p) {
        for (std::size_t q = 0; q < d; ++q) {
            long double dot = 0.0L;
            for (std::size_t i = 0; i < n; ++i) {
                dot += static_cast<long double>(Q[p * n + i]) *
                       static_cast<long double>(Q[q * n + i]);
            }
            const double target = (p == q) ? 1.0 : 0.0;
            max_err = std::max(max_err, std::fabs(static_cast<double>(dot) - target));
        }
    }
    return max_err;
}

std::vector<double> make_ring_cloud(std::size_t m, std::size_t d) {
    // 2 clusters: a 6-point loop (for H1 cycle) plus a distant 2-point component (H0 = 2).
    std::vector<double> xi(m * d, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
        if (k < 6) {
            const double ang = 2.0 * kPi * static_cast<double>(k) / 6.0;
            xi[k * d + 0] = 0.02 * std::cos(ang);
            xi[k * d + 1] = 0.02 * std::sin(ang);
            if (d > 2) xi[k * d + 2] = 0.001 * static_cast<double>(k % 2);
        } else {
            // Distant second cluster at x ~ 0.15
            xi[k * d + 0] = 0.15 + 0.005 * static_cast<double>(k - 6);
            xi[k * d + 1] = 0.002 * static_cast<double>((k % 2) ? 1 : -1);
            if (d > 3) xi[k * d + 3] = 0.001;
        }
    }
    return xi;
}

}  // namespace

int main(int argc, char **argv) try {
    const auto wall_start = std::chrono::steady_clock::now();
    const char *explicit_path = (argc > 1) ? argv[1] : nullptr;
    const char *lib_path = explicit_path ? explicit_path : std::getenv("MOSAIC_CUDA_FAST_LIB");
    CHECK(lib_path != nullptr && lib_path[0] != '\0');

    // 1. ABI mismatch negative tests directly on mosaic_get_fast_cuda_vector_api_v1.
    {
        void *raw = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
        CHECK(raw != nullptr);
        void *sym = dlsym(raw, "mosaic_get_fast_cuda_vector_api_v1");
        CHECK(sym != nullptr);
        mosaic_get_fast_cuda_vector_api_v1_fn get_vec = nullptr;
        std::memcpy(&get_vec, &sym, sizeof(get_vec));
        CHECK(get_vec(nullptr) == MOSAIC_INVALID_ARGUMENT);
        mosaic_fast_cuda_vector_api_v1 bad{};
        CHECK(get_vec(&bad) == MOSAIC_INVALID_ARGUMENT);
        bad.abi_version = 99u;
        bad.struct_size = static_cast<uint32_t>(sizeof(bad));
        CHECK(get_vec(&bad) == MOSAIC_INVALID_ARGUMENT);
        bad.abi_version = MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION;
        bad.struct_size = 12u;
        CHECK(get_vec(&bad) == MOSAIC_INVALID_ARGUMENT);
        dlclose(raw);
    }

    // 2. CompanionLoader loads api(), pde_api(), and vector_api() from the same handle,
    //    and MOSAIC_CUDA_FAST_LIB remains fail-closed.
    CompanionLoader loader;
    mosaic_work_counters load_work{};
    CHECK(loader.load_if_beneficial(CompanionTier::FastCuda, load_work, explicit_path) ==
          CompanionTier::FastCuda);
    CHECK(loader.is_loaded());
    CHECK(loader.api() != nullptr);
    CHECK(loader.pde_api() != nullptr);
    CHECK(loader.vector_api() != nullptr);
    CHECK(load_work.cuda_sync_ns > 0);
    CHECK(load_work.fallbacks == 0);

    {
        struct EnvGuard {
            bool had{false};
            std::string prev;
            EnvGuard() {
                if (const char *v = std::getenv("MOSAIC_CUDA_FAST_LIB")) {
                    had = true;
                    prev = v;
                }
            }
            ~EnvGuard() {
                if (had) setenv("MOSAIC_CUDA_FAST_LIB", prev.c_str(), 1);
                else unsetenv("MOSAIC_CUDA_FAST_LIB");
            }
        } env_guard;
        CompanionLoader bad_loader;
        mosaic_work_counters bw{};
        CHECK(setenv("MOSAIC_CUDA_FAST_LIB", "/nonexistent/vector_missing.so", 1) == 0);
        CHECK(bad_loader.load_if_beneficial(CompanionTier::FastCuda, bw) ==
              CompanionTier::CpuOnly);
        CHECK(!bad_loader.is_loaded());
        CHECK(bad_loader.api() == nullptr);
        CHECK(bad_loader.pde_api() == nullptr);
        CHECK(bad_loader.vector_api() == nullptr);
        CHECK(bw.fallbacks == 1);
    }

    const mosaic_fast_cuda_vector_api_v1 *api = loader.vector_api();
    CHECK(api->abi_version == MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION);
    CHECK(api->struct_size >= sizeof(mosaic_fast_cuda_vector_api_v1));
    CHECK(api->library_abi_version() == MOSAIC_FAST_CUDA_VECTOR_ABI_VERSION);

    void *ws = nullptr;
    mosaic_work_counters create_work{};
    CHECK(api->vector_workspace_create(0, &create_work, &ws) == MOSAIC_INVALID_ARGUMENT);
    CHECK(api->vector_workspace_create(MOSAIC_VECTOR_MAX_DIM + 1u, &create_work, &ws) ==
          MOSAIC_INVALID_ARGUMENT);
    CHECK(api->vector_workspace_create(MOSAIC_VECTOR_MAX_DIM, &create_work, &ws) == MOSAIC_OK);
    CHECK(ws != nullptr);
    CHECK(create_work.cuda_sync_ns > 0);
    const uint64_t fp0 = api->vector_arena_fingerprint(ws);
    CHECK(fp0 != 0u);
    CHECK(api->vector_is_pointer_stable(ws) == 1);

    const std::array<std::size_t, 4> dims{512, 1024, 2048, 4096};
    const mosaic_brusselator_params bparams{0.02, 1.0, 3.0};

    // =========================================================================
    // 3. VectorReducedEess tests (M10R-N04-A1)
    // =========================================================================
    for (std::size_t n : dims) {
        const auto y_prev = make_brusselator_ic(n, bparams.A, bparams.B);
        auto y_pred = y_prev;
        std::vector<double> f_prev(n);
        brusselator_rhs_cpu(n, y_prev.data(), bparams, f_prev.data());
        const double h = 1.0e-4;
        for (std::size_t i = 0; i < n; ++i) {
            y_pred[i] = y_prev[i] + h * f_prev[i];
        }

        for (std::size_t d : {std::size_t{2}, std::size_t{3}, std::size_t{4}}) {
            const std::size_t m = 9;
            const auto B0 = make_basis_raw(n, d);
            const auto xi0 = make_ring_cloud(m, d);

            mosaic_eess_config cfg{};
            cfg.dim = static_cast<int32_t>(n);
            cfg.basis_dim = static_cast<int32_t>(d);
            cfg.n_samples = static_cast<int32_t>(m);
            cfg.capacity = 16;
            cfg.model_id = MOSAIC_EESS_MODEL_BRUSSELATOR_1D;
            cfg.radius = 0.025;
            cfg.h = h;
            cfg.tol = 1.0;
            cfg.bparams = bparams;

            mosaic_eess_schedule_summary init_sum{};
            mosaic_work_counters w{};
            CHECK(api->eess_init_committed(ws, &cfg, y_pred.data(), B0.data(), xi0.data(),
                                           &init_sum, &w) == MOSAIC_OK);
            CHECK(init_sum.is_homotopy_equivalence_claim == 0);
            CHECK(init_sum.ortho_error_max <= 1.0e-12);
            CHECK(init_sum.components == 2);
            CHECK(init_sum.death > init_sum.birth);  // 6-point loop creates non-trivial H1 cycle!
            CHECK(init_sum.valid == 1);

            // Capture exact byte-for-byte committed snapshot BEFORE staging trial.
            std::vector<double> Q_before(n * d), yp_before(n), xi_before(m * d), sc_before(m);
            std::vector<int32_t> lbl_before(m);
            mosaic_eess_schedule_summary sum_before{};
            CHECK(api->eess_get_committed_snapshot(ws, Q_before.data(), yp_before.data(),
                                                   xi_before.data(), sc_before.data(),
                                                   lbl_before.data(), &sum_before, &w) ==
                  MOSAIC_OK);
            CHECK(check_orthonormality(Q_before, n, d) <= 1.0e-12);

            // Stage a DIFFERENT trial basis + xi cloud + shifted y_pred.
            auto B_trial = B0;
            for (double &val : B_trial) val *= -1.3;
            if (n > 4) B_trial[0] += 0.7;
            auto xi_trial = xi0;
            for (std::size_t k = 0; k < m; ++k) xi_trial[k * d + 0] += 0.01 * static_cast<double>(k);
            auto yp_trial = y_pred;
            yp_trial[0] += 0.05;

            std::vector<double> y_cands(m * n, 0.0), wrms_scores(m, 0.0);
            mosaic_eess_schedule_summary stage_sum{};
            mosaic_work_counters ws_stage{};
            CHECK(api->eess_project_and_score(
                      ws, &cfg, y_prev.data(), yp_trial.data(), B_trial.data(), xi_trial.data(),
                      nullptr, 1.0e-4, 1.0e-6, y_cands.data(), wrms_scores.data(), &stage_sum,
                      &ws_stage) == MOSAIC_OK);
            CHECK(stage_sum.is_homotopy_equivalence_claim == 0);
            CHECK(stage_sum.ortho_error_max <= 1.0e-12);
            CHECK(stage_sum.valid == 1);
            CHECK(ws_stage.topology_evals == 1);
            CHECK(ws_stage.eess_candidate_evals == m);
            CHECK(ws_stage.residual_evals == m);
            CHECK(ws_stage.rhs_evals == m);
            CHECK(ws_stage.cuda_kernel_launches > 0);
            CHECK(ws_stage.cuda_h2d_bytes > 0);
            CHECK(ws_stage.cuda_d2h_bytes > 0);

            // Verify lifted y_k = y_pred + Q xi_k exact FP64 discrete Brusselator residual parity.
            std::vector<double> f_tmp(n);
            for (std::size_t k = 0; k < m; ++k) {
                const double *yk = y_cands.data() + k * n;
                brusselator_rhs_cpu(n, yk, bparams, f_tmp.data());
                long double sq = 0.0L;
                for (std::size_t i = 0; i < n; ++i) {
                    const double rk = (yk[i] - y_prev[i]) - h * f_tmp[i];
                    const double sc = 1.0e-6 + 1.0e-4 * std::max(std::fabs(y_prev[i]), std::fabs(yk[i]));
                    const long double t = static_cast<long double>(rk) / static_cast<long double>(sc);
                    sq += t * t;
                }
                const double wrms_cpu = std::sqrt(static_cast<double>(sq / static_cast<long double>(n)));
                const double tol_p = 1.0e-11 * std::max(1.0, wrms_cpu);
                CHECK(std::fabs(wrms_scores[k] - wrms_cpu) <= tol_p);
            }

            // REJECTED step -> 0 bytes leaked into committed state!
            mosaic_eess_schedule_summary rej_sum{};
            CHECK(api->eess_commit_or_rollback(ws, 0, 0.1, 1.0, yp_trial.data(), 1, &rej_sum, &w) ==
                  MOSAIC_OK);
            CHECK(rej_sum.generation == sum_before.generation);
            CHECK(rej_sum.committed_count == sum_before.committed_count);

            std::vector<double> Q_after(n * d), yp_after(n), xi_after(m * d), sc_after(m);
            std::vector<int32_t> lbl_after(m);
            mosaic_eess_schedule_summary sum_after{};
            CHECK(api->eess_get_committed_snapshot(ws, Q_after.data(), yp_after.data(),
                                                   xi_after.data(), sc_after.data(),
                                                   lbl_after.data(), &sum_after, &w) == MOSAIC_OK);
            CHECK(std::memcmp(Q_before.data(), Q_after.data(), Q_before.size() * sizeof(double)) == 0);
            CHECK(std::memcmp(yp_before.data(), yp_after.data(), yp_before.size() * sizeof(double)) == 0);
            CHECK(std::memcmp(xi_before.data(), xi_after.data(), xi_before.size() * sizeof(double)) == 0);
            CHECK(std::memcmp(sc_before.data(), sc_after.data(), sc_before.size() * sizeof(double)) == 0);
            CHECK(std::memcmp(lbl_before.data(), lbl_after.data(), lbl_before.size() * sizeof(int32_t)) == 0);
            CHECK(std::memcmp(&sum_before, &sum_after, sizeof(sum_before)) == 0);

            // Re-stage and attempt commit with accepted=1 BUT residual > tol -> MUST rollback!
            CHECK(api->eess_project_and_score(
                      ws, &cfg, y_prev.data(), yp_trial.data(), B_trial.data(), xi_trial.data(),
                      nullptr, 1.0e-4, 1.0e-6, nullptr, wrms_scores.data(), &stage_sum, &w) ==
                  MOSAIC_OK);
            CHECK(api->eess_commit_or_rollback(ws, 1, 2.5, 1.0, yp_trial.data(), 1, &rej_sum, &w) ==
                  MOSAIC_OK);
            CHECK(rej_sum.generation == sum_before.generation);

            // Re-stage and commit with accepted=1, residual <= tol, AND predictor drift transport.
            CHECK(api->eess_project_and_score(
                      ws, &cfg, y_prev.data(), yp_trial.data(), B_trial.data(), xi_trial.data(),
                      nullptr, 1.0e-4, 1.0e-6, y_cands.data(), wrms_scores.data(), &stage_sum,
                      &w) == MOSAIC_OK);
            auto yp_drifted = yp_trial;
            for (std::size_t i = 0; i < n; ++i) yp_drifted[i] += 0.03;

            mosaic_eess_schedule_summary acc_sum{};
            CHECK(api->eess_commit_or_rollback(ws, 1, 0.25, 1.0, yp_drifted.data(), 1, &acc_sum,
                                               &w) == MOSAIC_OK);
            CHECK(acc_sum.generation == sum_before.generation + 1);
            CHECK(acc_sum.committed_count == sum_before.committed_count + 1);
            CHECK(acc_sum.is_homotopy_equivalence_claim == 0);

            std::vector<double> Q_comm(n * d), yp_comm(n), xi_comm(m * d), sc_comm(m);
            std::vector<int32_t> lbl_comm(m);
            CHECK(api->eess_get_committed_snapshot(ws, Q_comm.data(), yp_comm.data(),
                                                   xi_comm.data(), sc_comm.data(), lbl_comm.data(),
                                                   &sum_after, &w) == MOSAIC_OK);
            CHECK(check_orthonormality(Q_comm, n, d) <= 1.0e-12);
            // Pairwise distances in reduced coordinates MUST be invariant under predictor drift transport!
            double max_dist_diff = 0.0;
            for (std::size_t a = 0; a < m; ++a) {
                for (std::size_t b = a + 1; b < m; ++b) {
                    double d0_sq = 0.0, d1_sq = 0.0;
                    for (std::size_t j = 0; j < d; ++j) {
                        const double e0 = xi_trial[a * d + j] - xi_trial[b * d + j];
                        const double e1 = xi_comm[a * d + j] - xi_comm[b * d + j];
                        d0_sq += e0 * e0;
                        d1_sq += e1 * e1;
                    }
                    max_dist_diff = std::max(max_dist_diff, std::fabs(std::sqrt(d0_sq) - std::sqrt(d1_sq)));
                }
            }
            CHECK(max_dist_diff <= 1.0e-12);

            // Round-trip projection check using eess_project_vectors on committed basis.
            std::vector<double> y_proj_in(m * n);
            for (std::size_t k = 0; k < m; ++k) {
                for (std::size_t i = 0; i < n; ++i) {
                    double v = yp_comm[i];
                    for (std::size_t j = 0; j < d; ++j) {
                        v += Q_comm[j * n + i] * xi_comm[k * d + j];
                    }
                    y_proj_in[k * n + i] = v;
                }
            }
            std::vector<double> xi_proj_out(m * d, 0.0);
            double ortho_check = 1.0;
            CHECK(api->eess_project_vectors(ws, n, d, yp_comm.data(), y_proj_in.data(), m,
                                            xi_proj_out.data(), &ortho_check, &w) == MOSAIC_OK);
            CHECK(ortho_check <= 1.0e-12);
            double max_xi_err = 0.0;
            for (std::size_t t = 0; t < m * d; ++t) {
                max_xi_err = std::max(max_xi_err, std::fabs(xi_proj_out[t] - xi_comm[t]));
            }
            CHECK(max_xi_err <= 1.0e-12);
        }

        // Odd dim check for Brusselator 1D EESS must fail with MOSAIC_INVALID_ARGUMENT.
        mosaic_eess_config odd_cfg{};
        odd_cfg.dim = static_cast<int32_t>(n - 1);
        odd_cfg.basis_dim = 2;
        odd_cfg.n_samples = 2;
        odd_cfg.capacity = 8;
        odd_cfg.model_id = MOSAIC_EESS_MODEL_BRUSSELATOR_1D;
        odd_cfg.radius = 0.1;
        odd_cfg.h = 1.0e-4;
        odd_cfg.tol = 1.0;
        odd_cfg.bparams = bparams;
        mosaic_eess_schedule_summary dummy_s{};
        mosaic_work_counters dw{};
        CHECK(api->eess_init_committed(ws, &odd_cfg, y_prev.data(), y_prev.data(), y_prev.data(),
                                       &dummy_s, &dw) == MOSAIC_INVALID_ARGUMENT);
        std::printf("[eess] n=%zu d=2,3,4 rollback_zero_leak=1 transport_invariant=1 PASS\n", n);
    }

    // =========================================================================
    // 4. VectorMultiLaneHomotopy tests (M10R-N04-A2)
    // =========================================================================
    for (std::size_t n : dims) {
        // 4a. Derivative policy gate: Lane 0 and Lane 1 MUST refuse MOSAIC_DERIV_FORBIDDEN.
        {
            std::vector<double> y0(n, -0.5), y1(n, 0.0);
            mosaic_homotopy_result res{};
            for (int lane : {MOSAIC_HOMOTOPY_REGULAR_NEWTON, MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD}) {
                mosaic_homotopy_config cfg{};
                cfg.lane = lane;
                cfg.model_id = MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD;
                cfg.dim = static_cast<int32_t>(n);
                cfg.max_steps = 40;
                cfg.max_corrector_iters = 20;
                cfg.derivative_policy = MOSAIC_DERIV_FORBIDDEN;
                cfg.ds = 0.08;
                cfg.lambda_start = 0.25;
                cfg.lambda_target = 0.25;
                cfg.eps = 0.05;
                cfg.tol = 1.0e-11;
                mosaic_work_counters w{};
                CHECK(api->homotopy_continue(ws, &cfg, y0.data(), y1.data(), &res, &w) ==
                      MOSAIC_PERMISSION_DENIED);
                CHECK(w.jacobian_evals == 0 && w.jvp_evals == 0 && w.fd_rhs_evals == 0 &&
                      w.rhs_evals == 0 && w.linear_solves == 0 && w.cuda_kernel_launches == 0);
            }
        }

        // 4b. Lane 0: Regular damped Newton continuation on negative branch (0.25 -> 0.09).
        {
            std::vector<double> y0(n, -0.5), y_final(n, 0.0), f_chk(n);
            mosaic_homotopy_config cfg{};
            cfg.lane = MOSAIC_HOMOTOPY_REGULAR_NEWTON;
            cfg.model_id = MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD;
            cfg.dim = static_cast<int32_t>(n);
            cfg.max_steps = 64;
            cfg.max_corrector_iters = 25;
            cfg.derivative_policy = MOSAIC_DERIV_PROVIDED_ONLY;
            cfg.ds = 0.04;
            cfg.lambda_start = 0.25;
            cfg.lambda_target = 0.09;
            cfg.eps = 0.05;
            cfg.tol = 1.0e-11;
            mosaic_homotopy_result res{};
            mosaic_work_counters w{};
            CHECK(api->homotopy_continue(ws, &cfg, y0.data(), y_final.data(), &res, &w) ==
                  MOSAIC_OK);
            CHECK(res.reached_target == 1);
            CHECK(res.max_residual <= 1.0e-11);
            CHECK(w.jacobian_evals > 0 && w.linear_solves > 0 && w.residual_evals > 0);
            coupled_fold_rhs_cpu(n, y_final.data(), res.lambda_final, cfg.eps, f_chk.data());
            double max_f = 0.0;
            for (double v : f_chk) max_f = std::max(max_f, std::fabs(v));
            CHECK(max_f <= 1.0e-11);
            CHECK(std::fabs(res.lambda_final - cfg.lambda_target) <= 1.0e-12);
            std::printf("[homotopy_lane0] n=%zu steps=%d max_f=%.3e jac=%llu solves=%llu\n",
                        n, res.steps_taken, max_f,
                        static_cast<unsigned long long>(w.jacobian_evals),
                        static_cast<unsigned long long>(w.linear_solves));
        }

        // 4c. Lane 1: Pseudo-arclength continuation AROUND the simple-fold turning point!
        {
            std::vector<double> y0(n, 0.0), y_final(n, 0.0), f_chk(n);
            for (std::size_t i = 0; i < n; ++i) {
                const double x = (static_cast<double>(i) + 0.5) / static_cast<double>(n);
                y0[i] = -0.5 + 0.02 * std::cos(kPi * x);
            }
            mosaic_homotopy_config cfg{};
            cfg.lane = MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD;
            cfg.model_id = MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD;
            cfg.dim = static_cast<int32_t>(n);
            cfg.max_steps = 128;
            cfg.max_corrector_iters = 25;
            cfg.derivative_policy = MOSAIC_DERIV_PROVIDED_ONLY;
            cfg.ds = 0.08;
            cfg.lambda_start = 0.25;
            cfg.lambda_target = 0.25;
            cfg.eps = 0.05;
            cfg.tol = 1.0e-11;
            mosaic_homotopy_result res{};
            mosaic_work_counters w{};
            CHECK(api->homotopy_continue(ws, &cfg, y0.data(), y_final.data(), &res, &w) ==
                  MOSAIC_OK);
            CHECK(res.turning_point_detected == 1);
            CHECK(res.reached_target == 1);
            CHECK(res.dlambda_ds_initial < 0.0);
            CHECK(res.dlambda_ds_final > 0.0);
            CHECK(res.min_alignment > 0.9);
            CHECK(res.max_residual <= 1.0e-11);
            CHECK(y_final[0] > 0.2 && y_final[n / 2] > 0.2 && y_final[n - 1] > 0.2);
            for (double yi : y_final) CHECK(yi > 0.2);
            CHECK(w.jacobian_evals > 0 && w.linear_solves > 0 && w.residual_evals > 0);
            coupled_fold_rhs_cpu(n, y_final.data(), res.lambda_final, cfg.eps, f_chk.data());
            double max_f = 0.0;
            for (double v : f_chk) max_f = std::max(max_f, std::fabs(v));
            CHECK(max_f <= 1.0e-11);
            std::printf("[homotopy_lane1_fold] n=%zu steps=%d dl_init=%.4f dl_final=%.4f "
                        "min_align=%.4f lam_end=%.4f max_f=%.3e y_mid=%.4f\n",
                        n, res.steps_taken, res.dlambda_ds_initial, res.dlambda_ds_final,
                        res.min_alignment, res.lambda_final, max_f, y_final[n / 2]);
        }

        // 4d. Lane 2: FUNCTION_ONLY under MOSAIC_DERIV_FORBIDDEN (zero derivative counters!).
        {
            std::vector<double> y0(n, -0.5), y_final(n, 0.0), f_chk(n);
            mosaic_homotopy_config cfg{};
            cfg.lane = MOSAIC_HOMOTOPY_FUNCTION_ONLY;
            cfg.model_id = MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD;
            cfg.dim = static_cast<int32_t>(n);
            cfg.max_steps = 64;
            cfg.max_corrector_iters = 48;
            cfg.derivative_policy = MOSAIC_DERIV_FORBIDDEN;
            cfg.ds = 0.04;
            cfg.lambda_start = 0.25;
            cfg.lambda_target = 0.09;
            cfg.eps = 0.05;
            cfg.tol = 1.0e-11;
            mosaic_homotopy_result res{};
            mosaic_work_counters w{};
            CHECK(api->homotopy_continue(ws, &cfg, y0.data(), y_final.data(), &res, &w) ==
                  MOSAIC_OK);
            CHECK(res.reached_target == 1);
            CHECK(res.max_residual <= 1.0e-11);
            CHECK(w.jacobian_evals == 0);
            CHECK(w.jvp_evals == 0);
            CHECK(w.fd_rhs_evals == 0);
            CHECK(w.linear_solves == 0);
            CHECK(w.linear_factorizations == 0);
            CHECK(w.rhs_evals > 0 && w.residual_evals > 0);
            coupled_fold_rhs_cpu(n, y_final.data(), res.lambda_final, cfg.eps, f_chk.data());
            double max_f = 0.0;
            for (double v : f_chk) max_f = std::max(max_f, std::fabs(v));
            CHECK(max_f <= 1.0e-11);
            std::printf("[homotopy_lane2_f_only] n=%zu steps=%d max_f=%.3e rhs=%llu jac=0 jvp=0 fd=0\n",
                        n, res.steps_taken, max_f, static_cast<unsigned long long>(w.rhs_evals));
        }
    }

    // Also test Lane 0 and Lane 1 on Brusselator 1D continuation in B (n = 512 and dim = 2),
    // verifying F1 boundary df/dB = u + coeff/A (and +2*coeff/A for n_blocks=1) and fast Newton!
    for (std::size_t n_b : {std::size_t{2}, std::size_t{512}}) {
        const mosaic_brusselator_params bp{0.02, 1.0, 2.0};
        auto y0 = make_brusselator_ic(n_b, bp.A, bp.B);
        std::vector<double> y_final(n_b, 0.0), f_chk(n_b);
        mosaic_homotopy_config cfg{};
        cfg.lane = MOSAIC_HOMOTOPY_REGULAR_NEWTON;
        cfg.model_id = MOSAIC_HOMOTOPY_MODEL_BRUSSELATOR_1D;
        cfg.dim = static_cast<int32_t>(n_b);
        cfg.max_steps = 32;
        cfg.max_corrector_iters = 20;
        cfg.derivative_policy = MOSAIC_DERIV_PROVIDED_ONLY;
        cfg.ds = 0.25;
        cfg.lambda_start = 2.0;
        cfg.lambda_target = 3.0;
        cfg.tol = 1.0e-11;
        cfg.bparams = bp;
        mosaic_homotopy_result res{};
        mosaic_work_counters w{};
        CHECK(api->homotopy_continue(ws, &cfg, y0.data(), y_final.data(), &res, &w) == MOSAIC_OK);
        CHECK(res.reached_target == 1);
        CHECK(res.max_residual <= 1.0e-11);
        mosaic_brusselator_params bp_end{bp.alpha, bp.A, res.lambda_final};
        brusselator_rhs_cpu(n_b, y_final.data(), bp_end, f_chk.data());
        double max_f = 0.0;
        for (double v : f_chk) max_f = std::max(max_f, std::fabs(v));
        CHECK(max_f <= 1.0e-11);

        // F1: Verify Lane 1 pseudo-arclength continuation on Brusselator 1D converges fast.
        mosaic_homotopy_config cfg1 = cfg;
        cfg1.lane = MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD;
        cfg1.ds = 0.25;
        mosaic_homotopy_result res1{};
        mosaic_work_counters w1{};
        std::vector<double> y_final1(n_b, 0.0);
        CHECK(api->homotopy_continue(ws, &cfg1, y0.data(), y_final1.data(), &res1, &w1) ==
              MOSAIC_OK);
        CHECK(res1.reached_target == 1);
        CHECK(res1.max_residual <= 1.0e-11);
        CHECK(res1.min_alignment > 0.9);
        CHECK(w1.newton_iterations <= static_cast<uint64_t>(res1.steps_taken) * 6u + 6u);
        mosaic_brusselator_params bp_end1{bp.alpha, bp.A, res1.lambda_final};
        brusselator_rhs_cpu(n_b, y_final1.data(), bp_end1, f_chk.data());
        double max_f1 = 0.0;
        for (double v : f_chk) max_f1 = std::max(max_f1, std::fabs(v));
        CHECK(max_f1 <= 1.0e-11);

        // Central finite-difference check of analytical boundary df/dB = u + coeff/A (or +2*coeff/A).
        const double eps_b = 1.0e-6;
        const std::size_t n_blocks = n_b / 2;
        const double dx = 1.0 / static_cast<double>(n_blocks + 1);
        const double coeff = bp.alpha / (dx * dx);
        std::vector<double> fp(n_b), fm(n_b);
        mosaic_brusselator_params bpp{bp.alpha, bp.A, res1.lambda_final + eps_b};
        mosaic_brusselator_params bpm{bp.alpha, bp.A, res1.lambda_final - eps_b};
        brusselator_rhs_cpu(n_b, y_final1.data(), bpp, fp.data());
        brusselator_rhs_cpu(n_b, y_final1.data(), bpm, fm.data());
        for (std::size_t cell = 0; cell < n_blocks; ++cell) {
            const double u = y_final1[2 * cell];
            const double fd_v = (fp[2 * cell + 1] - fm[2 * cell + 1]) / (2.0 * eps_b);
            double an_v = u;
            if (cell == 0) an_v += coeff / bp.A;
            if (cell + 1 == n_blocks) an_v += coeff / bp.A;
            CHECK(std::fabs(fd_v - an_v) <= 1.0e-7 * std::max(1.0, std::fabs(an_v)));
        }
        std::printf("[homotopy_brusselator] n=%zu lane0_max_f=%.3e lane1_steps=%d "
                    "lane1_newt=%llu lane1_B_end=%.3f lane1_max_f=%.3e\n",
                    n_b, max_f, res1.steps_taken,
                    static_cast<unsigned long long>(w1.newton_iterations),
                    res1.lambda_final, max_f1);
    }

    // F1/F5: Brusselator 1D Lane 2 (FUNCTION_ONLY, MOSAIC_DERIV_FORBIDDEN).
    {
        const std::size_t n_b = 64;
        const mosaic_brusselator_params bp{1.0e-4, 1.0, 2.0};
        auto y0 = make_brusselator_ic(n_b, bp.A, bp.B);
        std::vector<double> y_final(n_b, 0.0), f_chk(n_b);
        mosaic_homotopy_config cfg{};
        cfg.lane = MOSAIC_HOMOTOPY_FUNCTION_ONLY;
        cfg.model_id = MOSAIC_HOMOTOPY_MODEL_BRUSSELATOR_1D;
        cfg.dim = static_cast<int32_t>(n_b);
        cfg.max_steps = 16;
        cfg.max_corrector_iters = 64;
        cfg.derivative_policy = MOSAIC_DERIV_FORBIDDEN;
        cfg.ds = 0.05;
        cfg.lambda_start = 2.0;
        cfg.lambda_target = 2.1;
        cfg.tol = 1.0e-11;
        cfg.bparams = bp;
        mosaic_homotopy_result res{};
        mosaic_work_counters w{};
        const mosaic_status rc = api->homotopy_continue(ws, &cfg, y0.data(), y_final.data(), &res, &w);
        CHECK(w.jacobian_evals == 0 && w.jvp_evals == 0 && w.fd_rhs_evals == 0 &&
              w.linear_solves == 0 && w.linear_factorizations == 0);
        if (rc == MOSAIC_OK) {
            CHECK(res.reached_target == 1 && res.max_residual <= cfg.tol);
            mosaic_brusselator_params bp_end{bp.alpha, bp.A, res.lambda_final};
            brusselator_rhs_cpu(n_b, y_final.data(), bp_end, f_chk.data());
            for (double v : f_chk) CHECK(std::fabs(v) <= cfg.tol);
        } else {
            CHECK(rc == MOSAIC_NUMERICAL_FAILURE && w.fallbacks >= 1u);
        }
    }

    // F4/F5: Turning-point detection robustness, singular fold, dim=2 coupled fold, odd dim, NaN/Inf/zero-tol.
    {
        const std::size_t n = 64;
        std::vector<double> y0(n, -0.5), y_out(n, 0.0);
        mosaic_homotopy_result res{};
        mosaic_work_counters w{};
        mosaic_homotopy_config cfg{};
        cfg.lane = MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD;
        cfg.model_id = MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD;
        cfg.dim = static_cast<int32_t>(n);
        cfg.max_steps = 128;
        cfg.max_corrector_iters = 25;
        cfg.derivative_policy = MOSAIC_DERIV_PROVIDED_ONLY;
        cfg.ds = 0.05;
        cfg.lambda_start = 0.25;
        cfg.lambda_target = 0.25;
        cfg.eps = 0.05;
        cfg.tol = 1.0e-11;
        CHECK(api->homotopy_continue(ws, &cfg, y0.data(), y_out.data(), &res, &w) == MOSAIC_OK);
        CHECK(res.turning_point_detected == 1 && res.dlambda_ds_initial < 0.0 &&
              res.dlambda_ds_final > 0.0 && res.min_alignment > 0.9);
        for (double yi : y_out) CHECK(yi > 0.2);

        std::vector<double> y_zero(n, 0.0);
        mosaic_homotopy_config cfg_sing = cfg;
        cfg_sing.lane = MOSAIC_HOMOTOPY_REGULAR_NEWTON;
        cfg_sing.lambda_start = 0.0;
        cfg_sing.lambda_target = -0.05;
        cfg_sing.ds = 0.01;
        w = {};
        CHECK(api->homotopy_continue(ws, &cfg_sing, y_zero.data(), y_out.data(), &res, &w) ==
              MOSAIC_NUMERICAL_FAILURE);
        CHECK(w.fallbacks >= 1u);

        for (int lane : {MOSAIC_HOMOTOPY_REGULAR_NEWTON, MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD,
                         MOSAIC_HOMOTOPY_FUNCTION_ONLY}) {
            std::vector<double> y2{-0.5, -0.5}, y2o(2, 0.0);
            mosaic_homotopy_config c2 = cfg;
            c2.lane = lane;
            c2.dim = 2;
            c2.derivative_policy = (lane == MOSAIC_HOMOTOPY_FUNCTION_ONLY)
                                       ? MOSAIC_DERIV_FORBIDDEN
                                       : MOSAIC_DERIV_PROVIDED_ONLY;
            c2.lambda_target = (lane == MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD) ? 0.25 : 0.09;
            c2.ds = (lane == MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD) ? 0.08 : 0.04;
            c2.max_corrector_iters = 48;
            w = {};
            CHECK(api->homotopy_continue(ws, &c2, y2.data(), y2o.data(), &res, &w) == MOSAIC_OK);
            CHECK(res.reached_target == 1 && res.max_residual <= 1.0e-11);
            if (lane == MOSAIC_HOMOTOPY_FUNCTION_ONLY) {
                CHECK(w.jacobian_evals == 0 && w.jvp_evals == 0 && w.fd_rhs_evals == 0);
            }
            if (lane == MOSAIC_HOMOTOPY_PSEUDO_ARCLENGTH_FOLD) {
                CHECK(res.turning_point_detected == 1 && y2o[0] > 0.2 && y2o[1] > 0.2);
            }
        }

        mosaic_homotopy_config cbad = cfg;
        cbad.model_id = MOSAIC_HOMOTOPY_MODEL_BRUSSELATOR_1D;
        cbad.dim = 5;
        cbad.bparams = bparams;
        CHECK(api->homotopy_continue(ws, &cbad, y0.data(), y_out.data(), &res, &w) ==
              MOSAIC_INVALID_ARGUMENT);
        cbad = cfg;
        cbad.tol = 0.0;
        CHECK(api->homotopy_continue(ws, &cbad, y0.data(), y_out.data(), &res, &w) ==
              MOSAIC_INVALID_ARGUMENT);
        auto y_nan = y0;
        y_nan[0] = std::numeric_limits<double>::quiet_NaN();
        CHECK(api->homotopy_continue(ws, &cfg, y_nan.data(), y_out.data(), &res, &w) ==
              MOSAIC_INVALID_ARGUMENT);
        auto y_inf = y0;
        y_inf[1] = std::numeric_limits<double>::infinity();
        CHECK(api->homotopy_continue(ws, &cfg, y_inf.data(), y_out.data(), &res, &w) ==
              MOSAIC_INVALID_ARGUMENT);
        cbad = cfg;
        cbad.model_id = MOSAIC_HOMOTOPY_MODEL_BRUSSELATOR_1D;
        cbad.bparams = {0.02, 1.0, 0.0};
        CHECK(api->homotopy_continue(ws, &cbad, y0.data(), y_out.data(), &res, &w) ==
              MOSAIC_INVALID_ARGUMENT);
    }

    // =========================================================================
    // 5. RankROnlineAdapter tests (M10R-N04-A3)
    // =========================================================================
    for (std::size_t n : dims) {
        const double h = 1.0e-2;
        std::vector<double> k_diag(n), d0(n), y_prev(n);
        for (std::size_t i = 0; i < n; ++i) {
            k_diag[i] = 10.0 + 90.0 * static_cast<double>(i % 7) / 6.0;
            // Intentionally mis-scaled base preconditioner D0 (true operator is I + h * K).
            d0[i] = 0.65 * (1.0 + h * k_diag[i]);
            y_prev[i] = 1.0 + 0.1 * std::sin(static_cast<double>(i + 1) * kPi / static_cast<double>(n));
        }

        for (int32_t rank : {1, 2, 4}) {
            mosaic_adapter_config cfg{};
            cfg.dim = static_cast<int32_t>(n);
            cfg.max_rank = rank;
            cfg.model_id = MOSAIC_ADAPTER_MODEL_DIAG_STIFF;
            cfg.factor_norm_cap = 8.0;
            cfg.min_pivot_tol = 1.0e-3;
            cfg.h = h;
            cfg.tol = 1.0e-6;

            mosaic_work_counters w{};
            CHECK(api->adapter_reset(ws, &cfg, d0.data(), &w) == MOSAIC_OK);

            // Cold start proposal (U = V = 0, active_rank = 0).
            std::vector<double> y_cold(n, 0.0);
            mosaic_adapter_stats st_cold{};
            CHECK(api->adapter_propose_and_certify(ws, y_prev.data(), k_diag.data(), nullptr,
                                                   y_cold.data(), &st_cold, &w) == MOSAIC_OK);
            CHECK(st_cold.updates == 0 && st_cold.rollbacks == 0 && st_cold.active_rank == 0);
            const double cold_res = st_cold.max_residual;

            // Train from valid accepted secant pairs (s, (I + h*K) s) with rank orthogonal modes.
            mosaic_adapter_stats st_upd{};
            for (int r = 0; r < rank; ++r) {
                std::vector<double> s(n), y_sec(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const double mode = std::cos(static_cast<double>(r + 1) * kPi *
                                                 static_cast<double>(i + 1) / static_cast<double>(n + 1));
                    s[i] = (r == 0) ? (y_prev[i] * h * k_diag[i]) : mode;
                    y_sec[i] = (1.0 + h * k_diag[i]) * s[i];
                }
                CHECK(api->adapter_update_secant(ws, static_cast<uint64_t>(r + 1), s.data(),
                                                 y_sec.data(), 1.0f, &st_upd, &w) == MOSAIC_OK);
            }
            CHECK(st_upd.updates >= 1u);
            CHECK(st_upd.active_rank >= 1u && st_upd.active_rank <= static_cast<uint32_t>(rank));

            // Adapted proposal must strictly improve (or stay safe within bound) on FP64 residual.
            std::vector<double> y_adapt(n, 0.0);
            mosaic_adapter_stats st_adapt{};
            CHECK(api->adapter_propose_and_certify(ws, y_prev.data(), k_diag.data(), nullptr,
                                                   y_adapt.data(), &st_adapt, &w) == MOSAIC_OK);
            CHECK(st_adapt.max_residual <= cold_res * 1.0001);
            CHECK(st_adapt.max_residual < cold_res * 0.5);

            // Adversarial secant injections through safe production API (adapter_write_factors_unchecked removed in F3).
            std::vector<double> s_base(n, 1.0), y_base(n);
            for (std::size_t i = 0; i < n; ++i) y_base[i] = (1.0 + h * k_diag[i]) * s_base[i];

            uint64_t prev_rb = st_upd.rollbacks;
            uint64_t step_id = 100;
            auto inject_bad_secant = [&](const std::vector<double> &sb,
                                         const std::vector<double> &yb,
                                         float eta_val = 1.0f) {
                mosaic_adapter_stats st_bad{};
                const uint64_t res_before = w.residual_evals;
                CHECK(api->adapter_update_secant(ws, step_id++, sb.data(), yb.data(), eta_val,
                                                 &st_bad, &w) == MOSAIC_OK);
                if (!st_bad.abstained) {
                    CHECK(w.residual_evals == res_before + 1u);
                    CHECK(st_bad.rollbacks == prev_rb + 1u);
                    prev_rb = st_bad.rollbacks;
                } else {
                    CHECK(st_bad.abstains >= 1u);
                }
            };
            {
                auto sb = s_base; sb[n / 2] = std::numeric_limits<double>::quiet_NaN();
                inject_bad_secant(sb, y_base);
            }
            {
                auto yb = y_base; yb[0] = std::numeric_limits<double>::infinity();
                inject_bad_secant(s_base, yb);
            }
            {
                auto yb = y_base; for (double &v : yb) v *= 1.0e6;
                inject_bad_secant(s_base, yb);
            }
            // Fresh reset to test sign-flip, zero/tiny s, streak >= 3 abstention, and duplicate step.
            CHECK(api->adapter_reset(ws, &cfg, d0.data(), &w) == MOSAIC_OK);
            prev_rb = 0;
            {
                auto yb = y_base; for (double &v : yb) v = -v;
                inject_bad_secant(s_base, yb);
            }
            {
                std::vector<double> s_zero(n, 0.0);
                inject_bad_secant(s_zero, y_base);
            }
            {
                std::vector<double> s_tiny(n, 1.0e-15 / std::sqrt(static_cast<double>(n)));
                inject_bad_secant(s_tiny, y_base);
            }
            {
                mosaic_adapter_stats st_abs{};
                CHECK(api->adapter_update_secant(ws, step_id++, s_base.data(), y_base.data(),
                                                 1.0f, &st_abs, &w) == MOSAIC_OK);
                CHECK(st_abs.abstained == 1 && st_abs.abstains == 1u && st_abs.streak == 3u);
                mosaic_adapter_stats st_dup{};
                CHECK(api->adapter_update_secant(ws, step_id - 1u, s_base.data(), y_base.data(),
                                                 1.0f, &st_dup, &w) == MOSAIC_OK);
                CHECK(st_dup.abstained == 0 && st_dup.abstains == 1u && st_dup.rollbacks == 3u);
            }
            CHECK(api->adapter_reset(ws, &cfg, d0.data(), &w) == MOSAIC_OK);
            prev_rb = 0;
            inject_bad_secant(s_base, y_base, 0.0f);
            inject_bad_secant(s_base, y_base, -0.5f);
            inject_bad_secant(s_base, y_base, 1.5f);
            CHECK(api->adapter_reset(ws, &cfg, d0.data(), &w) == MOSAIC_OK);
            prev_rb = 0;
            inject_bad_secant(s_base, y_base, std::numeric_limits<float>::quiet_NaN());

            // Collinear duplicate secant pair after a valid update must never cause false acceptance or NaN.
            CHECK(api->adapter_reset(ws, &cfg, d0.data(), &w) == MOSAIC_OK);
            {
                mosaic_adapter_stats st1{}, st2{}, stp{};
                CHECK(api->adapter_update_secant(ws, 1, s_base.data(), y_base.data(), 1.0f,
                                                 &st1, &w) == MOSAIC_OK);
                CHECK(st1.updates == 1u);
                auto s_dup = s_base;
                auto y_dup = y_base;
                for (std::size_t i = 0; i < n; ++i) { s_dup[i] *= 2.0; y_dup[i] *= 2.0; }
                CHECK(api->adapter_update_secant(ws, 2, s_dup.data(), y_dup.data(), 1.0f,
                                                 &st2, &w) == MOSAIC_OK);
                std::vector<double> y_out(n, 0.0);
                CHECK(api->adapter_propose_and_certify(ws, y_prev.data(), k_diag.data(), nullptr,
                                                       y_out.data(), &stp, &w) == MOSAIC_OK);
                for (double v : y_out) CHECK(std::isfinite(v));
                if (stp.accepted) {
                    double max_r_cpu = 0.0;
                    for (std::size_t i = 0; i < n; ++i) {
                        max_r_cpu = std::max(max_r_cpu,
                                             std::fabs((y_out[i] - y_prev[i]) + h * k_diag[i] * y_out[i]));
                    }
                    CHECK(max_r_cpu <= cfg.tol);
                }
            }

            // Adversarial proposal overrides: NaN, +Inf, 1e6, wrong-sign MUST have accepted == 0!
            CHECK(api->adapter_reset(ws, &cfg, d0.data(), &w) == MOSAIC_OK);
            for (double bad_val : {std::numeric_limits<double>::quiet_NaN(),
                                   std::numeric_limits<double>::infinity(),
                                   1.0e6, 5.0}) {
                std::vector<double> prop(n, bad_val);
                std::vector<double> y_out(n, 0.0);
                mosaic_adapter_stats st_ov{};
                CHECK(api->adapter_propose_and_certify(ws, y_prev.data(), k_diag.data(),
                                                       prop.data(), y_out.data(), &st_ov, &w) ==
                      MOSAIC_OK);
                CHECK(st_ov.accepted == 0);
            }
        }
        std::printf("[online_adapter] n=%zu ranks=1,2,4 improved=1 zero_false_accept=1 PASS\n", n);
    }

    // Also test Brusselator 1D valid secant update + non-override propose_smw + FP64 residual gate.
    {
        const std::size_t n = 512;
        const double h = 1.0e-3;
        auto y_prev = make_brusselator_ic(n, bparams.A, bparams.B);
        std::vector<double> d0(n, 1.0);
        mosaic_adapter_config cfg{};
        cfg.dim = static_cast<int32_t>(n);
        cfg.max_rank = 2;
        cfg.model_id = MOSAIC_ADAPTER_MODEL_BRUSSELATOR_1D;
        cfg.factor_norm_cap = 8.0;
        cfg.min_pivot_tol = 1.0e-3;
        cfg.h = h;
        cfg.tol = 1.0e-10;
        cfg.bparams = bparams;
        mosaic_work_counters w{};
        CHECK(api->adapter_reset(ws, &cfg, d0.data(), &w) == MOSAIC_OK);
        std::vector<double> s(n), y_sec(n), y_out(n, 0.0), f_out(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            s[i] = 0.01 * std::sin(static_cast<double>(i + 1) * kPi / static_cast<double>(n + 1));
            y_sec[i] = 1.2 * s[i];
        }
        mosaic_adapter_stats st_u{}, st_p{}, st_ov{};
        CHECK(api->adapter_update_secant(ws, 1, s.data(), y_sec.data(), 1.0f, &st_u, &w) == MOSAIC_OK);
        CHECK(st_u.updates == 1u);
        CHECK(api->adapter_propose_and_certify(ws, y_prev.data(), nullptr, nullptr,
                                               y_out.data(), &st_p, &w) == MOSAIC_OK);
        brusselator_rhs_cpu(n, y_out.data(), bparams, f_out.data());
        double max_r_cpu = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            max_r_cpu = std::max(max_r_cpu, std::fabs((y_out[i] - y_prev[i]) - h * f_out[i]));
        }
        CHECK(std::fabs(st_p.max_residual - max_r_cpu) <= 1.0e-12 * std::max(1.0, max_r_cpu));
        if (st_p.accepted) CHECK(max_r_cpu <= cfg.tol);

        std::vector<double> bad_prop(n, 1.0e6);
        CHECK(api->adapter_propose_and_certify(ws, y_prev.data(), nullptr, bad_prop.data(),
                                               y_out.data(), &st_ov, &w) == MOSAIC_OK);
        CHECK(st_ov.accepted == 0);
        auto bad_cfg = cfg;
        bad_cfg.bparams.B = 0.0;
        CHECK(api->adapter_reset(ws, &bad_cfg, d0.data(), &w) == MOSAIC_INVALID_ARGUMENT);
    }

    // F2 + F5: EESS staging-leak regression, collinear/zero basis, NaN/Inf/zero-tol, dim=2, dim>max_dim, overflow transport.
    {
        const std::size_t n = 64, d = 2, m = 4;
        const auto yp = make_brusselator_ic(n, bparams.A, bparams.B);
        const auto B_ok = make_basis_raw(n, d);
        const auto xi_ok = make_ring_cloud(m, d);
        mosaic_eess_config cfg{};
        cfg.dim = static_cast<int32_t>(n);
        cfg.basis_dim = static_cast<int32_t>(d);
        cfg.n_samples = static_cast<int32_t>(m);
        cfg.capacity = 16;
        cfg.model_id = MOSAIC_EESS_MODEL_BRUSSELATOR_1D;
        cfg.radius = 0.025;
        cfg.h = 1.0e-4;
        cfg.tol = 1.0;
        cfg.bparams = bparams;

        mosaic_eess_schedule_summary s0{}, stg{}, s_after{};
        mosaic_work_counters w{};
        CHECK(api->eess_init_committed(ws, &cfg, yp.data(), B_ok.data(), xi_ok.data(), &s0, &w) ==
              MOSAIC_OK);
        std::vector<double> Q0(n * d), yp0(n), xi0(m * d), sc0(m);
        std::vector<int32_t> lbl0(m);
        CHECK(api->eess_get_committed_snapshot(ws, Q0.data(), yp0.data(), xi0.data(), sc0.data(),
                                               lbl0.data(), &s0, &w) == MOSAIC_OK);

        auto B_tr = B_ok;
        for (double &v : B_tr) v *= -0.7;
        auto yp_tr = yp;
        yp_tr[0] += 0.1;
        std::vector<double> wscores(m, 0.0);
        CHECK(api->eess_project_and_score(ws, &cfg, yp.data(), yp_tr.data(), B_tr.data(),
                                          xi_ok.data(), nullptr, 1.0e-4, 1.0e-6, nullptr,
                                          wscores.data(), &stg, &w) == MOSAIC_OK);

        auto B_col = B_ok;
        std::copy_n(B_ok.data(), n, B_col.data() + n);
        CHECK(api->eess_init_committed(ws, &cfg, yp.data(), B_col.data(), xi_ok.data(), &s_after,
                                       &w) == MOSAIC_NUMERICAL_FAILURE);
        CHECK(api->eess_commit_or_rollback(ws, 1, 0.1, 1.0, yp_tr.data(), 1, &s_after, &w) ==
              MOSAIC_OK);
        std::vector<double> Q1(n * d), yp1(n), xi1(m * d), sc1(m);
        std::vector<int32_t> lbl1(m);
        CHECK(api->eess_get_committed_snapshot(ws, Q1.data(), yp1.data(), xi1.data(), sc1.data(),
                                               lbl1.data(), &s_after, &w) == MOSAIC_OK);
        CHECK(std::memcmp(Q0.data(), Q1.data(), Q0.size() * sizeof(double)) == 0);
        CHECK(std::memcmp(yp0.data(), yp1.data(), yp0.size() * sizeof(double)) == 0);
        CHECK(std::memcmp(xi0.data(), xi1.data(), xi0.size() * sizeof(double)) == 0);
        CHECK(std::memcmp(sc0.data(), sc1.data(), sc0.size() * sizeof(double)) == 0);
        CHECK(std::memcmp(lbl0.data(), lbl1.data(), lbl0.size() * sizeof(int32_t)) == 0);
        CHECK(std::memcmp(&s0, &s_after, sizeof(s0)) == 0);

        std::vector<double> B_zero(n * d, 0.0);
        CHECK(api->eess_init_committed(ws, &cfg, yp.data(), B_zero.data(), xi_ok.data(), &s_after,
                                       &w) == MOSAIC_NUMERICAL_FAILURE);
        CHECK(api->eess_project_and_score(ws, &cfg, yp.data(), yp_tr.data(), B_tr.data(),
                                          xi_ok.data(), nullptr, 1.0e-4, 1.0e-6, nullptr,
                                          wscores.data(), &stg, &w) == MOSAIC_OK);
        std::vector<double> yp_huge(n, std::numeric_limits<double>::max());
        CHECK(api->eess_commit_or_rollback(ws, 1, 0.1, 1.0, yp_huge.data(), 1, &s_after, &w) ==
              MOSAIC_NUMERICAL_FAILURE);
        CHECK(api->eess_get_committed_snapshot(ws, Q1.data(), yp1.data(), xi1.data(), sc1.data(),
                                               lbl1.data(), &s_after, &w) == MOSAIC_OK);
        CHECK(std::memcmp(xi0.data(), xi1.data(), xi0.size() * sizeof(double)) == 0);

        auto yp_nan = yp; yp_nan[0] = std::numeric_limits<double>::quiet_NaN();
        CHECK(api->eess_project_and_score(ws, &cfg, yp_nan.data(), yp.data(), B_ok.data(),
                                          xi_ok.data(), nullptr, 1.0e-4, 1.0e-6, nullptr,
                                          wscores.data(), &stg, &w) == MOSAIC_INVALID_ARGUMENT);
        CHECK(api->eess_project_and_score(ws, &cfg, yp.data(), yp.data(), B_ok.data(),
                                          xi_ok.data(), nullptr, 0.0, 0.0, nullptr,
                                          wscores.data(), &stg, &w) == MOSAIC_INVALID_ARGUMENT);
        auto cbad = cfg; cbad.tol = 0.0;
        CHECK(api->eess_init_committed(ws, &cbad, yp.data(), B_ok.data(), xi_ok.data(), &stg, &w) ==
              MOSAIC_INVALID_ARGUMENT);
        cbad = cfg; cbad.dim = static_cast<int32_t>(MOSAIC_VECTOR_MAX_DIM + 2u);
        CHECK(api->eess_init_committed(ws, &cbad, yp.data(), B_ok.data(), xi_ok.data(), &stg, &w) ==
              MOSAIC_INVALID_ARGUMENT);

        mosaic_eess_config c2 = cfg;
        c2.dim = 2; c2.basis_dim = 2; c2.n_samples = 1;
        std::vector<double> yp2{1.0, 3.0}, B2{1.0, 0.0, 0.0, 1.0}, xi2{0.01, -0.01}, sc2(1);
        CHECK(api->eess_init_committed(ws, &c2, yp2.data(), B2.data(), xi2.data(), &s0, &w) ==
              MOSAIC_OK);
        std::vector<double> y_alias = yp2;
        CHECK(api->eess_project_and_score(ws, &c2, y_alias.data(), yp2.data(), B2.data(),
                                          xi2.data(), nullptr, 1.0e-4, 1.0e-6, y_alias.data(),
                                          sc2.data(), &stg, &w) == MOSAIC_OK);
    }

    // =========================================================================
    // 6. VectorGraphEpoch tests (M10R-N04-A4)
    // =========================================================================
    for (std::size_t n : {std::size_t{512}, std::size_t{2048}, std::size_t{4096}}) {
        std::vector<double> y0(n), k_diag(n);
        for (std::size_t i = 0; i < n; ++i) {
            y0[i] = 1.0 + 0.25 * std::cos(static_cast<double>(i) * kPi / static_cast<double>(n));
            k_diag[i] = 5.0 + 95.0 * static_cast<double>(i % 13) / 12.0;
        }
        mosaic_epoch_config cfg{};
        cfg.dim = static_cast<int32_t>(n);
        cfg.max_attempts = 16;
        cfg.model_id = MOSAIC_EPOCH_MODEL_DIAG_STIFF;
        cfg.t0 = 0.0;
        cfg.h0 = 0.05;
        cfg.atol = 1.0e-3;

        std::vector<double> y_graph(n, 0.0), y_host(n, 0.0);
        mosaic_epoch_stats st_graph{}, st_host{};
        mosaic_work_counters wg{}, wh{};

        cfg.allow_graph = 1;
        CHECK(api->epoch_run(ws, &cfg, y0.data(), k_diag.data(), y_graph.data(), &st_graph, &wg) ==
              MOSAIC_OK);
        CHECK(st_graph.graph_used == 1);
        CHECK(st_graph.host_launches == 1u);
        CHECK(st_graph.attempts == 16u);
        CHECK(st_graph.accepted >= 1u);
        CHECK(st_graph.max_residual <= cfg.atol);
        CHECK(wg.cuda_kernel_launches == 1u);

        cfg.allow_graph = 0;
        CHECK(api->epoch_run(ws, &cfg, y0.data(), k_diag.data(), y_host.data(), &st_host, &wh) ==
              MOSAIC_OK);
        CHECK(st_host.graph_used == 0);
        CHECK(st_host.host_launches == 16u);
        CHECK(wh.cuda_kernel_launches == 16u);

        CHECK(st_graph.attempts == st_host.attempts);
        CHECK(st_graph.accepted == st_host.accepted);
        CHECK(st_graph.accept_mask == st_host.accept_mask);
        CHECK(st_graph.t_final == st_host.t_final);
        CHECK(st_graph.h_final == st_host.h_final);
        double max_diff = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            max_diff = std::max(max_diff, std::fabs(y_graph[i] - y_host[i]));
        }
        CHECK(max_diff == 0.0);  // Exact bit-for-bit parity under --fmad=false!
        CHECK(api->vector_is_pointer_stable(ws) == 1);
        CHECK(api->vector_arena_fingerprint(ws) == fp0);
        std::printf("[graph_epoch] n=%zu attempts=%u accepted=%u mask=0x%x host_launches=%u "
                    "max_diff=%.3e PASS\n",
                    n, st_graph.attempts, st_graph.accepted, st_graph.accept_mask,
                    st_graph.host_launches, max_diff);
    }

    // F5: GraphEpoch edge cases + host-pointer aliasing smoke.
    {
        const std::size_t n = 128;
        std::vector<double> y0(n, 1.0), k_diag(n, 50.0), yg(n), yh(n);
        mosaic_epoch_config cfg{};
        cfg.dim = static_cast<int32_t>(n);
        cfg.model_id = MOSAIC_EPOCH_MODEL_DIAG_STIFF;
        cfg.t0 = 0.0; cfg.h0 = 0.05; cfg.atol = 1.0e-3;

        for (int32_t lim : {1, 5, 16}) {
            mosaic_epoch_stats sg{}, sh{};
            mosaic_work_counters wg{}, wh{};
            cfg.max_attempts = lim; cfg.allow_graph = 1;
            CHECK(api->epoch_run(ws, &cfg, y0.data(), k_diag.data(), yg.data(), &sg, &wg) == MOSAIC_OK);
            CHECK(sg.graph_used == 1 && sg.host_launches == 1u && sg.attempts == static_cast<uint32_t>(lim));
            cfg.allow_graph = 0;
            CHECK(api->epoch_run(ws, &cfg, y0.data(), k_diag.data(), yh.data(), &sh, &wh) == MOSAIC_OK);
            CHECK(sg.accepted == sh.accepted && sg.accept_mask == sh.accept_mask &&
                  sg.t_final == sh.t_final && sg.h_final == sh.h_final &&
                  sg.max_residual == sh.max_residual);
            CHECK(std::memcmp(yg.data(), yh.data(), n * sizeof(double)) == 0);
        }

        mosaic_epoch_stats sr{};
        mosaic_work_counters wr{};
        cfg.max_attempts = 4; cfg.h0 = 10.0; cfg.atol = 1.0e-12; cfg.allow_graph = 1;
        CHECK(api->epoch_run(ws, &cfg, y0.data(), k_diag.data(), yg.data(), &sr, &wr) == MOSAIC_OK);
        CHECK(sr.accepted == 0u && sr.accept_mask == 0u && sr.t_final == 0.0 &&
              sr.h_final == 10.0 / 16.0 && sr.max_residual > cfg.atol);

        cfg.t0 = 1.0e16; cfg.h0 = 1.0; cfg.atol = 1.0;
        CHECK(api->epoch_run(ws, &cfg, y0.data(), k_diag.data(), yg.data(), &sr, &wr) == MOSAIC_OK);
        CHECK(sr.accepted == 0u && sr.accept_mask == 0u && sr.t_final == 1.0e16);

        cfg.t0 = 0.0; cfg.h0 = 0.01; cfg.atol = 1.0e-3;
        cfg.max_attempts = 0;
        CHECK(api->epoch_run(ws, &cfg, y0.data(), k_diag.data(), yg.data(), &sr, &wr) == MOSAIC_INVALID_ARGUMENT);
        cfg.max_attempts = 17;
        CHECK(api->epoch_run(ws, &cfg, y0.data(), k_diag.data(), yg.data(), &sr, &wr) == MOSAIC_INVALID_ARGUMENT);
        cfg.max_attempts = 4; cfg.atol = 0.0;
        CHECK(api->epoch_run(ws, &cfg, y0.data(), k_diag.data(), yg.data(), &sr, &wr) == MOSAIC_INVALID_ARGUMENT);
        cfg.atol = 1.0e-3;
        auto y_bad = y0; y_bad[0] = std::numeric_limits<double>::quiet_NaN();
        CHECK(api->epoch_run(ws, &cfg, y_bad.data(), k_diag.data(), yg.data(), &sr, &wr) == MOSAIC_INVALID_ARGUMENT);
        auto k_bad = k_diag; k_bad[3] = -1.0;
        CHECK(api->epoch_run(ws, &cfg, y0.data(), k_bad.data(), yg.data(), &sr, &wr) == MOSAIC_INVALID_ARGUMENT);

        std::vector<double> y2{1.0, 0.5}, k2{10.0, 20.0};
        cfg.dim = 2; cfg.h0 = 1.0e-3; cfg.atol = 1.0e-2;
        CHECK(api->epoch_run(ws, &cfg, y2.data(), k2.data(), y2.data(), &sr, &wr) == MOSAIC_OK);
        CHECK(sr.attempts == 4u && sr.accepted == 4u && sr.max_residual <= cfg.atol);

        std::vector<double> y_ha{-0.5, -0.5};
        mosaic_homotopy_config ch{};
        ch.lane = MOSAIC_HOMOTOPY_REGULAR_NEWTON;
        ch.model_id = MOSAIC_HOMOTOPY_MODEL_COUPLED_FOLD;
        ch.dim = 2; ch.max_steps = 16; ch.max_corrector_iters = 20;
        ch.derivative_policy = MOSAIC_DERIV_PROVIDED_ONLY;
        ch.ds = 0.04; ch.lambda_start = 0.25; ch.lambda_target = 0.09; ch.eps = 0.05; ch.tol = 1.0e-11;
        mosaic_homotopy_result rh{};
        CHECK(api->homotopy_continue(ws, &ch, y_ha.data(), y_ha.data(), &rh, &wr) == MOSAIC_OK);
        CHECK(rh.reached_target == 1 && rh.max_residual <= 1.0e-11);

        std::vector<double> d0_2{1.0, 1.0}, y_ad{1.0, 0.5};
        mosaic_adapter_config ca{};
        ca.dim = 2; ca.max_rank = 1; ca.model_id = MOSAIC_ADAPTER_MODEL_DIAG_STIFF;
        ca.factor_norm_cap = 8.0; ca.min_pivot_tol = 1.0e-3; ca.h = 1.0e-2; ca.tol = 1.0;
        CHECK(api->adapter_reset(ws, &ca, d0_2.data(), &wr) == MOSAIC_OK);
        mosaic_adapter_stats sa{};
        CHECK(api->adapter_propose_and_certify(ws, y_ad.data(), k2.data(), nullptr, y_ad.data(), &sa, &wr) == MOSAIC_OK);
        CHECK(std::isfinite(y_ad[0]) && std::isfinite(y_ad[1]));
    }

    // Check pointer stability and workspace teardown billing.
    CHECK(api->vector_is_pointer_stable(ws) == 1);
    CHECK(api->vector_arena_fingerprint(ws) == fp0);
    mosaic_work_counters destroy_work{};
    api->vector_workspace_destroy(ws, &destroy_work);
    CHECK(destroy_work.cuda_sync_ns > 0);

    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
    CHECK(wall_s <= 120.0);
    std::printf("vector_modules tests PASSED (wall_s=%.3f destroy_sync_ns=%llu)\n",
                wall_s, static_cast<unsigned long long>(destroy_work.cuda_sync_ns));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
