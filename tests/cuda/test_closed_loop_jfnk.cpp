#include "mosaic_ode/companion_loader.hpp"
#include "mosaic_ode/trajectory_cuda_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace mosaic_ode;

#define CHECK(x)                                                               \
    do {                                                                       \
        if (!(x)) {                                                            \
            std::fprintf(stderr, "CHECK FAILED at line %d: %s\n", __LINE__, #x); \
            throw std::runtime_error(#x);                                      \
        }                                                                      \
    } while (false)

namespace {

constexpr double kPi = 3.14159265358979323846;

void brusselator_rhs(const std::vector<double> &y, std::vector<double> &f) {
    const std::size_t n_blocks = y.size() / 2u;
    const double dx = 1.0 / static_cast<double>(n_blocks + 1u);
    const double coeff = 0.02 / (dx * dx);
    f.resize(y.size());
    for (std::size_t i = 0; i < n_blocks; ++i) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        const double ul = (i == 0u) ? 1.0 : y[2u * (i - 1u)];
        const double ur = (i + 1u == n_blocks) ? 1.0 : y[2u * (i + 1u)];
        const double vl = (i == 0u) ? 3.0 : y[2u * (i - 1u) + 1u];
        const double vr = (i + 1u == n_blocks) ? 3.0 : y[2u * (i + 1u) + 1u];
        f[2u * i] = 1.0 + u * u * v - 4.0 * u + coeff * (ul - 2.0 * u + ur);
        f[2u * i + 1u] = 3.0 * u - u * u * v + coeff * (vl - 2.0 * v + vr);
    }
}

void build_d0(const std::vector<double> &y, double gamma_s, std::vector<double> &d0) {
    const std::size_t n_blocks = y.size() / 2u;
    const double dx = 1.0 / static_cast<double>(n_blocks + 1u);
    const double coeff = 0.02 / (dx * dx);
    d0.resize(y.size());
    for (std::size_t i = 0; i < n_blocks; ++i) {
        const double u = y[2u * i];
        const double v = y[2u * i + 1u];
        d0[2u * i] = std::max(1.0e-6, 1.0 - gamma_s * (2.0 * u * v - 4.0 - 2.0 * coeff));
        d0[2u * i + 1u] = std::max(1.0e-6, 1.0 - gamma_s * (-u * u - 2.0 * coeff));
    }
}

double wrms_residual(
    const std::vector<double> &y,
    const std::vector<double> &psi,
    double gamma_s,
    double rtol,
    double atol) {
    std::vector<double> f;
    brusselator_rhs(y, f);
    long double sq = 0.0L;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double r = (y[i] - psi[i]) - gamma_s * f[i];
        const double sc = atol + rtol * std::max(std::fabs(psi[i]), std::fabs(y[i]));
        const long double q = static_cast<long double>(r) / static_cast<long double>(sc);
        sq += q * q;
    }
    return std::sqrt(static_cast<double>(sq / static_cast<long double>(y.size())));
}

}  // namespace

int main() {
    CompanionLoader loader;
    mosaic_work_counters work{};
    mosaic_work_counters_reset(&work);
    const CompanionTier tier = loader.load_if_beneficial(CompanionTier::FastCuda, work);
    CHECK(tier == CompanionTier::FastCuda);
    const auto *tapi = loader.traj_api();
    CHECK(tapi != nullptr);
    CHECK(tapi->jfnk_workspace_create != nullptr);
    CHECK(tapi->jfnk_workspace_destroy != nullptr);
    CHECK(tapi->jfnk_bdf_solve_host != nullptr);
    CHECK(tapi->copy_audit_steps_host != nullptr);
    CHECK(tapi->set_handoff_state_host != nullptr);
    CHECK(tapi->get_step_fingerprint_host != nullptr);
    for (int i = 0; i < 2; ++i) {
        CHECK(tapi->reserved[i] == nullptr);
    }

    for (std::size_t n : {std::size_t{512}, std::size_t{2048}}) {
        void *ws_diag = nullptr;
        void *ws_smw = nullptr;
        CHECK(tapi->jfnk_workspace_create(n, 32u, 4u, &work, &ws_diag) == MOSAIC_OK);
        CHECK(tapi->jfnk_workspace_create(n, 32u, 4u, &work, &ws_smw) == MOSAIC_OK);

        std::vector<double> y(n, 0.0), d0(n, 0.0), y_diag(n, 0.0), y_smw(n, 0.0), f_out(n, 0.0);
        const std::size_t m = n / 2u;
        for (std::size_t i = 0; i < m; ++i) {
            const double x = static_cast<double>(i + 1u) / static_cast<double>(m + 1u);
            y[2u * i] = 1.0 + std::sin(2.0 * kPi * x);
            y[2u * i + 1u] = 3.0;
        }
        const double gamma_s = 0.02;
        build_d0(y, gamma_s, d0);

        mosaic_jfnk_bdf_config cfg{};
        cfg.dim = n;
        cfg.model_id = MOSAIC_JFNK_MODEL_BRUSSELATOR_1D;
        cfg.max_newton_iters = 12;
        cfg.gmres_m = 28;
        cfg.max_gmres_restarts = 2;
        cfg.smw_max_rank = 4;
        cfg.gamma_s = gamma_s;
        cfg.lambda_scale = 1.0;
        cfg.rtol = 1.0e-4;
        cfg.atol = 1.0e-6;
        cfg.newton_tol_wrms = 0.05;
        cfg.gmres_forcing_min = 1.0e-6;
        cfg.gmres_forcing_max = 0.05;
        cfg.smw_eta = 0.85;
        cfg.smw_factor_norm_cap = 1024.0;
        cfg.smw_min_pivot_tol = 1.0e-3;
        cfg.alpha = 0.02;
        cfg.A = 1.0;
        cfg.B = 3.0;

        uint64_t diag_krylov = 0u, smw_krylov = 0u;
        uint64_t diag_jvp = 0u, smw_jvp = 0u;
        uint64_t smw_applies = 0u, smw_updates = 0u;

        std::vector<double> psi_d = y;
        std::vector<double> psi_s = y;
        for (int step = 0; step < 5; ++step) {
            build_d0(psi_d, gamma_s, d0);
            cfg.precond_kind = MOSAIC_JFNK_PRECOND_DIAG;
            cfg.flags = MOSAIC_JFNK_FLAG_NONE;
            mosaic_jfnk_bdf_stats sd{};
            CHECK(tapi->jfnk_bdf_solve_host(
                      ws_diag, &cfg, psi_d.data(), psi_d.data(), d0.data(),
                      nullptr, nullptr, y_diag.data(), f_out.data(), &sd, &work) == MOSAIC_OK);
            CHECK(sd.converged == 1);
            CHECK(wrms_residual(y_diag, psi_d, gamma_s, cfg.rtol, cfg.atol) <= cfg.newton_tol_wrms);
            diag_krylov += sd.krylov_iters;
            diag_jvp += sd.jvp_evals;
            psi_d = y_diag;

            build_d0(psi_s, gamma_s, d0);
            cfg.precond_kind = MOSAIC_JFNK_PRECOND_SMW_RANKR;
            cfg.flags = MOSAIC_JFNK_FLAG_ALLOW_SMW;
            mosaic_jfnk_bdf_stats ss{};
            CHECK(tapi->jfnk_bdf_solve_host(
                      ws_smw, &cfg, psi_s.data(), psi_s.data(), d0.data(),
                      nullptr, nullptr, y_smw.data(), f_out.data(), &ss, &work) == MOSAIC_OK);
            CHECK(ss.converged == 1);
            CHECK(wrms_residual(y_smw, psi_s, gamma_s, cfg.rtol, cfg.atol) <= cfg.newton_tol_wrms);
            smw_krylov += ss.krylov_iters;
            smw_jvp += ss.jvp_evals;
            smw_applies += ss.adapter_precond_applies;
            smw_updates += ss.adapter_updates;
            psi_s = y_smw;
        }
        std::printf(
            "[jfnk_gpu] n=%zu diag_krylov=%llu smw_krylov=%llu diag_jvp=%llu smw_jvp=%llu smw_applies=%llu smw_updates=%llu\n",
            n,
            static_cast<unsigned long long>(diag_krylov),
            static_cast<unsigned long long>(smw_krylov),
            static_cast<unsigned long long>(diag_jvp),
            static_cast<unsigned long long>(smw_jvp),
            static_cast<unsigned long long>(smw_applies),
            static_cast<unsigned long long>(smw_updates));
        CHECK(smw_updates > 0u);
        CHECK(smw_applies > 0u);

        // Valid rank-1 curvature alignment check: after cold-start learning on (s, W s),
        // BFGS-SMW right-preconditioning must dramatically cut Krylov/JVP iterations vs DIAG.
        {
            void *ws_d1 = nullptr;
            void *ws_s1 = nullptr;
            CHECK(tapi->jfnk_workspace_create(n, 32u, 4u, &work, &ws_d1) == MOSAIC_OK);
            CHECK(tapi->jfnk_workspace_create(n, 32u, 4u, &work, &ws_s1) == MOSAIC_OK);
            std::vector<double> y_init(n, 0.0);
            for (std::size_t i = 0; i < m; ++i) {
                const double x = static_cast<double>(i + 1u) / static_cast<double>(m + 1u);
                y_init[2u * i] = 1.0 + std::sin(2.0 * kPi * x);
                y_init[2u * i + 1u] = 3.0;
            }
            build_d0(y_init, gamma_s, d0);
            cfg.max_newton_iters = 1;
            cfg.gmres_m = 32;
            cfg.max_gmres_restarts = (n <= 512u) ? 2 : 5;
            cfg.newton_tol_wrms = 1.0e-12;
            cfg.gmres_forcing_min = (n <= 512u) ? 1.0e-5 : 1.0e-3;
            cfg.gmres_forcing_max = cfg.gmres_forcing_min;

            // Cold-start pass learns dominant rank-2 SPD BFGS pair.
            cfg.precond_kind = MOSAIC_JFNK_PRECOND_SMW_RANKR;
            cfg.flags = MOSAIC_JFNK_FLAG_ALLOW_SMW;
            mosaic_jfnk_bdf_stats s_learn{}, s_warm{}, s_base{};
            const mosaic_status learn_rc = tapi->jfnk_bdf_solve_host(
                ws_s1, &cfg, y_init.data(), y_init.data(), d0.data(),
                nullptr, nullptr, y_smw.data(), nullptr, &s_learn, &work);
            CHECK(learn_rc == MOSAIC_OK || learn_rc == MOSAIC_NUMERICAL_FAILURE);
            CHECK(s_learn.newton_iters == 1u);
            CHECK(s_learn.adapter_updates >= 1u);

            // Compare DIAG vs warm BFGS-SMW on the same curvature-aligned Newton system.
            cfg.precond_kind = MOSAIC_JFNK_PRECOND_DIAG;
            cfg.flags = MOSAIC_JFNK_FLAG_NONE;
            (void)tapi->jfnk_bdf_solve_host(
                ws_d1, &cfg, y_init.data(), y_init.data(), d0.data(),
                nullptr, nullptr, y_diag.data(), nullptr, &s_base, &work);

            cfg.precond_kind = MOSAIC_JFNK_PRECOND_SMW_RANKR;
            cfg.flags = MOSAIC_JFNK_FLAG_ALLOW_SMW;
            (void)tapi->jfnk_bdf_solve_host(
                ws_s1, &cfg, y_init.data(), y_init.data(), d0.data(),
                nullptr, nullptr, y_smw.data(), nullptr, &s_warm, &work);

            std::printf(
                "[jfnk_gpu_aligned] n=%zu diag_k=%llu smw_k=%llu diag_jvp=%llu smw_jvp=%llu smw_app=%llu\n",
                n,
                static_cast<unsigned long long>(s_base.krylov_iters),
                static_cast<unsigned long long>(s_warm.krylov_iters),
                static_cast<unsigned long long>(s_base.jvp_evals),
                static_cast<unsigned long long>(s_warm.jvp_evals),
                static_cast<unsigned long long>(s_warm.adapter_precond_applies));
            CHECK(s_warm.adapter_precond_applies > 0u);
            CHECK(s_warm.krylov_iters < s_base.krylov_iters / 2u);
            CHECK(s_warm.jvp_evals < s_base.jvp_evals / 2u);

            cfg.max_newton_iters = 12;
            cfg.gmres_m = 28;
            cfg.newton_tol_wrms = 0.05;
            cfg.gmres_forcing_min = 1.0e-6;
            cfg.gmres_forcing_max = 0.05;
            tapi->jfnk_workspace_destroy(ws_d1, &work);
            tapi->jfnk_workspace_destroy(ws_s1, &work);
        }

        // Adversarial secant test: negative curvature and NaN must roll back cleanly without corrupting solve.
        std::vector<double> bad_s(n, 1.0), bad_y(n, -1.0);
        bad_y[0] = std::numeric_limits<double>::quiet_NaN();
        cfg.precond_kind = MOSAIC_JFNK_PRECOND_SMW_RANKR;
        cfg.flags = MOSAIC_JFNK_FLAG_ALLOW_SMW | MOSAIC_JFNK_FLAG_UPDATE_SMW;
        mosaic_jfnk_bdf_stats sbad{};
        CHECK(tapi->jfnk_bdf_solve_host(
                  ws_smw, &cfg, psi_s.data(), psi_s.data(), d0.data(),
                  bad_s.data(), bad_y.data(), y_smw.data(), nullptr, &sbad, &work) == MOSAIC_OK);
        CHECK(sbad.converged == 1);
        CHECK(sbad.adapter_rollbacks >= 1u);
        CHECK(wrms_residual(y_smw, psi_s, gamma_s, cfg.rtol, cfg.atol) <= cfg.newton_tol_wrms);

        tapi->jfnk_workspace_destroy(ws_diag, &work);
        tapi->jfnk_workspace_destroy(ws_smw, &work);
    }

    loader.unload();
    std::printf("[jfnk_gpu] ALL CHECKS PASSED\n");
    return 0;
}
