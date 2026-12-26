#include "mosaic_ode/companion_loader.hpp"
#include "mosaic_ode/nvrtc_fast_api.hpp"
#include "mosaic_ode/poly_backbone.hpp"
#include "mosaic_ode/rhs_ast.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mosaic_ode;
namespace ast = mosaic_ode::ast;
namespace fs = std::filesystem;

#define CHECK(x)                                                                   \
    do {                                                                           \
        if (!(x)) {                                                                \
            std::fprintf(stderr, "CHECK FAILED at line %d: %s\n", __LINE__, #x);   \
            throw std::runtime_error(#x);                                          \
        }                                                                          \
    } while (false)

namespace {

struct EnvGuard {
    std::string name;
    bool had{false};
    std::string prev;
    explicit EnvGuard(const char *n) : name(n) {
        if (const char *v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    ~EnvGuard() {
        if (had) setenv(name.c_str(), prev.c_str(), 1);
        else unsetenv(name.c_str());
    }
};

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(const std::string &prefix) {
        dir = fs::temp_directory_path() / (prefix + "-" + std::to_string(::getpid()));
        std::error_code ec;
        fs::remove_all(dir, ec);
        CHECK(fs::create_directories(dir));
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

long long ulp_diff(double a, double b) {
    if (a == b) return 0;
    if (!std::isfinite(a) || !std::isfinite(b)) return std::numeric_limits<long long>::max();
    if (std::signbit(a) != std::signbit(b)) {
        if (std::fabs(a) <= 1.0e-15 && std::fabs(b) <= 1.0e-15) return 0;
        return std::numeric_limits<long long>::max();
    }
    return std::llabs(std::bit_cast<long long>(a) - std::bit_cast<long long>(b));
}

bool near_parity(double gpu, double cpu, bool has_transcendental, long long &max_ulp, double &max_rel) {
    if (!std::isfinite(gpu) || !std::isfinite(cpu)) return false;
    const double abs_d = std::fabs(gpu - cpu);
    const double denom = std::max(1.0, std::max(std::fabs(gpu), std::fabs(cpu)));
    const double rel = abs_d / denom;
    max_rel = std::max(max_rel, rel);
    const long long u = ulp_diff(gpu, cpu);
    if (u < std::numeric_limits<long long>::max()) {
        max_ulp = std::max(max_ulp, u);
    }
    if (!has_transcendental) {
        return u <= 4 || abs_d <= 1.0e-14 * denom;
    }
    return rel <= 1.0e-13;
}

double max_abs_diff(const std::vector<double> &a, const std::vector<double> &b) {
    CHECK(a.size() == b.size());
    double m = 0.0;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<double>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

std::vector<double> make_schedule(double t0, double t1, std::size_t n) {
    std::vector<double> t(n);
    for (std::size_t i = 0u; i < n; ++i) {
        t[i] = t0 + (t1 - t0) * (static_cast<double>(i) / static_cast<double>(n - 1u));
    }
    return t;
}

std::vector<std::string> get_injection_corpus() {
    std::vector<std::string> bad{
        "1.0; system(\"id\")",
        "#include <stdlib.h>",
        "y[0] { return 0; }",
        "y[0] \\",
        "\"hello\"",
        "'a'",
        "y->x",
        "std::sin(y[0])",
        "y[0] /* comment */",
        "y[0] // comment",
        "*y",
        "*(y + 0)",
        "&y[0]",
        "y[0] | y[1]",
        "y[0] & y[1]",
        "~y[0]",
        "!y[0]",
        "y[0] ? 1.0 : 2.0",
        "y[0] = 1.0",
        "y[0] < 1.0",
        "y[0] > 1.0",
        "y[0] % 2.0",
        "y[0] + $1",
        "y[0] + @foo",
        "y[0] + `id`",
        "printf(y[0])",
        "asm(0)",
        "system(0)",
        "eval(y[0])",
        "fabs(y[0])",
        "sinf(y[0])",
        "__device__",
        "unknown_ident",
        "u",
        "y",
        "p",
        "y[3]",
        "u_3",
        "y[99999999999999999999999999]",
        "y[-1]",
        "y[0+1]",
        "y[01]",
        "u_01",
        "u_-1",
        "u_foo",
        "p[2]",
        "p[0+0]",
        "u[0]",
        "lap1d(0)",
        "lap2d_neumann(0)",
        "lap2d_periodic(0)",
        "sin()",
        "sin(y[0], y[1])",
        "pow(y[0])",
        "pow(y[0], 2.0, 3.0)",
        "min(y[0])",
        "max(y[0], y[1], y[2])",
        "abs(y[0], 1.0)",
        "0x10",
        "0x1.0p0",
        "1.0f",
        "1.0L",
        "1e",
        "1..2",
        "1e9999",
        "nan",
        "inf",
        "NAN",
        "INFINITY",
        ".",
        "",
        "   \t\n  ",
        "y[0] y[1]",
        "(y[0] + y[1]",
        "y[0] + y[1])",
        "t(0)",
        "t[0]",
        "u_0(1)",
        "u_0[1]",
        "y[0] + \xCF\x80",
        std::string("y[0]\0;evil", 10u),
    };
    /* Depth > 64: nested parens, nested sin(), unary minus, right-assoc power. */
    {
        std::string p(66u, '(');
        p += "y[0]";
        p += std::string(66u, ')');
        bad.push_back(std::move(p));
    }
    {
        std::string s;
        for (int i = 0; i < 66; ++i) s += "sin(";
        s += "y[0]";
        for (int i = 0; i < 66; ++i) s += ")";
        bad.push_back(std::move(s));
    }
    {
        bad.push_back(std::string(66u, '-') + "y[0]");
    }
    {
        std::string pw = "2";
        for (int i = 0; i < 65; ++i) pw += "^2";
        bad.push_back(std::move(pw));
    }
    /* Tokens > 4096 (2050 * 2 + 1 = 4101 tokens). */
    {
        std::string big = "y[0]";
        big.reserve(30000u);
        for (int i = 0; i < 2050; ++i) big += "+1";
        bad.push_back(std::move(big));
    }
    return bad;
}

void test_ast_security_and_cpu_semantics() {
    const auto corpus = get_injection_corpus();
    std::size_t rejected = 0u;
    for (const auto &payload : corpus) {
        ast::RhsAstSpec spec{};
        spec.domain_mode = ast::DomainMode::Ode;
        spec.num_components = 3u;
        spec.num_params = 2u;
        spec.expressions = {payload, "y[1]", "y[2]"};
        ast::RhsAstProgram prog{};
        std::string err;
        const mosaic_status rc = ast::parse_and_validate(spec, prog, err);
        if (rc != MOSAIC_INVALID_ARGUMENT) {
            std::fprintf(stderr, "SECURITY FAILURE: payload not rejected: [%s] rc=%d\n",
                         payload.c_str(), static_cast<int>(rc));
            CHECK(false);
        }
        ++rejected;
    }

    /* Mode-specific rejections: p[0] with num_params==0, OOB stencil indices, cross-mode stencil calls. */
    {
        ast::RhsAstSpec s{};
        s.domain_mode = ast::DomainMode::Ode;
        s.num_components = 1u;
        s.num_params = 0u;
        s.expressions = {"p[0]"};
        ast::RhsAstProgram prog{};
        std::string err;
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
    }
    {
        ast::RhsAstSpec s{};
        s.domain_mode = ast::DomainMode::Stencil1D;
        s.num_components = 2u;
        s.grid_nx = 16u;
        s.expressions = {"lap1d(2)", "u[1]"};
        ast::RhsAstProgram prog{};
        std::string err;
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
        s.expressions = {"lap2d_periodic(0)", "u[1]"};
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
        s.expressions = {"lap1d(y[0])", "u[1]"};
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
        s.expressions = {"lap1d(0, 1)", "u[1]"};
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
    }
    {
        ast::RhsAstSpec s{};
        s.domain_mode = ast::DomainMode::Stencil2D;
        s.num_components = 2u;
        s.grid_nx = 8u;
        s.grid_ny = 8u;
        s.expressions = {"lap1d(0)", "u[1]"};
        ast::RhsAstProgram prog{};
        std::string err;
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
        s.expressions = {"lap2d_neumann(2)", "u[1]"};
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
        s.expressions = {"lap2d_periodic(2)", "u[1]"};
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
    }
    /* Components > 256 and == 0 and params > 256. */
    {
        ast::RhsAstSpec s{};
        s.domain_mode = ast::DomainMode::Ode;
        s.num_components = 257u;
        s.expressions.assign(257u, "0");
        ast::RhsAstProgram prog{};
        std::string err;
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
        s.num_components = 0u;
        s.expressions.clear();
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
        s.num_components = 1u;
        s.num_params = 257u;
        s.expressions = {"0"};
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_INVALID_ARGUMENT);
    }

    /* Canonical zero-pass-through check on emitted CUDA. */
    {
        ast::RhsAstSpec s{};
        s.domain_mode = ast::DomainMode::Ode;
        s.num_components = 2u;
        s.num_params = 1u;
        s.expressions = {"u_1 + 1.00000000000000000000", "p[0]*(1.0 - u_0^2)*u_1 - u_0"};
        ast::RhsAstProgram prog{};
        std::string err;
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_OK);
        const std::string funcs = ast::emit_cuda_device_functions(prog);
        CHECK(funcs.find("1.00000000000000000000") == std::string::npos);
        CHECK(funcs.find("u_0") == std::string::npos);
        CHECK(funcs.find("u_1") == std::string::npos);
        CHECK(funcs.find("system") == std::string::npos);
        CHECK(funcs.find("#include") == std::string::npos);
        CHECK(funcs.find("printf") == std::string::npos);
        CHECK(funcs.find("/*") == std::string::npos);
        CHECK(funcs.find("//") == std::string::npos);
        CHECK(funcs.find("->") == std::string::npos);
        CHECK(funcs.find("::") == std::string::npos);
        const std::string emitted = ast::emit_cuda_kernel_unit(prog);
        CHECK(emitted.find("1.00000000000000000000") == std::string::npos);
        CHECK(emitted.find("u_0") == std::string::npos);
        CHECK(emitted.find("u_1") == std::string::npos);
        CHECK(emitted.find("system") == std::string::npos);
        CHECK(emitted.find("#include") == std::string::npos);
        CHECK(emitted.find("printf") == std::string::npos);
        CHECK(emitted.find("/*") == std::string::npos);
        CHECK(emitted.find("//") == std::string::npos);
        CHECK(emitted.find("::") == std::string::npos);
    }

    /* CPU Dual64 checks: negative base integer power, non-differentiable guards, kink subgradient. */
    {
        ast::RhsAstSpec s{};
        s.domain_mode = ast::DomainMode::Ode;
        s.num_components = 2u;
        s.num_params = 0u;
        s.expressions = {"y[0]^2 + y[0]^3 + abs(y[1]) + min(y[0], y[1]) + max(y[0], y[1])", "sqrt(y[0])"};
        ast::RhsAstProgram prog{};
        std::string err;
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_OK);

        /* Negative base integer powers + abs(0) symmetric subgradient + min/max tie (left branch). */
        double y_neg[2] = {-1.5, 0.0};
        double v_dir[2] = {1.0, 2.0};
        double f_out[2]{}, jv_out[2]{};
        CHECK(ast::eval_jvp_cpu(prog, 0.0, y_neg, v_dir, 2u, nullptr, 0u, 1u, 1u, f_out, jv_out) ==
              MOSAIC_NUMERICAL_FAILURE);  /* sqrt(-1.5) is NaN */

        ast::RhsAstSpec s_pow{};
        s_pow.domain_mode = ast::DomainMode::Ode;
        s_pow.num_components = 1u;
        s_pow.expressions = {"y[0]^2 + y[0]^3"};
        ast::RhsAstProgram p_pow{};
        CHECK(ast::parse_and_validate(s_pow, p_pow, err) == MOSAIC_OK);
        double y1[1] = {-1.5}, v1[1] = {1.0}, f1[1]{}, jv1[1]{};
        CHECK(ast::eval_jvp_cpu(p_pow, 0.0, y1, v1, 1u, nullptr, 0u, 1u, 1u, f1, jv1) == MOSAIC_OK);
        CHECK(std::fabs(f1[0] - (2.25 - 3.375)) <= 1.0e-15);
        CHECK(std::fabs(jv1[0] - (2.0 * -1.5 + 3.0 * 2.25)) <= 1.0e-15);

        /* sqrt(0), log(0), div-by-zero, pow(0, 0.5), pow(-1, y[1]) fail closed. */
        const std::vector<std::pair<std::string, std::vector<double>>> fail_cases{
            {"sqrt(y[0])", {0.0, 1.0}},
            {"log(y[0])", {0.0, 1.0}},
            {"log(y[0])", {-1.0, 1.0}},
            {"1.0 / y[0]", {0.0, 1.0}},
            {"pow(y[0], 0.5)", {0.0, 1.0}},
            {"pow(y[0], y[1])", {-1.0, 2.0}},
        };
        for (const auto &[expr, yv] : fail_cases) {
            ast::RhsAstSpec sf{};
            sf.domain_mode = ast::DomainMode::Ode;
            sf.num_components = 2u;
            sf.expressions = {expr, "0"};
            ast::RhsAstProgram pf{};
            CHECK(ast::parse_and_validate(sf, pf, err) == MOSAIC_OK);
            double v2[2] = {1.0, 0.5}, ff[2]{}, jv[2]{};
            CHECK(ast::eval_jvp_cpu(pf, 0.0, yv.data(), v2, 2u, nullptr, 0u, 1u, 1u, ff, jv) ==
                  MOSAIC_NUMERICAL_FAILURE);
        }

        /* abs(0) symmetric subgradient = 0, min/max tie = left branch. */
        ast::RhsAstSpec sk{};
        sk.domain_mode = ast::DomainMode::Ode;
        sk.num_components = 3u;
        sk.expressions = {"abs(y[0])", "min(y[1], y[2])", "max(y[1], y[2])"};
        ast::RhsAstProgram pk{};
        CHECK(ast::parse_and_validate(sk, pk, err) == MOSAIC_OK);
        double yk[3] = {0.0, 2.0, 2.0}, vk[3] = {5.0, 1.0, 9.0}, fk[3]{}, jvk[3]{};
        CHECK(ast::eval_jvp_cpu(pk, 0.0, yk, vk, 3u, nullptr, 0u, 1u, 1u, fk, jvk) == MOSAIC_OK);
        CHECK(fk[0] == 0.0 && jvk[0] == 0.0);
        CHECK(fk[1] == 2.0 && jvk[1] == 1.0);
        CHECK(fk[2] == 2.0 && jvk[2] == 1.0);

        /* L7: inactive branch NaN derivative in min/max must fail closed on CPU. */
        ast::RhsAstSpec smm{};
        smm.domain_mode = ast::DomainMode::Ode;
        smm.num_components = 3u;
        smm.expressions = {"min(y[0], pow(y[1], y[2]))", "max(y[0], pow(y[1], y[2]))", "0"};
        ast::RhsAstProgram pmm{};
        CHECK(ast::parse_and_validate(smm, pmm, err) == MOSAIC_OK);
        double ymm[3] = {1.0, -2.0, 2.0}, vmm[3] = {1.0, 1.0, 0.5}, fmm[3]{}, jvmm[3]{};
        CHECK(ast::eval_jvp_cpu(pmm, 0.0, ymm, vmm, 3u, nullptr, 0u, 1u, 1u, fmm, jvmm) ==
              MOSAIC_NUMERICAL_FAILURE);
        /* Also flip y[0] = 10.0 so max chooses active branch y[0] and inactive pow has NaN dot. */
        ymm[0] = 10.0;
        ast::RhsAstSpec smx{};
        smx.domain_mode = ast::DomainMode::Ode;
        smx.num_components = 3u;
        smx.expressions = {"max(y[0], pow(y[1], y[2]))", "0", "0"};
        ast::RhsAstProgram pmx{};
        CHECK(ast::parse_and_validate(smx, pmx, err) == MOSAIC_OK);
        CHECK(ast::eval_jvp_cpu(pmx, 0.0, ymm, vmm, 3u, nullptr, 0u, 1u, 1u, fmm, jvmm) ==
              MOSAIC_NUMERICAL_FAILURE);

        /* L6: hand-mutated non-finite literal fails closed in CUDA codegen. */
        ast::RhsAstSpec slit{};
        slit.domain_mode = ast::DomainMode::Ode;
        slit.num_components = 1u;
        slit.expressions = {"1.0"};
        ast::RhsAstProgram plit{};
        CHECK(ast::parse_and_validate(slit, plit, err) == MOSAIC_OK);
        plit.nodes[0].literal = std::numeric_limits<double>::quiet_NaN();
        bool threw = false;
        try {
            (void)ast::emit_cuda_device_functions(plit);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw);
    }

    /* Central-difference cross-check on transcendental soup. */
    {
        ast::RhsAstSpec s{};
        s.domain_mode = ast::DomainMode::Ode;
        s.num_components = 3u;
        s.num_params = 2u;
        s.expressions = {
            "sin(y[0] + t) + cos(y[1]) * exp(-0.1 * y[2]) + p[0] * tanh(y[0])",
            "tan(0.3 * y[1]) + log(y[2] + 2.0) + sqrt(y[0] + 3.0) + sinh(0.2 * y[1]) - cosh(0.1 * y[2])",
            "abs(y[0] - 0.1) + pow(y[2] + 2.0, y[1] * 0.25 + 1.0) + min(y[0], y[1]) + max(y[1], p[1])",
        };
        ast::RhsAstProgram prog{};
        std::string err;
        CHECK(ast::parse_and_validate(s, prog, err) == MOSAIC_OK);
        const double y[3] = {0.7, -0.4, 1.3};
        const double v[3] = {0.6, -0.5, 0.8};
        const double p[2] = {1.25, 0.2};
        const double t = 0.35;
        double f0[3]{}, jv[3]{}, fp[3]{}, fm[3]{};
        CHECK(ast::eval_jvp_cpu(prog, t, y, v, 3u, p, 2u, 1u, 1u, f0, jv) == MOSAIC_OK);
        const double eps = 1.0e-7;
        double yp[3]{}, ym[3]{};
        for (int k = 0; k < 3; ++k) {
            yp[k] = y[k] + eps * v[k];
            ym[k] = y[k] - eps * v[k];
        }
        CHECK(ast::eval_rhs_cpu(prog, t, yp, 3u, p, 2u, 1u, 1u, fp) == MOSAIC_OK);
        CHECK(ast::eval_rhs_cpu(prog, t, ym, 3u, p, 2u, 1u, 1u, fm) == MOSAIC_OK);
        double max_cd_err = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double cd = (fp[k] - fm[k]) / (2.0 * eps);
            max_cd_err = std::max(max_cd_err, std::fabs(jv[k] - cd));
        }
        CHECK(max_cd_err <= 1.0e-8);
    }

    std::printf("[ast_security] rejected=%zu/%zu (100%%) cpu_dual64=PASS\n", rejected, corpus.size());
}

void test_missing_nvrtc_cpu_fallback() {
    EnvGuard eg("MOSAIC_CUDA_NVRTC_LIB");
    CHECK(setenv("MOSAIC_CUDA_NVRTC_LIB", "/nonexistent/mosaic_missing_nvrtc_fast.so", 1) == 0);
    CompanionLoader loader;
    mosaic_work_counters lw{};
    CHECK(!loader.load_nvrtc(lw));
    CHECK(loader.nvrtc_api() == nullptr);
    CHECK(lw.fallbacks == 1u);
    CHECK(loader.nvrtc_last_error()[0] != '\0');

    /* Also verify direct lazy nvrtc_api() returns nullptr fail-closed. */
    CompanionLoader loader2;
    CHECK(loader2.nvrtc_api() == nullptr);

    /* Deterministic CPU AST fallback integrates Van der Pol accurately. */
    ast::RhsAstSpec spec{};
    spec.domain_mode = ast::DomainMode::Ode;
    spec.num_components = 2u;
    spec.num_params = 1u;
    spec.expressions = {"y[1]", "p[0] * (1.0 - y[0] * y[0]) * y[1] - y[0]"};
    ast::RhsAstProgram prog{};
    std::string err;
    CHECK(ast::parse_and_validate(spec, prog, err) == MOSAIC_OK);
    const auto t_sched = make_schedule(0.0, 2.0, 21u);
    const double y0[2] = {2.0, 0.0};
    const double p[1] = {1.5};
    ast::AstTrajectoryConfig cfg{};
    cfg.method = ast::RkMethod::Dopri5;
    cfg.controller = ast::StepController::PredictiveCapped;
    cfg.rtol = 1.0e-9;
    cfg.atol = 1.0e-11;
    std::vector<double> traj(t_sched.size() * 2u, 0.0);
    ast::AstTrajectoryStats st{};
    CHECK(ast::solve_trajectory_cpu(prog, cfg, y0, 2u, p, 1u, 1u, 1u,
                                    t_sched.data(), t_sched.size(), traj.data(), st) == MOSAIC_OK);
    CHECK(st.next_output_idx == t_sched.size() && st.accepted_steps > 0u);

    /* Cross-check against PersistentExplicitSession reference. */
    struct VdpCtx { double mu; } ctx{1.5};
    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = 2u;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = 1;
    sys.rhs = [](void *raw, double, const double *y, size_t, double *out) -> mosaic_status {
        const double mu = static_cast<const VdpCtx *>(raw)->mu;
        out[0] = y[1];
        out[1] = mu * (1.0 - y[0] * y[0]) * y[1] - y[0];
        return MOSAIC_OK;
    };
    AdaptiveStepConfig acfg{};
    acfg.rtol = 1.0e-9;
    acfg.atol = 1.0e-11;
    acfg.unclipped_dense_schedule = true;
    PersistentExplicitSession ref;
    CHECK(ref.configure(ExplicitRkMethod::Dopri5, sys, &ctx, y0, t_sched.data(), t_sched.size(), acfg) ==
          MOSAIC_OK);
    std::vector<double> traj_ref(t_sched.size() * 2u, 0.0);
    std::memcpy(traj_ref.data(), y0, 2u * sizeof(double));
    std::size_t out_j = 1u;
    while (!ref.is_complete()) {
        SessionAdvance adv{};
        CHECK(ref.advance_one_step(100000, {}, &adv) == MOSAIC_OK);
        while (out_j < t_sched.size() && t_sched[out_j] <= ref.last_step_t1()) {
            CHECK(ref.next_output_via_dense(t_sched[out_j], traj_ref.data() + out_j * 2u) == MOSAIC_OK);
            ++out_j;
        }
    }
    const double diff = max_abs_diff(traj, traj_ref);
    std::printf("[cpu_fallback] missing_env_fail_closed=1 vdp_ref_diff=%.3e acc=%llu\n",
                diff, static_cast<unsigned long long>(st.accepted_steps));
    CHECK(diff <= 1.0e-12);
}

struct ParityCase {
    std::string name;
    ast::DomainMode mode;
    ast::StencilBoundary lap1d_bc;
    std::size_t nc;
    std::size_t nx;
    std::size_t ny;
    bool has_transcendental;
    std::vector<std::string> exprs;
    std::vector<double> params;
    double t;
    std::vector<double> y;
    std::vector<double> v;
};

void run_gpu_tests(bool sanitizer_mode) {
    const char *expect_env = std::getenv("MOSAIC_NVRTC_EXPECT_GPU");
    const bool expect_gpu = (expect_env != nullptr && std::strcmp(expect_env, "1") == 0);

    const mosaic_fast_cuda_nvrtc_api_v1 *napi = nullptr;
    CompanionLoader loader;
    {
        /* Verify auto-discovery from <origin_dir>/libmosaic_nvrtc_fast.so with env UNSET. */
        EnvGuard eg("MOSAIC_CUDA_NVRTC_LIB");
        CHECK(unsetenv("MOSAIC_CUDA_NVRTC_LIB") == 0);
        napi = loader.nvrtc_api();
        if (napi == nullptr) {
            if (expect_gpu) {
                std::fprintf(stderr, "Expected GPU NVRTC companion but load failed: %s\n",
                             loader.nvrtc_last_error());
                CHECK(false);
            }
            std::printf("[gpu] skipped (libmosaic_nvrtc_fast.so not present in CPU-only build)\n");
            return;
        }
        CHECK(loader.nvrtc_api() == napi);
        for (int r = 0; r < 8; ++r) CHECK(napi->reserved[r] == nullptr);
        std::printf("[discovery] nvrtc_auto_loaded=1 api=%p abi=%u\n",
                    static_cast<const void *>(napi), napi->library_abi_version());
    }

    /* Negative ABI validation checks. */
    {
        const char *lib_path = std::getenv("MOSAIC_CUDA_NVRTC_LIB");
        std::string path = (lib_path && lib_path[0]) ? lib_path : "";
        if (path.empty()) {
            char self_exe[1024]{};
            const ssize_t n = ::readlink("/proc/self/exe", self_exe, sizeof(self_exe) - 1u);
            CHECK(n > 0);
            self_exe[n] = '\0';
            path = (fs::path(self_exe).parent_path() / "libmosaic_nvrtc_fast.so").string();
        }
        void *raw = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        CHECK(raw != nullptr);
        void *sym = dlsym(raw, "mosaic_get_fast_cuda_nvrtc_api_v1");
        CHECK(sym != nullptr);
        mosaic_get_fast_cuda_nvrtc_api_v1_fn get_api = nullptr;
        std::memcpy(&get_api, &sym, sizeof(get_api));
        CHECK(get_api(nullptr) == MOSAIC_INVALID_ARGUMENT);
        mosaic_fast_cuda_nvrtc_api_v1 bad{};
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
        bad.abi_version = 99u;
        bad.struct_size = static_cast<uint32_t>(sizeof(bad));
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
        bad.abi_version = MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION;
        bad.struct_size = 8u;
        CHECK(get_api(&bad) == MOSAIC_INVALID_ARGUMENT);
    }

    TempDirGuard cache_guard("mosaic-nvrtc-fast-cache");
    const std::string cache_dir = cache_guard.dir.string();

    /* Verify injection payloads are also rejected at C ABI program_compile BEFORE NVRTC. */
    {
        const char *bad_exprs[3] = {"1.0; system(\"id\")", "y[1]", "y[2]"};
        mosaic_nvrtc_ast_spec s{};
        s.domain_mode = MOSAIC_NVRTC_DOMAIN_ODE;
        s.num_components = 3u;
        s.num_params = 0u;
        s.grid_nx = 1u;
        s.grid_ny = 1u;
        s.expressions = bad_exprs;
        s.cache_dir = cache_dir.c_str();
        mosaic_nvrtc_compile_info info{};
        mosaic_work_counters cw{};
        char err_buf[256]{};
        void *h = nullptr;
        CHECK(napi->program_compile(&s, &info, &cw, err_buf, sizeof(err_buf), &h) == MOSAIC_INVALID_ARGUMENT);
        CHECK(h == nullptr && cw.nvrtc_compile_ns == 0u && err_buf[0] != '\0');
    }

    /* Disk SHA-256 PTX cache: cold miss, warm hit (whitespace-canonical), corrupted payload, truncated header. */
    {
        const char *e1[2] = {"y[1]", "p[0]*(1.0 - y[0]*y[0])*y[1] - y[0]"};
        const char *e2[2] = {"  y[1]  ", "p[0] * ( 1.0 - y[0] * y[0] ) * y[1] - y[0]"};
        mosaic_nvrtc_ast_spec s{};
        s.domain_mode = MOSAIC_NVRTC_DOMAIN_ODE;
        s.num_components = 2u;
        s.num_params = 1u;
        s.grid_nx = 1u;
        s.grid_ny = 1u;
        s.expressions = e1;
        s.cache_dir = cache_dir.c_str();

        mosaic_nvrtc_compile_info i1{}, i2{}, i3{}, i4{}, i5{};
        mosaic_work_counters w{};
        char err_buf[256]{};
        void *h1 = nullptr, *h2 = nullptr, *h3 = nullptr, *h4 = nullptr, *h5 = nullptr;

        CHECK(napi->program_compile(&s, &i1, &w, err_buf, sizeof(err_buf), &h1) == MOSAIC_OK);
        CHECK(h1 != nullptr && i1.cache_hit == 0 && i1.nvrtc_compile_ns > 0u && w.nvrtc_compile_ns == i1.nvrtc_compile_ns);
        const std::uint64_t cold_ns = w.nvrtc_compile_ns;
        napi->program_destroy(h1, &w);

        s.expressions = e2;
        CHECK(napi->program_compile(&s, &i2, &w, err_buf, sizeof(err_buf), &h2) == MOSAIC_OK);
        CHECK(h2 != nullptr && i2.cache_hit == 1 && i2.nvrtc_compile_ns == 0u && w.nvrtc_compile_ns == cold_ns);
        CHECK(std::strcmp(i1.key_sha256_hex, i2.key_sha256_hex) == 0);
        CHECK(std::strcmp(i1.ptx_sha256_hex, i2.ptx_sha256_hex) == 0);
        napi->program_destroy(h2, &w);

        /* Flip 1 byte in cached PTX payload -> must reject and atomically recompile. */
        const fs::path cfile = cache_guard.dir / (std::string(i1.key_sha256_hex) + ".ptx");
        CHECK(fs::exists(cfile));
        {
            std::ifstream in(cfile, std::ios::binary);
            std::string raw((std::istreambuf_iterator<char>(in)), {});
            CHECK(raw.size() > 200u);
            raw[raw.size() / 2u] ^= 0x01;
            std::ofstream out(cfile, std::ios::binary | std::ios::trunc);
            out.write(raw.data(), static_cast<std::streamsize>(raw.size()));
        }
        CHECK(napi->program_compile(&s, &i3, &w, err_buf, sizeof(err_buf), &h3) == MOSAIC_OK);
        CHECK(i3.cache_hit == 0 && i3.nvrtc_compile_ns > 0u && w.nvrtc_compile_ns > cold_ns);
        CHECK(std::strcmp(i1.ptx_sha256_hex, i3.ptx_sha256_hex) == 0);
        napi->program_destroy(h3, &w);

        /* Repaired entry hits cleanly. */
        const std::uint64_t after_repair_ns = w.nvrtc_compile_ns;
        CHECK(napi->program_compile(&s, &i4, &w, err_buf, sizeof(err_buf), &h4) == MOSAIC_OK);
        CHECK(i4.cache_hit == 1 && i4.nvrtc_compile_ns == 0u && w.nvrtc_compile_ns == after_repair_ns);
        napi->program_destroy(h4, &w);

        /* Truncated garbage file -> rejected and recompiled. */
        {
            std::ofstream out(cfile, std::ios::binary | std::ios::trunc);
            out << "damaged";
        }
        CHECK(napi->program_compile(&s, &i5, &w, err_buf, sizeof(err_buf), &h5) == MOSAIC_OK);
        CHECK(i5.cache_hit == 0 && i5.nvrtc_compile_ns > 0u);
        napi->program_destroy(h5, &w);

        /* L2: symlink cache entry must be rejected by O_NOFOLLOW and atomically replaced with a regular file. */
        const fs::path real_copy = cache_guard.dir / "valid_target.bin";
        fs::rename(cfile, real_copy);
        fs::create_symlink(real_copy, cfile);
        mosaic_nvrtc_compile_info i6{};
        void *h6 = nullptr;
        CHECK(napi->program_compile(&s, &i6, &w, err_buf, sizeof(err_buf), &h6) == MOSAIC_OK);
        CHECK(i6.cache_hit == 0 && i6.nvrtc_compile_ns > 0u);
        CHECK(!fs::is_symlink(cfile) && fs::is_regular_file(cfile));
        napi->program_destroy(h6, &w);
        fs::remove(real_copy);

        /* No stale .tmp.* files left in cache dir. */
        for (const auto &entry : fs::directory_iterator(cache_guard.dir)) {
            CHECK(entry.path().filename().string().find(".tmp.") == std::string::npos);
        }
        std::printf("[ptx_cache] key=%s cold_ns=%llu hit_ns=0 repaired_hit=1\n",
                    i1.key_sha256_hex, static_cast<unsigned long long>(cold_ns));
    }

    /* Build all parity cases: Robertson, Van der Pol, Oregonator, Lorenz-96 (n=256),
     * 1D RD (Neumann & Periodic), 2D periodic (Allen-Cahn), 2D Neumann (Gray-Scott),
     * and transcendental soup covering all 13 math functions. */
    std::vector<ParityCase> cases;
    cases.push_back(ParityCase{
        "Robertson", ast::DomainMode::Ode, ast::StencilBoundary::ZeroNeumann,
        3u, 1u, 1u, false,
        {"-0.04*y[0] + 1e4*y[1]*y[2]",
         "0.04*y[0] - 1e4*y[1]*y[2] - 3e7*y[1]*y[1]",
         "3e7*y[1]*y[1]"},
        {}, 0.0, {0.98, 3.0e-5, 0.02}, {0.3, -1.0e-5, 0.7}});

    cases.push_back(ParityCase{
        "VanDerPol(mu=1000)", ast::DomainMode::Ode, ast::StencilBoundary::ZeroNeumann,
        2u, 1u, 1u, false,
        {"u_1", "p[0]*(1.0 - u_0*u_0)*u_1 - u_0"},
        {1000.0}, 0.0, {1.7, -0.3}, {-0.5, 0.8}});

    cases.push_back(ParityCase{
        "Oregonator", ast::DomainMode::Ode, ast::StencilBoundary::ZeroNeumann,
        3u, 1u, 1u, false,
        {"p[1]*(y[1] - y[0]*y[1] + y[0] - p[0]*y[0]*y[0])",
         "(-y[1] - y[0]*y[1] + y[2]) / p[1]",
         "p[2]*(y[0] - y[2])"},
        {8.375e-6, 77.27, 0.161}, 0.0, {1.5, 2.3, 1.8}, {0.4, -0.7, 0.9}});

    {
        ParityCase l96;
        l96.name = "Lorenz96(n=256)";
        l96.mode = ast::DomainMode::Ode;
        l96.lap1d_bc = ast::StencilBoundary::ZeroNeumann;
        l96.nc = 256u;
        l96.nx = 1u;
        l96.ny = 1u;
        l96.has_transcendental = false;
        l96.params = {8.0};
        l96.t = 0.0;
        l96.exprs.resize(256u);
        l96.y.resize(256u);
        l96.v.resize(256u);
        for (std::size_t i = 0u; i < 256u; ++i) {
            const std::size_t ip1 = (i + 1u) % 256u;
            const std::size_t im1 = (i + 255u) % 256u;
            const std::size_t im2 = (i + 254u) % 256u;
            l96.exprs[i] = "(y[" + std::to_string(ip1) + "] - y[" + std::to_string(im2) +
                           "]) * y[" + std::to_string(im1) + "] - y[" + std::to_string(i) + "] + p[0]";
            l96.y[i] = 8.0 + 0.1 * std::sin(0.1 * static_cast<double>(i));
            l96.v[i] = std::cos(0.07 * static_cast<double>(i + 1u));
        }
        cases.push_back(std::move(l96));
    }

    {
        const std::size_t nx = 64u;
        const double dx = 1.0 / static_cast<double>(nx + 1u);
        ParityCase rd1d;
        rd1d.name = "RD1D-Neumann(nx=64,nc=2)";
        rd1d.mode = ast::DomainMode::Stencil1D;
        rd1d.lap1d_bc = ast::StencilBoundary::ZeroNeumann;
        rd1d.nc = 2u;
        rd1d.nx = nx;
        rd1d.ny = 1u;
        rd1d.has_transcendental = false;
        rd1d.exprs = {
            "p[1] + u[0]*u[0]*u[1] - (p[2] + 1.0)*u[0] + p[0]*lap1d(0)",
            "p[2]*u[0] - u[0]*u[0]*u[1] + p[0]*lap1d(1)"};
        rd1d.params = {0.02 / (dx * dx), 1.0, 3.0};
        rd1d.t = 0.0;
        rd1d.y.resize(2u * nx);
        rd1d.v.resize(2u * nx);
        for (std::size_t i = 0u; i < nx; ++i) {
            const double x = static_cast<double>(i + 1u) * dx;
            rd1d.y[2u * i] = 1.0 + std::sin(2.0 * 3.14159265358979323846 * x);
            rd1d.y[2u * i + 1u] = 3.0 + 0.1 * std::cos(3.0 * x);
            rd1d.v[2u * i] = std::cos(0.3 * static_cast<double>(i));
            rd1d.v[2u * i + 1u] = std::sin(0.2 * static_cast<double>(i));
        }
        cases.push_back(std::move(rd1d));
    }

    {
        const std::size_t nx = 64u;
        ParityCase rd1p;
        rd1p.name = "RD1D-Periodic(nx=64,nc=1)";
        rd1p.mode = ast::DomainMode::Stencil1D;
        rd1p.lap1d_bc = ast::StencilBoundary::Periodic;
        rd1p.nc = 1u;
        rd1p.nx = nx;
        rd1p.ny = 1u;
        rd1p.has_transcendental = true;
        rd1p.exprs = {"p[0]*lap1d_periodic(0) + tanh(u[0]) - 0.1*u[0]^3"};
        rd1p.params = {1.25};
        rd1p.t = 0.0;
        rd1p.y.resize(nx);
        rd1p.v.resize(nx);
        for (std::size_t i = 0u; i < nx; ++i) {
            rd1p.y[i] = 0.5 * std::sin(0.2 * static_cast<double>(i));
            rd1p.v[i] = 0.3 * std::cos(0.15 * static_cast<double>(i));
        }
        cases.push_back(std::move(rd1p));
    }

    {
        const std::size_t side = 32u;
        ParityCase ac2d;
        ac2d.name = "AllenCahn2D-Periodic(32x32)";
        ac2d.mode = ast::DomainMode::Stencil2D;
        ac2d.lap1d_bc = ast::StencilBoundary::ZeroNeumann;
        ac2d.nc = 1u;
        ac2d.nx = side;
        ac2d.ny = side;
        ac2d.has_transcendental = false;
        ac2d.exprs = {"p[0]*lap2d_periodic(0) + u[0] - u[0]*u[0]*u[0]"};
        ac2d.params = {0.0025 * static_cast<double>(side * side) * 0.25};
        ac2d.t = 0.0;
        ac2d.y.resize(side * side);
        ac2d.v.resize(side * side);
        for (std::size_t j = 0u; j < side; ++j) {
            for (std::size_t i = 0u; i < side; ++i) {
                const double xx = -1.0 + static_cast<double>(i + 1u) * 2.0 / static_cast<double>(side);
                const double yy = -1.0 + static_cast<double>(j + 1u) * 2.0 / static_cast<double>(side);
                ac2d.y[j * side + i] = std::tanh((0.5 - std::sqrt(xx * xx + yy * yy)) / (0.05 * std::sqrt(2.0)));
                ac2d.v[j * side + i] = std::sin(0.1 * static_cast<double>(i + 2u * j));
            }
        }
        cases.push_back(std::move(ac2d));
    }

    {
        const std::size_t side = 16u;
        const double h2 = static_cast<double>((side + 1u) * (side + 1u));
        ParityCase gs2d;
        gs2d.name = "GrayScott2D-Neumann(16x16)";
        gs2d.mode = ast::DomainMode::Stencil2D;
        gs2d.lap1d_bc = ast::StencilBoundary::ZeroNeumann;
        gs2d.nc = 2u;
        gs2d.nx = side;
        gs2d.ny = side;
        gs2d.has_transcendental = false;
        gs2d.exprs = {
            "p[0]*lap2d_neumann(0) - u[0]*u[1]*u[1] + 0.03*(1.0 - u[0])",
            "p[1]*lap2d_neumann(1) + u[0]*u[1]*u[1] - 0.092*u[1]"};
        gs2d.params = {2.0e-5 * h2, 1.0e-5 * h2};
        gs2d.t = 0.0;
        gs2d.y.resize(2u * side * side);
        gs2d.v.resize(2u * side * side);
        for (std::size_t j = 0u; j < side; ++j) {
            for (std::size_t i = 0u; i < side; ++i) {
                const double xx = static_cast<double>(i + 1u) / static_cast<double>(side + 1u) - 0.5;
                const double yy = static_cast<double>(j + 1u) / static_cast<double>(side + 1u) - 0.5;
                const bool inside = (xx * xx + yy * yy) < (0.15 * 0.15);
                const std::size_t k = 2u * (j * side + i);
                gs2d.y[k] = inside ? 0.5 : 1.0;
                gs2d.y[k + 1u] = inside ? 0.25 : 0.0;
                gs2d.v[k] = std::cos(0.11 * static_cast<double>(i + j));
                gs2d.v[k + 1u] = std::sin(0.13 * static_cast<double>(i + 3u * j));
            }
        }
        cases.push_back(std::move(gs2d));
    }

    cases.push_back(ParityCase{
        "TranscendentalSoup", ast::DomainMode::Ode, ast::StencilBoundary::ZeroNeumann,
        3u, 1u, 1u, true,
        {"sin(y[0]+t) + cos(y[1])*exp(-0.1*y[2]) + p[0]*tanh(y[0])",
         "tan(0.3*y[1]) + log(y[2]+2.0) + sqrt(y[0]+3.0) + sinh(0.2*y[1]) - cosh(0.1*y[2])",
         "abs(y[0]-0.1) + pow(y[2]+2.0, y[1]*0.25+1.0) + min(y[0], y[1]) + max(y[1], p[1])"},
        {1.25, 0.2}, 0.35, {0.7, -0.4, 1.3}, {0.6, -0.5, 0.8}});

    std::printf("\n| Case | Dim | RHS ULP | RHS Rel | JVP ULP | JVP Rel | Compile(ms) |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|\n");

    for (const auto &pc : cases) {
        ast::RhsAstSpec cspec{};
        cspec.domain_mode = pc.mode;
        cspec.lap1d_boundary = pc.lap1d_bc;
        cspec.num_components = pc.nc;
        cspec.num_params = pc.params.size();
        cspec.grid_nx = pc.nx;
        cspec.grid_ny = pc.ny;
        cspec.expressions = pc.exprs;
        ast::RhsAstProgram prog{};
        std::string err;
        CHECK(ast::parse_and_validate(cspec, prog, err) == MOSAIC_OK);

        std::vector<const char *> c_exprs;
        c_exprs.reserve(pc.exprs.size());
        for (const auto &e : pc.exprs) c_exprs.push_back(e.c_str());
        mosaic_nvrtc_ast_spec nspec{};
        nspec.domain_mode = static_cast<int32_t>(pc.mode);
        nspec.lap1d_boundary = static_cast<int32_t>(pc.lap1d_bc);
        nspec.num_components = pc.nc;
        nspec.num_params = pc.params.size();
        nspec.grid_nx = pc.nx;
        nspec.grid_ny = pc.ny;
        nspec.expressions = c_exprs.data();
        nspec.cache_dir = cache_dir.c_str();

        mosaic_nvrtc_compile_info info{};
        mosaic_work_counters cw{};
        char err_buf[256]{};
        void *h = nullptr;
        CHECK(napi->program_compile(&nspec, &info, &cw, err_buf, sizeof(err_buf), &h) == MOSAIC_OK);
        CHECK(h != nullptr);

        const std::size_t dim = pc.y.size();
        std::vector<double> f_cpu(dim), f_cpu2(dim), jv_cpu(dim), f_gpu(dim), f_gpu2(dim), jv_gpu(dim);
        CHECK(ast::eval_rhs_cpu(prog, pc.t, pc.y.data(), dim, pc.params.data(), pc.params.size(),
                                pc.nx, pc.ny, f_cpu.data()) == MOSAIC_OK);
        CHECK(ast::eval_jvp_cpu(prog, pc.t, pc.y.data(), pc.v.data(), dim, pc.params.data(),
                                pc.params.size(), pc.nx, pc.ny, f_cpu2.data(), jv_cpu.data()) == MOSAIC_OK);

        CHECK(napi->eval_rhs_host(h, pc.t, pc.y.data(), dim, pc.params.data(), pc.params.size(),
                                  f_gpu.data(), &cw) == MOSAIC_OK);
        CHECK(napi->eval_jvp_host(h, pc.t, pc.y.data(), pc.v.data(), dim, pc.params.data(),
                                  pc.params.size(), f_gpu2.data(), jv_gpu.data(), &cw) == MOSAIC_OK);
        CHECK(cw.cuda_kernel_launches == 2u && cw.rhs_evals == 1u && cw.jvp_evals == 1u);

        long long rhs_ulp = 0, jvp_ulp = 0;
        double rhs_rel = 0.0, jvp_rel = 0.0;
        for (std::size_t k = 0u; k < dim; ++k) {
            CHECK(near_parity(f_gpu[k], f_cpu[k], pc.has_transcendental, rhs_ulp, rhs_rel));
            CHECK(near_parity(f_gpu2[k], f_cpu2[k], pc.has_transcendental, rhs_ulp, rhs_rel));
            CHECK(near_parity(jv_gpu[k], jv_cpu[k], pc.has_transcendental, jvp_ulp, jvp_rel));
        }
        std::printf("| %s | %zu | %lld | %.3e | %lld | %.3e | %.2f |\n",
                    pc.name.c_str(), dim, rhs_ulp, rhs_rel, jvp_ulp, jvp_rel,
                    static_cast<double>(info.nvrtc_compile_ns) * 1.0e-6);

        /* Also test GPU trajectory on selected systems (VanDerPol? use mu=2 for explicit; Lorenz96, RD1D, AC2D, GS2D). */
        if (pc.name == "Lorenz96(n=256)" || pc.name == "RD1D-Neumann(nx=64,nc=2)" ||
            pc.name == "AllenCahn2D-Periodic(32x32)" || pc.name == "GrayScott2D-Neumann(16x16)") {
            const double t_end = (pc.name == "Lorenz96(n=256)")
                                     ? (sanitizer_mode ? 0.15 : 0.5)
                                     : (pc.name == "RD1D-Neumann(nx=64,nc=2)")
                                           ? (sanitizer_mode ? 0.05 : 0.2)
                                           : (pc.name == "AllenCahn2D-Periodic(32x32)")
                                                 ? (sanitizer_mode ? 0.2 : 1.0)
                                                 : (sanitizer_mode ? 1.0 : 10.0);
            const std::size_t n_out = sanitizer_mode ? 11u : 21u;
            const auto t_sched = make_schedule(0.0, t_end, n_out);

            for (int method_id : {MOSAIC_NVRTC_METHOD_DOPRI5, MOSAIC_NVRTC_METHOD_TSIT5}) {
                ast::AstTrajectoryConfig ccfg{};
                ccfg.method = static_cast<ast::RkMethod>(method_id);
                ccfg.controller = ast::StepController::PredictiveCapped;
                ccfg.rtol = 1.0e-8;
                ccfg.atol = 1.0e-10;
                std::vector<double> traj_cpu(n_out * dim, 0.0), traj_gpu(n_out * dim, 0.0);
                ast::AstTrajectoryStats cst{};
                CHECK(ast::solve_trajectory_cpu(
                          prog, ccfg, pc.y.data(), dim, pc.params.data(), pc.params.size(),
                          pc.nx, pc.ny, t_sched.data(), n_out, traj_cpu.data(), cst) == MOSAIC_OK);

                mosaic_nvrtc_traj_config gcfg{};
                gcfg.method_id = method_id;
                gcfg.controller_kind = MOSAIC_NVRTC_CTRL_PREDICTIVE_CAPPED;
                gcfg.n_outputs = n_out;
                gcfg.rtol = 1.0e-8;
                gcfg.atol = 1.0e-10;
                gcfg.initial_step = 0.0;
                gcfg.min_step = 1.0e-15;
                gcfg.max_step = 1.0e30;
                gcfg.safety = 0.9;
                gcfg.min_factor = 0.2;
                gcfg.max_factor = 5.0;
                gcfg.reject_max_factor = 0.5;
                gcfg.max_attempts = 100000u;
                gcfg.flags = MOSAIC_NVRTC_FLAG_NONE;
                mosaic_nvrtc_traj_stats gst{};
                mosaic_work_counters tw{};
                CHECK(napi->trajectory_host(
                          h, &gcfg, pc.y.data(), dim, pc.params.data(), pc.params.size(),
                          t_sched.data(), traj_gpu.data(), &gst, &tw) == MOSAIC_OK);
                const double diff = max_abs_diff(traj_gpu, traj_cpu);
                std::printf("  [traj] %s %s dim=%zu out=%zu acc=%llu/%llu rej=%llu/%llu last_h=%.16e/%.16e wrms=%.16e/%.16e diff=%.3e h2d=%llu d2h=%llu launch=%llu\n",
                            pc.name.c_str(), method_id == MOSAIC_NVRTC_METHOD_TSIT5 ? "TSIT5" : "DOPRI5",
                            dim, n_out,
                            static_cast<unsigned long long>(gst.accepted_steps),
                            static_cast<unsigned long long>(cst.accepted_steps),
                            static_cast<unsigned long long>(gst.rejected_steps),
                            static_cast<unsigned long long>(cst.rejected_steps),
                            gst.last_h, cst.last_h,
                            gst.last_wrms, cst.last_wrms,
                            diff,
                            static_cast<unsigned long long>(gst.h2d_count),
                            static_cast<unsigned long long>(gst.d2h_count),
                            static_cast<unsigned long long>(gst.launch_count));
                CHECK(gst.h2d_count == 1u && gst.d2h_count == 1u && gst.launch_count == 1u);
                CHECK(gst.cooperative_launch == 0 && gst.grid_blocks == 1);
                CHECK(gst.next_output_idx == n_out);
                CHECK(tw.cuda_kernel_launches == 1u && tw.cuda_sync_ns > 0u);
                CHECK(tw.cuda_h2d_bytes == (dim + n_out + pc.params.size()) * sizeof(double));
                CHECK(tw.cuda_d2h_bytes == n_out * dim * sizeof(double) + 64u);
                CHECK(diff <= 1.0e-9);
            }
            if (pc.name == "RD1D-Neumann(nx=64,nc=2)") {
                ast::AstTrajectoryConfig fcfg{};
                fcfg.method = ast::RkMethod::Dopri5;
                fcfg.fixed_step = true;
                fcfg.initial_step = 0.0025;
                const auto fsched = make_schedule(0.0, 0.05, 11u);
                std::vector<double> f_cpu(fsched.size() * dim, 0.0), f_gpu(fsched.size() * dim, 0.0);
                ast::AstTrajectoryStats fcst{};
                CHECK(ast::solve_trajectory_cpu(
                          prog, fcfg, pc.y.data(), dim, pc.params.data(), pc.params.size(),
                          pc.nx, pc.ny, fsched.data(), fsched.size(), f_cpu.data(), fcst) == MOSAIC_OK);
                mosaic_nvrtc_traj_config fgcfg{};
                fgcfg.method_id = MOSAIC_NVRTC_METHOD_DOPRI5;
                fgcfg.controller_kind = MOSAIC_NVRTC_CTRL_INTEGRAL;
                fgcfg.n_outputs = fsched.size();
                fgcfg.rtol = 1.0e-8;
                fgcfg.atol = 1.0e-10;
                fgcfg.initial_step = 0.0025;
                fgcfg.min_step = 1.0e-15;
                fgcfg.max_step = 1.0e30;
                fgcfg.safety = 0.9;
                fgcfg.min_factor = 0.2;
                fgcfg.max_factor = 5.0;
                fgcfg.reject_max_factor = 0.5;
                fgcfg.max_attempts = 10000u;
                fgcfg.flags = MOSAIC_NVRTC_FLAG_FIXED_STEP;
                mosaic_nvrtc_traj_stats fgst{};
                mosaic_work_counters ftw{};
                CHECK(napi->trajectory_host(
                          h, &fgcfg, pc.y.data(), dim, pc.params.data(), pc.params.size(),
                          fsched.data(), f_gpu.data(), &fgst, &ftw) == MOSAIC_OK);
                const double fdiff = max_abs_diff(f_gpu, f_cpu);
                std::printf("  [fixed_traj] %s DOPRI5 diff=%.3e acc=%llu/%llu\n",
                            pc.name.c_str(), fdiff,
                            static_cast<unsigned long long>(fgst.accepted_steps),
                            static_cast<unsigned long long>(fcst.accepted_steps));
                CHECK(fdiff <= 1.0e-13);
            }
        }

        napi->program_destroy(h, &cw);
    }

    /* GPU non-differentiable / domain boundary guard check (sqrt(0) JVP -> MOSAIC_NUMERICAL_FAILURE). */
    {
        const char *e[1] = {"sqrt(y[0])"};
        mosaic_nvrtc_ast_spec s{};
        s.domain_mode = MOSAIC_NVRTC_DOMAIN_ODE;
        s.num_components = 1u;
        s.num_params = 0u;
        s.grid_nx = 1u;
        s.grid_ny = 1u;
        s.expressions = e;
        s.cache_dir = cache_dir.c_str();
        mosaic_work_counters cw{};
        char err_buf[256]{};
        void *h = nullptr;
        CHECK(napi->program_compile(&s, nullptr, &cw, err_buf, sizeof(err_buf), &h) == MOSAIC_OK);
        const double y0[1] = {0.0}, v0[1] = {1.0};
        double jv[1]{};
        CHECK(napi->eval_jvp_host(h, 0.0, y0, v0, 1u, nullptr, 0u, nullptr, jv, &cw) ==
              MOSAIC_NUMERICAL_FAILURE);
        napi->program_destroy(h, &cw);
    }

    /* L7 GPU parity: inactive branch NaN derivative in min/max fails closed on GPU too. */
    {
        const char *e[3] = {"min(y[0], pow(y[1], y[2]))", "max(y[0], pow(y[1], y[2]))", "0"};
        mosaic_nvrtc_ast_spec s{};
        s.domain_mode = MOSAIC_NVRTC_DOMAIN_ODE;
        s.num_components = 3u;
        s.num_params = 0u;
        s.grid_nx = 1u;
        s.grid_ny = 1u;
        s.expressions = e;
        s.cache_dir = cache_dir.c_str();
        mosaic_work_counters cw{};
        char err_buf[256]{};
        void *h = nullptr;
        CHECK(napi->program_compile(&s, nullptr, &cw, err_buf, sizeof(err_buf), &h) == MOSAIC_OK);
        const double ym[3] = {1.0, -2.0, 2.0}, vm[3] = {1.0, 1.0, 0.5};
        double jv[3]{};
        CHECK(napi->eval_jvp_host(h, 0.0, ym, vm, 3u, nullptr, 0u, nullptr, jv, &cw) ==
              MOSAIC_NUMERICAL_FAILURE);
        napi->program_destroy(h, &cw);
    }

    /* GPU fixed-step trajectory parity (<= 1e-13) + PI controller test on Van der Pol (mu=2.0). */
    {
        ast::RhsAstSpec cspec{};
        cspec.domain_mode = ast::DomainMode::Ode;
        cspec.num_components = 2u;
        cspec.num_params = 1u;
        cspec.expressions = {"y[1]", "p[0]*(1.0 - y[0]*y[0])*y[1] - y[0]"};
        ast::RhsAstProgram prog{};
        std::string err;
        CHECK(ast::parse_and_validate(cspec, prog, err) == MOSAIC_OK);
        const char *e[2] = {"y[1]", "p[0]*(1.0 - y[0]*y[0])*y[1] - y[0]"};
        mosaic_nvrtc_ast_spec s{};
        s.domain_mode = MOSAIC_NVRTC_DOMAIN_ODE;
        s.num_components = 2u;
        s.num_params = 1u;
        s.grid_nx = 1u;
        s.grid_ny = 1u;
        s.expressions = e;
        s.cache_dir = cache_dir.c_str();
        mosaic_work_counters cw{};
        char err_buf[256]{};
        void *h = nullptr;
        CHECK(napi->program_compile(&s, nullptr, &cw, err_buf, sizeof(err_buf), &h) == MOSAIC_OK);

        const double y0[2] = {2.0, 0.0};
        const double p[1] = {2.0};
        const auto t_sched = make_schedule(0.0, 0.2, 21u);
        ast::AstTrajectoryConfig ccfg{};
        ccfg.method = ast::RkMethod::Dopri5;
        ccfg.fixed_step = true;
        ccfg.initial_step = 0.005;
        std::vector<double> traj_cpu(t_sched.size() * 2u, 0.0), traj_gpu(t_sched.size() * 2u, 0.0);
        ast::AstTrajectoryStats cst{};
        CHECK(ast::solve_trajectory_cpu(prog, ccfg, y0, 2u, p, 1u, 1u, 1u,
                                        t_sched.data(), t_sched.size(), traj_cpu.data(), cst) == MOSAIC_OK);
        mosaic_nvrtc_traj_config gcfg{};
        gcfg.method_id = MOSAIC_NVRTC_METHOD_DOPRI5;
        gcfg.controller_kind = MOSAIC_NVRTC_CTRL_PI;
        gcfg.n_outputs = t_sched.size();
        gcfg.rtol = 1.0e-8;
        gcfg.atol = 1.0e-10;
        gcfg.initial_step = 0.005;
        gcfg.min_step = 1.0e-15;
        gcfg.max_step = 1.0e30;
        gcfg.safety = 0.9;
        gcfg.min_factor = 0.2;
        gcfg.max_factor = 5.0;
        gcfg.reject_max_factor = 0.5;
        gcfg.max_attempts = 10000u;
        gcfg.flags = MOSAIC_NVRTC_FLAG_FIXED_STEP;
        mosaic_nvrtc_traj_stats gst{};
        CHECK(napi->trajectory_host(h, &gcfg, y0, 2u, p, 1u, t_sched.data(), traj_gpu.data(), &gst, &cw) ==
              MOSAIC_OK);
        const double fixed_diff = max_abs_diff(traj_gpu, traj_cpu);
        std::printf("[fixed_vdp] diff=%.3e acc=%llu\n",
                    fixed_diff, static_cast<unsigned long long>(gst.accepted_steps));
        CHECK(fixed_diff <= 1.0e-13);

        /* Adaptive PI controller on longer horizon. */
        const auto t_long = make_schedule(0.0, 2.0, 21u);
        ccfg.fixed_step = false;
        ccfg.initial_step = 0.0;
        ccfg.controller = ast::StepController::Pi;
        traj_cpu.assign(t_long.size() * 2u, 0.0);
        traj_gpu.assign(t_long.size() * 2u, 0.0);
        CHECK(ast::solve_trajectory_cpu(prog, ccfg, y0, 2u, p, 1u, 1u, 1u,
                                        t_long.data(), t_long.size(), traj_cpu.data(), cst) == MOSAIC_OK);
        gcfg.flags = MOSAIC_NVRTC_FLAG_NONE;
        gcfg.initial_step = 0.0;
        gcfg.n_outputs = t_long.size();
        CHECK(napi->trajectory_host(h, &gcfg, y0, 2u, p, 1u, t_long.data(), traj_gpu.data(), &gst, &cw) ==
              MOSAIC_OK);
        const double pi_diff = max_abs_diff(traj_gpu, traj_cpu);
        std::printf("[pi_vdp] diff=%.3e acc=%llu\n",
                    pi_diff, static_cast<unsigned long long>(gst.accepted_steps));
        CHECK(pi_diff <= 1.0e-12);

        napi->program_destroy(h, &cw);
    }
}

}  // namespace

int main(int argc, char **argv) try {
    bool sanitizer_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
    }
    test_ast_security_and_cpu_semantics();
    test_missing_nvrtc_cpu_fallback();
    run_gpu_tests(sanitizer_mode);
    std::printf("[PASS] test_nvrtc_fast_ode\n");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
}
