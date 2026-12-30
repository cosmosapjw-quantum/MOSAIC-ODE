/* Standalone SUNDIALS CVODE 6.4.1 external comparison driver for MOSAIC-SHARED-20261230 S08.
 *
 * Implements the exact 4 frozen MOSAIC-ODE confirmation PDEs:
 *   case 0: 1D Brusselator dim=512  (m=256, Dirichlet u=1,v=3, t in [0,10], CV_BDF + band ml=mu=2)
 *   case 1: 1D Brusselator dim=2048 (m=1024, Dirichlet u=1,v=3, t in [0,10], CV_BDF + band ml=mu=2)
 *   case 2: 2D Gray-Scott  dim=2048 (32x32x2, zero-Neumann, t in [0,100], CV_BDF+SPGMR or CV_ADAMS)
 *   case 3: 2D Allen-Cahn  dim=4096 (64x64, periodic, t in [0,10], CV_BDF+SPGMR or CV_ADAMS)
 *
 * Outputs 101 x dim FP64 binary trajectory on stdout and JSON telemetry on stderr.
 * Supports --dump-rhs-y0 for independent <=1e-13 parity check against reaction_reference.py.
 */

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cvode/cvode.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_types.h>
#include <sunlinsol/sunlinsol_band.h>
#include <sunlinsol/sunlinsol_spgmr.h>
#include <sunmatrix/sunmatrix_band.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define N_OUTPUTS 101

typedef struct {
    int case_id;
    int dim;
    int side;
    double alpha;
    double A;
    double B;
} PdeCtx;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void init_state(const PdeCtx *ctx, double *y) {
    if (ctx->case_id == 0 || ctx->case_id == 1) {
        int m = ctx->dim / 2;
        for (int i = 0; i < m; ++i) {
            double x = (double)(i + 1) / (double)(m + 1);
            y[2 * i] = 1.0 + sin(2.0 * M_PI * x);
            y[2 * i + 1] = 3.0;
        }
    } else if (ctx->case_id == 2) {
        int m = ctx->side;
        for (int j = 0; j < m; ++j) {
            double yv = (double)(j + 1) / (double)(m + 1) - 0.5;
            for (int i = 0; i < m; ++i) {
                double xv = (double)(i + 1) / (double)(m + 1) - 0.5;
                int inside = (xv * xv + yv * yv) < (0.15 * 0.15);
                int k = 2 * (j * m + i);
                y[k] = inside ? 0.5 : 1.0;
                y[k + 1] = inside ? 0.25 : 0.0;
            }
        }
    } else {
        int m = ctx->side;
        for (int j = 0; j < m; ++j) {
            double yv = -1.0 + (double)(j + 1) * 2.0 / (double)m;
            for (int i = 0; i < m; ++i) {
                double xv = -1.0 + (double)(i + 1) * 2.0 / (double)m;
                double r = sqrt(xv * xv + yv * yv);
                y[j * m + i] = tanh((0.5 - r) / (0.05 * sqrt(2.0)));
            }
        }
    }
}

static void eval_rhs_raw(const PdeCtx *ctx, const double *y, double *out) {
    if (ctx->case_id == 0 || ctx->case_id == 1) {
        int m = ctx->dim / 2;
        double dx = 1.0 / (double)(m + 1);
        double coeff = ctx->alpha / (dx * dx);
        for (int i = 0; i < m; ++i) {
            double u = y[2 * i];
            double v = y[2 * i + 1];
            double ul = (i == 0) ? 1.0 : y[2 * (i - 1)];
            double ur = (i + 1 == m) ? 1.0 : y[2 * (i + 1)];
            double vl = (i == 0) ? 3.0 : y[2 * (i - 1) + 1];
            double vr = (i + 1 == m) ? 3.0 : y[2 * (i + 1) + 1];
            out[2 * i] = ctx->A + u * u * v - (ctx->B + 1.0) * u + coeff * (ul - 2.0 * u + ur);
            out[2 * i + 1] = ctx->B * u - u * u * v + coeff * (vl - 2.0 * v + vr);
        }
    } else if (ctx->case_id == 2) {
        int m = ctx->side;
        double h2 = (double)((m + 1) * (m + 1));
        for (int j = 0; j < m; ++j) {
            int jm = (j == 0) ? 0 : j - 1;
            int jp = (j + 1 == m) ? m - 1 : j + 1;
            for (int i = 0; i < m; ++i) {
                int im = (i == 0) ? 0 : i - 1;
                int ip = (i + 1 == m) ? m - 1 : i + 1;
                int k = 2 * (j * m + i);
                double u = y[k], v = y[k + 1];
                double lap_u = y[2 * (j * m + ip)] + y[2 * (j * m + im)] +
                               y[2 * (jm * m + i)] + y[2 * (jp * m + i)] - 4.0 * u;
                double lap_v = y[2 * (j * m + ip) + 1] + y[2 * (j * m + im) + 1] +
                               y[2 * (jm * m + i) + 1] + y[2 * (jp * m + i) + 1] - 4.0 * v;
                double uv2 = u * v * v;
                out[k] = 2.0e-5 * h2 * lap_u - uv2 + 0.03 * (1.0 - u);
                out[k + 1] = 1.0e-5 * h2 * lap_v + uv2 - 0.092 * v;
            }
        }
    } else {
        int m = ctx->side;
        double D = 0.0025 * (double)(m * m) * 0.25;
        for (int j = 0; j < m; ++j) {
            int jm = (j == 0) ? m - 1 : j - 1;
            int jp = (j + 1 == m) ? 0 : j + 1;
            for (int i = 0; i < m; ++i) {
                int im = (i == 0) ? m - 1 : i - 1;
                int ip = (i + 1 == m) ? 0 : i + 1;
                int k = j * m + i;
                double u = y[k];
                double lap = y[j * m + ip] + y[j * m + im] +
                             y[jm * m + i] + y[jp * m + i] - 4.0 * u;
                out[k] = D * lap + u - u * u * u;
            }
        }
    }
}

static int cv_rhs(realtype t, N_Vector y, N_Vector ydot, void *user_data) {
    (void)t;
    const PdeCtx *ctx = (const PdeCtx *)user_data;
    eval_rhs_raw(ctx, N_VGetArrayPointer(y), N_VGetArrayPointer(ydot));
    return 0;
}

static int cv_bruss_jac_band(
    realtype t, N_Vector y, N_Vector fy, SUNMatrix J, void *user_data,
    N_Vector tmp1, N_Vector tmp2, N_Vector tmp3) {
    (void)t; (void)fy; (void)tmp1; (void)tmp2; (void)tmp3;
    const PdeCtx *ctx = (const PdeCtx *)user_data;
    const double *yv = N_VGetArrayPointer(y);
    int m = ctx->dim / 2;
    double dx = 1.0 / (double)(m + 1);
    double coeff = ctx->alpha / (dx * dx);
    SUNMatZero(J);
    for (int i = 0; i < m; ++i) {
        double u = yv[2 * i], v = yv[2 * i + 1];
        sunindextype ru = 2 * i, rv = 2 * i + 1;
        SM_ELEMENT_B(J, ru, ru) = 2.0 * u * v - (ctx->B + 1.0) - 2.0 * coeff;
        SM_ELEMENT_B(J, ru, rv) = u * u;
        SM_ELEMENT_B(J, rv, ru) = ctx->B - 2.0 * u * v;
        SM_ELEMENT_B(J, rv, rv) = -u * u - 2.0 * coeff;
        if (i > 0) {
            SM_ELEMENT_B(J, ru, ru - 2) = coeff;
            SM_ELEMENT_B(J, rv, rv - 2) = coeff;
        }
        if (i + 1 < m) {
            SM_ELEMENT_B(J, ru, ru + 2) = coeff;
            SM_ELEMENT_B(J, rv, rv + 2) = coeff;
        }
    }
    return 0;
}

static int parse_int_strict(const char *s, int *out) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < -2147483648L || v > 2147483647L) return 0;
    *out = (int)v;
    return 1;
}

static int parse_long_strict(const char *s, long *out) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return 0;
    *out = v;
    return 1;
}

static int parse_double_strict(const char *s, double *out) {
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v)) return 0;
    *out = v;
    return 1;
}

int main(int argc, char **argv) {
    int case_id = -1;
    double rtol = 1e-6, atol = 1e-8;
    int dump_rhs = 0;
    int use_adams = 0;
    long max_steps = 200000;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--version") == 0) {
            printf("%s\n", SUNDIALS_VERSION);
            return 0;
        } else if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            if (!parse_int_strict(argv[++i], &case_id)) {
                fprintf(stderr, "{\"error\":\"invalid --case\"}\n"); return 2;
            }
        } else if (strcmp(argv[i], "--rtol") == 0 && i + 1 < argc) {
            if (!parse_double_strict(argv[++i], &rtol)) {
                fprintf(stderr, "{\"error\":\"invalid --rtol\"}\n"); return 2;
            }
        } else if (strcmp(argv[i], "--atol") == 0 && i + 1 < argc) {
            if (!parse_double_strict(argv[++i], &atol)) {
                fprintf(stderr, "{\"error\":\"invalid --atol\"}\n"); return 2;
            }
        } else if (strcmp(argv[i], "--max-steps") == 0 && i + 1 < argc) {
            if (!parse_long_strict(argv[++i], &max_steps)) {
                fprintf(stderr, "{\"error\":\"invalid --max-steps\"}\n"); return 2;
            }
        } else if (strcmp(argv[i], "--adams") == 0) use_adams = 1;
        else if (strcmp(argv[i], "--dump-rhs-stdin") == 0) dump_rhs = 1;
        else { fprintf(stderr, "{\"error\":\"unknown arg: %s\"}\n", argv[i]); return 2; }
    }
    if (case_id < 0 || case_id > 3) {
        fprintf(stderr, "{\"error\":\"invalid case\"}\n");
        return 2;
    }
    if (!dump_rhs && (!(rtol > 0.0) || !(atol >= 0.0) || max_steps <= 0)) {
        fprintf(stderr, "{\"error\":\"invalid tolerances or max_steps\"}\n");
        return 2;
    }

    PdeCtx ctx = {0};
    ctx.case_id = case_id;
    ctx.alpha = 0.02; ctx.A = 1.0; ctx.B = 3.0;
    if (case_id == 0) { ctx.dim = 512; ctx.side = 256; }
    else if (case_id == 1) { ctx.dim = 2048; ctx.side = 1024; }
    else if (case_id == 2) { ctx.dim = 2048; ctx.side = 32; }
    else { ctx.dim = 4096; ctx.side = 64; }

    if (dump_rhs) {
        double *yin = (double *)malloc((size_t)ctx.dim * sizeof(double));
        double *fout = (double *)malloc((size_t)ctx.dim * sizeof(double));
        if (!yin || !fout) { free(yin); free(fout); return 3; }
        if (fread(yin, sizeof(double), (size_t)ctx.dim, stdin) != (size_t)ctx.dim) {
            free(yin); free(fout); return 4;
        }
        eval_rhs_raw(&ctx, yin, fout);
        int w_ok = (fwrite(fout, sizeof(double), (size_t)ctx.dim, stdout) == (size_t)ctx.dim);
        free(yin); free(fout);
        return w_ok ? 0 : 5;
    }

    double t_end = (case_id == 2) ? 100.0 : 10.0;
    double *traj = (double *)malloc((size_t)N_OUTPUTS * (size_t)ctx.dim * sizeof(double));
    if (!traj) return 3;

    SUNContext sunctx = NULL;
    if (SUNContext_Create(NULL, &sunctx) != 0) { free(traj); return 10; }
    N_Vector y = N_VNew_Serial((sunindextype)ctx.dim, sunctx);
    if (!y) { SUNContext_Free(&sunctx); free(traj); return 11; }
    init_state(&ctx, N_VGetArrayPointer(y));
    memcpy(traj, N_VGetArrayPointer(y), (size_t)ctx.dim * sizeof(double));

    double t0_wall = now_sec();

    int lmm = use_adams ? CV_ADAMS : CV_BDF;
    void *cvode_mem = CVodeCreate(lmm, sunctx);
    if (!cvode_mem) { N_VDestroy(y); SUNContext_Free(&sunctx); free(traj); return 12; }

    int flag = CVodeInit(cvode_mem, cv_rhs, 0.0, y);
    if (flag != CV_SUCCESS) goto fail;
    flag = CVodeSetUserData(cvode_mem, &ctx);
    if (flag != CV_SUCCESS) goto fail;
    flag = CVodeSStolerances(cvode_mem, rtol, atol);
    if (flag != CV_SUCCESS) goto fail;
    flag = CVodeSetMaxNumSteps(cvode_mem, max_steps);
    if (flag != CV_SUCCESS) goto fail;

    SUNMatrix A = NULL;
    SUNLinearSolver LS = NULL;
    if (case_id < 2 && !use_adams) {
        A = SUNBandMatrix((sunindextype)ctx.dim, 2, 2, sunctx);
        LS = SUNLinSol_Band(y, A, sunctx);
        if (!A || !LS) { flag = -99; goto fail_ls; }
        flag = CVodeSetLinearSolver(cvode_mem, LS, A);
        if (flag != CV_SUCCESS) goto fail_ls;
        flag = CVodeSetJacFn(cvode_mem, cv_bruss_jac_band);
        if (flag != CV_SUCCESS) goto fail_ls;
    } else if (!use_adams) {
        LS = SUNLinSol_SPGMR(y, SUN_PREC_NONE, 0, sunctx);
        if (!LS) { flag = -98; goto fail_ls; }
        flag = CVodeSetLinearSolver(cvode_mem, LS, NULL);
        if (flag != CV_SUCCESS) goto fail_ls;
    }

    for (int k = 1; k < N_OUTPUTS; ++k) {
        realtype tout = (t_end * (double)k) / (double)(N_OUTPUTS - 1);
        realtype tret = 0.0;
        flag = CVode(cvode_mem, tout, y, &tret, CV_NORMAL);
        if (flag < 0) goto fail_ls;
        memcpy(traj + (size_t)k * (size_t)ctx.dim, N_VGetArrayPointer(y),
               (size_t)ctx.dim * sizeof(double));
    }

    double elapsed = now_sec() - t0_wall;
    long int nsteps = 0, nfevals = 0, nlinsetups = 0, nnetfails = 0, njevals = 0;
    if (CVodeGetNumSteps(cvode_mem, &nsteps) != CV_SUCCESS ||
        CVodeGetNumRhsEvals(cvode_mem, &nfevals) != CV_SUCCESS ||
        CVodeGetNumLinSolvSetups(cvode_mem, &nlinsetups) != CV_SUCCESS ||
        CVodeGetNumErrTestFails(cvode_mem, &nnetfails) != CV_SUCCESS ||
        (case_id < 2 && !use_adams && CVodeGetNumJacEvals(cvode_mem, &njevals) != CV_SUCCESS)) {
        flag = -96;
        goto fail_ls;
    }

    if (fwrite(traj, sizeof(double), (size_t)N_OUTPUTS * (size_t)ctx.dim, stdout) !=
        (size_t)N_OUTPUTS * (size_t)ctx.dim) {
        flag = -97;
        goto fail_ls;
    }
    fflush(stdout);

    fprintf(stderr,
            "{\"success\":true,\"case_id\":%d,\"dim\":%d,\"lmm\":\"%s\","
            "\"linsol\":\"%s\",\"rtol\":%.17g,\"atol\":%.17g,"
            "\"seconds\":%.9f,\"nsteps\":%ld,\"nfevals\":%ld,\"njevals\":%ld,"
            "\"nlinsetups\":%ld,\"netfails\":%ld,\"version\":\"%s\"}\n",
            case_id, ctx.dim, use_adams ? "CV_ADAMS" : "CV_BDF",
            (case_id < 2 && !use_adams) ? "band_jac" : (use_adams ? "fixed_point" : "spgmr_jtv"),
            rtol, atol, elapsed, nsteps, nfevals, njevals, nlinsetups, nnetfails,
            SUNDIALS_VERSION);

    CVodeFree(&cvode_mem);
    if (LS) SUNLinSolFree(LS);
    if (A) SUNMatDestroy(A);
    N_VDestroy(y);
    SUNContext_Free(&sunctx);
    free(traj);
    return 0;

fail_ls:
    CVodeFree(&cvode_mem);
    if (LS) SUNLinSolFree(LS);
    if (A) SUNMatDestroy(A);
fail:
    fprintf(stderr, "{\"success\":false,\"flag\":%d,\"case_id\":%d}\n", flag, case_id);
    if (cvode_mem) CVodeFree(&cvode_mem);
    N_VDestroy(y);
    SUNContext_Free(&sunctx);
    free(traj);
    return 1;
}
