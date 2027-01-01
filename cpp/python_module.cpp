#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include "mosaic_ode/c_api.h"
#include "mosaic_ode/integrated_driver.hpp"
#include "mosaic_ode/poly_backbone.hpp"
#include "mosaic_ode/poly_session.hpp"
#include "mosaic_ode/rhs_ast.hpp"
#include "mosaic_ode/step_audit_jsonl.hpp"
#include "mosaic_ode/work_model.hpp"
#include "weaveode/c_api.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

PyArrayObject *require_array(PyObject *object, int ndim, const char *name) {
    if (!PyArray_Check(object)) {
        PyErr_Format(PyExc_TypeError, "%s must be a NumPy array", name);
        return nullptr;
    }
    auto *array = reinterpret_cast<PyArrayObject *>(object);
    if (PyArray_TYPE(array) != NPY_DOUBLE) {
        PyErr_Format(PyExc_TypeError, "%s must have dtype float64", name);
        return nullptr;
    }
    if (PyArray_NDIM(array) != ndim) {
        PyErr_Format(PyExc_ValueError, "%s must have %d dimensions", name, ndim);
        return nullptr;
    }
    if (!PyArray_IS_C_CONTIGUOUS(array) || !PyArray_ISALIGNED(array)) {
        PyErr_Format(PyExc_ValueError, "%s must be C-contiguous and aligned", name);
        return nullptr;
    }
    return array;
}

bool raise_status(weaveode_status status, const char *operation) {
    if (status == WEAVEODE_OK) {
        return true;
    }
    PyObject *type = status == WEAVEODE_INVALID_ARGUMENT ? PyExc_ValueError : PyExc_RuntimeError;
    PyErr_Format(type, "%s failed with native status %d", operation, static_cast<int>(status));
    return false;
}

PyObject *py_wrms_scores(PyObject *, PyObject *args) {
    PyObject *residual_object = nullptr;
    PyObject *scale_object = nullptr;
    if (!PyArg_ParseTuple(args, "OO:wrms_scores", &residual_object, &scale_object)) {
        return nullptr;
    }
    PyArrayObject *residuals = require_array(residual_object, 2, "residuals");
    PyArrayObject *scales = require_array(scale_object, 1, "scales");
    if (residuals == nullptr || scales == nullptr) {
        return nullptr;
    }
    const npy_intp n_candidates = PyArray_DIM(residuals, 0);
    const npy_intp dimension = PyArray_DIM(residuals, 1);
    if (PyArray_DIM(scales, 0) != dimension) {
        PyErr_SetString(PyExc_ValueError, "scales length must equal residual dimension");
        return nullptr;
    }
    npy_intp output_shape[1] = {n_candidates};
    PyObject *output_object = PyArray_SimpleNew(1, output_shape, NPY_DOUBLE);
    if (output_object == nullptr) {
        return nullptr;
    }
    auto *output = reinterpret_cast<PyArrayObject *>(output_object);
    const auto status = weaveode_wrms_scores(
        static_cast<const double *>(PyArray_DATA(residuals)),
        static_cast<std::size_t>(n_candidates),
        static_cast<std::size_t>(dimension),
        static_cast<const double *>(PyArray_DATA(scales)),
        static_cast<double *>(PyArray_DATA(output)));
    if (!raise_status(status, "wrms_scores")) {
        Py_DECREF(output_object);
        return nullptr;
    }
    return output_object;
}

PyObject *py_poly_bdf1_scores(PyObject *, PyObject *args) {
    PyObject *candidate_object = nullptr;
    PyObject *coefficient_object = nullptr;
    double y_prev = 0.0;
    double h = 0.0;
    double atol = 0.0;
    double rtol = 0.0;
    if (!PyArg_ParseTuple(args, "OddOdd:poly_bdf1_scores", &candidate_object, &y_prev, &h,
                          &coefficient_object, &atol, &rtol)) {
        return nullptr;
    }
    PyArrayObject *candidates = require_array(candidate_object, 1, "candidates");
    PyArrayObject *coefficients = require_array(coefficient_object, 1, "coefficients");
    if (candidates == nullptr || coefficients == nullptr) {
        return nullptr;
    }
    const npy_intp count = PyArray_DIM(candidates, 0);
    const npy_intp coefficient_count = PyArray_DIM(coefficients, 0);
    npy_intp output_shape[1] = {count};
    PyObject *output_object = PyArray_SimpleNew(1, output_shape, NPY_DOUBLE);
    if (output_object == nullptr) {
        return nullptr;
    }
    auto *output = reinterpret_cast<PyArrayObject *>(output_object);
    const auto status = weaveode_poly_bdf1_scores(
        static_cast<const double *>(PyArray_DATA(candidates)), static_cast<std::size_t>(count),
        y_prev, h, static_cast<const double *>(PyArray_DATA(coefficients)),
        static_cast<std::size_t>(coefficient_count), atol, rtol,
        static_cast<double *>(PyArray_DATA(output)));
    if (!raise_status(status, "poly_bdf1_scores")) {
        Py_DECREF(output_object);
        return nullptr;
    }
    return output_object;
}


PyObject *py_vector_bdf1_scores_from_rhs(PyObject *, PyObject *args) {
    PyObject *candidate_object = nullptr;
    PyObject *rhs_object = nullptr;
    PyObject *previous_object = nullptr;
    PyObject *atol_object = nullptr;
    double h = 0.0;
    double rtol = 0.0;
    if (!PyArg_ParseTuple(args, "OOOdOd:vector_bdf1_scores_from_rhs", &candidate_object,
                          &rhs_object, &previous_object, &h, &atol_object, &rtol)) {
        return nullptr;
    }
    PyArrayObject *candidates = require_array(candidate_object, 2, "candidates");
    PyArrayObject *rhs_values = require_array(rhs_object, 2, "rhs_values");
    PyArrayObject *previous = require_array(previous_object, 1, "previous");
    PyArrayObject *atol = require_array(atol_object, 1, "atol");
    if (candidates == nullptr || rhs_values == nullptr || previous == nullptr || atol == nullptr) {
        return nullptr;
    }
    const npy_intp n_candidates = PyArray_DIM(candidates, 0);
    const npy_intp dimension = PyArray_DIM(candidates, 1);
    if (PyArray_DIM(rhs_values, 0) != n_candidates || PyArray_DIM(rhs_values, 1) != dimension ||
        PyArray_DIM(previous, 0) != dimension || PyArray_DIM(atol, 0) != dimension) {
        PyErr_SetString(PyExc_ValueError, "vector BDF1 inputs have incompatible shapes");
        return nullptr;
    }
    npy_intp output_shape[1] = {n_candidates};
    PyObject *output_object = PyArray_SimpleNew(1, output_shape, NPY_DOUBLE);
    if (output_object == nullptr) {
        return nullptr;
    }
    auto *output = reinterpret_cast<PyArrayObject *>(output_object);
    const auto status = weaveode_vector_bdf1_scores_from_rhs(
        static_cast<const double *>(PyArray_DATA(candidates)),
        static_cast<const double *>(PyArray_DATA(rhs_values)),
        static_cast<std::size_t>(n_candidates), static_cast<std::size_t>(dimension),
        static_cast<const double *>(PyArray_DATA(previous)), h,
        static_cast<const double *>(PyArray_DATA(atol)), rtol,
        static_cast<double *>(PyArray_DATA(output)));
    if (!raise_status(status, "vector_bdf1_scores_from_rhs")) {
        Py_DECREF(output_object);
        return nullptr;
    }
    return output_object;
}

PyObject *py_radius_components(PyObject *, PyObject *args) {
    PyObject *point_object = nullptr;
    double radius = 0.0;
    if (!PyArg_ParseTuple(args, "Od:radius_components", &point_object, &radius)) {
        return nullptr;
    }
    PyArrayObject *points = require_array(point_object, 2, "points");
    if (points == nullptr) {
        return nullptr;
    }
    const npy_intp n_points = PyArray_DIM(points, 0);
    const npy_intp dimension = PyArray_DIM(points, 1);
    npy_intp output_shape[1] = {n_points};
    PyObject *output_object = PyArray_SimpleNew(1, output_shape, NPY_INT64);
    if (output_object == nullptr) {
        return nullptr;
    }
    auto *output = reinterpret_cast<PyArrayObject *>(output_object);
    const auto status = weaveode_radius_components(
        static_cast<const double *>(PyArray_DATA(points)), static_cast<std::size_t>(n_points),
        static_cast<std::size_t>(dimension), radius,
        static_cast<std::int64_t *>(PyArray_DATA(output)));
    if (!raise_status(status, "radius_components")) {
        Py_DECREF(output_object);
        return nullptr;
    }
    return output_object;
}

mosaic_status py_never_called_rhs(void *, double, const double *, std::size_t, double *) {
    return MOSAIC_CALLBACK_FAILURE;
}
mosaic_status py_never_called_jac(void *, double, const double *, std::size_t, double *) {
    return MOSAIC_CALLBACK_FAILURE;
}
mosaic_status py_never_called_band(
    void *, double, const double *, std::size_t, std::size_t, std::size_t, double *) {
    return MOSAIC_CALLBACK_FAILURE;
}
mosaic_status py_never_called_jvp(
    void *, double, const double *, const double *, std::size_t, double *) {
    return MOSAIC_CALLBACK_FAILURE;
}
mosaic_status py_never_called_dt(void *, double, const double *, std::size_t, double *) {
    return MOSAIC_CALLBACK_FAILURE;
}

PyObject *py_moving_wrms_guard(PyObject *, PyObject *args) {
    PyObject *y0_obj = nullptr;
    PyObject *y1_obj = nullptr;
    PyObject *dy_obj = nullptr;
    PyObject *eh_obj = nullptr;
    PyObject *de_obj = nullptr;
    PyObject *atol_obj = nullptr;
    double rtol = 0.0;
    if (!PyArg_ParseTuple(
            args, "OOOOOOd:moving_wrms_guard", &y0_obj, &y1_obj, &dy_obj, &eh_obj, &de_obj,
            &atol_obj, &rtol)) {
        return nullptr;
    }
    PyArrayObject *y0 = require_array(y0_obj, 1, "y0");
    PyArrayObject *y1 = require_array(y1_obj, 1, "y1_hat");
    PyArrayObject *dy = require_array(dy_obj, 1, "dy_bound");
    PyArrayObject *eh = require_array(eh_obj, 1, "e_hat");
    PyArrayObject *de = require_array(de_obj, 1, "de_bound");
    PyArrayObject *atol = require_array(atol_obj, 1, "atol");
    if (!y0 || !y1 || !dy || !eh || !de || !atol) {
        return nullptr;
    }
    const npy_intp dim = PyArray_DIM(y0, 0);
    if (PyArray_DIM(y1, 0) != dim || PyArray_DIM(dy, 0) != dim || PyArray_DIM(eh, 0) != dim ||
        PyArray_DIM(de, 0) != dim || PyArray_DIM(atol, 0) != dim) {
        PyErr_SetString(PyExc_ValueError, "moving_wrms_guard arrays must share the same length");
        return nullptr;
    }
    mosaic_wrms_guard_result_v2 res{};
    const mosaic_status st = mosaic_wrms_guard_v2(
        static_cast<const double *>(PyArray_DATA(y0)),
        static_cast<const double *>(PyArray_DATA(y1)),
        static_cast<const double *>(PyArray_DATA(dy)),
        static_cast<const double *>(PyArray_DATA(eh)),
        static_cast<const double *>(PyArray_DATA(de)),
        static_cast<std::size_t>(dim),
        static_cast<const double *>(PyArray_DATA(atol)),
        rtol,
        &res);
    if (st == MOSAIC_INVALID_ARGUMENT) {
        PyErr_SetString(PyExc_ValueError, "moving_wrms_guard received invalid arguments");
        return nullptr;
    }
    if (st == MOSAIC_NUMERICAL_FAILURE) {
        PyErr_SetString(PyExc_RuntimeError, "moving_wrms_guard encountered non-finite inputs");
        return nullptr;
    }
    return Py_BuildValue(
        "{s:i,s:i,s:d,s:d,s:d,s:d,s:d,s:d}",
        "status", static_cast<int>(res.status),
        "verdict", static_cast<int>(res.verdict),
        "eps_hat", res.eps_hat,
        "rho", res.rho,
        "kappa_s", res.kappa_s,
        "b_guard", res.b_guard,
        "eps_lower", res.eps_lower,
        "eps_upper", res.eps_upper);
}

PyObject *py_query_capabilities_v2(PyObject *, PyObject *args, PyObject *kwargs) {
    PyObject *dimension_arg = nullptr;
    int system_scope = 0;
    int regime = 0;
    int derivative_policy = 0;
    int is_autonomous = 1;
    int has_rhs = 1;
    int has_jacobian_dense = 0;
    int has_jacobian_banded = 0;
    int has_jvp = 0;
    int has_time_derivative = 0;
    int has_banded_structure = 0;
    int has_sparse_pattern = 0;
    int has_separable_fft = 0;
    int has_damped_rotation_carrier = 0;
    int has_events = 0;
    PyObject *max_dense_arg = nullptr;
    int allow_matrix_free = 0;
    int replay_safe_callbacks = 0;
    int allow_gpu_cowork = 0;
    int request_dense_output = 0;
    int has_vector_atol = 0;
    int allow_window_escalation = 0;
    int allow_homotopy_escalation = 0;
    int allow_experimental_mass_matrix = 0;
    int allow_research_dae = 0;

    static char *kwlist[] = {
        const_cast<char *>("dimension"),
        const_cast<char *>("system_scope"),
        const_cast<char *>("regime"),
        const_cast<char *>("derivative_policy"),
        const_cast<char *>("is_autonomous"),
        const_cast<char *>("has_rhs"),
        const_cast<char *>("has_jacobian_dense"),
        const_cast<char *>("has_jacobian_banded"),
        const_cast<char *>("has_jvp"),
        const_cast<char *>("has_time_derivative"),
        const_cast<char *>("has_banded_structure"),
        const_cast<char *>("has_sparse_pattern"),
        const_cast<char *>("has_separable_fft"),
        const_cast<char *>("has_damped_rotation_carrier"),
        const_cast<char *>("has_events"),
        const_cast<char *>("max_dense_dimension"),
        const_cast<char *>("allow_matrix_free"),
        const_cast<char *>("replay_safe_callbacks"),
        const_cast<char *>("allow_gpu_cowork"),
        const_cast<char *>("request_dense_output"),
        const_cast<char *>("has_vector_atol"),
        const_cast<char *>("allow_window_escalation"),
        const_cast<char *>("allow_homotopy_escalation"),
        const_cast<char *>("allow_experimental_mass_matrix"),
        const_cast<char *>("allow_research_dae"),
        nullptr
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|iiipppppppppppOppppppppp:query_capabilities_v2", kwlist,
            &dimension_arg, &system_scope, &regime, &derivative_policy, &is_autonomous, &has_rhs,
            &has_jacobian_dense, &has_jacobian_banded, &has_jvp, &has_time_derivative,
            &has_banded_structure, &has_sparse_pattern, &has_separable_fft,
            &has_damped_rotation_carrier, &has_events, &max_dense_arg, &allow_matrix_free,
            &replay_safe_callbacks, &allow_gpu_cowork, &request_dense_output, &has_vector_atol,
            &allow_window_escalation, &allow_homotopy_escalation,
            &allow_experimental_mass_matrix, &allow_research_dae)) {
        return nullptr;
    }

    // PyArg's K format masks negative and oversized integers. Check size_t
    // bounds while retaining support for Python's integer index protocol.
    const auto read_size = [](PyObject *arg, std::size_t &out) {
        PyObject *index = PyNumber_Index(arg);
        if (!index) return false;
        out = PyLong_AsSize_t(index);
        Py_DECREF(index);
        return !PyErr_Occurred();
    };
    mosaic_system_vtable_v2 sys{};
    mosaic_solver_options_v2 opts{};
    mosaic_default_solver_options_v2(&opts);
    if (!read_size(dimension_arg, sys.dimension) ||
        (max_dense_arg && !read_size(max_dense_arg, opts.max_dense_dimension))) {
        return nullptr;
    }
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.is_autonomous = is_autonomous ? 1u : 0u;
    sys.has_banded_structure = has_banded_structure ? 1u : 0u;
    sys.has_sparse_pattern = has_sparse_pattern ? 1u : 0u;
    sys.has_separable_fft_declaration = has_separable_fft ? 1u : 0u;
    sys.has_damped_rotation_carrier = has_damped_rotation_carrier ? 1u : 0u;
    sys.has_events = has_events ? 1u : 0u;
    sys.rhs = has_rhs ? py_never_called_rhs : nullptr;
    sys.jacobian_dense = has_jacobian_dense ? py_never_called_jac : nullptr;
    sys.jacobian_banded = has_jacobian_banded ? py_never_called_band : nullptr;
    sys.jvp = has_jvp ? py_never_called_jvp : nullptr;
    sys.time_derivative = has_time_derivative ? py_never_called_dt : nullptr;

    opts.allow_matrix_free = allow_matrix_free ? 1u : 0u;
    opts.replay_safe_callbacks = replay_safe_callbacks ? 1u : 0u;
    opts.allow_gpu_cowork = allow_gpu_cowork ? 1u : 0u;
    opts.request_dense_output = request_dense_output ? 1u : 0u;
    opts.has_vector_atol = has_vector_atol ? 1u : 0u;
    opts.allow_window_escalation = allow_window_escalation ? 1u : 0u;
    opts.allow_homotopy_escalation = allow_homotopy_escalation ? 1u : 0u;
    opts.allow_experimental_mass_matrix = allow_experimental_mass_matrix ? 1u : 0u;
    opts.allow_research_dae = allow_research_dae ? 1u : 0u;

    mosaic_capabilities_result_v2 cap{};
    if (system_scope < 0 || system_scope > MOSAIC_SYSTEM_DAE ||
        regime < 0 || regime > MOSAIC_REGIME_BRANCH_CRITICAL ||
        derivative_policy < 0 || derivative_policy > MOSAIC_DERIV_ALLOW_FD) {
        // Preserve the C refusal contract without an out-of-range enum cast.
        cap.status = MOSAIC_INVALID_ARGUMENT;
        cap.refusal = MOSAIC_REFUSAL_ABI_MISMATCH;
        cap.primary_route = MOSAIC_ROUTE_DOPRI5_RHS;
        cap.reason = "out-of-range enum value across C ABI boundary";
    } else {
        sys.system_scope = static_cast<mosaic_system_scope>(system_scope);
        opts.regime = static_cast<mosaic_problem_regime>(regime);
        opts.derivative_policy = static_cast<mosaic_derivative_policy>(derivative_policy);
        (void)mosaic_query_capabilities_v2(&sys, &opts, &cap);
    }
    return Py_BuildValue(
        "{s:i,s:i,s:i,s:k,s:O,s:O,s:O,s:s}",
        "status", static_cast<int>(cap.status),
        "refusal", static_cast<int>(cap.refusal),
        "primary_route", static_cast<int>(cap.primary_route),
        "eligible_route_mask", static_cast<unsigned long>(cap.eligible_route_mask),
        "gpu_cowork_eligible", cap.gpu_cowork_eligible ? Py_True : Py_False,
        "shadow_probe_eligible", cap.shadow_probe_eligible ? Py_True : Py_False,
        "fd_fallback_active", cap.fd_fallback_active ? Py_True : Py_False,
        "reason", cap.reason != nullptr ? cap.reason : "");
}

std::uint64_t dict_get_u64(PyObject *dict, const char *key) {
    PyObject *val = PyDict_GetItemString(dict, key);
    if (val == nullptr || val == Py_None) return 0ULL;
    const unsigned long long v = PyLong_AsUnsignedLongLong(val);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        return 0ULL;
    }
    return static_cast<std::uint64_t>(v);
}

PyObject *u128_to_pylong(mosaic_ode::u128 value) {
    const std::uint64_t hi = static_cast<std::uint64_t>(value >> 64);
    const std::uint64_t lo = static_cast<std::uint64_t>(value);
    if (hi == 0) {
        return PyLong_FromUnsignedLongLong(lo);
    }
    PyObject *py_hi = PyLong_FromUnsignedLongLong(hi);
    PyObject *py_shift = PyLong_FromLong(64);
    PyObject *py_lo = PyLong_FromUnsignedLongLong(lo);
    if (!py_hi || !py_shift || !py_lo) {
        Py_XDECREF(py_hi);
        Py_XDECREF(py_shift);
        Py_XDECREF(py_lo);
        return nullptr;
    }
    PyObject *shifted = PyNumber_Lshift(py_hi, py_shift);
    Py_DECREF(py_hi);
    Py_DECREF(py_shift);
    if (!shifted) {
        Py_DECREF(py_lo);
        return nullptr;
    }
    PyObject *res = PyNumber_Or(shifted, py_lo);
    Py_DECREF(shifted);
    Py_DECREF(py_lo);
    return res;
}

PyObject *py_estimate_cpu_work_ir(PyObject *, PyObject *args, PyObject *kwargs) {
    PyObject *counters_obj = nullptr;
    unsigned long long dimension = 0;
    unsigned long long rhs_ir_cost = 50;
    static char *kwlist[] = {
        const_cast<char *>("counters"),
        const_cast<char *>("dimension"),
        const_cast<char *>("rhs_ir_cost"),
        nullptr,
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OK|K:estimate_cpu_work_ir", kwlist, &counters_obj, &dimension,
            &rhs_ir_cost)) {
        return nullptr;
    }
    if (!PyDict_Check(counters_obj)) {
        PyErr_SetString(PyExc_TypeError, "counters must be a dict");
        return nullptr;
    }
    mosaic_work_counters c{};
    mosaic_work_counters_reset(&c);
    c.rhs_evals = dict_get_u64(counters_obj, "rhs_evals");
    c.jvp_evals = dict_get_u64(counters_obj, "jvp_evals");
    c.jacobian_evals = dict_get_u64(counters_obj, "jacobian_evals");
    c.time_deriv_evals = dict_get_u64(counters_obj, "time_deriv_evals");
    c.fd_rhs_evals = dict_get_u64(counters_obj, "fd_rhs_evals");
    c.linear_factorizations = dict_get_u64(counters_obj, "linear_factorizations");
    c.linear_solves = dict_get_u64(counters_obj, "linear_solves");
    c.krylov_iterations = dict_get_u64(counters_obj, "krylov_iterations");

    const auto ir = mosaic_ode::WorkModelCpu::estimate_total_ir(
        c, static_cast<std::size_t>(dimension),
        mosaic_ode::RhsCostSpec::declared(static_cast<std::uint64_t>(rhs_ir_cost)));
    if (!ir.has_value()) {
        PyErr_SetString(PyExc_OverflowError, "WorkModelCpu Ir estimate overflowed uint128");
        return nullptr;
    }
    return u128_to_pylong(*ir);
}

struct PyOdeCallbackCtx {
    PyObject *rhs_fn{nullptr};
    PyObject *jac_fn{nullptr};
    PyObject *jac_banded_fn{nullptr};
    PyObject *jvp_fn{nullptr};
    PyObject *dt_fn{nullptr};
    const mosaic_ode::DampedRotationFlow *lawson_subtract_flow{nullptr};
    std::vector<double> lawson_ay_scratch;
    bool had_py_error{false};
};

struct PyEventBridgeCtx {
    PyObject *fn{nullptr};
    bool *had_py_error{nullptr};
};

mosaic_status py_bridge_rhs(
    void *raw_ctx, double t, const double *y, std::size_t dim, double *out) {
    auto *ctx = static_cast<PyOdeCallbackCtx *>(raw_ctx);
    npy_intp dims[1] = {static_cast<npy_intp>(dim)};
    PyObject *y_arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!y_arr) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(y_arr)), y, dim * sizeof(double));
    PyObject *res = PyObject_CallFunction(ctx->rhs_fn, "dO", t, y_arr);
    Py_DECREF(y_arr);
    if (!res) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    PyObject *arr_obj = PyArray_FROM_OTF(res, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    Py_DECREF(res);
    if (!arr_obj) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    auto *arr = reinterpret_cast<PyArrayObject *>(arr_obj);
    if (PyArray_NDIM(arr) != 1 || static_cast<std::size_t>(PyArray_DIM(arr, 0)) != dim) {
        Py_DECREF(arr_obj);
        PyErr_Format(PyExc_ValueError, "rhs callback must return 1D array of length %zu", dim);
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(out, PyArray_DATA(arr), dim * sizeof(double));
    Py_DECREF(arr_obj);
    if (ctx->lawson_subtract_flow != nullptr) {
        if (ctx->lawson_ay_scratch.size() != dim) {
            ctx->lawson_ay_scratch.assign(dim, 0.0);
        }
        const mosaic_status fst = ctx->lawson_subtract_flow->apply_generator(y, ctx->lawson_ay_scratch.data());
        if (fst != MOSAIC_OK) return fst;
        for (std::size_t i = 0; i < dim; ++i) {
            out[i] -= ctx->lawson_ay_scratch[i];
        }
    }
    return MOSAIC_OK;
}

mosaic_status py_bridge_jac(
    void *raw_ctx, double t, const double *y, std::size_t dim, double *jac_out) {
    auto *ctx = static_cast<PyOdeCallbackCtx *>(raw_ctx);
    npy_intp dims[1] = {static_cast<npy_intp>(dim)};
    PyObject *y_arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!y_arr) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(y_arr)), y, dim * sizeof(double));
    PyObject *res = PyObject_CallFunction(ctx->jac_fn, "dO", t, y_arr);
    Py_DECREF(y_arr);
    if (!res) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    PyObject *arr_obj = PyArray_FROM_OTF(res, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    Py_DECREF(res);
    if (!arr_obj) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    auto *arr = reinterpret_cast<PyArrayObject *>(arr_obj);
    if (PyArray_NDIM(arr) != 2 || static_cast<std::size_t>(PyArray_DIM(arr, 0)) != dim ||
        static_cast<std::size_t>(PyArray_DIM(arr, 1)) != dim) {
        Py_DECREF(arr_obj);
        PyErr_Format(PyExc_ValueError, "jac callback must return 2D array of shape (%zu, %zu)", dim, dim);
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(jac_out, PyArray_DATA(arr), dim * dim * sizeof(double));
    Py_DECREF(arr_obj);
    return MOSAIC_OK;
}

mosaic_status py_bridge_jac_banded(
    void *raw_ctx, double t, const double *y, std::size_t dim,
    std::size_t lower_bw, std::size_t upper_bw, double *band_out) {
    auto *ctx = static_cast<PyOdeCallbackCtx *>(raw_ctx);
    npy_intp dims[1] = {static_cast<npy_intp>(dim)};
    PyObject *y_arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!y_arr) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(y_arr)), y, dim * sizeof(double));
    PyObject *res = PyObject_CallFunction(ctx->jac_banded_fn, "dO", t, y_arr);
    Py_DECREF(y_arr);
    if (!res) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    PyObject *arr_obj = PyArray_FROM_OTF(res, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    Py_DECREF(res);
    if (!arr_obj) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    auto *arr = reinterpret_cast<PyArrayObject *>(arr_obj);
    const std::size_t jw = lower_bw + upper_bw + 1u;
    if (PyArray_NDIM(arr) != 2 || static_cast<std::size_t>(PyArray_DIM(arr, 0)) != dim ||
        static_cast<std::size_t>(PyArray_DIM(arr, 1)) != jw) {
        Py_DECREF(arr_obj);
        PyErr_Format(
            PyExc_ValueError,
            "jac_banded callback must return 2D array of shape (%zu, %zu)", dim, jw);
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(band_out, PyArray_DATA(arr), dim * jw * sizeof(double));
    Py_DECREF(arr_obj);
    return MOSAIC_OK;
}

mosaic_status py_bridge_jvp(
    void *raw_ctx, double t, const double *y, const double *v, std::size_t dim, double *out) {
    auto *ctx = static_cast<PyOdeCallbackCtx *>(raw_ctx);
    npy_intp dims[1] = {static_cast<npy_intp>(dim)};
    PyObject *y_arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    PyObject *v_arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!y_arr || !v_arr) {
        Py_XDECREF(y_arr);
        Py_XDECREF(v_arr);
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(y_arr)), y, dim * sizeof(double));
    std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(v_arr)), v, dim * sizeof(double));
    PyObject *res = PyObject_CallFunction(ctx->jvp_fn, "dOO", t, y_arr, v_arr);
    Py_DECREF(y_arr);
    Py_DECREF(v_arr);
    if (!res) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    PyObject *arr_obj = PyArray_FROM_OTF(res, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    Py_DECREF(res);
    if (!arr_obj) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    auto *arr = reinterpret_cast<PyArrayObject *>(arr_obj);
    if (PyArray_NDIM(arr) != 1 || static_cast<std::size_t>(PyArray_DIM(arr, 0)) != dim) {
        Py_DECREF(arr_obj);
        PyErr_Format(PyExc_ValueError, "jvp callback must return 1D array of length %zu", dim);
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(out, PyArray_DATA(arr), dim * sizeof(double));
    Py_DECREF(arr_obj);
    return MOSAIC_OK;
}

mosaic_status py_bridge_dt(
    void *raw_ctx, double t, const double *y, std::size_t dim, double *out) {
    auto *ctx = static_cast<PyOdeCallbackCtx *>(raw_ctx);
    npy_intp dims[1] = {static_cast<npy_intp>(dim)};
    PyObject *y_arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!y_arr) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(y_arr)), y, dim * sizeof(double));
    PyObject *res = PyObject_CallFunction(ctx->dt_fn, "dO", t, y_arr);
    Py_DECREF(y_arr);
    if (!res) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    PyObject *arr_obj = PyArray_FROM_OTF(res, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    Py_DECREF(res);
    if (!arr_obj) {
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    auto *arr = reinterpret_cast<PyArrayObject *>(arr_obj);
    if (PyArray_NDIM(arr) != 1 || static_cast<std::size_t>(PyArray_DIM(arr, 0)) != dim) {
        Py_DECREF(arr_obj);
        PyErr_Format(
            PyExc_ValueError, "time_derivative callback must return 1D array of length %zu", dim);
        ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(out, PyArray_DATA(arr), dim * sizeof(double));
    Py_DECREF(arr_obj);
    return MOSAIC_OK;
}

mosaic_status py_bridge_event(
    void *raw_ctx, double t, const double *y, std::size_t dim, double *out) {
    auto *ctx = static_cast<PyEventBridgeCtx *>(raw_ctx);
    npy_intp dims[1] = {static_cast<npy_intp>(dim)};
    PyObject *y_arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!y_arr) {
        *ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(y_arr)), y, dim * sizeof(double));
    PyObject *res = PyObject_CallFunction(ctx->fn, "dO", t, y_arr);
    Py_DECREF(y_arr);
    if (!res) {
        *ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    if (PyArray_Check(res) && PyArray_NDIM(reinterpret_cast<PyArrayObject *>(res)) > 0) {
        Py_DECREF(res);
        PyErr_SetString(PyExc_ValueError, "event callback must return a finite scalar");
        *ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    const double val = PyFloat_AsDouble(res);
    Py_DECREF(res);
    if (val == -1.0 && PyErr_Occurred()) {
        *ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    if (!std::isfinite(val)) {
        PyErr_SetString(PyExc_ValueError, "event callback returned non-finite value");
        *ctx->had_py_error = true;
        return MOSAIC_CALLBACK_FAILURE;
    }
    *out = val;
    return MOSAIC_OK;
}

PyObject *counters_to_pydict(const mosaic_work_counters &c) {
    return Py_BuildValue(
        "{s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "rhs_evals", static_cast<unsigned long long>(c.rhs_evals),
        "jvp_evals", static_cast<unsigned long long>(c.jvp_evals),
        "jacobian_evals", static_cast<unsigned long long>(c.jacobian_evals),
        "time_deriv_evals", static_cast<unsigned long long>(c.time_deriv_evals),
        "fd_rhs_evals", static_cast<unsigned long long>(c.fd_rhs_evals),
        "linear_factorizations", static_cast<unsigned long long>(c.linear_factorizations),
        "linear_solves", static_cast<unsigned long long>(c.linear_solves),
        "newton_iterations", static_cast<unsigned long long>(c.newton_iterations),
        "accepted_steps", static_cast<unsigned long long>(c.accepted_steps),
        "rejected_steps", static_cast<unsigned long long>(c.rejected_steps),
        "fallbacks", static_cast<unsigned long long>(c.fallbacks),
        "hot_loop_heap_allocs", static_cast<unsigned long long>(c.hot_loop_heap_allocs));
}

// Test/parity facade bridging Python callables to the C++20 CPU backbone (production hot loops remain C++/CUDA-only).
PyObject *py_solve_cpu_backbone(PyObject *, PyObject *args, PyObject *kwargs) {
    const char *route_str = nullptr;
    PyObject *rhs_obj = nullptr;
    PyObject *t_span_obj = nullptr;
    PyObject *y0_obj = nullptr;
    PyObject *jac_obj = Py_None;
    PyObject *dt_obj = Py_None;
    int autonomous = 1;
    const char *policy_str = "forbidden";
    double rtol = 1.0e-6;
    double atol = 1.0e-9;
    unsigned long long max_steps = 100000;
    static char *kwlist[] = {
        const_cast<char *>("route"),
        const_cast<char *>("rhs"),
        const_cast<char *>("t_span"),
        const_cast<char *>("y0"),
        const_cast<char *>("jacobian"),
        const_cast<char *>("time_derivative"),
        const_cast<char *>("autonomous"),
        const_cast<char *>("derivative_policy"),
        const_cast<char *>("rtol"),
        const_cast<char *>("atol"),
        const_cast<char *>("max_steps"),
        nullptr,
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "sOOO|OOpsddK:solve_cpu_backbone", kwlist, &route_str, &rhs_obj,
            &t_span_obj, &y0_obj, &jac_obj, &dt_obj, &autonomous, &policy_str, &rtol, &atol,
            &max_steps)) {
        return nullptr;
    }
    if (!PyCallable_Check(rhs_obj)) {
        PyErr_SetString(PyExc_TypeError, "rhs must be callable");
        return nullptr;
    }
    double t0 = 0.0, t_end = 0.0;
    if (!PyArg_ParseTuple(t_span_obj, "dd:t_span", &t0, &t_end)) {
        return nullptr;
    }
    PyObject *y0_arr_obj =
        PyArray_FROM_OTF(y0_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!y0_arr_obj) return nullptr;
    auto *y0_arr = reinterpret_cast<PyArrayObject *>(y0_arr_obj);
    if (PyArray_NDIM(y0_arr) != 1) {
        Py_DECREF(y0_arr_obj);
        PyErr_SetString(PyExc_ValueError, "y0 must be a 1D array");
        return nullptr;
    }
    const std::size_t dim = static_cast<std::size_t>(PyArray_DIM(y0_arr, 0));
    const auto *y0_ptr = static_cast<const double *>(PyArray_DATA(y0_arr));

    mosaic_derivative_policy policy = MOSAIC_DERIV_FORBIDDEN;
    const std::string pstr(policy_str);
    if (pstr == "forbidden") {
        policy = MOSAIC_DERIV_FORBIDDEN;
    } else if (pstr == "provided_only") {
        policy = MOSAIC_DERIV_PROVIDED_ONLY;
    } else if (pstr == "allow_fd") {
        policy = MOSAIC_DERIV_ALLOW_FD;
    } else {
        Py_DECREF(y0_arr_obj);
        PyErr_SetString(PyExc_ValueError, "unknown derivative_policy");
        return nullptr;
    }

    PyOdeCallbackCtx cb_ctx{};
    cb_ctx.rhs_fn = rhs_obj;
    cb_ctx.jac_fn = (jac_obj != nullptr && jac_obj != Py_None) ? jac_obj : nullptr;
    cb_ctx.dt_fn = (dt_obj != nullptr && dt_obj != Py_None) ? dt_obj : nullptr;

    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = dim;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = autonomous ? 1u : 0u;
    sys.rhs = py_bridge_rhs;
    sys.jacobian_dense = cb_ctx.jac_fn != nullptr ? py_bridge_jac : nullptr;
    sys.time_derivative = cb_ctx.dt_fn != nullptr ? py_bridge_dt : nullptr;

    mosaic_ode::AdaptiveStepConfig cfg{};
    cfg.rtol = rtol;
    cfg.atol = atol;
    cfg.max_attempts = static_cast<std::uint64_t>(max_steps);

    mosaic_status st = MOSAIC_INVALID_ARGUMENT;
    double out_t = t0;
    std::vector<double> out_y(y0_ptr, y0_ptr + dim);
    mosaic_work_counters counters{};
    mosaic_work_counters_reset(&counters);

    const std::string rstr(route_str);
    if (rstr == "dopri5" || rstr == "tsit5") {
        const auto method = rstr == "tsit5" ? mosaic_ode::ExplicitRkMethod::Tsit5
                                            : mosaic_ode::ExplicitRkMethod::Dopri5;
        mosaic_ode::PersistentExplicitSession session;
        const double sched[2] = {t0, t_end};
        st = session.configure(method, sys, &cb_ctx, y0_ptr, sched, 2, cfg);
        if (st == MOSAIC_OK) {
            mosaic_ode::SessionAdvance adv{};
            st = session.advance_to(t_end, cfg.max_attempts, {}, &adv);
            const auto view = session.checkpoint();
            out_t = view.t;
            std::memcpy(out_y.data(), view.y, dim * sizeof(double));
            counters = session.counters();
        }
    } else if (rstr == "rodas5p_dense") {
        mosaic_ode::Rodas5pWorkspace ws;
        st = ws.configure(mosaic_ode::Rodas5pBackend::Dense, sys, &cb_ctx, policy, y0_ptr, t0, t_end, cfg);
        if (st == MOSAIC_OK) {
            st = ws.solve_to_end();
            out_t = ws.current_time();
            std::memcpy(out_y.data(), ws.current_state(), dim * sizeof(double));
            counters = ws.counters();
        }
    } else if (rstr == "bdf") {
        mosaic_ode::BdfNordsieckWorkspace ws;
        mosaic_ode::BdfConfig bcfg{};
        bcfg.adaptive = cfg;
        st = ws.configure(sys, &cb_ctx, policy, y0_ptr, t0, t_end, bcfg);
        if (st == MOSAIC_OK) {
            st = ws.solve_to_end();
            out_t = ws.current_time();
            std::memcpy(out_y.data(), ws.current_state(), dim * sizeof(double));
            counters = ws.counters();
        }
    } else {
        Py_DECREF(y0_arr_obj);
        PyErr_SetString(PyExc_ValueError, "unsupported route");
        return nullptr;
    }

    Py_DECREF(y0_arr_obj);
    if (cb_ctx.had_py_error && PyErr_Occurred()) {
        return nullptr;
    }

    npy_intp out_dims[1] = {static_cast<npy_intp>(dim)};
    PyObject *y_end_obj = PyArray_SimpleNew(1, out_dims, NPY_DOUBLE);
    if (!y_end_obj) return nullptr;
    std::memcpy(
        PyArray_DATA(reinterpret_cast<PyArrayObject *>(y_end_obj)), out_y.data(),
        dim * sizeof(double));
    PyObject *c_dict = counters_to_pydict(counters);
    if (!c_dict) {
        Py_DECREF(y_end_obj);
        return nullptr;
    }
    PyObject *result = Py_BuildValue(
        "{s:O,s:i,s:d,s:N,s:N}",
        "success", st == MOSAIC_OK ? Py_True : Py_False,
        "status", static_cast<int>(st),
        "t_end", out_t,
        "y_end", y_end_obj,
        "counters", c_dict);
    return result;
}

PyObject *py_companion_status(PyObject *, PyObject *args, PyObject *kwargs) {
    const char *lib_path = nullptr;
    static char *kwlist[] = {const_cast<char *>("lib_path"), nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|z:companion_status", kwlist, &lib_path)) {
        return nullptr;
    }
    mosaic_ode::CompanionProbeStatus st{};
    Py_BEGIN_ALLOW_THREADS
    st = mosaic_ode::probe_companion_status(lib_path);
    Py_END_ALLOW_THREADS
    const char *tier_name =
        st.tier == mosaic_ode::CompanionTier::FastCuda
            ? "FastCuda"
            : (st.tier == mosaic_ode::CompanionTier::LibTorchCuda ? "LibTorchCuda" : "CpuOnly");
    return Py_BuildValue(
        "{s:O,s:s,s:O,s:O,s:O,s:k,s:k,s:k,s:K,s:s}",
        "loaded", st.loaded ? Py_True : Py_False,
        "tier", tier_name,
        "has_core_api", st.has_core_api ? Py_True : Py_False,
        "has_pde_api", st.has_pde_api ? Py_True : Py_False,
        "has_vector_api", st.has_vector_api ? Py_True : Py_False,
        "core_abi_version", static_cast<unsigned long>(st.core_abi_version),
        "pde_abi_version", static_cast<unsigned long>(st.pde_abi_version),
        "vector_abi_version", static_cast<unsigned long>(st.vector_abi_version),
        "load_ns", static_cast<unsigned long long>(st.load_ns),
        "last_error", st.last_error.c_str());
}

PyObject *full_counters_to_pydict(const mosaic_work_counters &c) {
    return Py_BuildValue(
        "{s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "rhs_evals", static_cast<unsigned long long>(c.rhs_evals),
        "jvp_evals", static_cast<unsigned long long>(c.jvp_evals),
        "jacobian_evals", static_cast<unsigned long long>(c.jacobian_evals),
        "time_deriv_evals", static_cast<unsigned long long>(c.time_deriv_evals),
        "fd_rhs_evals", static_cast<unsigned long long>(c.fd_rhs_evals),
        "residual_evals", static_cast<unsigned long long>(c.residual_evals),
        "linear_factorizations", static_cast<unsigned long long>(c.linear_factorizations),
        "linear_solves", static_cast<unsigned long long>(c.linear_solves),
        "krylov_iterations", static_cast<unsigned long long>(c.krylov_iterations),
        "newton_iterations", static_cast<unsigned long long>(c.newton_iterations),
        "accepted_steps", static_cast<unsigned long long>(c.accepted_steps),
        "rejected_steps", static_cast<unsigned long long>(c.rejected_steps),
        "shadow_probes_discarded", static_cast<unsigned long long>(c.shadow_probes_discarded),
        "topology_evals", static_cast<unsigned long long>(c.topology_evals),
        "eess_candidate_evals", static_cast<unsigned long long>(c.eess_candidate_evals),
        "homotopy_step_evals", static_cast<unsigned long long>(c.homotopy_step_evals),
        "cuda_kernel_launches", static_cast<unsigned long long>(c.cuda_kernel_launches),
        "libtorch_op_launches", static_cast<unsigned long long>(c.libtorch_op_launches),
        "cuda_h2d_bytes", static_cast<unsigned long long>(c.cuda_h2d_bytes),
        "cuda_d2h_bytes", static_cast<unsigned long long>(c.cuda_d2h_bytes),
        "nvrtc_compile_ns", static_cast<unsigned long long>(c.nvrtc_compile_ns),
        "cuda_sync_ns", static_cast<unsigned long long>(c.cuda_sync_ns),
        "online_update_accepted", static_cast<unsigned long long>(c.online_update_accepted),
        "online_update_rolled_back", static_cast<unsigned long long>(c.online_update_rolled_back),
        "fallbacks", static_cast<unsigned long long>(c.fallbacks),
        "hot_loop_heap_allocs", static_cast<unsigned long long>(c.hot_loop_heap_allocs));
}

PyObject *component_ns_to_pydict(const mosaic_ode::ComponentTimingsNs &t) {
    return Py_BuildValue(
        "{s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "companion_load_ns", static_cast<unsigned long long>(t.companion_load_ns),
        "workspace_create_ns", static_cast<unsigned long long>(t.workspace_create_ns),
        "step_solve_ns", static_cast<unsigned long long>(t.step_solve_ns),
        "window_ns", static_cast<unsigned long long>(t.window_ns),
        "eess_ns", static_cast<unsigned long long>(t.eess_ns),
        "topology_ns", static_cast<unsigned long long>(t.topology_ns),
        "homotopy_ns", static_cast<unsigned long long>(t.homotopy_ns),
        "adapter_ns", static_cast<unsigned long long>(t.adapter_ns),
        "graph_epoch_ns", static_cast<unsigned long long>(t.graph_epoch_ns),
        "shadow_probe_ns", static_cast<unsigned long long>(t.shadow_probe_ns),
        "residual_verify_ns", static_cast<unsigned long long>(t.residual_verify_ns),
        "teardown_ns", static_cast<unsigned long long>(t.teardown_ns));
}

PyObject *module_stats_to_pydict(const mosaic_ode::ModuleExecutionStats &m) {
    return Py_BuildValue(
        "{s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:i,s:d,s:K,s:K,s:K,s:K}",
        "window_calls", static_cast<unsigned long long>(m.window_calls),
        "window_converged", static_cast<unsigned long long>(m.window_converged),
        "window_verified", static_cast<unsigned long long>(m.window_verified),
        "eess_calls", static_cast<unsigned long long>(m.eess_calls),
        "eess_stencil_calls", static_cast<unsigned long long>(m.eess_stencil_calls),
        "eess_commits", static_cast<unsigned long long>(m.eess_commits),
        "eess_rollbacks", static_cast<unsigned long long>(m.eess_rollbacks),
        "topo_calls", static_cast<unsigned long long>(m.topo_calls),
        "topo_total_candidates", static_cast<unsigned long long>(m.topo_total_candidates),
        "topo_pruned_candidates", static_cast<unsigned long long>(m.topo_pruned_candidates),
        "homotopy_calls", static_cast<unsigned long long>(m.homotopy_calls),
        "homotopy_converged", static_cast<unsigned long long>(m.homotopy_converged),
        "homotopy_verified_bdf1", static_cast<unsigned long long>(m.homotopy_verified_bdf1),
        "adapter_calls", static_cast<unsigned long long>(m.adapter_calls),
        "adapter_updates", static_cast<unsigned long long>(m.adapter_updates),
        "adapter_rollbacks", static_cast<unsigned long long>(m.adapter_rollbacks),
        "adapter_abstains", static_cast<unsigned long long>(m.adapter_abstains),
        "adapter_verified", static_cast<unsigned long long>(m.adapter_verified),
        "graph_epoch_calls", static_cast<unsigned long long>(m.graph_epoch_calls),
        "graph_epoch_used", static_cast<unsigned long long>(m.graph_epoch_used),
        "graph_epoch_host_launches", static_cast<unsigned long long>(m.graph_epoch_host_launches),
        "graph_epoch_proxy_accepted", static_cast<unsigned long long>(m.graph_epoch_proxy_accepted),
        "graph_epoch_proxy_rejected", static_cast<unsigned long long>(m.graph_epoch_proxy_rejected),
        "graph_epoch_proxy_residual_evals", static_cast<unsigned long long>(m.graph_epoch_proxy_residual_evals),
        "pcr_steps", static_cast<unsigned long long>(m.pcr_steps),
        "pcr_fallbacks", static_cast<unsigned long long>(m.pcr_fallbacks),
        "probe_submitted", static_cast<unsigned long long>(m.probe_submitted),
        "probe_completed", static_cast<unsigned long long>(m.probe_completed),
        "probe_discarded", static_cast<unsigned long long>(m.probe_discarded),
        "last_probe_regime", m.last_probe_regime,
        "last_probe_nonnormality", m.last_probe_nonnormality,
        "residual_verifications", static_cast<unsigned long long>(m.residual_verifications),
        "aux_proposals_rejected", static_cast<unsigned long long>(m.aux_proposals_rejected),
        "unsupported_module_fallbacks", static_cast<unsigned long long>(m.unsupported_module_fallbacks),
        "bdf1_candidates_verified", static_cast<unsigned long long>(m.bdf1_candidates_verified));
}

// Unified native facade: releases the Python GIL for pure native built-in solves
// (zero Python callbacks in the hot loop); holds GIL when calling Python RHS/Jacobian callbacks.
PyObject *py_solve_ivp_mosaic(PyObject *, PyObject *args, PyObject *kwargs) {
    int case_id = 0;
    const char *flags_str = "B";
    double rtol = 1.0e-4;
    double atol = 1.0e-6;
    double tau = 1.0e-4;
    PyObject *y0_obj = Py_None;
    PyObject *t_span_obj = Py_None;
    unsigned long long n_outputs = 101ULL;
    unsigned long long max_attempts = 100000ULL;
    const char *lib_path = nullptr;
    const char *policy_str = "provided_only";
    int use_cold_gate = 0;
    PyObject *rhs_obj = Py_None;
    PyObject *jac_obj = Py_None;
    const char *coupling_str = "shadow_sidecar_verified";
    double rescue_trigger_wrms = 0.0;
    int gmres_m = 0;
    int smw_max_rank = 0;
    int require_gpu = 0;
    int allow_gpu_cowork = 1;
    int has_cost_bounds = 0;
    double cpu_prefix_lower_ns = 0.0;
    double cpu_residual_lower_ns = 0.0;
    double gpu_paid_prefix_ns = 0.0;
    double gpu_total_upper_ns = 0.0;
    int use_overlap_critical_path = 0;
    double overlap_critical_path_upper_ns = 0.0;
    int enable_traj_handoff = 0;
    int emit_step_fingerprint = 0;
    const char *fault_inject_str = "none";
    static char *kwlist[] = {
        const_cast<char *>("case_id"),
        const_cast<char *>("flags"),
        const_cast<char *>("rtol"),
        const_cast<char *>("atol"),
        const_cast<char *>("tau"),
        const_cast<char *>("y0"),
        const_cast<char *>("t_span"),
        const_cast<char *>("n_outputs"),
        const_cast<char *>("max_attempts"),
        const_cast<char *>("lib_path"),
        const_cast<char *>("derivative_policy"),
        const_cast<char *>("use_cold_gate"),
        const_cast<char *>("rhs"),
        const_cast<char *>("jacobian"),
        const_cast<char *>("coupling_mode"),
        const_cast<char *>("rescue_trigger_wrms"),
        const_cast<char *>("gmres_m"),
        const_cast<char *>("smw_max_rank"),
        const_cast<char *>("require_gpu"),
        const_cast<char *>("allow_gpu_cowork"),
        const_cast<char *>("has_cost_bounds"),
        const_cast<char *>("cpu_prefix_lower_ns"),
        const_cast<char *>("cpu_residual_lower_ns"),
        const_cast<char *>("gpu_paid_prefix_ns"),
        const_cast<char *>("gpu_total_upper_ns"),
        const_cast<char *>("use_overlap_critical_path"),
        const_cast<char *>("overlap_critical_path_upper_ns"),
        const_cast<char *>("enable_traj_handoff"),
        const_cast<char *>("emit_step_fingerprint"),
        const_cast<char *>("fault_inject"),
        nullptr,
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "|isdddOOKKzspOOsdiipppddddpdpps:solve_ivp_mosaic", kwlist,
            &case_id, &flags_str, &rtol, &atol, &tau, &y0_obj, &t_span_obj,
            &n_outputs, &max_attempts, &lib_path, &policy_str, &use_cold_gate,
            &rhs_obj, &jac_obj, &coupling_str, &rescue_trigger_wrms,
            &gmres_m, &smw_max_rank, &require_gpu,
            &allow_gpu_cowork, &has_cost_bounds,
            &cpu_prefix_lower_ns, &cpu_residual_lower_ns,
            &gpu_paid_prefix_ns, &gpu_total_upper_ns,
            &use_overlap_critical_path, &overlap_critical_path_upper_ns,
            &enable_traj_handoff, &emit_step_fingerprint, &fault_inject_str)) {
        return nullptr;
    }

    mosaic_ode::CouplingMode coupling_mode = mosaic_ode::CouplingMode::ShadowSidecarVerified;
    const std::string cstr(coupling_str);
    if (cstr == "closed_loop" || cstr == "closed_loop_solver_coupled") {
        coupling_mode = mosaic_ode::CouplingMode::ClosedLoopSolverCoupled;
    } else if (cstr != "shadow" && cstr != "shadow_sidecar_verified") {
        PyErr_SetString(PyExc_ValueError, "unknown coupling_mode");
        return nullptr;
    }

    std::uint32_t mask = 0u;
    std::string parse_err;
    if (!mosaic_ode::parse_module_flags(flags_str, mask, &parse_err)) {
        PyErr_SetString(PyExc_ValueError, parse_err.c_str());
        return nullptr;
    }

    mosaic_derivative_policy deriv_policy = MOSAIC_DERIV_PROVIDED_ONLY;
    const std::string pstr(policy_str);
    if (pstr == "forbidden") {
        deriv_policy = MOSAIC_DERIV_FORBIDDEN;
    } else if (pstr == "provided_only") {
        deriv_policy = MOSAIC_DERIV_PROVIDED_ONLY;
    } else if (pstr == "allow_fd") {
        deriv_policy = MOSAIC_DERIV_ALLOW_FD;
    } else {
        PyErr_SetString(PyExc_ValueError, "unknown derivative_policy");
        return nullptr;
    }

    if (jac_obj != nullptr && jac_obj != Py_None) {
        if (deriv_policy == MOSAIC_DERIV_FORBIDDEN) {
            PyErr_SetString(PyExc_ValueError, "jacobian passed while derivative_policy='forbidden'");
            return nullptr;
        }
        if (!PyCallable_Check(jac_obj)) {
            PyErr_SetString(PyExc_TypeError, "jacobian must be callable or None");
            return nullptr;
        }
    }

    // Optional user-supplied Python callback mode (GIL stays held strictly for callbacks).
    if (rhs_obj != nullptr && rhs_obj != Py_None) {
        if (!PyCallable_Check(rhs_obj)) {
            PyErr_SetString(PyExc_TypeError, "rhs must be callable");
            return nullptr;
        }
        if (y0_obj == nullptr || y0_obj == Py_None || t_span_obj == nullptr || t_span_obj == Py_None) {
            PyErr_SetString(PyExc_ValueError, "y0 and t_span are required when rhs is supplied");
            return nullptr;
        }
        double t0 = 0.0, t_end = 0.0;
        if (!PyArg_ParseTuple(t_span_obj, "dd:t_span", &t0, &t_end) || !(t_end > t0)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid t_span");
            return nullptr;
        }
        PyObject *y0_arr_obj =
            PyArray_FROM_OTF(y0_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
        if (!y0_arr_obj) return nullptr;
        auto *y0_arr = reinterpret_cast<PyArrayObject *>(y0_arr_obj);
        if (PyArray_NDIM(y0_arr) != 1 || PyArray_DIM(y0_arr, 0) <= 0 || n_outputs < 2ULL) {
            Py_DECREF(y0_arr_obj);
            PyErr_SetString(PyExc_ValueError, "y0 must be non-empty 1D float64 and n_outputs >= 2");
            return nullptr;
        }
        const std::size_t dim = static_cast<std::size_t>(PyArray_DIM(y0_arr, 0));
        const auto *y0_ptr = static_cast<const double *>(PyArray_DATA(y0_arr));
        PyOdeCallbackCtx cb_ctx{};
        cb_ctx.rhs_fn = rhs_obj;
        cb_ctx.jac_fn = (jac_obj != nullptr && jac_obj != Py_None) ? jac_obj : nullptr;
        mosaic_system_vtable_v2 sys{};
        sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        sys.dimension = dim;
        sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        sys.is_autonomous = 1u;
        sys.rhs = py_bridge_rhs;
        sys.jacobian_dense = cb_ctx.jac_fn != nullptr ? py_bridge_jac : nullptr;

        mosaic_ode::AdaptiveStepConfig cfg{};
        cfg.rtol = rtol;
        cfg.atol = atol;
        cfg.max_attempts = static_cast<std::uint64_t>(max_attempts);
        std::vector<double> t_grid(static_cast<std::size_t>(n_outputs));
        for (std::size_t j = 0; j < t_grid.size(); ++j) {
            t_grid[j] = t0 + (t_end - t0) * static_cast<double>(j) /
                                 static_cast<double>(t_grid.size() - 1u);
        }
        t_grid.back() = t_end;
        std::vector<double> traj(t_grid.size() * dim, 0.0);
        std::memcpy(traj.data(), y0_ptr, dim * sizeof(double));
        mosaic_work_counters counters{};
        mosaic_work_counters_reset(&counters);
        if ((mask & ~mosaic_ode::MOSAIC_MOD_B) != 0u) {
            counters.fallbacks += 1u;  // Python callbacks run CPU base B (GIL held).
        }
        mosaic_ode::PersistentExplicitSession session;
        mosaic_status st = session.configure(
            mosaic_ode::ExplicitRkMethod::Dopri5, sys, &cb_ctx, y0_ptr,
            t_grid.data(), t_grid.size(), cfg);
        std::vector<double> f_scr(dim, 0.0);
        if (st == MOSAIC_OK) {
            for (std::size_t j = 1u; j < t_grid.size(); ++j) {
                mosaic_ode::SessionAdvance adv{};
                st = session.advance_to(t_grid[j], cfg.max_attempts, {}, &adv);
                if (st != MOSAIC_OK) break;
                const auto vr = mosaic_ode::verify_step_residual_fp64(
                    sys, &cb_ctx, mosaic_ode::DiscreteResidualKind::ExplicitRkOutputCheck,
                    t_grid[j - 1u], traj.data() + (j - 1u) * dim, session.checkpoint().y,
                    t_grid[j] - t_grid[j - 1u], rtol, atol, nullptr, nullptr, 0.0, 0.0,
                    std::numeric_limits<double>::infinity(), f_scr.data(), counters);
                if (!vr.accepted) {
                    st = MOSAIC_NUMERICAL_FAILURE;
                    break;
                }
                std::memcpy(traj.data() + j * dim, session.checkpoint().y, dim * sizeof(double));
            }
            mosaic_work_counters_accumulate(&counters, &session.counters());
        }
        Py_DECREF(y0_arr_obj);
        if (cb_ctx.had_py_error && PyErr_Occurred()) return nullptr;
        npy_intp t_dims[1] = {static_cast<npy_intp>(t_grid.size())};
        npy_intp y_dims[2] = {static_cast<npy_intp>(t_grid.size()), static_cast<npy_intp>(dim)};
        PyObject *t_obj = PyArray_SimpleNew(1, t_dims, NPY_DOUBLE);
        PyObject *y_obj = PyArray_SimpleNew(2, y_dims, NPY_DOUBLE);
        if (!t_obj || !y_obj) {
            Py_XDECREF(t_obj);
            Py_XDECREF(y_obj);
            return nullptr;
        }
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(t_obj)), t_grid.data(),
                    t_grid.size() * sizeof(double));
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(y_obj)), traj.data(),
                    traj.size() * sizeof(double));
        PyObject *c_dict = full_counters_to_pydict(counters);
        if (!c_dict) {
            Py_DECREF(t_obj);
            Py_DECREF(y_obj);
            return nullptr;
        }
        return Py_BuildValue(
            "{s:O,s:i,s:s,s:s,s:s,s:O,s:O,s:O,s:K,s:N,s:N,s:N}",
            "success", st == MOSAIC_OK ? Py_True : Py_False,
            "status", static_cast<int>(st),
            "flags", flags_str,
            "canonical_flags", mosaic_ode::canonical_module_flags(mask).c_str(),
            "route", "DOPRI5_PY_CALLBACK",
            "gpu_used", Py_False,
            "companion_loaded", Py_False,
            "gil_released", Py_False,
            "false_acceptances", static_cast<unsigned long long>(0),
            "t", t_obj,
            "y", y_obj,
            "counters", c_dict);
    }

    // Pure native built-in solve: zero Python callbacks in hot loop, GIL RELEASED!
    if (case_id < 0 || case_id > 3) {
        PyErr_SetString(PyExc_ValueError, "case_id must be in 0..3");
        return nullptr;
    }
    double t0 = 0.0;
    double t_end = mosaic_ode::builtin_case_t_end(case_id);
    if (t_span_obj != nullptr && t_span_obj != Py_None) {
        if (!PyArg_ParseTuple(t_span_obj, "dd:t_span", &t0, &t_end) || !(t_end > t0)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid t_span");
            return nullptr;
        }
    }

    PyObject *y0_arr_obj = nullptr;
    std::vector<double> y0_copy;
    const double *y0_ptr = nullptr;
    std::size_t y0_len = 0u;
    if (y0_obj != nullptr && y0_obj != Py_None) {
        y0_arr_obj =
            PyArray_FROM_OTF(y0_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
        if (!y0_arr_obj) return nullptr;
        auto *y0_arr = reinterpret_cast<PyArrayObject *>(y0_arr_obj);
        if (PyArray_NDIM(y0_arr) != 1) {
            Py_DECREF(y0_arr_obj);
            PyErr_SetString(PyExc_ValueError, "y0 must be a 1D float64 array");
            return nullptr;
        }
        const auto *raw_y0 = static_cast<const double *>(PyArray_DATA(y0_arr));
        y0_len = static_cast<std::size_t>(PyArray_DIM(y0_arr, 0));
        y0_copy.assign(raw_y0, raw_y0 + y0_len);
        Py_DECREF(y0_arr_obj);
        y0_arr_obj = nullptr;
        y0_ptr = y0_copy.empty() ? nullptr : y0_copy.data();
    }

    mosaic_ode::MosaicSolveConfig cfg{};
    cfg.module_mask = mask;
    cfg.flags_requested = flags_str;
    cfg.case_id = case_id;
    cfg.tau = tau;
    cfg.rtol = rtol;
    cfg.atol = atol;
    cfg.max_attempts = static_cast<std::uint64_t>(max_attempts);
    cfg.n_outputs = static_cast<std::size_t>(n_outputs);
    cfg.t0 = t0;
    cfg.t_end = t_end;
    cfg.use_cold_gate = (use_cold_gate != 0);
    cfg.require_gpu = (require_gpu != 0);
    cfg.allow_gpu_cowork = (allow_gpu_cowork != 0);
    cfg.has_cost_bounds = (has_cost_bounds != 0);
    cfg.cpu_prefix_lower_ns = cpu_prefix_lower_ns;
    cfg.cpu_residual_lower_ns = cpu_residual_lower_ns;
    cfg.gpu_paid_prefix_ns = gpu_paid_prefix_ns;
    cfg.gpu_total_upper_ns = gpu_total_upper_ns;
    cfg.use_overlap_critical_path = (use_overlap_critical_path != 0);
    cfg.overlap_critical_path_upper_ns = overlap_critical_path_upper_ns;
    cfg.enable_traj_handoff = (enable_traj_handoff != 0);
    cfg.emit_step_fingerprint = (emit_step_fingerprint != 0);
    const std::string fstr(fault_inject_str ? fault_inject_str : "none");
    if (fstr == "none" || fstr.empty()) {
        cfg.fault_inject = mosaic_ode::FaultInjectKind::None;
    } else if (fstr == "capability_denied") {
        cfg.fault_inject = mosaic_ode::FaultInjectKind::CapabilityDenied;
    } else if (fstr == "simulated_oom") {
        cfg.fault_inject = mosaic_ode::FaultInjectKind::SimulatedOom;
    } else if (fstr == "stale_cache") {
        cfg.fault_inject = mosaic_ode::FaultInjectKind::StaleCache;
    } else if (fstr == "gpu_kernel_error") {
        cfg.fault_inject = mosaic_ode::FaultInjectKind::GpuKernelError;
    } else {
        PyErr_SetString(PyExc_ValueError, "unknown fault_inject");
        return nullptr;
    }
    cfg.derivative_policy = deriv_policy;
    cfg.explicit_companion_path = lib_path;
    cfg.coupling_mode = coupling_mode;
    cfg.rescue_trigger_wrms = rescue_trigger_wrms;
    cfg.gmres_m = static_cast<int32_t>(gmres_m);
    cfg.smw_max_rank = static_cast<int32_t>(smw_max_rank);

    mosaic_ode::MosaicSolveResult res{};
    Py_BEGIN_ALLOW_THREADS
    res = mosaic_ode::solve_ivp_mosaic(cfg, y0_ptr, y0_len);
    Py_END_ALLOW_THREADS

    npy_intp t_dims[1] = {static_cast<npy_intp>(res.t_grid.size())};
    npy_intp y_dims[2] = {static_cast<npy_intp>(res.n_outputs), static_cast<npy_intp>(res.dim)};
    PyObject *t_obj = PyArray_SimpleNew(1, t_dims, NPY_DOUBLE);
    PyObject *y_obj = (res.n_outputs > 0 && res.dim > 0)
                          ? PyArray_SimpleNew(2, y_dims, NPY_DOUBLE)
                          : PyArray_SimpleNew(1, t_dims, NPY_DOUBLE);
    if (!t_obj || !y_obj) {
        Py_XDECREF(t_obj);
        Py_XDECREF(y_obj);
        return nullptr;
    }
    if (!res.t_grid.empty()) {
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(t_obj)),
                    res.t_grid.data(), res.t_grid.size() * sizeof(double));
    }
    if (res.n_outputs > 0 && res.dim > 0 && res.trajectory.size() == res.n_outputs * res.dim) {
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(y_obj)),
                    res.trajectory.data(), res.trajectory.size() * sizeof(double));
    }
    PyObject *c_dict = full_counters_to_pydict(res.counters);
    PyObject *ns_dict = component_ns_to_pydict(res.component_ns);
    PyObject *ms_dict = module_stats_to_pydict(res.module_stats);
    if (!c_dict || !ns_dict || !ms_dict) {
        Py_DECREF(t_obj);
        Py_DECREF(y_obj);
        Py_XDECREF(c_dict);
        Py_XDECREF(ns_dict);
        Py_XDECREF(ms_dict);
        return nullptr;
    }
    return Py_BuildValue(
        "{s:O,s:i,s:s,s:s,s:s,s:s,s:s,s:s,s:s,s:s,s:K,s:O,s:d,s:d,s:d,s:I,s:K,s:K,s:d,s:O,s:O,s:O,s:K,s:N,s:N,s:N,s:N,s:N}",
        "success", res.success ? Py_True : Py_False,
        "status", static_cast<int>(res.status),
        "error_message", res.error_message.c_str(),
        "flags", res.flags_requested.c_str(),
        "canonical_flags", res.canonical_flags.c_str(),
        "coupling_mode", res.coupling_mode.c_str(),
        "model", res.model_name.c_str(),
        "route", res.route.c_str(),
        "gate_decision", res.gate_decision.c_str(),
        "step_fingerprint", res.step_fingerprint.c_str(),
        "fp_steps", static_cast<unsigned long long>(res.fp_steps),
        "handoff_occurred", res.handoff_occurred ? Py_True : Py_False,
        "handoff_t", res.handoff_t,
        "handoff_h_proposed", res.handoff_h_proposed,
        "handoff_pi_prev_err", res.handoff_pi_prev_err,
        "handoff_rejected_streak", static_cast<unsigned int>(res.handoff_rejected_streak),
        "handoff_next_output_idx", static_cast<unsigned long long>(res.handoff_next_output_idx),
        "handoff_step_id_offset", static_cast<unsigned long long>(res.handoff_step_id_offset),
        "seconds", res.seconds,
        "gpu_used", res.gpu_used ? Py_True : Py_False,
        "companion_loaded", res.companion_loaded ? Py_True : Py_False,
        "gil_released", Py_True,
        "false_acceptances", static_cast<unsigned long long>(res.false_acceptances),
        "t", t_obj,
        "y", y_obj,
        "counters", c_dict,
        "component_ns", ns_dict,
        "module_stats", ms_dict);
}

// ============================================================================
// M10P-N05 Helpers: PolyAutoSession dense output, Lawson, AST / NVRTC bindings
// ============================================================================
constexpr double kChebNodes6[6] = {
    0.0,
    0.09549150281252627,
    0.3454915028125263,
    0.6545084971874737,
    0.9045084971874737,
    1.0,
};

const char *auto_method_name(mosaic_ode::AutoActiveMethod m) noexcept {
    switch (m) {
        case mosaic_ode::AutoActiveMethod::Dopri5: return "DOPRI5";
        case mosaic_ode::AutoActiveMethod::Tsit5: return "TSIT5";
        case mosaic_ode::AutoActiveMethod::Rodas5pDense:
        case mosaic_ode::AutoActiveMethod::Rodas5pBanded: return "RODAS5P";
        case mosaic_ode::AutoActiveMethod::Bdf: return "BDF";
    }
    return "AUTO";
}

void eval_cubic_hermite(
    double s, double h, std::size_t dim,
    const double *y0, const double *f0, const double *y1, const double *f1, double *out) noexcept {
    const double s2 = s * s;
    const double s3 = s2 * s;
    const double h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    const double h10 = (s3 - 2.0 * s2 + s) * h;
    const double h01 = -2.0 * s3 + 3.0 * s2;
    const double h11 = (s3 - s2) * h;
    for (std::size_t i = 0; i < dim; ++i) {
        out[i] = h00 * y0[i] + h10 * f0[i] + h01 * y1[i] + h11 * f1[i];
    }
}

bool parse_derivative_policy(const char *policy_str, mosaic_derivative_policy &out) {
    const std::string pstr(policy_str);
    if (pstr == "forbidden") {
        out = MOSAIC_DERIV_FORBIDDEN;
        return true;
    }
    if (pstr == "provided_only") {
        out = MOSAIC_DERIV_PROVIDED_ONLY;
        return true;
    }
    if (pstr == "allow_fd") {
        out = MOSAIC_DERIV_ALLOW_FD;
        return true;
    }
    PyErr_SetString(PyExc_ValueError, "unknown derivative_policy");
    return false;
}

bool parse_domain_mode(const char *mode_str, mosaic_ode::ast::DomainMode &out) {
    const std::string m(mode_str);
    if (m == "ode") {
        out = mosaic_ode::ast::DomainMode::Ode;
        return true;
    }
    if (m == "stencil_1d") {
        out = mosaic_ode::ast::DomainMode::Stencil1D;
        return true;
    }
    if (m == "stencil_2d") {
        out = mosaic_ode::ast::DomainMode::Stencil2D;
        return true;
    }
    PyErr_SetString(PyExc_ValueError, "domain_mode must be 'ode', 'stencil_1d', or 'stencil_2d'");
    return false;
}

bool parse_boundary(const char *bc_str, mosaic_ode::ast::StencilBoundary &out) {
    const std::string b(bc_str);
    if (b == "zero_neumann") {
        out = mosaic_ode::ast::StencilBoundary::ZeroNeumann;
        return true;
    }
    if (b == "periodic") {
        out = mosaic_ode::ast::StencilBoundary::Periodic;
        return true;
    }
    PyErr_SetString(PyExc_ValueError, "lap1d_boundary must be 'zero_neumann' or 'periodic'");
    return false;
}

bool extract_expr_list(PyObject *expr_seq, std::vector<std::string> &out) {
    out.clear();
    PyObject *seq = PySequence_Fast(expr_seq, "expressions must be a sequence of strings");
    if (!seq) return false;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    if (n <= 0) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "expressions must be non-empty");
        return false;
    }
    out.reserve(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *item = PySequence_Fast_GET_ITEM(seq, i);
        if (!PyUnicode_Check(item)) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_TypeError, "each expression must be a str");
            return false;
        }
        Py_ssize_t slen = 0;
        const char *utf8 = PyUnicode_AsUTF8AndSize(item, &slen);
        if (!utf8 || slen < 0) {
            Py_DECREF(seq);
            return false;
        }
        out.emplace_back(utf8, static_cast<std::size_t>(slen));
    }
    Py_DECREF(seq);
    return true;
}

PyObject *vec_to_npy_1d(const std::vector<double> &v) {
    npy_intp dims[1] = {static_cast<npy_intp>(v.size())};
    PyObject *obj = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!obj) return nullptr;
    if (!v.empty()) {
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(obj)), v.data(),
                    v.size() * sizeof(double));
    }
    return obj;
}

PyObject *vec_to_npy_2d(const std::vector<double> &v, std::size_t rows, std::size_t cols) {
    npy_intp dims[2] = {static_cast<npy_intp>(rows), static_cast<npy_intp>(cols)};
    PyObject *obj = PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!obj) return nullptr;
    if (rows > 0 && cols > 0) {
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(obj)), v.data(),
                    rows * cols * sizeof(double));
    }
    return obj;
}

PyObject *vec_to_npy_3d(
    const std::vector<double> &v, std::size_t d0, std::size_t d1, std::size_t d2) {
    npy_intp dims[3] = {
        static_cast<npy_intp>(d0), static_cast<npy_intp>(d1), static_cast<npy_intp>(d2)};
    PyObject *obj = PyArray_SimpleNew(3, dims, NPY_DOUBLE);
    if (!obj) return nullptr;
    if (d0 > 0 && d1 > 0 && d2 > 0) {
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(obj)), v.data(),
                    d0 * d1 * d2 * sizeof(double));
    }
    return obj;
}

// Run PolyAutoSession with dense-output segment capture, t_eval, and event extraction.
// Caller holds GIL when has_py_callbacks is true; releases GIL when false.
struct PolyRunOutput {
    mosaic_status status{MOSAIC_OK};
    bool success{false};
    bool terminal_event{false};
    std::string method_used;
    std::uint64_t method_switches{0};
    std::size_t dropped_events{0};
    mosaic_work_counters counters{};
    std::vector<double> t_out;
    std::vector<double> y_out;
    std::vector<double> dense_t0;
    std::vector<double> dense_t1;
    std::vector<double> dense_nodes;  // [n_segs * 6 * dim]
    std::vector<std::vector<double>> ev_t;
    std::vector<std::vector<double>> ev_y;
};

PolyRunOutput run_poly_session_core(
    const mosaic_system_vtable_v2 &sys,
    void *ctx,
    mosaic_derivative_policy deriv_policy,
    const double *y0_ptr,
    std::size_t dim,
    double t0,
    double t_end,
    const double *t_eval_ptr,
    std::size_t t_eval_len,
    bool dense_output,
    const std::vector<mosaic_ode::EventSpec> &event_specs,
    const mosaic_ode::PolyAutoConfig &pcfg,
    const double *atol_vec_ptr,
    const bool *had_py_error_opt) {
    PolyRunOutput out{};
    mosaic_work_counters_reset(&out.counters);
    out.ev_t.resize(event_specs.size());
    out.ev_y.resize(event_specs.size());

    mosaic_ode::PolyAutoSession session;
    const double sched[2] = {t0, t_end};
    mosaic_status st = session.configure(
        sys, ctx, deriv_policy, y0_ptr, sched, 2u, pcfg,
        event_specs.empty() ? nullptr : event_specs.data(),
        event_specs.size(), atol_vec_ptr);
    if (st != MOSAIC_OK) {
        out.status = st;
        out.counters = session.counters();
        return out;
    }

    const bool has_t_eval = (t_eval_ptr != nullptr && t_eval_len > 0u);
    std::size_t eval_idx = 0u;
    if (has_t_eval) {
        out.t_out.reserve(t_eval_len);
        out.y_out.reserve(t_eval_len * dim);
        if (t_eval_ptr[0] == t0) {
            out.t_out.push_back(t0);
            out.y_out.insert(out.y_out.end(), y0_ptr, y0_ptr + dim);
            eval_idx = 1u;
        }
    } else {
        out.t_out.push_back(t0);
        out.y_out.insert(out.y_out.end(), y0_ptr, y0_ptr + dim);
    }

    std::vector<double> prev_y(dim, 0.0);
    std::vector<double> eval_buf(dim, 0.0);
    std::vector<double> f_prev_term(dim, 0.0);
    std::vector<double> f_curr_term(dim, 0.0);
    const std::size_t seg_stride = 6u * dim;
    std::vector<double> seg_buf(dense_output ? seg_stride : 0u, 0.0);
    const mosaic_ode::SessionEpochs epochs{};

    const std::size_t max_loop_steps =
        std::max<std::size_t>(1u, static_cast<std::size_t>(pcfg.adaptive.max_attempts));
    for (std::size_t iter = 0; iter <= max_loop_steps; ++iter) {
        const double prev_t = session.current_time();
        std::memcpy(prev_y.data(), session.current_state(), dim * sizeof(double));
        mosaic_ode::SessionAdvance adv = mosaic_ode::SessionAdvance::Checkpoint;
        st = session.advance_one_step(pcfg.adaptive.max_attempts, epochs, &adv);
        if (had_py_error_opt != nullptr && *had_py_error_opt) {
            out.status = MOSAIC_CALLBACK_FAILURE;
            out.counters = session.counters();
            return out;
        }
        if (st != MOSAIC_OK) {
            out.status = st;
            out.counters = session.counters();
            return out;
        }
        if (adv == mosaic_ode::SessionAdvance::Yield) {
            out.status = MOSAIC_RESOURCE_EXHAUSTED;
            out.counters = session.counters();
            return out;
        }

        if (session.terminal_event_triggered()) {
            const auto &trec = session.terminal_event();
            const double t_term = trec.t;
            const double *y_term = session.terminal_event_state();
            const double h_term = t_term - prev_t;
            const bool need_hermite =
                h_term > 0.0 && (dense_output || (has_t_eval && eval_idx < t_eval_len &&
                                                  t_eval_ptr[eval_idx] <= t_term));
            bool hermite_ok = false;
            if (need_hermite && sys.rhs != nullptr) {
                const mosaic_status sf0 = sys.rhs(ctx, prev_t, prev_y.data(), dim, f_prev_term.data());
                if (had_py_error_opt != nullptr && *had_py_error_opt) {
                    out.status = MOSAIC_CALLBACK_FAILURE;
                    out.counters = session.counters();
                    return out;
                }
                const mosaic_status sf1 =
                    (sf0 == MOSAIC_OK)
                        ? sys.rhs(ctx, t_term, y_term, dim, f_curr_term.data())
                        : sf0;
                if (had_py_error_opt != nullptr && *had_py_error_opt) {
                    out.status = MOSAIC_CALLBACK_FAILURE;
                    out.counters = session.counters();
                    return out;
                }
                out.counters.rhs_evals += 2u;
                hermite_ok = (sf0 == MOSAIC_OK && sf1 == MOSAIC_OK);
            }
            if (dense_output) {
                out.dense_t0.push_back(h_term > 0.0 ? prev_t : t_term);
                out.dense_t1.push_back(t_term);
                for (std::size_t k = 0; k < 6u; ++k) {
                    const double th = kChebNodes6[k];
                    if (h_term > 0.0 && hermite_ok) {
                        eval_cubic_hermite(
                            th, h_term, dim, prev_y.data(), f_prev_term.data(),
                            y_term, f_curr_term.data(), seg_buf.data() + k * dim);
                    } else if (h_term > 0.0) {
                        for (std::size_t j = 0; j < dim; ++j) {
                            seg_buf[k * dim + j] = (1.0 - th) * prev_y[j] + th * y_term[j];
                        }
                    } else {
                        std::memcpy(seg_buf.data() + k * dim, y_term, dim * sizeof(double));
                    }
                }
                out.dense_nodes.insert(out.dense_nodes.end(), seg_buf.begin(), seg_buf.end());
            }
            if (has_t_eval) {
                while (eval_idx < t_eval_len && t_eval_ptr[eval_idx] <= t_term) {
                    const double tq = t_eval_ptr[eval_idx];
                    if (h_term > 0.0 && tq < t_term) {
                        const double th = std::clamp((tq - prev_t) / h_term, 0.0, 1.0);
                        if (hermite_ok) {
                            eval_cubic_hermite(
                                th, h_term, dim, prev_y.data(), f_prev_term.data(),
                                y_term, f_curr_term.data(), eval_buf.data());
                        } else {
                            for (std::size_t j = 0; j < dim; ++j) {
                                eval_buf[j] = (1.0 - th) * prev_y[j] + th * y_term[j];
                            }
                        }
                        out.t_out.push_back(tq);
                        out.y_out.insert(out.y_out.end(), eval_buf.begin(), eval_buf.end());
                    } else {
                        out.t_out.push_back(tq);
                        out.y_out.insert(out.y_out.end(), y_term, y_term + dim);
                    }
                    ++eval_idx;
                }
            } else if (t_term > prev_t) {
                out.t_out.push_back(t_term);
                out.y_out.insert(out.y_out.end(), y_term, y_term + dim);
            }
            out.terminal_event = true;
            out.status = MOSAIC_OK;
            out.success = true;
            break;
        }

        if (session.has_last_step() && session.last_step_t1() > session.last_step_t0()) {
            const double s0 = session.last_step_t0();
            const double s1 = session.last_step_t1();
            if (dense_output) {
                bool seg_ok = true;
                for (std::size_t k = 0; k < 6u; ++k) {
                    if (session.evaluate_dense(kChebNodes6[k], seg_buf.data() + k * dim) != MOSAIC_OK) {
                        seg_ok = false;
                        break;
                    }
                }
                if (seg_ok) {
                    out.dense_t0.push_back(s0);
                    out.dense_t1.push_back(s1);
                    out.dense_nodes.insert(out.dense_nodes.end(), seg_buf.begin(), seg_buf.end());
                }
            }
            if (has_t_eval) {
                while (eval_idx < t_eval_len && t_eval_ptr[eval_idx] <= s1) {
                    const double tq = t_eval_ptr[eval_idx];
                    const double t_clamped = std::clamp(tq, s0, s1);
                    if (session.next_output_via_dense(t_clamped, eval_buf.data()) != MOSAIC_OK) {
                        out.status = MOSAIC_NUMERICAL_FAILURE;
                        out.counters = session.counters();
                        return out;
                    }
                    out.t_out.push_back(tq);
                    out.y_out.insert(out.y_out.end(), eval_buf.begin(), eval_buf.end());
                    ++eval_idx;
                }
            } else {
                out.t_out.push_back(session.current_time());
                out.y_out.insert(
                    out.y_out.end(), session.current_state(), session.current_state() + dim);
            }
        }

        if (adv == mosaic_ode::SessionAdvance::Complete || session.is_complete()) {
            out.status = MOSAIC_OK;
            out.success = true;
            break;
        }
        if (adv == mosaic_ode::SessionAdvance::Stopped) {
            out.status = session.checkpoint().stop_status;
            out.success = (out.status == MOSAIC_OK);
            break;
        }
    }

    const std::size_t extra_rhs = out.counters.rhs_evals;
    out.counters = session.counters();
    out.counters.rhs_evals += extra_rhs;
    out.method_used = auto_method_name(session.active_method());
    out.method_switches = session.regime_switches();
    out.dropped_events = session.dropped_event_count();
    for (std::size_t i = 0; i < session.event_count(); ++i) {
        const auto &ev = session.event(i);
        if (ev.event_index < out.ev_t.size()) {
            out.ev_t[ev.event_index].push_back(ev.t);
            const double *st_ptr = session.event_state(i);
            out.ev_y[ev.event_index].insert(out.ev_y[ev.event_index].end(), st_ptr, st_ptr + dim);
        }
    }
    return out;
}

PyObject *pack_poly_run_output(const PolyRunOutput &out, std::size_t dim, bool with_events) {
    PyObject *t_obj = vec_to_npy_1d(out.t_out);
    PyObject *y_obj = vec_to_npy_2d(out.y_out, out.t_out.size(), dim);
    PyObject *c_dict = full_counters_to_pydict(out.counters);
    PyObject *dt0_obj = Py_None;
    PyObject *dt1_obj = Py_None;
    PyObject *dnodes_obj = Py_None;
    Py_INCREF(Py_None);
    Py_INCREF(Py_None);
    Py_INCREF(Py_None);
    if (!out.dense_t0.empty()) {
        Py_DECREF(dt0_obj);
        Py_DECREF(dt1_obj);
        Py_DECREF(dnodes_obj);
        dt0_obj = vec_to_npy_1d(out.dense_t0);
        dt1_obj = vec_to_npy_1d(out.dense_t1);
        dnodes_obj = vec_to_npy_3d(out.dense_nodes, out.dense_t0.size(), 6u, dim);
    }
    PyObject *ev_t_list = Py_None;
    PyObject *ev_y_list = Py_None;
    if (with_events) {
        ev_t_list = PyList_New(static_cast<Py_ssize_t>(out.ev_t.size()));
        ev_y_list = PyList_New(static_cast<Py_ssize_t>(out.ev_y.size()));
        if (!ev_t_list || !ev_y_list) {
            Py_XDECREF(t_obj); Py_XDECREF(y_obj); Py_XDECREF(c_dict);
            Py_XDECREF(dt0_obj); Py_XDECREF(dt1_obj); Py_XDECREF(dnodes_obj);
            Py_XDECREF(ev_t_list); Py_XDECREF(ev_y_list);
            return nullptr;
        }
        for (std::size_t i = 0; i < out.ev_t.size(); ++i) {
            PyObject *ti = vec_to_npy_1d(out.ev_t[i]);
            PyObject *yi = vec_to_npy_2d(out.ev_y[i], out.ev_t[i].size(), dim);
            if (!ti || !yi) {
                Py_XDECREF(ti); Py_XDECREF(yi);
                Py_XDECREF(t_obj); Py_XDECREF(y_obj); Py_XDECREF(c_dict);
                Py_XDECREF(dt0_obj); Py_XDECREF(dt1_obj); Py_XDECREF(dnodes_obj);
                Py_DECREF(ev_t_list); Py_DECREF(ev_y_list);
                return nullptr;
            }
            PyList_SET_ITEM(ev_t_list, static_cast<Py_ssize_t>(i), ti);
            PyList_SET_ITEM(ev_y_list, static_cast<Py_ssize_t>(i), yi);
        }
    } else {
        Py_INCREF(Py_None);
        Py_INCREF(Py_None);
    }
    if (!t_obj || !y_obj || !c_dict || !dt0_obj || !dt1_obj || !dnodes_obj) {
        Py_XDECREF(t_obj); Py_XDECREF(y_obj); Py_XDECREF(c_dict);
        Py_XDECREF(dt0_obj); Py_XDECREF(dt1_obj); Py_XDECREF(dnodes_obj);
        Py_DECREF(ev_t_list); Py_DECREF(ev_y_list);
        return nullptr;
    }
    return Py_BuildValue(
        "{s:O,s:i,s:s,s:K,s:O,s:K,s:N,s:N,s:N,s:N,s:N,s:N,s:N,s:N}",
        "success", out.success ? Py_True : Py_False,
        "status", static_cast<int>(out.status),
        "method_used", out.method_used.c_str(),
        "method_switches", static_cast<unsigned long long>(out.method_switches),
        "terminal_event", out.terminal_event ? Py_True : Py_False,
        "dropped_events", static_cast<unsigned long long>(out.dropped_events),
        "t", t_obj,
        "y", y_obj,
        "dense_t0", dt0_obj,
        "dense_t1", dt1_obj,
        "dense_nodes", dnodes_obj,
        "t_events", ev_t_list,
        "y_events", ev_y_list,
        "counters", c_dict);
}

// Python callable bridge into PolyAutoSession (GIL strictly held).
PyObject *py_solve_poly_session(PyObject *, PyObject *args, PyObject *kwargs) {
    const char *method_str = "AUTO";
    PyObject *rhs_obj = nullptr;
    PyObject *t_span_obj = nullptr;
    PyObject *y0_obj = nullptr;
    PyObject *t_eval_obj = Py_None;
    int dense_output = 0;
    PyObject *events_obj = Py_None;
    double rtol = 1.0e-6;
    PyObject *atol_obj = Py_None;
    PyObject *jac_obj = Py_None;
    PyObject *jac_banded_obj = Py_None;
    PyObject *jvp_obj = Py_None;
    PyObject *dt_obj = Py_None;
    int is_autonomous = 0;
    const char *policy_str = "provided_only";
    unsigned long long max_steps = 100000ULL;
    double initial_step = 0.0;
    double max_step = std::numeric_limits<double>::infinity();
    int enforce_nonneg = 0;
    double nonneg_tol = 1.0e-14;
    int prefer_bdf = 0;
    unsigned long long max_dense_dim = 256ULL;
    const char *audit_ledger = nullptr;

    static char *kwlist[] = {
        const_cast<char *>("method"),
        const_cast<char *>("rhs"),
        const_cast<char *>("t_span"),
        const_cast<char *>("y0"),
        const_cast<char *>("t_eval"),
        const_cast<char *>("dense_output"),
        const_cast<char *>("events"),
        const_cast<char *>("rtol"),
        const_cast<char *>("atol"),
        const_cast<char *>("jac"),
        const_cast<char *>("jac_banded"),
        const_cast<char *>("jvp"),
        const_cast<char *>("time_derivative"),
        const_cast<char *>("is_autonomous"),
        const_cast<char *>("derivative_policy"),
        const_cast<char *>("max_steps"),
        const_cast<char *>("initial_step"),
        const_cast<char *>("max_step"),
        const_cast<char *>("enforce_nonnegativity"),
        const_cast<char *>("nonneg_tol"),
        const_cast<char *>("prefer_bdf_for_stiff"),
        const_cast<char *>("max_dense_dim"),
        const_cast<char *>("audit_ledger"),
        nullptr,
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "sOOO|OpOdOOOOOpsKddpdpKz:solve_poly_session", kwlist,
            &method_str, &rhs_obj, &t_span_obj, &y0_obj,
            &t_eval_obj, &dense_output, &events_obj, &rtol, &atol_obj,
            &jac_obj, &jac_banded_obj, &jvp_obj, &dt_obj, &is_autonomous,
            &policy_str, &max_steps, &initial_step, &max_step,
            &enforce_nonneg, &nonneg_tol, &prefer_bdf, &max_dense_dim, &audit_ledger)) {
        return nullptr;
    }
    if (!PyCallable_Check(rhs_obj)) {
        PyErr_SetString(PyExc_TypeError, "rhs must be callable");
        return nullptr;
    }
    double t0 = 0.0, t_end = 0.0;
    if (!PyArg_ParseTuple(t_span_obj, "dd:t_span", &t0, &t_end) || !(t_end > t0)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid t_span");
        return nullptr;
    }
    mosaic_derivative_policy deriv_policy = MOSAIC_DERIV_PROVIDED_ONLY;
    if (!parse_derivative_policy(policy_str, deriv_policy)) return nullptr;

    const std::string mstr(method_str);
    mosaic_ode::PolyAutoConfig pcfg{};
    pcfg.adaptive.rtol = rtol;
    pcfg.adaptive.atol = 1.0e-8;
    pcfg.adaptive.initial_step = initial_step;
    pcfg.adaptive.max_step = max_step;
    pcfg.adaptive.max_attempts = static_cast<std::uint64_t>(max_steps);
    pcfg.adaptive.enforce_nonnegativity = (enforce_nonneg != 0);
    pcfg.adaptive.nonneg_tol = nonneg_tol;
    pcfg.prefer_bdf_for_stiff = (prefer_bdf != 0);
    pcfg.max_dense_dim = static_cast<std::size_t>(max_dense_dim);
    if (mstr == "AUTO") {
        pcfg.regime_policy = mosaic_ode::SessionRegimePolicy::Auto;
        pcfg.initial_explicit = mosaic_ode::ExplicitRkMethod::Tsit5;
    } else if (mstr == "DOPRI5") {
        pcfg.regime_policy = mosaic_ode::SessionRegimePolicy::NonstiffOnly;
        pcfg.initial_explicit = mosaic_ode::ExplicitRkMethod::Dopri5;
    } else if (mstr == "TSIT5") {
        pcfg.regime_policy = mosaic_ode::SessionRegimePolicy::NonstiffOnly;
        pcfg.initial_explicit = mosaic_ode::ExplicitRkMethod::Tsit5;
    } else if (mstr == "RODAS5P") {
        pcfg.regime_policy = mosaic_ode::SessionRegimePolicy::StiffRodas5p;
    } else if (mstr == "BDF") {
        pcfg.regime_policy = mosaic_ode::SessionRegimePolicy::StiffBdf;
    } else {
        PyErr_SetString(PyExc_ValueError, "unsupported method for solve_poly_session");
        return nullptr;
    }

    const bool has_jac = (jac_obj != nullptr && jac_obj != Py_None);
    const bool has_band = (jac_banded_obj != nullptr && jac_banded_obj != Py_None);
    const bool has_jvp = (jvp_obj != nullptr && jvp_obj != Py_None);
    const bool has_dt = (dt_obj != nullptr && dt_obj != Py_None);
    if (deriv_policy == MOSAIC_DERIV_FORBIDDEN) {
        if (has_jac || has_band || has_jvp || has_dt) {
            PyErr_SetString(PyExc_ValueError, "derivatives passed under FUNCTION_ONLY policy");
            return nullptr;
        }
        if (mstr == "RODAS5P" || mstr == "BDF") {
            PyErr_SetString(PyExc_ValueError, "implicit method forbidden under FUNCTION_ONLY policy");
            return nullptr;
        }
    }

    PyObject *y0_arr_obj =
        PyArray_FROM_OTF(y0_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!y0_arr_obj) return nullptr;
    auto *y0_arr = reinterpret_cast<PyArrayObject *>(y0_arr_obj);
    if (PyArray_NDIM(y0_arr) != 1 || PyArray_DIM(y0_arr, 0) <= 0) {
        Py_DECREF(y0_arr_obj);
        PyErr_SetString(PyExc_ValueError, "y0 must be a non-empty 1D float64 array");
        return nullptr;
    }
    const std::size_t dim = static_cast<std::size_t>(PyArray_DIM(y0_arr, 0));
    const auto *y0_ptr = static_cast<const double *>(PyArray_DATA(y0_arr));

    // Scalar or vector atol
    PyObject *atol_arr_obj = nullptr;
    const double *atol_vec_ptr = nullptr;
    if (atol_obj != nullptr && atol_obj != Py_None) {
        if (PyFloat_Check(atol_obj) || PyLong_Check(atol_obj)) {
            pcfg.adaptive.atol = PyFloat_AsDouble(atol_obj);
            if (PyErr_Occurred()) {
                Py_DECREF(y0_arr_obj);
                return nullptr;
            }
        } else {
            atol_arr_obj =
                PyArray_FROM_OTF(atol_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
            if (!atol_arr_obj) {
                Py_DECREF(y0_arr_obj);
                return nullptr;
            }
            auto *a_arr = reinterpret_cast<PyArrayObject *>(atol_arr_obj);
            if (PyArray_NDIM(a_arr) != 1 || static_cast<std::size_t>(PyArray_DIM(a_arr, 0)) != dim) {
                Py_DECREF(atol_arr_obj);
                Py_DECREF(y0_arr_obj);
                PyErr_SetString(PyExc_ValueError, "vector atol length must equal len(y0)");
                return nullptr;
            }
            atol_vec_ptr = static_cast<const double *>(PyArray_DATA(a_arr));
            double min_a = atol_vec_ptr[0];
            for (std::size_t i = 1; i < dim; ++i) min_a = std::min(min_a, atol_vec_ptr[i]);
            pcfg.adaptive.atol = min_a;
        }
    }

    PyObject *t_eval_arr_obj = nullptr;
    const double *t_eval_ptr = nullptr;
    std::size_t t_eval_len = 0u;
    if (t_eval_obj != nullptr && t_eval_obj != Py_None) {
        t_eval_arr_obj =
            PyArray_FROM_OTF(t_eval_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
        if (!t_eval_arr_obj) {
            Py_XDECREF(atol_arr_obj);
            Py_DECREF(y0_arr_obj);
            return nullptr;
        }
        auto *te_arr = reinterpret_cast<PyArrayObject *>(t_eval_arr_obj);
        if (PyArray_NDIM(te_arr) != 1) {
            Py_DECREF(t_eval_arr_obj);
            Py_XDECREF(atol_arr_obj);
            Py_DECREF(y0_arr_obj);
            PyErr_SetString(PyExc_ValueError, "t_eval must be a 1D array");
            return nullptr;
        }
        t_eval_ptr = static_cast<const double *>(PyArray_DATA(te_arr));
        t_eval_len = static_cast<std::size_t>(PyArray_DIM(te_arr, 0));
    }

    PyOdeCallbackCtx cb_ctx{};
    cb_ctx.rhs_fn = rhs_obj;
    cb_ctx.jac_fn = has_jac ? jac_obj : nullptr;
    cb_ctx.jvp_fn = has_jvp ? jvp_obj : nullptr;
    cb_ctx.dt_fn = has_dt ? dt_obj : nullptr;

    std::size_t lower_bw = 0u, upper_bw = 0u;
    PyObject *band_fn_obj = nullptr;
    if (has_band) {
        unsigned long long lb = 0, ub = 0;
        if (!PyArg_ParseTuple(jac_banded_obj, "KKO:jac_banded", &lb, &ub, &band_fn_obj) ||
            !PyCallable_Check(band_fn_obj)) {
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_TypeError, "jac_banded[2] must be callable");
            }
            Py_XDECREF(t_eval_arr_obj);
            Py_XDECREF(atol_arr_obj);
            Py_DECREF(y0_arr_obj);
            return nullptr;
        }
        lower_bw = static_cast<std::size_t>(lb);
        upper_bw = static_cast<std::size_t>(ub);
        cb_ctx.jac_banded_fn = band_fn_obj;
    }

    // Parse events: list of dicts {"fn": callable, "direction": int, "terminal": bool, "tol": float}
    // Keep ev_seq alive until run_poly_session_core finishes so generator/iterator items never UAF.
    PyObject *ev_seq = nullptr;
    std::vector<PyEventBridgeCtx> ev_ctxs;
    std::vector<mosaic_ode::EventSpec> ev_specs;
    if (events_obj != nullptr && events_obj != Py_None) {
        ev_seq = PySequence_Fast(events_obj, "events must be a sequence");
        if (!ev_seq) {
            Py_XDECREF(t_eval_arr_obj);
            Py_XDECREF(atol_arr_obj);
            Py_DECREF(y0_arr_obj);
            return nullptr;
        }
        const Py_ssize_t ne = PySequence_Fast_GET_SIZE(ev_seq);
        ev_ctxs.resize(static_cast<std::size_t>(ne));
        ev_specs.resize(static_cast<std::size_t>(ne));
        for (Py_ssize_t i = 0; i < ne; ++i) {
            PyObject *d = PySequence_Fast_GET_ITEM(ev_seq, i);
            if (!PyDict_Check(d)) {
                Py_DECREF(ev_seq);
                Py_XDECREF(t_eval_arr_obj);
                Py_XDECREF(atol_arr_obj);
                Py_DECREF(y0_arr_obj);
                PyErr_SetString(PyExc_TypeError, "event spec must be a dict");
                return nullptr;
            }
            PyObject *fn = PyDict_GetItemString(d, "fn");
            if (!fn || !PyCallable_Check(fn)) {
                Py_DECREF(ev_seq);
                Py_XDECREF(t_eval_arr_obj);
                Py_XDECREF(atol_arr_obj);
                Py_DECREF(y0_arr_obj);
                PyErr_SetString(PyExc_TypeError, "event spec 'fn' must be callable");
                return nullptr;
            }
            PyObject *dir_o = PyDict_GetItemString(d, "direction");
            PyObject *term_o = PyDict_GetItemString(d, "terminal");
            PyObject *tol_o = PyDict_GetItemString(d, "tol");
            const int dir = dir_o ? static_cast<int>(PyLong_AsLong(dir_o)) : 0;
            const bool term = term_o ? (PyObject_IsTrue(term_o) == 1) : false;
            const double tol = tol_o ? PyFloat_AsDouble(tol_o) : 1.0e-13;
            if (PyErr_Occurred()) {
                Py_DECREF(ev_seq);
                Py_XDECREF(t_eval_arr_obj);
                Py_XDECREF(atol_arr_obj);
                Py_DECREF(y0_arr_obj);
                return nullptr;
            }
            ev_ctxs[static_cast<std::size_t>(i)] = PyEventBridgeCtx{fn, &cb_ctx.had_py_error};
            mosaic_ode::EventSpec sp{};
            sp.eval = py_bridge_event;
            sp.ctx = &ev_ctxs[static_cast<std::size_t>(i)];
            sp.direction = dir;
            sp.terminal = term;
            sp.tol = tol;
            ev_specs[static_cast<std::size_t>(i)] = sp;
        }
    }

    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = dim;
    sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
    sys.is_autonomous = is_autonomous ? 1u : 0u;
    sys.has_banded_structure = has_band ? 1u : 0u;
    sys.lower_bandwidth = lower_bw;
    sys.upper_bandwidth = upper_bw;
    sys.has_events = ev_specs.empty() ? 0u : 1u;
    sys.rhs = py_bridge_rhs;
    sys.jacobian_dense = has_jac ? py_bridge_jac : nullptr;
    sys.jacobian_banded = has_band ? py_bridge_jac_banded : nullptr;
    sys.jvp = has_jvp ? py_bridge_jvp : nullptr;
    sys.time_derivative = has_dt ? py_bridge_dt : nullptr;

    mosaic_ode::StepAuditJsonlWriter audit_writer;
    if (audit_ledger != nullptr && audit_ledger[0] != '\0') {
        if (!audit_writer.open(audit_ledger)) {
            Py_XDECREF(ev_seq);
            Py_XDECREF(t_eval_arr_obj);
            Py_XDECREF(atol_arr_obj);
            Py_DECREF(y0_arr_obj);
            PyErr_SetString(PyExc_OSError, "failed to open audit_ledger file");
            return nullptr;
        }
        pcfg.adaptive.audit_cb = mosaic_ode::StepAuditJsonlWriter::callback;
        pcfg.adaptive.audit_ctx = &audit_writer;
    }

    PolyRunOutput out = run_poly_session_core(
        sys, &cb_ctx, deriv_policy, y0_ptr, dim, t0, t_end,
        t_eval_ptr, t_eval_len, dense_output != 0, ev_specs, pcfg,
        atol_vec_ptr, &cb_ctx.had_py_error);
    audit_writer.close();
    if (audit_writer.has_io_error()) {
        Py_XDECREF(ev_seq);
        Py_XDECREF(t_eval_arr_obj);
        Py_XDECREF(atol_arr_obj);
        Py_DECREF(y0_arr_obj);
        PyErr_SetString(PyExc_OSError, "failed to write audit_ledger file");
        return nullptr;
    }

    Py_XDECREF(ev_seq);
    Py_XDECREF(t_eval_arr_obj);
    Py_XDECREF(atol_arr_obj);
    Py_DECREF(y0_arr_obj);

    if (cb_ctx.had_py_error || PyErr_Occurred()) {
        if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_RuntimeError, "Python callback failed");
        }
        return nullptr;
    }
    return pack_poly_run_output(out, dim, !ev_specs.empty());
}

// LAWSON damped-rotation carrier solve (GIL released when residual_rhs is None!).
PyObject *py_solve_lawson(PyObject *, PyObject *args, PyObject *kwargs) {
    PyObject *blocks_obj = nullptr;
    PyObject *t_span_obj = nullptr;
    PyObject *y0_obj = nullptr;
    PyObject *t_eval_obj = Py_None;
    PyObject *res_rhs_obj = Py_None;
    PyObject *full_rhs_obj = Py_None;
    double rtol = 1.0e-8;
    double atol = 1.0e-10;
    unsigned long long max_steps = 100000ULL;
    double initial_step = 0.0;
    double max_step = std::numeric_limits<double>::infinity();
    int subtract_generator = 0;
    static char *kwlist[] = {
        const_cast<char *>("blocks"),
        const_cast<char *>("t_span"),
        const_cast<char *>("y0"),
        const_cast<char *>("t_eval"),
        const_cast<char *>("residual_rhs"),
        const_cast<char *>("full_rhs"),
        const_cast<char *>("rtol"),
        const_cast<char *>("atol"),
        const_cast<char *>("max_steps"),
        const_cast<char *>("initial_step"),
        const_cast<char *>("max_step"),
        const_cast<char *>("subtract_generator"),
        nullptr,
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO|OOOddKddp:solve_lawson", kwlist,
            &blocks_obj, &t_span_obj, &y0_obj, &t_eval_obj, &res_rhs_obj, &full_rhs_obj,
            &rtol, &atol, &max_steps, &initial_step, &max_step, &subtract_generator)) {
        return nullptr;
    }
    double t0 = 0.0, t_end = 0.0;
    if (!PyArg_ParseTuple(t_span_obj, "dd:t_span", &t0, &t_end) || !(t_end > t0)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid t_span");
        return nullptr;
    }
    PyObject *b_arr_obj =
        PyArray_FROM_OTF(blocks_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyObject *y0_arr_obj =
        PyArray_FROM_OTF(y0_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!b_arr_obj || !y0_arr_obj) {
        Py_XDECREF(b_arr_obj);
        Py_XDECREF(y0_arr_obj);
        return nullptr;
    }
    auto *b_arr = reinterpret_cast<PyArrayObject *>(b_arr_obj);
    auto *y0_arr = reinterpret_cast<PyArrayObject *>(y0_arr_obj);
    if (PyArray_NDIM(b_arr) != 2 || PyArray_DIM(b_arr, 1) != 2 ||
        PyArray_NDIM(y0_arr) != 1 ||
        static_cast<std::size_t>(PyArray_DIM(b_arr, 0)) * 2u !=
            static_cast<std::size_t>(PyArray_DIM(y0_arr, 0))) {
        Py_DECREF(b_arr_obj);
        Py_DECREF(y0_arr_obj);
        PyErr_SetString(PyExc_ValueError, "blocks must be (dim/2, 2) and y0 1D float64");
        return nullptr;
    }
    const std::size_t n_blocks = static_cast<std::size_t>(PyArray_DIM(b_arr, 0));
    const std::size_t dim = n_blocks * 2u;
    const auto *b_ptr = static_cast<const double *>(PyArray_DATA(b_arr));
    const auto *y0_ptr = static_cast<const double *>(PyArray_DATA(y0_arr));
    std::vector<mosaic_ode::DampedRotationBlock> blocks(n_blocks);
    for (std::size_t i = 0; i < n_blocks; ++i) {
        blocks[i] = mosaic_ode::DampedRotationBlock{b_ptr[2u * i], b_ptr[2u * i + 1u]};
    }
    mosaic_ode::DampedRotationFlow flow;
    mosaic_status st = flow.configure(blocks.data(), blocks.size());
    if (st != MOSAIC_OK) {
        Py_DECREF(b_arr_obj);
        Py_DECREF(y0_arr_obj);
        PyErr_SetString(PyExc_ValueError, "invalid LAWSON blocks (damping must be >= 0 and finite)");
        return nullptr;
    }

    PyObject *t_eval_arr_obj = nullptr;
    std::vector<double> t_grid;
    if (t_eval_obj != nullptr && t_eval_obj != Py_None) {
        t_eval_arr_obj =
            PyArray_FROM_OTF(t_eval_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
        if (!t_eval_arr_obj) {
            Py_DECREF(b_arr_obj);
            Py_DECREF(y0_arr_obj);
            return nullptr;
        }
        auto *te_arr = reinterpret_cast<PyArrayObject *>(t_eval_arr_obj);
        if (PyArray_NDIM(te_arr) != 1 || PyArray_DIM(te_arr, 0) <= 0) {
            Py_DECREF(t_eval_arr_obj);
            Py_DECREF(b_arr_obj);
            Py_DECREF(y0_arr_obj);
            PyErr_SetString(PyExc_ValueError, "t_eval must be a non-empty 1D array");
            return nullptr;
        }
        const auto n_te = static_cast<std::size_t>(PyArray_DIM(te_arr, 0));
        const auto *te_ptr = static_cast<const double *>(PyArray_DATA(te_arr));
        t_grid.assign(te_ptr, te_ptr + n_te);
        Py_DECREF(t_eval_arr_obj);
    } else {
        t_grid.resize(101u);
        for (std::size_t j = 0; j < 101u; ++j) {
            t_grid[j] = t0 + (t_end - t0) * static_cast<double>(j) / 100.0;
        }
        t_grid.back() = t_end;
    }

    const bool has_res = (res_rhs_obj != nullptr && res_rhs_obj != Py_None);
    const bool has_full = (full_rhs_obj != nullptr && full_rhs_obj != Py_None);
    std::vector<double> y_out(t_grid.size() * dim, 0.0);
    mosaic_work_counters counters{};
    mosaic_work_counters_reset(&counters);

    if (!has_res && !has_full) {
        // Pure linear damped rotation carrier: zero Python callbacks -> GIL RELEASED!
        std::vector<double> y0_copy(y0_ptr, y0_ptr + dim);
        Py_BEGIN_ALLOW_THREADS
        try {
            for (std::size_t j = 0; j < t_grid.size(); ++j) {
                st = flow.apply_exp(t_grid[j] - t0, y0_copy.data(), y_out.data() + j * dim);
                if (st != MOSAIC_OK) break;
            }
            counters.accepted_steps = t_grid.size() > 0 ? (t_grid.size() - 1u) : 0u;
        } catch (...) {
            st = MOSAIC_INTERNAL_ERROR;
        }
        Py_END_ALLOW_THREADS
    } else {
        if (has_res && !PyCallable_Check(res_rhs_obj)) {
            Py_DECREF(b_arr_obj);
            Py_DECREF(y0_arr_obj);
            PyErr_SetString(PyExc_TypeError, "residual_rhs must be callable or None");
            return nullptr;
        }
        if (has_full && !PyCallable_Check(full_rhs_obj)) {
            Py_DECREF(b_arr_obj);
            Py_DECREF(y0_arr_obj);
            PyErr_SetString(PyExc_TypeError, "full_rhs must be callable or None");
            return nullptr;
        }
        PyOdeCallbackCtx res_ctx{};
        res_ctx.rhs_fn = res_rhs_obj;
        res_ctx.lawson_subtract_flow = (subtract_generator != 0) ? &flow : nullptr;
        mosaic_system_vtable_v2 res_sys{};
        res_sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        res_sys.dimension = dim;
        res_sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        res_sys.rhs = py_bridge_rhs;

        PyOdeCallbackCtx full_ctx{};
        full_ctx.rhs_fn = has_full ? full_rhs_obj : nullptr;
        mosaic_system_vtable_v2 full_sys{};
        full_sys.abi_version = MOSAIC_ODE_ABI_VERSION;
        full_sys.dimension = dim;
        full_sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
        full_sys.rhs = has_full ? py_bridge_rhs : nullptr;

        mosaic_ode::AdaptiveStepConfig cfg{};
        cfg.rtol = rtol;
        cfg.atol = atol;
        cfg.initial_step = initial_step;
        cfg.max_step = max_step;
        cfg.max_attempts = static_cast<std::uint64_t>(max_steps);

        std::vector<double> y_cur(y0_ptr, y0_ptr + dim);
        double t_cur = t0;
        bool full_verified = false;
        for (std::size_t j = 0; j < t_grid.size(); ++j) {
            if (t_grid[j] <= t_cur) {
                st = flow.apply_exp(t_grid[j] - t0, y0_ptr, y_out.data() + j * dim);
                if (st != MOSAIC_OK) break;
                continue;
            }
            const bool verify_now = (has_full && !full_verified);
            mosaic_ode::LawsonDopri5Solver solver;
            st = solver.configure(
                flow, res_sys, &res_ctx, y_cur.data(), t_cur, t_grid[j], cfg,
                verify_now ? &full_sys : nullptr,
                verify_now ? &full_ctx : nullptr);
            if (verify_now) full_verified = true;
            if (st == MOSAIC_OK) {
                st = solver.solve_to_end();
            }
            mosaic_work_counters_accumulate(&counters, &solver.counters());
            if (res_ctx.had_py_error || full_ctx.had_py_error || PyErr_Occurred()) {
                Py_DECREF(b_arr_obj);
                Py_DECREF(y0_arr_obj);
                if (!PyErr_Occurred()) {
                    PyErr_SetString(PyExc_RuntimeError, "LAWSON callback failed");
                }
                return nullptr;
            }
            if (st != MOSAIC_OK) break;
            std::memcpy(y_cur.data(), solver.current_state(), dim * sizeof(double));
            std::memcpy(y_out.data() + j * dim, y_cur.data(), dim * sizeof(double));
            t_cur = t_grid[j];
        }
    }

    Py_DECREF(b_arr_obj);
    Py_DECREF(y0_arr_obj);
    PyObject *t_obj = vec_to_npy_1d(t_grid);
    PyObject *y_obj = vec_to_npy_2d(y_out, t_grid.size(), dim);
    PyObject *c_dict = full_counters_to_pydict(counters);
    if (!t_obj || !y_obj || !c_dict) {
        Py_XDECREF(t_obj); Py_XDECREF(y_obj); Py_XDECREF(c_dict);
        return nullptr;
    }
    return Py_BuildValue(
        "{s:O,s:i,s:N,s:N,s:N}",
        "success", st == MOSAIC_OK ? Py_True : Py_False,
        "status", static_cast<int>(st),
        "t", t_obj,
        "y", y_obj,
        "counters", c_dict);
}

PyObject *py_validate_rhs_expr(PyObject *, PyObject *args, PyObject *kwargs) {
    PyObject *expr_seq = nullptr;
    const char *mode_str = "ode";
    const char *bc_str = "zero_neumann";
    unsigned long long num_params = 0ULL;
    unsigned long long grid_nx = 1ULL;
    unsigned long long grid_ny = 1ULL;
    unsigned long long y_len = 0ULL;
    static char *kwlist[] = {
        const_cast<char *>("expressions"),
        const_cast<char *>("domain_mode"),
        const_cast<char *>("lap1d_boundary"),
        const_cast<char *>("num_params"),
        const_cast<char *>("grid_nx"),
        const_cast<char *>("grid_ny"),
        const_cast<char *>("y_len"),
        nullptr,
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|ssKKKK:validate_rhs_expr", kwlist,
            &expr_seq, &mode_str, &bc_str, &num_params, &grid_nx, &grid_ny, &y_len)) {
        return nullptr;
    }
    mosaic_ode::ast::DomainMode mode = mosaic_ode::ast::DomainMode::Ode;
    mosaic_ode::ast::StencilBoundary bc = mosaic_ode::ast::StencilBoundary::ZeroNeumann;
    if (!parse_domain_mode(mode_str, mode) || !parse_boundary(bc_str, bc)) return nullptr;

    std::vector<std::string> exprs;
    if (!extract_expr_list(expr_seq, exprs)) return nullptr;

    mosaic_ode::ast::RhsAstSpec spec{};
    spec.domain_mode = mode;
    spec.lap1d_boundary = bc;
    spec.num_components = exprs.size();
    spec.num_params = static_cast<std::size_t>(num_params);
    spec.grid_nx = static_cast<std::size_t>(grid_nx);
    spec.grid_ny = static_cast<std::size_t>(grid_ny);
    spec.expressions = std::move(exprs);

    mosaic_ode::ast::RhsAstProgram prog{};
    std::string err;
    const mosaic_status st = mosaic_ode::ast::parse_and_validate(spec, prog, err);
    if (st != MOSAIC_OK) {
        PyErr_SetString(PyExc_ValueError, err.empty() ? "invalid rhs_expr" : err.c_str());
        return nullptr;
    }
    std::size_t expected_dim = 0u;
    if (!mosaic_ode::ast::validate_domain_dims(
            prog.domain_mode, prog.num_components, spec.grid_nx, spec.grid_ny, expected_dim)) {
        PyErr_SetString(PyExc_ValueError, "invalid grid dimensions for domain mode");
        return nullptr;
    }
    if (y_len > 0ULL && static_cast<std::size_t>(y_len) != expected_dim) {
        PyErr_Format(
            PyExc_ValueError, "y0 length %llu does not match expression state dimension %zu",
            y_len, expected_dim);
        return nullptr;
    }
    return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(prog.canonical_digest64));
}

struct AstCallbackCtx {
    const mosaic_ode::ast::RhsAstProgram *prog{nullptr};
    const double *params{nullptr};
    std::size_t params_len{0};
    std::size_t nx{1};
    std::size_t ny{1};
    std::vector<double> ej_buf;
};

mosaic_status ast_vtable_rhs(
    void *raw_ctx, double t, const double *y, std::size_t dim, double *out) {
    const auto *ctx = static_cast<const AstCallbackCtx *>(raw_ctx);
    return mosaic_ode::ast::eval_rhs_cpu(
        *ctx->prog, t, y, dim, ctx->params, ctx->params_len, ctx->nx, ctx->ny, out);
}

mosaic_status ast_vtable_jvp(
    void *raw_ctx, double t, const double *y, const double *v, std::size_t dim, double *out) {
    const auto *ctx = static_cast<const AstCallbackCtx *>(raw_ctx);
    return mosaic_ode::ast::eval_jvp_cpu(
        *ctx->prog, t, y, v, dim, ctx->params, ctx->params_len, ctx->nx, ctx->ny, nullptr, out);
}

mosaic_status ast_vtable_jac_dense(
    void *raw_ctx, double t, const double *y, std::size_t dim, double *jac_out) {
    auto *ctx = static_cast<AstCallbackCtx *>(raw_ctx);
    if (ctx->ej_buf.size() != dim) ctx->ej_buf.assign(dim, 0.0);
    std::vector<double> col(dim, 0.0);
    for (std::size_t j = 0; j < dim; ++j) {
        std::fill(ctx->ej_buf.begin(), ctx->ej_buf.end(), 0.0);
        ctx->ej_buf[j] = 1.0;
        const mosaic_status st = mosaic_ode::ast::eval_jvp_cpu(
            *ctx->prog, t, y, ctx->ej_buf.data(), dim,
            ctx->params, ctx->params_len, ctx->nx, ctx->ny, nullptr, col.data());
        if (st != MOSAIC_OK) return st;
        for (std::size_t i = 0; i < dim; ++i) {
            jac_out[i * dim + j] = col[i];
        }
    }
    return MOSAIC_OK;
}

double ast_wrms(
    const double *vec, const double *ya, const double *yb, std::size_t dim,
    double rtol, double atol) noexcept {
    long double sq = 0.0L;
    for (std::size_t i = 0; i < dim; ++i) {
        const double sc = atol + rtol * std::max(std::fabs(ya[i]), std::fabs(yb[i]));
        if (!(sc > 0.0) || !std::isfinite(sc)) return std::numeric_limits<double>::infinity();
        const long double q = static_cast<long double>(vec[i]) / static_cast<long double>(sc);
        sq += q * q;
    }
    return std::sqrt(static_cast<double>(sq / static_cast<long double>(dim)));
}

// Pure C++ matrix-free Newton-GMRES(m=20) BDF1/BDF2 for AST programs (GIL released).
bool solve_ast_jfnk_cpu(
    const mosaic_ode::ast::RhsAstProgram &prog,
    const double *y0_ptr,
    std::size_t dim,
    const double *params_ptr,
    std::size_t params_len,
    std::size_t nx,
    std::size_t ny,
    const std::vector<double> &t_sched,
    double rtol,
    double atol,
    double initial_step,
    double max_step,
    std::uint64_t max_attempts,
    bool dense_output,
    std::vector<double> &traj_out,
    std::vector<double> &dense_t0,
    std::vector<double> &dense_t1,
    std::vector<double> &h_y0,
    std::vector<double> &h_f0,
    std::vector<double> &h_y1,
    std::vector<double> &h_f1,
    double &max_res_wrms,
    mosaic_work_counters &counters,
    mosaic_status &status_out) noexcept {
    try {
        const std::size_t n_out = t_sched.size();
        traj_out.assign(n_out * dim, 0.0);
        std::memcpy(traj_out.data(), y0_ptr, dim * sizeof(double));
        const double t0 = t_sched.front();
        const double t_end = t_sched.back();
        double t_cur = t0;
        std::vector<double> y_cur(y0_ptr, y0_ptr + dim);
        std::vector<double> y_prev(y_cur);
        std::vector<double> f_cur(dim, 0.0);
        counters.rhs_evals += 1u;
        status_out = mosaic_ode::ast::eval_rhs_cpu(
            prog, t_cur, y_cur.data(), dim, params_ptr, params_len, nx, ny, f_cur.data());
        if (status_out != MOSAIC_OK) return false;

        double f_norm = 0.0;
        for (double v : f_cur) f_norm += v * v;
        f_norm = std::max(1.0, std::sqrt(f_norm));
        double h_cur = (initial_step > 0.0)
                           ? initial_step
                           : std::min({max_step, t_end - t0, std::max(1.0e-6, 0.01 / f_norm)});
        double h_prev = h_cur;
        bool has_bdf2 = false;
        std::size_t next_out = 1u;
        const std::size_t m_max = std::min<std::size_t>(dim, 20u);
        const double newton_tol = 0.05;
        max_res_wrms = 0.0;

        std::vector<double> psi(dim), y_it(dim), f_it(dim), res(dim), lte(dim), yp(dim);
        std::vector<double> y_cand(dim), f_cand(dim), f_chk(dim), delta(dim), w(dim), jv(dim);
        std::vector<double> V((m_max + 1u) * dim);
        std::vector<double> H((m_max + 1u) * m_max);
        std::vector<double> g(m_max + 1u), cs(m_max), sn(m_max), y_gm(m_max);

        for (std::uint64_t attempt = 0; attempt < max_attempts && t_cur < t_end; ++attempt) {
            double h = std::min({h_cur, max_step, t_end - t_cur});
            if (!(h >= 1.0e-15 && t_cur + h > t_cur)) {
                status_out = MOSAIC_NUMERICAL_FAILURE;
                return false;
            }
            const double t_next = (t_cur + h >= t_end) ? t_end : (t_cur + h);
            h = t_next - t_cur;
            const bool use_bdf2 = has_bdf2 && h <= 2.0 * h_prev;
            const double omega = use_bdf2 ? (h / h_prev) : 1.0;
            const double gamma_s = use_bdf2 ? ((1.0 + omega) / (1.0 + 2.0 * omega) * h) : h;
            if (use_bdf2) {
                const double a0 = (1.0 + omega) * (1.0 + omega) / (1.0 + 2.0 * omega);
                const double a1 = (omega * omega) / (1.0 + 2.0 * omega);
                for (std::size_t i = 0; i < dim; ++i) {
                    psi[i] = a0 * y_cur[i] - a1 * y_prev[i];
                    y_it[i] = y_cur[i] + omega * (y_cur[i] - y_prev[i]);
                }
            } else {
                std::memcpy(psi.data(), y_cur.data(), dim * sizeof(double));
                for (std::size_t i = 0; i < dim; ++i) y_it[i] = y_cur[i] + h * f_cur[i];
            }

            bool converged = false;
            for (int nit = 0; nit < 12; ++nit) {
                counters.rhs_evals += 1u;
                if (mosaic_ode::ast::eval_rhs_cpu(
                        prog, t_next, y_it.data(), dim, params_ptr, params_len, nx, ny,
                        f_it.data()) != MOSAIC_OK) {
                    break;
                }
                for (std::size_t i = 0; i < dim; ++i) res[i] = y_it[i] - psi[i] - gamma_s * f_it[i];
                const double res_w = ast_wrms(res.data(), y_cur.data(), y_it.data(), dim, rtol, atol);
                if (!std::isfinite(res_w)) break;
                if (res_w <= newton_tol) {
                    converged = true;
                    break;
                }
                counters.newton_iterations += 1u;
                double beta = 0.0;
                for (std::size_t i = 0; i < dim; ++i) beta += res[i] * res[i];
                beta = std::sqrt(beta);
                if (!(beta > 0.0) || !std::isfinite(beta)) break;
                for (std::size_t i = 0; i < dim; ++i) V[i] = -res[i] / beta;
                std::fill(H.begin(), H.end(), 0.0);
                std::fill(g.begin(), g.end(), 0.0);
                g[0] = beta;
                std::size_t k_end = 0u;
                bool gm_ok = false;
                for (std::size_t j = 0; j < m_max; ++j) {
                    counters.jvp_evals += 1u;
                    counters.krylov_iterations += 1u;
                    if (mosaic_ode::ast::eval_jvp_cpu(
                            prog, t_next, y_it.data(), V.data() + j * dim, dim,
                            params_ptr, params_len, nx, ny, nullptr, jv.data()) != MOSAIC_OK) {
                        k_end = 0u;
                        break;
                    }
                    for (std::size_t i = 0; i < dim; ++i) w[i] = V[j * dim + i] - gamma_s * jv[i];
                    for (std::size_t i = 0; i <= j; ++i) {
                        double dot = 0.0;
                        const double *vi = V.data() + i * dim;
                        for (std::size_t r = 0; r < dim; ++r) dot += vi[r] * w[r];
                        H[i * m_max + j] = dot;
                        for (std::size_t r = 0; r < dim; ++r) w[r] -= dot * vi[r];
                    }
                    double wn = 0.0;
                    for (double val : w) wn += val * val;
                    wn = std::sqrt(wn);
                    H[(j + 1u) * m_max + j] = wn;
                    for (std::size_t i = 0; i < j; ++i) {
                        const double tmp = cs[i] * H[i * m_max + j] + sn[i] * H[(i + 1u) * m_max + j];
                        H[(i + 1u) * m_max + j] =
                            -sn[i] * H[i * m_max + j] + cs[i] * H[(i + 1u) * m_max + j];
                        H[i * m_max + j] = tmp;
                    }
                    const double h_jj = H[j * m_max + j];
                    const double h_jp = H[(j + 1u) * m_max + j];
                    const double denom = std::hypot(h_jj, h_jp);
                    if (!(denom > 0.0) || !std::isfinite(denom)) break;
                    cs[j] = h_jj / denom;
                    sn[j] = h_jp / denom;
                    H[j * m_max + j] = denom;
                    H[(j + 1u) * m_max + j] = 0.0;
                    g[j + 1u] = -sn[j] * g[j];
                    g[j] = cs[j] * g[j];
                    k_end = j + 1u;
                    if (std::fabs(g[k_end]) <= 1.0e-4 * beta || wn <= 1.0e-14 * beta) {
                        gm_ok = true;
                        break;
                    }
                    for (std::size_t r = 0; r < dim; ++r) V[k_end * dim + r] = w[r] / wn;
                }
                if (k_end == 0u) break;
                if (k_end == m_max) gm_ok = true;
                if (!gm_ok) break;
                for (std::size_t i = k_end; i-- > 0;) {
                    double s = g[i];
                    for (std::size_t j = i + 1u; j < k_end; ++j) s -= H[i * m_max + j] * y_gm[j];
                    if (std::fabs(H[i * m_max + i]) <= 1.0e-15) {
                        k_end = 0u;
                        break;
                    }
                    y_gm[i] = s / H[i * m_max + i];
                }
                if (k_end == 0u) break;
                std::fill(delta.begin(), delta.end(), 0.0);
                for (std::size_t j = 0; j < k_end; ++j) {
                    const double *vj = V.data() + j * dim;
                    for (std::size_t r = 0; r < dim; ++r) delta[r] += y_gm[j] * vj[r];
                }
                double alpha = 1.0;
                bool improved = false;
                while (alpha >= 0.125) {
                    for (std::size_t i = 0; i < dim; ++i) y_cand[i] = y_it[i] + alpha * delta[i];
                    counters.rhs_evals += 1u;
                    if (mosaic_ode::ast::eval_rhs_cpu(
                            prog, t_next, y_cand.data(), dim, params_ptr, params_len, nx, ny,
                            f_cand.data()) == MOSAIC_OK) {
                        for (std::size_t i = 0; i < dim; ++i) {
                            res[i] = y_cand[i] - psi[i] - gamma_s * f_cand[i];
                        }
                        const double rw_c = ast_wrms(res.data(), y_cur.data(), y_cand.data(), dim, rtol, atol);
                        if (std::isfinite(rw_c) && rw_c < res_w) {
                            y_it.swap(y_cand);
                            f_it.swap(f_cand);
                            improved = true;
                            break;
                        }
                    }
                    alpha *= 0.5;
                }
                if (!improved) break;
            }

            if (converged) {
                counters.rhs_evals += 1u;
                counters.residual_evals += 1u;
                if (mosaic_ode::ast::eval_rhs_cpu(
                        prog, t_next, y_it.data(), dim, params_ptr, params_len, nx, ny,
                        f_chk.data()) == MOSAIC_OK) {
                    for (std::size_t i = 0; i < dim; ++i) res[i] = y_it[i] - psi[i] - gamma_s * f_chk[i];
                    const double res_chk = ast_wrms(res.data(), y_cur.data(), y_it.data(), dim, rtol, atol);
                    if (use_bdf2) {
                        const double c_lte = (1.0 + omega) / (2.0 + 3.0 * omega);
                        const double om2 = omega * omega;
                        for (std::size_t i = 0; i < dim; ++i) {
                            yp[i] = y_cur[i] + h * f_cur[i] +
                                    om2 * (y_prev[i] - y_cur[i] + h_prev * f_cur[i]);
                            lte[i] = c_lte * (y_it[i] - yp[i]);
                        }
                    } else {
                        for (std::size_t i = 0; i < dim; ++i) {
                            lte[i] = 0.5 * (y_it[i] - (y_cur[i] + h * f_cur[i]));
                        }
                    }
                    const double lte_w = ast_wrms(lte.data(), y_cur.data(), y_it.data(), dim, rtol, atol);
                    if (std::isfinite(res_chk) && res_chk <= newton_tol &&
                        std::isfinite(lte_w) && lte_w <= 1.0) {
                        max_res_wrms = std::max(max_res_wrms, res_chk);
                        if (dense_output) {
                            dense_t0.push_back(t_cur);
                            dense_t1.push_back(t_next);
                            h_y0.insert(h_y0.end(), y_cur.begin(), y_cur.end());
                            h_f0.insert(h_f0.end(), f_cur.begin(), f_cur.end());
                            h_y1.insert(h_y1.end(), y_it.begin(), y_it.end());
                            h_f1.insert(h_f1.end(), f_chk.begin(), f_chk.end());
                        }
                        while (next_out < n_out && t_sched[next_out] <= t_next) {
                            const double s = std::clamp((t_sched[next_out] - t_cur) / h, 0.0, 1.0);
                            eval_cubic_hermite(
                                s, h, dim, y_cur.data(), f_cur.data(),
                                y_it.data(), f_chk.data(), traj_out.data() + next_out * dim);
                            ++next_out;
                        }
                        y_prev.swap(y_cur);
                        y_cur = y_it;
                        f_cur = f_chk;
                        h_prev = h;
                        has_bdf2 = true;
                        t_cur = t_next;
                        counters.accepted_steps += 1u;
                        const double exp_k = use_bdf2 ? (1.0 / 3.0) : 0.5;
                        const double fac = (lte_w == 0.0)
                                               ? 3.0
                                               : std::clamp(0.9 * std::pow(lte_w, -exp_k), 0.2, 3.0);
                        h_cur = h * fac;
                        continue;
                    }
                    counters.rejected_steps += 1u;
                    const double fac = (std::isfinite(lte_w) && lte_w > 0.0)
                                           ? std::clamp(0.9 * std::pow(lte_w, -0.5), 0.2, 0.5)
                                           : 0.5;
                    h_cur = h * fac;
                    continue;
                }
            }
            counters.rejected_steps += 1u;
            h_cur = 0.5 * h;
        }
        status_out = (t_cur >= t_end && next_out == n_out) ? MOSAIC_OK : MOSAIC_RESOURCE_EXHAUSTED;
        return status_out == MOSAIC_OK;
    } catch (...) {
        status_out = MOSAIC_INTERNAL_ERROR;
        return false;
    }
}

// Pure AST CPU or lazy NVRTC GPU trajectory solve: ALWAYS releases GIL!
PyObject *py_solve_rhs_expr(PyObject *, PyObject *args, PyObject *kwargs) {
    PyObject *expr_seq = nullptr;
    PyObject *t_span_obj = nullptr;
    PyObject *y0_obj = nullptr;
    PyObject *params_obj = Py_None;
    const char *mode_str = "ode";
    const char *bc_str = "zero_neumann";
    unsigned long long grid_nx = 1ULL;
    unsigned long long grid_ny = 1ULL;
    PyObject *t_sched_obj = Py_None;
    const char *method_str = "DOPRI5";
    const char *gpu_str = "auto";
    int dense_output = 0;
    const char *policy_str = "allow_fd";
    double rtol = 1.0e-8;
    double atol = 1.0e-10;
    unsigned long long max_steps = 100000ULL;
    double initial_step = 0.0;
    double max_step = 1.0e30;
    const char *nvrtc_lib_path = nullptr;
    const char *cache_dir = nullptr;
    int is_autonomous = 0;

    static char *kwlist[] = {
        const_cast<char *>("expressions"),
        const_cast<char *>("t_span"),
        const_cast<char *>("y0"),
        const_cast<char *>("params"),
        const_cast<char *>("domain_mode"),
        const_cast<char *>("lap1d_boundary"),
        const_cast<char *>("grid_nx"),
        const_cast<char *>("grid_ny"),
        const_cast<char *>("t_schedule"),
        const_cast<char *>("method"),
        const_cast<char *>("gpu"),
        const_cast<char *>("dense_output"),
        const_cast<char *>("derivative_policy"),
        const_cast<char *>("rtol"),
        const_cast<char *>("atol"),
        const_cast<char *>("max_steps"),
        const_cast<char *>("initial_step"),
        const_cast<char *>("max_step"),
        const_cast<char *>("nvrtc_lib_path"),
        const_cast<char *>("cache_dir"),
        const_cast<char *>("is_autonomous"),
        nullptr,
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO|OssKKOsspsddKddzzp:solve_rhs_expr", kwlist,
            &expr_seq, &t_span_obj, &y0_obj, &params_obj, &mode_str, &bc_str,
            &grid_nx, &grid_ny, &t_sched_obj, &method_str, &gpu_str, &dense_output,
            &policy_str, &rtol, &atol, &max_steps, &initial_step, &max_step,
            &nvrtc_lib_path, &cache_dir, &is_autonomous)) {
        return nullptr;
    }

    double t0 = 0.0, t_end = 0.0;
    if (!PyArg_ParseTuple(t_span_obj, "dd:t_span", &t0, &t_end) || !(t_end > t0)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid t_span");
        return nullptr;
    }
    mosaic_ode::ast::DomainMode mode = mosaic_ode::ast::DomainMode::Ode;
    mosaic_ode::ast::StencilBoundary bc = mosaic_ode::ast::StencilBoundary::ZeroNeumann;
    mosaic_derivative_policy deriv_policy = MOSAIC_DERIV_ALLOW_FD;
    if (!parse_domain_mode(mode_str, mode) || !parse_boundary(bc_str, bc) ||
        !parse_derivative_policy(policy_str, deriv_policy)) {
        return nullptr;
    }

    std::vector<std::string> exprs;
    if (!extract_expr_list(expr_seq, exprs)) return nullptr;

    mosaic_ode::ast::RhsAstSpec spec{};
    spec.domain_mode = mode;
    spec.lap1d_boundary = bc;
    spec.num_components = exprs.size();
    spec.grid_nx = static_cast<std::size_t>(grid_nx);
    spec.grid_ny = static_cast<std::size_t>(grid_ny);

    PyObject *y0_arr_obj =
        PyArray_FROM_OTF(y0_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!y0_arr_obj) return nullptr;
    auto *y0_arr = reinterpret_cast<PyArrayObject *>(y0_arr_obj);
    if (PyArray_NDIM(y0_arr) != 1 || PyArray_DIM(y0_arr, 0) <= 0) {
        Py_DECREF(y0_arr_obj);
        PyErr_SetString(PyExc_ValueError, "y0 must be a non-empty 1D float64 array");
        return nullptr;
    }
    std::vector<double> y0_vec(
        static_cast<const double *>(PyArray_DATA(y0_arr)),
        static_cast<const double *>(PyArray_DATA(y0_arr)) + PyArray_DIM(y0_arr, 0));
    Py_DECREF(y0_arr_obj);

    std::vector<double> params_vec;
    if (params_obj != nullptr && params_obj != Py_None) {
        PyObject *p_arr_obj =
            PyArray_FROM_OTF(params_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
        if (!p_arr_obj) return nullptr;
        auto *p_arr = reinterpret_cast<PyArrayObject *>(p_arr_obj);
        if (PyArray_NDIM(p_arr) != 1) {
            Py_DECREF(p_arr_obj);
            PyErr_SetString(PyExc_ValueError, "params must be a 1D float64 array");
            return nullptr;
        }
        params_vec.assign(
            static_cast<const double *>(PyArray_DATA(p_arr)),
            static_cast<const double *>(PyArray_DATA(p_arr)) + PyArray_DIM(p_arr, 0));
        Py_DECREF(p_arr_obj);
    }
    spec.num_params = params_vec.size();
    spec.expressions = exprs;

    // Validate AST strictly BEFORE touching CompanionLoader or NVRTC!
    mosaic_ode::ast::RhsAstProgram prog{};
    std::string parse_err;
    if (mosaic_ode::ast::parse_and_validate(spec, prog, parse_err) != MOSAIC_OK) {
        PyErr_SetString(PyExc_ValueError, parse_err.empty() ? "invalid rhs_expr" : parse_err.c_str());
        return nullptr;
    }
    std::size_t expected_dim = 0u;
    if (!mosaic_ode::ast::validate_domain_dims(
            prog.domain_mode, prog.num_components, spec.grid_nx, spec.grid_ny, expected_dim) ||
        y0_vec.size() != expected_dim) {
        PyErr_SetString(PyExc_ValueError, "y0 length does not match AST domain dimensions");
        return nullptr;
    }
    // Fail-closed check for embedded NUL bytes prior to C-string handoff.
    for (const auto &s : exprs) {
        if (std::strlen(s.c_str()) != s.size()) {
            PyErr_SetString(PyExc_ValueError, "embedded NUL byte rejected");
            return nullptr;
        }
    }

    std::vector<double> t_sched;
    if (t_sched_obj != nullptr && t_sched_obj != Py_None) {
        PyObject *ts_arr_obj =
            PyArray_FROM_OTF(t_sched_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
        if (!ts_arr_obj) return nullptr;
        auto *ts_arr = reinterpret_cast<PyArrayObject *>(ts_arr_obj);
        if (PyArray_NDIM(ts_arr) != 1 || PyArray_DIM(ts_arr, 0) < 2) {
            Py_DECREF(ts_arr_obj);
            PyErr_SetString(PyExc_ValueError, "t_schedule must be 1D float64 with >= 2 points");
            return nullptr;
        }
        t_sched.assign(
            static_cast<const double *>(PyArray_DATA(ts_arr)),
            static_cast<const double *>(PyArray_DATA(ts_arr)) + PyArray_DIM(ts_arr, 0));
        Py_DECREF(ts_arr_obj);
        for (std::size_t k = 0; k < t_sched.size(); ++k) {
            if (!std::isfinite(t_sched[k]) || t_sched[k] < t0 || t_sched[k] > t_end) {
                PyErr_SetString(PyExc_ValueError, "t_schedule values must be finite and within t_span");
                return nullptr;
            }
            if (k > 0u && !(t_sched[k] > t_sched[k - 1u])) {
                PyErr_SetString(PyExc_ValueError, "t_schedule must be strictly increasing");
                return nullptr;
            }
        }
    } else {
        t_sched.resize(101u);
        for (std::size_t j = 0; j < 101u; ++j) {
            t_sched[j] = t0 + (t_end - t0) * static_cast<double>(j) / 100.0;
        }
        t_sched.back() = t_end;
    }

    const std::string mstr(method_str);
    const std::string gstr(gpu_str);
    if (gstr != "auto" && gstr != "off" && gstr != "on") {
        PyErr_SetString(PyExc_ValueError, "gpu must be 'auto', 'off', or 'on'");
        return nullptr;
    }
    const bool want_explicit = (mstr == "AUTO" || mstr == "DOPRI5" || mstr == "TSIT5");
    if (!want_explicit && mstr != "RODAS5P" && mstr != "BDF" && mstr != "JFNK") {
        PyErr_SetString(PyExc_ValueError, "unsupported method for rhs_expr");
        return nullptr;
    }
    if (!want_explicit && deriv_policy == MOSAIC_DERIV_FORBIDDEN) {
        PyErr_SetString(PyExc_ValueError, "implicit/JFNK method forbidden under FUNCTION_ONLY policy");
        return nullptr;
    }

    const std::size_t dim = expected_dim;
    const std::size_t n_out = t_sched.size();
    const bool use_tsit5 = (mstr == "TSIT5" || mstr == "AUTO");
    const std::string nvrtc_path_copy = (nvrtc_lib_path != nullptr) ? nvrtc_lib_path : "";
    const std::string cache_dir_copy = (cache_dir != nullptr) ? cache_dir : "";

    mosaic_status st = MOSAIC_OK;
    bool success = false;
    bool gpu_used = false;
    std::uint64_t compile_ns = 0u;
    int cache_hit = 0;
    std::uint64_t method_switches = 0u;
    double max_res_wrms = 0.0;
    std::string method_used = want_explicit ? (use_tsit5 ? "TSIT5" : "DOPRI5") : mstr;
    std::string err_msg;
    std::string fallback_reason;
    std::vector<double> traj_out;
    std::vector<double> dense_t0, dense_t1, dense_nodes;
    std::vector<double> h_y0, h_f0, h_y1, h_f1;
    mosaic_work_counters counters{};
    mosaic_work_counters_reset(&counters);

    Py_BEGIN_ALLOW_THREADS
    try {
    if (want_explicit && dense_output == 0) {
        bool try_gpu = (gstr == "auto" || gstr == "on");
        if (try_gpu && n_out > MOSAIC_NVRTC_MAX_OUTPUTS) {
            if (gstr == "on") {
                st = MOSAIC_INVALID_ARGUMENT;
                err_msg = "n_outputs exceeds NVRTC trajectory limit (1024)";
                try_gpu = false;
            } else {
                fallback_reason = "n_outputs_exceeds_nvrtc_limit";
                try_gpu = false;
            }
        }
        if (try_gpu) {
            mosaic_ode::CompanionLoader loader;
            const bool loaded = loader.load_nvrtc(
                counters, nvrtc_path_copy.empty() ? nullptr : nvrtc_path_copy.c_str());
            if (!loaded || loader.nvrtc_api() == nullptr) {
                const std::string lerr = loader.nvrtc_last_error() ? loader.nvrtc_last_error()
                                                                   : "libmosaic_nvrtc_fast.so unavailable";
                if (gstr == "on") {
                    st = MOSAIC_UNSUPPORTED_CAPABILITY;
                    err_msg = lerr;
                } else {
                    fallback_reason = lerr;
                }
            } else {
                std::vector<const char *> c_exprs;
                c_exprs.reserve(exprs.size());
                for (const auto &s : exprs) c_exprs.push_back(s.c_str());
                mosaic_nvrtc_ast_spec nspec{};
                nspec.domain_mode = static_cast<int32_t>(mode);
                nspec.lap1d_boundary = static_cast<int32_t>(bc);
                nspec.num_components = exprs.size();
                nspec.num_params = params_vec.size();
                nspec.grid_nx = spec.grid_nx;
                nspec.grid_ny = spec.grid_ny;
                nspec.expressions = c_exprs.data();
                nspec.cache_dir = cache_dir_copy.empty() ? nullptr : cache_dir_copy.c_str();
                mosaic_nvrtc_compile_info cinfo{};
                char err_buf[256]{};
                void *nh = nullptr;
                const mosaic_status cst = loader.nvrtc_api()->program_compile(
                    &nspec, &cinfo, &counters, err_buf, sizeof(err_buf), &nh);
                if (cst != MOSAIC_OK || nh == nullptr) {
                    const std::string cerr = err_buf[0] ? err_buf : "NVRTC program_compile failed";
                    if (gstr == "on") {
                        st = cst == MOSAIC_OK ? MOSAIC_INTERNAL_ERROR : cst;
                        err_msg = cerr;
                    } else {
                        fallback_reason = cerr;
                    }
                } else {
                    compile_ns = cinfo.nvrtc_compile_ns;
                    cache_hit = cinfo.cache_hit;
                    traj_out.assign(n_out * dim, 0.0);
                    mosaic_nvrtc_traj_config gcfg{};
                    gcfg.method_id = use_tsit5 ? MOSAIC_NVRTC_METHOD_TSIT5 : MOSAIC_NVRTC_METHOD_DOPRI5;
                    gcfg.controller_kind = MOSAIC_NVRTC_CTRL_PREDICTIVE_CAPPED;
                    gcfg.n_outputs = n_out;
                    gcfg.rtol = rtol;
                    gcfg.atol = atol;
                    gcfg.initial_step = initial_step;
                    gcfg.min_step = 1.0e-15;
                    gcfg.max_step = std::min(max_step, 1.0e30);
                    gcfg.safety = 0.9;
                    gcfg.min_factor = 0.2;
                    gcfg.max_factor = 5.0;
                    gcfg.reject_max_factor = 0.5;
                    gcfg.max_attempts = static_cast<std::uint64_t>(max_steps);
                    gcfg.flags = MOSAIC_NVRTC_FLAG_NONE;
                    mosaic_nvrtc_traj_stats gst{};
                    const mosaic_status tst = loader.nvrtc_api()->trajectory_host(
                        nh, &gcfg, y0_vec.data(), dim,
                        params_vec.empty() ? nullptr : params_vec.data(), params_vec.size(),
                        t_sched.data(), traj_out.data(), &gst, &counters);
                    loader.nvrtc_api()->program_destroy(nh, &counters);
                    if (tst == MOSAIC_OK) {
                        st = MOSAIC_OK;
                        success = true;
                        gpu_used = true;
                    } else if (gstr == "on") {
                        st = tst;
                        err_msg = "NVRTC trajectory_host failed";
                    } else {
                        fallback_reason = "nvrtc_trajectory_fallback_cpu";
                        traj_out.clear();
                    }
                }
            }
            loader.unload();
        }
        if (!gpu_used && err_msg.empty()) {
            traj_out.assign(n_out * dim, 0.0);
            mosaic_ode::ast::AstTrajectoryConfig ccfg{};
            ccfg.method = use_tsit5 ? mosaic_ode::ast::RkMethod::Tsit5
                                    : mosaic_ode::ast::RkMethod::Dopri5;
            ccfg.controller = mosaic_ode::ast::StepController::PredictiveCapped;
            ccfg.rtol = rtol;
            ccfg.atol = atol;
            ccfg.initial_step = initial_step;
            ccfg.max_step = std::min(max_step, 1.0e30);
            ccfg.max_attempts = static_cast<std::uint64_t>(max_steps);
            mosaic_ode::ast::AstTrajectoryStats cst{};
            st = mosaic_ode::ast::solve_trajectory_cpu(
                prog, ccfg, y0_vec.data(), dim,
                params_vec.empty() ? nullptr : params_vec.data(), params_vec.size(),
                spec.grid_nx, spec.grid_ny, t_sched.data(), n_out, traj_out.data(), cst);
            counters.accepted_steps += cst.accepted_steps;
            counters.rejected_steps += cst.rejected_steps;
            counters.rhs_evals += cst.rhs_evals;
            success = (st == MOSAIC_OK);
            if (!success) err_msg = "CPU AST trajectory failed";
        }
    } else if (mstr == "JFNK") {
        if (gstr == "on") {
            st = MOSAIC_UNSUPPORTED_CAPABILITY;
            err_msg = "rhs_expr method='JFNK' runs on CPU AST (use builtin case_id for GPU JFNK)";
        } else {
            if (gstr == "auto") fallback_reason = "jfnk_expr_cpu_ast";
            success = solve_ast_jfnk_cpu(
                prog, y0_vec.data(), dim,
                params_vec.empty() ? nullptr : params_vec.data(), params_vec.size(),
                spec.grid_nx, spec.grid_ny, t_sched, rtol, atol, initial_step, max_step,
                static_cast<std::uint64_t>(max_steps), dense_output != 0,
                traj_out, dense_t0, dense_t1, h_y0, h_f0, h_y1, h_f1,
                max_res_wrms, counters, st);
            if (!success) err_msg = "CPU AST JFNK solve failed";
        }
    } else {
        if (gstr == "on") {
            st = MOSAIC_UNSUPPORTED_CAPABILITY;
            err_msg = "rhs_expr dense_output or stiff RODAS5P/BDF runs on CPU AST";
        } else {
            if (gstr == "auto") fallback_reason = "dense_or_stiff_expr_cpu_ast";
            AstCallbackCtx actx{&prog, params_vec.empty() ? nullptr : params_vec.data(),
                                params_vec.size(), spec.grid_nx, spec.grid_ny, {}};
            mosaic_system_vtable_v2 sys{};
            sys.abi_version = MOSAIC_ODE_ABI_VERSION;
            sys.dimension = dim;
            sys.system_scope = MOSAIC_SYSTEM_ODE_IDENTITY_MASS;
            sys.is_autonomous = is_autonomous ? 1u : 0u;
            sys.rhs = ast_vtable_rhs;
            if (deriv_policy != MOSAIC_DERIV_FORBIDDEN) {
                sys.jvp = ast_vtable_jvp;
                if (dim <= 256u) sys.jacobian_dense = ast_vtable_jac_dense;
            }
            mosaic_ode::PolyAutoConfig pcfg{};
            pcfg.adaptive.rtol = rtol;
            pcfg.adaptive.atol = atol;
            pcfg.adaptive.initial_step = initial_step;
            pcfg.adaptive.max_step = max_step;
            pcfg.adaptive.max_attempts = static_cast<std::uint64_t>(max_steps);
            if (mstr == "RODAS5P") {
                pcfg.regime_policy = mosaic_ode::SessionRegimePolicy::StiffRodas5p;
            } else if (mstr == "BDF") {
                pcfg.regime_policy = mosaic_ode::SessionRegimePolicy::StiffBdf;
            } else if (mstr == "AUTO") {
                pcfg.regime_policy = mosaic_ode::SessionRegimePolicy::Auto;
                pcfg.initial_explicit = mosaic_ode::ExplicitRkMethod::Tsit5;
            } else {
                pcfg.regime_policy = mosaic_ode::SessionRegimePolicy::NonstiffOnly;
                pcfg.initial_explicit = (mstr == "DOPRI5") ? mosaic_ode::ExplicitRkMethod::Dopri5
                                                           : mosaic_ode::ExplicitRkMethod::Tsit5;
            }
            const std::vector<mosaic_ode::EventSpec> no_ev;
            PolyRunOutput pout = run_poly_session_core(
                sys, &actx, deriv_policy, y0_vec.data(), dim, t_sched.front(), t_sched.back(),
                t_sched.data(), t_sched.size(), dense_output != 0, no_ev, pcfg, nullptr, nullptr);
            st = pout.status;
            success = pout.success;
            method_used = pout.method_used;
            method_switches = pout.method_switches;
            counters = pout.counters;
            traj_out = std::move(pout.y_out);
            dense_t0 = std::move(pout.dense_t0);
            dense_t1 = std::move(pout.dense_t1);
            dense_nodes = std::move(pout.dense_nodes);
            if (!success) err_msg = "CPU AST PolyAutoSession solve failed";
        }
    }
    } catch (const std::exception &e) {
        st = MOSAIC_INTERNAL_ERROR;
        success = false;
        err_msg = e.what();
    } catch (...) {
        st = MOSAIC_INTERNAL_ERROR;
        success = false;
        err_msg = "unknown C++ exception in solve_rhs_expr";
    }
    Py_END_ALLOW_THREADS

    const std::size_t rows =
        (success && dim > 0u && traj_out.size() == n_out * dim)
            ? n_out
            : ((dim > 0u && (traj_out.size() % dim) == 0u) ? (traj_out.size() / dim) : 0u);
    std::vector<double> t_ret = (rows == n_out)
                                    ? t_sched
                                    : std::vector<double>(
                                          t_sched.begin(),
                                          t_sched.begin() + std::min(rows, t_sched.size()));
    PyObject *t_obj = vec_to_npy_1d(t_ret);
    PyObject *y_obj = (rows == 0u)
                          ? vec_to_npy_2d(std::vector<double>{}, 0u, dim)
                          : vec_to_npy_2d(traj_out, rows, dim);
    PyObject *c_dict = full_counters_to_pydict(counters);
    PyObject *dt0_obj = Py_None, *dt1_obj = Py_None, *dn_obj = Py_None;
    PyObject *hy0_obj = Py_None, *hf0_obj = Py_None, *hy1_obj = Py_None, *hf1_obj = Py_None;
    Py_INCREF(Py_None); Py_INCREF(Py_None); Py_INCREF(Py_None);
    Py_INCREF(Py_None); Py_INCREF(Py_None); Py_INCREF(Py_None); Py_INCREF(Py_None);
    if (!dense_t0.empty()) {
        Py_DECREF(dt0_obj); Py_DECREF(dt1_obj);
        dt0_obj = vec_to_npy_1d(dense_t0);
        dt1_obj = vec_to_npy_1d(dense_t1);
        if (!dense_nodes.empty()) {
            Py_DECREF(dn_obj);
            dn_obj = vec_to_npy_3d(dense_nodes, dense_t0.size(), 6u, dim);
        } else if (!h_y0.empty()) {
            Py_DECREF(hy0_obj); Py_DECREF(hf0_obj); Py_DECREF(hy1_obj); Py_DECREF(hf1_obj);
            hy0_obj = vec_to_npy_2d(h_y0, dense_t0.size(), dim);
            hf0_obj = vec_to_npy_2d(h_f0, dense_t0.size(), dim);
            hy1_obj = vec_to_npy_2d(h_y1, dense_t0.size(), dim);
            hf1_obj = vec_to_npy_2d(h_f1, dense_t0.size(), dim);
        }
    }
    if (!t_obj || !y_obj || !c_dict || !dt0_obj || !dt1_obj || !dn_obj ||
        !hy0_obj || !hf0_obj || !hy1_obj || !hf1_obj) {
        Py_XDECREF(t_obj); Py_XDECREF(y_obj); Py_XDECREF(c_dict);
        Py_XDECREF(dt0_obj); Py_XDECREF(dt1_obj); Py_XDECREF(dn_obj);
        Py_XDECREF(hy0_obj); Py_XDECREF(hf0_obj); Py_XDECREF(hy1_obj); Py_XDECREF(hf1_obj);
        return nullptr;
    }
    return Py_BuildValue(
        "{s:O,s:i,s:s,s:s,s:O,s:O,s:K,s:i,s:s,s:K,s:d,s:N,s:N,s:N,s:N,s:N,s:N,s:N,s:N,s:N,s:N}",
        "success", success ? Py_True : Py_False,
        "status", static_cast<int>(st),
        "error_message", err_msg.c_str(),
        "fallback_reason", fallback_reason.c_str(),
        "gpu_used", gpu_used ? Py_True : Py_False,
        "gil_released", Py_True,
        "nvrtc_compile_ns", static_cast<unsigned long long>(compile_ns),
        "cache_hit", cache_hit,
        "method_used", method_used.c_str(),
        "method_switches", static_cast<unsigned long long>(method_switches),
        "max_residual_wrms", max_res_wrms,
        "t", t_obj,
        "y", y_obj,
        "dense_t0", dt0_obj,
        "dense_t1", dt1_obj,
        "dense_nodes", dn_obj,
        "hermite_y0", hy0_obj,
        "hermite_f0", hf0_obj,
        "hermite_y1", hy1_obj,
        "hermite_f1", hf1_obj,
        "counters", c_dict);
}

PyMethodDef methods[] = {
    {"wrms_scores", py_wrms_scores, METH_VARARGS,
     "Compute one weighted RMS residual score per candidate."},
    {"poly_bdf1_scores", py_poly_bdf1_scores, METH_VARARGS,
     "Score scalar polynomial BDF1 candidates using the original residual."},
    {"vector_bdf1_scores_from_rhs", py_vector_bdf1_scores_from_rhs, METH_VARARGS,
     "Score vector BDF1 candidates from precomputed RHS values."},
    {"radius_components", py_radius_components, METH_VARARGS,
     "Return connected-component labels for a radius graph."},
    {"moving_wrms_guard", py_moving_wrms_guard, METH_VARARGS,
     "Evaluate FRG moving WRMS scale guard B_guard in FP64."},
    {"query_capabilities_v2",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_query_capabilities_v2)),
     METH_VARARGS | METH_KEYWORDS,
     "Run zero-callback polyalgorithmic capability and permission query (C ABI v2)."},
    {"estimate_cpu_work_ir",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_estimate_cpu_work_ir)),
     METH_VARARGS | METH_KEYWORDS,
     "Evaluate fixed-point (2^16) WorkModelCpu Ir cost estimate from WorkCounters."},
    {"solve_cpu_backbone",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_solve_cpu_backbone)),
     METH_VARARGS | METH_KEYWORDS,
     "Parity/test facade invoking C++20 CPU polyalgorithmic backbone (DOPRI5/TSIT5/RODAS5P/BDF)."},
    {"companion_status",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_companion_status)),
     METH_VARARGS | METH_KEYWORDS,
     "Probe FastCuda companion library availability and ABI extension flags."},
    {"solve_ivp_mosaic",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_solve_ivp_mosaic)),
     METH_VARARGS | METH_KEYWORDS,
     "Unified native multi-module ODE solver facade (releases GIL for pure native solves)."},
    {"solve_poly_session",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_solve_poly_session)),
     METH_VARARGS | METH_KEYWORDS,
     "Run PolyAutoSession with dense output, events, jac/jac_banded/jvp, and strict FUNCTION_ONLY."},
    {"solve_lawson",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_solve_lawson)),
     METH_VARARGS | METH_KEYWORDS,
     "Run exact damped-rotation Lawson carrier integrator (releases GIL when residual_rhs is None)."},
    {"validate_rhs_expr",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_validate_rhs_expr)),
     METH_VARARGS | METH_KEYWORDS,
     "Strictly parse and validate rhs_expr AST fail-closed before any NVRTC compilation."},
    {"solve_rhs_expr",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_solve_rhs_expr)),
     METH_VARARGS | METH_KEYWORDS,
     "Solve AST-validated rhs_expr on CPU AST or lazy NVRTC GPU with GIL released."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "Native WeaveODE numerical primitives.",
    -1,
    methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__native(void) {
    import_array();
    return PyModule_Create(&module);
}
