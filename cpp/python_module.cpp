#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include "mosaic_ode/c_api.h"
#include "mosaic_ode/integrated_driver.hpp"
#include "mosaic_ode/poly_backbone.hpp"
#include "mosaic_ode/work_model.hpp"
#include "weaveode/c_api.h"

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
    unsigned long long dimension = 0;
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
    unsigned long long max_dense_dimension = 64;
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
            args, kwargs, "K|iiipppppppppppKppppppppp:query_capabilities_v2", kwlist,
            &dimension, &system_scope, &regime, &derivative_policy, &is_autonomous, &has_rhs,
            &has_jacobian_dense, &has_jacobian_banded, &has_jvp, &has_time_derivative,
            &has_banded_structure, &has_sparse_pattern, &has_separable_fft,
            &has_damped_rotation_carrier, &has_events, &max_dense_dimension, &allow_matrix_free,
            &replay_safe_callbacks, &allow_gpu_cowork, &request_dense_output, &has_vector_atol,
            &allow_window_escalation, &allow_homotopy_escalation,
            &allow_experimental_mass_matrix, &allow_research_dae)) {
        return nullptr;
    }

    mosaic_system_vtable_v2 sys{};
    sys.abi_version = MOSAIC_ODE_ABI_VERSION;
    sys.dimension = static_cast<std::size_t>(dimension);
    sys.system_scope = static_cast<mosaic_system_scope>(system_scope);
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

    mosaic_solver_options_v2 opts{};
    mosaic_default_solver_options_v2(&opts);
    opts.regime = static_cast<mosaic_problem_regime>(regime);
    opts.derivative_policy = static_cast<mosaic_derivative_policy>(derivative_policy);
    opts.max_dense_dimension = static_cast<std::size_t>(max_dense_dimension);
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
    (void)mosaic_query_capabilities_v2(&sys, &opts, &cap);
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
    PyObject *dt_fn{nullptr};
    bool had_py_error{false};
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
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(out, PyArray_DATA(arr), dim * sizeof(double));
    Py_DECREF(arr_obj);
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
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(jac_out, PyArray_DATA(arr), dim * dim * sizeof(double));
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
        return MOSAIC_CALLBACK_FAILURE;
    }
    std::memcpy(out, PyArray_DATA(arr), dim * sizeof(double));
    Py_DECREF(arr_obj);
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
        nullptr,
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "|isdddOOKKzspOO:solve_ivp_mosaic", kwlist,
            &case_id, &flags_str, &rtol, &atol, &tau, &y0_obj, &t_span_obj,
            &n_outputs, &max_attempts, &lib_path, &policy_str, &use_cold_gate,
            &rhs_obj, &jac_obj)) {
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
        y0_ptr = static_cast<const double *>(PyArray_DATA(y0_arr));
        y0_len = static_cast<std::size_t>(PyArray_DIM(y0_arr, 0));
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
    cfg.derivative_policy = deriv_policy;
    cfg.explicit_companion_path = lib_path;

    mosaic_ode::MosaicSolveResult res{};
    Py_BEGIN_ALLOW_THREADS
    res = mosaic_ode::solve_ivp_mosaic(cfg, y0_ptr, y0_len);
    Py_END_ALLOW_THREADS

    Py_XDECREF(y0_arr_obj);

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
        "{s:O,s:i,s:s,s:s,s:s,s:s,s:s,s:d,s:O,s:O,s:O,s:K,s:N,s:N,s:N,s:N,s:N}",
        "success", res.success ? Py_True : Py_False,
        "status", static_cast<int>(res.status),
        "error_message", res.error_message.c_str(),
        "flags", res.flags_requested.c_str(),
        "canonical_flags", res.canonical_flags.c_str(),
        "model", res.model_name.c_str(),
        "route", res.route.c_str(),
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
