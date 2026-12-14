#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include "mosaic_ode/c_api.h"
#include "weaveode/c_api.h"

#include <cstddef>
#include <cstdint>
#include <string>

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
