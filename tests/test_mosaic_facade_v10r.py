"""M10R-N05 Python facade tests for `companion_status` and `solve_ivp_mosaic`."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

import mosaic_ode
from benchmarks.qualification import errors

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "build-verify/references"
CUDA_LIB = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"


def test_companion_status_probe():
    assert hasattr(mosaic_ode, "companion_status")
    assert hasattr(mosaic_ode, "solve_ivp_mosaic")
    st_bad = mosaic_ode.companion_status(lib_path="/nonexistent/libmosaic_missing.so")
    assert st_bad["loaded"] is False
    assert st_bad["tier"] == "CpuOnly"
    if CUDA_LIB.is_file():
        st_ok = mosaic_ode.companion_status(lib_path=str(CUDA_LIB))
        assert st_ok["loaded"] is True
        assert st_ok["tier"] == "FastCuda"
        assert st_ok["has_core_api"] is True
        assert st_ok["has_pde_api"] is True
        assert st_ok["has_vector_api"] is True
        assert st_ok["core_abi_version"] == 1
        assert st_ok["pde_abi_version"] == 1
        assert st_ok["vector_abi_version"] == 1


@pytest.mark.parametrize("bad_flags", ["", "W", "BB", "BZ", "b", "BETE", "XYZ"])
def test_solve_ivp_mosaic_rejects_invalid_flags(bad_flags: str):
    with pytest.raises(ValueError):
        mosaic_ode.solve_ivp_mosaic(case_id=0, flags=bad_flags)


def test_solve_ivp_mosaic_brusselator_cpu_and_gpu():
    res_b = mosaic_ode.solve_ivp_mosaic(case_id=0, flags="B", rtol=1e-4, atol=1e-6, tau=1e-4)
    assert res_b["success"] is True
    assert res_b["gpu_used"] is False
    assert res_b["companion_loaded"] is False
    assert res_b["gil_released"] is True
    assert res_b["false_acceptances"] == 0
    assert res_b["y"].shape == (101, 512)
    radau = np.load(REF_DIR / "0-Radau.npy", allow_pickle=False)
    l2, wrms = errors(res_b["y"], radau)
    assert l2 <= 1e-4 and wrms <= 1e-4

    if CUDA_LIB.is_file():
        res_full = mosaic_ode.solve_ivp_mosaic(
            case_id=0,
            flags="BAGETHMW",
            rtol=1e-4,
            atol=1e-6,
            tau=1e-4,
            lib_path=str(CUDA_LIB),
        )
        assert res_full["success"] is True
        assert res_full["gpu_used"] is True
        assert res_full["companion_loaded"] is True
        assert res_full["gil_released"] is True
        assert res_full["false_acceptances"] == 0
        assert res_full["y"].shape == (101, 512)
        l2_g, wrms_g = errors(res_full["y"], radau)
        assert l2_g <= 1e-4 and wrms_g <= 1e-4
        assert res_full["module_stats"]["pcr_steps"] > 0
        assert res_full["module_stats"]["window_calls"] > 0
        assert res_full["module_stats"]["eess_calls"] > 0
        assert res_full["module_stats"]["topo_pruned_candidates"] > 0
        assert res_full["module_stats"]["homotopy_calls"] > 0
        assert res_full["module_stats"]["adapter_calls"] > 0
        assert res_full["module_stats"]["graph_epoch_used"] == 1
        assert res_full["module_stats"]["graph_epoch_proxy_accepted"] > 0
        assert res_full["counters"]["accepted_steps"] == res_b["counters"]["accepted_steps"]
        assert res_full["counters"]["rejected_steps"] == res_b["counters"]["rejected_steps"]
        assert res_full["counters"]["jacobian_evals"] >= res_b["counters"]["jacobian_evals"]
        assert res_full["module_stats"]["probe_completed"] > 0


def test_solve_ivp_mosaic_permission_and_arg_validation():
    res_denied = mosaic_ode.solve_ivp_mosaic(
        case_id=0, flags="B", derivative_policy="forbidden"
    )
    assert res_denied["success"] is False
    assert res_denied["status"] == 5  # MOSAIC_PERMISSION_DENIED
    assert res_denied["counters"]["jacobian_evals"] == 0
    assert res_denied["counters"]["rhs_evals"] == 0

    with pytest.raises(ValueError):
        mosaic_ode.solve_ivp_mosaic(
            case_id=0,
            flags="B",
            derivative_policy="forbidden",
            jacobian=lambda t, y: np.eye(len(y)),
        )
    with pytest.raises(TypeError):
        mosaic_ode.solve_ivp_mosaic(case_id=0, flags="B", jacobian=123)
    with pytest.raises(ValueError):
        mosaic_ode.solve_ivp_mosaic(case_id=99, flags="B")


def test_solve_ivp_mosaic_gray_scott_and_allen_cahn_builtins():
    gs = mosaic_ode.solve_ivp_mosaic(case_id=2, flags="B", rtol=1e-4, atol=1e-6, tau=1e-4)
    assert gs["success"] is True
    assert gs["y"].shape == (101, 2048)
    assert gs["false_acceptances"] == 0
    gs_ref = np.load(REF_DIR / "2-Radau.npy", allow_pickle=False)
    l2_gs, wrms_gs = errors(gs["y"], gs_ref)
    assert l2_gs <= 1e-4 and wrms_gs <= 1e-4

    ac = mosaic_ode.solve_ivp_mosaic(case_id=3, flags="B", rtol=1e-4, atol=1e-6, tau=1e-4)
    assert ac["success"] is True
    assert ac["y"].shape == (101, 4096)
    assert ac["false_acceptances"] == 0
    ac_ref = np.load(REF_DIR / "3-Radau.npy", allow_pickle=False)
    l2_ac, wrms_ac = errors(ac["y"], ac_ref)
    assert l2_ac <= 1e-4 and wrms_ac <= 1e-4


def test_solve_ivp_mosaic_python_callback_mode_holds_gil():
    res = mosaic_ode.solve_ivp_mosaic(
        rhs=lambda t, y: -y,
        y0=np.array([1.0], dtype=np.float64),
        t_span=(0.0, 1.0),
        flags="B",
        rtol=1e-7,
        atol=1e-9,
        n_outputs=11,
    )
    assert res["success"] is True
    assert res["gil_released"] is False
    assert res["gpu_used"] is False
    assert res["false_acceptances"] == 0
    np.testing.assert_allclose(res["y"][-1, 0], np.exp(-1.0), rtol=1e-6, atol=1e-8)


def test_solve_ivp_mosaic_releases_gil_concurrently():
    errors_seen: list[Exception] = []
    heartbeat_ticks = 0
    done = threading.Event()

    def worker() -> None:
        try:
            r = mosaic_ode.solve_ivp_mosaic(case_id=1, flags="B", rtol=1e-4, atol=1e-6, tau=1e-4)
            assert r["success"] is True and r["gil_released"] is True
        except Exception as exc:  # pragma: no cover
            errors_seen.append(exc)
        finally:
            done.set()

    th = threading.Thread(target=worker)
    th.start()
    while not done.is_set():
        heartbeat_ticks += 1
        time.sleep(0.001)
    th.join(timeout=30.0)
    assert not th.is_alive()
    assert not errors_seen
    assert heartbeat_ticks >= 2
