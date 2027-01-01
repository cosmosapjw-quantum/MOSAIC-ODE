"""Unit, analytic, negative, and invariant tests for P04 external comparison."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks import run_recovery_external as rre
from benchmarks.qualification import CELLS

ROOT = Path(__file__).resolve().parents[1]
EXT_PATH = ROOT / "research/production_recovery_20270101/P04/EXTERNAL.json"
DEFAULT_CVODE = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P04/cvode_shared_driver")
S08_CVODE = Path("/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s08/cvode_shared_driver")


def _cvode_bin() -> Path | None:
    if DEFAULT_CVODE.is_file():
        return DEFAULT_CVODE
    if S08_CVODE.is_file():
        return S08_CVODE
    return None


@pytest.mark.parametrize("comp", ["scipy_radau", "scipy_dop853"])
def test_analytic_exponential_scipy_adapters(comp: str) -> None:
    sec, traj, meta = rre.run_scipy_adapter(comp, "analytic_exp", 1, 1e-10, 1e-12, timeout_s=30.0)
    assert sec > 0.0 and meta["returncode"] == 0
    assert traj.shape == (101, 1)
    t = np.linspace(0.0, 1.0, 101)[:, None]
    err = float(np.max(np.abs(traj - np.exp(-t))))
    assert err < 1e-8


def test_analytic_exponential_cvode_library_smoke(tmp_path: Path) -> None:
    src = tmp_path / "cvode_exp_test.c"
    exe = tmp_path / "cvode_exp_test"
    src.write_text(
        """
#include <math.h>
#include <stdio.h>
#include <cvode/cvode.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>
#if SUNDIALS_VERSION_MAJOR >= 7
typedef sunrealtype test_real;
#define TEST_COMM SUN_COMM_NULL
#else
typedef realtype test_real;
#define TEST_COMM NULL
#endif
static int rhs(test_real t, N_Vector y, N_Vector ydot, void *ud) {
    (void)t; (void)ud;
    NV_Ith_S(ydot, 0) = -NV_Ith_S(y, 0);
    return 0;
}
int main(void) {
    SUNContext ctx = NULL;
    if (SUNContext_Create(TEST_COMM, &ctx) != 0) return 1;
    N_Vector y = N_VNew_Serial(1, ctx);
    NV_Ith_S(y, 0) = 1.0;
    void *mem = CVodeCreate(CV_BDF, ctx);
    if (!mem) return 2;
    if (CVodeInit(mem, rhs, 0.0, y) != CV_SUCCESS) return 3;
    if (CVodeSStolerances(mem, 1e-10, 1e-12) != CV_SUCCESS) return 4;
    SUNMatrix A = SUNDenseMatrix(1, 1, ctx);
    SUNLinearSolver LS = SUNLinSol_Dense(y, A, ctx);
    if (!A || !LS || CVodeSetLinearSolver(mem, LS, A) != CV_SUCCESS) return 5;
    test_real tret = 0.0;
    if (CVode(mem, 1.0, y, &tret, CV_NORMAL) < 0) return 6;
    double err = fabs(NV_Ith_S(y, 0) - exp(-1.0));
    CVodeFree(&mem); SUNLinSolFree(LS); SUNMatDestroy(A); N_VDestroy(y); SUNContext_Free(&ctx);
    printf("%.17g\\n", err);
    return (err < 1e-8) ? 0 : 7;
}
""",
        encoding="utf-8",
    )
    # SUNDIALS 7 splits context management into the core library.
    libdirs = [Path(d) for d in os.environ.get("LIBRARY_PATH", "").split(os.pathsep) if d]
    core = any(
        any((d / lib).is_file() for d in libdirs)
        or subprocess.check_output(["gcc", "-print-file-name=" + lib], text=True).strip() != lib
        for lib in ("libsundials_core.a", "libsundials_core.so")
    )
    cp = subprocess.run(
        [
            shutil.which("mpicc") or "gcc", "-O2", str(src), "-o", str(exe),
            "-lsundials_cvode", "-lsundials_nvecserial",
            "-lsundials_sunmatrixdense", "-lsundials_sunlinsoldense",
            *(["-lsundials_core"] if core else []), "-lm",
        ],
        capture_output=True, text=True, check=False,
    )
    assert cp.returncode == 0, cp.stderr
    rp = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15, check=False)
    assert rp.returncode == 0, f"stdout={rp.stdout} stderr={rp.stderr}"
    assert float(rp.stdout.strip()) < 1e-8


@pytest.mark.parametrize("bad_args", [["--case", "99"], ["--case", "-1"], ["--case", "0", "--rtol", "nan"], ["--case", "0", "--rtol", "-1"], ["--bogus"]])
def test_cvode_driver_rejects_invalid_args(bad_args: list[str]) -> None:
    cvode = _cvode_bin()
    if cvode is None:
        pytest.skip("cvode_shared_driver not yet compiled")
    with pytest.raises(rre.AdapterExecutionError) as exc_info:
        rre._run_subprocess_with_checkpoint(
            [str(cvode), *bad_args],
            env=rre._single_thread_env(),
            timeout_s=10.0,
            label="cvode_bad_args",
        )
    assert exc_info.value.returncode != 0


def test_negative_bad_return_code_and_abnormal_exit() -> None:
    with pytest.raises(rre.AdapterExecutionError) as exc_info:
        rre._run_subprocess_with_checkpoint(
            [sys.executable, "-B", "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(7)"],
            env=rre._single_thread_env(),
            timeout_s=10.0,
            label="bad_rc",
        )
    assert exc_info.value.returncode == 7
    assert "boom" in exc_info.value.stderr_tail

    with pytest.raises(rre.AdapterExecutionError) as sig_exc:
        rre._run_subprocess_with_checkpoint(
            [sys.executable, "-B", "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"],
            env=rre._single_thread_env(),
            timeout_s=10.0,
            label="sigkill",
        )
    assert sig_exc.value.returncode is not None and sig_exc.value.returncode < 0


def test_negative_truncated_wrong_len_nan_and_bad_json() -> None:
    with pytest.raises(rre.AdapterExecutionError, match="truncated"):
        rre._validate_trajectory_bytes(b"\x00" * 16, 101, 4, "short")

    with pytest.raises(rre.AdapterExecutionError, match="truncated"):
        rre._validate_trajectory_bytes(np.zeros((100, 4), dtype=np.float64).tobytes(), 101, 4, "wrong_rows")

    bad = np.zeros((101, 4), dtype=np.float64)
    bad[5, 2] = np.nan
    with pytest.raises(rre.AdapterExecutionError, match="non-finite"):
        rre._validate_trajectory_bytes(bad.tobytes(), 101, 4, "nan")

    bad_inf = np.zeros((101, 4), dtype=np.float64)
    bad_inf[100, 0] = np.inf
    with pytest.raises(rre.AdapterExecutionError, match="non-finite"):
        rre._validate_trajectory_bytes(bad_inf.tobytes(), 101, 4, "inf")

    with pytest.raises(rre.AdapterExecutionError, match="malformed JSON"):
        rre._parse_last_json_line("{not-json", "bad_json", 0, 10, 0.1)

    with pytest.raises(rre.AdapterExecutionError, match="success=false"):
        rre._parse_last_json_line('{"success": false, "error": "solver_failed"}', "fail_flag", 0, 10, 0.1)


def test_timeout_preserves_checkpoint(tmp_path: Path) -> None:
    ckpt = tmp_path / "slow_ckpt.json"
    slow_code = (
        "import json, os, signal, sys, time\n"
        "from pathlib import Path\n"
        "p = Path(sys.argv[1])\n"
        "def h(_s, _f):\n"
        "    t = p.with_suffix('.tmp')\n"
        "    t.write_text(json.dumps({'last_valid_t': 1.25, 'max_rhs_t': 1.3, 'last_rhs_evals': 42, 'last_steps': None, 'elapsed_s': 0.5}))\n"
        "    os.replace(t, p)\n"
        "    sys.exit(143)\n"
        "signal.signal(signal.SIGTERM, h)\n"
        "time.sleep(10)\n"
    )
    with pytest.raises(rre.AdapterTimeoutError) as exc_info:
        rre._run_subprocess_with_checkpoint(
            [sys.executable, "-B", "-c", slow_code, str(ckpt)],
            env=rre._single_thread_env(),
            timeout_s=0.6,
            checkpoint_path=ckpt,
            label="slow_arm",
        )
    cp = exc_info.value.to_checkpoint()
    assert math.isclose(cp["last_valid_t"], 1.25)
    assert cp["last_rhs_evals"] == 42
    assert cp["elapsed_s"] >= 0.5
    assert cp["returncode"] == 143


def _make_pair(block: int, strict: bool = True, tm: float = 0.02, tc: float = 0.1) -> dict:
    return {
        "block": block,
        "order": "AB" if block % 2 == 0 else "BA",
        "mosaic_s": tm,
        "comp_s": tc,
        "strict_matched": strict,
        "load1": 1.0,
    }


def test_speedup_refuses_unmatched_and_incomplete_pairs() -> None:
    full = [_make_pair(b) for b in range(15)]
    assert rre.compute_speedup_summary("unmatched", full) is None
    assert rre.compute_speedup_summary("unavailable", full) is None
    assert rre.compute_speedup_summary("timeout", full) is None
    assert rre.compute_speedup_summary("failed", full) is None
    assert rre.compute_speedup_summary("matched", full[:14]) is None
    assert rre.compute_speedup_summary("matched", None) is None
    bad_pair = [_make_pair(b, strict=(b != 7)) for b in range(15)]
    assert rre.compute_speedup_summary("matched", bad_pair) is None
    ok = rre.compute_speedup_summary("matched", full)
    assert ok is not None and ok["pairs"] == 15
    assert math.isclose(ok["speed_ratio_comp_over_mosaic"], 5.0, rel_tol=1e-12)
    assert ok["ci95_low"] <= ok["speed_ratio_comp_over_mosaic"] <= ok["ci95_high"]


def test_refuses_frozen_directories(tmp_path: Path) -> None:
    for bad in (
        ROOT / "research/mosaic_v10q_qualification/N08/FORBIDDEN.json",
        ROOT / "research/mosaic_shared_20261230/S08/FORBIDDEN.json",
    ):
        p = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.run_recovery_external", "--out-dir", str(tmp_path), "--summary", str(bad)],
            capture_output=True, text=True, cwd=ROOT, check=False,
        )
        assert p.returncode != 0
        assert not bad.exists()


def test_p04_external_json_invariants_when_present() -> None:
    if not EXT_PATH.is_file():
        pytest.skip("P04 EXTERNAL.json not yet generated")
    d = json.loads(EXT_PATH.read_text(encoding="utf-8"))
    assert d["plan_id"] == "MOSAIC-RECOVERY-20270101"
    assert d["id"] == "P04"
    assert d["status"] in ("achieved", "qualified_limited")
    assert d["feeds_policy_learning"] is False
    assert d["gpu_superiority_claim_allowed"] is False
    assert d["step_fingerprint_included_in_mosaic_time"] is True
    assert d["mosaic_cpu_binary_sha256"] == rre.EXPECTED_BINARY_SHA256
    assert d["cvode_rhs_parity"]["passed"] is True
    assert d["cvode_rhs_parity"]["metric"] == "operator_scaled_backward_error"
    assert len(d["cvode_rhs_parity"]["cases"]) == 4
    assert all(c["max_backward_error"] <= 1e-13 and c["passed"] is True for c in d["cvode_rhs_parity"]["cases"])
    assert d["p03_bit_identity_check"]["all_stdout_bin_sha256_match"] is True
    assert d["p03_bit_identity_check"]["all_step_fingerprint_match"] is True
    assert d["total_cells"] == 72 and len(d["cells"]) == 72
    expected_keys = {f"{comp}:{m}:{dim}:{tau:.0e}" for comp in rre.COMPARATORS for m, dim, tau in CELLS}
    assert {c["key"] for c in d["cells"]} == expected_keys
    actual_counts = {k: sum(1 for c in d["cells"] if c["status"] == k) for k in rre.STATUS_BUCKETS}
    assert d["counts"] == actual_counts and sum(actual_counts.values()) == 72
    non_matched = sum(actual_counts[k] for k in ("unmatched", "unavailable", "timeout", "failed"))
    if non_matched > 0:
        assert d["broad_superiority_claim_prohibited"] is True
    # Adapter status vs installation status must be explicitly separated for all 6 comparators.
    assert set(d["comparators"].keys()) == set(rre.COMPARATORS)
    for comp, meta in d["comparators"].items():
        for field in ("adapter_implemented", "dependency_installed", "source_present_locally", "available", "diagnosis_category", "license"):
            assert field in meta, f"{comp} missing {field}"
        assert isinstance(meta["adapter_implemented"], bool)
        assert isinstance(meta["dependency_installed"], bool)
    raw_path = Path(d["raw_log_path"])
    # The producer writes the whole document, then adds its path and digest.
    # Recreate that exact byte stream on any host. Check the HDD when present.
    original = {k: v for k, v in d.items() if k not in ("raw_log_path", "raw_log_sha256")}
    encoded = (json.dumps(original, indent=2, allow_nan=False) + "\n").encode()
    assert hashlib.sha256(encoded).hexdigest() == d["raw_log_sha256"]
    if raw_path.exists():
        assert raw_path.read_bytes() == encoded
    fixture = ROOT / "tests/fixtures/recovery/external_logs.json"
    logs = json.loads(fixture.read_text(encoding="utf-8"))
    assert len(logs) == 72 and set(logs) == {c["key"] for c in d["cells"]}
    for c in d["cells"]:
        saved = logs[c["key"]].encode("utf-8")
        assert hashlib.sha256(saved).hexdigest() == c["raw_log_sha256"]
        if raw_path.exists() or Path(c["raw_log_path"]).exists():
            assert Path(c["raw_log_path"]).read_bytes() == saved
        if c["status"] == "matched":
            pt = c["paired_timing"]
            assert c["speed_ratio"] is not None and pt["pairs"] == 15
            assert len(pt["log_ratios"]) == 15 and len(pt["pair_records"]) == 15
            assert all(pr["strict_matched"] is True for pr in pt["pair_records"])
            assert all(len(pr["mosaic_step_fingerprint"]) == 64 for pr in pt["pair_records"])
            assert pt["ci95_low"] <= c["speed_ratio"] <= pt["ci95_high"]
            assert "mosaic_derivative_permission" in c and "comparator_derivative_permission" in c
        else:
            assert c["speed_ratio"] is None and c["paired_timing"] is None
            if c["status"] == "timeout":
                ckpt = c["timeout_checkpoint"]
                for k in ("last_valid_t", "last_rhs_evals", "elapsed_s", "returncode"):
                    assert k in ckpt
