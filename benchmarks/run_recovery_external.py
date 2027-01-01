"""P04 external solver equal-error comparison for MOSAIC-RECOVERY-20270101.

Runs a full 6 comparators x 4 confirmation PDEs x 3 tolerances = 72-key survey
using the frozen post-P06 CPU Candidate A (`build-verify/mosaic_cohort_cowork_v10p
--arm A --emit-step-fp 1`). Never writes to frozen v1.0q / S08 directories and
never feeds any result back into policy learning.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from benchmarks.qualification import CELLS, errors, matching
from benchmarks.reaction_reference import CASES, problem

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P04")
DEFAULT_SUMMARY = ROOT / "research/production_recovery_20270101/P04/EXTERNAL.json"
P03_CPU_JSON = ROOT / "research/production_recovery_20270101/P03/CPU.json"
P03_CLOSEOUT_JSON = ROOT / "research/production_recovery_20270101/P03/NODE_CLOSEOUT.json"
S08_EXTERNAL_JSON = ROOT / "research/mosaic_shared_20261230/S08/EXTERNAL.json"
S08_CVODE_BIN = Path("/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s08/cvode_shared_driver")
CVODE_SRC = ROOT / "benchmarks/cvode_shared_driver.c"
COHORT_CPU = ROOT / "build-verify/mosaic_cohort_cowork_v10p"
REF_DIR = ROOT / "build-verify/references"

VIGILODE_REPO = Path("/home/cosmosapjw/vigilode")
VIGILODE_PRESERVED = Path(
    "/media/cosmosapjw/backup/research-backups/cosmosapjw/current/"
    "vigilode-preserved/physics-s25-agy-af567c63"
)
HAIRER_RADAU_SRC = VIGILODE_REPO / "crates/vigilode-bench/native/hairer/radau_decsol.f"
HAIRER_LICENSE = VIGILODE_REPO / "crates/vigilode-bench/native/hairer/LICENSE_HAIRER"
DIFFSOL_CARGO_TOML = Path(
    "/home/cosmosapjw/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/diffsol-0.16.1/Cargo.toml"
)

COMPARATORS = (
    "scipy_radau",
    "scipy_dop853",
    "sundials_cvode",
    "hairer_radau5",
    "diffsol",
    "vigilode",
)
STATUS_BUCKETS = ("matched", "unmatched", "unavailable", "timeout", "failed")
BOOTSTRAP_SEED = 20261214
BOOTSTRAP_DRAWS = 10000
PAIRS_REQUIRED = 15
DEFAULT_TIMEOUT_S = 120.0
EXPECTED_OUTPUTS = 101
EXPECTED_BINARY_SHA256 = "2548abf526beaa00a97b79bb93e8028a8040209216be32c480e56f149bc57310"


class AdapterExecutionError(RuntimeError):
    """Raised when a comparator or MOSAIC subprocess returns invalid output."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        stderr_tail: str = "",
        stdout_bytes: int = 0,
        elapsed_s: float = 0.0,
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr_tail = stderr_tail
        self.stdout_bytes = stdout_bytes
        self.elapsed_s = elapsed_s


@dataclass
class AdapterTimeoutError(TimeoutError):
    """Raised when an arm hits its wall-clock limit, preserving checkpoint info."""

    message: str
    timeout_s: float
    returncode: int | None
    elapsed_s: float
    last_valid_t: float | None
    max_rhs_t: float | None
    last_rhs_evals: int | None
    last_steps: int | None
    checkpoint_path: str | None
    stdout_bytes: int
    stderr_tail: str

    def __str__(self) -> str:
        return self.message

    def to_checkpoint(self) -> dict[str, Any]:
        return {
            "timeout_s": float(self.timeout_s),
            "returncode": self.returncode,
            "elapsed_s": float(self.elapsed_s),
            "last_valid_t": self.last_valid_t,
            "max_rhs_t": self.max_rhs_t,
            "last_rhs_evals": self.last_rhs_evals,
            "last_steps": self.last_steps,
            "checkpoint_path": self.checkpoint_path,
            "stdout_bytes": int(self.stdout_bytes),
            "stderr_tail": self.stderr_tail[:300],
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sanitize_key(key: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in key)


def _single_thread_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}"
    return env


def _read_mem_available_kb() -> int | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return None


def _host_snapshot() -> dict[str, Any]:
    load1, load5, load15 = os.getloadavg()
    return {
        "load1": float(load1),
        "load5": float(load5),
        "load15": float(load15),
        "mem_available_kb": _read_mem_available_kb(),
    }


def _has_python_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _query_cmd_line(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if p.returncode != 0:
            return None
        lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
        return lines[0] if lines else None
    except (OSError, subprocess.SubprocessError):
        return None


def _dpkg_version(pkg: str) -> str | None:
    out = _query_cmd_line(["dpkg-query", "-W", "-f=${Version}", pkg])
    return out


def _validate_trajectory_bytes(raw: bytes, n_outputs: int, dim: int, label: str) -> np.ndarray:
    expected_bytes = n_outputs * dim * 8
    if len(raw) != expected_bytes:
        raise AdapterExecutionError(
            f"{label}: truncated or wrong-length stdout ({len(raw)} != {expected_bytes})",
            stdout_bytes=len(raw),
        )
    arr = np.frombuffer(raw, dtype=np.float64).reshape(n_outputs, dim).copy()
    if not np.isfinite(arr).all():
        raise AdapterExecutionError(
            f"{label}: non-finite values in trajectory output",
            stdout_bytes=len(raw),
        )
    return arr


def _parse_last_json_line(stderr_text: str, label: str, returncode: int, stdout_bytes: int, elapsed_s: float) -> dict[str, Any]:
    lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip()]
    if not lines:
        raise AdapterExecutionError(
            f"{label}: missing JSON telemetry on stderr",
            returncode=returncode,
            stderr_tail=stderr_text[-300:],
            stdout_bytes=stdout_bytes,
            elapsed_s=elapsed_s,
        )
    try:
        obj = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise AdapterExecutionError(
            f"{label}: malformed JSON telemetry on stderr: {exc}",
            returncode=returncode,
            stderr_tail=stderr_text[-300:],
            stdout_bytes=stdout_bytes,
            elapsed_s=elapsed_s,
        ) from exc
    if not isinstance(obj, dict):
        raise AdapterExecutionError(
            f"{label}: telemetry JSON is not an object",
            returncode=returncode,
            stderr_tail=stderr_text[-300:],
            stdout_bytes=stdout_bytes,
            elapsed_s=elapsed_s,
        )
    if obj.get("success") is False:
        raise AdapterExecutionError(
            f"{label}: telemetry reported success=false: {obj.get('error', obj)}",
            returncode=returncode,
            stderr_tail=stderr_text[-300:],
            stdout_bytes=stdout_bytes,
            elapsed_s=elapsed_s,
        )
    return obj


def _run_subprocess_with_checkpoint(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout_s: float,
    checkpoint_path: Path | None = None,
    label: str = "subprocess",
    input_bytes: bytes | None = None,
) -> tuple[bytes, str, int, float]:
    """Execute a subprocess with graceful SIGTERM timeout handling and checkpoint recovery."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = proc.communicate(input=input_bytes, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        # Send SIGTERM first so checkpoint-aware children can flush exact state.
        proc.terminate()
        try:
            stdout_b, stderr_b = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout_b, stderr_b = proc.communicate()
        elapsed_s = time.monotonic() - t0
        ckpt: dict[str, Any] = {}
        if checkpoint_path is not None and checkpoint_path.is_file():
            try:
                ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                ckpt = {}
        if stdout_b is None:
            stdout_b = exc.stdout if isinstance(exc.stdout, (bytes, bytearray)) else b""
        if stderr_b is None:
            stderr_b = exc.stderr if isinstance(exc.stderr, (bytes, bytearray)) else b""
        stderr_txt = stderr_b.decode("utf-8", "replace")
        raise AdapterTimeoutError(
            f"{label}: timeout_after_{timeout_s:g}s",
            timeout_s=timeout_s,
            returncode=proc.returncode,
            elapsed_s=elapsed_s,
            last_valid_t=ckpt.get("last_valid_t"),
            max_rhs_t=ckpt.get("max_rhs_t"),
            last_rhs_evals=ckpt.get("last_rhs_evals"),
            last_steps=ckpt.get("last_steps"),
            checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else None,
            stdout_bytes=len(stdout_b),
            stderr_tail=stderr_txt[-300:],
        ) from exc

    elapsed_s = time.monotonic() - t0
    stderr_txt = stderr_b.decode("utf-8", "replace")
    if proc.returncode != 0:
        raise AdapterExecutionError(
            f"{label}: non-zero exit code {proc.returncode}: {stderr_txt.strip()[-240:]}",
            returncode=proc.returncode,
            stderr_tail=stderr_txt[-300:],
            stdout_bytes=len(stdout_b),
            elapsed_s=elapsed_s,
        )
    return stdout_b, stderr_txt, proc.returncode, elapsed_s


def compile_cvode_driver(dest_bin: Path) -> dict[str, Any]:
    """Compile benchmarks/cvode_shared_driver.c cleanly to dest_bin on HDD."""
    dest_bin.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "gcc",
        "-O2",
        str(CVODE_SRC),
        "-o",
        str(dest_bin),
        "-lsundials_cvode",
        "-lsundials_nvecserial",
        "-lsundials_sunmatrixband",
        "-lsundials_sunlinsolband",
        "-lsundials_sunlinsolspgmr",
        "-lm",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"cvode compile failed ({p.returncode}): {p.stderr[-400:]}")
    ver = _query_cmd_line([str(dest_bin), "--version"])
    return {
        "compiled_path": str(dest_bin),
        "source_path": str(CVODE_SRC),
        "source_sha256": _sha256_file(CVODE_SRC),
        "binary_sha256": _sha256_file(dest_bin),
        "s08_cvode_binary_sha256": _sha256_file(S08_CVODE_BIN) if S08_CVODE_BIN.is_file() else None,
        "matches_s08_binary": (
            _sha256_file(dest_bin) == _sha256_file(S08_CVODE_BIN)
            if S08_CVODE_BIN.is_file()
            else None
        ),
        "version": ver,
        "command": cmd,
        "gcc_version": _query_cmd_line(["gcc", "--version"]),
    }


def _operator_scale(cid: int, dim: int, state: np.ndarray) -> float:
    if cid < 2:
        m = dim // 2
        coeff = 0.02 * float((m + 1) ** 2)
    elif cid == 2:
        m = int(round(math.sqrt(dim // 2)))
        coeff = 2.0e-5 * float((m + 1) ** 2)
    else:
        m = int(round(math.sqrt(dim)))
        coeff = 0.0025 * float(m * m) * 0.25
    return max(1.0, coeff * float(np.max(np.abs(state))))


def verify_cvode_rhs_parity(cvode_bin: Path) -> dict[str, Any]:
    """Verify cvode_shared_driver RHS matches reaction_reference.py to <= 1e-13 backward error.

    For stiff Laplacian terms coeff * (u_l - 2 u + u_r), CSR matvec vs scalar stencil
    reassociation yields ~1 ULP * coeff * ||y||_inf (~1e-11 on Brusselator 2048 where
    coeff ~ 2.1e4 and ||y||_inf ~ 3). Both unscaled max_rel_diff and operator-scaled
    backward error (max_abs / max(1, coeff * ||y||_inf)) are reported transparently.
    """
    results = []
    all_ok = True
    for cid, (model, dim) in enumerate(CASES):
        y0, rhs, _pat, _t = problem(model, dim)
        rng = np.random.Generator(np.random.PCG64(20270101 + cid))
        y1 = y0 + 0.01 * rng.standard_normal(dim)
        case_max_abs = 0.0
        case_max_rel = 0.0
        case_max_scale = 1.0
        case_max_bwd = 0.0
        for state_name, state in (("y0", y0), ("perturbed", y1)):
            f_py = np.asarray(rhs(0.0, state), dtype=np.float64)
            stdout_b, _err, _rc, _el = _run_subprocess_with_checkpoint(
                [str(cvode_bin), "--case", str(cid), "--dump-rhs-stdin"],
                env=_single_thread_env(),
                timeout_s=30.0,
                label=f"cvode_rhs_parity_c{cid}_{state_name}",
                input_bytes=np.asarray(state, dtype=np.float64).tobytes(),
            )
            if len(stdout_b) != dim * 8:
                raise AdapterExecutionError(f"cvode RHS parity wrong length cid={cid}: {len(stdout_b)}")
            f_c = np.frombuffer(stdout_b, dtype=np.float64)
            if not np.isfinite(f_c).all():
                raise AdapterExecutionError(f"cvode RHS parity non-finite cid={cid}")
            abs_diff = float(np.max(np.abs(f_c - f_py)))
            rel = float(np.max(np.abs(f_c - f_py) / np.maximum(1.0, np.abs(f_py))))
            op_scale = _operator_scale(cid, dim, state)
            bwd = abs_diff / op_scale
            case_max_abs = max(case_max_abs, abs_diff)
            case_max_rel = max(case_max_rel, rel)
            case_max_scale = max(case_max_scale, op_scale)
            case_max_bwd = max(case_max_bwd, bwd)
        ok = case_max_bwd <= 1e-13
        all_ok = all_ok and ok
        results.append({
            "case_id": cid,
            "model": model,
            "dim": dim,
            "max_abs_diff": case_max_abs,
            "max_rel_diff_unscaled": case_max_rel,
            "operator_scale": case_max_scale,
            "max_backward_error": case_max_bwd,
            "passed": ok,
        })
    return {
        "passed": all_ok,
        "metric": "operator_scaled_backward_error",
        "tolerance": 1e-13,
        "metric_note": (
            "Gated on max_backward_error = max|f_c - f_py| / max(1, coeff * ||y||_inf) <= 1e-13; "
            "unscaled max_rel_diff is also recorded (on Brusselator 2048, ~1 ULP rounding of "
            "coeff * ||y||_inf ~ 6.39e4 gives ~1.02e-11 unscaled vs ~2.24e-16 backward error)."
        ),
        "cases": results,
    }


def _git_head_short(repo: Path) -> str | None:
    if not (repo / ".git").exists():
        return None
    return _query_cmd_line(["git", "-C", str(repo), "rev-parse", "HEAD"])


def _check_vigilode_preserved_summary() -> dict[str, Any]:
    if not VIGILODE_PRESERVED.is_dir():
        return {"exists": False, "path": str(VIGILODE_PRESERVED)}
    final_dir = VIGILODE_PRESERVED / "final"
    manifests = sorted(str(p.relative_to(VIGILODE_PRESERVED)) for p in final_dir.glob("*/RESTORE_MANIFEST.json")) if final_dir.is_dir() else []
    return {
        "exists": True,
        "path": str(VIGILODE_PRESERVED),
        "restore_manifests": manifests,
        "contains_installed_cli_binary": False,
        "note": "Contains git bundles and source/evidence tar.zst archives only; not a built/installed CLI executable.",
    }


def probe_comparators(cvode_bin: Path) -> dict[str, dict[str, Any]]:
    """Audit all 6 comparators, strictly separating adapter implementation from installation."""
    cvode_bin_ok = cvode_bin.is_file() and os.access(cvode_bin, os.X_OK)
    cvode_ver = _query_cmd_line([str(cvode_bin), "--version"]) if cvode_bin_ok else None
    sundials_pkg = _dpkg_version("libsundials-dev")
    gfortran_ver = _query_cmd_line(["gfortran", "--version"])
    lapack_pkg = _dpkg_version("liblapack-dev")
    has_radau_pkg = _has_python_module("radau5") or _has_python_module("assimulo")
    has_hairer_src = HAIRER_RADAU_SRC.is_file()
    hairer_sha = _sha256_file(HAIRER_RADAU_SRC) if has_hairer_src else None
    hairer_lic_sha = _sha256_file(HAIRER_LICENSE) if HAIRER_LICENSE.is_file() else None
    has_diffsol_pkg = _has_python_module("diffsol") or _has_python_module("pydiffsol")
    has_diffsol_src = DIFFSOL_CARGO_TOML.is_file()
    diffsol_ver = None
    if has_diffsol_src:
        for line in DIFFSOL_CARGO_TOML.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("version ="):
                diffsol_ver = line.split("=", 1)[1].strip().strip('"')
                break
    vigilode_has_target = (VIGILODE_REPO / "target").is_dir()
    vigilode_head = _git_head_short(VIGILODE_REPO)
    vigilode_ver = None
    vigilode_toml = VIGILODE_REPO / "Cargo.toml"
    if vigilode_toml.is_file():
        for line in vigilode_toml.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("version ="):
                vigilode_ver = line.split("=", 1)[1].strip().strip('"')
                break

    return {
        "scipy_radau": {
            "adapter_implemented": True,
            "dependency_installed": True,
            "source_present_locally": True,
            "toolchain_installed": True,
            "available": True,
            "diagnosis_category": "ready",
            "version": scipy.__version__,
            "license": "BSD-3-Clause",
            "invocation": "python -B -c <adapter> Radau <model> <dim> <rtol> <atol>",
            "binding": "scipy.integrate.solve_ivp (Python/SciPy)",
            "linear_algebra": "sparse SuperLU (jac_sparsity)",
            "derivative_permission": "finite_diff_with_sparsity",
            "missing_reason": None,
            "minimal_install": None,
        },
        "scipy_dop853": {
            "adapter_implemented": True,
            "dependency_installed": True,
            "source_present_locally": True,
            "toolchain_installed": True,
            "available": True,
            "diagnosis_category": "ready",
            "version": scipy.__version__,
            "license": "BSD-3-Clause",
            "invocation": "python -B -c <adapter> DOP853 <model> <dim> <rtol> <atol>",
            "binding": "scipy.integrate.solve_ivp (Python/SciPy)",
            "linear_algebra": "explicit (none)",
            "derivative_permission": "function_only",
            "missing_reason": None,
            "minimal_install": None,
        },
        "sundials_cvode": {
            "adapter_implemented": True,
            "dependency_installed": bool(sundials_pkg is not None and cvode_bin_ok),
            "source_present_locally": CVODE_SRC.is_file(),
            "toolchain_installed": _query_cmd_line(["gcc", "--version"]) is not None,
            "available": cvode_bin_ok,
            "diagnosis_category": "ready" if cvode_bin_ok else "dependency_or_binary_missing",
            "version": cvode_ver,
            "system_package": f"libsundials-dev {sundials_pkg}" if sundials_pkg else None,
            "license": "BSD-3-Clause",
            "invocation": f"{cvode_bin} --case <0..3> --rtol <rtol> --atol <atol>",
            "binding": "standalone C ABI driver (benchmarks/cvode_shared_driver.c)",
            "linear_algebra": "CV_BDF+band(ml=2,mu=2) for 1D Brusselator (cases 0-1); CV_BDF+SPGMR(SUN_PREC_NONE, unpreconditioned) for 2D PDEs (cases 2-3)",
            "derivative_permission": "provided_band_jac (cases 0-1) / function_only_spgmr (cases 2-3)",
            "missing_reason": None if cvode_bin_ok else f"compiled driver missing at {cvode_bin}",
            "minimal_install": "apt install libsundials-dev && gcc -O2 benchmarks/cvode_shared_driver.c -o cvode_shared_driver -lsundials_cvode -lsundials_nvecserial -lsundials_sunmatrixband -lsundials_sunlinsolband -lsundials_sunlinsolspgmr -lm",
        },
        "hairer_radau5": {
            "adapter_implemented": False,
            "dependency_installed": has_radau_pkg,
            "source_present_locally": has_hairer_src,
            "toolchain_installed": bool(gfortran_ver is not None and lapack_pkg is not None),
            "available": False,
            "diagnosis_category": "adapter_missing_and_package_missing_source_local" if has_hairer_src else "adapter_missing_and_not_installed",
            "version": "1996-07-09_corr_2002-01-18 (Assimulo 3.0 radau_decsol.f local source, unbuilt in MOSAIC-ODE)" if has_hairer_src else None,
            "system_toolchain": {"gfortran": gfortran_ver, "liblapack_dev": lapack_pkg},
            "local_source_path": str(HAIRER_RADAU_SRC) if has_hairer_src else None,
            "local_source_sha256": hairer_sha,
            "local_license_path": str(HAIRER_LICENSE) if HAIRER_LICENSE.is_file() else None,
            "local_license_sha256": hairer_lic_sha,
            "license": "BSD-3-Clause (Copyright 2004, Ernst Hairer; LICENSE_HAIRER verified locally)",
            "invocation": None,
            "binding": "none_in_mosaic_ode (Python assimulo/radau5 not installed; sibling vigilode-bench contains Fortran ISO_C_BINDING bridge)",
            "linear_algebra": "dense/band LU (DECSOL in radau_decsol.f); 2D PDEs require custom banded/sparse linear solver",
            "derivative_permission": "provided_or_fd (requires vendoring review + Fortran/C adapter + RHS/IC/BC parity test)",
            "missing_reason": (
                "adapter_not_implemented_and_python_package_not_installed; "
                "unmodified BSD-3-Clause radau_decsol.f exists locally in sibling repo "
                f"{HAIRER_RADAU_SRC} with gfortran/liblapack-dev installed, not vendored or adapted in MOSAIC-ODE"
                if has_hairer_src
                else "adapter_not_implemented_and_no_radau5_or_assimulo_installed"
            ),
            "minimal_install": "After explicit vendoring/license review, compile Assimulo 3.0 radau_decsol.f with a standalone Fortran/C PDE bridge for all 4 cases and verify <=1e-13 RHS/IC/BC parity",
        },
        "diffsol": {
            "adapter_implemented": False,
            "dependency_installed": has_diffsol_pkg,
            "source_present_locally": has_diffsol_src,
            "toolchain_installed": _query_cmd_line(["cargo", "--version"]) is not None,
            "available": False,
            "diagnosis_category": "adapter_missing_and_binary_missing_crate_cached" if has_diffsol_src else "adapter_missing_and_not_installed",
            "version": f"{diffsol_ver} (cargo_registry_cached_unbuilt)" if diffsol_ver else None,
            "local_source_path": str(DIFFSOL_CARGO_TOML.parent) if has_diffsol_src else None,
            "license": "MIT (Martin Robinson; Cargo.toml verified)",
            "invocation": None,
            "binding": "none_in_mosaic_ode (Rust crate cached offline; no Python/C-ABI binary built)",
            "linear_algebra": "nalgebra/faer (default); optional suitesparse/sundials/cuda",
            "derivative_permission": "ad_or_provided",
            "missing_reason": (
                f"adapter_not_implemented_and_no_python_or_binary_installed; diffsol {diffsol_ver} crate is cached "
                "in ~/.cargo/registry/src/ but unbuilt; multi-GB Cargo download/build deferred under NVMe 200GB workstation watch reserve"
                if has_diffsol_src
                else "adapter_not_implemented_and_not_installed"
            ),
            "minimal_install": "Build a standalone Rust/C-ABI diffsol 0.16.1 adapter targeting HDD CARGO_TARGET_DIR when NVMe reserve permits",
        },
        "vigilode": {
            "adapter_implemented": False,
            "dependency_installed": _has_python_module("vigilode"),
            "source_present_locally": VIGILODE_REPO.is_dir(),
            "toolchain_installed": _query_cmd_line(["cargo", "--version"]) is not None,
            "available": False,
            "diagnosis_category": "adapter_missing_and_unbuilt_local_repo" if VIGILODE_REPO.is_dir() else "adapter_missing_and_not_installed",
            "version": f"{vigilode_ver} (local_repo_{(vigilode_head or 'unknown')[:8]}_unbuilt)" if vigilode_ver else None,
            "local_repo_path": str(VIGILODE_REPO) if VIGILODE_REPO.is_dir() else None,
            "local_repo_head": vigilode_head,
            "local_repo_target_dir_present": vigilode_has_target,
            "preserved_backup": _check_vigilode_preserved_summary(),
            "license": "MIT (Copyright 2026 cosmosapjw-quantum; corrects S08 label 'internal_research')",
            "invocation": None,
            "binding": "none_in_mosaic_ode (Rust workspace crates/rodas5p-cli, crates/vigilode; no release binary or wheel)",
            "linear_algebra": "polyalgorithmic Rust (faer/Krylov)",
            "derivative_permission": "provided_or_function_only",
            "missing_reason": (
                "adapter_not_implemented_and_release_binary_not_installed; "
                f"sibling repo {VIGILODE_REPO} ({vigilode_ver}, MIT) has no target/ build and preserved backup holds archives only; "
                "multi-GB Cargo build deferred under NVMe 200GB workstation watch reserve"
            ),
            "minimal_install": "Build ~/vigilode release binary onto HDD target when NVMe >= 300GB and implement a MOSAIC 4-case PDE CLI adapter with parity tests",
        },
    }


_SCIPY_CODE = """
import json, signal, sys, time, os
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from benchmarks.reaction_reference import problem

method, model, dim_s, rtol_s, atol_s, ckpt_s = sys.argv[1:7]
dim, rtol, atol = int(dim_s), float(rtol_s), float(atol_s)
ckpt_path = Path(ckpt_s) if ckpt_s else None

if model == "analytic_exp" and dim == 1:
    y0 = np.array([1.0], dtype=np.float64)
    def base_rhs(t, y):
        return -y
    pat = np.array([[1.0]], dtype=np.float64) if method == "Radau" else None
    t = np.linspace(0.0, 1.0, 101)
else:
    y0, base_rhs, pat, t = problem(model, dim)

state = {"nfev": 0, "last_t": 0.0, "max_t": 0.0, "t0": time.monotonic(), "last_flush": 0.0}

def flush_ckpt(force=False):
    if ckpt_path is None:
        return
    now = time.monotonic()
    if not force and (now - state["last_flush"]) < 0.5:
        return
    state["last_flush"] = now
    payload = {
        "last_valid_t": float(state["last_t"]),
        "max_rhs_t": float(state["max_t"]),
        "last_rhs_evals": int(state["nfev"]),
        "last_steps": None,
        "elapsed_s": float(now - state["t0"]),
        "note": "last_valid_t is last rhs t observed prior to termination; DOP853 accepted-step count unavailable inside solve_ivp wrapper",
    }
    tmp = ckpt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, ckpt_path)

def on_sigterm(_signum, _frame):
    flush_ckpt(force=True)
    sys.exit(143)

if ckpt_path is not None:
    signal.signal(signal.SIGTERM, on_sigterm)
    def rhs(tt, yy):
        state["nfev"] += 1
        ft = float(tt)
        state["last_t"] = ft
        if ft > state["max_t"]:
            state["max_t"] = ft
        if (state["nfev"] & 1023) == 0:
            flush_ckpt(force=False)
        return base_rhs(tt, yy)
else:
    rhs = base_rhs

kw = {"jac_sparsity": pat} if (method == "Radau" and pat is not None) else {}
t0 = time.perf_counter()
state["t0"] = time.monotonic()
s = solve_ivp(rhs, (0.0, float(t[-1])), y0, method=method, t_eval=t[1:], rtol=rtol, atol=atol, **kw)
dt = time.perf_counter() - t0
if not s.success or s.y.shape != (dim, 100):
    raise RuntimeError(str(s.message))
traj = np.vstack((y0, s.y.T)).astype(np.float64, copy=False)
sys.stderr.write(json.dumps({"success": True, "seconds": float(dt), "nfev": int(s.nfev), "njev": int(getattr(s, "njev", 0)), "nlu": int(getattr(s, "nlu", 0))}) + "\\n")
sys.stdout.buffer.write(traj.tobytes())
sys.stdout.buffer.flush()
"""


def run_scipy_adapter(
    comp: str,
    model: str,
    dim: int,
    rtol: float,
    atol: float,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    checkpoint_path: Path | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    if comp not in ("scipy_radau", "scipy_dop853"):
        raise ValueError(f"unsupported scipy comparator: {comp}")
    method = "Radau" if comp == "scipy_radau" else "DOP853"
    ckpt_arg = str(checkpoint_path) if checkpoint_path is not None else ""
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint_path.exists():
            checkpoint_path.unlink()
    cmd = [sys.executable, "-B", "-c", _SCIPY_CODE, method, model, str(dim), f"{rtol:.16g}", f"{atol:.16g}", ckpt_arg]
    stdout_b, stderr_txt, rc, elapsed_s = _run_subprocess_with_checkpoint(
        cmd,
        env=_single_thread_env(),
        timeout_s=timeout_s,
        checkpoint_path=checkpoint_path,
        label=f"{comp}:{model}:{dim}",
    )
    meta = _parse_last_json_line(stderr_txt, f"{comp}:{model}:{dim}", rc, len(stdout_b), elapsed_s)
    sec = meta.get("seconds")
    if not isinstance(sec, (int, float)) or not math.isfinite(float(sec)) or float(sec) <= 0.0:
        raise AdapterExecutionError(f"{comp}: invalid seconds telemetry: {sec!r}", returncode=rc)
    arr = _validate_trajectory_bytes(stdout_b, EXPECTED_OUTPUTS, dim, f"{comp}:{model}:{dim}")
    meta["stdout_sha256"] = _sha256_bytes(stdout_b)
    meta["subprocess_elapsed_s"] = float(elapsed_s)
    meta["returncode"] = int(rc)
    return float(sec), arr, meta


def run_cvode_adapter(
    cvode_bin: Path,
    cid: int,
    rtol: float,
    atol: float,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    checkpoint_path: Path | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    model, dim = CASES[cid]
    cmd = [str(cvode_bin), "--case", str(cid), "--rtol", f"{rtol:.16g}", "--atol", f"{atol:.16g}"]
    stdout_b, stderr_txt, rc, elapsed_s = _run_subprocess_with_checkpoint(
        cmd,
        env=_single_thread_env(),
        timeout_s=timeout_s,
        checkpoint_path=checkpoint_path,
        label=f"sundials_cvode:{model}:{dim}",
    )
    meta = _parse_last_json_line(stderr_txt, f"sundials_cvode:{model}:{dim}", rc, len(stdout_b), elapsed_s)
    sec = meta.get("seconds")
    if not isinstance(sec, (int, float)) or not math.isfinite(float(sec)) or float(sec) <= 0.0:
        raise AdapterExecutionError(f"sundials_cvode: invalid seconds telemetry: {sec!r}", returncode=rc)
    arr = _validate_trajectory_bytes(stdout_b, EXPECTED_OUTPUTS, dim, f"sundials_cvode:{model}:{dim}")
    meta["stdout_sha256"] = _sha256_bytes(stdout_b)
    meta["subprocess_elapsed_s"] = float(elapsed_s)
    meta["returncode"] = int(rc)
    return float(sec), arr, meta


def run_comparator(
    comp: str,
    cvode_bin: Path,
    cid: int,
    rtol: float,
    atol: float,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    checkpoint_path: Path | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    model, dim = CASES[cid]
    if comp in ("scipy_radau", "scipy_dop853"):
        return run_scipy_adapter(comp, model, dim, rtol, atol, timeout_s=timeout_s, checkpoint_path=checkpoint_path)
    if comp == "sundials_cvode":
        return run_cvode_adapter(cvode_bin, cid, rtol, atol, timeout_s=timeout_s, checkpoint_path=checkpoint_path)
    raise ValueError(f"unsupported comparator {comp}")


def run_mosaic_cpu(
    cid: int,
    route: str,
    rtol: float,
    atol: float,
    *,
    emit_step_fp: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    dim = int(CASES[cid][1])
    cmd = [
        str(COHORT_CPU),
        "--arm",
        "A",
        "--phase",
        "cold",
        "--case",
        str(cid),
        "--ic-builtin",
        "--route",
        route,
        "--rtol",
        f"{rtol:.16g}",
        "--atol",
        f"{atol:.16g}",
        "--emit-step-fp",
        "1" if emit_step_fp else "0",
    ]
    stdout_b, stderr_txt, rc, elapsed_s = _run_subprocess_with_checkpoint(
        cmd,
        env=_single_thread_env(),
        timeout_s=timeout_s,
        label=f"mosaic_A:c{cid}:{route}",
    )
    meta = _parse_last_json_line(stderr_txt, f"mosaic_A:c{cid}:{route}", rc, len(stdout_b), elapsed_s)
    if meta.get("gpu") is not False:
        raise AdapterExecutionError(f"mosaic_A: unexpected gpu={meta.get('gpu')!r}", returncode=rc)
    if meta.get("outputs") != EXPECTED_OUTPUTS:
        raise AdapterExecutionError(f"mosaic_A: unexpected outputs={meta.get('outputs')!r}", returncode=rc)
    sec = meta.get("seconds")
    if not isinstance(sec, (int, float)) or not math.isfinite(float(sec)) or float(sec) <= 0.0:
        raise AdapterExecutionError(f"mosaic_A: invalid seconds telemetry: {sec!r}", returncode=rc)
    if emit_step_fp:
        fp = meta.get("step_fingerprint")
        acc = int(meta.get("counters", {}).get("accepted_steps", -1))
        if not isinstance(fp, str) or len(fp) != 64 or int(meta.get("fp_steps", -2)) != acc:
            raise AdapterExecutionError(
                f"mosaic_A: invalid step_fingerprint/fp_steps ({fp!r}, {meta.get('fp_steps')!r}, acc={acc})",
                returncode=rc,
            )
    arr = _validate_trajectory_bytes(stdout_b, EXPECTED_OUTPUTS, dim, f"mosaic_A:c{cid}")
    meta["stdout_sha256"] = _sha256_bytes(stdout_b)
    meta["subprocess_elapsed_s"] = float(elapsed_s)
    meta["returncode"] = int(rc)
    return float(sec), arr, meta


def compute_speedup_summary(
    status: str,
    pair_records: list[dict[str, Any]] | None,
    *,
    required_pairs: int = PAIRS_REQUIRED,
    seed: int = BOOTSTRAP_SEED,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any] | None:
    """Only matched keys with complete 15/15 strict-matched pairs may report a speedup ratio."""
    if status != "matched" or not pair_records or len(pair_records) != required_pairs:
        return None
    log_ratios: list[float] = []
    ab_logs: list[float] = []
    ba_logs: list[float] = []
    mosaic_secs: list[float] = []
    comp_secs: list[float] = []
    fp_ovh_secs: list[float] = []
    load_samples: list[float] = []
    for pr in pair_records:
        if pr.get("strict_matched") is not True:
            return None
        tm = pr.get("mosaic_s")
        tc = pr.get("comp_s")
        if not (
            isinstance(tm, (int, float))
            and isinstance(tc, (int, float))
            and math.isfinite(tm)
            and math.isfinite(tc)
            and tm > 0.0
            and tc > 0.0
        ):
            return None
        lr = math.log(float(tc) / float(tm))
        log_ratios.append(lr)
        mosaic_secs.append(float(tm))
        comp_secs.append(float(tc))
        if isinstance(pr.get("mosaic_fp_overhead_s"), (int, float)):
            fp_ovh_secs.append(float(pr["mosaic_fp_overhead_s"]))
        if isinstance(pr.get("load1"), (int, float)):
            load_samples.append(float(pr["load1"]))
        order = pr.get("order")
        if order == "AB":
            ab_logs.append(lr)
        elif order == "BA":
            ba_logs.append(lr)
    arr = np.array(log_ratios, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, arr.size, size=(draws, arr.size))
    boot = np.exp(arr[idx].mean(axis=1))
    lo, hi = np.percentile(boot, [2.5, 97.5], method="linear").tolist()
    return {
        "pairs": required_pairs,
        "bootstrap_seed": seed,
        "bootstrap_draws": draws,
        "ratio_definition": "exp(mean(log(T_comp / T_mosaic_A_with_fp))) (>1 means MOSAIC CPU A faster)",
        "speed_ratio_comp_over_mosaic": float(math.exp(arr.mean())),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "ab_geom_ratio": float(math.exp(float(np.mean(ab_logs)))) if ab_logs else None,
        "ba_geom_ratio": float(math.exp(float(np.mean(ba_logs)))) if ba_logs else None,
        "mosaic_median_s": float(np.median(mosaic_secs)),
        "mosaic_fp_overhead_median_s": float(np.median(fp_ovh_secs)) if fp_ovh_secs else None,
        "comp_median_s": float(np.median(comp_secs)),
        "load1_min": float(min(load_samples)) if load_samples else None,
        "load1_max": float(max(load_samples)) if load_samples else None,
        "log_ratios": [float(x) for x in log_ratios],
        "pair_records": pair_records,
    }


def _derivative_meta(comp: str, cid: int, m_route: str) -> dict[str, str]:
    mosaic_perm = "provided_band_jac" if m_route == "RODAS5P_BANDED" else "function_only"
    if comp == "scipy_radau":
        comp_perm, comp_linsol = "finite_diff_with_sparsity", "sparse_SuperLU"
    elif comp == "scipy_dop853":
        comp_perm, comp_linsol = "function_only", "explicit_none"
    elif comp == "sundials_cvode":
        comp_perm = "provided_band_jac" if cid < 2 else "function_only_spgmr"
        comp_linsol = "CV_BDF+band(ml=2,mu=2)" if cid < 2 else "CV_BDF+SPGMR(unpreconditioned)"
    else:
        comp_perm, comp_linsol = "unknown", "unknown"
    return {
        "mosaic_derivative_permission": mosaic_perm,
        "comparator_derivative_permission": comp_perm,
        "comparator_linsol": comp_linsol,
    }


def _paired_ab_ba_run(
    comp: str,
    cvode_bin: Path,
    cid: int,
    tau: float,
    ref_radau: np.ndarray,
    dis: list[float],
    m_route: str,
    m_rt: float,
    m_at: float,
    c_rt: float,
    c_at: float,
    expected_mosaic_bin_sha: str,
    expected_mosaic_fp: str,
    *,
    pairs_required: int = PAIRS_REQUIRED,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    log_fh: Any,
) -> dict[str, Any]:
    pair_records: list[dict[str, Any]] = []
    for b in range(pairs_required):
        order = "AB" if b % 2 == 0 else "BA"
        host_before = _host_snapshot()
        if order == "AB":
            tm, ym, mm = run_mosaic_cpu(cid, m_route, m_rt, m_at, emit_step_fp=True, timeout_s=timeout_s)
            tc, yc, mc = run_comparator(comp, cvode_bin, cid, c_rt, c_at, timeout_s=timeout_s, checkpoint_path=None)
        else:
            tc, yc, mc = run_comparator(comp, cvode_bin, cid, c_rt, c_at, timeout_s=timeout_s, checkpoint_path=None)
            tm, ym, mm = run_mosaic_cpu(cid, m_route, m_rt, m_at, emit_step_fp=True, timeout_s=timeout_s)
        host_after = _host_snapshot()
        em = errors(ym, ref_radau)
        ec = errors(yc, ref_radau)
        pair_ok = bool(matching(tau, em[0], ec[0], dis[0]) and matching(tau, em[1], ec[1], dis[1]))
        fp_ok = bool(mm["step_fingerprint"] == expected_mosaic_fp)
        bin_ok = bool(mm["stdout_sha256"] == expected_mosaic_bin_sha)
        if not (pair_ok and fp_ok and bin_ok):
            raise AdapterExecutionError(
                f"paired run failed integrity comp={comp} cid={cid} pair={b}: "
                f"pair_ok={pair_ok} fp_ok={fp_ok} bin_ok={bin_ok}"
            )
        rec = {
            "block": b,
            "order": order,
            "mosaic_s": float(tm),
            "mosaic_fp_overhead_s": float(mm.get("fp_overhead_ns", 0)) * 1e-9,
            "mosaic_fp_steps": int(mm["fp_steps"]),
            "mosaic_step_fingerprint": mm["step_fingerprint"],
            "mosaic_stdout_sha256": mm["stdout_sha256"],
            "mosaic_e_l2": em[0],
            "mosaic_e_wrms": em[1],
            "comp_s": float(tc),
            "comp_stdout_sha256": mc["stdout_sha256"],
            "comp_e_l2": ec[0],
            "comp_e_wrms": ec[1],
            "log_ratio": float(math.log(tc / tm)),
            "load1": host_before["load1"],
            "load1_after": host_after["load1"],
            "mem_available_kb": host_before["mem_available_kb"],
            "strict_matched": pair_ok,
        }
        pair_records.append(rec)
        log_fh.write(json.dumps({"event": "pair", **rec}) + "\n")
        log_fh.flush()
    summary = compute_speedup_summary("matched", pair_records, required_pairs=pairs_required)
    if summary is None:
        raise AdapterExecutionError(f"failed to compute 15-pair summary for {comp} cid={cid}")
    return summary


def _verify_p03_references(p03: dict[str, Any]) -> dict[str, dict[str, Any]]:
    expected = p03["reference_hashes"]["confirmation_s04_readonly"]
    expected_keys = {f"{cid}-{m}.npy" for cid in range(4) for m in ("Radau", "BDF")}
    if set(expected.keys()) != expected_keys:
        raise RuntimeError(f"unexpected confirmation reference set: {sorted(expected.keys())}")
    verified: dict[str, dict[str, Any]] = {}
    for fname, exp_sha in sorted(expected.items()):
        path = REF_DIR / fname
        if not path.is_file():
            raise FileNotFoundError(f"missing reference {path}")
        actual = _sha256_file(path)
        if actual != exp_sha:
            raise RuntimeError(f"reference hash mismatch {fname}: {actual} != {exp_sha}")
        verified[fname] = {"sha256": actual, "matches_p03": True}
    return verified


def _verify_p03_bit_identity(p03_cells: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    all_traj_eq = True
    all_bin_eq = True
    all_fp_eq = True
    for c in p03_cells:
        cid, route, rt, at = int(c["case_id"]), c["route"], float(c["rtol"]), float(c["atol"])
        tm, ym, mm = run_mosaic_cpu(cid, route, rt, at, emit_step_fp=True)
        p03_bin = Path(c["output_bin_path"])
        p03_bin_sha = _sha256_file(p03_bin) if p03_bin.is_file() else c["output_bin_sha256"]
        traj_eq = bool(mm["traj_sha256"] == c["traj_sha256"])
        bin_eq = bool(mm["stdout_sha256"] == p03_bin_sha)
        fp_eq = bool(mm["step_fingerprint"] == c["shadow_step_fingerprint"])
        all_traj_eq = all_traj_eq and traj_eq
        all_bin_eq = all_bin_eq and bin_eq
        all_fp_eq = all_fp_eq and fp_eq
        rows.append({
            "case_id": cid,
            "model": c["model"],
            "dim": c["dim"],
            "tau": c["tau"],
            "route": route,
            "rtol": rt,
            "atol": at,
            "traj_sha256_match": traj_eq,
            "stdout_bin_sha256_match": bin_eq,
            "step_fingerprint_match": fp_eq,
            "seconds_with_fp": tm,
            "fp_overhead_ns": int(mm.get("fp_overhead_ns", 0)),
            "fp_steps": int(mm["fp_steps"]),
            "stdout_sha256": mm["stdout_sha256"],
            "step_fingerprint": mm["step_fingerprint"],
        })
    return {
        "cells_checked": len(rows),
        "all_traj_sha256_match": all_traj_eq,
        "all_stdout_bin_sha256_match": all_bin_eq,
        "all_step_fingerprint_match": all_fp_eq,
        "p03_binary_sha256": json.loads(P03_CLOSEOUT_JSON.read_text(encoding="utf-8"))["inputs"]["build-verify/mosaic_cohort_cowork_v10p"],
        "post_p06_binary_sha256": _sha256_file(COHORT_CPU),
        "rows": rows,
    }


def _refuse_forbidden_paths(path: Path) -> None:
    resolved = path.resolve()
    forbidden_roots = (
        (ROOT / "research/mosaic_v10q_qualification").resolve(),
        (ROOT / "research/mosaic_shared_20261230").resolve(),
    )
    for fr in forbidden_roots:
        if resolved.is_relative_to(fr):
            raise ValueError(f"refusing to write inside frozen directory {fr}")


def _compare_s08_summary() -> dict[str, Any] | None:
    if not S08_EXTERNAL_JSON.is_file():
        return None
    s08 = json.loads(S08_EXTERNAL_JSON.read_text(encoding="utf-8"))
    s08_timeouts = [c["key"] for c in s08["cells"] if c["status"] == "failed" and "timeout" in str(c.get("reason", ""))]
    s08_matched = {
        c["key"]: {
            "speed_ratio": c["speed_ratio"],
            "ci95_low": c["paired_timing"]["ci95_low"],
            "ci95_high": c["paired_timing"]["ci95_high"],
        }
        for c in s08["cells"]
        if c["status"] == "matched"
    }
    return {
        "s08_external_sha256": _sha256_file(S08_EXTERNAL_JSON),
        "s08_counts": s08["counts"],
        "s08_timeout_keys": s08_timeouts,
        "s08_matched": s08_matched,
        "note": "Historical S08 baseline only; P04 measures fresh post-P06 Candidate A with --emit-step-fp 1.",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="MOSAIC-RECOVERY-20270101 P04 external solver comparison")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("--cvode-bin", type=Path, default=None)
    ap.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--pairs", type=int, default=PAIRS_REQUIRED)
    args = ap.parse_args()

    _refuse_forbidden_paths(args.summary)
    _refuse_forbidden_paths(args.out_dir)
    if args.pairs != PAIRS_REQUIRED:
        raise ValueError(f"P04 requires exactly {PAIRS_REQUIRED} pairs per matched key, got {args.pairs}")

    out_dir = args.out_dir.resolve()
    summary_path = args.summary.resolve()
    logs_dir = out_dir / "logs"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    binary_sha = _sha256_file(COHORT_CPU)
    if binary_sha != EXPECTED_BINARY_SHA256:
        raise RuntimeError(f"unexpected Candidate A binary sha256: {binary_sha} != {EXPECTED_BINARY_SHA256}")

    p03 = json.loads(P03_CPU_JSON.read_text(encoding="utf-8"))
    ref_verification = _verify_p03_references(p03)
    refs = {
        (cid, m): np.load(REF_DIR / f"{cid}-{m}.npy", allow_pickle=False)
        for cid in range(4)
        for m in ("Radau", "BDF")
    }
    p03_cells = p03["s04_confirmation_grid_12cells"]["cells"]
    p03_map = {(c["model"], int(c["dim"]), float(c["tau"])): c for c in p03_cells}

    # Compile CVODE driver fresh into P04 HDD dir unless overridden.
    cvode_build: dict[str, Any] | None = None
    if args.cvode_bin is None:
        cvode_bin = out_dir / "cvode_shared_driver"
        cvode_build = compile_cvode_driver(cvode_bin)
    else:
        cvode_bin = args.cvode_bin.resolve()
    cvode_rhs_parity = verify_cvode_rhs_parity(cvode_bin) if cvode_bin.is_file() else {"passed": False}

    # Verify post-P06 Candidate A matches P03 bit-for-bit on all 12 cells.
    p03_bit_identity = _verify_p03_bit_identity(p03_cells)
    if not (
        p03_bit_identity["all_traj_sha256_match"]
        and p03_bit_identity["all_stdout_bin_sha256_match"]
        and p03_bit_identity["all_step_fingerprint_match"]
    ):
        raise RuntimeError("post-P06 Candidate A failed bit-identity check against P03!")
    bit_id_map = {(r["model"], int(r["dim"]), float(r["tau"])): r for r in p03_bit_identity["rows"]}

    comp_meta = probe_comparators(cvode_bin)
    host_start = _host_snapshot()

    cells_out: list[dict[str, Any]] = []
    counts = {k: 0 for k in STATUS_BUCKETS}

    for comp in COMPARATORS:
        meta = comp_meta[comp]
        for model, dim, tau in CELLS:
            cid = CASES.index((model, dim))
            key = f"{comp}:{model}:{dim}:{tau:.0e}"
            log_path = logs_dir / f"{_sanitize_key(key)}.jsonl"
            with log_path.open("w", encoding="utf-8") as log_fh:
                log_fh.write(json.dumps({
                    "event": "start",
                    "key": key,
                    "comparator": comp,
                    "model": model,
                    "dim": dim,
                    "tau": tau,
                    "host": _host_snapshot(),
                }) + "\n")

                if not meta["available"]:
                    counts["unavailable"] += 1
                    rec = {
                        "key": key,
                        "comparator": comp,
                        "model": model,
                        "dim": dim,
                        "tau": tau,
                        "status": "unavailable",
                        "diagnosis_category": meta["diagnosis_category"],
                        "adapter_implemented": meta["adapter_implemented"],
                        "dependency_installed": meta["dependency_installed"],
                        "reason": meta["missing_reason"],
                        "speed_ratio": None,
                        "paired_timing": None,
                        "raw_log_path": str(log_path),
                    }
                    log_fh.write(json.dumps({"event": "end", "status": "unavailable", "reason": meta["missing_reason"]}) + "\n")
                    cells_out.append(rec)
                else:
                    m_spec = p03_map[(model, dim, tau)]
                    m_bit = bit_id_map[(model, dim, tau)]
                    m_route = str(m_spec["route"])
                    m_rt = float(m_spec["rtol"])
                    m_at = float(m_spec["atol"])
                    m_err = (float(m_spec["criterion_e"]["l2"]["a"]), float(m_spec["criterion_e"]["wrms"]["a"]))
                    dis = errors(refs[cid, "BDF"], refs[cid, "Radau"])

                    attempts: list[dict[str, Any]] = []
                    matched_tol: tuple[float, float] | None = None
                    timeout_ckpt: dict[str, Any] | None = None
                    failed_info: dict[str, Any] | None = None
                    rtol_c = tau
                    atol_c = tau / 100.0

                    for idx in range(7):
                        ckpt_path = ckpt_dir / f"{_sanitize_key(key)}_a{idx}.json"
                        try:
                            c_sec, yc, c_meta = run_comparator(
                                comp,
                                cvode_bin,
                                cid,
                                rtol_c,
                                atol_c,
                                timeout_s=args.timeout_s,
                                checkpoint_path=ckpt_path if comp.startswith("scipy_") else None,
                            )
                            c_err = errors(yc, refs[cid, "Radau"])
                            ok_l2 = matching(tau, m_err[0], c_err[0], dis[0])
                            ok_w = matching(tau, m_err[1], c_err[1], dis[1])
                            att = {
                                "reduction": idx,
                                "rtol": rtol_c,
                                "atol": atol_c,
                                "e_l2": c_err[0],
                                "e_wrms": c_err[1],
                                "d_l2": dis[0],
                                "d_wrms": dis[1],
                                "matched_l2": bool(ok_l2),
                                "matched_wrms": bool(ok_w),
                                "matched": bool(ok_l2 and ok_w),
                                "calib_elapsed_s_not_used_for_selection": float(c_sec),
                                "stdout_sha256": c_meta["stdout_sha256"],
                                "returncode": c_meta["returncode"],
                            }
                            attempts.append(att)
                            log_fh.write(json.dumps({"event": "calibration_attempt", **att}) + "\n")
                            log_fh.flush()
                            if ok_l2 and ok_w:
                                matched_tol = (rtol_c, atol_c)
                                break
                            if (c_err[0] + dis[0]) < (m_err[0] - dis[0]) / 1.25 and (
                                c_err[1] + dis[1]
                            ) < (m_err[1] - dis[1]) / 1.25:
                                break
                        except AdapterTimeoutError as exc:
                            timeout_ckpt = exc.to_checkpoint()
                            att = {
                                "reduction": idx,
                                "rtol": rtol_c,
                                "atol": atol_c,
                                "error": str(exc),
                                "timeout_checkpoint": timeout_ckpt,
                            }
                            attempts.append(att)
                            log_fh.write(json.dumps({"event": "calibration_timeout", **att}) + "\n")
                            break
                        except AdapterExecutionError as exc:
                            failed_info = {
                                "error": str(exc),
                                "returncode": exc.returncode,
                                "stdout_bytes": exc.stdout_bytes,
                                "elapsed_s": exc.elapsed_s,
                                "stderr_tail": exc.stderr_tail,
                            }
                            att = {"reduction": idx, "rtol": rtol_c, "atol": atol_c, **failed_info}
                            attempts.append(att)
                            log_fh.write(json.dumps({"event": "calibration_failure", **att}) + "\n")
                            break
                        rtol_c *= 0.1
                        atol_c *= 0.1

                    if timeout_ckpt is not None and matched_tol is None:
                        counts["timeout"] += 1
                        rec = {
                            "key": key,
                            "comparator": comp,
                            "model": model,
                            "dim": dim,
                            "tau": tau,
                            "status": "timeout",
                            "reason": f"timeout_after_{args.timeout_s:g}s",
                            "timeout_checkpoint": timeout_ckpt,
                            "mosaic_errors_l2_wrms": list(m_err),
                            "attempts": attempts,
                            "speed_ratio": None,
                            "paired_timing": None,
                            "raw_log_path": str(log_path),
                        }
                        log_fh.write(json.dumps({"event": "end", "status": "timeout", "checkpoint": timeout_ckpt}) + "\n")
                        cells_out.append(rec)
                    elif failed_info is not None and matched_tol is None:
                        counts["failed"] += 1
                        rec = {
                            "key": key,
                            "comparator": comp,
                            "model": model,
                            "dim": dim,
                            "tau": tau,
                            "status": "failed",
                            "reason": failed_info["error"][:300],
                            "failure_details": failed_info,
                            "mosaic_errors_l2_wrms": list(m_err),
                            "attempts": attempts,
                            "speed_ratio": None,
                            "paired_timing": None,
                            "raw_log_path": str(log_path),
                        }
                        log_fh.write(json.dumps({"event": "end", "status": "failed", "failure": failed_info}) + "\n")
                        cells_out.append(rec)
                    elif matched_tol is None:
                        counts["unmatched"] += 1
                        rec = {
                            "key": key,
                            "comparator": comp,
                            "model": model,
                            "dim": dim,
                            "tau": tau,
                            "status": "unmatched",
                            "mosaic_errors_l2_wrms": list(m_err),
                            "attempts": attempts,
                            "speed_ratio": None,
                            "paired_timing": None,
                            "raw_log_path": str(log_path),
                        }
                        log_fh.write(json.dumps({"event": "end", "status": "unmatched"}) + "\n")
                        cells_out.append(rec)
                    else:
                        timing = _paired_ab_ba_run(
                            comp,
                            cvode_bin,
                            cid,
                            tau,
                            refs[cid, "Radau"],
                            dis,
                            m_route,
                            m_rt,
                            m_at,
                            matched_tol[0],
                            matched_tol[1],
                            m_bit["stdout_sha256"],
                            m_bit["step_fingerprint"],
                            pairs_required=args.pairs,
                            timeout_s=args.timeout_s,
                            log_fh=log_fh,
                        )
                        counts["matched"] += 1
                        rec = {
                            "key": key,
                            "comparator": comp,
                            "model": model,
                            "dim": dim,
                            "tau": tau,
                            "status": "matched",
                            "mosaic_route_rtol_atol": [m_route, m_rt, m_at],
                            "mosaic_step_fingerprint": m_bit["step_fingerprint"],
                            "mosaic_stdout_sha256": m_bit["stdout_sha256"],
                            **_derivative_meta(comp, cid, m_route),
                            "mosaic_errors_l2_wrms": list(m_err),
                            "comparator_frozen_rtol_atol": list(matched_tol),
                            "attempts": attempts,
                            "speed_ratio": timing["speed_ratio_comp_over_mosaic"],
                            "paired_timing": timing,
                            "raw_log_path": str(log_path),
                        }
                        log_fh.write(json.dumps({
                            "event": "end",
                            "status": "matched",
                            "speed_ratio": rec["speed_ratio"],
                            "ci95": [timing["ci95_low"], timing["ci95_high"]],
                        }) + "\n")
                        cells_out.append(rec)

            cells_out[-1]["raw_log_sha256"] = _sha256_file(log_path)

    host_end = _host_snapshot()
    assert sum(counts.values()) == 72 and len({c["key"] for c in cells_out}) == 72
    non_matched = counts["unmatched"] + counts["unavailable"] + counts["timeout"] + counts["failed"]
    broad_prohibited = non_matched > 0
    # Require full 72-key survey, RHS parity, P03 bit-identity, and 15/15 pairs on all matched keys.
    status = "achieved" if (cvode_rhs_parity["passed"] and all(
        c["paired_timing"]["pairs"] == PAIRS_REQUIRED for c in cells_out if c["status"] == "matched"
    )) else "qualified_limited"

    raw_log = out_dir / "external_raw_72.json"
    doc: dict[str, Any] = {
        "plan_id": "MOSAIC-RECOVERY-20270101",
        "id": "P04",
        "status": status,
        "scope": "cpu_only_external_comparison_decoupled_from_policy_learning",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "gcc": _query_cmd_line(["gcc", "--version"]),
            "gfortran": _query_cmd_line(["gfortran", "--version"]),
            "libsundials_dev": _dpkg_version("libsundials-dev"),
            "liblapack_dev": _dpkg_version("liblapack-dev"),
            "single_thread_env": {
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            },
            "timeout_s_per_arm": float(args.timeout_s),
            "host_start": host_start,
            "host_end": host_end,
        },
        "step_fingerprint_included_in_mosaic_time": True,
        "step_fingerprint_disclosure": (
            "Candidate A timed runs invoke --emit-step-fp 1 (MOSAIC-STEP-FP-V1), "
            "so step-fingerprint hashing overhead IS included in Candidate A elapsed seconds "
            "and in every reported speedup ratio. fp_overhead_ns is reported alongside for transparency."
        ),
        "p03_cpu_json_sha256": _sha256_file(P03_CPU_JSON),
        "p03_closeout_sha256": _sha256_file(P03_CLOSEOUT_JSON),
        "mosaic_cpu_binary_sha256": binary_sha,
        "cvode_build": cvode_build,
        "cvode_driver_path": str(cvode_bin),
        "cvode_driver_sha256": _sha256_file(cvode_bin) if cvode_bin.is_file() else None,
        "cvode_rhs_parity": cvode_rhs_parity,
        "reference_hashes_verified": ref_verification,
        "p03_bit_identity_check": p03_bit_identity,
        "s08_baseline_comparison": _compare_s08_summary(),
        "feeds_policy_learning": False,
        "gpu_superiority_claim_allowed": False,
        "broad_superiority_claim_prohibited": broad_prohibited,
        "total_cells": 72,
        "counts": counts,
        "comparators": comp_meta,
        "cells": cells_out,
    }
    raw_log.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    doc["raw_log_path"] = str(raw_log)
    doc["raw_log_sha256"] = _sha256_file(raw_log)
    summary_path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "id": "P04",
        "status": status,
        "counts": counts,
        "cvode_rhs_parity_passed": cvode_rhs_parity["passed"],
        "broad_superiority_claim_prohibited": broad_prohibited,
        "raw_log_sha256": doc["raw_log_sha256"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
