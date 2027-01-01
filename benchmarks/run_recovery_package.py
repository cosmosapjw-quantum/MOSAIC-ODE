#!/usr/bin/env python3
"""P11 packaging, out-of-tree compatibility, companion safety, and S01 rollback rehearsal."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P11")
DEFAULT_SUMMARY = ROOT / "research/production_recovery_20270101/P11/PACKAGE.json"

S01_CP312_WHEEL = Path(
    "/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s01/wheels/"
    "mosaic_ode-0.2.0a0-cp312-cp312-linux_x86_64.whl"
)
S01_CP312_WHEEL_SHA256 = "66d35064c2f0655b850760f7da4e5da8578614d65d828cb279a336369f9533dc"

COMPANION_REF_SO = ROOT / "build-cuda-verify/libmosaic_cuda_fast.so"
COMPANION_REF_SHA256 = "6f0cc0865b636e1f795603e0e7c982bc5f8e75370d493345e5d1aa430f03a031"

PY311_BIN = Path("/usr/bin/python3.11")
PY312_BIN = ROOT / ".venv/bin/python"
PY313_BIN = Path("/home/cosmosapjw/.local/bin/python3.13")

UV_CACHE_PYPI = Path("/home/cosmosapjw/.cache/uv/wheels-v8/pypi")

TOP_LEVEL_PACKAGE_FILES = (
    "MANIFEST.in",
    "pyproject.toml",
    "setup.py",
    "CMakeLists.txt",
    "LICENSE",
    "README.md",
    "VERSION",
)

PARENT_RECEIPTS = {
    "P01": "958bba45bc33b6c7e0e6c00aecb656fe60d1b20bc22e1057d60b4d8c8721ad7f",
    "P02": "58eaaa6c8751acecb4f989349ddbe2292824dc752fed3aa7eb76883d48bcbc81",
    "P03": "6c6b68e1be0a2918f62d30abaef0a3e692139d45680264e9fd005d2084437c74",
}

EXPECTED_COMPANION_SYMBOLS = [
    "mosaic_get_fast_cuda_api_v1",
    "mosaic_get_fast_cuda_pde_api_v1",
    "mosaic_get_fast_cuda_traj_api_v1",
    "mosaic_get_fast_cuda_vector_api_v1",
]

DEVICE_COMPANION_REF_NOTE = (
    "P05/P06 pure sm_86 libmosaic_cuda_fast.so "
    "(6f0cc0865b636e1f795603e0e7c982bc5f8e75370d493345e5d1aa430f03a031; "
    "racecheck timeout disclosed; NOT bundled in CPU wheel)"
)

PACKAGE_ISSUER = "mosaic-p11-packager"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path | None = None,
    timeout: int = 300,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            f"$ {' '.join(cmd)}\n# cwd={cwd}\n# rc={proc.returncode}\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
            encoding="utf-8",
        )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"command failed rc={proc.returncode}: {' '.join(cmd)}\n"
            f"stdout={proc.stdout[-2000:]}\nstderr={proc.stderr[-2000:]}"
        )
    return proc


def base_env(tmpdir: Path, *, pythonpath: str = "") -> dict[str, str]:
    tmpdir.mkdir(parents=True, exist_ok=True)
    path_val = os.environ.get("PATH", "/usr/bin:/bin")
    if "/usr/local/cuda-13.5/bin" not in path_val:
        path_val = f"/usr/local/cuda-13.5/bin:{path_val}"
    return {
        "PATH": path_val,
        "HOME": os.environ.get("HOME", ""),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": pythonpath,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "TMPDIR": str(tmpdir),
        "SOURCE_DATE_EPOCH": _git_commit_epoch(),
    }


def _git_commit_epoch() -> str:
    p = subprocess.run(
        ["git", "show", "-s", "--format=%ct", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return p.stdout.strip()


def _git_identity() -> dict[str, str]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, check=True
    ).stdout.strip()
    tree = subprocess.run(
        ["git", "rev-parse", "HEAD^{tree}"], cwd=str(ROOT), capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"], cwd=str(ROOT), capture_output=True, text=True, check=True
    ).stdout.strip()
    return {"source_commit": commit, "source_tree": tree, "git_status_short": status}


def _disk_free_bytes(path: Path) -> int:
    st = os.statvfs(str(path))
    return int(st.f_bavail * st.f_frsize)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def parse_setup_sources(setup_py: Path) -> list[str]:
    tree = ast.parse(setup_py.read_text(encoding="utf-8"))
    sources: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "sources":
            if isinstance(node.value, ast.List):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        sources.append(elt.value)
    if not sources:
        raise RuntimeError("failed to parse sources list from setup.py")
    return sources


def parse_local_includes(repo_root: Path, rel_paths: list[str]) -> list[str]:
    inc_re = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
    seen: set[str] = set()
    queue = list(rel_paths)
    found: set[str] = set()
    while queue:
        rel = queue.pop()
        if rel in seen:
            continue
        seen.add(rel)
        fp = repo_root / rel
        if not fp.is_file():
            continue
        text = fp.read_text(encoding="utf-8", errors="replace")
        for inc in inc_re.findall(text):
            cand = f"include/{inc}"
            if (repo_root / cand).is_file() and cand not in found:
                found.add(cand)
                queue.append(cand)
    return sorted(found)


def collect_stage_files(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "src/", "include/", "cpp/"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    rels = set(TOP_LEVEL_PACKAGE_FILES)
    for rel in tracked:
        if rel.endswith((".so", ".o", ".a", ".pyc", ".pyo", ".dylib", ".dll")):
            continue
        rels.add(rel)
    for rel in sorted(rels):
        if not (repo_root / rel).is_file():
            raise FileNotFoundError(f"missing required staging file: {rel}")
    return sorted(rels)


def stage_source_tree(repo_root: Path, stage_dir: Path, rels: list[str]) -> dict[str, str]:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}
    for rel in rels:
        src = repo_root / rel
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        file_hashes[rel] = sha256_file(dst)
    return file_hashes


def inspect_wheel(wheel_path: Path) -> dict[str, Any]:
    members: dict[str, dict[str, Any]] = {}
    native_members: list[str] = []
    companion_members: list[str] = []
    metadata_text = ""
    with zipfile.ZipFile(wheel_path, "r") as zf:
        bad_zip = zf.testzip()
        if bad_zip is not None:
            raise RuntimeError(f"corrupt wheel member {bad_zip} in {wheel_path}")
        for info in sorted(zf.infolist(), key=lambda x: x.filename):
            if info.is_dir():
                continue
            data = zf.read(info.filename)
            members[info.filename] = {
                "size": len(data),
                "sha256": sha256_bytes(data),
                "date_time": list(info.date_time),
            }
            if info.filename.startswith("weaveode/_native") and info.filename.endswith(".so"):
                native_members.append(info.filename)
            if Path(info.filename).name.startswith("libmosaic_"):
                companion_members.append(info.filename)
            if info.filename.endswith(".dist-info/METADATA"):
                metadata_text = data.decode("utf-8", errors="replace")
    if len(native_members) != 1:
        raise RuntimeError(f"expected exactly 1 native extension in {wheel_path}, got {native_members}")
    if companion_members:
        raise RuntimeError(f"CPU wheel must not bundle companion libs: {companion_members}")
    requires_dist = [
        line.split(":", 1)[1].strip()
        for line in metadata_text.splitlines()
        if line.startswith("Requires-Dist:")
    ]
    requires_python = ""
    license_field = ""
    version_field = ""
    for line in metadata_text.splitlines():
        if line.startswith("Requires-Python:"):
            requires_python = line.split(":", 1)[1].strip()
        elif line.startswith("License:"):
            license_field = line.split(":", 1)[1].strip()
        elif line.startswith("Version:"):
            version_field = line.split(":", 1)[1].strip()
    native_name = native_members[0]
    return {
        "filename": wheel_path.name,
        "path": str(wheel_path),
        "size": wheel_path.stat().st_size,
        "sha256": sha256_file(wheel_path),
        "member_count": len(members),
        "native_member": native_name,
        "native_sha256": members[native_name]["sha256"],
        "native_size": members[native_name]["size"],
        "companion_members": companion_members,
        "version": version_field,
        "requires_python": requires_python,
        "requires_dist": requires_dist,
        "license_metadata": license_field,
        "has_license_file": any("LICENSE" in k for k in members),
        "has_record_file": any(k.endswith(".dist-info/RECORD") for k in members),
        "members": members,
    }


def inspect_sdist(sdist_path: Path, expected_sources: list[str], expected_includes: list[str]) -> dict[str, Any]:
    with tarfile.open(sdist_path, "r:gz") as tf:
        raw_names = [m.name for m in tf.getmembers() if m.isfile()]
    stripped = sorted(name.split("/", 1)[1] if "/" in name else name for name in raw_names)
    stripped_set = set(stripped)
    forbidden_bins = [n for n in stripped if n.endswith((".so", ".dylib", ".dll", ".o", ".a", ".pyc", ".pyo"))]
    required_top = set(TOP_LEVEL_PACKAGE_FILES)
    required_all = sorted(required_top | set(expected_sources) | set(expected_includes))
    missing = [r for r in required_all if r not in stripped_set]
    include_mosaic = sorted(n for n in stripped if n.startswith("include/mosaic_ode/") and n.endswith((".h", ".hpp")))
    include_weave = sorted(n for n in stripped if n.startswith("include/weaveode/") and n.endswith((".h", ".hpp")))
    cpp_files = sorted(n for n in stripped if n.startswith("cpp/") and n.endswith(".cpp"))
    py_files = sorted(n for n in stripped if n.startswith("src/") and n.endswith(".py"))
    if forbidden_bins:
        raise RuntimeError(f"sdist contains forbidden binary/cache files: {forbidden_bins}")
    if missing:
        raise RuntimeError(f"sdist missing required files: {missing}")
    return {
        "filename": sdist_path.name,
        "path": str(sdist_path),
        "size": sdist_path.stat().st_size,
        "sha256": sha256_file(sdist_path),
        "file_count": len(stripped),
        "forbidden_binaries": forbidden_bins,
        "missing_required": missing,
        "include_mosaic_ode_count": len(include_mosaic),
        "include_weaveode_count": len(include_weave),
        "cpp_file_count": len(cpp_files),
        "python_file_count": len(py_files),
        "setup_sources_all_present": all(s in stripped_set for s in expected_sources),
        "parsed_includes_all_present": all(i in stripped_set for i in expected_includes),
        "cuda_sources_bundled": any(n.startswith("cuda/") for n in stripped),
        "cmake_note": (
            "CMakeLists.txt is included for metadata/reference; optional cuda/ sources and "
            "CTest harnesses live in the git tree and are intentionally not bundled in the CPU sdist."
        ),
    }


def inspect_elf(so_path: Path, env: dict[str, str]) -> dict[str, Any]:
    dyn = run_cmd(["readelf", "-d", str(so_path)], cwd=so_path.parent, env=env).stdout
    needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", dyn)
    rpaths = re.findall(r"\((?:RPATH|RUNPATH)\).*?\[([^\]]+)\]", dyn)
    nm_out = run_cmd(["nm", "-D", "--defined-only", str(so_path)], cwd=so_path.parent, env=env).stdout
    symbols = sorted(
        parts[2] for line in nm_out.splitlines() if len((parts := line.split())) >= 3
    )
    forbidden_gpu_deps = [
        d for d in needed if any(tok in d.lower() for tok in ("libtorch", "libcudart", "libnvrtc", "libmosaic_"))
    ]
    return {
        "needed": needed,
        "rpaths": rpaths,
        "exported_symbol_count": len(symbols),
        "exported_symbols_sample": symbols[:25],
        "has_PyInit__native": "PyInit__native" in symbols,
        "all_symbols": symbols,
        "forbidden_gpu_deps": forbidden_gpu_deps,
    }


def compare_wheel_members(ref: dict[str, Any], other: dict[str, Any], tmpdir: Path, ref_whl: Path, other_whl: Path, env: dict[str, str]) -> dict[str, Any]:
    ref_m = ref["members"]
    oth_m = other["members"]
    only_ref = sorted(set(ref_m) - set(oth_m))
    only_oth = sorted(set(oth_m) - set(ref_m))
    diff_content: list[dict[str, Any]] = []
    diff_metadata_only: list[dict[str, Any]] = []
    identical_count = 0
    for name in sorted(set(ref_m) & set(oth_m)):
        a, b = ref_m[name], oth_m[name]
        if a["sha256"] == b["sha256"]:
            identical_count += 1
            if a["date_time"] != b["date_time"]:
                diff_metadata_only.append({"member": name, "ref_dt": a["date_time"], "other_dt": b["date_time"]})
        else:
            diff_content.append({
                "member": name,
                "ref_size": a["size"],
                "other_size": b["size"],
                "ref_sha256": a["sha256"],
                "other_sha256": b["sha256"],
                "ref_dt": a["date_time"],
                "other_dt": b["date_time"],
            })
    elf_section_deltas: list[dict[str, Any]] = []
    for item in diff_content:
        if item["member"].endswith(".so"):
            d1 = tmpdir / "cmp_ref"
            d2 = tmpdir / "cmp_oth"
            d1.mkdir(parents=True, exist_ok=True)
            d2.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(ref_whl, "r") as zf:
                f1 = d1 / Path(item["member"]).name
                f1.write_bytes(zf.read(item["member"]))
            with zipfile.ZipFile(other_whl, "r") as zf:
                f2 = d2 / Path(item["member"]).name
                f2.write_bytes(zf.read(item["member"]))
            s1 = _elf_section_hashes(f1, env)
            s2 = _elf_section_hashes(f2, env)
            for sec in sorted(set(s1) | set(s2)):
                if s1.get(sec) != s2.get(sec):
                    elf_section_deltas.append({
                        "member": item["member"],
                        "section": sec,
                        "ref": s1.get(sec),
                        "other": s2.get(sec),
                    })
    return {
        "byte_identical_wheel": ref["sha256"] == other["sha256"],
        "identical_member_count": identical_count,
        "only_in_ref": only_ref,
        "only_in_other": only_oth,
        "content_diffs": diff_content,
        "timestamp_only_diffs": diff_metadata_only,
        "elf_section_deltas": elf_section_deltas,
        "explanation": (
            "All zip members are byte-identical."
            if ref["sha256"] == other["sha256"]
            else (
                "Non-native Python/metadata members matched except RECORD (hashes native .so); "
                "native .so build delta originates from the differing ELF sections listed in elf_section_deltas "
                "(e.g., GNU build-id or embedded build path/compiler metadata)."
                if all(d["member"].endswith((".so", "RECORD")) for d in diff_content)
                else "See content_diffs for exact member-level deltas."
            )
        ),
    }


def _elf_section_hashes(so_path: Path, env: dict[str, str]) -> dict[str, dict[str, Any]]:
    sec_out = run_cmd(["readelf", "-SW", str(so_path)], cwd=so_path.parent, env=env).stdout
    names: list[str] = []
    for line in sec_out.splitlines():
        m = re.match(r"\s*\[\s*\d+\]\s+(\.\S+|\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)", line)
        if m and m.group(1) != "NULL" and m.group(2) != "NOBITS":
            off = int(m.group(4), 16)
            sz = int(m.group(5), 16)
            if sz > 0:
                names.append((m.group(1), off, sz))
    raw = so_path.read_bytes()
    out: dict[str, dict[str, Any]] = {}
    for sec_name, off, sz in names:
        out[sec_name] = {"size": sz, "sha256": sha256_bytes(raw[off : off + sz])}
    return out


def install_wheel_offline(
    wheel_path: Path,
    target_dir: Path,
    python_bin: Path,
    env: dict[str, str],
    log_path: Path,
) -> None:
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            "uv",
            "pip",
            "install",
            "--offline",
            "--no-deps",
            "--break-system-packages",
            "--python",
            str(python_bin),
            "--target",
            str(target_dir),
            str(wheel_path),
        ],
        cwd=target_dir.parent,
        env=env,
        log_path=log_path,
    )


def _find_uv_archive(package: str, pattern: str) -> Path:
    d = UV_CACHE_PYPI / package
    matches = sorted(p for p in d.iterdir() if p.is_symlink() and pattern in p.name)
    if not matches:
        raise FileNotFoundError(f"no offline uv cached wheel matching {package}/{pattern}")
    resolved = matches[-1].resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"resolved uv cache dir missing: {resolved}")
    return resolved


def run_cp312_smoke(
    target_dir: Path,
    run_cwd: Path,
    expected_native_sha: str,
    tmpdir: Path,
    log_path: Path,
) -> dict[str, Any]:
    run_cwd.mkdir(parents=True, exist_ok=True)
    script = r"""
import hashlib, importlib.metadata, json, math, pathlib, sys
target = pathlib.Path(sys.argv[1]).resolve()
repo_root = pathlib.Path(sys.argv[2]).resolve()
expected_native_sha = sys.argv[3]

# Clear any accidental repo path before inserting the isolated target.
assert not any(pathlib.Path(p).resolve() == repo_root / "src" for p in sys.path if p), sys.path
assert not any(pathlib.Path(p).resolve() == repo_root for p in sys.path if p), sys.path
sys.path.insert(0, str(target))

import numpy as np
import mosaic_ode
import weaveode
import weaveode._native as native

m_file = pathlib.Path(mosaic_ode.__file__).resolve()
w_file = pathlib.Path(weaveode.__file__).resolve()
n_file = pathlib.Path(native.__file__).resolve()
assert m_file.is_relative_to(target), f"mosaic_ode shadowed: {m_file}"
assert w_file.is_relative_to(target), f"weaveode shadowed: {w_file}"
assert n_file.is_relative_to(target), f"_native shadowed: {n_file}"
assert str(repo_root) not in str(m_file)
assert str(repo_root) not in str(n_file)

actual_native_sha = hashlib.sha256(n_file.read_bytes()).hexdigest()
assert actual_native_sha == expected_native_sha, f"{actual_native_sha} != {expected_native_sha}"

# Quickstart smoke from README.md
assert mosaic_ode.__project_name__ == "MOSAIC-ODE"
assert mosaic_ode.__version__ == "0.2.0a0"

# Public API solves: y' = -y, y(0) = 1, t in [0, 1]
exact = math.exp(-1.0)
def rhs(t, y): return -y
def jac(t, y): return np.array([[-1.0]], dtype=np.float64)

results = {}
for method in ("DOPRI5", "TSIT5", "RODAS5P", "BDF", "AUTO"):
    kw = dict(rtol=1e-9, atol=1e-11, method=method, gpu="off")
    if method in ("RODAS5P", "BDF"):
        kw.update(jac=jac, is_autonomous=True, derivative_policy="PROVIDED_ONLY")
    res = mosaic_ode.solve_ivp(rhs, (0.0, 1.0), np.array([1.0]), **kw)
    assert res.success, f"{method} failed: {res.message}"
    assert res.gpu_used is False
    assert res.false_acceptances is None
    err = abs(float(res.y[0, -1]) - exact)
    assert err < 1e-7, f"{method} err too large: {err}"
    results[method] = {
        "success": True,
        "y_end": float(res.y[0, -1]),
        "abs_err": err,
        "nfev": int(res.nfev),
        "njev": int(res.njev),
        "method_used": res.method_used,
        "gpu_used": bool(res.gpu_used),
    }

# AST CPU smoke (zero Python callbacks)
ast_res = mosaic_ode.solve_ivp(None, (0.0, 1.0), np.array([1.0]), rhs_expr=["-y[0]"], method="DOPRI5", gpu="off", rtol=1e-9, atol=1e-11)
assert ast_res.success and ast_res.gpu_used is False
ast_err = abs(float(ast_res.y[0, -1]) - exact)
assert ast_err < 1e-7
results["RHS_EXPR_CPU"] = {"success": True, "y_end": float(ast_res.y[0, -1]), "abs_err": ast_err}

# C ABI v2 capability, guard, work model, and built-in native solve_ivp_mosaic
caps = mosaic_ode.query_capabilities_v2(
    dimension=8, system_scope=0, regime=0, derivative_policy=0,
    is_autonomous=True, has_rhs=True, has_jacobian_dense=False, has_jacobian_banded=False,
    has_jvp=False, has_time_derivative=False, has_banded_structure=False, has_sparse_pattern=False,
    has_separable_fft=False, has_damped_rotation_carrier=False, has_events=False,
    max_dense_dimension=64, allow_matrix_free=False, replay_safe_callbacks=False,
    allow_gpu_cowork=False, request_dense_output=False, has_vector_atol=False,
    allow_window_escalation=False, allow_homotopy_escalation=False,
    allow_experimental_mass_matrix=False, allow_research_dae=False,
)
assert caps["status"] == 0 and caps["refusal"] == 0 and caps["primary_route"] == 0

guard_acc = mosaic_ode.moving_wrms_guard(
    np.array([1.0]), np.array([1.0]), np.array([0.0]),
    np.array([1e-5]), np.array([0.0]), np.array([1e-6]), 1e-4,
)
assert guard_acc["status"] == 0 and guard_acc["verdict"] == 0, guard_acc
guard = mosaic_ode.moving_wrms_guard(
    np.array([1.0]), np.array([1.0]), np.array([0.0]),
    np.array([0.1]), np.array([0.0]), np.array([1e-6]), 1e-4,
)
assert guard["status"] == 0 and guard["verdict"] == 1, guard

c_bb_dopri = mosaic_ode.solve_cpu_backbone(
    route="dopri5", rhs=rhs, t_span=(0.0, 1.0), y0=np.array([1.0]),
    derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
)
assert c_bb_dopri["success"] is True
assert abs(float(c_bb_dopri["y_end"][0]) - exact) < 1e-7

c_bb_rodas = mosaic_ode.solve_cpu_backbone(
    route="rodas5p_dense", rhs=rhs, t_span=(0.0, 1.0), y0=np.array([1.0]),
    jacobian=jac, autonomous=True, derivative_policy="provided_only", rtol=1e-9, atol=1e-11,
)
assert c_bb_rodas["success"] is True
assert abs(float(c_bb_rodas["y_end"][0]) - exact) < 1e-7

case0 = mosaic_ode.solve_ivp_mosaic(
    case_id=0, flags="B", rtol=1e-6, atol=1e-8, tau=1e-6,
    t_span=(0.0, 10.0), n_outputs=101,
)
assert case0["success"] is True and case0["gpu_used"] is False
assert case0["y"].shape == (101, 512) and np.all(np.isfinite(case0["y"]))
case0_sha = hashlib.sha256(np.ascontiguousarray(case0["y"], dtype=np.float64).tobytes()).hexdigest()

# Fail-closed negative API checks
neg_ok = True
try:
    mosaic_ode.solve_ivp(rhs, (0.0, 1.0), np.array([1.0]), method="DOPRI5", gpu="on")
    neg_ok = False
except ValueError:
    pass
try:
    mosaic_ode.solve_ivp(rhs, (0.0, 1.0), np.array([1.0]), method="DOPRI5", jac=jac, derivative_policy="FUNCTION_ONLY")
    neg_ok = False
except ValueError:
    pass
assert neg_ok

print(json.dumps({
    "python_version": sys.version.split()[0],
    "mosaic_ode_file": str(m_file),
    "weaveode_file": str(w_file),
    "native_file": str(n_file),
    "native_sha256": actual_native_sha,
    "project_name": mosaic_ode.__project_name__,
    "version": mosaic_ode.__version__,
    "runtime_deps": {
        "numpy": importlib.metadata.version("numpy"),
        "scipy": importlib.metadata.version("scipy"),
        "torch": importlib.metadata.version("torch"),
    },
    "public_api_solves": results,
    "c_abi_checks": {
        "query_capabilities_v2_status": caps["status"],
        "moving_wrms_guard_accept_verdict": guard_acc["verdict"],
        "moving_wrms_guard_reject_verdict": guard["verdict"],
        "solve_cpu_backbone_dopri5_y_end": float(c_bb_dopri["y_end"][0]),
        "solve_cpu_backbone_dopri5_abs_err": abs(float(c_bb_dopri["y_end"][0]) - exact),
        "solve_cpu_backbone_rodas5p_y_end": float(c_bb_rodas["y_end"][0]),
        "solve_cpu_backbone_rodas5p_abs_err": abs(float(c_bb_rodas["y_end"][0]) - exact),
        "solve_ivp_mosaic_case0_sha256": case0_sha,
        "solve_ivp_mosaic_case0_route": case0["route"],
        "solve_ivp_mosaic_case0_gate": case0.get("gate_decision", "not_reported"),
        "solve_ivp_mosaic_case0_y_final_norm": float(np.linalg.norm(case0["y"][-1])),
        "solve_ivp_mosaic_case0_accepted": int(case0["counters"]["accepted_steps"]),
        "negative_api_checks_passed": neg_ok,
    },
}))
"""
    env = base_env(tmpdir, pythonpath="")
    proc = run_cmd(
        [str(PY312_BIN), "-B", "-I", "-c", script, str(target_dir), str(ROOT), expected_native_sha],
        cwd=run_cwd,
        env=env,
        log_path=log_path,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _probe_host_module(python_bin: Path, module_name: str, env: dict[str, str], cwd: Path) -> dict[str, Any]:
    probe_code = (
        f"import json; "
        f"mod = __import__({module_name!r}); "
        f"print(json.dumps({{'installed': True, 'version': getattr(mod, '__version__', 'unknown')}}))"
    )
    proc = run_cmd([str(python_bin), "-B", "-I", "-c", probe_code], cwd=cwd, env=env, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        return json.loads(proc.stdout.strip().splitlines()[-1])
    last_line = (proc.stderr.strip().splitlines() or proc.stdout.strip().splitlines() or ["import failed"])[-1]
    return {"installed": False, "reason": last_line}


def run_native_abi_only_smoke(
    python_bin: Path,
    target_dir: Path,
    numpy_dir: Path,
    run_cwd: Path,
    expected_native_sha: str,
    tmpdir: Path,
    log_path: Path,
) -> dict[str, Any]:
    run_cwd.mkdir(parents=True, exist_ok=True)
    env = base_env(tmpdir, pythonpath="")
    host_torch = _probe_host_module(python_bin, "torch", env, run_cwd)
    host_scipy = _probe_host_module(python_bin, "scipy", env, run_cwd)
    script = r"""
import hashlib, importlib.util, json, math, pathlib, sys
target = pathlib.Path(sys.argv[1]).resolve()
numpy_dir = pathlib.Path(sys.argv[2]).resolve()
repo_root = pathlib.Path(sys.argv[3]).resolve()
expected_native_sha = sys.argv[4]

sys.path.insert(0, str(numpy_dir))

import numpy as np

so_matches = sorted((target / "weaveode").glob("_native*.so"))
assert len(so_matches) == 1, f"expected 1 _native*.so under {target / 'weaveode'}, got {so_matches}"
n_file = so_matches[0].resolve()
assert n_file.is_relative_to(target), f"_native shadowed: {n_file}"
assert str(repo_root) not in str(n_file)
actual_native_sha = hashlib.sha256(n_file.read_bytes()).hexdigest()
assert actual_native_sha == expected_native_sha, f"{actual_native_sha} != {expected_native_sha}"

spec = importlib.util.spec_from_file_location("_native", str(n_file))
assert spec is not None and spec.loader is not None
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)

exact = math.exp(-1.0)
def rhs(t, y): return -y
def jac(t, y): return np.array([[-1.0]], dtype=np.float64)

r_d = native.solve_cpu_backbone(
    route="dopri5", rhs=rhs, t_span=(0.0, 1.0), y0=np.array([1.0], dtype=np.float64),
    derivative_policy="forbidden", rtol=1e-9, atol=1e-11,
)
assert r_d["success"] is True
err_d = abs(float(r_d["y_end"][0]) - exact)
assert err_d < 1e-7

r_r = native.solve_cpu_backbone(
    route="rodas5p_dense", rhs=rhs, t_span=(0.0, 1.0), y0=np.array([1.0], dtype=np.float64),
    jacobian=jac, autonomous=True, derivative_policy="provided_only", rtol=1e-9, atol=1e-11,
)
assert r_r["success"] is True
err_r = abs(float(r_r["y_end"][0]) - exact)
assert err_r < 1e-7

print(json.dumps({
    "python_version": sys.version.split()[0],
    "python_executable": sys.executable,
    "numpy_version": np.__version__,
    "load_mode": "direct importlib.util.spec_from_file_location (bypasses weaveode/__init__.py -> torch)",
    "native_file": str(n_file),
    "native_sha256": actual_native_sha,
    "dopri5": {"success": True, "y_end": float(r_d["y_end"][0]), "abs_err": err_d},
    "rodas5p": {"success": True, "y_end": float(r_r["y_end"][0]), "abs_err": err_r},
}))
"""
    proc = run_cmd(
        [str(python_bin), "-B", "-I", "-c", script, str(target_dir), str(numpy_dir), str(ROOT), expected_native_sha],
        cwd=run_cwd,
        env=env,
        log_path=log_path,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    res["host_torch"] = host_torch
    res["host_scipy"] = host_scipy
    return res


def build_wheel_offline_alt_python(
    tag: str,
    python_bin: Path,
    stage_dir: Path,
    dist_dir: Path,
    numpy_dir: Path,
    setuptools_dir: Path,
    wheel_dir: Path,
    tmpdir: Path,
    log_path: Path,
) -> Path:
    build_env = base_env(
        tmpdir,
        pythonpath=f"{numpy_dir}:{setuptools_dir}:{wheel_dir}",
    )
    run_cmd(
        [
            str(python_bin),
            "-B",
            "setup.py",
            "build_ext",
            "-j",
            "2",
            "bdist_wheel",
            "--dist-dir",
            str(dist_dir),
        ],
        cwd=stage_dir,
        env=build_env,
        log_path=log_path,
    )
    matches = sorted(dist_dir.glob(f"mosaic_ode-*-{tag}-{tag}-*.whl"))
    if len(matches) != 1:
        raise RuntimeError(f"expected 1 wheel for {tag} in {dist_dir}, got {matches}")
    return matches[0]


def compile_stub_so(stub_dir: Path, name: str, c_source: str, env: dict[str, str], log_path: Path) -> Path:
    stub_dir.mkdir(parents=True, exist_ok=True)
    c_path = stub_dir / f"{name}.c"
    so_path = stub_dir / f"{name}.so"
    c_path.write_text(c_source, encoding="utf-8")
    run_cmd(
        ["gcc", "-shared", "-fPIC", f"-I{ROOT / 'include'}", str(c_path), "-o", str(so_path)],
        cwd=stub_dir,
        env=env,
        log_path=log_path,
    )
    return so_path


def run_companion_probe(
    target_dir: Path,
    run_cwd: Path,
    env_overrides: dict[str, str],
    mode: str,
    tmpdir: Path,
    log_path: Path,
    ref_case0_sha: str,
) -> dict[str, Any]:
    run_cwd.mkdir(parents=True, exist_ok=True)
    script = r"""
import hashlib, json, pathlib, sys
import numpy as np
target = pathlib.Path(sys.argv[1]).resolve()
mode = sys.argv[2]
ref_sha = sys.argv[3]
sys.path.insert(0, str(target))

import mosaic_ode
import weaveode._native as native
assert pathlib.Path(mosaic_ode.__file__).resolve().is_relative_to(target)

out = {"mode": mode}
if mode == "fast_relocated_r9_abstain":
    # Fresh process: verify R9 causal gate (flags="B", use_cold_gate=True) abstains pre-dlopen
    # when cost bounds are unset, via both native solve_ivp_mosaic and public solve_ivp.
    gated = mosaic_ode.solve_ivp_mosaic(
        case_id=0, flags="B", rtol=1e-6, atol=1e-8, tau=1e-6,
        t_span=(0.0, 10.0), n_outputs=101,
        use_cold_gate=True, has_cost_bounds=False, allow_gpu_cowork=True,
    )
    g_sha = hashlib.sha256(np.ascontiguousarray(gated["y"], dtype=np.float64).tobytes()).hexdigest()
    pub = mosaic_ode.solve_ivp(
        None, (0.0, 10.0), None, case_id=0, module_flags="B",
        rtol=1e-6, atol=1e-8, gpu="auto", use_cold_gate=True, cost_bounds=None,
    )
    p_sha = hashlib.sha256(np.ascontiguousarray(pub.y.T, dtype=np.float64).tobytes()).hexdigest()
    out["r9_pre_dlopen_abstain"] = {
        "success": bool(gated["success"]) and bool(pub.success),
        "gpu_used": bool(gated["gpu_used"]) or bool(pub.gpu_used),
        "companion_loaded": bool(gated["companion_loaded"]),
        "gate_decision": str(gated["gate_decision"]),
        "public_fallback_reason": str(pub.fallback_reason),
        "companion_load_ns": int(gated["component_ns"]["companion_load_ns"]),
        "matches_cpu_ref_sha": (g_sha == ref_sha) and (p_sha == ref_sha),
    }
elif mode.startswith("fast_"):
    st = mosaic_ode.companion_status()
    out["companion_status"] = st
    raw = mosaic_ode.solve_ivp_mosaic(
        case_id=0, flags="BG", rtol=1e-6, atol=1e-8, tau=1e-6,
        t_span=(0.0, 10.0), n_outputs=101,
        use_cold_gate=False, allow_gpu_cowork=True,
    )
    sha = hashlib.sha256(np.ascontiguousarray(raw["y"], dtype=np.float64).tobytes()).hexdigest()
    out["auto_solve"] = {
        "success": bool(raw["success"]),
        "gpu_used": bool(raw["gpu_used"]),
        "companion_loaded": bool(raw["companion_loaded"]),
        "gate_decision": str(raw["gate_decision"]),
        "fallbacks": int(raw["counters"]["fallbacks"]),
        "companion_load_ns": int(raw["component_ns"]["companion_load_ns"]),
        "matches_cpu_ref_sha": (sha == ref_sha),
        "y_sha256": sha,
    }
    if mode in ("fast_missing_env", "fast_missing_legacy_env", "fast_bad_abi", "fast_missing_sym", "fast_truncated_size", "fast_corrupt"):
        raised = False
        err_msg = ""
        try:
            mosaic_ode.solve_ivp(None, (0.0, 10.0), None, case_id=0, module_flags="BG", gpu="on")
        except RuntimeError as exc:
            raised = True
            err_msg = str(exc)
        out["gpu_on_refusal"] = {"raised_runtime_error": raised, "message": err_msg}
elif mode.startswith("nvrtc_"):
    auto = mosaic_ode.solve_ivp(
        None, (0.0, 1.0), np.array([1.0]), rhs_expr=["-y[0]"],
        method="DOPRI5", gpu="auto", rtol=1e-9, atol=1e-11,
    )
    out["auto_solve"] = {
        "success": bool(auto.success),
        "gpu_used": bool(auto.gpu_used),
        "coupling_mode": auto.coupling_mode,
        "fallback_reason": auto.fallback_reason,
        "y_end": float(auto.y[0, -1]),
    }
    raised = False
    err_msg = ""
    try:
        mosaic_ode.solve_ivp(
            None, (0.0, 1.0), np.array([1.0]), rhs_expr=["-y[0]"],
            method="DOPRI5", gpu="on", rtol=1e-9, atol=1e-11,
        )
    except RuntimeError as exc:
        raised = True
        err_msg = str(exc)
    out["gpu_on_refusal"] = {"raised_runtime_error": raised, "message": err_msg}
else:
    raise ValueError(mode)

print(json.dumps(out))
"""
    env = base_env(tmpdir, pythonpath="")
    env.update(env_overrides)
    proc = run_cmd(
        [str(PY312_BIN), "-B", "-I", "-c", script, str(target_dir), mode, ref_case0_sha],
        cwd=run_cwd,
        env=env,
        log_path=log_path,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_rollback_rehearsal(
    p11_wheel: Path,
    p11_native_sha: str,
    s01_wheel: Path,
    s01_native_sha: str,
    tmp_root: Path,
    logs_dir: Path,
) -> dict[str, Any]:
    rb_target = tmp_root / "rollback_target"
    rb_cwd = tmp_root / "run_cwd_rollback"
    env = base_env(tmp_root / "tmpdir", pythonpath="")

    # Step 1: Install P11 cp312 wheel
    install_wheel_offline(p11_wheel, rb_target, PY312_BIN, env, logs_dir / "rollback_01_install_p11.log")
    p11_step1 = run_cp312_smoke(rb_target, rb_cwd, p11_native_sha, tmp_root / "tmpdir", logs_dir / "rollback_01_smoke_p11.log")

    # Step 2: Replace with S01 cp312 wheel (clean rollback)
    install_wheel_offline(s01_wheel, rb_target, PY312_BIN, env, logs_dir / "rollback_02_install_s01.log")
    s01_step2 = run_cp312_smoke(rb_target, rb_cwd, s01_native_sha, tmp_root / "tmpdir", logs_dir / "rollback_02_smoke_s01.log")

    # Step 3: Re-upgrade back to P11 cp312 wheel
    install_wheel_offline(p11_wheel, rb_target, PY312_BIN, env, logs_dir / "rollback_03_reupgrade_p11.log")
    p11_step3 = run_cp312_smoke(rb_target, rb_cwd, p11_native_sha, tmp_root / "tmpdir", logs_dir / "rollback_03_smoke_p11.log")

    max_diff_rollback = 0.0
    for m in ("DOPRI5", "TSIT5", "RODAS5P", "BDF", "AUTO", "RHS_EXPR_CPU"):
        d = abs(p11_step1["public_api_solves"][m]["y_end"] - s01_step2["public_api_solves"][m]["y_end"])
        max_diff_rollback = max(max_diff_rollback, d)
    max_diff_reupgrade = 0.0
    for m in ("DOPRI5", "TSIT5", "RODAS5P", "BDF", "AUTO", "RHS_EXPR_CPU"):
        d = abs(p11_step1["public_api_solves"][m]["y_end"] - p11_step3["public_api_solves"][m]["y_end"])
        max_diff_reupgrade = max(max_diff_reupgrade, d)

    case0_sha_match_s01 = (
        p11_step1["c_abi_checks"]["solve_ivp_mosaic_case0_sha256"]
        == s01_step2["c_abi_checks"]["solve_ivp_mosaic_case0_sha256"]
    )
    case0_sha_match_reup = (
        p11_step1["c_abi_checks"]["solve_ivp_mosaic_case0_sha256"]
        == p11_step3["c_abi_checks"]["solve_ivp_mosaic_case0_sha256"]
    )
    ok = (
        p11_step1["native_sha256"] == p11_native_sha
        and s01_step2["native_sha256"] == s01_native_sha
        and p11_step3["native_sha256"] == p11_native_sha
        and max_diff_rollback == 0.0
        and max_diff_reupgrade == 0.0
        and case0_sha_match_s01
        and case0_sha_match_reup
    )
    return {
        "ok": ok,
        "s01_wheel_path": str(s01_wheel),
        "s01_wheel_sha256": sha256_file(s01_wheel),
        "s01_wheel_expected_sha256": S01_CP312_WHEEL_SHA256,
        "s01_native_sha256": s01_native_sha,
        "p11_native_sha256": p11_native_sha,
        "native_sha_changed_across_rollback": p11_native_sha != s01_native_sha,
        "max_abs_diff_p11_vs_s01": max_diff_rollback,
        "max_abs_diff_p11_vs_reupgrade": max_diff_reupgrade,
        "case0_sha256_match_s01": case0_sha_match_s01,
        "case0_sha256_match_reupgrade": case0_sha_match_reup,
        "p11_case0_sha256": p11_step1["c_abi_checks"]["solve_ivp_mosaic_case0_sha256"],
        "s01_case0_sha256": s01_step2["c_abi_checks"]["solve_ivp_mosaic_case0_sha256"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    out_dir: Path = args.out_dir.resolve()
    summary_path: Path = args.summary.resolve()
    dist_dir = out_dir / "dist"
    logs_dir = out_dir / "logs"
    tmp_root = out_dir / "tmp"
    tmpdir = tmp_root / "tmpdir"

    nvme_free_before = _disk_free_bytes(ROOT)
    hdd_free_before = _disk_free_bytes(out_dir.parent if not out_dir.exists() else out_dir)

    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    if logs_dir.exists():
        shutil.rmtree(logs_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    tmpdir.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    git_id = _git_identity()

    # Check pinned preserved artifacts up front.
    assert S01_CP312_WHEEL.is_file(), f"missing S01 wheel: {S01_CP312_WHEEL}"
    s01_wheel_sha = sha256_file(S01_CP312_WHEEL)
    assert s01_wheel_sha == S01_CP312_WHEEL_SHA256, f"S01 SHA mismatch: {s01_wheel_sha}"
    s01_info = inspect_wheel(S01_CP312_WHEEL)

    assert COMPANION_REF_SO.is_file(), f"missing P05/P06 companion .so: {COMPANION_REF_SO}"
    companion_sha = sha256_file(COMPANION_REF_SO)
    assert companion_sha == COMPANION_REF_SHA256, f"companion SHA mismatch: {companion_sha}"

    # Stage clean source tree on HDD (zero mutation of repo root, zero prebuilt .so).
    stage_rels = collect_stage_files(ROOT)
    expected_sources = parse_setup_sources(ROOT / "setup.py")
    expected_includes = parse_local_includes(ROOT, expected_sources)

    stage_cp312 = tmp_root / "src_stage_cp312"
    staged_hashes = stage_source_tree(ROOT, stage_cp312, stage_rels)
    candidate_sha256 = sha256_bytes(canonical_json_bytes(staged_hashes))

    env_build = base_env(tmpdir, pythonpath="")

    # 1. Build cp312 wheel and sdist from the same staged source tree.
    run_cmd(
        [
            str(PY312_BIN),
            "-B",
            "setup.py",
            "build_ext",
            "-j",
            "2",
            "bdist_wheel",
            "--dist-dir",
            str(dist_dir),
            "sdist",
            "--dist-dir",
            str(dist_dir),
        ],
        cwd=stage_cp312,
        env=env_build,
        log_path=logs_dir / "01_build_cp312_wheel_sdist.log",
    )
    cp312_wheel = dist_dir / "mosaic_ode-0.2.0a0-cp312-cp312-linux_x86_64.whl"
    sdist_path = dist_dir / "mosaic_ode-0.2.0a0.tar.gz"
    assert cp312_wheel.is_file() and sdist_path.is_file()
    cp312_info = inspect_wheel(cp312_wheel)
    sdist_info = inspect_sdist(sdist_path, expected_sources, expected_includes)

    # ELF check on cp312 native extension extracted from wheel.
    ext_dir = tmp_root / "elf_check"
    ext_dir.mkdir(parents=True, exist_ok=True)
    cp312_so_copy = ext_dir / Path(cp312_info["native_member"]).name
    with zipfile.ZipFile(cp312_wheel, "r") as zf:
        cp312_so_copy.write_bytes(zf.read(cp312_info["native_member"]))
    cp312_elf = inspect_elf(cp312_so_copy, env_build)
    assert cp312_elf["has_PyInit__native"] and not cp312_elf["forbidden_gpu_deps"]

    # 2. Out-of-tree cp312 wheel install & smoke.
    install_cp312 = tmp_root / "install_cp312"
    install_wheel_offline(cp312_wheel, install_cp312, PY312_BIN, env_build, logs_dir / "02_install_cp312.log")
    cp312_smoke = run_cp312_smoke(
        install_cp312, tmp_root / "run_cwd_cp312", cp312_info["native_sha256"], tmpdir, logs_dir / "02_smoke_cp312.log"
    )
    ref_case0_sha = cp312_smoke["c_abi_checks"]["solve_ivp_mosaic_case0_sha256"]

    # 3. Out-of-tree sdist rebuild & reproducibility comparison.
    sdist_unpack_root = tmp_root / "sdist_unpack"
    sdist_unpack_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(sdist_path, "r:gz") as tf:
        tf.extractall(sdist_unpack_root, filter="data")
    sdist_src_dir = sdist_unpack_root / "mosaic_ode-0.2.0a0"
    assert sdist_src_dir.is_dir()
    sdist_dist_dir = tmp_root / "sdist_dist"
    sdist_dist_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            str(PY312_BIN),
            "-B",
            "setup.py",
            "build_ext",
            "-j",
            "2",
            "bdist_wheel",
            "--dist-dir",
            str(sdist_dist_dir),
        ],
        cwd=sdist_src_dir,
        env=env_build,
        log_path=logs_dir / "03_build_from_sdist.log",
    )
    sdist_wheel = sdist_dist_dir / "mosaic_ode-0.2.0a0-cp312-cp312-linux_x86_64.whl"
    assert sdist_wheel.is_file()
    sdist_wheel_info = inspect_wheel(sdist_wheel)
    wheel_vs_sdist_delta = compare_wheel_members(
        cp312_info, sdist_wheel_info, tmp_root, cp312_wheel, sdist_wheel, env_build
    )
    install_sdist = tmp_root / "install_sdist"
    install_wheel_offline(sdist_wheel, install_sdist, PY312_BIN, env_build, logs_dir / "03_install_sdist.log")
    sdist_smoke = run_cp312_smoke(
        install_sdist, tmp_root / "run_cwd_sdist", sdist_wheel_info["native_sha256"], tmpdir, logs_dir / "03_smoke_sdist.log"
    )
    sdist_parity_max_diff = max(
        abs(cp312_smoke["public_api_solves"][m]["y_end"] - sdist_smoke["public_api_solves"][m]["y_end"])
        for m in ("DOPRI5", "TSIT5", "RODAS5P", "BDF", "AUTO", "RHS_EXPR_CPU")
    )
    sdist_case0_match = (
        ref_case0_sha == sdist_smoke["c_abi_checks"]["solve_ivp_mosaic_case0_sha256"]
    )
    sdist_ok = (
        sdist_info["setup_sources_all_present"]
        and sdist_info["parsed_includes_all_present"]
        and not sdist_info["forbidden_binaries"]
        and sdist_parity_max_diff == 0.0
        and sdist_case0_match
    )

    # 4. Multi-Python runtime matrix (3.11.18, 3.12.3, 3.13.7; never pooled).
    st_dir = _find_uv_archive("setuptools", "-py3-none-any")
    wh_dir = _find_uv_archive("wheel", "-py3-none-any")
    np311_dir = _find_uv_archive("numpy", "-cp311-cp311-")
    np313_dir = _find_uv_archive("numpy", "-cp313-cp313-")

    stage_cp311 = tmp_root / "src_stage_cp311"
    stage_source_tree(ROOT, stage_cp311, stage_rels)
    cp311_wheel = build_wheel_offline_alt_python(
        "cp311", PY311_BIN, stage_cp311, dist_dir, np311_dir, st_dir, wh_dir, tmpdir,
        logs_dir / "04_build_cp311.log",
    )
    cp311_info = inspect_wheel(cp311_wheel)
    install_cp311 = tmp_root / "install_cp311"
    install_wheel_offline(cp311_wheel, install_cp311, PY311_BIN, env_build, logs_dir / "04_install_cp311.log")
    cp311_smoke = run_native_abi_only_smoke(
        PY311_BIN, install_cp311, np311_dir, tmp_root / "run_cwd_cp311",
        cp311_info["native_sha256"], tmpdir, logs_dir / "04_smoke_cp311.log",
    )

    stage_cp313 = tmp_root / "src_stage_cp313"
    stage_source_tree(ROOT, stage_cp313, stage_rels)
    cp313_wheel = build_wheel_offline_alt_python(
        "cp313", PY313_BIN, stage_cp313, dist_dir, np313_dir, st_dir, wh_dir, tmpdir,
        logs_dir / "04_build_cp313.log",
    )
    cp313_info = inspect_wheel(cp313_wheel)
    install_cp313 = tmp_root / "install_cp313"
    install_wheel_offline(cp313_wheel, install_cp313, PY313_BIN, env_build, logs_dir / "04_install_cp313.log")
    cp313_smoke = run_native_abi_only_smoke(
        PY313_BIN, install_cp313, np313_dir, tmp_root / "run_cwd_cp313",
        cp313_info["native_sha256"], tmpdir, logs_dir / "04_smoke_cp313.log",
    )

    # 5. Optional companion .so missing, relocated, and ABI-conflict safe abstain.
    stub_dir = tmp_root / "stubs"
    reloc_dir = tmp_root / "relocated_companion"
    reloc_dir.mkdir(parents=True, exist_ok=True)
    reloc_so = reloc_dir / "libmosaic_cuda_fast.so"
    shutil.copy2(COMPANION_REF_SO, reloc_so)
    assert sha256_file(reloc_so) == COMPANION_REF_SHA256
    reloc_elf = inspect_elf(reloc_so, env_build)
    reloc_syms_ok = reloc_elf["all_symbols"] == EXPECTED_COMPANION_SYMBOLS and not [
        d for d in reloc_elf["needed"] if any(t in d.lower() for t in ("libtorch", "libnvrtc"))
    ]

    bad_abi_so = compile_stub_so(
        stub_dir,
        "libstub_bad_abi",
        (
            "#include <stdint.h>\n"
            '#include "mosaic_ode/companion_loader.hpp"\n'
            "static uint32_t stub_lib_abi(void) { return 999u; }\n"
            "mosaic_status mosaic_get_fast_cuda_api_v1(mosaic_fast_cuda_api_v1 *out) {\n"
            "    if (!out) return MOSAIC_INVALID_ARGUMENT;\n"
            "    out->abi_version = 999u;\n"
            "    out->struct_size = (uint32_t)sizeof(mosaic_fast_cuda_api_v1);\n"
            "    out->library_abi_version = stub_lib_abi;\n"
            "    return MOSAIC_OK;\n"
            "}\n"
        ),
        env_build,
        logs_dir / "05_compile_bad_abi.log",
    )
    missing_sym_so = compile_stub_so(
        stub_dir,
        "libstub_missing_sym",
        "int unrelated_symbol(void) { return 42; }\n",
        env_build,
        logs_dir / "05_compile_missing_sym.log",
    )
    trunc_size_so = compile_stub_so(
        stub_dir,
        "libstub_truncated_size",
        (
            "#include <stdint.h>\n"
            '#include "mosaic_ode/companion_loader.hpp"\n'
            "static uint32_t stub_lib_abi(void) { return MOSAIC_FAST_CUDA_ABI_VERSION; }\n"
            "static mosaic_status s_create(size_t m, mosaic_work_counters *w, void **h){(void)m;(void)w;(void)h;return MOSAIC_INTERNAL_ERROR;}\n"
            "static void s_destroy(void *h, mosaic_work_counters *w){(void)h;(void)w;}\n"
            "static int s_free(void *h){(void)h;return 0;}\n"
            "static mosaic_status s_sub(void *h,const mosaic_capabilities_result_v2 *c,size_t d,const double *v1,const double *w1,const double *v2,const double *w2,double win,uint64_t g,uint64_t *rem,mosaic_work_counters *wk,int *sub){(void)h;(void)c;(void)d;(void)v1;(void)w1;(void)v2;(void)w2;(void)win;(void)g;(void)rem;(void)wk;(void)sub;return MOSAIC_INTERNAL_ERROR;}\n"
            "static mosaic_status s_poll(void *h,uint64_t g,mosaic_work_counters *wk,int *r,int *reg,double *nr){(void)h;(void)g;(void)wk;(void)r;(void)reg;(void)nr;return MOSAIC_INTERNAL_ERROR;}\n"
            "static mosaic_status s_fin(void *h,mosaic_work_counters *wk){(void)h;(void)wk;return MOSAIC_INTERNAL_ERROR;}\n"
            "mosaic_status mosaic_get_fast_cuda_api_v1(mosaic_fast_cuda_api_v1 *out) {\n"
            "    if (!out) return MOSAIC_INVALID_ARGUMENT;\n"
            "    out->abi_version = MOSAIC_FAST_CUDA_ABI_VERSION;\n"
            "    out->struct_size = 8u;\n"
            "    out->library_abi_version = stub_lib_abi;\n"
            "    out->probe_create = s_create;\n"
            "    out->probe_destroy = s_destroy;\n"
            "    out->probe_has_free_slot = s_free;\n"
            "    out->probe_submit_jvp = s_sub;\n"
            "    out->probe_poll = s_poll;\n"
            "    out->probe_finish = s_fin;\n"
            "    return MOSAIC_OK;\n"
            "}\n"
        ),
        env_build,
        logs_dir / "05_compile_truncated_size.log",
    )
    corrupt_so = stub_dir / "libstub_corrupt.so"
    corrupt_so.write_bytes(b"not-a-valid-elf-companion")

    nvrtc_bad_abi_so = compile_stub_so(
        stub_dir,
        "libstub_nvrtc_bad_abi",
        (
            "#include <stdint.h>\n"
            '#include "mosaic_ode/nvrtc_fast_api.hpp"\n'
            "static uint32_t stub_nvrtc_abi(void) { return 999u; }\n"
            "mosaic_status mosaic_get_fast_cuda_nvrtc_api_v1(mosaic_fast_cuda_nvrtc_api_v1 *out) {\n"
            "    if (!out) return MOSAIC_INVALID_ARGUMENT;\n"
            "    out->abi_version = 999u;\n"
            "    out->struct_size = (uint32_t)sizeof(mosaic_fast_cuda_nvrtc_api_v1);\n"
            "    out->library_abi_version = stub_nvrtc_abi;\n"
            "    return MOSAIC_OK;\n"
            "}\n"
        ),
        env_build,
        logs_dir / "05_compile_nvrtc_bad_abi.log",
    )
    nvrtc_missing_sym_so = compile_stub_so(
        stub_dir,
        "libstub_nvrtc_missing_sym",
        "int unrelated_nvrtc_symbol(void) { return 7; }\n",
        env_build,
        logs_dir / "05_compile_nvrtc_missing_sym.log",
    )

    missing_path = str(stub_dir / "does_not_exist_libmosaic_cuda_fast.so")
    companion_tests = {
        "fast_missing_env": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_FAST_LIB": missing_path},
            "fast_missing_env", tmpdir, logs_dir / "05_fast_missing_env.log", ref_case0_sha,
        ),
        "fast_missing_legacy_env": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_LIB": missing_path},
            "fast_missing_legacy_env", tmpdir, logs_dir / "05_fast_missing_legacy_env.log", ref_case0_sha,
        ),
        "fast_relocated_valid": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_FAST_LIB": str(reloc_so)},
            "fast_relocated_valid", tmpdir, logs_dir / "05_fast_relocated_valid.log", ref_case0_sha,
        ),
        "fast_relocated_r9_abstain": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_FAST_LIB": str(reloc_so)},
            "fast_relocated_r9_abstain", tmpdir, logs_dir / "05_fast_relocated_r9_abstain.log", ref_case0_sha,
        ),
        "fast_bad_abi": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_FAST_LIB": str(bad_abi_so)},
            "fast_bad_abi", tmpdir, logs_dir / "05_fast_bad_abi.log", ref_case0_sha,
        ),
        "fast_missing_sym": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_FAST_LIB": str(missing_sym_so)},
            "fast_missing_sym", tmpdir, logs_dir / "05_fast_missing_sym.log", ref_case0_sha,
        ),
        "fast_truncated_size": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_FAST_LIB": str(trunc_size_so)},
            "fast_truncated_size", tmpdir, logs_dir / "05_fast_truncated_size.log", ref_case0_sha,
        ),
        "fast_corrupt": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_FAST_LIB": str(corrupt_so)},
            "fast_corrupt", tmpdir, logs_dir / "05_fast_corrupt.log", ref_case0_sha,
        ),
        "nvrtc_missing_env": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_NVRTC_LIB": str(stub_dir / "missing_nvrtc.so")},
            "nvrtc_missing_env", tmpdir, logs_dir / "05_nvrtc_missing_env.log", ref_case0_sha,
        ),
        "nvrtc_bad_abi": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_NVRTC_LIB": str(nvrtc_bad_abi_so)},
            "nvrtc_bad_abi", tmpdir, logs_dir / "05_nvrtc_bad_abi.log", ref_case0_sha,
        ),
        "nvrtc_missing_sym": run_companion_probe(
            install_cp312, tmp_root / "run_cwd_comp",
            {"MOSAIC_CUDA_NVRTC_LIB": str(nvrtc_missing_sym_so)},
            "nvrtc_missing_sym", tmpdir, logs_dir / "05_nvrtc_missing_sym.log", ref_case0_sha,
        ),
    }

    reloc_res = companion_tests["fast_relocated_valid"]
    r9_res = companion_tests["fast_relocated_r9_abstain"]
    origin_relocation_ok = bool(
        reloc_syms_ok
        and reloc_res["companion_status"]["loaded"] is True
        and reloc_res["companion_status"]["tier"] == "FastCuda"
        and reloc_res["companion_status"]["core_abi_version"] == 1
        and reloc_res["companion_status"]["has_pde_api"] is True
        and reloc_res["companion_status"]["has_vector_api"] is True
        and r9_res["r9_pre_dlopen_abstain"]["success"] is True
        and r9_res["r9_pre_dlopen_abstain"]["gpu_used"] is False
        and r9_res["r9_pre_dlopen_abstain"]["companion_loaded"] is False
        and r9_res["r9_pre_dlopen_abstain"]["gate_decision"] == "CpuAbstainUnknownCost"
        and r9_res["r9_pre_dlopen_abstain"]["public_fallback_reason"] == "CpuAbstainUnknownCost"
        and r9_res["r9_pre_dlopen_abstain"]["companion_load_ns"] == 0
        and r9_res["r9_pre_dlopen_abstain"]["matches_cpu_ref_sha"] is True
    )
    neg_fast_keys = (
        "fast_missing_env",
        "fast_missing_legacy_env",
        "fast_bad_abi",
        "fast_missing_sym",
        "fast_truncated_size",
        "fast_corrupt",
    )
    missing_fallback_ok = all(
        companion_tests[k]["companion_status"]["loaded"] is False
        and companion_tests[k]["companion_status"]["tier"] == "CpuOnly"
        and bool(companion_tests[k]["companion_status"]["last_error"])
        and companion_tests[k]["auto_solve"]["success"] is True
        and companion_tests[k]["auto_solve"]["gpu_used"] is False
        and companion_tests[k]["auto_solve"]["companion_loaded"] is False
        and companion_tests[k]["auto_solve"]["matches_cpu_ref_sha"] is True
        and companion_tests[k]["auto_solve"]["fallbacks"] >= 1
        and companion_tests[k]["gpu_on_refusal"]["raised_runtime_error"] is True
        for k in neg_fast_keys
    ) and all(
        companion_tests[k]["auto_solve"]["success"] is True
        and companion_tests[k]["auto_solve"]["gpu_used"] is False
        and companion_tests[k]["gpu_on_refusal"]["raised_runtime_error"] is True
        for k in ("nvrtc_missing_env", "nvrtc_bad_abi", "nvrtc_missing_sym")
    )

    # 6. Upgrade & S01 rollback rehearsal.
    rollback_res = run_rollback_rehearsal(
        cp312_wheel, cp312_info["native_sha256"],
        S01_CP312_WHEEL, s01_info["native_sha256"],
        tmp_root, logs_dir,
    )

    wheel_ok = bool(
        cp312_info["has_license_file"]
        and cp312_info["has_record_file"]
        and not cp312_info["companion_members"]
        and cp311_info["version"] == "0.2.0a0"
        and cp312_info["version"] == "0.2.0a0"
        and cp313_info["version"] == "0.2.0a0"
        and not cp311_info["companion_members"]
        and not cp313_info["companion_members"]
        and cp311_smoke["dopri5"]["success"]
        and cp311_smoke["rodas5p"]["success"]
        and cp313_smoke["dopri5"]["success"]
        and cp313_smoke["rodas5p"]["success"]
    )
    rollback_ok = bool(rollback_res["ok"])

    # Clean up unpacked temp dirs, venv/install targets, and build stages on HDD!
    tmp_size_before_cleanup = _dir_size_bytes(tmp_root)
    shutil.rmtree(tmp_root)
    assert not tmp_root.exists()

    dist_size_bytes = _dir_size_bytes(dist_dir)
    logs_size_bytes = _dir_size_bytes(logs_dir)
    nvme_free_after = _disk_free_bytes(ROOT)
    hdd_free_after = _disk_free_bytes(out_dir)

    # Record logs SHA-256 map.
    log_hashes = {
        f"logs/{p.name}": sha256_file(p)
        for p in sorted(logs_dir.iterdir())
        if p.is_file()
    }

    # 7. Emit package_manifest.json with distinct issuer for P02/P12 separation.
    manifest_outputs: dict[str, str] = {
        f"dist/{cp312_info['filename']}": cp312_info["sha256"],
        f"dist/{cp311_info['filename']}": cp311_info["sha256"],
        f"dist/{cp313_info['filename']}": cp313_info["sha256"],
        f"dist/{sdist_info['filename']}": sdist_info["sha256"],
        "s01_rollback_wheel": s01_wheel_sha,
        "cp312_native_so": cp312_info["native_sha256"],
        "cp311_native_so": cp311_info["native_sha256"],
        "cp313_native_so": cp313_info["native_sha256"],
        "s01_native_so": s01_info["native_sha256"],
        "sdist_rebuilt_native_so": sdist_wheel_info["native_sha256"],
        "relocated_companion_ref_so": companion_sha,
        "MANIFEST.in": sha256_file(ROOT / "MANIFEST.in"),
        "setup.py": sha256_file(ROOT / "setup.py"),
        "pyproject.toml": sha256_file(ROOT / "pyproject.toml"),
        "CMakeLists.txt": sha256_file(ROOT / "CMakeLists.txt"),
        "LICENSE": sha256_file(ROOT / "LICENSE"),
        "README.md": sha256_file(ROOT / "README.md"),
        "VERSION": sha256_file(ROOT / "VERSION"),
    }
    manifest_outputs.update(log_hashes)

    manifest_body: dict[str, Any] = {
        "schema_version": "mosaic-p11-package-manifest-v1",
        "plan_id": "MOSAIC-RECOVERY-20270101",
        "node_id": "P11",
        "issuer": PACKAGE_ISSUER,
        "receipt_sha256_formula": "sha256(canonical_json(manifest without receipt_sha256))",
        "source_commit": git_id["source_commit"],
        "source_tree": git_id["source_tree"],
        "candidate_sha256_formula": "sha256(canonical_json(sorted relative path -> sha256 map of staged package source files))",
        "candidate_sha256": candidate_sha256,
        "wheel_sha256": cp312_info["sha256"],
        "sdist_sha256": sdist_info["sha256"],
        "s01_rollback_wheel_sha256": s01_wheel_sha,
        "wheel_ok": wheel_ok,
        "sdist_ok": sdist_ok,
        "origin_relocation_ok": origin_relocation_ok,
        "missing_fallback_ok": missing_fallback_ok,
        "rollback_ok": rollback_ok,
        "cpu_profile_verified": bool(wheel_ok and sdist_ok and rollback_ok and missing_fallback_ok),
        "cold_gpu_acceleration_profile": "excluded_refuted_in_p08",
        "device_numerics_companion_ref": DEVICE_COMPANION_REF_NOTE,
        "release_eligible": False,
        "automatic_rc": False,
        "release_authority": False,
        "parent_receipts": PARENT_RECEIPTS,
        "inventory": {
            "package_name": "mosaic-ode",
            "version": "0.2.0a0",
            "license": "MIT",
            "license_file_sha256": sha256_file(ROOT / "LICENSE"),
            "python_requires": cp312_info["requires_python"],
            "install_requires": cp312_info["requires_dist"],
            "py312_venv_runtime": cp312_smoke["runtime_deps"],
            "abi_versions": {
                "MOSAIC_ODE_ABI_VERSION": 2,
                "MOSAIC_FAST_CUDA_ABI_VERSION": 1,
                "MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION": 1,
            },
            "companion_bundled_in_cpu_wheel": False,
            "companion_env_vars": {
                "fast_cuda": "MOSAIC_CUDA_FAST_LIB",
                "nvrtc": "MOSAIC_CUDA_NVRTC_LIB",
                "note": "MOSAIC_CUDA_LIB is NOT read by cpp/cowork/companion_loader.cpp; tested as negative fallback case.",
            },
        },
        "outputs": manifest_outputs,
    }
    manifest_body["receipt_sha256"] = sha256_bytes(canonical_json_bytes(manifest_body))
    manifest_path = out_dir / "package_manifest.json"
    manifest_file_sha = write_json(manifest_path, manifest_body)

    all_ok = bool(wheel_ok and sdist_ok and origin_relocation_ok and missing_fallback_ok and rollback_ok)
    summary: dict[str, Any] = {
        "id": "P11",
        "plan_id": "MOSAIC-RECOVERY-20270101",
        "status": "achieved" if all_ok else "failed",
        "source_commit": git_id["source_commit"],
        "source_tree": git_id["source_tree"],
        "git_status_short": git_id["git_status_short"],
        "parent_receipts": PARENT_RECEIPTS,
        "cpu_profile_verified": manifest_body["cpu_profile_verified"],
        "cold_gpu_acceleration_profile": "excluded_refuted_in_p08",
        "device_numerics_companion_ref": DEVICE_COMPANION_REF_NOTE,
        "release_eligible": False,
        "automatic_rc": False,
        "release_authority": False,
        "package_flags": {
            "wheel_ok": wheel_ok,
            "sdist_ok": sdist_ok,
            "origin_relocation_ok": origin_relocation_ok,
            "missing_fallback_ok": missing_fallback_ok,
            "rollback_ok": rollback_ok,
        },
        "package_manifest_path": str(manifest_path),
        "package_manifest_file_sha256": manifest_file_sha,
        "package_manifest_receipt_sha256": manifest_body["receipt_sha256"],
        "package_issuer": PACKAGE_ISSUER,
        "candidate_sha256": candidate_sha256,
        "staged_file_count": len(staged_hashes),
        "source_date_epoch": env_build["SOURCE_DATE_EPOCH"],
        "artifacts": {
            "cp312_wheel": {k: v for k, v in cp312_info.items() if k != "members"},
            "cp311_wheel": {k: v for k, v in cp311_info.items() if k != "members"},
            "cp313_wheel": {k: v for k, v in cp313_info.items() if k != "members"},
            "sdist": sdist_info,
            "s01_rollback_wheel": {k: v for k, v in s01_info.items() if k != "members"},
            "cp312_native_elf": {k: v for k, v in cp312_elf.items() if k != "all_symbols"},
            "relocated_companion_elf": {k: v for k, v in reloc_elf.items() if k != "exported_symbols_sample"},
        },
        "cp312_out_of_tree_smoke": cp312_smoke,
        "sdist_rebuild": {
            "rebuilt_wheel_sha256": sdist_wheel_info["sha256"],
            "rebuilt_native_sha256": sdist_wheel_info["native_sha256"],
            "reproducibility_delta": wheel_vs_sdist_delta,
            "smoke": sdist_smoke,
            "public_api_max_abs_diff_vs_wheel": sdist_parity_max_diff,
            "case0_sha256_match_vs_wheel": sdist_case0_match,
        },
        "multi_python_matrix": {
            "never_pooled": True,
            "cp311": {
                "runtime": "3.11.18",
                "interpreter": str(PY311_BIN),
                "build_deps_source": f"offline ~/.cache/uv (numpy {cp311_smoke['numpy_version']} cp311, setuptools 78.1.0, wheel 0.48.0)",
                "host_torch_installed": cp311_smoke["host_torch"]["installed"],
                "host_scipy_installed": cp311_smoke["host_scipy"]["installed"],
                "uv_cache_torch_note": "torch 2.16.0+cpu cp311 wheel cached in ~/.cache/uv; absent from system site-packages",
                "verification_scope": "offline bdist_wheel + isolated --target direct _native C-extension ABI DOPRI5 & RODAS5P",
                "wheel_sha256": cp311_info["sha256"],
                "native_sha256": cp311_info["native_sha256"],
                "smoke": cp311_smoke,
            },
            "cp312": {
                "runtime": "3.12.3",
                "interpreter": str(PY312_BIN),
                "build_deps_source": ".venv (numpy 2.5.4, scipy 1.18.1, torch 2.15.0+cu132, setuptools 78.1.0, wheel 0.48.0)",
                "host_torch_installed": True,
                "host_scipy_installed": True,
                "verification_scope": "full wheel + sdist + out-of-tree public API + C ABI + companion faults + S01 rollback",
                "wheel_sha256": cp312_info["sha256"],
                "native_sha256": cp312_info["native_sha256"],
                "smoke": {
                    "native_sha256": cp312_smoke["native_sha256"],
                    "public_api_solves": cp312_smoke["public_api_solves"],
                    "c_abi_checks": cp312_smoke["c_abi_checks"],
                },
            },
            "cp313": {
                "runtime": "3.13.7",
                "interpreter": str(PY313_BIN),
                "build_deps_source": f"offline ~/.cache/uv (numpy {cp313_smoke['numpy_version']} cp313, setuptools 78.1.0, wheel 0.48.0)",
                "host_torch_installed": cp313_smoke["host_torch"]["installed"],
                "host_scipy_installed": cp313_smoke["host_scipy"]["installed"],
                "uv_cache_torch_note": "torch 2.16.0+cpu cp313 wheel cached in ~/.cache/uv; absent from user site-packages",
                "verification_scope": "offline bdist_wheel + isolated --target direct _native C-extension ABI DOPRI5 & RODAS5P",
                "wheel_sha256": cp313_info["sha256"],
                "native_sha256": cp313_info["native_sha256"],
                "smoke": cp313_smoke,
            },
        },
        "companion_fault_tests": companion_tests,
        "rollback_rehearsal": rollback_res,
        "storage": {
            "out_dir": str(out_dir),
            "dist_size_bytes": dist_size_bytes,
            "logs_size_bytes": logs_size_bytes,
            "tmp_removed": True,
            "tmp_size_before_cleanup_bytes": tmp_size_before_cleanup,
            "nvme_free_before_bytes": nvme_free_before,
            "nvme_free_after_bytes": nvme_free_after,
            "hdd_free_before_bytes": hdd_free_before,
            "hdd_free_after_bytes": hdd_free_after,
        },
        "elapsed_seconds": round(time.monotonic() - t_start, 3),
        "notes": [
            "CPU-only packaging, compatibility, companion fault safety, and S01 rollback verified.",
            "Cold GPU acceleration profile is explicitly excluded_refuted_in_p08; P05/P06 pure sm_86 libmosaic_cuda_fast.so is NOT bundled in CPU wheels and its racecheck timeout remains disclosed.",
            "Standalone CPU success is NOT an automatic RC; P12 independent audit must emit a separate replay receipt with distinct issuer.",
            "Source tree note: cpp/cowork/companion_loader.cpp reads MOSAIC_CUDA_FAST_LIB and MOSAIC_CUDA_NVRTC_LIB (not MOSAIC_CUDA_LIB).",
            "S01 rollback compatibility note: S01 cp312 wheel (2026-12-30) predates P06 kwargs (allow_gpu_cowork, has_cost_bounds, emit_step_fingerprint) on _native.solve_ivp_mosaic; rollback parity checked using shared flags='B' call signature.",
            "R9 gate entry note: flags='BG' requests ExplicitModuleGpu (tested for fault-fallback), while flags='B' + use_cold_gate=True enters the R9 causal gate (verified CpuAbstainUnknownCost pre-dlopen with companion_load_ns=0 when cost bounds are unset).",
        ],
    }
    write_json(summary_path, summary)
    print(json.dumps({
        "status": summary["status"],
        "package_manifest_path": str(manifest_path),
        "package_manifest_file_sha256": manifest_file_sha,
        "package_manifest_receipt_sha256": manifest_body["receipt_sha256"],
        "wheel_cp312_sha256": cp312_info["sha256"],
        "wheel_cp311_sha256": cp311_info["sha256"],
        "wheel_cp313_sha256": cp313_info["sha256"],
        "sdist_sha256": sdist_info["sha256"],
        "s01_rollback_ok": rollback_ok,
        "elapsed_seconds": summary["elapsed_seconds"],
    }, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
