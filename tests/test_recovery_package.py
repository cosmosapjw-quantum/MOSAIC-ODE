"""Tests for P11 MANIFEST.in completeness, package manifest schema, P02 receipt compatibility, and PACKAGE.json invariants."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.run_recovery_package import (
    COMPANION_REF_SHA256,
    S01_CP312_WHEEL_SHA256,
    canonical_json_bytes,
    parse_local_includes,
    parse_setup_sources,
    sha256_bytes,
    sha256_file,
)
from tools import replay_recovery_evidence as rev

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_IN = ROOT / "MANIFEST.in"
PKG_MANIFEST = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P11/package_manifest.json")
PACKAGE_JSON = ROOT / "research/production_recovery_20270101/P11/PACKAGE.json"


def _strict_load(path: Path) -> dict:
    def _unique(pairs: list[tuple[str, object]]) -> dict:
        obj = dict(pairs)
        assert len(obj) == len(pairs), f"duplicate JSON key in {path}"
        return obj

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    json.dumps(data, allow_nan=False)
    assert isinstance(data, dict)
    return data


def test_manifest_in_covers_setup_sources_headers_and_metadata() -> None:
    assert MANIFEST_IN.is_file()
    lines = [line.strip() for line in MANIFEST_IN.read_text(encoding="utf-8").splitlines() if line.strip()]
    for req in (
        "include CMakeLists.txt",
        "include LICENSE",
        "include README.md",
        "include VERSION",
        "include pyproject.toml",
        "include setup.py",
        "recursive-include include/mosaic_ode *.h *.hpp",
        "recursive-include include/weaveode *.h *.hpp",
        "recursive-include cpp *.cpp *.h *.hpp",
    ):
        assert req in lines, f"missing MANIFEST.in directive: {req}"
    assert any(line.startswith("global-exclude") and "*.so" in line for line in lines)

    sources = parse_setup_sources(ROOT / "setup.py")
    for src in sources:
        assert src.startswith("cpp/") and src.endswith(".cpp"), src
        assert (ROOT / src).is_file(), f"missing source: {src}"

    includes = parse_local_includes(ROOT, sources)
    assert "include/mosaic_ode/c_api.h" in includes
    assert "include/mosaic_ode/companion_loader.hpp" in includes
    assert "include/weaveode/c_api.h" in includes
    for inc in includes:
        assert inc.startswith(("include/mosaic_ode/", "include/weaveode/")), inc
        assert inc.endswith((".h", ".hpp")), inc
        assert (ROOT / inc).is_file(), f"missing header: {inc}"


def test_package_manifest_schema_and_p02_distinct_issuer_guard() -> None:
    archived = ROOT / "tests/fixtures/recovery/package_manifest.json"
    assert sha256_file(archived) == _strict_load(PACKAGE_JSON)["package_manifest_file_sha256"]
    pkg = _strict_load(archived)
    assert pkg["issuer"] == "mosaic-p11-packager"
    assert pkg["s01_rollback_wheel_sha256"] == S01_CP312_WHEEL_SHA256
    assert pkg["cold_gpu_acceleration_profile"] == "excluded_refuted_in_p08"
    assert pkg["cold_gpu_acceleration_profile"] != "certified"
    assert pkg["cpu_profile_verified"] is True
    assert pkg["release_eligible"] is False
    assert pkg["automatic_rc"] is False
    assert pkg["release_authority"] is False
    assert pkg["inventory"]["companion_bundled_in_cpu_wheel"] is False

    # Verify deterministic receipt_sha256 formula.
    body = {k: v for k, v in pkg.items() if k != "receipt_sha256"}
    assert pkg["receipt_sha256"] == sha256_bytes(canonical_json_bytes(body))

    # Every declared output hash must be valid lowercase 64-hex.
    outputs = pkg["outputs"]
    assert isinstance(outputs, dict) and outputs
    for k, v in outputs.items():
        assert isinstance(k, str) and k
        assert isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
    assert outputs["relocated_companion_ref_so"] == COMPANION_REF_SHA256
    assert outputs["s01_rollback_wheel"] == S01_CP312_WHEEL_SHA256

    # Verify P02 verify_package_receipt compatibility: synthetic P12 replay with distinct issuer passes
    # (dict mode with require_package_file_sha256=True AND file mode).
    canon_pkg_sha = hashlib.sha256(canonical_json_bytes(pkg)).hexdigest()
    rep_dict = {
        "synthetic": True,
        "issuer": "mosaic-p12-independent-auditor",
        "receipt_sha256": "a" * 64,
        "package_receipt_sha256": pkg["receipt_sha256"],
        "package_file_sha256": canon_pkg_sha,
        "candidate_sha256": pkg["candidate_sha256"],
        "wheel_sha256": pkg["wheel_sha256"],
        "sdist_sha256": pkg["sdist_sha256"],
        "accepted_steps": 136,
        "audited_steps": 136,
        "false_acceptances": 0,
        "outputs": {"P01": "1" * 64, "P02": "2" * 64, "P03": "3" * 64},
    }
    res_ok = rev.verify_package_receipt(pkg, rep_dict, require_package_file_sha256=True)
    assert res_ok["passed"] is True, res_ok["errors"]
    assert res_ok["distinct_issuer"] is True
    assert res_ok["distinct_receipt_hash"] is True
    assert res_ok["release_eligible"] is False
    assert res_ok["synthetic_only"] is True

    # Self-attestation (same issuer or obfuscated issuer) must be rejected by P02.
    rep_same = copy.deepcopy(rep_dict)
    rep_same["issuer"] = "MOSAIC-P11-PACKAGER"
    res_same = rev.verify_package_receipt(pkg, rep_same, require_package_file_sha256=True)
    assert res_same["passed"] is False
    assert "self_attestation" in {e["code"] for e in res_same["errors"]}

    # Stale package_file_sha256 must be rejected.
    rep_stale = copy.deepcopy(rep_dict)
    rep_stale["package_file_sha256"] = "0" * 64
    res_stale = rev.verify_package_receipt(pkg, rep_stale, require_package_file_sha256=True)
    assert res_stale["passed"] is False
    assert "unbound_package_file" in {e["code"] for e in res_stale["errors"]}


def test_installed_p11_inventory() -> None:
    if not PKG_MANIFEST.parent.exists():
        pytest.skip(f"P11 artifact directory not mounted: {PKG_MANIFEST.parent}")
    assert PKG_MANIFEST.is_file(), f"missing P11 manifest: {PKG_MANIFEST}"
    assert PKG_MANIFEST.read_bytes() == (ROOT / "tests/fixtures/recovery/package_manifest.json").read_bytes()
    for rel, expected_sha in _strict_load(PKG_MANIFEST)["outputs"].items():
        if rel.startswith(("dist/", "logs/")):
            fp = PKG_MANIFEST.parent / rel
            assert fp.is_file(), f"missing HDD artifact: {fp}"
            assert sha256_file(fp) == expected_sha, f"digest mismatch for {fp}"


def test_package_json_invariants_and_no_cross_runtime_pooling() -> None:
    if not PACKAGE_JSON.is_file():
        pytest.skip(f"P11 PACKAGE.json not yet generated: {PACKAGE_JSON}")
    data = _strict_load(PACKAGE_JSON)
    assert data["id"] == "P11"
    assert data["status"] == "achieved"
    assert data["cpu_profile_verified"] is True
    assert data["cold_gpu_acceleration_profile"] == "excluded_refuted_in_p08"
    assert data["cold_gpu_acceleration_profile"] != "certified"
    assert data["release_eligible"] is False
    assert data["automatic_rc"] is False
    assert data["release_authority"] is False

    flags = data["package_flags"]
    for key in ("wheel_ok", "sdist_ok", "origin_relocation_ok", "missing_fallback_ok", "rollback_ok"):
        assert flags[key] is True, key

    # Confirm package_manifest.json on disk matches recorded file & receipt digests.
    mp = Path(data["package_manifest_path"])
    archived = ROOT / "tests/fixtures/recovery/package_manifest.json"
    assert sha256_file(archived) == data["package_manifest_file_sha256"]
    assert _strict_load(archived)["receipt_sha256"] == data["package_manifest_receipt_sha256"]
    if mp.exists():
        assert mp.read_bytes() == archived.read_bytes()

    # Confirm S01 rollback SHA match and exact numeric parity.
    rb = data["rollback_rehearsal"]
    assert rb["ok"] is True
    assert rb["s01_wheel_sha256"] == S01_CP312_WHEEL_SHA256
    assert rb["max_abs_diff_p11_vs_s01"] == 0.0
    assert rb["case0_sha256_match_s01"] is True

    # Confirm multi-Python rows are never pooled and report host torch honestly.
    mpm = data["multi_python_matrix"]
    assert mpm["never_pooled"] is True
    assert mpm["cp311"]["runtime"] == "3.11.18"
    assert mpm["cp312"]["runtime"] == "3.12.3"
    assert mpm["cp313"]["runtime"] == "3.13.7"
    assert mpm["cp311"]["host_torch_installed"] is False
    assert mpm["cp313"]["host_torch_installed"] is False
    assert mpm["cp312"]["host_torch_installed"] is True

    # Confirm temporary unpacked venv/install dirs were cleaned up.
    assert data["storage"]["tmp_removed"] is True
    assert not (mp.parent / "tmp").exists()
