"""Tests for M10Q-N10 release decision, package verification, and closed-DAG invariants."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from tools.validate_mosaic_v10q import main as validate_v10q_main
from tools.validate_mosaic_v10q import validate

ROOT = Path(__file__).resolve().parents[1]
Q_ROOT = ROOT / "research" / "mosaic_v10q_qualification"
N10 = Q_ROOT / "N10"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_sha256_fields(obj, prefix=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, str) and "sha256" in key.lower():
                yield path, value
            else:
                yield from _iter_sha256_fields(value, path)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            yield from _iter_sha256_fields(item, f"{prefix}[{idx}]")


def _parse_sums(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[Path(name).name] = digest
    return out


def test_execution_state_dag_closed_and_valid():
    validate_v10q_main()
    dag = _load(ROOT / "docs" / "ssot" / "mosaic-v1.0q-qualification-20261226" / "DAG.json")
    state = _load(Q_ROOT / "EXECUTION_STATE.json")
    ready = validate(dag, state)
    assert ready == []
    assert state["dag_status"] == "DAG_CLOSED"
    assert state["ready_nodes"] == []
    assert state["next_node"] is None
    assert "release_decision" not in state["available_ports"]
    for i in range(1, 6):
        rec = state["nodes"][f"M10Q-N{i:02d}"]
        assert rec == {"execution_state": "completed", "outcome": "achieved"}
    assert state["nodes"]["M10Q-N06"] == {
        "execution_state": "completed",
        "outcome": "refuted_within_scope",
    }
    assert "cost_envelope" not in state["available_ports"]
    for i in range(7, 10):
        rec = state["nodes"][f"M10Q-N{i:02d}"]
        assert rec == {"execution_state": "blocked", "outcome": None}
    assert state["nodes"]["M10Q-N10"] == {
        "execution_state": "completed",
        "outcome": "qualified_limited",
    }


def test_release_decision_holds_and_matches_upstream_counts():
    state = _load(Q_ROOT / "EXECUTION_STATE.json")
    decision = _load(N10 / "RELEASE_DECISION.json")
    assert decision["plan_id"] == "MOSAIC-V10Q-QUALIFICATION-20261226"
    assert decision["node_id"] == "M10Q-N10"
    assert decision["release_decision"] == "HOLD"
    assert decision["production_eligible"] is False
    assert decision["historical_scoped_rc_preserved"] is True
    assert decision["historical_scoped_rc_inherited_as_production"] is False
    assert decision["no_tag_created"] is True
    assert decision["no_main_merge"] is True
    assert decision["no_package_published"] is True
    blocked = [k for k in ("M10Q-N06", "M10Q-N07", "M10Q-N08", "M10Q-N09") if state["nodes"][k]["outcome"] != "achieved"]
    assert blocked == ["M10Q-N06", "M10Q-N07", "M10Q-N08", "M10Q-N09"]
    assert decision["node_ledger"]["M10Q-N09"]["cold_360_processes_executed"] == 0

    n03 = _load(Q_ROOT / "N03" / "ORACLE_SUMMARY.json")
    n04 = _load(Q_ROOT / "N04" / "BATTERY.json")
    n05 = _load(Q_ROOT / "N05" / "DEVICE.json")
    n06 = _load(Q_ROOT / "N06" / "OVERLAP_CONTINUITY.json")
    n05_steps = sum(arm["audited_steps"] for arm in n05["step_oracle_gpu_replays"]["arms"].values())
    n05_fa = sum(arm["false_acceptances"] for arm in n05["step_oracle_gpu_replays"]["arms"].values())
    n06_steps = sum(case["stitched_oracle_steps"] for case in n06["cases"])
    n06_fa = sum(case["stitched_false_acceptances"] for case in n06["cases"])
    n07 = _load(Q_ROOT / "N07" / "FACTORIAL_DIAGNOSTIC_SHARED_HOST.json")

    cov = decision["step_oracle_verified_coverage"]
    assert cov["breakdown"]["M10Q-N03_controls"]["audited_steps"] == n03["total_normal_steps_audited"]
    assert cov["breakdown"]["M10Q-N04_battery_12"]["audited_steps"] == n04["total_audited_steps"]
    assert cov["breakdown"]["M10Q-N05_gpu_replays_9"]["audited_steps"] == n05_steps
    assert cov["breakdown"]["M10Q-N06_stitched_overlap_4"]["audited_steps"] == n06_steps
    assert cov["total_audited_accepted_steps"] == (
        n03["total_normal_steps_audited"] + n04["total_audited_steps"] + n05_steps + n06_steps
    )
    assert cov["total_false_acceptances"] == (
        n03["total_false_acceptances"] + n04["total_false_acceptances"] + n05_fa + n06_fa
    ) == 0
    n07_cov = cov["additional_n07_cal_factorial_and_fault_steps"]
    assert n07_cov["factorial_16_arms_steps"] == n07["total_audited_steps"] == 13703
    assert n07_cov["fault_injection_4_steps"] == n07["fault_injection_audited_steps"] == 3424
    assert n07_cov["false_acceptances"] == n07["total_false_acceptances"] == n07["fault_injection_false_acceptances"] == 0
    assert n07_cov["unauthorized_derivative_calls"] == n07["unauthorized_derivative_calls"] == 0
    assert cov["public_callback_unaudited_false_acceptances"] is None


def test_package_verification_hashes_and_logs_match():
    pkg = _load(N10 / "PACKAGE_VERIFICATION.json")
    decision = _load(N10 / "RELEASE_DECISION.json")
    src_commit = (N10 / "SOURCE_COMMIT").read_text(encoding="utf-8").strip()
    assert pkg["source_commit"] == src_commit == decision["packaged_source_commit"]
    assert pkg["source_tree"] == decision["packaged_source_tree"]
    assert pkg["version"] == (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert pkg["source_archive"]["source_zip_identical_across_cpu_and_gpu"] is True
    assert pkg["source_archive"]["bundle_recovery_clone_verified"] is True

    bad_hex = [(p, v) for p, v in _iter_sha256_fields(pkg) if not HEX64_RE.match(v)]
    assert bad_hex == [], f"invalid SHA-256 hex fields: {bad_hex}"

    cpu_sums = _parse_sums(N10 / "logs" / "pkg_cpu_cp312.sha256")
    gpu_sums = _parse_sums(N10 / "logs" / "pkg_gpu_cp312.sha256")
    cp311_sums = _parse_sums(N10 / "logs" / "cp311_wheel.sha256")
    cp313_sums = _parse_sums(N10 / "logs" / "cp313_wheel.sha256")
    src_commit_sha = hashlib.sha256((N10 / "SOURCE_COMMIT").read_bytes()).hexdigest()

    assert pkg["source_archive"]["source_commit_file_sha256"] == src_commit_sha
    assert cpu_sums["SOURCE_COMMIT"] == gpu_sums["SOURCE_COMMIT"] == src_commit_sha
    assert cpu_sums["source.zip"] == gpu_sums["source.zip"] == pkg["source_archive"]["source_zip_sha256"]
    assert cpu_sums["source.bundle"] == pkg["source_archive"]["cpu_source_bundle_sha256"]
    assert gpu_sums["source.bundle"] == pkg["source_archive"]["gpu_source_bundle_sha256"]
    assert cpu_sums[pkg["wheels"]["cp312_cpu"]["filename"]] == pkg["wheels"]["cp312_cpu"]["sha256"]
    assert gpu_sums[pkg["wheels"]["cp312_gpu"]["filename"]] == pkg["wheels"]["cp312_gpu"]["sha256"]
    assert cp311_sums[pkg["wheels"]["cp311_cpu"]["filename"]] == pkg["wheels"]["cp311_cpu"]["sha256"]
    assert cp313_sums[pkg["wheels"]["cp313_cpu"]["filename"]] == pkg["wheels"]["cp313_cpu"]["sha256"]

    assert pkg["wheels"]["cp312_cpu"]["companion_count"] == 0
    assert pkg["wheels"]["cp312_cpu"]["lifecycle_result"]["import_env_mutated"] is False
    assert pkg["wheels"]["cp312_gpu"]["lifecycle_result"]["import_env_mutated"] is False
    assert pkg["wheels"]["cp312_gpu"]["lifecycle_result"]["mosaic_gpu_arena_probe_rc"] == 0
    assert pkg["wheels"]["cp312_gpu"]["lifecycle_result"]["stale_companions_after_uninstall"] == 0
    assert pkg["wheels"]["cp312_gpu"]["so_members"]["mosaic_ode/libmosaic_cuda_fast.so"]["libtorch_needed"] is False
    assert pkg["wheels"]["cp312_gpu"]["so_members"]["mosaic_ode/libmosaic_nvrtc_fast.so"]["libtorch_needed"] is False
    assert pkg["wheels"]["cp312_gpu"]["so_members"]["mosaic_ode/libmosaic_cuda_fast.so"]["exported_symbol_count"] == 4
    assert pkg["wheels"]["cp312_gpu"]["so_members"]["mosaic_ode/libmosaic_nvrtc_fast.so"]["exported_symbol_count"] == 1
    assert pkg["wheels"]["cp312_gpu"]["so_members"]["mosaic_ode/libmosaic_gpu.so"]["required_symbol_present"] == "mosaic_gpu_arena_probe"


def test_source_identity_matches_packaged_commit():
    pkg = _load(N10 / "PACKAGE_VERIFICATION.json")
    src_commit = (N10 / "SOURCE_COMMIT").read_text(encoding="utf-8").strip()
    has_commit = subprocess.run(
        ["git", "cat-file", "-e", f"{src_commit}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
    ).returncode == 0
    if not has_commit:
        is_shallow = subprocess.check_output(
            ["git", "rev-parse", "--is-shallow-repository"],
            cwd=ROOT,
            text=True,
        ).strip()
        if is_shallow == "true":
            pytest.skip(f"shallow checkout does not contain packaged commit {src_commit}")
        raise AssertionError(f"full checkout missing packaged commit {src_commit}")

    tree = subprocess.check_output(["git", "rev-parse", f"{src_commit}^{{tree}}"], cwd=ROOT, text=True).strip()
    assert tree == pkg["source_tree"]
    # The closed Q package only claims identity up to its recorded closeout.
    # A descendant must not inherit publication approval from this historical test.
    closeout = "465c5d9d41bb599771f9eb70c1dee32db7ae8dc6"
    subprocess.run(["git","merge-base","--is-ancestor",src_commit,closeout],cwd=ROOT,check=True)
    subprocess.run(["git","merge-base","--is-ancestor",closeout,"HEAD"],cwd=ROOT,check=True)
    assert _load(N10 / "NODE_CLOSEOUT.json")["production_eligible"] is False
    diff = subprocess.check_output(
        [
            "git",
            "diff",
            src_commit,
            closeout,
            "--",
            "src/",
            "include/",
            "cpp/",
            "cuda/",
            "benchmarks/",
            "CMakeLists.txt",
            "setup.py",
            "pyproject.toml",
            "VERSION",
            "README.md",
            "CHANGELOG.md",
            ".github/",
            "scripts/",
        ],
        cwd=ROOT,
        text=True,
    )
    assert diff == "", f"packaged code/doc files changed since {src_commit}:\n{diff}"


def test_n10_sha256sums_cover_all_files_and_closeout_verify():
    closeout = _load(N10 / "NODE_CLOSEOUT.json")
    assert closeout["plan_id"] == "MOSAIC-V10Q-QUALIFICATION-20261226"
    assert closeout["node_id"] == "M10Q-N10"
    assert closeout["execution_state"] == "completed"
    assert closeout["outcome"] == "qualified_limited"
    assert closeout["release_decision"] == "HOLD"
    uuid_re = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    assert uuid_re.match(closeout["c9_auditor_id"])
    assert closeout["c9_auditor_id"] in (N10 / "C9_REVIEW.md").read_text(encoding="utf-8")
    assert "602ca416-84b6-49ea-8bc8-89b6aee9d187" in closeout["c9_prior_auditor_ids"]
    assert "f5e57082-5321-430a-893b-33ff0fc7997f" in closeout["c9_prior_auditor_ids"]
    assert "28e07a06-df33-43ed-991c-3c3fb76762f7" in closeout["c9_prior_auditor_ids"]
    assert "96548e8d-c87e-48ac-8e05-b31037bd0d45" in closeout["c9_prior_auditor_ids"]
    assert "601507ae-a91a-40f3-b10f-f87b16a2ce2f" in closeout["c9_prior_auditor_ids"]
    assert closeout["c9_verdict"] in ("PASS", "PASS_WITH_MINOR_NOTES")
    assert closeout["c9_open_critical_high"] == 0
    assert closeout["c9_open_medium"] == 0

    sums_path = N10 / "SHA256SUMS"
    recorded = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            expected, rel = line.split(maxsplit=1)
            assert HEX64_RE.match(expected), f"invalid hash for {rel}"
            recorded[rel] = expected
            actual = hashlib.sha256((N10 / rel).read_bytes()).hexdigest()
            assert actual == expected, f"checksum mismatch for {rel}"

    on_disk = {
        p.relative_to(N10).as_posix()
        for p in N10.rglob("*")
        if p.is_file() and p != sums_path
    }
    assert set(recorded) == on_disk, f"SHA256SUMS coverage mismatch: diff={set(recorded) ^ on_disk}"
