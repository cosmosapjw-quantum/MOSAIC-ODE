"""Cold, calibration-only regressions. The test companion cannot run a GPU kernel."""
from pathlib import Path
import json
import subprocess

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build-verify/mosaic_cohort_cowork_v10p"


@pytest.fixture(scope="module")
def stub(tmp_path_factory):
    lib = tmp_path_factory.mktemp("s06") / "failure.so"
    subprocess.run(["c++", "-std=c++20", "-fPIC", "-shared", "-Iinclude",
                    "tests/cpp/s06_failure_companion.cpp", "-o", lib], cwd=ROOT, check=True)
    return str(lib)


def arm(*extra, cid=3, method="DOPRI5_DENSE", label="B", ok=True):
    if not BIN.exists():
        pytest.skip("build the optional mosaic_cohort_cowork_v10p target")
    p = subprocess.run([BIN, "--cal-case", str(cid), "--route", method, "--arm", label,
                        "--phase", "cold", "--rtol", "1e-8", "--atol", "1e-10", *extra],
                       capture_output=True, timeout=30)
    if not ok:
        assert p.returncode != 0
        return
    assert p.returncode == 0, p.stderr
    m = json.loads(p.stderr)
    assert m["success"] and not m["gpu"] and m["launch_count"] == 0
    return m, np.frombuffer(p.stdout, np.float64)


def test_missing_companion_is_not_a_slow_device(tmp_path):
    m, y = arm("--cold-mode", "overlap-cowork", "--lib", str(tmp_path/"absent.so"))
    assert m["kernel_family"] == "init_failed_cpu_completed"
    assert m["fallback_triggered"] == m["gpu_error_fallbacks"] == m["counters"]["fallbacks"] == 1
    assert not m["companion_loaded"] and not m["handoff_occurred"]
    assert np.array_equal(y, arm(label="A")[1])


@pytest.mark.parametrize("prefix", [0, 1, 11])
def test_shadow_fixes_prefix_only_in_audit(tmp_path, stub, prefix):
    base = ["--cold-mode", "overlap-cowork", "--lib", stub, "--test-inject-gpu-suffix-fail"]
    path = tmp_path / "shadow.jsonl"
    arm(*base, "--audit-prefix", str(prefix), ok=False)
    m, y = arm(*base, "--audit-ledger", str(path), "--audit-prefix", str(prefix))
    assert m["audit_prefix"] == prefix and m["handoff_occurred"] is bool(prefix)
    assert m["cpu_prefix_steps"] == (prefix or m["counters"]["accepted_steps"])
    assert m["fallback_triggered"] == int(bool(prefix))
    assert np.array_equal(y, arm(label="A")[1])
    assert len(path.read_text().splitlines()) == m["counters"]["accepted_steps"]
    arm(*base, "--audit-ledger", str(path), "--audit-prefix", "99999", ok=False)


@pytest.mark.parametrize("cid,dof", [(2, 72), (3, 153)])
@pytest.mark.parametrize("method", ["DOPRI5_DENSE", "TSIT5_DENSE"])
def test_full_lift_and_both_cpu_arms(cid, dof, method):
    full, y = arm(cid=cid, method=method, label="A")
    a, ya = arm("--s06-orbits", cid=cid, method=method, label="A")
    b, yb = arm("--s06-orbits", "--cold-mode", "cpu-abstain", cid=cid, method=method)
    assert a["orbit_dof"] == b["orbit_dof"] == dof
    assert full["orbit_dof"] == 0
    assert a["counters"]["accepted_steps"] == full["counters"]["accepted_steps"]
    np.testing.assert_array_equal(ya, yb)
    np.testing.assert_allclose(ya, y, rtol=0, atol=1e-10)
    arm("--s06-orbits", "--cold-mode", "overlap-cowork", cid=cid, method=method, ok=False)


def test_orbit_preconditions(tmp_path):
    exe = tmp_path / "orbit"
    subprocess.run(["c++", "-std=c++20", "-Iinclude", "-Ibenchmarks",
                    "tests/cpp/test_s06_orbits.cpp", "-o", exe], cwd=ROOT, check=True)
    subprocess.run([exe], check=True)


@pytest.mark.parametrize("mode", ["serial-gpu", "overlap-cowork"])
def test_discarded_work_cannot_change_the_trajectory_digest(stub, tmp_path, mode):
    if not BIN.exists():
        pytest.skip("build the optional mosaic_cohort_cowork_v10p target")
    path = tmp_path / "failed_gpu.jsonl"
    opts = ["--audit-prefix", "1"] if mode == "overlap-cowork" else []
    p = subprocess.run([BIN, "--cal-case", "3", "--route", "DOPRI5_DENSE", "--arm", "B",
                        "--phase", "cold", "--rtol", "1e-8", "--atol", "1e-10",
                        "--cold-mode", mode, "--lib", stub, "--audit-ledger", path, *opts],
                       check=True, capture_output=True, timeout=30)
    m = json.loads(p.stderr)
    full, y = arm(label="A")
    assert np.array_equal(np.frombuffer(p.stdout, np.float64), y)
    assert m["traj_sha256"] == full["traj_sha256"]
    assert m["discarded_gpu_steps"] == 3 and not m["gpu"]
    assert m["total_work_accepted_steps"] == len(path.read_text().splitlines()) + 3
    assert m["counters"]["accepted_steps"] == full["counters"]["accepted_steps"]


def test_actual_wrms_step(tmp_path):
    exe = tmp_path / "norm"
    core = BIN.parent / "libweaveode_core.a"
    if not core.exists():
        core = ROOT / "build/libweaveode_core.a"
    if not core.exists():
        pytest.skip("build the static CPU core")
    subprocess.run(["c++", "-std=c++20", "-Iinclude", "tests/cpp/test_s06_wrms.cpp",
                    core, "-ldl", "-o", exe], cwd=ROOT, check=True)
    subprocess.run([exe], check=True)


def test_orbit_stage_payload_and_dense_outputs(tmp_path):
    from benchmarks.s06_ledger import lift_and_check
    from benchmarks.step_oracle import replay_step_ledger, gray_scott_2d_rhs

    path = tmp_path / "proof.f64"
    args = ["--s06-audit-f64", str(path), "--s06-orbits"]
    m, y = arm(*args, cid=2, label="A")
    y = y.reshape((101, -1))
    c = dict(cal_case=2, dim=512, route="DOPRI5_DENSE", rtol=1e-8, atol=1e-10)
    count = m["counters"]["accepted_steps"]
    def load():
        return lift_and_check(path, c, 72, count, y, np.arange(101.))
    rows = load()
    rhs = lambda t, u: gray_scott_2d_rhs(t, u, side=16)
    assert replay_step_ledger(rows, rhs=rhs, expected_accept_count=count, require_stages=True)["passed"]
    rows[0]["stages"][0] += 1.
    assert not replay_step_ledger(rows, rhs=rhs, expected_accept_count=count, require_stages=True)["passed"]
    with pytest.raises(ValueError):
        lift_and_check(path, c, 72, count, y + np.eye(101, 512), np.arange(101.))
    raw = np.fromfile(path).reshape(count, -1)
    raw[:, 9] = 0.
    raw.tofile(path)
    with pytest.raises(ValueError, match="WRMS"):
        load()
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        load()
