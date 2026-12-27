import zipfile
from pathlib import Path

import pytest

from scripts.backup import backup


def test_verified_latest_and_rollback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = Path("backups/latest.zip")
    raw = Path("measurement.json")
    raw.write_text('{"value":1}')
    source = Path("solver.py")
    source.write_text("first")
    files = [raw, source]
    backup(out, files)
    initial = out.stat()
    backup(out, files)
    assert initial.st_ino == out.stat().st_ino
    with pytest.raises(ValueError):
        backup(out, [source])
    with pytest.raises(ValueError):
        backup(out, files + [out])
    assert initial.st_ino == out.stat().st_ino
    source.write_text("second")
    backup(out, files)
    with zipfile.ZipFile(out) as z:
        assert z.read("solver.py") == b"second"
        assert z.read("measurement.json") == raw.read_bytes()
        assert not any(n.endswith(".zip") for n in z.namelist())
    assert list(out.parent.glob("*.zip")) == [out]


def test_exclusions_symlink_parent_and_fallback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "no-home")
    src = Path("ok.py")
    src.write_text("ok = True\n")
    out = Path("backups/latest.zip")
    backup(out, [src])
    with zipfile.ZipFile(out) as z:
        assert z.read("ok.py") == b"ok = True\n"
    for bad_name in (".env.local", ".netrc", "id_rsa", "cert.p12", "SHA256SUMS.json"):
        bad = Path(bad_name)
        bad.write_text("secret")
        with pytest.raises(ValueError):
            backup(out, [src, bad])
    real_dir = Path("real_backups")
    real_dir.mkdir()
    link_dir = Path("link_backups")
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError):
        backup(link_dir / "latest.zip", [src])


def test_verify_preproduct_preserves_admit_exit_75(tmp_path):
    import os
    import stat
    import subprocess

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    fake_git = stub_bin / "git"
    fake_git.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "research" && "$2" == "admit" ]]; then\n'
        '  echo \'{"level":"defer"}\' >&2\n'
        "  exit 75\n"
        "fi\n"
        "exec /usr/bin/git \"$@\"\n"
    )
    fake_git.chmod(fake_git.stat().st_mode | stat.S_IEXEC)
    env = os.environ.copy()
    env["PATH"] = f"{stub_bin}:{env['PATH']}"
    env["MOSAIC_ALLOW_FIXTURE_VERIFY"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_ADDOPTS"] = "-k 'not test_verify_preproduct_preserves_admit_exit_75'"
    proc = subprocess.run(
        ["./scripts/verify_preproduct.sh"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 75, proc.stderr + proc.stdout
    assert "deferred" in proc.stderr or "rejected" in proc.stderr


def test_backup_freezes_v10p_and_allows_v10q_execution_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "no-home")
    v10p_state = Path("research/mosaic_v10p_prodgrade/EXECUTION_STATE.json")
    v10q_state = Path("research/mosaic_v10q_qualification/EXECUTION_STATE.json")
    v10p_state.parent.mkdir(parents=True)
    v10q_state.parent.mkdir(parents=True)
    v10p_state.write_text('{"dag_status":"DAG_CLOSED"}\n')
    v10q_state.write_text('{"dag_status":"PLANNED","ready_nodes":["M10Q-N01"]}\n')
    out = Path("backups/latest.zip")
    backup(out, [v10p_state, v10q_state])

    # Advancing v1.0q state is permitted.
    v10q_state.write_text('{"dag_status":"RUNNING","ready_nodes":["M10Q-N02"]}\n')
    backup(out, [v10p_state, v10q_state])

    # Modifying frozen v1.0p state must be rejected.
    v10p_state.write_text('{"dag_status":"MUTATED"}\n')
    with pytest.raises(ValueError, match="preserve previous evidence"):
        backup(out, [v10p_state, v10q_state])
