"""Storage invariants for small CPU solver runs."""

import json
from pathlib import Path

import pytest

from benchmarks.result_store import Store, read_table


def test_resume_and_input_identity(tmp_path):
    calls = []

    def solve():
        calls.append(1)
        return {"state": [0.5], "success": True}

    store = Store(tmp_path)
    options = {
        "problem": "decay",
        "method": "BDF1",
        "rtol": 1e-6,
        "atol": 1e-9,
        "seed": 17,
    }
    first = store.run(options, {"y0": b"1"}, solve)
    assert store.run(options, {"y0": b"1"}, solve) == first and len(calls) == 1
    assert read_table(first)["state"] == [0.5]
    for change in [
        {"rtol": 1e-7},
        {"atol": 1e-12},
        {"seed": 18},
        {"method": "rk4"},
    ]:
        assert store.run(options | change, {"y0": b"1"}, solve) != first
    assert store.run(options, {"y0": b"2"}, solve) != first


def test_rejected_interrupted_and_damaged(tmp_path):
    from benchmarks.result_store import Rejected

    store = Store(tmp_path)
    opt = {"problem": "decay", "method": "bdf", "rtol": 1e-6, "atol": 1e-8, "seed": 77}

    def interrupt():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store.run(opt, {}, interrupt)
    with pytest.raises(Rejected):
        store.run(opt, {}, lambda: {"accepted": False, "message": "iteration_budget"})
    assert not list(tmp_path.glob("runs/*/success.json"))
    assert {
        json.loads(p.read_bytes())["kind"]
        for p in (tmp_path / "failures").glob("*.json")
    } == {"KeyboardInterrupt", "Rejected"}
    solve = lambda: {"state": [0.5], "accepted": True}
    ref = store.run(opt, {}, solve)
    Path(ref["path"]).write_bytes(b"broken")
    with pytest.raises(ValueError):
        read_table(ref)
    assert store.run(opt, {}, solve) == ref
    assert store.misses == 4 and store.hits == 0
    assert next(tmp_path.glob("failures/*/table.json")).read_bytes() == b"broken"


def test_key_lock_and_independent_run(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from time import sleep

    calls = []

    def solve():
        calls.append(1)
        sleep(0.02)
        return {"success": True}

    opts = {"problem": "q", "method": "rk", "seed": 1, "atol": 1e-9, "rtol": 1e-6}
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(
            workers.map(lambda _: Store(tmp_path).run(opts, {}, solve), range(2))
        )
    assert results[0] == results[1] and len(calls) == 1
    assert Store(tmp_path, independent=True).run(opts, {}, solve) != results[0]
    assert len(calls) == 2


def test_source_and_lock_identity(tmp_path):
    import subprocess

    from benchmarks.result_store import provenance

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    (tmp_path / "VERSION").write_text("1")
    (tmp_path / "src").mkdir()
    source = tmp_path / "src/solver.py"
    source.write_text("x=1")
    git("add", "VERSION", "src")
    git(
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "user.name=Fixture",
        "commit",
        "-qm",
        "fixture",
    )
    old = provenance(tmp_path)
    source.write_text("x=2")
    dirty = provenance(tmp_path)
    git("add", "src")
    staged = provenance(tmp_path)
    (tmp_path / "uv.lock").write_text("changed")
    assert old != dirty and dirty != staged and staged != provenance(tmp_path)


def test_actual_vector_resume_and_views(tmp_path, monkeypatch):
    import numpy as np
    from scipy.integrate import solve_ivp

    from benchmarks import run_preproduct_benchmark as bench
    from harness.tools.solver_views import render

    baseline = bench.run_preproduct_benchmark()

    def stop(**kw):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(bench, "_robertson_case", lambda *a: stop())
        with pytest.raises(KeyboardInterrupt):
            bench.run_preproduct_benchmark(store=Store(tmp_path), refs={})
    store = Store(tmp_path)
    refs = {}
    result = bench.run_preproduct_benchmark(store=store, refs=refs)
    assert store.hits == store.misses == 1 and result == baseline
    index = tmp_path / "preproduct.json"
    store.publish(index, refs)
    render(index)

    def inventory():
        return {
            p: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in tmp_path.rglob("*")
            if p.is_file()
        }

    before = inventory()
    again = Store(tmp_path)
    assert bench.run_preproduct_benchmark(store=again, refs=refs) == baseline
    again.publish(index, refs)
    render(index)
    assert again.hits == 2 and again.misses == 0 and inventory() == before
    for ref in refs.values():
        for ext in (".md", ".svg"):
            assert ref["sha256"] in index.with_suffix(ext).read_text()

    def rhs(t, y):
        a, b, c = y
        r = 0.04 * a - 1e4 * b * c
        return [-r, r - 3e7 * b * b, 3e7 * b * b]

    ref = solve_ivp(
        rhs, (0, 1e-4), [1.0, 0.0, 0.0], method="Radau", rtol=1e-12, atol=1e-14
    )
    assert ref.success
    stiff = np.max(abs(ref.y[:, -1] - result["robertson"]["state"]))
    linear = np.max(
        abs(
            np.array(result["linear_vector"]["final_state"])
            - [np.exp(-1.2), 2 * np.exp(-0.3)]
        )
    )
    print(f"max_endpoint_error linear={linear:.12g} robertson={stiff:.12g}")
    assert linear < 0.04 and stiff < 1e-7
    assert result["linear_vector"]["success"] and result["robertson"]["accepted"]


def test_reference_alias(tmp_path, monkeypatch):
    import numpy as np

    from benchmarks import reaction_reference as rr

    monkeypatch.setattr(rr, "CASES", (("brusselator", 8),))
    store = Store(tmp_path / "store")
    path = tmp_path / "small.npy"
    one = rr.reference(0, "BDF", path, store=store)
    two = rr.reference(0, "BDF", tmp_path / "alias.npy", store=store)
    assert one == two and path.samefile(tmp_path / "alias.npy") and store.hits == 1
    assert np.load(path).shape == (101, 8)


def test_stiff_and_nonstiff_refusals_not_reused(tmp_path):
    from benchmarks.run_preproduct_benchmark import run_preproduct_benchmark

    args = {"atol": 1e-14, "rtol": 1e-14}
    baseline = run_preproduct_benchmark(**args)
    assert not baseline["linear_vector"]["success"]
    assert not baseline["robertson"]["accepted"]
    assert (
        baseline["linear_vector"]["message"]
        == baseline["robertson"]["message"]
        == "no root passed original-residual validation"
    )
    for _ in range(2):
        store = Store(tmp_path)
        assert run_preproduct_benchmark(**args, store=store, refs={}) == baseline
        assert store.hits == 0 and store.misses == 2
    assert not list(tmp_path.glob("runs/*/success.json"))
    assert len(list(tmp_path.glob("failures/*.json"))) == 4


def test_false_acceptances_strict_int_and_cache_tracking(tmp_path):
    from benchmarks.result_store import Rejected, validate

    for bad in (None, False, "", [], 1):
        with pytest.raises(Rejected):
            validate({"accepted": True, "false_acceptances": bad})
    validate({"accepted": True, "false_acceptances": 0})

    store = Store(tmp_path)
    opts = {"problem": "p", "method": "m", "rtol": 1e-6, "atol": 1e-8, "seed": 1}
    refs = {"m@p": store.run(opts, {}, lambda: {"accepted": True})}
    assert not store.last_hit and not store.reused_keys
    store.run(opts, {}, lambda: {"accepted": True})
    assert store.last_hit and refs["m@p"]["key"] in store.reused_keys
    idx = tmp_path / "idx.json"
    store.publish(idx, refs)
    # Publish remains idempotent across identical refs; cache summary is in caller output.
    before = idx.read_bytes()
    again = Store(tmp_path)
    again.run(opts, {}, lambda: {"accepted": True})
    again.publish(idx, refs)
    assert idx.read_bytes() == before
    assert again.hits == 1 and again.reused_keys == {refs["m@p"]["key"]}

    from benchmarks import run_v10_interaction_ablation as ablation

    ab_store = Store(tmp_path / "ablation")
    first = ablation.run(store=ab_store, refs={})
    assert first["cache_summary"]["hits"] == 0 and first["cache_summary"]["misses"] == 8
    second_store = Store(tmp_path / "ablation")
    second = ablation.run(store=second_store, refs={})
    assert second["cache_summary"]["hits"] == 8 and second["cache_summary"]["misses"] == 0
    assert "reused" in second["cache_summary"]["note"]
    assert "cache_summary" not in ablation.run()


def test_reference_alias_symlink_parent_and_preserve_regular(tmp_path, monkeypatch):
    from benchmarks import reaction_reference as rr

    monkeypatch.setattr(rr, "CASES", (("brusselator", 8),))
    store = Store(tmp_path / "store")
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)
    alias = link_dir / "ref.npy"
    rr.reference(0, "BDF", alias, store=store)
    assert alias.is_symlink() and alias.exists()
    regular = tmp_path / "orig.npy"
    regular.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        rr.reference(0, "BDF", regular, store=store)
    assert regular.read_bytes() == b"keep"


def test_solver_views_rejects_path_escape(tmp_path):
    from harness.tools.solver_views import render

    idx = tmp_path / "bad.json"
    idx.write_text(
        json.dumps(
            {
                "schema": "mosaic-index-1",
                "tables": {"x": {"key": "k", "path": "../outside.json", "sha256": "0" * 64}},
            }
        )
    )
    with pytest.raises(ValueError, match="escapes"):
        render(idx)


def test_reference_exact_prescribed_initial_row(tmp_path, monkeypatch):
    import numpy as np
    from benchmarks import reaction_reference as rr

    monkeypatch.setattr(rr, "CASES", (("gray_scott", 32),))
    y0, _, _, grid = rr.problem(*rr.CASES[0])
    solve = rr.solve_ivp

    def check_grid(*args, **options):
        np.testing.assert_array_equal(options["t_eval"], grid[1:])
        return solve(*args, **options)

    monkeypatch.setattr(rr, "solve_ivp", check_grid)
    path = tmp_path / "gs.npy"
    rr.reference(0, "BDF", path, store=Store(tmp_path / "store"))
    result = np.load(path, allow_pickle=False)
    assert result.shape == (101, 32)
    np.testing.assert_array_equal(result[0], y0)
