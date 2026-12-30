"""Synthetic rows exercise logic only. They never count toward qualification."""
import hashlib
import json

import pytest

from benchmarks import s06_cold_floor as floor


def sha(x):
    return hashlib.sha256(str(x).encode()).hexdigest()


def sample(mode="serial-gpu"):
    records = []
    for cell, (i, _) in floor.frozen.GRID.items():
        if i >= 2:
            continue
        identity = dict(cell=cell, mode=mode, route="RODAS5P_BANDED", build_sha256=sha("build"),
                        input_sha256=sha(("input", cell)), output_grid_sha256=sha(("101", i)),
                        host_sha256=sha("same environment"))
        for phase in (["fit", "validation"] if cell == "cal-0:1e-04" else ["fit"]):
            for j in range(3):
                # Controlled algebraic witness. CPU scales linearly with grid size,
                # empirical and predicted savings are exactly 1/2.
                tick = floor.frozen.CASES[i][1]
                ov = mode == "overlap-cowork"
                r = dict(identity=identity.copy(), phase=phase, trial_sha256=sha((cell, phase, j)),
                         block=1 if phase == "fit" else 2,
                         cpu_ns=100*tick, wall_ns=50*tick, init_ns=10*tick, suffix_ns=32*tick,
                         teardown_ns=5*tick, prefix_ns=9*tick if ov else 0,
                         gpu=True, launch_count=1, h2d_count=1, d2h_count=1,
                         fallback_triggered=0, gpu_error_fallbacks=0, fallbacks=0,
                         cpu_fallback_steps=0, fallback_reason=0, discarded_gpu_steps=0,
                         test_init_delay_us=0, test_cpu_step_delay_us=0, test_inject_gpu_suffix_fail=0,
                         handoff_occurred=ov, prefix_steps=1 if ov else 0, suffix_steps=6,
                         accepted=7 if ov else 6, audited=7 if ov else 6,
                         false_acceptances=0, unauthorized_derivatives=0,
                         paired_replay_verified=True, automatic=True, injected=False,
                         cpu_errors=[1e-9, 1e-9], device_errors=[1e-9, 1e-9],
                         disagreement=[1e-12, 1e-12])
                records.append(r)
    return records[0]["identity"].copy(), records


def test_archival_floor():
    out = floor.review()
    assert out["policy_use"] is False
    for row, ratio, amount in zip(out["hosts"].values(), (1.85753650375, 1.48004307835),
                                  (77.5730458, 66.453558), strict=True):
        assert len(row["cells"]) == 12
        assert row["min_init_over_cpu"] == pytest.approx(ratio)
        assert row["min_optimistic_deficit_ms"] == pytest.approx(amount)
        assert row["zero_init_serial_passes"] == row["natural_handoffs"] == 0
        for cell in row["cells"].values():
            assert cell["min_init_cut_fraction"] > 0
            assert cell["min_init_minus_prefix_ms"] > 0
            assert cell["overlap_serialization_overcount_ms"][0] > 0
    last = out["hosts"]["shared_host"]["cells"]["cal-3:1e-08"]
    assert last["body_deficit_ms"] < 0 < last["zero_init_serial_deficit_ms"]
    assert last["zero_init_serial_deficit_ms"] == pytest.approx(0.054163)
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize("mode", ["serial-gpu", "overlap-cowork"])
def test_exact_model_and_unseen_request(mode):
    ctx, rows = sample(mode)
    res = floor.screen(ctx, rows)
    assert res["decision"] == "candidate" and res["policy_use"] is False
    assert res["pi95_ns"]["cpu_lo"] == 25600
    assert res["pi95_ns"]["wall_hi"] == 12800
    assert res["pi95_ns"]["components_hi"] == (None if mode.startswith("overlap") else 12032)
    assert floor.screen(dict(ctx, accepted_steps=10), rows)["decision"] == "abstain"
    assert floor.screen(dict(ctx, cell="confirmation"), rows)["decision"] == "abstain"
    json.dumps(res, allow_nan=False)


@pytest.mark.parametrize("idx,change", [
    (0, {"gpu": False}), (1, {"h2d_count": 0}), (2, {"fallback_triggered": True}),
    (3, {"gpu_error_fallbacks": 1}), (4, {"fallbacks": 1}), (7, {"automatic": False}),
    (9, {"injected": True}), (10, {"audited": 4}), (11, {"false_acceptances": False}),
    (12, {"device_errors": [1e-9, 2e-9]}), (14, {"paired_replay_verified": False}),
    (15, {"suffix_ns": -3}), (3, {"wall_ns": 20481}), (3, {"block": 1}),
    (3, {"trial_sha256": sha(("cal-0:1e-04", "fit", 0))}),
    (6, {"wall_ns": 20481}),  # Held-out target still fast. LOCO upper PI fails.
    (3, {"launch_count": 0}), (3, {"cpu_ns": float("nan")}),
])
def test_bad_records_or_pi_abstain(idx, change):
    ctx, rows = sample()
    rows[idx].update(change)
    assert floor.screen(ctx, rows)["decision"] == "abstain"


def test_component_envelope_includes_all_repetitions():
    ctx, rows = sample()
    for j, k in enumerate(("init_ns", "suffix_ns", "teardown_ns")):
        rows[j].update(wall_ns=20000, init_ns=1, suffix_ns=1, teardown_ns=1)
        rows[j][k] = 8000
    res = floor.screen(ctx, rows)
    assert res["decision"] == "abstain" and "fit" in res["reason"]


def test_missing_or_crossed_identity():
    ctx, rows = sample("overlap-cowork")
    for key in ctx:
        assert floor.screen(dict(ctx, **{key: sha("other")}), rows)["decision"] == "abstain"
    for trimmed in [rows[:-1], rows[:3] + rows[6:], rows + rows[:1], []]:
        assert floor.screen(ctx, trimmed)["decision"] == "abstain"
    rows[0]["prefix_steps"] = 0
    assert floor.screen(ctx, rows)["decision"] == "abstain"


def test_pi_cannot_borrow_target():
    ctx, rows = sample()
    res = floor.screen(ctx, rows)
    for r in rows[:6]:
        r["cpu_ns"] *= 3
    assert floor.screen(ctx, rows)["pi95_ns"] == res["pi95_ns"]


def test_boundary_80_percent_and_one_ns():
    ctx, rows = sample()
    for r in rows:
        r["wall_ns"] = 4*r["cpu_ns"]//5
    assert floor.screen(ctx, rows)["decision"] == "candidate"
    rows[5]["wall_ns"] += 1
    assert floor.screen(ctx, rows)["reason"] == "validation"


def test_overlap_no_double_charge_and_positive_clock():
    ctx, rows = sample("overlap-cowork")
    for r in rows:
        r.update(init_ns=10000, prefix_ns=10000, suffix_ns=8000, teardown_ns=200, wall_ns=18500)
    # 28200 > 20480 but overlap really took 18500. Both prefix and init are observed.
    assert floor.screen(ctx, rows)["decision"] == "candidate"
    rows[1]["wall_ns"] = 18199
    assert floor.screen(ctx, rows)["decision"] == "abstain"


@pytest.mark.parametrize("key", ["build_sha256", "host_sha256", "input_sha256",
                                 "output_grid_sha256", "mode", "route"])
def test_validation_identity_cannot_drift(key):
    ctx, rows = sample()
    rows[4]["identity"][key] = sha("different")
    assert floor.screen(ctx, rows)["decision"] == "abstain"


def test_loco_is_distinct_from_empirical():
    ctx, rows = sample()
    # All individual pairs satisfy the wall bound. Dispersed training values
    # widen the prediction interval enough to deny the route.
    rows[6]["wall_ns"] = 20000
    res = floor.screen(ctx, rows)
    assert res["reason"] == "LOCO"
    assert res["pi95_ns"]["wall_hi"] > 20480


def test_replay_refuses_unknown_archive(tmp_path):
    (tmp_path / "COST.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA256"):
        floor.review(tmp_path)


@pytest.mark.parametrize("field", ["input_sha256", "output_grid_sha256"])
def test_cross_grid_identity_alias(field):
    req, rows = sample()
    for r in rows:
        r["identity"][field] = req[field]
    assert floor.screen(req, rows)["decision"] == "abstain"


def test_contradictory_fallback():
    req, rows = sample()
    rows[-1]["cpu_fallback_steps"] = 9
    assert floor.screen(req, rows)["decision"] == "abstain"


@pytest.mark.parametrize("field", ["discarded_gpu_steps","cpu_fallback_steps","fallback_reason",
                                   "test_init_delay_us","test_cpu_step_delay_us","test_inject_gpu_suffix_fail"])
def test_missing_negative_controls_abstain(field):
    req, rows = sample()
    del rows[-1][field]
    assert floor.screen(req, rows)["decision"] == "abstain"
