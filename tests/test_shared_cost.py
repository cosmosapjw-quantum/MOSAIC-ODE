"""Frozen N06 calibration is diagnostic, including the old dedicated-host records."""
import json

import pytest

from benchmarks import replay_shared_cost as replay


def test_replay_coverage_and_no_extrapolation():
    report = replay.review()
    assert report["policy_use"] is False
    assert report["mismatched_route_or_tolerance"] == ["cal-2:1e-06"]
    for host, counts in (("dedicated_host", (100, 33)), ("shared_host", (90, 30))):
        row = report["hosts"][host]
        assert row["runs"] == 108
        assert row["serial_gpu_runs"] == 36
        assert row["natural_handoffs"] == row["overlap_gpu_runs"] == 0
        assert row["matched_cross_checks"] == row["cross_checks"] == 216
        assert row["cold_wall_candidates"] == row["zero_init_serial_candidates"] == 0
        cv = row["loco_95"]
        assert (cv["observations_covered"], cv["cell_medians_covered"]) == counts
        assert (cv["observations"], cv["cell_medians"]) == (108, 36)
    erks = [report["hosts"][h]["fits"]["erk2d_dense_halo"] for h in report["hosts"]]
    assert erks[0]["serial_crossing_work"] == pytest.approx(5623212.908117)
    assert erks[0]["crossing_within_range"] is False
    assert erks[1]["serial_crossing_work"] is None
    json.dumps(report, allow_nan=False)


def test_component_omission_reverses_zero_init_screen():
    host = replay.review()["hosts"]["shared_host"]
    row = host["cells"]["cal-3:1e-08"]
    assert row["gpu_plus_teardown_hi_ms"] == 6.523008
    assert row["budget_ms"] == 7.121424
    assert row["serial_minus_init_ms"] == [7.175587, 6.471932, 6.832975]
    assert row["zero_init_headroom_us"] == -54.163
    assert row["component_only_false_positive"] is True
    assert row["ideal_overlap_cpu_threshold_ms"] == pytest.approx(361.72548)


@pytest.mark.parametrize("case", [
    "duplicate", "missing", "bad_time", "bad_count", "bad_gpu", "bad_route",
    "changed_bounds", "wrong_fit", "bad_disagreement", "bad_error", "bad_host",
])
def test_broken_record_is_rejected(case):
    data = json.loads((replay.SOURCE / "COST.json").read_bytes())
    c = data["cells"][0]
    run = c["serial_gpu"]["runs"][0]
    if case == "duplicate":
        data["cells"][-1] = c
    elif case == "missing":
        c["overlap_cowork"]["runs"].pop()
    elif case == "bad_time":
        run["total_ms"] = float("nan")
    elif case == "bad_count":
        run["accepted_steps"] = True
    elif case == "bad_gpu":
        run["gpu"] = "true"
    elif case == "bad_route":
        c["route"] = "TSIT5_DENSE"
    elif case == "changed_bounds":
        c["bounds_ms"]["G_hi_ms"] += 1
    elif case == "wrong_fit":
        c["loco_pi95"]["cpu_total_ms"]["pred_lo_95_ms"] += 1
    elif case == "bad_disagreement":
        c["disagreement_l2_wrms"][0] = -1
    elif case == "bad_error":
        run["errors_l2_wrms"][0] = c["tau"] * 2
    elif case == "bad_host":
        data["host_class"] = "shared_host"
    with pytest.raises(ValueError):
        replay.replay_host(data, "dedicated_host")


def test_changed_input_hash_rejected(tmp_path):
    (tmp_path / "COST.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA256"):
        replay.review(tmp_path)
