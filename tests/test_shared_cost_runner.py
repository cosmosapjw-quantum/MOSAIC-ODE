"""Unit tests for MOSAIC-SHARED-20261230 S06 cost runner invariants."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks import run_shared_cost as rsc


def _mk_run(
    total_ms: float,
    *,
    load_ms: float = 0.0,
    ws_ms: float = 0.0,
    gpu_ms: float = 0.0,
    td_ms: float = 0.0,
    gpu: bool = False,
    handoff: bool = False,
    prefix_steps: int = 0,
    suffix_steps: int = 0,
    fallback: int = 0,
    delay_us: int = 0,
) -> dict:
    return {
        "seconds": total_ms * 1e-3,
        "companion_load_ns": int(round(load_ms * 1e6)),
        "workspace_create_ns": int(round(ws_ms * 1e6)),
        "gpu_suffix_ns": int(round(gpu_ms * 1e6)),
        "teardown_ns": int(round(td_ms * 1e6)),
        "gpu": gpu,
        "handoff_occurred": handoff,
        "cpu_prefix_steps": prefix_steps,
        "gpu_suffix_steps": suffix_steps,
        "h2d_count": 1 if gpu else 0,
        "d2h_count": 1 if gpu else 0,
        "launch_count": 1 if gpu else 0,
        "fallback_triggered": fallback,
        "gpu_error_fallbacks": 0,
        "test_init_delay_us": delay_us,
        "test_cpu_step_delay_us": 0,
        "accepted_steps": 100,
    }


def test_frozen_archive_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="frozen archive"):
        rsc._guard_output_paths(rsc.Q_DIR / "N06/COST.json", tmp_path)
    with pytest.raises(ValueError, match="repo archive"):
        rsc._guard_output_paths(tmp_path / "COST.json", rsc.ROOT / "research/tmp_s06")


def test_causal_covariate_rejects_bad_inputs() -> None:
    assert rsc.causal_work_covariate(256, 10.0, 1e-4) < rsc.causal_work_covariate(1024, 10.0, 1e-8)
    with pytest.raises(ValueError):
        rsc.causal_work_covariate(0, 10.0, 1e-4)
    with pytest.raises(ValueError):
        rsc.causal_work_covariate(256, -1.0, 1e-4)


def test_margin_exact_component_sum_false_positive_and_delay_reject() -> None:
    cpu = [_mk_run(10.0) for _ in range(3)]
    # Budget is 8.0 ms; gpu+td=7.5ms (<=8.0), but wall_hi=8.05ms (>8.0) -> MUST fail serial.
    serial = [
        _mk_run(108.05, load_ms=50.0, ws_ms=50.0, gpu_ms=7.0, td_ms=0.5, gpu=True),
        _mk_run(107.0, load_ms=50.0, ws_ms=50.0, gpu_ms=6.5, td_ms=0.5, gpu=True),
        _mk_run(107.0, load_ms=50.0, ws_ms=50.0, gpu_ms=6.5, td_ms=0.5, gpu=True),
    ]
    # Delay-injected handoff MUST NOT pass overlap_pass_08 even if fast.
    overlap_delayed = [
        _mk_run(5.0, load_ms=1.0, ws_ms=1.0, gpu_ms=2.0, td_ms=0.1, gpu=True, handoff=True, prefix_steps=10, suffix_steps=90, delay_us=100)
        for _ in range(3)
    ]
    m = rsc.evaluate_cell_margin(cpu, serial, overlap_delayed)
    assert m["serial_pass_08"] is False
    assert m["component_only_false_positive"] is True
    assert m["overlap_all_natural_handoff"] is False
    assert m["overlap_pass_08"] is False


def test_margin_passes_only_strict_delay0_natural_handoff_and_serial() -> None:
    cpu = [_mk_run(100.0) for _ in range(3)]
    serial = [_mk_run(70.0, load_ms=20.0, ws_ms=10.0, gpu_ms=35.0, td_ms=2.0, gpu=True) for _ in range(3)]
    overlap = [
        _mk_run(60.0, load_ms=20.0, ws_ms=10.0, gpu_ms=25.0, td_ms=2.0, gpu=True, handoff=True, prefix_steps=20, suffix_steps=80)
        for _ in range(3)
    ]
    m = rsc.evaluate_cell_margin(cpu, serial, overlap)
    assert m["serial_pass_08"] is True
    assert m["overlap_all_natural_handoff"] is True
    assert m["overlap_pass_08"] is True


def test_causal_loco_abstains_on_fallback_and_never_uses_accepted_steps() -> None:
    cells = []
    for idx, (dim, tau) in enumerate(((256, 1e-4), (256, 1e-6), (1024, 1e-4), (1024, 1e-8))):
        x = rsc.causal_work_covariate(dim, 10.0, tau)
        cpu_ms = 100.0 + 20.0 * (x - 7.0)
        fb = 1 if idx == 0 else 0
        cells.append({
            "cell_id": f"cal-{'0' if dim == 256 else '1'}:{tau:.0e}",
            "cal_case": 0 if dim == 256 else 1,
            "dim": dim,
            "tau": tau,
            "kernel_family": "pcr_rodas5p_1d",
            "modes": {
                "cpu-abstain": {"runs": [_mk_run(cpu_ms + k * 0.1) for k in range(3)]},
                "serial-gpu": {"runs": [_mk_run(cpu_ms * 0.5, load_ms=5.0, ws_ms=2.0, gpu_ms=cpu_ms * 0.3, td_ms=0.5, gpu=(fb == 0), fallback=fb) for _ in range(3)]},
                "overlap-cowork": {"runs": [_mk_run(cpu_ms * 0.9, gpu=False, handoff=False) for _ in range(3)]},
            },
        })
    loco = rsc.compute_causal_loco(cells)
    assert loco["uses_post_hoc_accepted_steps"] is False
    # Cell idx=1..3 have idx=0 (fallback) in their training fold -> MUST abstain on serial.
    for cid in ("cal-0:1e-06", "cal-1:1e-04", "cal-1:1e-08"):
        assert loco["cells"][cid]["serial_pi_pass_08"] is False
        assert loco["cells"][cid]["serial_abstained_reason"] == "fallback_or_non_gpu_in_serial_training"
    # Overlap training has non-handoffs -> MUST abstain everywhere.
    assert loco["overlap_pi_pass_count"] == 0
