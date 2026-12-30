"""Synthetic arithmetic and negative controls only, never GPU evidence."""
import copy
import gzip
import hashlib
import json
import struct

import pytest

from benchmarks import s06_independent as audit


def _sha(label):
    return hashlib.sha256(label.encode()).hexdigest()


def _sample():
    rows, proofs = [], []
    for cid, spec in audit.grid().items():
        i = spec["cal_case"]
        arms = ["A", "P", "L"] + (["H", "LH"] if i < 2 else [])
        for block in range(4):
            order = arms if block % 2 == 0 else arms[::-1]
            for slot, arm in enumerate(order):
                b = arm != "A"
                stiff = int(i < 2)
                t = 8000 if b else 10000
                meta = dict(success=True, status=0, seconds=t / 1e9, outputs=101,
                            gpu=b, companion_loaded=b, gate_decision="FastCudaDeviceResident" if b else "CpuOnly",
                            enabled_flags="BA" if b else "B", route=spec["route"],
                            kernel_family="cpu" if not b else
                            "brusselator_1d_rodas5p_cr_warp_pcr" if arm in ("H","LH") else
                            "brusselator_1d_rodas5p_pcr" if stiff else
                            ("gray_scott_2d_" if i == 2 else "allen_cahn_2d_") +
                            spec["route"].split("_")[0].lower() + "_halo",
                            companion_load_ns=500*int(b), workspace_create_ns=1500*int(b),
                            teardown_ns=1000*int(b), gpu_suffix_ns=5000*int(b),
                            h2d_count=int(b), d2h_count=int(b), launch_count=int(b),
                            cooperative_launch=0, grid_blocks=int(b), fallback_triggered=0, fallback_reason=0,
                            cpu_fallback_steps=0, cpu_fallback_rejected_steps=0, gpu_error_fallbacks=0,
                            cold_mode="serial-gpu" if b else "gate", is_cal_case=True, handoff_occurred=False,
                            handoff_output_idx=0, handoff_t=0, handoff_h_proposed=0, cpu_prefix_ns=0,
                            discarded_gpu_steps=0, total_work_accepted_steps=100,
                            orbit_dof=0 if b else (0, 0, 72, 153)[i], audit_prefix=-1,
                            cpu_prefix_steps=0, gpu_suffix_steps=100*int(b), init_thread_total_ns=0,
                            test_init_delay_us=0, test_cpu_step_delay_us=0, test_inject_gpu_suffix_fail=0,
                            false_acceptances=None, audited_accept_count=0, audit_kind="not_run",
                            traj_sha256=_sha(cid+arm+"traj"), max_backward_error=1e-16*stiff,
                            hybrid_tag=6032 if arm in ("H", "LH") else 0, cuda_sync_ns=int(b), error="",
                            counters=dict(accepted_steps=100, rejected_steps=0, rhs_evals=800,
                                          linear_factorizations=100*stiff, linear_solves=800*stiff,
                                          cuda_kernel_launches=int(b), cuda_h2d_bytes=8*(spec["dim"]+101)*int(b),
                                          cuda_d2h_bytes=(128+816*spec["dim"])*int(b), fallbacks=0,
                                          cuda_sync_ns=int(b), fd_rhs_evals=0, hot_loop_heap_allocs=0))
                obs = dict(cell=cid, arm=arm, meta=meta, binary=_sha("exe"),
                           library=_sha(arm) if b else None, stdout_sha256=_sha(cid+arm))
                rows.append(dict(obs, block=block, slot=slot, utc_ns=(len(rows)+1)*20000,
                                 process_ns=10000 if b else 12500))
                if block == 0:
                    check = dict(audit_kind="independent_fp64_replay", expected_accept_count=100,
                                 audited_accept_count=100, record_count=100,
                                 step_id_set_exact_match=True, step_id_order_exact_match=True,
                                 false_acceptances=0, violations_count=0, violations=[],
                                 traj_sha256=None, max_replayed_wrms=.9, max_replayed_bwd_err=1e-16,
                                 max_state_diff=1e-16, passed=True)
                    length = 800*(10+9*meta["orbit_dof"]) if meta["orbit_dof"] else 100
                    proofs.append(dict(copy.deepcopy(obs), ledger_sha256=_sha(cid+arm+"ledger"),
                                       process_ns=12500, utc_ns=10000000+len(rows)*20000, audit_ns=14000,
                                       ledger_bytes=length, dense_max=0, verification=check,
                                       errors=[1e-9, 1e-9], gap=[1e-13, 1e-13],
                                       audited=100, false_acceptances=0, passed=True))
    return rows, proofs


def test_boundary_and_metadata(tmp_path):
    rows, proofs = _sample()
    for name, values in (("runs", rows), ("audit", proofs)):
        (tmp_path / (name + ".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in values))
    out = audit.check(tmp_path)
    assert out["runs"] == 192 and out["audits"] == 48 and out["steps_replayed"] == 4800
    assert out["release_eligible"] is False and out["policy_use"] is False
    row = out["cells"]["cal-0:1e-04"]["LH"]
    assert row["process_ratio"] == pytest.approx(1.25)
    assert row["paired_process_wins"] == 4 and row["suffix_min_ns"] == 5000
    assert not row["init_alone_over_target"] and not row["suffix_alone_over_target"]
    assert row["empirical_wall_and_components"] is True
    assert row["deficit_ms"] == 0
    assert audit.self_test(tmp_path) >= 10


def test_extrema_from_different_repetitions():
    rows, proofs = _sample()
    g = [r["meta"] for r in rows if r["arm"] == "LH" and r["cell"] == "cal-0:1e-04"]
    g[0].update(gpu_suffix_ns=4999, workspace_create_ns=1501)
    result = audit.review(rows, proofs)["cells"]["cal-0:1e-04"]["LH"]
    assert not result["empirical_wall_and_components"]
    assert result["deficit_ms"] == pytest.approx(1e-6)


@pytest.mark.parametrize("change", [
    lambda x, y: x.pop(),
    lambda x, y: y.pop(),
    lambda x, y: x[4].update(**x[3]),
    lambda x, y: x[1].update(process_ns=7000),
    lambda x, y: x[0]["meta"].update(orbit_dof=153),
    lambda x, y: y[1].update(false_acceptances=False),
    lambda x, y: y[1]["verification"].update(record_count=99),
    lambda x, y: y[1]["verification"].update(violations_count=1),
    lambda x, y: y[1]["verification"].update(max_replayed_wrms=1.001),
    lambda x, y: y[1]["verification"].update(step_id_order_exact_match=False),
    lambda x, y: y[1]["verification"].update(max_replayed_bwd_err=1.001e-11),
    lambda x, y: y[1].update(ledger_bytes=0),
    lambda x, y: y[1].update(audit_ns=125),
    lambda x, y: y[0].update(gap=[1e-6, 1e-6]),
    lambda x, y: y[0].update(errors=[1e-13, 1e-9]),
    lambda x, y: y[2].update(library=x[1]["library"]),
    lambda x, y: x[1]["meta"].update(max_backward_error=float("nan")),
    lambda x, y: x[1]["meta"].update(seconds=1.0),
    lambda x, y: x[1]["meta"]["counters"].update(linear_solves=799),
    lambda x, y: x[1]["meta"].update(handoff_occurred=True),
    lambda x, y: x[2].update(utc_ns=x[1]["utc_ns"]),
    lambda x, y: x[2].update(utc_ns=x[1]["utc_ns"] + 1),
    lambda x, y: x[1].update(release_eligible=True),
    lambda x, y: x[1].update(cell="confirmation"),
    lambda x, y: x[1]["meta"].update(hybrid_tag=6032),
    lambda x, y: x[3]["meta"].update(hybrid_tag=0),
    lambda x, y: x[-1].update(slot=True),
])
def test_tamper(change):
    rows, proofs = _sample()
    change(rows, proofs)
    with pytest.raises(ValueError):
        audit.review(rows, proofs)


def test_ambiguous_json(tmp_path):
    (tmp_path / "runs.jsonl").write_text('{"arm":"A","arm":"H"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        audit.check(tmp_path)


def test_schedule_and_timestamps(tmp_path):
    rows, proofs = _sample()
    snap = dict(load=[1, 2, 3], gpu="synthetic", utc_ns=1)
    plan = dict(single_ivp=True, release_eligible=False, policy_use=False,
                source_config=audit._GRID_SHA, harness=_sha("synthetic"), first=snap,
                schedule=[[r["block"], r["slot"], r["cell"], r["arm"]] for r in rows])
    observations = [dict(snap, block=r["block"], cell=r["cell"], utc_ns=r["utc_ns"]-100)
                    for r in rows if r["slot"] == 0]
    observations.append(dict(snap, final=True, utc_ns=rows[-1]["utc_ns"]+20000))
    for name, values in (("runs", rows), ("audit", proofs), ("load", observations)):
        (tmp_path / (name + ".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in values))
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan))
    assert audit.check(tmp_path)["snapshots"] == 49
    plan["schedule"].reverse()
    p.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="schedule"):
        audit.check(tmp_path)
    plan["schedule"].reverse()
    p.write_text(json.dumps(plan))
    observations[3]["utc_ns"] = 1
    (tmp_path / "load.jsonl").write_text("".join(json.dumps(r)+"\n" for r in observations))
    with pytest.raises(ValueError, match="snapshot"):
        audit.check(tmp_path)


def test_compressed_digests(tmp_path):
    rows, proofs = _sample()
    for p in proofs:
        dim = audit.grid()[p["cell"]]["dim"]
        data = bytes(8*dim*101)
        header = struct.pack("<QQQ", dim, 101, p["audited"])
        raw = bytes(p["ledger_bytes"])
        ext = ".f64" if p["meta"]["orbit_dof"] else ".jsonl"
        name = p["cell"].replace(":", "_") + "-" + p["arm"] + ext
        (tmp_path / (name+".gz")).write_bytes(gzip.compress(raw))
        (tmp_path / (name+".outputs.gz")).write_bytes(gzip.compress(data))
        p["ledger_sha256"] = hashlib.sha256(raw).hexdigest()
        p["stdout_sha256"] = hashlib.sha256(data).hexdigest()
        p["meta"]["traj_sha256"] = hashlib.sha256(header+data).hexdigest()
        for r in rows:
            if (r["cell"], r["arm"]) == (p["cell"], p["arm"]):
                r["stdout_sha256"] = p["stdout_sha256"]
                r["meta"]["traj_sha256"] = p["meta"]["traj_sha256"]
    for label, values in (("runs", rows), ("audit", proofs)):
        (tmp_path / (label + ".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in values))
    assert audit.check(tmp_path, raw=tmp_path)["raw_digest_pairs"] == 48
    (tmp_path / (name+".gz")).write_bytes(gzip.compress(raw[:-1]+b"x"))
    with pytest.raises(ValueError, match="ledger digest"):
        audit.check(tmp_path, raw=tmp_path)
