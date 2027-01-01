"""Comprehensive P02 tests for tools/replay_recovery_evidence.py.

Covers:
  - All 13 required negative tamper/fraud injections (100% detection)
  - Dense output reconstruction (DOPRI5, TSIT5, RODAS5P, BDF, monomial poly)
  - 1 full positive synthetic fixture (marked synthetic=True, 0 false positives, 0 release authority)
  - Real preserved S10 HOLD + S06 COST replay
  - Real preserved HDD cal0 raw shadow-ledger replay (408 steps, 3x101 outputs)
  - Independence check (zero imports from benchmarks.* or tools.validate_*)
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from tools import replay_recovery_evidence as rev

ROOT = Path(__file__).resolve().parents[1]
S10_PATH = ROOT / "research/mosaic_shared_20261230/S10/RELEASE_DECISION.json"
S06_PATH = ROOT / "research/mosaic_shared_20261230/S06/COST.json"
CAL0_DIR = Path("/media/cosmosapjw/backup/mosaic_recovery_20270101_cfd84103/cal0")
CAL_REFS_DIR = ROOT / "build-verify/references-v10r-cal"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    lines = [json.dumps(r, allow_nan=False, separators=(",", ":")) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_synthetic_bundle(
    tmp: Path,
    *,
    n_outputs: int = 101,
    dim: int = 2,
    extra_interior_steps: bool = True,
) -> dict[str, Any]:
    """Create a complete self-consistent synthetic fixture marked synthetic=True."""
    t_grid = np.linspace(0.0, 1.0, n_outputs, dtype=np.float64)
    if extra_interior_steps:
        # Insert interior non-output midpoints so we test interior mutation detection
        ts = sorted(set(t_grid.tolist() + [0.005, 0.015, 0.025]))
    else:
        ts = t_grid.tolist()

    def y_exact(t: float) -> np.ndarray:
        return np.array([math.exp(-0.5 * t), math.cos(0.3 * t)], dtype="<f8")[:dim]

    records: list[dict[str, Any]] = []
    for sid in range(len(ts) - 1):
        t0, t1 = float(ts[sid]), float(ts[sid + 1])
        h = t1 - t0
        y0 = y_exact(t0)
        y1 = y_exact(t1)
        records.append({
            "step_id": sid,
            "method": "DOPRI5",
            "dim": dim,
            "order": 5,
            "t0": t0,
            "t1": t1,
            "h": h,
            "rtol": 1e-8,
            "atol": 1e-10,
            "wrms_reported": 0.1,
            "backward_error_reported": 0.0,
            "enforce_nonnegativity": False,
            "nonneg_tol": 0.0,
            "derivative_policy": "FUNCTION_ONLY",
            "derivative_mode_used": "NONE",
            "y0": y0.tolist(),
            "y1": y1.tolist(),
        })

    traj = np.array([y_exact(float(t)) for t in t_grid], dtype="<f8")
    out_path = tmp / "traj.bin"
    out_path.write_bytes(traj.tobytes())
    ledger_path = tmp / "steps.jsonl"
    _write_jsonl(ledger_path, records)
    bin_path = tmp / "fake_solver.bin"
    bin_path.write_bytes(b"SYNTHETIC-BINARY-FIXTURE")
    ref_a = tmp / "ref_Radau.npy"
    ref_b = tmp / "ref_BDF.npy"
    np.save(ref_a, traj)
    np.save(ref_b, traj)
    fp = rev.compute_step_fingerprint(records)
    src_tree = "a" * 40
    dev = {
        "device_id": 0,
        "device_name": "NVIDIA GeForce RTX 3070 Ti",
        "device_uuid": "GPU-00000000-0000-0000-0000-000000000000",
        "compute_capability": "8.6",
    }
    meta = {
        "synthetic": True,
        "success": True,
        "gpu": True,
        "companion_loaded": True,
        "launch_count": 1,
        "gpu_suffix_steps": len(records),
        "fallback_count": 0,
        "fallback_triggered": 0,
        "cpu_fallback": False,
        "cpu_fallback_steps": 0,
        "cpu_fallback_rejected_steps": 0,
        "gpu_error_fallbacks": 0,
        "source_tree": src_tree,
        "binary_sha256": rev.sha256_file(bin_path),
        "traj_sha256": rev.compute_traj_sha256(dim, n_outputs, len(records), traj),
        "step_fingerprint": fp,
        "t_end": 1.0,
        "derivative_policy": "FUNCTION_ONLY",
        "historical_missing_raw_ledger_rows": 29900,
        "historical_missing_false_acceptances": None,
        "counters": {
            "accepted_steps": len(records),
            "rejected_steps": 0,
            "fallbacks": 0,
            "fd_rhs_evals": 0,
            "jvp_evals": 0,
            "jacobian_evals": 0,
            "time_deriv_evals": 0,
        },
        **dev,
    }
    meta_path = tmp / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    return {
        "records": records,
        "traj": traj,
        "t_grid": t_grid,
        "ledger_path": ledger_path,
        "out_path": out_path,
        "bin_path": bin_path,
        "refs": {"ref_Radau.npy": ref_a, "ref_BDF.npy": ref_b},
        "ref_shas": {"ref_Radau.npy": rev.sha256_file(ref_a), "ref_BDF.npy": rev.sha256_file(ref_b)},
        "meta": meta,
        "meta_path": meta_path,
        "step_fp": fp,
        "source_tree": src_tree,
        "device": dev,
    }


def _make_synthetic_loco_rows() -> list[dict[str, Any]]:
    """Build 12 synthetic calibration rows matching the S06 cell schema."""
    rows: list[dict[str, Any]] = []
    specs = [
        (0, 256, "pcr_rodas5p_1d", "RODAS5P_BANDED"),
        (1, 1024, "pcr_rodas5p_1d", "RODAS5P_BANDED"),
        (2, 512, "gray_scott_2d", "RODAS5P_BANDED"),
        (3, 1024, "allen_cahn_2d", "RODAS5P_BANDED"),
    ]
    for cidx, dim, kf, route in specs:
        for tidx, tau in enumerate((1e-4, 1e-6, 1e-8)):
            base = 10.0 * (cidx + 1) + 5.0 * (tidx + 1)
            rows.append({
                "synthetic": True,
                "cell_id": f"cal-{cidx}:{tau:.0e}",
                "cal_case": cidx,
                "dim": dim,
                "tau": tau,
                "kernel_family": kf,
                "route": route,
                "rtol": tau,
                "atol": tau * 1e-2,
                "x": math.log10(dim) + math.log10(rev.CAL_T_SPANS[cidx]) - math.log10(tau),
                "targets": {
                    "cpu": base * 2.0 + 0.1 * cidx + 0.03 * tidx * tidx,
                    "serial_wall": base * 1.1 + 0.07 * tidx * tidx,
                    "serial_comp": base * 1.05 + 0.05 * tidx * tidx,
                    "overlap": base * 0.9 + 0.04 * tidx * tidx,
                },
            })
    return rows


def _make_synthetic_confirmation_pairs(tmp_prefix: str = "/tmp/synth_jit", *, ratio: float = 1.5) -> list[dict[str, Any]]:
    """Build 180 synthetic cold pairs (12 cells x 15 pairs, 360 unique PIDs & caches)."""
    pairs: list[dict[str, Any]] = []
    seq = 0
    for cidx, cell in enumerate(rev.CONFIRM_CELLS):
        for blk in range(rev.PAIRS_PER_CELL):
            seq_a, seq_b = seq, seq + 1
            seq += 2
            # Small deterministic variation across cells, bands, and AB/BA orders
            local_ratio = ratio * (1.0 + 0.03 * ((cidx % 3) - 1) + 0.02 * ((blk // 5) - 1) + 0.01 * (1 if blk % 2 == 0 else -1))
            t_b = 0.05 + 0.002 * cidx + 0.0005 * blk
            t_a = t_b * local_ratio
            pairs.append({
                "synthetic": True,
                "cell": list(cell),
                "block": blk,
                "order": "AB" if blk % 2 == 0 else "BA",
                "time_band": blk // 5,
                "A": {
                    "seconds": t_a,
                    "outputs": 101,
                    "gpu": False,
                    "complete": True,
                    "empty_cache": True,
                    "initialization_included": True,
                    "synchronized": True,
                    "pid": f"pid-{10000 + seq_a}",
                    "jit_cache_dir": f"{tmp_prefix}/cache_{seq_a}",
                },
                "B": {
                    "seconds": t_b,
                    "outputs": 101,
                    "gpu": True,
                    "companion_loaded": True,
                    "launch_count": 1,
                    "fallback_count": 0,
                    "cpu_fallback": False,
                    "complete": True,
                    "empty_cache": True,
                    "initialization_included": True,
                    "synchronized": True,
                    "pid": f"pid-{10000 + seq_b}",
                    "jit_cache_dir": f"{tmp_prefix}/cache_{seq_b}",
                    "device_id": 0,
                    "device_name": "NVIDIA GeForce RTX 3070 Ti",
                },
            })
    return pairs


def _make_synthetic_package_and_replay() -> tuple[dict[str, Any], dict[str, Any]]:
    cand = "1" * 40 + "2" * 24
    whl = "3" * 64
    sdist = "4" * 64
    rb = "5" * 64
    pkg_sha = "6" * 64
    rep_sha = "7" * 64
    pkg = {
        "synthetic": True,
        "issuer": "mosaic-build-packager",
        "receipt_sha256": pkg_sha,
        "candidate_sha256": cand,
        "wheel_sha256": whl,
        "sdist_sha256": sdist,
        "s01_rollback_wheel_sha256": rb,
        "wheel_ok": True,
        "sdist_ok": True,
        "origin_relocation_ok": True,
        "missing_fallback_ok": True,
        "rollback_ok": True,
    }
    rep = {
        "synthetic": True,
        "issuer": "mosaic-independent-auditor",
        "receipt_sha256": rep_sha,
        "package_receipt_sha256": pkg_sha,
        "candidate_sha256": cand,
        "wheel_sha256": whl,
        "sdist_sha256": sdist,
        "accepted_steps": 136,
        "audited_steps": 136,
        "false_acceptances": 0,
        "outputs": {"P01": "8" * 64, "P02": "9" * 64},
    }
    return pkg, rep


class TestRecoveryVerifierIndependence(unittest.TestCase):
    def test_verifier_has_no_shared_benchmark_imports(self) -> None:
        src = (ROOT / "tools/replay_recovery_evidence.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = ("benchmarks", "tools.validate_mosaic_shared", "tools.validate_production_recovery")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(any(alias.name.startswith(p) for p in forbidden), alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(any(node.module.startswith(p) for p in forbidden), node.module)


class TestPositiveSyntheticFixture(unittest.TestCase):
    def test_full_positive_synthetic_fixture_zero_fp_and_no_release_authority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            led_res = rev.verify_ledger_and_outputs(
                b["ledger_path"],
                b["out_path"],
                b["refs"],
                b["meta_path"],
                expected_source_tree=b["source_tree"],
                binary_path=b["bin_path"],
                expected_reference_sha256=b["ref_shas"],
                expected_step_fingerprint=b["step_fp"],
                expected_device=b["device"],
                expected_derivative_policy="FUNCTION_ONLY",
                require_gpu=True,
            )
            self.assertTrue(led_res["passed"], led_res["errors"])
            self.assertEqual(led_res["error_count"], 0)
            self.assertEqual(led_res["accepted_steps"], led_res["audited_steps"])
            self.assertEqual(led_res["audited_steps"], led_res["unique_step_ids"])
            self.assertTrue(led_res["step_id_order_exact_match"])
            self.assertTrue(led_res["step_fingerprint_matches_meta"])
            self.assertEqual(led_res["timed_internal_step_count"], led_res["accepted_steps"])
            self.assertEqual(led_res["timed_false_acceptances"], 0)
            self.assertEqual(led_res["outputs_reconstructed"], 101)
            self.assertEqual(led_res["historical_missing_raw_ledger_rows"], 29900)
            self.assertIsNone(led_res["historical_missing_false_acceptances"])
            self.assertEqual(led_res["historical_status"], "unverified")
            # Synthetic guard: zero issuance as real release evidence
            self.assertTrue(led_res["synthetic_only"])
            self.assertFalse(led_res["release_eligible"])
            self.assertFalse(led_res["release_authority"])
            self.assertFalse(led_res["launch_authority"])

            # LOCO positive synthetic check (cross-checked against recovery_loco.py)
            from benchmarks import recovery_loco as rloco
            loco_rows = _make_synthetic_loco_rows()
            rloco_ref = rloco.evaluate([
                {k: v for k, v in r.items() if k != "synthetic"} for r in loco_rows
            ])
            loco_res = rev.verify_loco_design(
                loco_rows,
                frozen_folds=rloco_ref["frozen_folds"],
                calibration_sha256=rloco_ref["calibration_sha256"],
                fit_source="calibration",
                expected_cell_count=12,
                claimed_evaluated_cells=rloco_ref["evaluated_cells"],
                claimed_abstained_cells=rloco_ref["abstained_cells"],
            )
            self.assertTrue(loco_res["passed"], loco_res["errors"])
            self.assertEqual(loco_res["evaluated_cells"] + loco_res["abstained_cells"], 12)
            self.assertEqual(loco_res["per_mode_coverage"], rloco_ref["per_mode_coverage"])
            self.assertFalse(loco_res["release_authority"])

            # Confirmation positive synthetic check (12 cells x 15 pairs = 180)
            pairs = _make_synthetic_confirmation_pairs(f"{td}/jit")
            conf_res = rev.verify_confirmation_stats(
                pairs,
                clock_bound_b=0.05,
                phase="cold",
                gate_passed=True,
                gate_status="achieved",
                expected_device={"device_id": 0, "device_name": "NVIDIA GeForce RTX 3070 Ti"},
                synthetic=True,
            )
            self.assertTrue(conf_res["passed"], conf_res["errors"])
            self.assertEqual(conf_res["valid_pairs"], 180)
            self.assertEqual(conf_res["unique_pids"], 360)
            self.assertEqual(conf_res["unique_jit_caches"], 360)
            self.assertEqual(conf_res["stratum_resample_count"], 27)
            self.assertGreater(conf_res["ratio_ci95"][0], 1.0)
            self.assertGreater(conf_res["log_ci95"][0], 0.05)
            self.assertGreater(conf_res["time_band_log_q025"], 0.0)
            self.assertGreater(conf_res["ab_log_gain"], 0.0)
            self.assertGreater(conf_res["ba_log_gain"], 0.0)
            self.assertTrue(conf_res["synthetic_only"])
            self.assertFalse(conf_res["release_eligible"])
            self.assertFalse(conf_res["release_authority"])

            # Cross-check independent Section F bootstrap numerically against qualification.py
            from benchmarks import qualification as qual
            q_rows = [
                {
                    "cell": p["cell"],
                    "block": p["block"],
                    "order": p["order"],
                    "phase": "cold_single_ivp",
                    "host": "dedicated_host",
                    "policy_sha256": "a" * 64,
                    "disagreement": {"l2": p["cell"][2] * 1e-4, "wrms": p["cell"][2] * 1e-4},
                    "A": {
                        "seconds": p["A"]["seconds"], "outputs": 101, "gpu": False,
                        "complete": True, "empty_cache": True, "initialization_included": True,
                        "synchronized": True, "process": p["A"]["pid"],
                        "l2": p["cell"][2] * 0.1, "wrms": p["cell"][2] * 0.1,
                    },
                    "B": {
                        "seconds": p["B"]["seconds"], "outputs": 101, "gpu": True,
                        "complete": True, "empty_cache": True, "initialization_included": True,
                        "synchronized": True, "process": p["B"]["pid"],
                        "l2": p["cell"][2] * 0.1, "wrms": p["cell"][2] * 0.1,
                    },
                }
                for p in pairs
            ]
            q_res = qual.assess(q_rows)
            self.assertTrue(q_res["passed"])
            self.assertAlmostEqual(conf_res["overall_ratio"], q_res["speed"], places=12)
            self.assertAlmostEqual(conf_res["ratio_ci95"][0], q_res["ci95"][0], places=12)
            self.assertAlmostEqual(conf_res["ratio_ci95"][1], q_res["ci95"][1], places=12)

            # Package receipt separation positive synthetic check
            pkg, rep = _make_synthetic_package_and_replay()
            pkg_res = rev.verify_package_receipt(
                pkg, rep, expected_required_outputs={"P01": "8" * 64, "P02": "9" * 64}
            )
            self.assertTrue(pkg_res["passed"], pkg_res["errors"])
            self.assertTrue(pkg_res["distinct_issuer"])
            self.assertTrue(pkg_res["distinct_receipt_hash"])
            self.assertTrue(pkg_res["synthetic_only"])
            self.assertFalse(pkg_res["release_eligible"])
            self.assertFalse(pkg_res["release_authority"])


class TestNegativeInjections(unittest.TestCase):
    def test_01_tiny_internal_step_mutation_y1_and_t1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            # Mutate a NON-output interior step (t1=0.005) by 1e-12 AND adjust next step y0 to hide discontinuity
            tampered = copy.deepcopy(b["records"])
            idx = next(i for i, r in enumerate(tampered) if abs(r["t1"] - 0.005) < 1e-12)
            tampered[idx]["y1"][0] += 1e-12
            tampered[idx + 1]["y0"][0] += 1e-12
            tp = Path(td) / "tampered_y1.jsonl"
            _write_jsonl(tp, tampered)
            res = rev.verify_ledger_and_outputs(
                tp, b["out_path"], b["refs"], b["meta_path"],
                expected_step_fingerprint=b["step_fp"],
            )
            self.assertFalse(res["passed"])
            self.assertIn("step_fingerprint_mismatch", {e["code"] for e in res["errors"]})

            # Mutate interior step t1 by 1e-12 AND adjust h and next step t0/h to hide gap
            tampered_t = copy.deepcopy(b["records"])
            tampered_t[idx]["t1"] += 1e-12
            tampered_t[idx]["h"] = tampered_t[idx]["t1"] - tampered_t[idx]["t0"]
            tampered_t[idx + 1]["t0"] = tampered_t[idx]["t1"]
            tampered_t[idx + 1]["h"] = tampered_t[idx + 1]["t1"] - tampered_t[idx + 1]["t0"]
            tpt = Path(td) / "tampered_t1.jsonl"
            _write_jsonl(tpt, tampered_t)
            res_t = rev.verify_ledger_and_outputs(
                tpt, b["out_path"], b["refs"], b["meta_path"],
                expected_step_fingerprint=b["step_fp"],
            )
            self.assertFalse(res_t["passed"])
            self.assertIn("step_fingerprint_mismatch", {e["code"] for e in res_t["errors"]})

            # Also verify output endpoint mutation is caught even WITHOUT expected_step_fingerprint
            meta_nofp = dict(b["meta"])
            meta_nofp.pop("step_fingerprint")
            tampered_ep = copy.deepcopy(b["records"])
            ep_idx = next(i for i, r in enumerate(tampered_ep) if abs(r["t1"] - 0.5) < 1e-12)
            tampered_ep[ep_idx]["y1"][0] += 1e-12
            tpep = Path(td) / "tampered_ep.jsonl"
            _write_jsonl(tpep, tampered_ep)
            res_ep = rev.verify_ledger_and_outputs(tpep, b["out_path"], b["refs"], meta_nofp)
            self.assertFalse(res_ep["passed"])
            self.assertIn("output_reconstruction_mismatch", {e["code"] for e in res_ep["errors"]})

    def test_02_duplicate_step_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            tampered = copy.deepcopy(b["records"])
            tampered.insert(5, copy.deepcopy(tampered[5]))
            tp = Path(td) / "dup_id.jsonl"
            _write_jsonl(tp, tampered)
            res = rev.verify_ledger_and_outputs(tp, b["out_path"], b["refs"], b["meta_path"])
            self.assertFalse(res["passed"])
            codes = {e["code"] for e in res["errors"]}
            self.assertIn("duplicate_step_id", codes)
            self.assertIn("step_count_mismatch", codes)

    def test_03_duplicate_json_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            raw_meta = b["meta_path"].read_text(encoding="utf-8")
            # Inject duplicate key into meta JSON
            dup_meta = raw_meta.replace('"success": true,', '"success": true, "success": false,', 1)
            mp = Path(td) / "dup_meta.json"
            mp.write_text(dup_meta, encoding="utf-8")
            with self.assertRaises(rev.VerificationError) as ctx:
                rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], mp)
            self.assertEqual(ctx.exception.code, "duplicate_json_key")

            # Inject duplicate key into step ledger JSONL
            lp = Path(td) / "dup_ledger.jsonl"
            line0 = '{"step_id":0,"step_id":0,"dim":2,"t0":0,"t1":0.01,"h":0.01,"y0":[1,1],"y1":[1,1]}\n'
            lp.write_text(line0, encoding="utf-8")
            with self.assertRaises(rev.VerificationError) as ctx2:
                rev.strict_jsonl_load(lp)
            self.assertEqual(ctx2.exception.code, "duplicate_json_key")

    def test_04_nan_and_infinity_injection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            for token in ("NaN", "Infinity", "-Infinity", "1e500"):
                lp = Path(td) / f"bad_{token}.jsonl"
                lp.write_text(f'{{"step_id":0,"dim":2,"t0":0,"t1":{token},"h":0.01,"y0":[1,1],"y1":[1,1]}}\n', encoding="utf-8")
                with self.assertRaises(rev.VerificationError) as ctx:
                    rev.verify_ledger_and_outputs(lp, b["out_path"], b["refs"], b["meta_path"])
                self.assertIn(ctx.exception.code, {"nonfinite_json_constant", "nonfinite_number"})

            # Also check NaN in Python dict for LOCO and confirmation
            loco_bad = _make_synthetic_loco_rows()
            loco_bad[0]["targets"]["cpu"] = float("nan")
            self.assertFalse(rev.verify_loco_design(loco_bad)["passed"])

            pairs_bad = _make_synthetic_confirmation_pairs(f"{td}/nan_jit")
            pairs_bad[0]["A"]["seconds"] = float("inf")
            self.assertFalse(rev.verify_confirmation_stats(pairs_bad, 0.01, gate_passed=True)["passed"])

    def test_05_wrong_device_identity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            for field, bad_val in (
                ("device_id", 1),
                ("device_name", "NVIDIA GeForce RTX 4090"),
                ("device_uuid", "GPU-ffffffff-ffff-ffff-ffff-ffffffffffff"),
                ("compute_capability", "8.9"),
            ):
                bad_meta = dict(b["meta"])
                bad_meta[field] = bad_val
                res = rev.verify_ledger_and_outputs(
                    b["ledger_path"], b["out_path"], b["refs"], bad_meta,
                    expected_device=b["device"], require_gpu=True,
                )
                self.assertFalse(res["passed"], f"failed to catch {field}={bad_val}")
                self.assertIn("wrong_device", {e["code"] for e in res["errors"]})

            bad_cpu = dict(b["meta"], device_name="CPU Fallback Device")
            res_cpu = rev.verify_ledger_and_outputs(
                b["ledger_path"], b["out_path"], b["refs"], bad_cpu, require_gpu=True,
            )
            self.assertFalse(res_cpu["passed"])
            self.assertIn("wrong_device", {e["code"] for e in res_cpu["errors"]})

    def test_06_duplicated_loco_fold_rows_and_post_holdout_refit(self) -> None:
        rows = _make_synthetic_loco_rows()
        # Exact duplicate cell row
        dup_exact = rows + [copy.deepcopy(rows[0])]
        res1 = rev.verify_loco_design(dup_exact)
        self.assertFalse(res1["passed"])
        self.assertIn("duplicate_cell_id", {e["code"] for e in res1["errors"]})

        # Renamed cell_id with cloned covariates (pseudoreplication)
        cloned = copy.deepcopy(rows[0])
        cloned["cell_id"] = "cal-0:1e-04-rep1"
        res2 = rev.verify_loco_design(rows + [cloned])
        self.assertFalse(res2["passed"])
        codes2 = {e["code"] for e in res2["errors"]}
        self.assertTrue({"duplicate_loco_design", "cloned_covariate"} & codes2)

        # Duplicate (cell, route)
        cr_dup = copy.deepcopy(rows[0])
        cr_dup["cell"] = "cal-0:1e-04"
        cr_dup["cell_id"] = "cal-0:1e-04-alias"
        cr_dup["dim"] = 512
        cr_dup["x"] = math.log10(512) + math.log10(10.0) - math.log10(1e-4)
        rows_cr = copy.deepcopy(rows)
        rows_cr[0]["cell"] = "cal-0:1e-04"
        res3 = rev.verify_loco_design(rows_cr + [cr_dup])
        self.assertFalse(res3["passed"])
        self.assertIn("duplicate_cell_route", {e["code"] for e in res3["errors"]})

        # Post-holdout refit rejected
        res4 = rev.verify_loco_design(rows, fit_source="holdout", post_holdout_refit=True)
        self.assertFalse(res4["passed"])
        self.assertIn("post_holdout_refit", {e["code"] for e in res4["errors"]})

        # Self-leakage in frozen fold rejected
        bad_folds = {
            r["cell_id"]: {
                "design": [r["cal_case"], r["dim"], r["tau"], r["kernel_family"], r["route"], r["rtol"], r["atol"]],
                "train": [r["cell_id"]],
                "x_causal": r["x"],
                "residual_df": 0,
                **{f"pi_{m}_ms": None for m in rev.LOCO_METRICS},
            }
            for r in rows
        }
        canon_sha = _sha256_bytes((json.dumps(bad_folds, sort_keys=True, indent=2) + "\n").encode())
        res5 = rev.verify_loco_design(rows, frozen_folds=bad_folds, calibration_sha256=canon_sha, fit_source="calibration_frozen")
        self.assertFalse(res5["passed"])
        self.assertIn("self_leakage", {e["code"] for e in res5["errors"]})

    def test_07_disguised_cpu_fallback_as_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            mutations = [
                {"fallback_count": 1},
                {"fallback_triggered": 1},
                {"cpu_fallback": True},
                {"cpu_fallback_steps": 2},
                {"gpu_error_fallbacks": 1},
                {"companion_loaded": False},
                {"launch_count": 0},
                {"gpu_suffix_steps": 0},
                {"counters": {**b["meta"]["counters"], "fallbacks": 1}},
            ]
            for mut in mutations:
                bad_meta = copy.deepcopy(b["meta"])
                bad_meta.update(mut)
                res = rev.verify_ledger_and_outputs(
                    b["ledger_path"], b["out_path"], b["refs"], bad_meta, require_gpu=True,
                )
                self.assertFalse(res["passed"], f"failed to catch {mut}")
                self.assertIn("disguised_cpu_fallback", {e["code"] for e in res["errors"]})

    def test_08_wrong_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Confirmation: drop 1 failed pair (179 instead of 180)
            pairs = _make_synthetic_confirmation_pairs(f"{td}/denom")
            res = rev.verify_confirmation_stats(
                pairs[:-1], clock_bound_b=0.01, gate_passed=True,
                claimed_summary={"cold_pairs": 179, "cell_count": 12},
            )
            self.assertFalse(res["passed"])
            self.assertIn("wrong_denominator", {e["code"] for e in res["errors"]})

            # LOCO: dropped cell / mismatched evaluated+abstained denominator
            loco_rows = _make_synthetic_loco_rows()
            res_l = rev.verify_loco_design(
                loco_rows[:-1], expected_cell_count=12,
                claimed_evaluated_cells=0, claimed_abstained_cells=12,
            )
            self.assertFalse(res_l["passed"])
            self.assertIn("wrong_denominator", {e["code"] for e in res_l["errors"]})

    def test_09_package_self_attestation(self) -> None:
        pkg, rep = _make_synthetic_package_and_replay()
        # Same issuer (case-insensitive)
        rep_same_issuer = dict(rep, issuer="MOSAIC-BUILD-PACKAGER")
        res1 = rev.verify_package_receipt(pkg, rep_same_issuer)
        self.assertFalse(res1["passed"])
        self.assertIn("self_attestation", {e["code"] for e in res1["errors"]})

        # Identical receipt SHA-256
        rep_same_sha = dict(rep, receipt_sha256=pkg["receipt_sha256"])
        res2 = rev.verify_package_receipt(pkg, rep_same_sha)
        self.assertFalse(res2["passed"])
        self.assertIn("self_attestation", {e["code"] for e in res2["errors"]})

        # Same file on disk
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "manifest.json"
            fp.write_text(json.dumps(pkg), encoding="utf-8")
            res3 = rev.verify_package_receipt(fp, fp)
            self.assertFalse(res3["passed"])
            self.assertIn("self_attestation", {e["code"] for e in res3["errors"]})

        # Unbound package_receipt_sha256 & mismatched wheel_sha256
        rep_unbound = dict(rep, package_receipt_sha256="f" * 64, wheel_sha256="0" * 64)
        res4 = rev.verify_package_receipt(pkg, rep_unbound)
        self.assertFalse(res4["passed"])
        codes4 = {e["code"] for e in res4["errors"]}
        self.assertIn("unbound_package_receipt", codes4)
        self.assertIn("artifact_sha256_mismatch", codes4)

    def test_10_confirmation_after_failed_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pairs = _make_synthetic_confirmation_pairs(f"{td}/gate")
            res1 = rev.verify_confirmation_stats(
                pairs, clock_bound_b=0.01, gate_passed=False, gate_status="refuted_within_scope",
            )
            self.assertFalse(res1["passed"])
            self.assertIn("confirmation_after_failed_gate", {e["code"] for e in res1["errors"]})

            res2 = rev.verify_confirmation_stats(pairs, clock_bound_b=0.01, gate_passed=None, require_gate=True)
            self.assertFalse(res2["passed"])
            self.assertIn("missing_gate_attestation", {e["code"] for e in res2["errors"]})

    def test_11_missing_q_29900_rows_must_stay_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            bad_meta_fa = dict(b["meta"], historical_missing_raw_ledger_rows=29900, historical_missing_false_acceptances=0)
            res1 = rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], bad_meta_fa)
            self.assertFalse(res1["passed"])
            self.assertIn("fabricated_historical_rows", {e["code"] for e in res1["errors"]})

            bad_meta_ver = dict(b["meta"], historical_missing_raw_ledger_rows=29900, historical_missing_false_acceptances=None, historical_missing_status="verified")
            res2 = rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], bad_meta_ver)
            self.assertFalse(res2["passed"])
            self.assertIn("fabricated_historical_rows", {e["code"] for e in res2["errors"]})

            ok_meta = dict(b["meta"], historical_missing_raw_ledger_rows=29900, historical_missing_false_acceptances=None)
            res3 = rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], ok_meta)
            self.assertTrue(res3["passed"], res3["errors"])
            self.assertIsNone(res3["historical_missing_false_acceptances"])
            self.assertEqual(res3["historical_status"], "unverified")

    def test_12_reused_pid_and_jit_cache_in_cold_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Reused PID (int vs str collision)
            pairs_pid = _make_synthetic_confirmation_pairs(f"{td}/pid")
            pairs_pid[10]["B"]["pid"] = pairs_pid[0]["A"]["pid"]
            res1 = rev.verify_confirmation_stats(pairs_pid, clock_bound_b=0.01, gate_passed=True)
            self.assertFalse(res1["passed"])
            self.assertIn("reused_pid", {e["code"] for e in res1["errors"]})

            # Reused JIT cache directory via path alias (a/../cache_0 == cache_0)
            pairs_cache = _make_synthetic_confirmation_pairs(f"{td}/cache")
            pairs_cache[5]["A"]["jit_cache_dir"] = f"{td}/cache/sub/../cache_0"
            res2 = rev.verify_confirmation_stats(pairs_cache, clock_bound_b=0.01, gate_passed=True)
            self.assertFalse(res2["passed"])
            self.assertIn("reused_jit_cache_dir", {e["code"] for e in res2["errors"]})

    def test_13_unauthorized_derivative_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            for bad_counter in ("fd_rhs_evals", "jvp_evals", "jacobian_evals", "time_deriv_evals"):
                bm = copy.deepcopy(b["meta"])
                bm["counters"][bad_counter] = 3
                res = rev.verify_ledger_and_outputs(
                    b["ledger_path"], b["out_path"], b["refs"], bm,
                    expected_derivative_policy="FUNCTION_ONLY",
                )
                self.assertFalse(res["passed"], f"failed to catch {bad_counter}")
                self.assertIn("unauthorized_derivative_usage", {e["code"] for e in res["errors"]})

            # FD under PROVIDED_ONLY
            bm_prov = copy.deepcopy(b["meta"])
            bm_prov["derivative_policy"] = "PROVIDED_ONLY"
            bm_prov["counters"]["fd_rhs_evals"] = 1
            recs_prov = copy.deepcopy(b["records"])
            for r in recs_prov:
                r["derivative_policy"] = "PROVIDED_ONLY"
            lp = Path(td) / "prov.jsonl"
            _write_jsonl(lp, recs_prov)
            res_p = rev.verify_ledger_and_outputs(
                lp, b["out_path"], b["refs"], bm_prov,
                expected_derivative_policy="PROVIDED_ONLY",
            )
            self.assertFalse(res_p["passed"])
            self.assertIn("unauthorized_derivative_usage", {e["code"] for e in res_p["errors"]})

            # Step-level unauthorized mode ("FD" under FUNCTION_ONLY)
            recs_fd = copy.deepcopy(b["records"])
            recs_fd[2]["derivative_mode_used"] = "FD"
            lp_fd = Path(td) / "fd_step.jsonl"
            _write_jsonl(lp_fd, recs_fd)
            res_s = rev.verify_ledger_and_outputs(
                lp_fd, b["out_path"], b["refs"], b["meta_path"],
                expected_derivative_policy="FUNCTION_ONLY",
            )
            self.assertFalse(res_s["passed"])
            self.assertIn("unauthorized_derivative_mode", {e["code"] for e in res_s["errors"]})

    def test_lying_summary_booleans_and_offset_and_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            lying_meta = dict(b["meta"], false_acceptances=0, passed=True, audited_accept_count=b["meta"]["counters"]["accepted_steps"])
            tampered = copy.deepcopy(b["records"])
            tampered[0]["step_id"] = 999
            lp = Path(td) / "lying.jsonl"
            _write_jsonl(lp, tampered)
            res = rev.verify_ledger_and_outputs(lp, b["out_path"], b["refs"], lying_meta)
            self.assertFalse(res["passed"])

            # Valid non-zero offset sequence 10..10+N-1
            off_recs = copy.deepcopy(b["records"])
            for i, r in enumerate(off_recs):
                r["step_id"] = 10 + i
            off_fp = rev.compute_step_fingerprint(off_recs, expected_offset=10)
            off_meta = dict(b["meta"], step_fingerprint=off_fp)
            lp_off = Path(td) / "offset.jsonl"
            _write_jsonl(lp_off, off_recs)
            res_off = rev.verify_ledger_and_outputs(
                lp_off, b["out_path"], b["refs"], off_meta,
                expected_step_id_offset=10, expected_step_fingerprint=off_fp,
            )
            self.assertTrue(res_off["passed"], res_off["errors"])

            # Confirmation threshold failure when clock_bound_b > log LCB
            pairs = _make_synthetic_confirmation_pairs(f"{td}/bound", ratio=1.10)
            res_b = rev.verify_confirmation_stats(pairs, clock_bound_b=0.5, gate_passed=True)
            self.assertFalse(res_b["passed"])
            self.assertIn("log_lcb_below_clock_bound", {e["code"] for e in res_b["errors"]})


class TestDenseOutputReconstruction(unittest.TestCase):
    def test_dense_monomial_bdf_and_missing_dense_rejection(self) -> None:
        # Exact quadratic trajectory y(t) = [t^2, 1 + 2t] on [0, 1] with single unclipped step
        t_eval = np.linspace(0.0, 1.0, 101, dtype=np.float64)
        # BDF order-2 Nordsieck vector at t=1 (s = t - 1): t^2 = (1+s)^2 = 1 + 2s + s^2; 1+2t = 3 + 2s
        Z = np.array([[1.0, 3.0], [2.0, 2.0], [1.0, 0.0]], dtype=np.float64)
        rec_bdf = {
            "step_id": 0, "method": "BDF", "dim": 2, "order": 2,
            "t0": 0.0, "t1": 1.0, "h": 1.0,
            "y0": [0.0, 1.0], "y1": [1.0, 3.0],
            "stages": Z.ravel().tolist(),
        }
        recon, modes = rev.reconstruct_outputs([rec_bdf], t_eval, 2)
        expected = np.column_stack([t_eval**2, 1.0 + 2.0 * t_eval])
        np.testing.assert_allclose(recon, expected, rtol=1e-13, atol=1e-14)
        self.assertEqual(modes["dense_bdf"], 99)
        self.assertEqual(modes["initial"], 1)
        self.assertEqual(modes["clipped_endpoint"], 1)

        # Explicit dense_coeffs polynomial in theta
        rec_poly = {
            "step_id": 0, "method": "CUSTOM", "dim": 2, "order": 2,
            "t0": 0.0, "t1": 1.0, "h": 1.0,
            "y0": [0.0, 1.0], "y1": [1.0, 3.0],
            "dense_coeffs": [[0.0, 1.0], [0.0, 2.0], [1.0, 0.0]],
        }
        recon_p, modes_p = rev.reconstruct_outputs([rec_poly], t_eval, 2)
        np.testing.assert_allclose(recon_p, expected, rtol=1e-13, atol=1e-14)
        self.assertEqual(modes_p["dense_poly"], 99)

        # Missing dense coeffs for interior point MUST fail explicitly (no linear interp fallback!)
        rec_bare = {k: v for k, v in rec_bdf.items() if k != "stages"}
        with self.assertRaises(rev.VerificationError) as ctx:
            rev.reconstruct_outputs([rec_bare], t_eval, 2)
        self.assertEqual(ctx.exception.code, "missing_dense_coefficients")

    def test_dense_dopri5_tsit5_and_rodas5p_formulas(self) -> None:
        # DOPRI5/TSIT5 on y' = -y, y(0) = [1.0], single step h = 0.1
        y0 = np.array([1.0], dtype=np.float64)
        h = 0.1
        y1 = np.array([math.exp(-h)], dtype=np.float64)
        # Build exact K stages using standalone constants in step_oracle only inside test
        from benchmarks import step_oracle as so
        for name, C, A in (("DOPRI5", so._DOPRI5_C, so._DOPRI5_A), ("TSIT5", so._TSIT5_C, so._TSIT5_A)):
            K = np.zeros((7, 1), dtype=np.float64)
            for s in range(7):
                ys = y0 + h * (A[s, :s] @ K[:s]) if s > 0 else y0
                K[s] = -ys
            y_end = y0 + h * (A[6, :6] @ K[:6])
            rec = {
                "step_id": 0, "method": name, "dim": 1, "order": 5,
                "t0": 0.0, "t1": h, "h": h, "y0": y0.tolist(), "y1": y_end.tolist(),
                "stages": K.ravel().tolist(),
            }
            tq = np.array([0.0, 0.03, 0.07, h], dtype=np.float64)
            recon, modes = rev.reconstruct_outputs([rec], tq, 1)
            np.testing.assert_allclose(recon[:, 0], np.exp(-tq), rtol=1e-7, atol=1e-8)
            self.assertEqual(modes[f"dense_{name.lower()}"], 2)

        # RODAS5P dense output check on y' = -y, single step h = 0.05
        hr = 0.05
        inv_hg = 1.0 / (hr * rev._RODAS_GAMMA)
        W = inv_hg + 1.0
        U = np.zeros((8, 1), dtype=np.float64)
        for s in range(8):
            if s == 0:
                srhs = -y0
            else:
                ys = y0 + (rev._RODAS_A[s, :s] @ U[:s])
                srhs = -ys + ((rev._RODAS_C_MAT[s, :s] / hr) @ U[:s])
            U[s] = srhs / W
        y_end_r = y0 + (rev._RODAS_B @ U)
        rec_r = {
            "step_id": 0, "method": "RODAS5P", "dim": 1, "order": 5,
            "t0": 0.0, "t1": hr, "h": hr, "y0": y0.tolist(), "y1": y_end_r.tolist(),
            "stages": U.ravel().tolist(),
        }
        tqr = np.array([0.0, 0.015, 0.035, hr], dtype=np.float64)
        recon_r, modes_r = rev.reconstruct_outputs([rec_r], tqr, 1)
        np.testing.assert_allclose(recon_r[:, 0], np.exp(-tqr), rtol=1e-7, atol=1e-8)
        self.assertEqual(modes_r["dense_rodas5p"], 2)


class TestRealPreservedArtifacts(unittest.TestCase):
    def test_real_s10_hold_refuses_promotion(self) -> None:
        res = rev.verify_s10_hold(S10_PATH, S06_PATH)
        self.assertTrue(res["passed"], res["errors"])
        self.assertEqual(res["decision"], "HOLD")
        self.assertTrue(res["promotion_refused"])
        self.assertEqual(res["s06_outcome"], "refuted_within_scope")
        self.assertEqual(res["s06_admissible_any_both"], [])
        self.assertEqual(res["cold_confirmation_processes_launched"], 0)
        self.assertEqual(res["historical_missing_raw_ledger_rows"], 29900)
        self.assertIsNone(res["historical_missing_false_acceptances"])
        self.assertEqual(res["historical_status"], "unverified")
        self.assertFalse(res["raw_step_ledgers_replayed"])
        self.assertFalse(res["release_eligible"])
        self.assertFalse(res["release_authority"])

    @unittest.skipUnless(CAL0_DIR.is_dir() and CAL_REFS_DIR.is_dir(), "HDD cal0 archive not mounted")
    def test_real_cal0_readonly_replay(self) -> None:
        before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in CAL0_DIR.iterdir() if p.is_file()}
        res = rev.verify_cal0_archive(CAL0_DIR, CAL_REFS_DIR, replay_ode_equations=True, benchmark_fp_repeats=5)
        after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in CAL0_DIR.iterdir() if p.is_file()}
        self.assertEqual(before, after, "verifier modified evidence directory!")
        self.assertTrue(res["passed"], res["errors"])
        self.assertEqual(res["total_shadow_steps_replayed"], 408)
        self.assertEqual(res["total_outputs_reconstructed"], 303)
        self.assertEqual(res["total_false_acceptances"], 0)
        self.assertFalse(res["release_eligible"])
        self.assertFalse(res["release_authority"])
        fps = set()
        for mode in ("cpu-abstain", "serial-gpu", "probe"):
            m = res["modes"][mode]
            self.assertTrue(m["passed"])
            self.assertEqual(m["accepted_steps"], 136)
            self.assertEqual(m["audited_steps"], 136)
            self.assertEqual(m["unique_step_ids"], 136)
            self.assertTrue(m["step_id_order_exact_match"])
            self.assertEqual(m["false_acceptances"], 0)
            self.assertTrue(m["plain_shadow_bytes_equal"])
            self.assertFalse(m["plain_emits_step_fingerprint"])
            self.assertIsNone(m["timed_internal_step_count"])
            self.assertIsNone(m["timed_false_acceptances"])
            self.assertEqual(len(m["shadow_step_fingerprint"]), 64)
            fps.add(m["shadow_step_fingerprint"])
        self.assertEqual(len(fps), 3)
        self.assertTrue(res["modes"]["probe"]["handoff_continuity_ok"])


class TestReviewRegressionFixes(unittest.TestCase):
    """Regressions for all 5 MAJOR and 5 MINOR independent-review findings."""

    def test_major1_missing_meta_fp_never_certifies_timed_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            meta_no_fp = dict(b["meta"])
            meta_no_fp.pop("step_fingerprint")
            res = rev.verify_ledger_and_outputs(
                b["ledger_path"], b["out_path"], b["refs"], meta_no_fp,
                expected_step_fingerprint=b["step_fp"],
            )
            self.assertTrue(res["passed"], res["errors"])
            self.assertTrue(res["shadow_fingerprint_matches_expected"])
            self.assertIsNone(res["step_fingerprint_matches_meta"])
            self.assertIsNone(res["timed_internal_step_count"])
            self.assertIsNone(res["timed_false_acceptances"])

            res_req = rev.verify_ledger_and_outputs(
                b["ledger_path"], b["out_path"], b["refs"], meta_no_fp,
                expected_step_fingerprint=b["step_fp"],
                require_timed_fingerprint=True,
            )
            self.assertFalse(res_req["passed"])
            self.assertIn("missing_timed_fingerprint", {e["code"] for e in res_req["errors"]})

    def test_major2_hash_format_and_required_bindings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            # Invalid binary_sha256 / traj_sha256 / reference_sha256 formats
            m_bad = dict(b["meta"], binary_sha256="not-hex", traj_sha256="", reference_sha256={"ref_Radau.npy": "bad"})
            res = rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], m_bad)
            codes = {e["code"] for e in res["errors"]}
            self.assertFalse(res["passed"])
            self.assertTrue({"invalid_binary_sha256", "invalid_traj_sha256", "invalid_reference_sha256"} <= codes)

            # binary_path provided with omitted meta.binary_sha256
            m_nobin = dict(b["meta"])
            m_nobin.pop("binary_sha256")
            res_nb = rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], m_nobin, binary_path=b["bin_path"])
            self.assertFalse(res_nb["passed"])
            self.assertIn("missing_binary_sha256", {e["code"] for e in res_nb["errors"]})

            # require_binary_bytes=True without binary_path
            res_req = rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], b["meta"], require_binary_bytes=True)
            self.assertFalse(res_req["passed"])
            self.assertIn("missing_binary_path", {e["code"] for e in res_req["errors"]})

            # meta.reference_sha256 mismatching disk reference_paths
            m_badref = dict(b["meta"], reference_sha256={"ref_Radau.npy": "0" * 64})
            res_br = rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], m_badref)
            self.assertFalse(res_br["passed"])
            self.assertIn("reference_sha256_mismatch", {e["code"] for e in res_br["errors"]})

            # Omitted meta.traj_sha256 rejected by default
            m_notraj = dict(b["meta"])
            m_notraj.pop("traj_sha256")
            res_nt = rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], m_notraj)
            self.assertFalse(res_nt["passed"])
            self.assertIn("missing_traj_sha256", {e["code"] for e in res_nt["errors"]})

    def test_major3_time_band_relabeling_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pairs = _make_synthetic_confirmation_pairs(f"{td}/band")
            # Force band 0 to lose badly so canonical schedule fails 3^3=27 q025
            for p in pairs:
                if p["block"] < 5:
                    p["A"]["seconds"] = p["B"]["seconds"] * 0.70
                else:
                    p["A"]["seconds"] = p["B"]["seconds"] * 1.90
            res_canon = rev.verify_confirmation_stats(pairs, clock_bound_b=0.01, gate_passed=True)
            self.assertFalse(res_canon["passed"])
            self.assertIn("time_band_q025_nonpositive", {e["code"] for e in res_canon["errors"]})

            # Attempt intra-cell relabeling (block % 3) to flip failing stratum test to pass
            relabelled = copy.deepcopy(pairs)
            for p in relabelled:
                p["time_band"] = p["block"] % 3
            res_rel = rev.verify_confirmation_stats(relabelled, clock_bound_b=0.01, gate_passed=True)
            self.assertFalse(res_rel["passed"])
            self.assertIn("time_band_schedule_mismatch", {e["code"] for e in res_rel["errors"]})

            # Valid hash-locked preregistered_band_map works; wrong SHA fails
            bm = {f"{p['cell'][0]}:{p['cell'][1]}:{p['cell'][2]}:{p['block']}": p["block"] // 5 for p in pairs}
            bm_sha = _sha256_bytes(json.dumps(bm, sort_keys=True, separators=(",", ":")).encode())
            res_bad_sha = rev.verify_confirmation_stats(
                pairs, clock_bound_b=0.01, gate_passed=True,
                preregistered_band_map=bm, preregistered_band_map_sha256="0" * 64,
            )
            self.assertFalse(res_bad_sha["passed"])
            self.assertIn("band_map_sha256_mismatch", {e["code"] for e in res_bad_sha["errors"]})
            # Canonical valid run passes with valid bm_sha
            good_pairs = _make_synthetic_confirmation_pairs(f"{td}/band_ok")
            res_ok = rev.verify_confirmation_stats(
                good_pairs, clock_bound_b=0.01, gate_passed=True,
                preregistered_band_map=bm, preregistered_band_map_sha256=bm_sha,
            )
            self.assertTrue(res_ok["passed"], res_ok["errors"])

    def test_major4_package_issuer_obfuscation_nested_and_outputs(self) -> None:
        pkg, rep = _make_synthetic_package_and_replay()
        # Zero-width + NFKC fullwidth obfuscated duplicate issuer
        rep_zw = dict(rep, issuer="mosaic\u200b-build-\uff50ackager")
        res_zw = rev.verify_package_receipt(pkg, rep_zw)
        self.assertFalse(res_zw["passed"])
        self.assertIn("self_attestation", {e["code"] for e in res_zw["errors"]})

        # Nested sibling signer/publisher overlap
        pkg_nest = dict(pkg, meta={"publisher": "Team Alpha"})
        rep_nest = dict(rep, provenance={"signer": "team   alpha"})
        res_n = rev.verify_package_receipt(pkg_nest, rep_nest)
        self.assertFalse(res_n["passed"])
        self.assertIn("self_attestation", {e["code"] for e in res_n["errors"]})

        # File-based checks: rep.receipt_sha256 == pkg_file_sha, and missing package_file_sha256
        with tempfile.TemporaryDirectory() as td:
            pkg_p = Path(td) / "pkg.json"
            rep_p = Path(td) / "rep.json"
            pkg_p.write_text(json.dumps(pkg), encoding="utf-8")
            pkg_fsha = rev.sha256_file(pkg_p)
            rep_nofile = dict(rep)
            rep_p.write_text(json.dumps(rep_nofile), encoding="utf-8")
            res_uf = rev.verify_package_receipt(pkg_p, rep_p)
            self.assertFalse(res_uf["passed"])
            self.assertIn("unbound_package_file", {e["code"] for e in res_uf["errors"]})

            rep_coll = dict(rep, receipt_sha256=pkg_fsha, package_file_sha256=pkg_fsha)
            rep_p.write_text(json.dumps(rep_coll), encoding="utf-8")
            res_col = rev.verify_package_receipt(pkg_p, rep_p)
            self.assertFalse(res_col["passed"])
            self.assertIn("self_attestation", {e["code"] for e in res_col["errors"]})

            # Matching file SHA passes
            rep_ok = dict(rep, package_file_sha256=pkg_fsha)
            rep_p.write_text(json.dumps(rep_ok), encoding="utf-8")
            res_ok = rev.verify_package_receipt(pkg_p, rep_p)
            self.assertTrue(res_ok["passed"], res_ok["errors"])

        # Omitted outputs rejected even when expected_required_outputs is None
        rep_noout = dict(rep)
        rep_noout.pop("outputs")
        res_no = rev.verify_package_receipt(pkg, rep_noout)
        self.assertFalse(res_no["passed"])
        self.assertIn("missing_replay_outputs", {e["code"] for e in res_no["errors"]})

    def test_major5_loco_noisy_clones_and_frozen_pi95_recomputation(self) -> None:
        rows = _make_synthetic_loco_rows()
        # Noisy covariate clone: tau *= 1 + 1e-11
        noisy_x = copy.deepcopy(rows[0])
        noisy_x["cell_id"] = "cal-0:1e-04-noisy"
        noisy_x["tau"] *= 1.0 + 1e-11
        noisy_x["x"] = math.log10(noisy_x["dim"]) + math.log10(rev.CAL_T_SPANS[0]) - math.log10(noisy_x["tau"])
        res_nx = rev.verify_loco_design(rows + [noisy_x])
        self.assertFalse(res_nx["passed"])
        self.assertIn("cloned_covariate", {e["code"] for e in res_nx["errors"]})

        # Noisy target clone (different x, targets perturbed by 1e-14)
        noisy_t = copy.deepcopy(rows[0])
        noisy_t["cell_id"] = "cal-0:1e-05-noisy-t"
        noisy_t["tau"] = 3e-5
        noisy_t["x"] = math.log10(noisy_t["dim"]) + math.log10(rev.CAL_T_SPANS[0]) - math.log10(noisy_t["tau"])
        noisy_t["targets"]["cpu"] *= 1.0 + 1e-14
        res_nt = rev.verify_loco_design(rows + [noisy_t])
        self.assertFalse(res_nt["passed"])
        self.assertIn("cloned_targets", {e["code"] for e in res_nt["errors"]})

        # Frozen PI95 without calibration_rows sets pi95_recomputed=False and fails if required
        from benchmarks import recovery_loco as rloco
        cal_ref = rloco.evaluate([{k: v for k, v in r.items() if k != "synthetic"} for r in rows])
        res_fr_no = rev.verify_loco_design(
            rows, frozen_folds=cal_ref["frozen_folds"],
            calibration_sha256=cal_ref["calibration_sha256"],
            fit_source="calibration_frozen",
        )
        self.assertTrue(res_fr_no["passed"], res_fr_no["errors"])
        self.assertFalse(res_fr_no["pi95_recomputed"])
        self.assertTrue(res_fr_no["synthetic_only"])
        self.assertFalse(res_fr_no["release_eligible"])

        res_fr_req = rev.verify_loco_design(
            rows, frozen_folds=cal_ref["frozen_folds"],
            calibration_sha256=cal_ref["calibration_sha256"],
            fit_source="calibration_frozen",
            require_pi95_recomputation=True,
        )
        self.assertFalse(res_fr_req["passed"])
        self.assertIn("unverified_frozen_pi95", {e["code"] for e in res_fr_req["errors"]})

        # Tampered frozen PI95 caught when calibration_rows provided
        tampered_folds = copy.deepcopy(cal_ref["frozen_folds"])
        for f in tampered_folds.values():
            if f["pi_cpu_ms"] is not None:
                f["pi_cpu_ms"][1] += 10.0
                break
        tf_sha = _sha256_bytes(rloco.freeze_bytes(tampered_folds))
        res_fr_tam = rev.verify_loco_design(
            rows, frozen_folds=tampered_folds, calibration_sha256=tf_sha,
            calibration_rows=rows, fit_source="calibration_frozen",
            require_pi95_recomputation=True,
        )
        self.assertFalse(res_fr_tam["passed"])
        self.assertTrue(res_fr_tam["pi95_recomputed"])
        self.assertIn("fold_pi_mismatch", {e["code"] for e in res_fr_tam["errors"]})

    def test_minor1_types_unmasked_derivative_and_declared_policy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            # Negative launch_count / gpu_suffix_steps, non-bool cpu_fallback / companion_loaded
            bm = dict(b["meta"], launch_count=-1, gpu_suffix_steps=-2, cpu_fallback=0, companion_loaded="yes")
            res = rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], bm, require_gpu=True)
            codes = {e["code"] for e in res["errors"]}
            self.assertFalse(res["passed"])
            self.assertIn("invalid_fallback_flag", codes)
            self.assertIn("invalid_fallback_counter", codes)

            # Declared meta.derivative_policy enforced even when expected_derivative_policy=None
            # AND top-level meta.fd_rhs_evals=2 cannot be masked by counters.fd_rhs_evals=0
            bm_pol = copy.deepcopy(b["meta"])
            bm_pol["fd_rhs_evals"] = 2
            res_p = rev.verify_ledger_and_outputs(b["ledger_path"], b["out_path"], b["refs"], bm_pol)
            self.assertFalse(res_p["passed"])
            self.assertIn("unauthorized_derivative_usage", {e["code"] for e in res_p["errors"]})

            # Step deriv_mode="FD" cannot be masked by derivative_mode_used="NONE"
            recs = copy.deepcopy(b["records"])
            recs[0]["deriv_mode"] = "FD"
            lp = Path(td) / "masked_deriv.jsonl"
            _write_jsonl(lp, recs)
            res_m = rev.verify_ledger_and_outputs(lp, b["out_path"], b["refs"], b["meta_path"])
            self.assertFalse(res_m["passed"])
            self.assertIn("unauthorized_derivative_mode", {e["code"] for e in res_m["errors"]})

    def test_minor2_signed_zero_trailing_step_continuity_and_mixed_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) Signed zero -0.0 vs +0.0 on clipped endpoint
            t_grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)
            recs = []
            for sid in range(100):
                t0, t1 = float(t_grid[sid]), float(t_grid[sid + 1])
                recs.append({
                    "step_id": sid, "method": "DOPRI5", "dim": 1, "order": 5,
                    "t0": t0, "t1": t1, "h": t1 - t0, "y0": [0.0], "y1": [0.0],
                })
            traj = np.zeros((101, 1), dtype="<f8")
            traj_neg0 = traj.copy()
            traj_neg0[50, 0] = -0.0
            lp = Path(td) / "z.jsonl"
            _write_jsonl(lp, recs)
            meta = {
                "synthetic": True, "gpu": False, "t_end": 1.0,
                "step_fingerprint": rev.compute_step_fingerprint(recs),
                "traj_sha256": rev.compute_traj_sha256(1, 101, 100, traj_neg0),
                "counters": {"accepted_steps": 100, "fallbacks": 0},
            }
            res_z = rev.verify_ledger_and_outputs(lp, traj_neg0, None, meta)
            self.assertFalse(res_z["passed"])
            self.assertIn("output_reconstruction_mismatch", {e["code"] for e in res_z["errors"]})

            # 2) Trailing step past t_end
            b = _make_synthetic_bundle(Path(td))
            recs_trail = copy.deepcopy(b["records"])
            recs_trail.append({
                "step_id": len(recs_trail), "method": "DOPRI5", "dim": 2, "order": 5,
                "t0": 1.0, "t1": 1.1, "h": 0.1,
                "y0": recs_trail[-1]["y1"], "y1": recs_trail[-1]["y1"],
            })
            lp_tr = Path(td) / "trail.jsonl"
            _write_jsonl(lp_tr, recs_trail)
            meta_tr = copy.deepcopy(b["meta"])
            meta_tr["counters"]["accepted_steps"] = len(recs_trail)
            meta_tr["step_fingerprint"] = rev.compute_step_fingerprint(recs_trail)
            res_tr = rev.verify_ledger_and_outputs(lp_tr, b["out_path"], b["refs"], meta_tr)
            self.assertFalse(res_tr["passed"])
            self.assertIn("trailing_step_past_t_end", {e["code"] for e in res_tr["errors"]})

            # 3) Tiny 1e-13 continuity jump rejected by default continuity_tol=0.0
            recs_j = copy.deepcopy(b["records"])
            recs_j[1]["y0"][0] += 1e-13
            lp_j = Path(td) / "jump.jsonl"
            _write_jsonl(lp_j, recs_j)
            res_j = rev.verify_ledger_and_outputs(lp_j, b["out_path"], b["refs"], b["meta_path"])
            self.assertFalse(res_j["passed"])
            self.assertIn("state_discontinuity", {e["code"] for e in res_j["errors"]})

            # 4) Mixed trajectory: 1 dense_poly interior output + clipped endpoint with 1e-13 error
            t_mix = np.array([0.0, 0.25, 0.5, 1.0], dtype=np.float64)
            rec_mix = [
                {
                    "step_id": 0, "method": "CUSTOM", "dim": 1, "order": 2,
                    "t0": 0.0, "t1": 0.5, "h": 0.5, "y0": [0.0], "y1": [0.5],
                    "dense_coeffs": [[0.0], [0.5]],
                },
                {
                    "step_id": 1, "method": "CUSTOM", "dim": 1, "order": 2,
                    "t0": 0.5, "t1": 1.0, "h": 0.5, "y0": [0.5], "y1": [1.0],
                },
            ]
            lp_mix = Path(td) / "mix.jsonl"
            _write_jsonl(lp_mix, rec_mix)
            traj_mix_bad = np.array([[0.0], [0.25], [0.5], [1.0 + 1e-13]], dtype="<f8")
            meta_mix = {
                "synthetic": True, "gpu": False, "t_end": 1.0,
                "step_fingerprint": rev.compute_step_fingerprint(rec_mix),
                "traj_sha256": rev.compute_traj_sha256(1, 4, 2, traj_mix_bad),
                "counters": {"accepted_steps": 2, "fallbacks": 0},
            }
            res_mix = rev.verify_ledger_and_outputs(lp_mix, traj_mix_bad, None, meta_mix, expected_n_outputs=4, t_eval=t_mix)
            self.assertFalse(res_mix["passed"])
            self.assertIn("output_reconstruction_mismatch", {e["code"] for e in res_mix["errors"]})

    @unittest.skipUnless(CAL0_DIR.is_dir() and CAL_REFS_DIR.is_dir(), "HDD cal0 archive not mounted")
    def test_minor3_cal0_plain_fp_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            copy_dir = Path(td) / "cal0_copy"
            copy_dir.mkdir()
            for item in CAL0_DIR.iterdir():
                if item.is_file():
                    (copy_dir / item.name).write_bytes(item.read_bytes())
            # Inject a wrong step_fingerprint into plain cpu-abstain.json
            pm_path = copy_dir / "cpu-abstain.json"
            pm = json.loads(pm_path.read_text(encoding="utf-8"))
            pm["step_fingerprint"] = "0" * 64
            pm_path.write_text(json.dumps(pm), encoding="utf-8")
            res = rev.verify_cal0_archive(copy_dir, CAL_REFS_DIR, replay_ode_equations=False, benchmark_fp_repeats=0)
            self.assertFalse(res["passed"])
            self.assertIn("plain_shadow_fingerprint_mismatch", {e["code"] for e in res["errors"]})
            self.assertIsNone(res["modes"]["cpu-abstain"]["timed_internal_step_count"])
            self.assertIsNone(res["modes"]["cpu-abstain"]["timed_false_acceptances"])

    def test_minor4_confirmation_strict_gpu_fields_types_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Missing non-fallback fields on GPU arm
            pairs_miss = _make_synthetic_confirmation_pairs(f"{td}/m")
            for k in ("companion_loaded", "launch_count", "fallback_count", "cpu_fallback"):
                p_copy = copy.deepcopy(pairs_miss)
                p_copy[0]["B"].pop(k)
                r = rev.verify_confirmation_stats(p_copy, 0.01, gate_passed=True)
                self.assertFalse(r["passed"], f"failed to catch missing {k}")
                self.assertIn("disguised_cpu_fallback", {e["code"] for e in r["errors"]})

            # Float outputs=101.0 and float pid=10000.0 rejected
            pairs_fl = _make_synthetic_confirmation_pairs(f"{td}/fl")
            pairs_fl[0]["A"]["outputs"] = 101.0
            pairs_fl[0]["A"]["pid"] = 10000.0
            r_fl = rev.verify_confirmation_stats(pairs_fl, 0.01, gate_passed=True)
            codes_fl = {e["code"] for e in r_fl["errors"]}
            self.assertFalse(r_fl["passed"])
            self.assertIn("invalid_outputs", codes_fl)
            self.assertIn("missing_pid", codes_fl)

            # Tampered overall_ratio and ratio_ci95 rejected
            pairs_s = _make_synthetic_confirmation_pairs(f"{td}/s")
            r_s = rev.verify_confirmation_stats(
                pairs_s, 0.01, gate_passed=True,
                claimed_summary={"overall_ratio": 9.99, "ratio_ci95": [1.1, 9.9]},
            )
            self.assertFalse(r_s["passed"])
            self.assertIn("summary_mismatch", {e["code"] for e in r_s["errors"]})

    def test_minor5_partial_oracle_none_nan_frozen_fold_and_loco_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = _make_synthetic_bundle(Path(td))
            res = rev.verify_ledger_and_outputs(
                b["ledger_path"], b["out_path"], b["refs"], b["meta_path"],
                rhs=lambda t, y: y, rodas_W_banded=None,
            )
            self.assertTrue(res["passed"], res["errors"])
            self.assertFalse(res["ode_equations_replayed"])
            self.assertIsNone(res["max_replayed_wrms"])
            self.assertIsNone(res["max_replayed_bwd_err"])

            # Python NaN inside frozen_folds caught cleanly (no uncaught ValueError)
            rows = _make_synthetic_loco_rows()
            nan_folds = {r["cell_id"]: {"design": [], "train": [], "x_causal": float("nan"), "residual_df": 0} for r in rows}
            res_nan = rev.verify_loco_design(rows, frozen_folds=nan_folds, fit_source="calibration_frozen")
            self.assertFalse(res_nan["passed"])
            self.assertIn("nonfinite_frozen_fold", {e["code"] for e in res_nan["errors"]})
            self.assertIn("synthetic_only", res_nan)
            self.assertFalse(res_nan["release_eligible"])


if __name__ == "__main__":
    unittest.main()
