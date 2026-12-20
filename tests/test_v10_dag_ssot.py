from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SSOT_DIR = ROOT / "docs/ssot/mosaic-v1.0-prod-20261214"


def test_v10_dag_renderer_is_in_sync():
    completed = subprocess.run(
        [sys.executable, "tools/render_mosaic_v10_plan.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_v10_dag_validator_and_negative_probes_pass():
    completed = subprocess.run(
        [sys.executable, "tools/validate_mosaic_v10_plan.py", "--require-repo"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["status"] == "VALID"
    assert payload["summary"]["nodes"] == 12
    assert payload["summary"]["theory_steps"] == 120
    assert payload["summary"]["coding_steps"] == 120
    assert payload["negative_probes_passed"] == 4


def test_v10_dag_encodes_polyalgorithmic_cowork_cuda_and_libtorch_contracts():
    dag = json.loads((SSOT_DIR / "DAG.json").read_text(encoding="utf-8"))
    raw = json.dumps(dag, ensure_ascii=False)
    assert dag["topology_locked"] is True
    assert dag["new_nodes_permitted"] is False
    assert dag["baseline"]["dae_scope"] == "research"
    assert dag["baseline"]["libtorch_policy"] == "libtorch_first_cpp20_cuda_coexecution"
    for marker in [
        "VigilODE",
        "LibTorch",
        "at::cuda::CUDAStream",
        "nvrtc_fused_rhs_residual_wrms_kernel",
        "causal_rosenbrock_stage_sweep_kernel",
        "reduced_topology_h0_h1_kernel",
        "batched_bordered_pseudo_arclength_kernel",
        "poly_quotient_horner_kernel",
        "torch::nn::Module",
        "at::cuda::CUDAGraph",
        "WorkModel-Cowork",
    ]:
        assert marker in raw, f"missing core architectural marker: {marker}"


def test_release_requires_complete_cold_single_ivp_cohort():
    dag = json.loads((SSOT_DIR / "DAG.json").read_text(encoding="utf-8"))
    targets = dag["g0_mosaic_targets"]
    gate = targets["cold_single_ivp"]
    assert gate["required_for_production"] is True
    assert gate["include_initialization_and_jit"] is True
    assert gate["missing_pair_blocks_release"] is True
    assert gate["bootstrap_ci95_lower_exclusive"] == 1.0
    assert gate["family_geomean_min"] == 1.0
    assert targets["matched_error_targets"] == [1e-4, 1e-6, 1e-8]
    assert targets["paired_abba_blocks"] == 15
    assert targets["bootstrap_samples"] == 10_000
    assert [
        (c["model"], c["dimensions"], c["interval"], c["boundary"])
        for c in gate["cohort"]
    ] == [
        ("brusselator_1d", [512, 2048], [0, 10], "dirichlet"),
        ("gray_scott_2d", [2048], [0, 100], "neumann_zero"),
        ("allen_cahn_2d", [4096], [0, 10], "periodic"),
    ]
    for node in dag["nodes"][-2:]:
        assert any("cold_single_ivp" in a["criterion"] for a in node["acceptance"])


def test_documented_work_counters_follow_abi():
    def fields(path):
        text = path.read_text(encoding="utf-8")
        body = text.split("typedef struct mosaic_work_counters {", 1)[1]
        return body.split("} mosaic_work_counters;", 1)[0].split()

    assert fields(SSOT_DIR / "INTERFACES.md") == fields(ROOT / "include/mosaic_ode/c_api.h")


def test_n03_preparation_matches_contract():
    node = json.loads((SSOT_DIR / "DAG.json").read_text(encoding="utf-8"))["nodes"][2]
    path = ROOT / node["record_directory"] / "START_SPEC.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    assert spec["node_id"] == node["id"] == "M10-N03"
    assert spec["resource_limits"] == node["resource_limits"]
    assert spec["input_ports"] == [p["port"] for p in node["required_inputs"]]
    assert spec["status"] == "PLANNING_ONLY"
    cases = {case["id"]: case for case in spec["score_fixtures"]}
    assert cases["scale_overflow"]["expected"] == "reject"
    assert cases["score_overflow"]["expected"] == "finite_or_numerical_failure"
    assert cases["underflow_square"]["score"] == 1e-200
    assert spec["parity_ulp_max"] == 4
    assert spec["source_map"]
    for entry in spec["source_map"]:
        assert (ROOT / entry["existing"]).is_file()
