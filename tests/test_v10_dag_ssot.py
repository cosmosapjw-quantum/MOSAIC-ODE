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
