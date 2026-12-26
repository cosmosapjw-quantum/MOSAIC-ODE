from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

REQUIRED = [
    "AGENTS.md",
    "SSOT.json",
    "SSOT.md",
    "SSOT_REMEDIATION.json",
    "SSOT_PRODGRADE.json",
    "bootstrap/manifest.json",
    "docs/ssot/mosaic-v1.0-prod-20261214/DAG.json",
    "docs/ssot/mosaic-v1.0-prod-20261214/TOPOLOGY_LOCK.json",
    "docs/ssot/mosaic-v1.0-prod-20261214/PLAN_MANIFEST.json",
    "docs/ssot/mosaic-v1.0r-promote-20261225/DAG.json",
    "docs/ssot/mosaic-v1.0r-promote-20261225/TOPOLOGY_LOCK.json",
    "docs/ssot/mosaic-v1.0r-promote-20261225/PLAN_MANIFEST.json",
    "docs/ssot/mosaic-v1.0p-prodgrade-20261226/DAG.json",
    "docs/ssot/mosaic-v1.0p-prodgrade-20261226/TOPOLOGY_LOCK.json",
    "docs/ssot/mosaic-v1.0p-prodgrade-20261226/PLAN_MANIFEST.json",
    "research/mosaic_v10/EXECUTION_STATE.json",
    "research/mosaic_v10r_promote/EXECUTION_STATE.json",
    "research/mosaic_v10p_prodgrade/EXECUTION_STATE.json",
    "tools/render_mosaic_v10_plan.py",
    "tools/validate_mosaic_v10_plan.py",
    "tools/render_mosaic_v10r_plan.py",
    "tools/validate_mosaic_v10r_plan.py",
    "tools/render_mosaic_v10p_plan.py",
    "tools/validate_mosaic_v10p_plan.py",
    "harness/SCIENTIFIC_CONTRACT.md",
    "benchmarks/result_store.py",
    "harness/tools/solver_views.py",
    "scripts/backup.py",
    "tests/test_result_store.py",
    "tests/test_backup.py",
    "harness/VALIDATION_MATRIX.md",
    "harness/RUN_STATE.md",
    "harness/DECISION_LOG.md",
    "harness/FAILURE_LOG.md",
    ".agents/skills/mosaic-research-loop/SKILL.md",
    ".agents/skills/mosaic-coding-loop/SKILL.md",
    ".agents/skills/mosaic-topology-eess/SKILL.md",
    ".agents/skills/mosaic-homotopy-root/SKILL.md",
    ".agents/skills/mosaic-cuda-loop/SKILL.md",
    ".agents/skills/mosaic-online-learning/SKILL.md",
    ".agents/skills/mosaic-independent-review/SKILL.md",
]

missing = [item for item in REQUIRED if not (ROOT / item).is_file()]
if missing:
    raise SystemExit("missing required harness files: " + ", ".join(missing))
manifest = json.loads((ROOT / "bootstrap/manifest.json").read_text())
if manifest.get("project") != "MOSAIC-ODE":
    raise SystemExit("bootstrap manifest project mismatch")
if manifest.get("dae_scope") != "research":
    raise SystemExit("DAE scope must remain research in the bootstrap")

for script, flag in [
    ("tools/render_mosaic_v10_plan.py", "--check"),
    ("tools/validate_mosaic_v10_plan.py", "--require-repo"),
    ("tools/render_mosaic_v10r_plan.py", "--check"),
    ("tools/validate_mosaic_v10r_plan.py", "--require-repo"),
    ("tools/render_mosaic_v10p_plan.py", "--check"),
    ("tools/validate_mosaic_v10p_plan.py", "--require-repo"),
]:
    completed = subprocess.run(
        [sys.executable, str(ROOT / script), flag],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise SystemExit(f"{script} {flag} failed:\n{completed.stdout}\n{completed.stderr}")

print(f"MOSAIC-ODE harness valid: {len(REQUIRED)} required files present + v1.0 12-node, v1.0r 6-node & v1.0p 6-node DAG SSOTs verified")
