"""Verify the 6-node HOLD-remediation DAG SSOT and coexistence with frozen v1.0 closeout."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_v10r_plan_valid_and_frozen_v10_intact():
    for script, flag in [
        ("tools/render_mosaic_v10r_plan.py", "--check"),
        ("tools/validate_mosaic_v10r_plan.py", "--require-repo"),
    ]:
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / script), flag],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        if flag == "--check":
            assert payload["mismatched_or_updated"] == []
        else:
            assert payload["status"] == "VALID"
            assert payload["summary"]["nodes"] == 6
            assert payload["summary"]["theory_steps"] == 30
            assert payload["summary"]["coding_steps"] == 30
            assert payload["negative_probes_passed"] == 4

    dag = json.loads((ROOT / "docs/ssot/mosaic-v1.0r-promote-20261225/DAG.json").read_text())
    assert dag["llm_execution_policy"] == "gemini_only_no_local_llm_no_bonsai_27b"
    assert dag["execution_policy"]["local_llm_permitted"] is False
    assert dag["execution_policy"]["bonsai_27b_permitted"] is False

    frozen = json.loads((ROOT / "SSOT.json").read_text())
    assert frozen["plan_id"] == "MOSAIC-V10-PROD-20261214"
    assert frozen["status"] == "DAG_CLOSED"
    assert frozen["release_decision"] == "HOLD"
