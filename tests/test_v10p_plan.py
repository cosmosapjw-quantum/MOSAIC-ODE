"""Validate MOSAIC-V10P-PRODGRADE-20261226 SSOT plan integrity and frozen parent ledgers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_v10p_plan_render_and_validate():
    for script, flag in [
        ("tools/render_mosaic_v10p_plan.py", "--check"),
        ("tools/validate_mosaic_v10p_plan.py", "--require-repo"),
    ]:
        res = subprocess.run(
            [sys.executable, str(ROOT / script), flag],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{script} {flag} failed:\n{res.stdout}\n{res.stderr}"
    payload = json.loads(
        subprocess.check_output(
            [sys.executable, str(ROOT / "tools/validate_mosaic_v10p_plan.py"), "--require-repo"],
            cwd=ROOT,
            text=True,
        )
    )
    assert payload["status"] == "VALID"
    assert payload["summary"]["nodes"] == 6
    assert payload["summary"]["theory_steps"] == 30
    assert payload["summary"]["coding_steps"] == 30
    assert payload["summary"]["ports"] == 12
    assert payload["negative_probes_passed"] == 4
