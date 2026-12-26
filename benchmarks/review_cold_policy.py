"""Read-only v1.0p review. No calibration, host relabeling, or timing reruns."""
from __future__ import annotations

import json
import statistics

from benchmarks.run_v10p_qualification import (
    CELLS, DEFAULT_N01_POLICY, DEFAULT_OUT_DIR, DEFAULT_POLICY, admission_table,
    paired_bootstrap_summary, qualify, sha256_file, verify_frozen_policy,
)


def review():
    policy = verify_frozen_policy(DEFAULT_POLICY, DEFAULT_N01_POLICY)
    cells = admission_table(policy)
    archived = json.loads((DEFAULT_OUT_DIR / "QUALIFICATION.json").read_text())
    phases = {}
    data = {}
    for phase in ("cold", "warm"):
        src = DEFAULT_OUT_DIR / (phase + "_pairs.jsonl")
        digest = sha256_file(src)
        if digest != archived[phase + "_pairs_jsonl_sha256"]:
            raise ValueError(f"{phase} source changed")
        rows = data[phase] = [json.loads(line) for line in src.read_text().splitlines()]
        summary = paired_bootstrap_summary(rows, expected_cells=CELLS,
                                           required_phase=phase + "_single_ivp", allow_shared=True)
        if summary["failures"] or summary["missing"]:
            raise ValueError(f"{phase} failed diagnostic replay")
        phases[phase] = {
            "diagnostic_only": True, "sha256": digest,
            "hosts": sorted({r["host"] for r in rows}),
            "accepted_steps_both_arms": sum(r[k]["counters"]["accepted_steps"] for r in rows for k in "AB"),
            **{k: summary[k] for k in ("valid", "speed", "ci95", "families", "gpu_pairs")},
        }
    for entry in cells:
        warm = [r for r in data["warm"] if r["cell"] == entry["cell"]]
        # Diagnostic sensitivity only. Never feed this quantity into calibration.
        entry["diagnostic_warm_margin_ms"] = statistics.median(
            1000 * (0.8 * r["A"]["seconds"] - r["B"]["seconds"]) for r in warm)
    return {
        "historical_decision": archived["provisional_release_decision"],
        "new_review": qualify(data["cold"], data["warm"], policy),
        "policy_sha256": policy["policy_sha256"], "diagnostics": phases,
        "cost_estimates": cells,
    }


if __name__ == "__main__":
    print(json.dumps(review(), ensure_ascii=False, indent=2, allow_nan=False))
