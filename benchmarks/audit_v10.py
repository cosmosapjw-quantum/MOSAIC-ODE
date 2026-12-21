"""Read stored results without counting unavailable modules as runs."""

import json
import math
from pathlib import Path
from weaveode.interaction import pairwise_log_cost_interaction
from .qualification import CELLS, assess, matching


def audit(d):
    ledger = json.loads((d / "INTERACTION_LEDGER.json").read_text())
    measured = ledger["measurements"]
    missing = ledger["unavailable"]
    expected = {"B", "BTE", "BTH", "BEH", "BWM", "BGETH", "BGETHMW", "BAGETHMW"}
    if (
        expected - (measured.keys() | missing.keys())
        or measured.keys() & missing.keys()
    ):
        raise ValueError("incomplete interaction ledger")
    for pair, value in ledger["pairwise_log_cost_interaction"].items():
        cases = [measured[k] for k in ("B", "B" + pair[0], "B" + pair[1], "B" + pair)]
        if not all(
            matching(1e-4, min(e), max(e), 0.0)
            for e in zip(*(c["errors"] for c in cases), strict=True)
        ):
            raise ValueError("unmatched interaction")
        if not math.isclose(
            value, pairwise_log_cost_interaction(*(c["seconds"] for c in cases))
        ):
            raise ValueError("interaction mismatch")

    def read(name):
        return [json.loads(line) for line in (d / name).read_text().splitlines()]

    cpu = read("cpu_diagnostic.jsonl")
    if [tuple(c["cell"]) for c in cpu] != list(CELLS):
        raise ValueError("missing diagnostic")
    failed = [
        c["cell"]
        for c in cpu
        if c.get("outputs") != 101
        or not all(
            e + diff <= c["cell"][2] and diff <= c["cell"][2] / 100
            for e, diff in zip(c["errors"], c["disagreement"], strict=True)
        )
    ]
    pairs = read("cold_pairs.jsonl")
    return dict(
        cold=assess(pairs),
        cpu_target_misses=failed,
        unmeasured=list(missing),
        interaction_count=len(ledger["pairwise_log_cost_interaction"]),
        warm_pairs=len(read("warm_pairs.jsonl")),
    )


if __name__ == "__main__":
    print(
        json.dumps(audit(Path("research/mosaic_v10/N11")), ensure_ascii=False, indent=2)
    )
