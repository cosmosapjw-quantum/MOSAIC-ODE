#!/usr/bin/env python3
"""Validate MOSAIC-V10P-PRODGRADE-20261226 finite 6-node DAG SSOT integrity."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SSOT_DIR = ROOT / "docs/ssot/mosaic-v1.0p-prodgrade-20261226"
EXPECTED_IDS = [f"M10P-N{i:02d}" for i in range(1, 7)]
ALLOWED_FAILURE_CLASSES = {
    "theory",
    "numerical",
    "implementation",
    "gpu_runtime",
    "environment",
    "input_dependency",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_topology_sha256(dag: dict) -> str:
    payload = {
        "node_ids": [n["id"] for n in dag["nodes"]],
        "edges": [
            {
                "id": n["id"],
                "required_inputs": n["required_inputs"],
                "decision_dependencies": n["decision_dependencies"],
                "depends_on": n["depends_on"],
            }
            for n in dag["nodes"]
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def graph_checks(dag: dict) -> dict[str, object]:
    nodes = dag.get("nodes", [])
    require([n["id"] for n in nodes] == EXPECTED_IDS, "node universe must remain strictly M10P-N01..M10P-N06")
    require(dag.get("node_limit") == 6, "node_limit must remain 6")
    require(dag.get("topology_locked") is True, "topology_locked must be true")
    require(dag.get("new_nodes_permitted") is False, "new_nodes_permitted must be false")
    require(dag.get("allowed_node_ids") == EXPECTED_IDS, "allowed_node_ids mismatch")
    require(dag.get("root_node") == EXPECTED_IDS[0], "root_node must be M10P-N01")
    require(dag.get("final_node") == EXPECTED_IDS[-1], "final_node must be M10P-N06")
    require(
        dag.get("parent_frozen_plans") == ["MOSAIC-V10-PROD-20261214", "MOSAIC-V10R-PROMOTE-20261225"],
        "parent_frozen_plans mismatch",
    )
    require(dag.get("llm_execution_policy") == "gemini_only_no_local_llm_no_bonsai_27b", "llm_execution_policy mismatch")
    require(dag["baseline"].get("dae_scope") == "research", "DAE scope must remain research")
    require(dag["baseline"].get("gpu_performance_claim") is False, "baseline cannot claim unverified GPU speedup")
    require(dag["execution_policy"].get("implicit_node_creation") is False, "node proliferation enabled")
    require(dag["execution_policy"].get("automatic_next_versions") == 0, "automatic next versions forbidden")
    require(dag["execution_policy"].get("local_llm_permitted") is False, "local LLM forbidden")
    require(dag["execution_policy"].get("bonsai_27b_permitted") is False, "Bonsai 27B forbidden")

    by_id = {n["id"]: n for n in nodes}
    ports: dict[str, str] = {}
    required_fields = [
        "title", "short_label", "node_contract_file", "record_directory",
        "objective", "inputs", "outputs", "assumptions", "non_goals",
        "source_paths", "proposed_paths", "interfaces", "acceptance",
        "failure_modes", "resource_limits", "fallback", "completion_contract",
        "verification_commands",
    ]
    for node in nodes:
        nid = node["id"]
        for field in required_fields:
            require(bool(node.get(field)), f"{nid}: missing required contract field {field}")
        expected_state = "ready" if nid == EXPECTED_IDS[0] else "planned"
        require(node.get("execution_state") == expected_state, f"{nid}: unexpected frozen execution_state")
        require(
            node.get("outcome") is None and node.get("evidence_status") == "planned_not_executed",
            f"{nid}: frozen planning snapshot cannot claim runtime outcome",
        )
        for track, prefix in [("theory_sketch", "R"), ("coding_sketch", "C")]:
            steps = node.get(track, [])
            require(
                [s["id"] for s in steps] == [f"{prefix}{i}" for i in range(1, 6)],
                f"{nid}: exactly 5 ordered {prefix} steps required",
            )
            for step in steps:
                require(
                    len(step.get("action", "").strip()) >= 20 and bool(step.get("artifact", "").strip()),
                    f"{nid}/{step['id']}: incomplete sketch",
                )
                require(step.get("execution_status") == "NOT_RUN", f"{nid}/{step['id']}: unexecuted step relabeled")
        for out in node["outputs"]:
            port = out["port"]
            require(port not in ports, f"duplicate global output port: {port}")
            require(bool(out.get("description", "").strip()), f"{nid}/{port}: empty port description")
            ports[port] = nid
        acc_ids = [a["id"] for a in node["acceptance"]]
        require(len(acc_ids) >= 4 and len(set(acc_ids)) == len(acc_ids), f"{nid}: invalid acceptance IDs")
        for acc in node["acceptance"]:
            require(bool(acc.get("criterion")) and bool(acc.get("method")), f"{nid}/{acc['id']}: empty acceptance")
        require(len(node["failure_modes"]) >= 4, f"{nid}: at least 4 typed failure modes required")
        for fm in node["failure_modes"]:
            require(fm.get("class") in ALLOWED_FAILURE_CLASSES, f"{nid}: unknown failure class {fm.get('class')}")
            require(bool(fm.get("condition")) and bool(fm.get("response")), f"{nid}: incomplete failure mode")

    children: dict[str, set[str]] = {nid: set() for nid in EXPECTED_IDS}
    indeg: dict[str, int] = {nid: 0 for nid in EXPECTED_IDS}
    for node in nodes:
        nid = node["id"]
        union = sorted({req["node"] for req in node["required_inputs"]} | set(node["decision_dependencies"]))
        require(node["depends_on"] == union, f"{nid}: depends_on inconsistent with required_inputs | decision_dependencies")
        for req in node["required_inputs"]:
            require(req["node"] in by_id, f"{nid}: unknown producer {req['node']}")
            require(ports.get(req["port"]) == req["node"], f"{nid}: port {req['port']} absent or wrong owner")
            require(bool(req.get("admission", "").strip()), f"{nid}: missing admission rule for {req['port']}")
        for dep in union:
            require(dep in by_id and dep != nid, f"{nid}: invalid or self dependency {dep}")
            children[dep].add(nid)
            indeg[nid] += 1

    queue = sorted(nid for nid, deg in indeg.items() if deg == 0)
    topo: list[str] = []
    while queue:
        cur = queue.pop(0)
        topo.append(cur)
        for nxt in sorted(children[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
        queue.sort()
    require(len(topo) == 6, "cycle detected in DAG")
    require([n["id"] for n in nodes if not n["depends_on"]] == [EXPECTED_IDS[0]], "root must be uniquely M10P-N01")

    reachable = {EXPECTED_IDS[0]}
    for nid in topo:
        if nid in reachable:
            reachable.update(children[nid])
    require(reachable == set(EXPECTED_IDS), "unreachable node detected")

    for start in EXPECTED_IDS:
        seen: set[str] = set()
        stack = [start]
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(children[cur])
        require(EXPECTED_IDS[-1] in seen, f"{start}: no path to terminal sink M10P-N06")

    return {
        "nodes": len(nodes),
        "theory_steps": sum(len(n["theory_sketch"]) for n in nodes),
        "coding_steps": sum(len(n["coding_sketch"]) for n in nodes),
        "ports": len(ports),
        "edges": sum(len(n["depends_on"]) for n in nodes),
        "topological_order": topo,
    }


def run_negative_probes(dag: dict) -> list[dict[str, str]]:
    probes = {
        "cycle_injection": lambda d: (
            d["nodes"][0]["decision_dependencies"].append(EXPECTED_IDS[-1]),
            d["nodes"][0]["depends_on"].append(EXPECTED_IDS[-1]),
        ),
        "missing_port": lambda d: d["nodes"][1]["required_inputs"][0].update(port="nonexistent_port"),
        "node_proliferation": lambda d: d["nodes"].append(
            {**copy.deepcopy(d["nodes"][-1]), "id": "M10P-N07"}
        ),
        "local_llm_enabled": lambda d: d["execution_policy"].update(bonsai_27b_permitted=True),
    }
    results: list[dict[str, str]] = []
    for name, mutator in probes.items():
        mutated = copy.deepcopy(dag)
        mutator(mutated)
        try:
            graph_checks(mutated)
        except (ValueError, KeyError) as exc:
            results.append({"probe": name, "status": "REJECTED_AS_EXPECTED", "reason": str(exc)})
        else:
            raise ValueError(f"negative probe '{name}' unexpectedly passed validation")
    return results


def repo_checks(dag: dict) -> None:
    topo_lock = json.loads((SSOT_DIR / "TOPOLOGY_LOCK.json").read_text(encoding="utf-8"))
    require(topo_lock["node_ids"] == EXPECTED_IDS, "TOPOLOGY_LOCK node_ids mismatch")
    require(topo_lock["new_nodes_permitted"] is False, "TOPOLOGY_LOCK allows new nodes")
    require(topo_lock["sha256"] == canonical_topology_sha256(dag), "TOPOLOGY_LOCK sha256 mismatch")

    manifest = json.loads((SSOT_DIR / "PLAN_MANIFEST.json").read_text(encoding="utf-8"))
    require(manifest["topology_sha256"] == topo_lock["sha256"], "PLAN_MANIFEST topology_sha256 mismatch")
    actual_files = {
        str(p.relative_to(SSOT_DIR)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(SSOT_DIR.rglob("*"))
        if p.is_file() and p.name != "PLAN_MANIFEST.json"
    }
    require(manifest["files_sha256"] == actual_files, "PLAN_MANIFEST file SHA-256 inventory mismatch")

    pg = json.loads((ROOT / "SSOT_PRODGRADE.json").read_text(encoding="utf-8"))
    require(pg["plan_id"] == dag["plan_id"], "SSOT_PRODGRADE.json plan_id mismatch")
    require(pg["graph"] == "docs/ssot/mosaic-v1.0p-prodgrade-20261226/DAG.json", "SSOT_PRODGRADE graph mismatch")
    require(pg["automatic_next_versions"] == 0, "SSOT_PRODGRADE permits automatic next versions")
    require(pg["llm_execution_policy"] == "gemini_only_no_local_llm_no_bonsai_27b", "SSOT_PRODGRADE llm policy mismatch")

    frozen_v10 = json.loads((ROOT / "SSOT.json").read_text(encoding="utf-8"))
    require(frozen_v10["plan_id"] == "MOSAIC-V10-PROD-20261214", "frozen v1.0 SSOT plan_id modified")
    require(frozen_v10["status"] == "DAG_CLOSED" and frozen_v10["release_decision"] == "HOLD", "frozen v1.0 SSOT altered")

    frozen_v10r = json.loads((ROOT / "SSOT_REMEDIATION.json").read_text(encoding="utf-8"))
    require(frozen_v10r["plan_id"] == "MOSAIC-V10R-PROMOTE-20261225", "closed v1.0r SSOT plan_id modified")
    require(frozen_v10r["status"] == "DAG_CLOSED" and frozen_v10r["release_decision"] == "SCOPED_RC", "closed v1.0r SSOT altered")

    exec_state = json.loads((ROOT / pg["execution_state"]).read_text(encoding="utf-8"))
    require(exec_state["plan_id"] == dag["plan_id"], "EXECUTION_STATE plan_id mismatch")
    require(list(exec_state["nodes"].keys()) == EXPECTED_IDS, "EXECUTION_STATE node universe mismatch")
    require(exec_state["next_node"] == pg["next_node"], "SSOT_PRODGRADE next_node disagrees with EXECUTION_STATE")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-repo", action="store_true")
    args = parser.parse_args()

    dag = json.loads((SSOT_DIR / "DAG.json").read_text(encoding="utf-8"))
    summary = graph_checks(dag)
    probes = run_negative_probes(dag)
    if args.require_repo:
        repo_checks(dag)
    print(
        json.dumps(
            {
                "status": "VALID",
                "plan_id": dag["plan_id"],
                "summary": summary,
                "negative_probes_passed": len(probes),
                "require_repo": bool(args.require_repo),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
