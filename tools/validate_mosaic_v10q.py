"""Validate plan identity and execution edges. This never certifies solver quality."""
import hashlib
import json
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS = [f"M10Q-N{i:02d}" for i in range(1, 11)]
PLAN = "MOSAIC-V10Q-QUALIFICATION-20261226"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(dag, state):
    require(dag["plan_id"] == PLAN == state["plan_id"], "plan identity")
    require(dag["topology_locked"] is True and dag["new_nodes_permitted"] is False
            and dag["automatic_next_versions"] == 0, "plan is not locked")
    require([n["id"] for n in dag["nodes"]] == IDS and set(state["nodes"]) == set(IDS),
            "node universe")
    ports = {}
    edges = {}
    for n in dag["nodes"]:
        i = n["id"]
        require(n["initial"] == "NOT_RUN" and n["outputs"] and
                all(n[k] for k in ("name", "gate", "steps", "resources", "stop", "sources")), i)
        for obj in n["outputs"]:
            port = obj["port"]
            require(port and port not in ports, "duplicate port")
            ports[port] = i
        deps = [d["node"] for d in n["required_inputs"]] + n["decision_dependencies"]
        require(set(deps) <= set(IDS) and len(deps) == len(set(deps)), "invalid dependency")
        edges[i] = deps
    order = list(TopologicalSorter(edges).static_order())
    require(order[0] == IDS[0] and order[-1] == IDS[-1] and
            set(dag["nodes"][-1]["decision_dependencies"]) == set(IDS[:-1]), "closure")
    ledger = state["nodes"]
    for port in state["available_ports"]:
        require(port in ports and ledger[ports[port]]["outcome"] == "achieved", "unearned port")
    ready = []
    for n in dag["nodes"]:
        i = n["id"]
        record = ledger[i]
        status = record["execution_state"]
        require(status in ("planned", "ready", "running", "completed", "blocked"), i)
        if status == "completed":
            require(record["outcome"] in ("achieved", "qualified_limited", "refuted_within_scope",
                                          "inconclusive", "not_selected"), "missing outcome")
        else:
            require(record["outcome"] is None, "premature outcome")
        eligible = True
        for d in n["required_inputs"]:
            require(ports.get(d["port"]) == d["node"] and d["admission"] == "achieved", "port owner")
            eligible &= ledger[d["node"]]["outcome"] == "achieved" and d["port"] in state["available_ports"]
        eligible &= all(ledger[k]["execution_state"] in ("completed", "blocked")
                        for k in n["decision_dependencies"])
        if status in ("ready", "running", "completed"):
            require(eligible, f"{i} has unmet dependencies")
        if status == "ready":
            ready.append(i)
    require(ready == state["ready_nodes"] and
            (state["next_node"] in ready if ready else state["next_node"] is None), "ready set")
    return ready


def main():
    index = json.loads((ROOT / "SSOT_QUALIFICATION.json").read_text())
    require(index["plan_id"] == PLAN, "pointer")
    paths = set()
    for line in (ROOT / index["lock"]).read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        require(name not in paths and hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                == expected, f"checksum {name}")
        paths.add(name)
    require({index[k] for k in ("plan", "graph", "handoff", "review")} <= paths, "missing lock")
    dag = json.loads((ROOT / index["graph"]).read_text())
    state = json.loads((ROOT / index["execution_state"]).read_text())
    print(json.dumps(dict(plan_id=PLAN, ready=validate(dag, state), nodes=len(IDS),
                          scope="structure and checksums only")))


if __name__ == "__main__":
    main()
