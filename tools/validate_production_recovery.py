"""Static plan and closeout consistency. Never authorizes a campaign or release."""
import hashlib
import json
import re
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs/ssot/production-recovery-20270101/DAG.json"
STATE = ROOT / "research/production_recovery_20270101/EXECUTION_STATE.json"
PLAN_SHA = "14dc8f8bfacca6c094bb556c08f2ab24f40b752226ed4654fae51d0d2a3096bc"
DONE = {"achieved", "qualified_limited", "refuted_within_scope"}
TERMINAL = DONE | {"blocked"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), "duplicate field")
    return obj


def read(path):
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    json.dumps(data, allow_nan=False)
    return data


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nonempty(x):
    return isinstance(x, str) and bool(x.strip())


def hexid(x, length=64):
    return isinstance(x, str) and len(x) == length and re.fullmatch("[a-f0-9]+", x)


def input_digest(row):
    if row["status"] == "blocked":
        # Blocked nodes have no receipt. Bind their reason and terminal state.
        data = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(data.encode()).hexdigest()
    return row["receipt_sha256"]


def check_files(n, row, rows):
    path = ROOT / n["output"]
    record = path.with_name("NODE_CLOSEOUT.json")
    require(digest(record) == row["receipt_sha256"], "receipt digest")
    c = read(record)
    require(c["id"] == n["id"] and c["status"] == row["status"]
            and hexid(c["source_commit"], 40) and hexid(c["source_tree"], 40)
            and c["output_sha256"] == digest(path), "receipt identity")
    require(isinstance(c["inputs"], dict) and c["inputs"] and all(hexid(x) for x in c["inputs"].values())
            and isinstance(c["commands"], list) and c["commands"] and all(map(nonempty, c["commands"]))
            and isinstance(c["failures"], list) and nonempty(c["independent_review"])
            and isinstance(c["environment"], dict) and c["environment"], "receipt provenance")
    for parent in n["needs"]:
        require(c["inputs"].get(parent) == input_digest(rows[parent]),
                n["id"] + " stale input " + parent)
    out = read(path)
    require(out["id"] == n["id"] and out["status"] == row["status"], "output identity")
    if n["id"] == "P12":
        require(out["decision"] == "HOLD", "independent release verifier required")


def inspect(graph, state, verify=check_files):
    require(graph == read(PLAN) and digest(PLAN) == PLAN_SHA, "changed frozen plan")
    require(set(state) == {"plan_id", "decision", "nodes"} and state["decision"] == "HOLD"
            and state["plan_id"] == graph["plan_id"], "state or promotion")
    rows = state["nodes"]
    nodes = {n["id"]: n for n in graph["nodes"]}
    require(len(nodes) == len(graph["nodes"]) and rows.keys() == nodes.keys(), "node identity")
    edges = {k: n["needs"] for k, n in nodes.items()}
    ready, blocked = [], {}
    for k in TopologicalSorter(edges).static_order():
        n, row = nodes[k], rows[k]
        s = row["status"]
        require(set(row) == {"status", "reason", "receipt_sha256"}
                and s in TERMINAL | {"pending", "running"}, k + " state")
        final = n["requires"] == "all_terminal"
        prereq = {i: rows[i]["status"] for i in edges[k]}
        eligible = all(x in (TERMINAL if final else {"achieved"}) for x in prereq.values())
        if s == "running" or s in DONE:
            require(eligible, k + " prerequisite")
        if s in DONE:
            require(hexid(row["receipt_sha256"]), k + " missing receipt")
            verify(n, row, rows)
        else:
            require(row["receipt_sha256"] is None, k + " premature receipt")
        if s == "blocked":
            require(not final and nonempty(row["reason"]), k + " reason")
        else:
            require(row["reason"] is None, k + " unexpected reason")
        if s == "pending":
            if eligible:
                ready.append(k)
            elif not final:
                failed = [i for i, v in prereq.items() if v in TERMINAL and v != "achieved"]
                if failed:
                    blocked[k] = failed
    return dict(ready=sorted(ready), pending_with_failed_inputs=blocked,
                closed=rows["P12"]["status"] in DONE, decision="HOLD",
                launch_authority=False, release_authority=False)


if __name__ == "__main__":
    print(json.dumps(inspect(read(PLAN), read(STATE)), sort_keys=True))
