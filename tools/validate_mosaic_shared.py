"""Read-only plan/record checks for shared operation. No release authority."""
import argparse
import copy
import hashlib
import json
import math
import re
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POINTER = "SSOT_SHARED.json"
PLAN = "MOSAIC-SHARED-20261230"
DIR = "research/mosaic_shared_20261230"
IDS = [f"S{i:02d}" for i in range(1, 11)]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(items):
    data = dict(items)
    check(len(data) == len(items), "duplicate keys")
    return data


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def graph_check(graph):
    nodes = graph["nodes"]
    check(graph["plan_id"] == PLAN and graph["topology_locked"] is True
          and graph["new_nodes_permitted"] is False and graph["execution_environment"] == "shared"
          and graph["calibration_margin"] == 0.8, "wrong frozen protocol")
    check([n["id"] for n in nodes] == IDS, "node ids")
    edges = {n["id"]: n["needs"] for n in nodes}
    for node in nodes:
        key, deps = node["id"], node["needs"]
        check(len(set(deps)) == len(deps) and set(deps) <= set(IDS), key + " invalid dependencies")
        check(node["requires"] == ("all_terminal" if key == "S10" else "all_achieved"),
              key + " readiness type")
        check(Path(node["output"]).parent == Path(DIR) / key, key + " path")
        check(all(node[k].strip() for k in ("design", "acceptance", "implementation", "failure",
                                            "locations", "resources")), key + " incomplete")
    list(TopologicalSorter(edges).static_order())
    check(edges["S10"] == IDS[:-1] and "S06" in edges["S09"] and "S07" in edges["S09"]
          and edges["S08"] == ["S04"] and [k for k in IDS if not edges[k]] == IDS[:2],
          "critical dependency")
    return nodes


def validate_s10_release_decision(nodes, state, output, row, closeout_loader=None):
    """Candidate-specific scientific release gate validation for S10/RELEASE_DECISION.json."""
    rows = state["nodes"]
    check(output.get("plan_id") == PLAN and output.get("node_id") == "S10", "S10 identity")
    decision = output.get("decision")
    check(decision in ("HOLD", "SCOPED_RC", "PRODUCTION_RELEASE"), "S10 invalid decision")
    upstream = output.get("upstream_nodes")
    check(isinstance(upstream, dict) and set(upstream) == set(IDS[:-1]), "S10 upstream_nodes mismatch")
    for n in nodes[:-1]:
        k = n["id"]
        u = upstream[k]
        r = rows[k]
        check(u.get("execution_state") == r["execution_state"] and u.get("outcome") == r["outcome"],
              f"S10 upstream drift on {k}")
        if r["execution_state"] == "completed":
            if closeout_loader is None:
                c = read(Path(n["output"]).with_name("NODE_CLOSEOUT.json"))
            else:
                c = closeout_loader(k)
            check(u.get("output_sha256") == c["output_sha256"], f"S10 upstream sha mismatch on {k}")
        elif r["execution_state"] == "blocked":
            check(bool(u.get("reason", "").strip()), f"S10 missing block reason on {k}")

    pkg = output.get("package_verification")
    pkg_ok = (isinstance(pkg, dict) and all(
        pkg.get(flag) is True
        for flag in ("wheel_ok", "sdist_ok", "origin_relocation_ok", "missing_fallback_ok", "rollback_ok")
    ))
    if decision == "PRODUCTION_RELEASE":
        all_ach = all(
            rows[k]["execution_state"] == "completed" and rows[k]["outcome"] == "achieved"
            for k in IDS[:-1]
        )
        check(all_ach and output.get("cold_confirmation_verified") is True
              and output.get("false_acceptances") == 0 and type(output.get("false_acceptances")) is int
              and pkg_ok and state["decision"] == "PRODUCTION_RELEASE",
              "PRODUCTION_RELEASE requires all upstream achieved, confirmation, 0 FA, and package gates")
    elif decision == "SCOPED_RC":
        check(isinstance(output.get("scoped_contract"), dict) and bool(output["scoped_contract"])
              and output.get("false_acceptances") == 0 and type(output.get("false_acceptances")) is int
              and pkg_ok and state["decision"] in ("HOLD", "SCOPED_RC"),
              "SCOPED_RC requires explicit scoped_contract, 0 FA, and package gates")
    else:
        check(row["outcome"] in ("refuted_within_scope", "qualified_limited")
              and state["decision"] == "HOLD",
              "HOLD closeout requires refuted_within_scope or qualified_limited outcome")
        for field in (
            "first_failing_node_or_input",
            "responsible_path",
            "resume_conditions",
            "rejected_claims",
            "supported_scope_table",
            "package_verification",
            "residual_risks",
        ):
            val = output.get(field)
            check(val is not None and (bool(val.strip()) if isinstance(val, str) else bool(val)),
                  f"S10 HOLD missing {field}")


def receipt(node, row, nodes=None, state=None):
    key, out = node["id"], Path(node["output"])
    c = read(out.with_name("NODE_CLOSEOUT.json"))
    check(c["id"] == key and c["outcome"] == row["outcome"]
          and c["output_sha256"] == digest(out), key + " evidence mismatch")
    check(all(re.fullmatch("[0-9a-f]{40}", c[k]) for k in ("source_commit", "source_tree"))
          and isinstance(c["inputs"], dict) and c["inputs"]
          and all(re.fullmatch("[0-9a-f]{64}", h) for h in c["inputs"].values())
          and c["independent_review"] and c["environment"] and isinstance(c["failures"], list)
          and isinstance(c["commands"], list) and c["commands"], key + " incomplete receipt")
    output = read(out)
    check(isinstance(output, dict) and output, key + " invalid output")
    if key == "S10":
        validate_s10_release_decision(nodes, state, output, row)


def state_check(nodes, state):
    rows = state["nodes"]
    check(state["plan_id"] == PLAN and set(rows) == set(IDS), "state identity")
    s10_done = rows["S10"]["execution_state"] == "completed"
    if not s10_done:
        check(state["decision"] == "HOLD", "no promotion by structural checks")
    ready = []
    for n in nodes:
        key = n["id"]
        row = rows[key]
        status, outcome = row["execution_state"], row["outcome"]
        check(status in ("pending", "running", "completed", "blocked"), key + " status")
        eligible = all(rows[p]["execution_state"] in ("completed", "blocked")
                       if key == "S10" else rows[p]["execution_state"] == "completed"
                       and rows[p]["outcome"] == "achieved" for p in n["needs"])
        if status in ("running", "completed"):
            check(eligible, key + " missing prerequisite")
        if status == "completed":
            check(outcome in ("achieved", "qualified_limited", "refuted_within_scope"),
                  key + " outcome")
            receipt(n, row, nodes=nodes, state=state)
        else:
            check(outcome is None, key + " premature result")
        if status == "blocked":
            check(key != "S10" and row.get("reason", "").strip(), key + " unexplained block")
        if status == "pending" and eligible:
            ready.append(key)
    check(ready == state["ready_nodes"], "stale ready list")
    closed = rows["S10"]["execution_state"] == "completed"
    check(state["dag_status"] == ("CLOSED" if closed else "OPEN"), "closure mismatch")
    return ready


def controls():
    # Checks internal consistency of saved diagnostics, not an additional replay.
    for file, mode in (("CONTROL", "control"), ("ABSTAIN", "cpu-abstain")):
        v = read(f"{DIR}/{file}.json")
        check(v["contract"]["mode"] == mode and v["controls_only"] is True
              and v["summary"]["release_eligible"] is False and v["gpu_pairs"] == 0
              and len(v["rows"]) == v["pairs"] == 8, file + " scope")
        logs, steps = [], 0
        for j, r in enumerate(v["rows"]):
            check(r["block"] == j // 2 and r["order"] == v["contract"]["plan"][j], "order")
            if j % 2:
                check({v["rows"][j-1]["order"], r["order"]} == {"AB", "BA"}, "balance")
            for k in "AB":
                a = r[k]
                check(a["gpu"] is False and a["accepted"] == a["audited"] == 64
                      and type(a["false_acceptances"]) is int and a["false_acceptances"] == 0
                      and a["seconds"] == r[k.lower()] > 0, "control integrity")
                steps += a["audited"]
            check(r["A"]["traj_sha256"] == r["B"]["traj_sha256"], "trajectory")
            logs.append(math.log(r["a"] / r["b"]))
        check(steps == v["total_replayed"] == 1024 and
              math.isclose(math.exp(sum(logs)/8), v["summary"]["ratio"], rel_tol=1e-12),
              "control totals")


def negative_tests(graph, state):
    def reject(edit):
        g, s = copy.deepcopy(graph), copy.deepcopy(state)
        edit(g["nodes"], s)
        try:
            state_check(graph_check(g), s)
        except (ValueError, OSError):
            return
        raise ValueError("invalid mutation was accepted")

    reject(lambda n, s: n[2]["needs"].append("S06"))
    reject(lambda n, s: n[3]["needs"].append("S11"))
    reject(lambda n, s: n[8]["needs"].remove("S06"))
    reject(lambda n, s: s.update(decision="PRODUCTION_RELEASE"))
    reject(lambda n, s: s.update(ready_nodes=["S11"]))
    reject(lambda n, s: s["nodes"]["S01"].update(execution_state="pending", outcome="achieved"))
    reject(lambda n, s: s["nodes"]["S03"].update(execution_state="blocked", reason="", outcome=None))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    p = read(POINTER)
    check(p["plan_id"] == PLAN and p["requires_clean_room"] is False
          and p["requires_exclusive_host"] is False and p["base_review"] == "HOLD", "scope")
    locked = set()
    for line in (ROOT / p["lock"]).read_text().splitlines():
        sha, name = line.split("  ")
        check(name not in locked and ROOT in (ROOT / name).resolve().parents
              and sha == digest(name), "lock drift " + name)
        locked.add(name)
    check({POINTER, p["graph"], p["plan"], p["review"], p["theory"], p["handoff"],
           DIR + "/CONTROL.json", DIR + "/ABSTAIN.json", DIR + "/replay/stdout.txt"} <= locked,
          "missing lock entry")
    g, s = read(p["graph"]), read(p["execution_state"])
    ready = state_check(graph_check(g), s)
    controls()
    if args.self_test:
        negative_tests(g, s)
    print(json.dumps(dict(plan_id=PLAN, ready=ready, locked=len(locked), decision=s["decision"],
                          scope="structure, hashes and diagnostic totals only",
                          negative_tests=7 if args.self_test else 0)))


if __name__ == "__main__":
    main()
