"""Read-only plan/record checks for shared operation. No release authority."""
import argparse
import copy
import hashlib
import json
import math
import re
import sys
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POINTER = "SSOT_SHARED.json"
PLAN = "MOSAIC-SHARED-20261230"
DIR = "research/mosaic_shared_20261230"
IDS = [f"S{i:02d}" for i in range(1, 11)]
PACKAGE_FLAGS = ("wheel_ok", "sdist_ok", "origin_relocation_ok", "missing_fallback_ok", "rollback_ok")
RC_SCOPES = {"cpu_only": ("S01", "S03", "S04"),
             "gpu_device_only": ("S01", "S03", "S04", "S05")}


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


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _confirmation(output, upstream):
    """Check necessary summary bounds. Recomputing these from raw pairs is separate."""
    summary = output.get("confirmation")
    check(output.get("cold_confirmation_verified") is True
          and isinstance(summary, dict)
          and summary.get("campaign_sha256") == upstream["S09"]["output_sha256"]
          and summary.get("clock_sha256") == upstream["S02"]["output_sha256"],
          "S10 missing confirmation binding")
    for name, value in (("cold_pairs", 180), ("warm_pairs", 180), ("warm_gpu_pairs", 180)):
        check(type(summary.get(name)) is int and summary[name] == value, "S10 invalid " + name)
    check(type(output.get("cold_confirmation_processes_launched")) is int
          and output["cold_confirmation_processes_launched"] == 360
          and type(summary.get("cold_gpu_pairs")) is int and 0 < summary["cold_gpu_pairs"] <= 180,
          "S10 incomplete cold campaign")

    def finite(x):
        return type(x) in (int, float) and abs(x) <= sys.float_info.max

    bound, lower = summary.get("clock_log_bound"), summary.get("cold_log_lcb")
    models = summary.get("model_log_gains")
    check(finite(bound) and finite(lower) and lower > bound >= 0
          and all(finite(summary.get(k)) and summary[k] > 0
                  for k in ("time_band_log_q025", "ab_log_gain", "ba_log_gain"))
          and isinstance(models, dict) and set(models) == {"brusselator", "gray_scott", "allen_cahn"}
          and all(finite(x) and x >= 0 for x in models.values()), "S10 confirmation bounds")
    # Two partitions of the same 180 unrounded log ratios. Six, three and three
    # cells per family, each with eight AB and seven BA pairs.
    by_family = 0.5 * models["brusselator"] + 0.25 * models["gray_scott"] + 0.25 * models["allen_cahn"]
    by_order = (8 / 15) * summary["ab_log_gain"] + (7 / 15) * summary["ba_log_gain"]
    check(by_family > 0 and math.isclose(by_family, by_order, rel_tol=1e-12),
          "S10 inconsistent model and order means")


def _candidate(output, upstream):
    decision = output["decision"]
    if decision == "SCOPED_RC":
        contract = output.get("scoped_contract")
        check(isinstance(contract, dict) and set(contract) == {"scope", "limits", "cold_speedup_claim"}
              and _text(contract["scope"]) and contract["scope"] in RC_SCOPES
              and _text(contract["limits"]) and contract["cold_speedup_claim"] is False
              and output.get("cold_confirmation_verified") is False and "confirmation" not in output,
              "SCOPED_RC requires explicit limited scope without cold speedup")
        required = RC_SCOPES[contract["scope"]]
    else:
        check("scoped_contract" not in output, "PRODUCTION_RELEASE cannot substitute a limited scope")
        required = IDS[:-1]
    check(all(upstream[k]["outcome"] == "achieved" for k in required),
          decision + " requires achieved scope prerequisites")
    pkg, replay = output.get("package_verification"), output.get("independent_replay")
    check(type(output.get("false_acceptances")) is int and output["false_acceptances"] == 0
          and isinstance(pkg, dict) and all(pkg.get(k) is True for k in PACKAGE_FLAGS)
          and all(_sha(pkg.get(k)) for k in ("candidate_sha256", "wheel_sha256", "sdist_sha256",
                                             "receipt_sha256", "s01_rollback_wheel_sha256")),
          decision + " requires 0 FA and verified package identities")
    check(isinstance(replay, dict) and _sha(replay.get("receipt_sha256"))
          and replay["receipt_sha256"] != pkg["receipt_sha256"]
          and replay.get("package_receipt_sha256") == pkg["receipt_sha256"]
          and all(replay.get(k) == pkg[k] for k in ("candidate_sha256", "wheel_sha256", "sdist_sha256"))
          and replay.get("outputs") == {k: upstream[k]["output_sha256"] for k in required}
          and type(replay.get("accepted_steps")) is int and replay["accepted_steps"] > 0
          and type(replay.get("audited_steps")) is int and replay["audited_steps"] == replay["accepted_steps"]
          and type(replay.get("false_acceptances")) is int and replay["false_acceptances"] == 0,
          decision + " requires candidate-bound independent replay")
    if decision == "PRODUCTION_RELEASE":
        _confirmation(output, upstream)


def validate_s10_release_decision(nodes, state, output, row, closeout_loader=None):
    """Check declaration consistency only. Never attest files, replay science or issue a decision."""
    check(isinstance(state, dict) and isinstance(output, dict), "S10 invalid declaration")
    rows = state.get("nodes")
    check(state.get("plan_id") == PLAN and state.get("dag_status") == "CLOSED"
          and isinstance(rows, dict) and set(rows) == set(IDS)
          and [n["id"] for n in nodes] == IDS and isinstance(row, dict)
          and row == rows["S10"] and row.get("execution_state") == "completed", "S10 state/row drift")
    check(output.get("plan_id") == PLAN and output.get("node_id") == "S10", "S10 identity")
    decision = output.get("decision")
    outcomes = {"HOLD": ("refuted_within_scope", "qualified_limited"),
                "SCOPED_RC": ("qualified_limited",), "PRODUCTION_RELEASE": ("achieved",)}
    check(isinstance(decision, str) and decision in outcomes, "S10 invalid decision")
    check(state.get("decision") == decision and row.get("outcome") in outcomes[decision],
          decision + " requires matching state and S10 outcome")
    false_acceptances = output.get("false_acceptances")
    check(false_acceptances is None or (type(false_acceptances) is int and false_acceptances >= 0),
          "S10 invalid false_acceptances")
    if "historical_missing_raw_ledger_rows" in output or "historical_missing_false_acceptances" in output:
        missing = output.get("historical_missing_raw_ledger_rows")
        check(type(missing) is int and missing >= 0 and "historical_missing_false_acceptances" in output
              and output["historical_missing_false_acceptances"] is None,
              "S10 missing historical rows must remain unverified")
    upstream = output.get("upstream_nodes")
    check(isinstance(upstream, dict) and set(upstream) == set(IDS[:-1]), "S10 upstream_nodes mismatch")
    for n in nodes[:-1]:
        k = n["id"]
        u = upstream[k]
        r = rows[k]
        check(isinstance(u, dict) and isinstance(r, dict)
              and r.get("execution_state") in ("completed", "blocked")
              and "outcome" in u and "outcome" in r
              and u.get("execution_state") == r["execution_state"] and u["outcome"] == r["outcome"],
              f"S10 upstream drift on {k}")
        if r["execution_state"] == "completed":
            if closeout_loader is None:
                c = read(Path(n["output"]).with_name("NODE_CLOSEOUT.json"))
            else:
                c = closeout_loader(k)
            check(r["outcome"] in ("achieved", "refuted_within_scope", "qualified_limited")
                  and isinstance(c, dict) and c.get("id") == k and c.get("outcome") == r["outcome"],
                  f"S10 upstream closeout drift on {k}")
            check(_sha(u.get("output_sha256")) and u["output_sha256"] == c.get("output_sha256"),
                  f"S10 upstream sha mismatch on {k}")
        else:
            check(r["outcome"] is None and u.get("output_sha256") is None
                  and _text(u.get("reason")) and u["reason"] == r.get("reason"),
                  f"S10 inconsistent block on {k}")

    # A blocked campaign can have partial attempts only if its inputs qualified.
    # Missing launch counts cannot establish compliance with the stop rule.
    if any(upstream[k]["outcome"] != "achieved" for k in nodes[-2]["needs"]):
        launched = output.get("cold_confirmation_processes_launched")
        check(upstream["S09"]["execution_state"] == "blocked"
              and type(launched) is int and launched == 0
              and output.get("cold_confirmation_verified") is False and "confirmation" not in output,
              "S09 stop rule requires zero launches when scope prerequisites failed")

    if decision != "HOLD":
        _candidate(output, upstream)
        return
    for field in ("first_failing_node_or_input", "responsible_path"):
        check(_text(output.get(field)), f"S10 HOLD missing {field}")
    for field in ("resume_conditions", "rejected_claims", "residual_risks"):
        val = output.get(field)
        check(isinstance(val, list) and val and all(map(_text, val)), f"S10 HOLD missing {field}")
    for field in ("supported_scope_table", "package_verification"):
        check(isinstance(output.get(field), dict) and output[field], f"S10 HOLD missing {field}")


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
    # The frozen plan requires independent scientific replay before either promotion.
    # The structural checker never substitutes for that missing verifier, even after S10.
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
            check(key != "S10" and _text(row.get("reason")), key + " unexplained block")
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
    reject(lambda n, s: s.update(decision="INVALID"))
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
