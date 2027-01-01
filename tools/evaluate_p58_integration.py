"""Reconcile the frozen recovery verdict and the P58 studies without promotion.

Run with python -B -m tools.evaluate_p58_integration. This reads committed
receipts. Only the optional pair of P11/P12 arguments requests package replay.
No campaign is launched and no timings are assigned to the release gate.
"""
import argparse
import json
from pathlib import Path
from statistics import median

from benchmarks import p58_geo, p58_guard_review, p58_review, p58_risk
from benchmarks.p56_campaign import check, digest
from benchmarks.p56_review import read

ROOT = Path(__file__).resolve().parents[1]
RECOVERY = ROOT / "research/production_recovery_20270101"
STUDY = ROOT / "research/p58_shared_20270101"
RUNTIME = "2548abf526beaa00a97b79bb93e8028a8040209216be32c480e56f149bc57310"
PINS = {
    "RESOLUTION.json": "d64eb9ad8170d95bdf86a4ec9fb0c89fe1b203ad87c6f22c0559391d506b89d7",
    "CHAIN.json": "db01534fe10379f52c0b01582639a7b239f4d2f8da319117dedf0b2197962d61",
    "FUSION.json": "321653e0653078a5b0c296185b87e8b837ad4e938b78c43e2fa918d5ce771b30",
    "TRANSFER.json": "61ad03738b5439bd08f23cec03c80a309ea98002e6bba52e48a0a5a3da185383",
    "cold/COLD.json": "e9cb1b3056dd5bf0c40765a353545912ab9d87e2346442ee9c06db9dbb09c5f8",
    "guard/GUARD.json": "4d098e5b273157851ce25e96c18b57908542de01bb863d68ab368956c51df7b3",
    "GEO.json": "eb93c0a2b8c94c123e565787abfdea868adb38b2f88840a1076193af533f9196",
    "GEO_FINAL.json": "e626df1615d5b0560961633ae3eb78580de69fa73ef7ebeab150c3f7546bffc9",
    "PARTIAL.json": "c53975be0b29059931f02c3de1f3c51887dc170ec458762e7231170154c4a983",
    "CART2.json": "21e8aad0bebd71ad7bc275f50517c643809289f8b9af1fcb0b436b8958df8632",
    "CART3.json": "a6a095a49f60b27925c54a29d3e4c758e9777f4648a784c314c64275a1477c2b",
    "MEMORY.json": "5e2d9528a6f752ae5e6da9ca65288a47791281e700d447b6f19f4f5be34c115c",
    "SPHERE.json": "c3f93c377652d023047d2eb6c3ad3724a2156a27161319386e2fe020331e587d",
}


def pinned(path, expected):
    check(digest(path) == expected, f"changed evidence {path.name}")
    return read(path)


def hold(result):
    check(result["passed"] is True and not result["errors"] and result["decision"] == "HOLD"
          and all(result[k] is False for k in ("release_authority", "launch_authority",
                                               "automatic_promotion")), "authority drift")
    gate = result["profiles"]["full_production_single_ivp_cold_gpu"]
    status = result["node_statuses"]
    check(status["P08"] == "refuted_within_scope" and status["P09"] == status["P10"] == "blocked"
          and status["P12"] == "achieved" and gate["status"] == "HOLD_NOT_QUALIFIED"
          and gate["eligible"] is False and gate["cold_confirmation_processes_launched"] == 0
          and gate["first_failing_node"] == "P08:refuted_within_scope", "gate drift")


def production(manifest=None, receipt=None):
    check((manifest is None) == (receipt is None), "supply both package inputs")
    state = pinned(RECOVERY / "EXECUTION_STATE.json",
                   "edb8d68ee62c051d19794320d4d8f8baa3452cf951591e7f30d854ed0f605d22")
    close = pinned(RECOVERY / "P12/NODE_CLOSEOUT.json", state["nodes"]["P12"]["receipt_sha256"])
    decision = pinned(RECOVERY / "P12/DECISION.json", close["output_sha256"])
    pins = close["inputs"]
    runner = "tools/evaluate_recovery_release.py"
    check(digest(ROOT / runner) == pins[runner], "evaluator drift")
    if manifest is not None:
        check(digest(manifest) == pins["p11_package_manifest.json"]
              and digest(receipt) == pins["p12_replay_receipt.json"], "unbound package")
    from tools.evaluate_recovery_release import evaluate_release
    result = evaluate_release(root=ROOT, package_manifest_path=manifest, replay_receipt_path=receipt,
                              expected_runtime_binary_sha256=RUNTIME)
    hold(result)
    check(result["package_replay_verified"] == (manifest is not None), "package replay")
    old = decision["evaluator_output"]
    # The historical P12 snapshot was written before its own closeout.
    check(dict(old["node_statuses"], P12="achieved") == result["node_statuses"]
          and old["parent_input_digests"] == result["parent_input_digests"]
          and all(pins[k] == v for k,v in result["parent_input_digests"].items()), "lineage")
    if manifest is not None:
        check(old["profiles"] == result["profiles"], "replayed profile drift")
    return dict(status=result["node_statuses"], frozen_runtime_sha256=RUNTIME,
                historical_cpu_review=old["profiles"]["cpu_scoped_rc_candidate"]["status"],
                package_replay_verified_now=result["package_replay_verified"],
                profiles_now=result["profiles"])


def geometry(doc, previous=0):
    check(set(doc["cases"]) == {"s2", "cart2", "cart3"}
          and doc["orders"] == list(p58_geo.ORDERS), "geometry design")
    metrics = {}
    for name, cell in doc["cases"].items():
        _, info = p58_geo.encode(*p58_geo.problem(name))
        check(cell["m"] == info["m"] and cell["tail_bound"] <= 1e-12, "degree")
        pairs = cell["pairs"]
        for pair, order in zip(pairs, p58_geo.ORDERS, strict=True):
            check(pair["order"] == order and pair["linf_ab"] <= 1e-11, "pair")
            for role in order:
                m = pair[role]
                check(previous < m["start_ns"] and m["role"] == role
                      and m["meta"]["gpu"] == int(role == "B") and m["meta"]["m"] == cell["m"]
                      and 0 < m["meta"]["core_ns"] < m["outer_ns"] == m["end_ns"]-m["start_ns"]
                      and m["linf"] <= 1e-8 and m["minimum"] >= 0 and m["mass_drift"] <= 1e-10,
                      "geometry receipt")
                previous = m["end_ns"]
            a, b = (pair[r]["outer_ns"] for r in "AB")
            check(pair["net"] == (b<a) and pair["save20"] == (5*b<=4*a)
                  and pair["speedup"] == a/b, "pair economics")
        a,b = (median(p[r]["outer_ns"] for p in pairs) for r in "AB")
        metrics[name] = dict(cpu_ns=a, gpu_ns=b, speedup=a/b,
                             wins=sum(p["net"] for p in pairs), pairs=len(pairs))
    return metrics,previous


def crossover(docs):
    from benchmarks import p58_chain, p58_fusion, p58_transfer
    ledger=docs["CHAIN.json"]
    check(ledger["live_controller_switch"] is False and len(ledger["ledgers"])==28,
          "fingerprint scope")
    nsteps=0
    seen={}
    for m,r in p58_chain.entries():
        z=ledger["ledgers"][m["ledger"]]
        check(z["ledger_sha"]==m["ledger_sha"] and z["attempt_hash"]==m["hash"] and
              z["packet"]==m["packet"] and z["count"]==m["accepted"] and
              z["split"]==m["prefix_accepted"] and z["abi_size"]==96 and
              all(len(z[k])==64 and len(bytes.fromhex(z[k]))==32 for k in ("prefix","chain")),
              "step identity")
        key=(m["cells"],m["hash"],m["output_sha"])
        check(seen.setdefault(key,z["chain"])==z["chain"],"history drift")
        nsteps+=z["count"]
    check(nsteps==sum(z["count"] for z in ledger["ledgers"].values()),"chain coverage")
    result=dict(accepted=nsteps,ledger_count=len(ledger["ledgers"]),live_controller_switch=False)
    end=0
    for key,module in (("FUSION",p58_fusion),("TRANSFER",p58_transfer)):
        doc=docs[key+".json"]
        check(set(doc["cells"])==set(map(str,module.GRIDS)) and
              doc["release_eligible"] is False and doc["gpu_forced"] is True,"comparison")
        result[key]={}
        if key=="TRANSFER":
            check(doc["parent"]==PINS["FUSION.json"] and doc["calibrated_at"]==4096 and
                  doc["p03_rtol"]==p58_transfer.tolerance(docs["FUSION.json"]),"error transfer")
        for n in module.GRIDS:
            old=read(STUDY/f"cold/{n}.json")
            c=doc["cells"][str(n)]
            summary=module.review(n,c["rows"])
            check(c["summary"]==summary and end<c["rows"][0][module.ORDERS[0][0]]["start_ns"],
                  "reused timing")
            end=c["rows"][-1][module.ORDERS[-1][-1]]["end_ns"]
            for row in c["rows"]:
                for role in "AB":
                    ref=old["audit"][role]
                    check(all(row[role][t]==ref[t] for t in
                              ("output_sha","hash","packet","echo","accepted","rejected","y_sha")),
                          "merged runtime changed trajectory")
            result[key][n]=summary
    from benchmarks import p58_resolution as ref
    resolved=docs["RESOLUTION.json"]
    check(resolved["new_timings"]==0 and resolved["post_hoc"] is True and
          not resolved["release_eligible"] and resolved["driver"]==digest(Path(ref.__file__)) and
          resolved["parents"]==ref.PINS,"sensitivity check")
    results=result["post_hoc_reference"]={}
    for n in ref.GRIDS:
        z=resolved["cells"][str(n)]
        results[n]={}
        for key in ("FUSION","TRANSFER"):
            study=docs[key+".json"]["cells"][str(n)]
            item=z[key]
            check(all(item["output_sha"][role]==m["output_sha"] and z["y_sha"]==m["y_sha"]
                      for row in study["rows"] for role,m in row.items()),"output identity")
            verdict=ref.revised(n,key,study,item["errors"],z["gap"])
            check(verdict==item["resolved"] and item["original"]==study["summary"]
                  and verdict["median_ns"]==item["original"]["median_ns"],"changed clocks")
            results[n][key]=verdict
    return result


def diagnostics():
    docs = {k:pinned(STUDY/k, v) for k,v in PINS.items()}
    cold = docs["cold/COLD.json"]
    for pinset in (cold["inputs"]["files"], docs["GEO_FINAL.json"]["files"]):
        for name, value in pinset.items():
            if name.endswith(".py"):
                check(digest(ROOT/"benchmarks"/name) == value, "driver drift")
    end = timed = 0
    for n in p58_review.GRIDS:
        c = pinned(STUDY/f"cold/{n}.json", cold["files"][str(n)])
        result,end = p58_review.verify(n,c,end)
        check(result == cold["summary"][str(n)], "summary drift")
        timed += sum(map(len,c["rows"]))
    check(set(cold["controls"]) == set(p58_review.CONTROLS), "control set")
    for key,(rc,j) in p58_review.CONTROLS.items():
        z = cold["controls"][key]
        m,r = z["row"], z["replay"]
        check(m["code"] == rc and m["join_after"] == j and r["passed"] is True
              and r["fingerprint"] == m["hash"] and r["false_acceptances"] == 0, "control")
    guard = p58_guard_review.review()
    partial = docs["PARTIAL.json"]
    pins = {**cold["inputs"]["files"], **docs["guard/GUARD.json"]["pins"]}
    check(partial["exe"] == pins["guard"] and len(partial["runs"]) == 3
          and {r["lib"] for r in partial["runs"]} == {"p57.so","p58.so","reg.so"}
          and len({r["out"] for r in partial["runs"]}) == 1, "partial tile")
    for r in partial["runs"]:
        m = r["meta"]
        check(r["sha"] == pins[r["lib"]] and m["cells"] == 4095 and m["gpu"] == 1
              and m["echo"] == m["packet"], "partial binding")
    first,stop = geometry(docs["GEO.json"])
    final,_ = geometry(docs["GEO_FINAL.json"],stop)
    for name in first:
        check(docs["GEO.json"]["cases"][name]["input_sha"] ==
              docs["GEO_FINAL.json"]["cases"][name]["input_sha"], "geometry drift")
    return dict(release_eligible=False, raw_ledgers_replayed_now=False,
                p57_reanalysis=p58_risk.summary(), cold_processes=timed,
                cold=cold["summary"], guarded=guard, geometry=[first,final],
                crossover=crossover(docs),committed_receipts=PINS)


def evaluate(manifest=None, receipt=None):
    return dict(decision="HOLD", release_authority=False, launch_authority=False,
                automatic_promotion=False, recovery=production(manifest,receipt),
                diagnostic_only=diagnostics())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package-manifest", type=Path)
    ap.add_argument("--replay-receipt", type=Path)
    args = ap.parse_args()
    print(json.dumps(evaluate(args.package_manifest,args.replay_receipt), indent=2,
                     allow_nan=False))
