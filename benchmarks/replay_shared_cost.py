"""Read-only, standard-library audit of the two frozen Q-N06 timing records.

Each mode was run in a separate group. Within-cell cross checks are deterministic
accuracy checks, never additional observations or time-paired measurements.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import linear_regression, mean, median

SOURCE = Path(__file__).resolve().parents[1] / "research/mosaic_v10q_qualification/N06"
INPUTS = {
    "dedicated_host": ("COST.json", "b38f89329a7aae6dbac61f0071e6edbc0fb078f967e7d268568e7a9354a21fda"),
    "shared_host": ("COST_DIAGNOSTIC_CONTENDED.json", "04bfb251e8cf5884e01d06939fd747bf7aecb5f9a0954eab93ef80369679efae"),
}
CASES = (("brusselator_1d", 256), ("brusselator_1d", 1024),
         ("gray_scott_2d", 512), ("allen_cahn_2d", 1024))
GRID = {f"cal-{i}:{tau:.0e}": (i, tau) for i in range(4) for tau in (1e-4, 1e-6, 1e-8)}
MODES = ("cpu_abstain", "serial_gpu", "overlap_cowork")
RESPONSES = ("cpu_total_ms", "serial_component_sum_ms", "overlap_total_ms")


def check(condition, label):
    if not condition:
        raise ValueError(label)


def nonnegative(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def valid_pair(pair):
    return isinstance(pair, list) and len(pair) == 2 and all(map(nonnegative, pair))


def tick(row, field):
    # Frozen JSON timings are in ms, rounded to 6 decimals, hence integer ns.
    value = row[field + "_ms"]
    check(nonnegative(value) and value <= 120_000 and value == round(value, 6), field)
    return round(value * 1_000_000)


def validate_run(row, mode):
    for key in ("accepted_steps", "rejected_steps", "h2d_count", "d2h_count", "launch_count"):
        check(type(row[key]) is int and row[key] >= 0, key)
    check(row["accepted_steps"] > 0 and valid_pair(row["errors_l2_wrms"]), "steps or errors")
    gpu, splice = row["gpu"], row["handoff_occurred"]
    check(type(gpu) is bool and type(splice) is bool, "flags")
    check(gpu == (mode == "serial_gpu" or splice) and (not splice or mode == "overlap_cowork"),
          "execution path")
    for key in ("h2d_count", "d2h_count", "launch_count"):
        check((row[key] > 0) == gpu, key)
    t, init, body, td, load, alloc, prefix = (tick(row, k) for k in
        ("total", "init", "gpu_suffix", "teardown", "companion_load", "workspace_create", "cpu_prefix"))
    check(abs(init - load - alloc) <= 1 and t > 0 and (body > 0) == gpu, "clock components")
    check((prefix > 0) == (mode == "overlap_cowork"), "prefix")
    check((init > 0) == (mode != "cpu_abstain") and max(init, prefix) + body + td <= t + 2,
          "wall time")


def matched(tau, a, b, disagreement):
    for x, y, d in zip(a["errors_l2_wrms"], b["errors_l2_wrms"], disagreement, strict=True):
        lo, hi = min(x, y) - d, max(x, y) + d
        if not (lo > 0 and hi <= tau and hi <= 1.25 * lo and d <= tau / 100):
            return False
    return True


def analyze_cell(c, cid, tau):
    family = "pcr_rodas5p_1d" if cid < 2 else "erk2d_dense_halo"
    routes = ("RODAS5P_BANDED",) if cid < 2 else ("DOPRI5_DENSE", "TSIT5_DENSE")
    check(c["cal_case"] == cid and c["tau"] == tau and (c["model"], c["dim"]) == CASES[cid]
          and c["kernel_family"] == family and c["route"] in routes, "grid or route")
    check(all(nonnegative(c[k]) and c[k] > 0 for k in ("rtol", "atol")), "tolerances")
    dis = c["disagreement_l2_wrms"]
    check(valid_pair(dis), "invalid reference disagreement")
    a, s, o = [c[k]["runs"] for k in MODES]
    for mode, rows in zip(MODES, (a, s, o)):
        check(isinstance(rows, list) and len(rows) == 3, "replicate coverage")
        for row in rows:
            validate_run(row, mode)
        check(sum(r["gpu"] for r in rows) == c[mode]["gpu_used_count"]
              and sum(r["handoff_occurred"] for r in rows) == c[mode]["handoff_count"], "counts")
    matches = sum(matched(tau, x, y, dis) for x in a for y in s + o)
    check(matches == len(a) * (len(s) + len(o)), "accuracy mismatch")
    cpu = [tick(r, "total") for r in a]
    low = min(cpu)
    init, body, td, serial = [max(tick(r, k) for r in s) for k in ("init", "gpu_suffix", "teardown", "total")]
    overlap = max(tick(r, "total") for r in o)
    bounds = dict(C_lo=low, C_median=median(cpu), C_hi=max(cpu), I_hi=init, G_hi=body, D_hi=td,
                  serial_component_sum_hi=init + body + td, serial_total_hi=serial, overlap_total_hi=overlap)
    check(all(tick(c["bounds_ms"], k) == v for k, v in bounds.items()), "reported bound disagrees")
    # Compare integer 5*T <= 4*C. Only serial execution allows subtracting I.
    residuals = [tick(r, "total") - tick(r, "init") for r in s]
    gap = 4 * low - 5 * max(residuals)
    n_gpu = sum(r["gpu"] for r in o)
    n_handoff = sum(r["handoff_occurred"] for r in o)
    ideal = None
    if 5 * body < 4 * low:
        ideal = 5 * init * (low - body) / (4 * low - 5 * body) / 1e6
    return dict(
        route=c["route"], rtol=c["rtol"], atol=c["atol"], matched_cross_checks=matches,
        cross_checks=len(a) * (len(s) + len(o)), runs=len(a) + len(s) + len(o),
        serial_gpu_runs=sum(r["gpu"] for r in s), overlap_gpu_runs=n_gpu, natural_handoffs=n_handoff,
        cpu_lo_ms=low / 1e6, budget_ms=4 * low / 5e6, init_hi_ms=init / 1e6,
        gpu_hi_ms=body / 1e6, gpu_plus_teardown_hi_ms=(body + td) / 1e6,
        serial_wall_hi_ms=serial / 1e6, overlap_wall_hi_ms=overlap / 1e6,
        serial_unassigned_hi_ms=max(tick(r, "total") - sum(tick(r, k) for k in
                                    ("init", "gpu_suffix", "teardown")) for r in s) / 1e6,
        init_to_budget=5 * init / (4 * low), gpu_to_cpu=body / low,
        ideal_overlap_cpu_threshold_ms=ideal,
        serial_minus_init_ms=[t / 1e6 for t in residuals], zero_init_headroom_us=gap / 5000,
        component_only_false_positive=(5 * (body + td) <= 4 * low and gap < 0),
        zero_init_serial_candidate=gap >= 0,
        cold_wall_candidate=(5 * serial <= 4 * low or
                             (n_handoff == len(o) and 5 * overlap <= 4 * low)),
    )


def regression_audit(cells):
    """Re-fit the historical leave-one-cell-out PIs and a separate wall-time sensitivity."""
    hits = med_hits = obs = med_obs = 0
    fits = {}
    for family in sorted({c["kernel_family"] for c in cells}):
        group = [c for c in cells if c["kernel_family"] == family]
        rows = []
        for c in group:
            for a, s, o in zip(*(c[k]["runs"] for k in MODES), strict=True):
                rows.append((c["cell_id"], c["dim"] * a["accepted_steps"], a["total_ms"],
                             s["init_ms"] + s["gpu_suffix_ms"] + s["teardown_ms"],
                             o["total_ms"], s["total_ms"]))
        work = [r[1] for r in rows]
        # The serial *total* differs from the legacy sum of components.
        cpu = linear_regression(work, [r[2] for r in rows])
        serial = linear_regression(work, [r[5] for r in rows])
        denom = 0.8 * cpu.slope - serial.slope
        intercept = serial.intercept - 0.8 * cpu.intercept
        crossing = intercept / denom if denom > 0 and intercept >= 0 else None
        fits[family] = dict(work_range=[min(work), max(work)],
                            cpu_ms=[cpu.intercept, cpu.slope], serial_wall_ms=[serial.intercept, serial.slope],
                            serial_crossing_work=crossing,
                            crossing_within_range=crossing is not None and min(work) <= crossing <= max(work))
        for c in group:
            train = [r for r in rows if r[0] != c["cell_id"]]
            held = [r for r in rows if r[0] == c["cell_id"]]
            x = [r[1] for r in train]
            n, center = len(x), mean(x)
            check(n - 2 == 13 and len(held) == 3, "unexpected regression df")
            # Two-sided 95% Student prediction interval with 15 training rows and two coefficients.
            tcrit = 2.1603686564610127
            ss = sum((v - center) ** 2 for v in x)
            check(ss > 0, "degenerate training grid")
            for j, key in enumerate(RESPONSES, 2):
                y = [r[j] for r in train]
                slope, offset = linear_regression(x, y)
                sigma = math.sqrt(sum((b - offset - slope * v) ** 2 for v, b in zip(x, y)) / (n - 2))
                intervals = []
                for r in held:
                    z = offset + slope * r[1]
                    h = tcrit * sigma * math.sqrt(1 + 1 / n + (r[1] - center) ** 2 / ss)
                    intervals.append((z - h, z + h))
                lo, hi = min(a for a, _ in intervals), max(b for _, b in intervals)
                n_hit = sum(a <= r[j] <= b for r, (a, b) in zip(held, intervals))
                med_hit = lo <= median(r[j] for r in held) <= hi
                old = c["loco_pi95"][key]
                check(abs(old["pred_lo_95_ms"] - lo) <= 0.00000051
                      and abs(old["pred_hi_95_ms"] - hi) <= 0.00000051
                      and n_hit == old["obs_covered"] and med_hit is old["median_covered"], "LOCO mismatch")
                hits += n_hit
                obs += len(held)
                med_hits += med_hit
                med_obs += 1
    return dict(observations_covered=hits, observations=obs,
                cell_medians_covered=med_hits, cell_medians=med_obs), fits


def replay_host(data, host):
    try:
        check(host in INPUTS and data["host_class"] == host
              and data["node_id"] == "M10Q-N06" and data["cost_envelope_margin"] == 0.8, "source")
        check(data["host_dedicated"] is (host == "dedicated_host"), "host class")
        inputs = data["cells"]
        by_id = {c["cell_id"]: c for c in inputs}
        check(len(inputs) == len(GRID) and set(by_id) == set(GRID), "missing or duplicate cell")
        cells = {k: analyze_cell(by_id[k], *spec) for k, spec in GRID.items()}
        coverage, fits = regression_audit(inputs)
        counts = {k: sum(c[k] for c in cells.values()) for k in
                  ("runs", "matched_cross_checks", "cross_checks", "serial_gpu_runs",
                   "overlap_gpu_runs", "natural_handoffs")}
        check(counts["runs"] == data["accuracy_verified_run_count"], "audit run count")
        return dict(**counts, cells=cells, fits=fits, loco_95=coverage,
                    cold_wall_candidates=sum(c["cold_wall_candidate"] for c in cells.values()),
                    zero_init_serial_candidates=sum(c["zero_init_serial_candidate"] for c in cells.values()),
                    minimum_init_to_budget=min(c["init_to_budget"] for c in cells.values()))
    except (TypeError, KeyError, OverflowError) as e:
        raise ValueError("malformed calibration record") from e


def review(source=SOURCE):
    hosts = {}
    for host, (name, expected) in INPUTS.items():
        raw = (source / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        check(digest == expected, f"SHA256 mismatch for {name}")
        hosts[host] = dict(source=name, sha256=digest, **replay_host(json.loads(raw), host))
    a, b = [v["cells"] for v in hosts.values()]
    return dict(
        scope="Frozen Q-N06 diagnostics. No fresh timing, routing decision, or confirmation.",
        policy_use=False,
        interpretation=[
            "Cross checks reuse triples. No timing pairs, joint host estimates or causal contrasts.",
            "LOCO reproduces historical component-sum intervals. Replicates share a cell.",
            "OLS work = dimension times observed CPU accepts, unavailable before solving. Never extrapolate.",
            "Serial minus initialization is counterfactual, not warm. Extrema are sample bounds.",
            "Ideal overlap threshold assumes fixed GPU/CPU ratio and zero residual costs. Null if ratio >= 0.8.",
        ],
        mismatched_route_or_tolerance=[k for k in GRID if any(a[k][v] != b[k][v]
                                                             for v in ("route", "rtol", "atol"))],
        hosts=hosts,
    )


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
