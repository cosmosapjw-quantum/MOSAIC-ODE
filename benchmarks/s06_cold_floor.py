"""Cold single-IVP feasibility. No device calls, timing, or qualification authority.

review() only reads hash-pinned Q records. screen() consumes separate, normalized
calibration evidence, never a future step count or a confirmation row. The two
functions intentionally do not feed each other.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from statistics import mean

from benchmarks import replay_shared_cost as frozen


def _floor(cell):
    cpu, ser, ov = [cell[k]["runs"] for k in frozen.MODES]
    ns = frozen.tick
    c = [ns(r, "total") for r in cpu]
    init = min(ns(r, "init") for r in ser + ov)
    workspace = min(ns(r, "workspace_create") for r in ser + ov)
    g = max(ns(r, "gpu_suffix") for r in ser)
    zero = max(ns(r, "total") - ns(r, "init") for r in ser)
    components = g + max(ns(r, "teardown") for r in ser)
    # Keep fifths of ns in integers until display. Negative deficit = headroom.
    def deficit(cost, budget_basis=min(c)):
        return (5 * cost - 4 * budget_basis) / 5_000_000

    # Durations may have different origins. These are clock discrepancies,
    # not a claim that min(prefix,init) was all useful overlapped computation.
    init_gaps, additions, residuals = [], [], []
    for r in ov:
        i, p, b, d, total = [ns(r, k) for k in
                             ("init", "cpu_prefix", "gpu_suffix", "teardown", "total")]
        init_gaps.append(i - p)
        additions.append(i + p + b + d - total)
        residuals.append(total - max(i, p) - b - d)
    return dict(
        route=cell["route"], cpu_min_ms=min(c)/1e6, cpu_max_ms=max(c)/1e6,
        best_observed_init_ms=init/1e6, min_init_over_cpu=init/max(c),
        optimistic_deficit_ms=deficit(init, max(c)),
        min_init_cut_fraction=max(0, 5*init - 4*max(c))/(5*init),
        workspace_min_over_strict_budget=5*workspace/(4*min(c)),
        strict_budget_ms=4*min(c)/5e6, body_hi_ms=g/1e6, body_deficit_ms=deficit(g),
        body_plus_teardown_deficit_ms=deficit(components),
        zero_init_serial_hi_ms=zero/1e6, zero_init_serial_deficit_ms=deficit(zero),
        zero_init_serial_pass=5*zero <= 4*min(c),
        natural_handoffs=sum(r["handoff_occurred"] for r in ov),
        min_init_minus_prefix_ms=min(init_gaps)/1e6,
        overlap_serialization_overcount_ms=[v/1e6 for v in additions],
        overlap_wall_minus_ideal_ms=[v/1e6 for v in residuals],
    )


def review(source=frozen.SOURCE):
    hosts = {}
    for host, (filename, digest) in frozen.INPUTS.items():
        raw = (source / filename).read_bytes()
        frozen.check(hashlib.sha256(raw).hexdigest() == digest, "archive SHA256")
        payload = json.loads(raw)
        frozen.replay_host(payload, host)  # Includes accuracy, full grid and raw timings.
        cells = {c["cell_id"]: _floor(c) for c in payload["cells"]}
        best = min(cells, key=lambda k: cells[k]["min_init_over_cpu"])
        hosts[host] = dict(
            source=filename, sha256=digest, cells=cells, most_favorable_ratio_cell=best,
            min_init_over_cpu=cells[best]["min_init_over_cpu"],
            min_init_cut_fraction=cells[best]["min_init_cut_fraction"],
            min_optimistic_deficit_ms=min(r["optimistic_deficit_ms"] for r in cells.values()),
            min_workspace_over_strict_budget=min(r["workspace_min_over_strict_budget"]
                                                 for r in cells.values()),
            min_init_minus_prefix_ms=min(r["min_init_minus_prefix_ms"] for r in cells.values()),
            body_only_passes=sum(r["body_deficit_ms"] <= 0 for r in cells.values()),
            zero_init_serial_passes=sum(r["zero_init_serial_pass"] for r in cells.values()),
            natural_handoffs=sum(r["natural_handoffs"] for r in cells.values()),
        )
    return dict(
        scope="Diagnostic extrema within two archived experiments. No future lower bound.",
        policy_use=False,
        interpretation=[
            "Optimistic deficit = minimum observed init (both modes) minus 4/5 maximum CPU.",
            "Other deficits use 4/5 minimum CPU. Negative values indicate headroom.",
            "Serial wall minus init holds every other observed cost fixed. It is not warm.",
            "Overlap overcount = I + P + G + D - wall, residual = wall - max(I,P) - G - D.",
            "A missing GPU suffix in overlap is no evidence for a fast GPU body.",
        ],
        hosts=hosts,
    )


IDENTITY = {"cell", "mode", "route", "build_sha256", "host_sha256",
            "input_sha256", "output_grid_sha256"}


def _require(test, message):
    if not test:
        raise ValueError(message)


def _digest(v):
    return isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)


def _identity(spec):
    _require(type(spec) is dict and spec.keys() == IDENTITY, "pre-solve inputs only")
    _require(all(_digest(spec[k]) for k in IDENTITY if k.endswith("_sha256")), "identity hashes")
    _require(spec["mode"] in ("serial-gpu", "overlap-cowork"), "unknown mode")
    i, tau = frozen.GRID[spec["cell"]]
    routes = ("RODAS5P_BANDED",) if i < 2 else ("DOPRI5_DENSE", "TSIT5_DENSE")
    _require(spec["route"] in routes, "route")
    return i, tau


def _integer(r, k, low=0):
    value = r[k]
    _require(type(value) is int and value >= low, k)
    return value


def _verify_row(r, tau, overlap):
    _require(r["automatic"] is True and r["injected"] is False, "forced diagnostic")
    _require(r["paired_replay_verified"] is True and r["gpu"] is True, "paired audit or device")
    _require(r["handoff_occurred"] is overlap, "handoff")
    for k in ("launch_count", "h2d_count", "d2h_count", "block"):
        _integer(r, k, 1)
    for k in ("fallback_triggered", "gpu_error_fallbacks", "fallbacks",
              "false_acceptances", "unauthorized_derivatives"):
        _require(_integer(r, k) == 0, k)
    for k in ("cpu_fallback_steps", "fallback_reason", "discarded_gpu_steps",
              "test_init_delay_us", "test_cpu_step_delay_us", "test_inject_gpu_suffix_fail"):
        if k in r:
            _require(_integer(r, k) == 0, k)
    p, g = _integer(r, "prefix_steps"), _integer(r, "suffix_steps", 1)
    _require((p > 0) == overlap and p+g == _integer(r, "accepted", 1)
             == _integer(r, "audited", 1), "committed steps")
    cpu, wall, i, b, d, prefix = [_integer(r, k) for k in
                                 ("cpu_ns", "wall_ns", "init_ns", "suffix_ns",
                                  "teardown_ns", "prefix_ns")]
    _require(min(cpu, wall, i, b) > 0 and max(cpu, wall) <= 120_000_000_000
             and (prefix > 0) == overlap and max(i, prefix)+b+d <= wall, "clock")
    a, z, dis = r["cpu_errors"], r["device_errors"], r["disagreement"]
    _require(all(map(frozen.valid_pair, (a, z, dis))) and
             frozen.matched(tau, {"errors_l2_wrms": a}, {"errors_l2_wrms": z}, dis),
             "strict two-metric accuracy")


def _envelope(records, overlap):
    _require(len(records) >= 3, "at least three distinct calibration pairs")
    upper = None if overlap else sum(max(r[k] for r in records)
                                     for k in ("init_ns", "suffix_ns", "teardown_ns"))
    return dict(cpu=min(r["cpu_ns"] for r in records),
                wall=max(r["wall_ns"] for r in records), components=upper)


def _predict(train, target_dim, key, upper):
    """LOCO linear prediction using pre-solve dimension and one envelope per cell.

    There are exactly two distinct dimensions in a six-cell family. With the
    target removed the two group means are the OLS fitted values, leverage at
    the target is 1/n_same and residual df = 5 - 2. Student-t PI is conditional
    on iid normal cell residuals, a diagnostic assumption, not coverage proof.
    """
    groups = {}
    for cell, env in train.items():
        dim = frozen.CASES[frozen.GRID[cell][0]][1]
        groups.setdefault(dim, []).append(env[key])
    _require(len(train) == 5 and len(groups) == 2 and target_dim in groups, "LOCO design")
    same = groups[target_dim]
    rss = sum((y-mean(group))**2 for group in groups.values() for y in group)
    t975_df3 = 3.182446305284263
    width = t975_df3 * math.sqrt((rss/3) * (1+1/len(same)))
    return math.ceil(mean(same)+width) if upper else math.floor(mean(same)-width)


def _screen(request, rows):
    i, _ = _identity(request)
    target = request["cell"]
    overlap = request["mode"] == "overlap-cowork"
    family = {k for k, (j, _) in frozen.GRID.items() if (i < 2) == (j < 2)}
    fit = {k: [] for k in family}
    valid, seen, identities = [], set(), {target: request}
    _require(isinstance(rows, list), "missing evidence")
    bindings = {}
    for row in rows:
        spec = row["identity"]
        grid, tau = _identity(spec)
        for k in ("input_sha256", "output_grid_sha256"):
            _require(bindings.setdefault((k, spec[k]), grid) == grid, "cross-grid hash alias")
        cid = spec["cell"]
        _require(cid in family and spec == identities.setdefault(cid, spec)
                 and all(spec[k] == request[k] for k in ("mode", "route", "build_sha256", "host_sha256")),
                 "input, output, route, build or environment changed")
        trial = row["trial_sha256"]
        _require(_digest(trial) and trial not in seen, "duplicate or invalid trial")
        seen.add(trial)
        _verify_row(row, tau, overlap)
        phase = row["phase"]
        if phase == "fit":
            fit[cid].append(row)
        else:
            _require(phase == "validation" and cid == target, "unexpected validation cell")
            valid.append(row)
    train = {k: _envelope(v, overlap) for k, v in fit.items()}
    holdout = _envelope(valid, overlap)
    _require(max(r["block"] for rs in fit.values() for r in rs) <
             min(r["block"] for r in valid), "validation not separated in time")
    empirical = train.pop(target)
    dim = frozen.CASES[i][1]
    pi = dict(cpu_lo=_predict(train, dim, "cpu", False),
              wall_hi=_predict(train, dim, "wall", True),
              components_hi=None if overlap else _predict(train, dim, "components", True))
    reason = []
    for name, bound in (("fit", empirical), ("validation", holdout),
                        ("LOCO", dict(cpu=pi["cpu_lo"], wall=pi["wall_hi"],
                                      components=pi["components_hi"]))):
        if bound["cpu"] <= 0 or 5*max(bound["wall"], bound["components"] or 0) > 4*bound["cpu"]:
            reason.append(name)
    return dict(decision="abstain" if reason else "candidate", reason=" ".join(reason),
                fit_ns=empirical, validation_ns=holdout, pi95_ns=pi, policy_use=False)


def screen(request, rows):
    """Return a research candidate or abstain. Never dispatch or authorize release.

    request contains only IDENTITY. All rows are PREVIOUS paired calibration
    measurements. input_sha256 binds the IVP, tolerances and algorithm options.
    output_grid_sha256 binds requested times and shape, never the unknown solution.
    trial_sha256 identifies a unique logged run with independent FP64 audits of
    both arms. An upstream reviewer must verify these digests, device telemetry,
    pairing, disjoint blocks and provenance. This arithmetic check alone cannot.
    """
    try:
        return _screen(request, rows)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        return dict(decision="abstain", reason=str(exc), policy_use=False)


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
