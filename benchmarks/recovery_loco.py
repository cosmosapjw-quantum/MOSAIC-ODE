"""S06 cell-extrema prediction diagnostics. No routing or release authority.

Independent homoscedastic Gaussian errors in an affine cell-level model are
assumptions, not consequences of repeated timings. Report conditional coverage
separately from abstention, without pooling method families or refitting on
the second time window.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics

from scipy import stats

T_SPANS = {0: 10.0, 1: 10.0, 2: 100.0, 3: 10.0}
METRICS = ("cpu", "serial_wall", "serial_comp", "overlap")


def causal_work_covariate(dim: int, t_span: float, tau: float) -> float:
    if (type(dim) is not int or dim <= 0 or
            any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                for x in (t_span, tau))):
        raise ValueError("invalid causal covariate inputs")
    return math.log10(dim) + math.log10(t_span) - math.log10(tau)


def _ols_pi95(xs, ys, x_new):
    """Two-sided marginal prediction interval, one extremum per training cell."""
    n = len(xs)
    if n < 3 or len(ys) != n or not all(math.isfinite(v) for v in (*xs, *ys, x_new)):
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    ss = math.fsum((x - mx) ** 2 for x in xs)
    if not ss > 0.0:
        return None
    slope = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / ss
    resid = math.fsum(((y - my) - slope * (x - mx)) ** 2 for x, y in zip(xs, ys, strict=True))
    sigma = math.sqrt(resid / (n - 2))
    if sigma <= math.ulp(max(map(abs, ys))):
        return None
    predicted = my + slope * (x_new - mx)
    half = float(stats.t.ppf(0.975, df=n - 2)) * sigma * math.sqrt(
        1 + 1/n + (x_new - mx)**2 / ss)
    lo, hi = predicted - half, predicted + half
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        return None
    return [lo, hi]


def _design(c):
    return [c[k] for k in ("cal_case", "dim", "tau", "kernel_family", "route", "rtol", "atol")]


def _fit(cells):
    folds = {}
    for cid, held in cells.items():
        train = [r for k, r in cells.items() if k != cid and
                 (r["kernel_family"], r["route"]) == (held["kernel_family"], held["route"])]
        xs = [r["x"] for r in train]
        fold = {"design": _design(held), "train": [r["cell_id"] for r in train],
                "x_causal": held["x"], "residual_df": max(0, len(train) - 2)}
        for mode in METRICS:
            ys = [r["targets"][mode] for r in train]
            if any(y is None for y in ys):
                reason = {"cpu": "ineligible_cpu_training", "overlap": "non_handoff_or_fallback_in_overlap_training"}.get(
                    mode, "fallback_or_non_gpu_in_serial_training")
                interval = None
            else:
                interval = _ols_pi95(xs, ys, held["x"])
                reason = None if interval else "insufficient_or_degenerate_cell_model"
            fold["pi_"+mode+"_ms"] = interval
            fold[mode+"_fit_issue"] = reason
        folds[cid] = fold
    return folds


def freeze_bytes(folds):
    return (json.dumps(folds, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _checked(row):
    i = row["cal_case"]
    if type(i) is not int or i not in T_SPANS:
        raise ValueError("unknown calibration class")
    x = causal_work_covariate(row["dim"], T_SPANS[i], row["tau"])
    if "x" in row and x != row["x"]:
        raise ValueError("covariate drift")
    if any(not _finite(row[k]) or row[k] <= 0 for k in ("rtol", "atol")):
        raise ValueError("invalid tolerance")
    if set(row["targets"]) != set(METRICS) or any(
            v is not None and (not _finite(v) or v <= 0) for v in row["targets"].values()):
        raise ValueError("nonpositive or malformed cost")
    return dict(row, x=x)


def evaluate(rows, *, frozen=None, calibration_sha256=None):
    """Fit only during calibration. A held cell never enters its own forecast."""
    cells = {r["cell_id"]: _checked(r) for r in rows}
    if not cells or len(cells) != len(rows) or len({tuple(_design(c)) for c in rows}) != len(rows):
        raise ValueError("missing or duplicated design")
    predictions = _fit(cells) if frozen is None else frozen
    digest = hashlib.sha256(freeze_bytes(predictions)).hexdigest()
    if frozen is not None and digest != calibration_sha256:
        raise ValueError("missing or mismatched calibration forecast digest")
    if predictions.keys() != cells.keys():
        raise ValueError("holdout cell coverage drift")
    by_mode = {m: dict(covered=0, total=0) for m in METRICS}
    out = {}
    reasons = []
    for cid, row in cells.items():
        p = predictions[cid]
        expected = {k for k, r in cells.items() if k != cid and
                    (r["kernel_family"], r["route"]) == (row["kernel_family"], row["route"])}
        if (p["design"] != _design(row) or p["x_causal"] != row["x"]
                or set(p["train"]) != expected or len(p["train"]) != len(expected)
                or p["residual_df"] != max(0, len(expected) - 2)):
            raise ValueError("holdout design drift")
        for m in METRICS:
            z = p["pi_"+m+"_ms"]
            if (z is None) != (p[m+"_fit_issue"] is not None) or (z is not None and (
                    len(expected) < 3 or not isinstance(z, list) or len(z) != 2
                    or not all(_finite(v) for v in z) or not z[0] < z[1])):
                raise ValueError("invalid interval")
        rec = dict(p)
        cpu = p["pi_cpu_ms"]
        cpu_issue = p["cpu_fit_issue"]
        if cpu is None or cpu[0] <= 0:
            cpu_issue = cpu_issue or "non_positive_or_degenerate_cpu_pi_lo"
        elif row["targets"]["cpu"] is None:
            cpu_issue = "ineligible_held_cpu"
        rec["cpu_abstained_reason"] = cpu_issue
        for m in METRICS:
            interval, observed = p["pi_"+m+"_ms"], row["targets"][m]
            if cpu_issue is None and interval is not None and observed is not None:
                by_mode[m]["total"] += 1
                by_mode[m]["covered"] += int(interval[0] <= observed <= interval[1])
        for path, metrics in (("serial", ("serial_wall", "serial_comp")), ("overlap", ("overlap",))):
            issue = next((p[m+"_fit_issue"] for m in metrics if p[m+"_fit_issue"]), cpu_issue)
            if not issue and any(row["targets"][m] is None for m in metrics):
                issue = "ineligible_held_path"
            intervals = [p["pi_"+m+"_ms"] for m in metrics]
            if not issue and any(z is None or z[1] <= 0 for z in intervals):
                issue = "invalid_cost_upper"
            rec[path+"_abstained_reason"] = issue
            rec[path+"_pi_pass_08"] = (issue is None and
                                       5 * max(z[1] for z in intervals) <= 4 * cpu[0])
            if issue:
                reasons.append(f"{cid}:{path} {issue}")
        out[cid] = rec
    evaluated = by_mode["cpu"]["total"]
    return dict(cells=out, frozen_folds=predictions, calibration_sha256=digest,
                fit_source="calibration" if frozen is None else "calibration_frozen",
                unit="one_extremum_per_cell", uses_post_hoc_accepted_steps=False,
                covariate="log10(dim * t_span) - log10(tau)", per_mode_coverage=by_mode,
                evaluated_cells=evaluated, abstained_cells=len(out)-evaluated,
                serial_pi_pass_count=sum(r["serial_pi_pass_08"] for r in out.values()),
                overlap_pi_pass_count=sum(r["overlap_pi_pass_08"] for r in out.values()),
                observations_total=sum(v["total"] for v in by_mode.values()),
                observations_covered=sum(v["covered"] for v in by_mode.values()),
                abstentions=reasons)
