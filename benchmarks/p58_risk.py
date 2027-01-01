"""Prequential cold-process cost forecasts. Diagnostic only, no release authority.

Predict from previously closed CPU/forced-GPU pairs and the current paid
prefix. Replay only the subset of P57 decisions with known GPU outcomes.
This program never imputes a latency after an unobserved counterfactual.
"""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


P57 = Path(__file__).resolve().parents[1] / "research/p57_cold_crossover_20270101"
PINS = {
    "RESULTS": "95a0b17fd158c35041eec252e6707616f2b41f1fdcf292f4d973a1d5ea1c07ef",
    "REFINEMENT": "4e72b4da0a637fac976558a88e4fb9b5f30bb0f590ce005be4e747e1ff5e5c7b",
    "STRICT": "fa62def65286e652ef32feb746384ee2221013e4fe0e41347259d9859772ad1a",
}
POST = ("setup_ns", "h2d_ns", "kernel_ns", "d2h_ns", "release_ns", "close_ns")
METHODS = ("frozen", "components", "load", "expanding")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def integer(x):
    return type(x) is int and x >= 0


def clock(m):
    require(all(integer(m[k]) for k in ("start_ns", "end_ns", "outer_ns", "ns")),
            "invalid time field")
    require(0 < m["ns"] < m["outer_ns"] == m["end_ns"]-m["start_ns"]
            <= 120_000_000_000 and m["shadow"] is False, "clock or shadow")


def partition(b):
    """Disjoint decomposition including process I/O and termination."""
    clock(b)
    p, j = b["prefix_ns"], b["joined_ns"]
    require(integer(p) and integer(j) and 0 < p < j <= b["ns"], "bad join")
    parts = tuple(b[k] for k in POST)
    require(all(integer(x) and x > 0 for x in parts), "post-join cost")
    other = b["ns"] - j - sum(parts)
    require(other >= 0, "double counting")
    return (j-p, b["outer_ns"]-b["ns"], *parts, other)


@dataclass(frozen=True)
class Forecast:
    cpu_lo: int
    remainder: int
    ceiling: int
    admitted: bool


@dataclass(frozen=True)
class Envelope:
    """State for one immutable workload, native binary pair and device."""
    key: tuple
    samples: int
    end_ns: int
    cpu_lo: int
    worst: int
    maxima: tuple
    slope: Fraction

    def predict(self, paid_ns, numerator, start_ns, gate_hash, method="expanding"):
        require(integer(start_ns) and start_ns > self.end_ns, "look-ahead")
        require(integer(gate_hash) and gate_hash == self.key[-1], "gate mismatch")
        require(integer(paid_ns) and 0 < paid_ns <= 120_000_000_000, "prefix")
        require(integer(numerator) and numerator in (4, 5), "unknown gate")
        require(method in METHODS, "unknown method")
        u = self.worst
        if method != "frozen":
            u = sum(self.maxima)
            if method != "components":
                # ceil(P * max_i[(J_i-p_i)/p_i]), without float conversions.
                h = self.slope
                extra = -(-(paid_ns*h.numerator) // h.denominator)
                u += max(0, extra - self.maxima[0])
        ceiling = self.cpu_lo*numerator//5 - paid_ns
        return Forecast(self.cpu_lo, u, ceiling, u <= ceiling)


def update(previous, a, b):
    """Observe after the block closes. Never learn selectively from V."""
    clock(a)
    z = partition(b)
    require(a["role"] == "A" and b["role"] == "B" and a["label"] == b["label"]
            and a["mode"] == "cpu" and b["mode"] == "train", "not an A/B pair")
    require(a["end_ns"] < b["start_ns"] or b["end_ns"] < a["start_ns"],
            "overlapping arms")
    require(all(a[k] == b[k] for k in ("cells", "rtol", "atol", "target", "y_sha")),
            "incompatible workload")
    require(a["gpu"] == a["selected"] == a["launches"] == 0 and
            b["selected"] == b["gpu"] == b["launches"] == 1 and
            b["packet"] == b["echo"] and b["gpu_accepted"] > 0 and
            not any(t[k] for t in (a, b) for k in ("code", "fallback", "paid_ns")),
            "uncalibrated route")
    key = tuple(b[k] for k in ("cells", "rtol", "atol", "target", "y_sha",
                              "connections", "join_after", "gate_hash"))
    lo, end = a["outer_ns"], max(a["end_ns"], b["end_ns"])
    h = Fraction(z[0], b["prefix_ns"])
    if previous is None:
        return Envelope(key, 1, end, lo, sum(z), z, h)
    require(previous.key == key, "mixed calibration key")
    require(previous.end_ns < min(a["start_ns"], b["start_ns"]), "out of order")
    return Envelope(key, previous.samples+1, end, min(lo, previous.cpu_lo),
                    max(sum(z), previous.worst),
                    tuple(map(max, previous.maxima, z)), max(previous.slope, h))


def pinned():
    docs = {}
    for name, expected in PINS.items():
        data = (P57/(name+".json")).read_bytes()
        require(sha256(data).hexdigest() == expected, "P57 bytes changed")
        docs[name] = json.loads(data)
    return docs["RESULTS"], docs["REFINEMENT"], docs["STRICT"]


def replay():
    primary, extra, strict = pinned()
    cells = {**primary["cells"], **extra["cells"]}
    for name in sorted(cells, key=int):
        c = cells[name]
        fixed = None
        for pair in c["c"]:
            fixed = update(fixed, pair["A"], pair["B"])
        require(fixed.samples == 3, "calibration size")
        online = fixed
        closed = fixed.end_ns
        blocks = c["v"] + (extra["repeat"] if name == "8192" else [])
        for block in blocks + strict["cells"][name]["rows"]:
            m, a = block["V"], block["A"]
            clock(m)
            clock(a)
            require(closed < min(x["start_ns"] for x in block.values()),
                    "unfinished history")
            require(m["cells"] == int(name) and m["role"] == "V" and
                    m["gpu"] == m["selected"] and not (m["code"] or m["fallback"])
                    and m["gate_den"] == 5, "V receipt")
            num, p = m["gate_num"], m["paid_ns"]
            for method in METHODS:
                state = online if method == "expanding" else fixed
                f = state.predict(p, num, m["start_ns"], m["gate_hash"], method)
                if method == "frozen":
                    require((m["cpu_lo"], m["gpu_hi"], m["gpu"]) ==
                            (f.cpu_lo, f.remainder, int(f.admitted)), "P57 mismatch")
                require(not f.admitted or m["gpu"], "unobserved counterfactual")
                # Only now use realized outcomes. A missing latency is censored.
                miss = (m["outer_ns"]-p > f.remainder) if m["gpu"] else None
                yield dict(n=int(name), label=m["label"], method=method,
                           numerator=num, samples=state.samples, admitted=f.admitted,
                           forecast_ns=f.remainder, ceiling_ns=f.ceiling, miss=miss,
                           ceiling_miss=(m["outer_ns"]-p > f.ceiling) if f.admitted else None,
                           paired_loss=(5*m["outer_ns"] > num*a["outer_ns"])
                           if f.admitted else None)
            if "B" in block:
                online = update(online, a, block["B"])
            closed = max(x["end_ns"] for x in block.values())


def summary():
    rows = list(replay())
    result = {}
    for method in METHODS:
        result[method] = {}
        for num in (5, 4):
            subset = [r for r in rows if r["method"] == method and r["numerator"] == num]
            known = [r for r in subset if r["miss"] is not None]
            keep = [r for r in subset if r["admitted"]]
            result[method][num] = dict(total=len(subset), known=len(known),
                known_misses=sum(r["miss"] for r in known), retained=len(keep),
                misses=sum(r["miss"] for r in keep),
                ceiling_misses=sum(r["ceiling_miss"] for r in keep),
                paired_losses=sum(r["paired_loss"] for r in keep))
    return result


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
