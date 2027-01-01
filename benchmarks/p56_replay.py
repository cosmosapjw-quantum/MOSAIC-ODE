"""Independent P56/P57 numerical replay. No routing or release authority."""
import math
from pathlib import Path
import struct

import numpy as np
from scipy.linalg.lapack import dgbtrf, dgbtrs

from benchmarks import step_oracle as oracle


TRACE = np.dtype([("t", "<f8"), ("h", "<f8"), ("err", "<f8"), ("eta", "<f8"),
                  ("prev", "<f8"), ("accept", "<i4"), ("reserved", "<i4")])


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _fold(seed, fields, counts):
    """Mix exact binary64 words in the native order, including the sign bit."""
    words = struct.unpack("<" + "Q"*len(fields), struct.pack("<" + "d"*len(fields), *fields))
    for word in (*words, *counts):
        seed = ((seed ^ word)*1099511628211) & ((1 << 64)-1)
    return seed


def _process_gate(m):
    """Validate the P57 clock and allowed split before reading a checkpoint."""
    for k in ("gate_num", "gate_den", "gate_hash", "join_after", "outer_ns",
              "start_ns", "end_ns"):
        _require(type(m[k]) is int and m[k] >= 0, "bad P57 field " + k)
    _require(m["gate_den"] == 5 and m["gate_num"] in (4, 5), "gate ratio")
    _require(0 < m["ns"] < m["outer_ns"] == m["end_ns"]-m["start_ns"]
             <= 120_000_000_000, "process clock")
    mode, split = m["mode"], m["join_after"]
    _require(split == m["prefix_accepted"], "join disagrees with checkpoint")
    if mode == "cpu":
        _require(m["gate_hash"] == 0 and split == 0, "CPU has gate")
    elif mode == "reject-test":
        _require(split == 0 and m["prefix_rejected"] == 1, "rejection split")
    elif mode == "discard-test" or not m["selected"]:
        _require(split == 4, "abstention or discard split")
    else:
        _require(4 <= split <= 160, "delayed split outside range")


def _routing(m, r, p57=False):
    mode = m["mode"]
    if p57:
        _process_gate(m)
    paid, lo, hi = m["paid_ns"], m["cpu_lo"], m["gpu_hi"]
    _require(m["ns"] > 0 and (0 < m["prefix_ns"] <= m["ns"] if mode != "cpu"
                             else m["prefix_ns"] == 0), "prefix cost")
    _require(m["packet"] < 2**64 and m["echo"] < 2**64 and type(m["code"]) is int,
             "packet or result code")
    if mode == "auto":
        if (paid, lo, hi) == (0, 0, 0):
            _require(not m["selected"] and not m.get("profile_sha"), "missing profile")
            r["route"] = "missing_profile_abstention"
        else:
            _require(m["prefix_ns"] <= paid <= min(120_000_000_000, m["ns"])
                     and 0 < lo <= 120_000_000_000 and 0 < hi <= 120_000_000_000,
                     "invalid automatic bounds")
            num = m["gate_num"] if p57 else 4
            _require(m["selected"] == int(5*(paid+hi) <= num*lo), "automatic inequality")
            r["route"] = "auto_selected" if m["selected"] else "auto_abstention"
    else:
        _require((paid, lo, hi) == (0, 0, 0), "unexpected automatic bounds")
        r["route"] = mode
    if mode == "cpu":
        _require(not any(m[k] for k in ("prefix_hash", "prefix_prev_rejected", "prefix_t",
                                        "prefix_h", "prefix_prev", "prefix_next", "packet")),
                 "CPU has checkpoint")
    if not m["selected"]:
        _require(not any(m[k] for k in ("echo", "code", "launches", "dl_ns", "setup_ns",
                                        "h2d_ns", "kernel_ns", "d2h_ns", "release_ns", "close_ns")),
                 "device work on abstention")
    if m["fallback"]:
        # A rejected launch cannot be presented as a confirmed handoff.
        _require((m["code"] == -90 and not m["launches"] and not m["echo"]) or
                 (m["code"] == -92 and mode == "discard-test" and m["launches"] == 1),
                 "unexpected fallback")
        r["route"] = "missing_companion" if m["code"] == -90 else "discarded_device"
    if "label" in m and mode in ("reject-test", "discard-test"):
        _require((m["label"], mode, m["code"]) in {
            ("missing", "discard-test", -90), ("discard", "discard-test", -92),
            ("rejection", "reject-test", 0)}, "mislabeled control")


def _trial(y, h, rtol, atol):
    n = len(y)
    _, _, ab = oracle.brusselator_1d_jac_ab(y, 1./(h*oracle._RODAS_GAMMA))
    lu = np.zeros((7, n), order="F")
    lu[2:] = ab
    lu, piv, info = dgbtrf(lu, 2, 2, overwrite_ab=True)
    _require(not info, "singular independent band factor")
    rows = abs(ab[2])
    for d in (1, 2):
        rows[d:] += abs(ab[2+d, :-d])
        rows[:-d] += abs(ab[2-d, d:])
    norm = float(rows.max())
    eta = 0.
    u = np.empty((8, n))
    for j in range(8):
        z = y + oracle._RODAS_A[j, :j] @ u[:j]
        b = oracle.brusselator_1d_rhs(0., z) + (oracle._RODAS_C_MAT[j, :j]/h) @ u[:j]
        rhs = b.copy()
        xx, info = dgbtrs(lu, 2, 2, rhs[:, None], piv, overwrite_b=True)
        _require(not info, "failed band solve")
        x = xx[:, 0]
        u[j] = x
        delta = b-ab[2]*x
        for d in (1, 2):
            delta[d:] -= ab[2+d, :-d] * x[:-d]
            delta[:-d] -= ab[2-d, d:] * x[d:]
        den = norm*float(abs(x).max()) + float(abs(b).max())
        res = float(abs(delta).max())
        _require(math.isfinite(den) and math.isfinite(res) and (den > 0 or res == 0), "nonfinite stage")
        eta = max(eta, res/den if den else 0.)
    trial = y + oracle._RODAS_B @ u
    err = oracle._wrms(u[7], y, trial, rtol, atol)
    _require(math.isfinite(err) and np.isfinite(trial).all(), "nonfinite trial")
    return trial, err, eta


def _replay(y0, trajectory, path, m, rtol, atol, r, p57=False):
    y = np.asarray(y0, dtype=np.float64)
    out = np.asarray(trajectory, dtype=np.float64)
    n = y.size
    for key in ("cells", "accepted", "rejected", "hash", "prefix_accepted", "prefix_rejected",
                "prefix_hash", "prefix_prev_rejected", "prefix_next", "gpu_accepted",
                "gpu", "selected", "fallback", "launches", "ns", "prefix_ns",
                "paid_ns", "cpu_lo", "gpu_hi", "packet", "echo"):
        _require(type(m[key]) is int and m[key] >= 0, "bad count " + key)
    count = m["accepted"] + m["rejected"]
    _require(0 < count <= 2048 and n == m["cells"]*2 and 32 <= n <= 32768, "size")
    _require(y.shape == (n,) and out.shape == (101, n) and np.isfinite(out).all()
             and out[0].tobytes() == y.tobytes(), "initial state or schedule")
    _require(all(0 < x < math.inf for x in (rtol, atol)), "tolerances")
    _require(Path(path).stat().st_size == count*(TRACE.itemsize+8*n), "ledger length")
    trace = np.fromfile(path, dtype=TRACE, count=count)
    ys = np.memmap(path, mode="r", dtype="<f8", offset=count*TRACE.itemsize, shape=(count, n))
    mode = m["mode"]
    _require(mode in ("cpu", "reject-test", "discard-test", "train", "auto"), "unknown mode")
    join = m["prefix_accepted"] + m["prefix_rejected"]
    _require(join == 0 if mode == "cpu" else 0 < join < count, "prefix size")
    _require(m["gpu"] in (0, 1) and m["fallback"] in (0, 1) and m["selected"] in (0, 1)
             and m["selected"] == m["gpu"] + m["fallback"] and
             (mode != "cpu" or not m["selected"]) and
             (mode not in ("train", "discard-test", "reject-test") or m["selected"]), "route flags")
    if m["gpu"]:
        _require(m["launches"] == 1 and m["code"] == 0 and mode != "discard-test"
                 and m["blocks"] == (m["cells"]+127)//128 <= m["capacity"], "device route")
    _require(m["gpu_accepted"] == (m["accepted"]-m["prefix_accepted"] if m["gpu"] else 0),
             "suffix counts")
    _routing(m, r, p57)
    fingerprint = 14695981039346656037
    t, proposal, prev = 0., (.1 if mode == "reject-test" else .001), -1.
    prior_reject, pos = 0, 1
    for i, a in enumerate(trace):
        r["attempt_index"] = i
        _require(pos < 101, "attempt after completion")
        t0, h, err, eta, prior = (float(a[k]) for k in ("t", "h", "err", "eta", "prev"))
        accept = int(a["accept"])
        _require(a["reserved"] == 0 and accept in (0, 1) and t0 == t and prior == prev
                 and math.isfinite(err) and err >= 0 and 0 <= eta <= 1e-11, "metadata or PI continuity")
        target = .1*pos
        clipped = proposal >= target-t or t+proposal >= target
        expected = target-t if clipped else proposal
        _require(h >= 1e-15 and t+h > t and math.isclose(h, expected, rel_tol=2e-13),
                 "step proposal or clipping")
        fingerprint = _fold(fingerprint, (t0, h, prior, err, eta), (prior_reject+2*clipped,))
        z, wrms, check_eta = _trial(y, h, rtol, atol)
        r["max_eta"] = max(r["max_eta"], check_eta)
        r["max_wrms_delta"] = max(r["max_wrms_delta"], abs(wrms-err))
        r["max_reported_eta"] = max(r["max_reported_eta"], eta)
        if accept and (wrms > 1 or err > 1 or check_eta > 1e-11):
            r["false_acceptances"] += 1
        _require(check_eta <= 1e-11 and (err <= 1) == bool(accept) == (wrms <= 1),
                 "independent accept/reject disagreement")
        _require(abs(wrms-err) <= 1e-4*(1+max(1., wrms)), "WRMS mismatch")
        if accept:
            after = ys[i]
            delta = float(abs(z-after).max())
            scale = max(1e-15, float(abs(y).max()), float(abs(z).max()))
            bound = 1e-11 if p57 else min(1e-10, max(1e-15, 1e-8*scale))+1e-9*scale
            _require(delta <= bound, "accepted state mismatch")
            r["max_state_delta"] = max(r["max_state_delta"], delta)
            r["audited_accept_count"] += 1
            r["max_accepted_wrms"] = max(r["max_accepted_wrms"], wrms)
            fac = 5.
            if err > 0:
                fac = .9*err**(-.2) if prev < 0 else .9*err**(-.14)*max(.0001, prev)**.08
                fac = min(5., max(.2, fac))
            if prior_reject:
                fac = min(1., fac)
            y = after
            if clipped:
                _require(y.tobytes() == out[pos].tobytes(), "output mismatch")
                if h >= .5*proposal:
                    proposal, prior_reject = min(1e30, max(proposal, h*fac)), 0
                t, pos = target, pos+1
            else:
                proposal, prev, prior_reject, t = min(1e30, h*fac), err, 0, t+h
        else:
            _require(ys[i].tobytes() == y.tobytes(), "rejection changed state")
            r["audited_reject_count"] += 1
            proposal = h*min(.5, max(.2, .9*err**(-.2)))
            prior_reject = 1
        # The cost decision is made at the fourth acceptance, even when
        # additional CPU steps run in parallel with device initialization.
        if p57 and mode != "cpu" and (i == 0 if mode == "reject-test"
                                     else accept and r["audited_accept_count"] == 4):
            _require(m["gate_hash"] == fingerprint, "gate fingerprint")
            r["gate_verified"] = True
        if i+1 == join:
            _require(m["prefix_accepted"] == r["audited_accept_count"] and
                     m["prefix_rejected"] == r["audited_reject_count"] and
                     m["prefix_hash"] == fingerprint and m["prefix_t"] == t and
                     m["prefix_prev"] == prev and m["prefix_next"] == pos and
                     m["prefix_prev_rejected"] == prior_reject and
                     math.isclose(m["prefix_h"], proposal, rel_tol=2e-13), "checkpoint mismatch")
            _require((join == 1 and prior_reject) if mode == "reject-test"
                     else ((p57 or m["prefix_accepted"] == 4) and accept), "prefix boundary")
            if p57:
                _require(r.get("gate_verified"), "missing gate before checkpoint")
            # The independent libm calculation may round the last bit differently.
            # After checking its value, use the exact proposal carried on the wire.
            proposal = m["prefix_h"]
            checkpoint = _fold(fingerprint, (t, proposal, prev, rtol, atol, r["max_reported_eta"]),
                               (r["audited_reject_count"], r["audited_accept_count"],
                                pos*2+prior_reject))
            _require(m["packet"] == checkpoint, "checkpoint packet")
            if m["gpu"] or m["code"] == -92:
                _require(m["echo"] == checkpoint, "device checkpoint echo")
                r["echo_verified"] = True
            r["checkpoint_packet"] = checkpoint
            r["checkpoint_verified"] = True
    _require(m["hash"] == fingerprint and m["max_eta"] == r["max_reported_eta"], "fingerprint")
    _require(pos == 101 and t == 10. and r["audited_accept_count"] == m["accepted"]
             and r["audited_reject_count"] == m["rejected"], "incomplete trajectory")
    r.update(passed=True, outputs=pos, fingerprint=fingerprint, attempt_index=None)


def _checked(y0, trajectory, path, meta, rtol, atol, p57):
    result = dict(passed=False, false_acceptances=0, violations_count=0, examples=[],
                  max_wrms_delta=0., max_state_delta=0., max_eta=0., max_reported_eta=0.,
                  max_accepted_wrms=0., audited_accept_count=0, audited_reject_count=0,
                  outputs=0, checkpoint_verified=False, echo_verified=False, attempt_index=None)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            _replay(y0, trajectory, path, meta, rtol, atol, result, p57)
    except (OSError, ArithmeticError, ValueError, TypeError, KeyError, IndexError) as exc:
        result.update(violations_count=1, examples=[str(exc)])
    return result


def replay(y0, trajectory, path, meta, rtol, atol):
    """P56 fixed split. Counts cover checked attempts only."""
    return _checked(y0, trajectory, path, meta, rtol, atol, False)


def replay57(y0, trajectory, path, meta, rtol, atol):
    """P57 process clock, early policy gate and separately bound PI handoff."""
    return _checked(y0, trajectory, path, meta, rtol, atol, True)
