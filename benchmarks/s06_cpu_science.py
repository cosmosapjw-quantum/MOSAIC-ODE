"""Recheck the 12 calibration inputs. No CUDA, dispatch learning or confirmation."""
from argparse import ArgumentParser, Namespace
import json
from pathlib import Path

from benchmarks import shared_probe as sp
from benchmarks.replay_shared_cost import GRID, INPUTS


def check(binary, out):
    out.mkdir(parents=True, exist_ok=False)
    reference = {}
    cells = {}
    executable = sp.digest(binary)
    sp.require(sp.digest(sp.CONFIG) == INPUTS["shared_host"][1], "changed grid")
    for c in json.loads(sp.CONFIG.read_text())["cells"]:
        i = c["cal_case"]
        if i not in reference:
            reference[i] = sp.references(c)
        ref, gap, t = reference[i]
        args = Namespace(binary=binary, cuda_lib=None,
                         mode="cpu-abstain" if i < 2 else "cpu-orbit")
        cid = c["cell_id"]
        sp.require(cid not in cells and GRID[cid] == (i, c["tau"]), "coverage")
        errors = []
        arms = {}
        for label in "AB":
            m, y = sp.run_arm(args, c, label)
            err = sp.errors(y, ref)
            path = out / (cid.replace(":", "_") + label + (".jsonl" if i < 2 else ".f64"))
            proof = sp.audit(args, c, label, m, y, t, path)
            sp.require(not m["gpu"] and not m["fallbacks"] and not m["fallback_triggered"]
                       and not m["discarded_gpu_steps"], "unexpected CPU fallback")
            errors.append(err)
            arms[label] = dict(errors=err, accepted=m["accepted"], orbit_dof=m["orbit_dof"],
                               trajectory_sha256=m["traj_sha256"],
                               **{k: v for k, v in proof.items() if k != "audit_ns"})
        passed = all(sp.matching(c["tau"], *p) for p in zip(*errors, gap, strict=True))
        cells[cid] = dict(route=c["route"], rtol=c["rtol"], atol=c["atol"], gap=gap,
                          matched=passed, **arms)
        sp.write(out / (cid.replace(":", "_") + ".json"), cells[cid])
    sp.require(set(cells) == set(GRID) and executable == sp.digest(binary), "missing cells or drift")
    return dict(binary=executable, calibration_sha256=sp.digest(sp.CONFIG), cells=cells,
                matched=sum(r["matched"] for r in cells.values()),
                replayed=sum(r[k]["audited"] for r in cells.values() for k in "AB"),
                release_eligible=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.binary.resolve(), args.out)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["matched"] != 12:
        raise SystemExit(1)
