"""Collect diagnostic CPU trajectories. Do not synthesize absent GPU timings."""

import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
from .qualification import CELLS, errors
from .reaction_reference import CASES, problem


def run(directory):
    for model, n, tau in CELLS:
        i = CASES.index((model, n))
        y, rhs, _, _ = problem(model, n)
        ref, bdf = [
            np.load(directory / "references" / f"{i}-{m}.npy") for m in ("Radau", "BDF")
        ]
        data = dict(
            cell=[model, n, tau],
            host="diagnostic_only",
            disagreement=errors(bdf, ref),
            route="RODAS5P_BANDED" if i < 2 else "DOPRI5",
            rtol=tau,
            atol=tau / 100,
        )
        try:
            p = subprocess.run(
                [directory / "mosaic_cohort_cpu", str(i), str(tau)],
                input=y.tobytes(),
                capture_output=True,
                timeout=120,
                check=True,
            )
            array = np.frombuffer(p.stdout, dtype=np.float64).reshape(102, n)
            if not np.allclose(
                array[0], rhs(0, y), rtol=1e-12, atol=1e-10
            ) or not np.array_equal(array[1], ref[0]):
                raise ValueError("initial state or stencil mismatch")
            data.update(
                errors=errors(array[1:], ref),
                solver_seconds=float(p.stderr),
                outputs=101,
            )
        except (ValueError, subprocess.SubprocessError) as e:
            data["failure"] = str(e)
        yield data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    for row in run(parser.parse_args().directory):
        print(json.dumps(row, allow_nan=False), flush=True)
