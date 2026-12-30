"""Generate a temporary single-CTA PCR reference with all eight residual gates.

From the repository root:
    python3 -B benchmarks/s06_pcr8_control.py --out /tmp/your-run/pcr8.cu

Compile the resulting file with the original flags and -Icuda. Use the same
initialization flags as its hybrid comparator. The two single-CTA kernels still
run the original PCR. The returned device tag is 6008 only on the target shapes.
No production source or existing generated file is overwritten.
"""
import argparse
import hashlib
from pathlib import Path

DEFAULT_SOURCE = Path(__file__).resolve().parents[1] / "cuda/device_trajectory_kernels.cu"


def control(source: str) -> str:
    def edit(old: str, new: str, count: int = 1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError(f"unexpected CUDA source for {old!r}")
        source = source.replace(old, new)

    edit("const bool hybrid = s06_cr::selected(static_cast<int>(nb));",
         """constexpr bool hybrid = false;
    const bool pcr8 = (nb == 128u || nb == 512u) && nb <= blockDim.x;""", 2)
    # For both supported sizes the dynamic kernel owns exactly one active
    # block row per thread. Outside those sizes its original f0 gate remains.
    for suffix, index in (("", "i"), ("[0]", "idx")):
        solve = ("            if (hybrid) {\n"
                 "                const auto sol = s06_cr::solve(i, static_cast<int>(nb), "
                 "{r0" + suffix + ", r1" + suffix + "},")
        edit(solve, f"""            const double original0 = r0{suffix};
            const double original1 = r1{suffix};
""" + solve)
        for j, extra in ((0, ""), (1, " + 1")):
            edit(f"hybrid ? r{j}{suffix} : f0[2 * {index}{extra}];",
                 f"pcr8 ? original{j} : f0[2 * {index}{extra}];")
    edit("Hybrid preserves each original stage RHS.", "P8 saves each original stage RHS.", 2)
    edit("if (stage == 0 || hybrid)", "if (stage == 0 || pcr8)", 2)
    edit("if (hybrid && !isfinite(denom))", "if (pcr8 && !isfinite(denom))", 2)
    edit("summary->reserved0 = (hybrid && !s_ctrl.stop_flag",
         "summary->reserved0 = (pcr8 && !s_ctrl.stop_flag", 2)
    edit("? s06_cr::kDeviceTag : 0;", "? 6008 : 0;", 2)
    edit("#if defined(MOSAIC_S06_HYBRID) && MOSAIC_S06_HYBRID\n"
         "        stats_out.reserved = summary->reserved0;\n#endif",
         "        stats_out.reserved = summary->reserved0;")
    if source.count("s_bwd = stage == 0 ? bwd : fmax(s_bwd, bwd);") != 2:
        raise ValueError("required maximum over all stages is missing")
    return "// S06 PCR8 generated control. Compile with -Icuda.\n" + source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw = args.source.read_bytes()
    data = control(raw.decode("utf-8")).encode("utf-8")
    with args.out.open("xb") as dst:
        dst.write(data)
    print(f"source_sha256={hashlib.sha256(raw).hexdigest()}")
    print(f"control_sha256={hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
