"""Render small diagnostics from one verified index, without invoking a solver."""

import argparse
import json
from html import escape
from pathlib import Path

from benchmarks.result_store import atomic, digest, encode, locked, read_table


def render(index):
    index = Path(index)
    with locked(index.with_suffix(".lock")):
        data = json.loads(index.read_bytes())
        if data.get("schema") != "mosaic-index-1":
            raise ValueError("expected solver index")
        rows = []
        base = index.parent.resolve()
        for name, ref in data["tables"].items():
            target = (base / ref["path"]).resolve()
            if not target.is_relative_to(base):
                raise ValueError(f"table path escapes index directory: {ref['path']}")
            table = read_table(ref, index.parent)
            receipt = json.loads(
                (index.parent / ref["path"]).with_name("success.json").read_bytes()
            )
            if (
                digest(encode(receipt["identity"])) != ref["key"]
                or receipt["sha256"] != ref["sha256"]
            ):
                raise ValueError("reference does not match receipt")
            metric = next(
                k
                for k in (
                    "max_principal_branch_error",
                    "max_discrete_error",
                    "mass_error",
                    "errors",
                )
                if k in table
            )
            value = table[metric]
            if isinstance(value, list):
                value = max(value)
            label = f"{name} · {metric}"
            rows.append((label, value, ref))
        md = [
            "# Solver diagnostics",
            "",
            "Each bar uses its row's metric. Timing samples are historical.",
            "",
        ]
        svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{len(rows) * 58 + 12}">'
        ]
        for i, (name, value, ref) in enumerate(rows):
            md.append(f"- [{name}]({ref['path']}) = {value:.8g}  `{ref['sha256']}`")
            y = i * 58 + 20
            # Normalize only within each metric.
            peak = max(
                v
                for label, v, _ in rows
                if label.split(" · ")[-1] == name.split(" · ")[-1]
            )
            width = 500 * value / peak if peak else 0
            svg.append(
                f'<a href="{escape(ref["path"])}" data-sha256="{ref["sha256"]}"><text x="10" y="{y}">{escape(name)} = {value:.8g}</text><rect x="10" y="{y + 8}" width="{width}" height="12" fill="#22668a"/></a>'
            )
        atomic(index.with_suffix(".md"), ("\n".join(md) + "\n").encode())
        atomic(index.with_suffix(".svg"), ("\n".join(svg + ["</svg>"]) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    render(parser.parse_args().index)
