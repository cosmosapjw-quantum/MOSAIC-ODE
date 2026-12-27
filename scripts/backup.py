"""One verified, non-recursive local archive per independent backup scope."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from benchmarks.result_store import digest, locked

MANIFEST = "SHA256SUMS.json"


def inventory(extra):
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).split(b"\0")
    new = subprocess.check_output(
        [
            "git",
            "ls-files",
            "-z",
            "--others",
            "--exclude-standard",
            "--",
            "benchmarks",
            "scripts",
            "cpp",
            "cuda",
            "src",
            "include",
            "tests",
            "harness",
            "tools",
        ]
    ).split(b"\0")
    paths = {Path(os.fsdecode(p)) for p in tracked + new if p}
    paths.update(extra)
    root = Path("artifacts/generated")
    for receipt in (root / "runs").glob("[0-9a-f]*/success.json"):
        record = json.loads(receipt.read_bytes())
        table = receipt.with_name("table." + record["identity"]["format"])
        if digest(table) != record["sha256"]:
            raise ValueError(f"damaged result: {table}")
        paths.update([receipt, table])
    paths.update(p for p in (root / "failures").rglob("*") if p.is_file())
    return sorted(paths)


def verify(path, restore=None):
    with zipfile.ZipFile(path) as z:
        hashes = json.loads(z.read(MANIFEST))
        if len(hashes) + 1 != len(z.namelist()) or set(z.namelist()) != set(hashes) | {
            MANIFEST
        }:
            raise ValueError("incomplete manifest")
        for name, expected in hashes.items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("unsafe member")
            with z.open(name) as f:
                if restore is None:
                    actual = hashlib.file_digest(f, "sha256").hexdigest()
                else:
                    target = restore / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as out:
                        shutil.copyfileobj(f, out)
                    actual = digest(target)
            if actual != expected:
                raise ValueError(f"restore mismatch: {name}")
    return hashes


def backup(out, files):
    out = Path(out)
    if (
        out.name != "latest.zip"
        or out.is_symlink()
        or out.parent.absolute() != out.parent.resolve()
        or not files
    ):
        raise ValueError("dedicated scope/latest.zip and explicit files required")
    with locked(out.parent / ".backup.lock"):
        hashes = {}
        for p in files:
            if (
                p.is_absolute()
                or ".." in p.parts
                or p.absolute() != p.resolve()
                or not p.is_file()
                or p.name == MANIFEST
                or p.name == ".netrc"
                or p.name == "id_rsa"
                or p.name.startswith(".env.")
                or p.suffix.lower()
                in {
                    ".zip",
                    ".bundle",
                    ".whl",
                    ".gguf",
                    ".pem",
                    ".key",
                    ".p12",
                    ".pfx",
                }
                or set(p.parts)
                & {
                    ".git",
                    ".env",
                    ".venv",
                    "venv",
                    "__pycache__",
                    "target",
                    "target_shared",
                    ".cache",
                    "node_modules",
                }
                or zipfile.is_zipfile(p)
            ):
                raise ValueError(f"not a backup input: {p}")
            hashes[str(p)] = digest(p)
        if out.exists():
            previous = verify(out)
            missing = previous.keys() - hashes.keys()
            changed = [
                p
                for p in previous
                if p.startswith(("research/", "artifacts/generated/"))
                and p != "research/mosaic_v10q_qualification/EXECUTION_STATE.json"
                and hashes.get(p) != previous[p]
            ]
            if missing or changed:
                raise ValueError(
                    f"preserve previous evidence before replacement: {sorted(missing | set(changed))}"
                )
            if hashes == previous:
                return digest(out)
        peak = 2 * sum(p.stat().st_size for p in files) + 1024 * 1024
        if peak > 32 * 1024**2:
            subprocess.run(["git", "research", "admit", str(peak)], check=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as temp:
            candidate = Path(temp) / "latest.zip"
            helper = Path.home() / ".local/bin/research-storage"
            if helper.is_file() and os.access(helper, os.X_OK):
                subprocess.run(
                    [helper, "zip", candidate, *sorted(hashes)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            else:
                with zipfile.ZipFile(
                    candidate, "x", compression=zipfile.ZIP_DEFLATED
                ) as z:
                    for name in sorted(hashes):
                        z.write(name)
                    z.writestr(MANIFEST, json.dumps(hashes, sort_keys=True))
            if verify(candidate, Path(temp) / "restore") != hashes or any(
                digest(p) != hashes[str(p)] for p in files
            ):
                raise ValueError("backup inputs changed")
            with candidate.open("rb") as f:
                os.fsync(f.fileno())
            os.replace(candidate, out)
            fd = os.open(out.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        return digest(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "scope", type=Path, nargs="?", default=Path("artifacts/bootstrap")
    )
    parser.add_argument("extra", type=Path, nargs="*")
    args = parser.parse_args()
    path = args.scope / "latest.zip"
    print(backup(path, inventory(args.extra)), path)
