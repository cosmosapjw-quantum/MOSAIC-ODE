"""Local, resumable solver diagnostics. Never use for qualification timings."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "artifacts/generated"


def encode(value):
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def digest(data):
    if isinstance(data, Path):
        with data.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    return hashlib.sha256(data).hexdigest()


def provenance(root=ROOT):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    paths = git(
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
        "--",
        "src",
        "cpp",
        "cuda",
        "include",
        "benchmarks",
        "scripts",
        "Makefile",
        "CMakeLists.txt",
        "VERSION",
        "setup.py",
        "pyproject.toml",
        "uv.lock",
        "poetry.lock",
        "Pipfile.lock",
        "Cargo.lock",
        "pdm.lock",
        "requirements.lock",
        "*requirements*.txt",
        "Cargo.toml",
        "CMakePresets.json",
    )
    dirty = git("diff", "HEAD", "--name-only", "-z")
    files = sorted({os.fsdecode(p) for p in (paths + dirty).split(b"\0") if p})
    sources = {p: digest(root / p) if (root / p).is_file() else None for p in files}
    locks = {
        name: sha
        for name, sha in sources.items()
        if name.endswith(".lock")
        or Path(name).name.startswith("requirements")
        or name == "pyproject.toml"
    }
    tools = {"python": sys.version, "platform": platform.platform()}
    for name in ("numpy", "scipy", "torch", "setuptools"):
        try:
            tools[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            tools[name] = None
    for name in ("cc", "c++", "cmake"):
        try:
            tools[name] = subprocess.check_output(
                [name, "--version"], text=True
            ).splitlines()[0]
        except (FileNotFoundError, subprocess.CalledProcessError):
            tools[name] = None
    return {
        "head": git("rev-parse", "HEAD").decode().strip(),
        "version": (root / "VERSION").read_text().strip(),
        "dependency_sha256": locks,
        "working_tree_sha256": digest(encode(sources)),
        "staged_sha256": digest(git("diff", "--cached", "--raw", "--no-abbrev")),
        "native": {
            p.name: digest(p)
            for p in sorted((root / "src/weaveode").glob("_native*.so"))
        },
        "tools": tools,
        "environment": {
            k: os.environ.get(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "PYTHONHASHSEED",
                "CFLAGS",
                "CXXFLAGS",
            )
        },
    }


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            if digest(temp) != digest(data):
                raise OSError("write verification failed")
            os.replace(temp, path)
            _fsync_dir(path.parent)
        finally:
            temp.unlink(missing_ok=True)


class Rejected(ValueError):
    def __init__(self, row):
        self.row = row
        super().__init__(
            str(row.get("failure") or row.get("message") or "solver rejected")
        )


def validate(row):
    if not isinstance(row, dict) or not row:
        raise ValueError("empty solver result")
    fa = row.get("false_acceptances", 0)
    if (
        "failure" in row
        or row.get("accepted", True) is not True
        or row.get("success", True) is not True
        or type(fa) is not int
        or fa != 0
    ):
        raise Rejected(row)
    encode(row)  # Also reject non-finite floats.


def read_table(ref, base=Path(".")):
    path = base / ref["path"]
    if digest(path) != ref["sha256"]:
        raise ValueError(f"invalid table digest: {path}")
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False, mmap_mode="r")
    row = json.loads(path.read_bytes())
    validate(row)
    return row


class Store:
    def __init__(self, root=DEFAULT, *, independent=False):
        self.root = Path(root).resolve()
        self.snapshot = provenance()
        self.source = self.snapshot.copy()
        if independent:
            self.source["independent_run"] = uuid.uuid4().hex
        self.hits = self.misses = 0
        self.reused_keys: set[str] = set()
        self.last_hit = False

    def run(self, options, inputs, solve, *, array=False, check=None):
        for field in ("problem", "method", "rtol", "atol", "seed"):
            if field not in options:
                raise ValueError("missing " + field)
        identity = {
            "schema": 1,
            "source": self.source,
            "options": options,
            "inputs": {k: digest(v) for k, v in inputs.items()},
            "format": "npy" if array else "json",
        }
        key = digest(encode(identity))
        folder = self.root / "runs" / key
        table = folder / ("table." + identity["format"])
        receipt = folder / "success.json"

        def verify(value):
            if array:
                if (
                    value.dtype != np.float64
                    or not value.size
                    or not np.isfinite(value).all()
                ):
                    raise ValueError("invalid trajectory")
            else:
                validate(value)
            if check:
                check(value)

        with locked(self.root / "locks" / key):

            def unchanged():
                if provenance() != self.snapshot or any(
                    digest(v) != identity["inputs"][k] for k, v in inputs.items()
                ):
                    raise RuntimeError("source or input changed during solve")

            if folder.exists():
                try:
                    info = json.loads(receipt.read_bytes())
                    if digest(encode(info["identity"])) != key:
                        raise ValueError("identity mismatch")
                    ref = {"key": key, "path": str(table), "sha256": info["sha256"]}
                    verify(read_table(ref))
                except (OSError, KeyError, ValueError, TypeError, EOFError):
                    # Preserve damaged evidence before regenerating.
                    quarantine = self.root / "failures" / (key + "-" + uuid.uuid4().hex)
                    quarantine.parent.mkdir(parents=True, exist_ok=True)
                    folder.rename(quarantine)
                else:
                    unchanged()
                    self.hits += 1
                    self.last_hit = True
                    self.reused_keys.add(key)
                    return ref
            self.misses += 1
            self.last_hit = False
            folder.parent.mkdir(parents=True, exist_ok=True)
            try:
                result = solve()
                verify(result)
                with tempfile.TemporaryDirectory(
                    dir=folder.parent, prefix="." + key + "-"
                ) as temp:
                    staged = Path(temp) / table.name
                    if array:
                        with staged.open("wb") as f:
                            np.save(f, result, allow_pickle=False)
                            f.flush()
                            os.fsync(f.fileno())
                    else:
                        atomic(staged, encode(result))
                    sha = digest(staged)
                    restored = read_table({"path": str(staged), "sha256": sha})
                    verify(restored)
                    if array and not np.array_equal(result, restored):
                        raise ValueError("trajectory round trip")
                    atomic(
                        Path(temp) / receipt.name,
                        encode({"identity": identity, "sha256": sha}),
                    )
                    unchanged()
                    Path(temp).rename(folder)
                    _fsync_dir(folder.parent)
                return {"key": key, "path": str(table), "sha256": sha}
            except BaseException as exc:
                failure = {
                    "identity": identity,
                    "kind": type(exc).__name__,
                    "message": str(exc),
                }
                if isinstance(exc, Rejected):
                    try:
                        encode(exc.row)
                        failure["row"] = exc.row
                    except (TypeError, ValueError):
                        failure["nonfinite_result"] = repr(exc.row)
                try:
                    atomic(
                        self.root
                        / "failures"
                        / (key + "-" + uuid.uuid4().hex + ".json"),
                        encode(failure),
                    )
                except OSError:
                    pass
                raise

    def publish(self, path, refs, **metadata):
        path = Path(path).resolve()
        entries = {
            name: {**ref, "path": os.path.relpath(ref["path"], path.parent)}
            for name, ref in refs.items()
        }
        for ref in entries.values():
            read_table(ref, path.parent)
        with locked(path.with_suffix(".lock")):
            if path.exists():
                try:
                    existing = json.loads(path.read_bytes())
                except (ValueError, UnicodeDecodeError) as exc:
                    raise FileExistsError(
                        f"preserving legacy output {path}; choose --output"
                    ) from exc
                if (
                    not isinstance(existing, dict)
                    or existing.get("schema") != "mosaic-index-1"
                ):
                    raise FileExistsError(
                        f"preserving legacy output {path}; choose --output"
                    )
            atomic(
                path,
                encode(dict(schema="mosaic-index-1", tables=entries, **metadata)),
            )
        print(f"{path} hits={self.hits} computed={self.misses}", file=sys.stderr)


def runner_args(parser, filename):
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float)
    parser.add_argument("--store", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--independent", action="store_true", help="isolate a fresh diagnostic run"
    )
    args = parser.parse_args()
    if any(
        x is not None and (not np.isfinite(x) or x <= 0) for x in (args.rtol, args.atol)
    ):
        parser.error("tolerances must be finite and positive")
    if not 0 <= args.seed < 2**32 or getattr(args, "steps", 1) < 1:
        parser.error("invalid seed or step count")
    args.output = args.output or args.store / filename
    return args


def materialize(store, refs, options, inputs, solve, **kwargs):
    if store is None:
        return solve()
    ref = store.run(options, inputs, solve, **kwargs)
    name = options["method"] + "@" + options["problem"]
    if "n" in options:
        name += f"-{options['n']}-{options['rtol']}"
    if refs is not None:
        refs[name] = ref
    return read_table(ref)
