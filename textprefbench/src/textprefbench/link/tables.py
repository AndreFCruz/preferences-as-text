"""Writing and checking linked tables: content digests by default, file SHA-256 too with --strict.

| check | against | holds under |
|---|---|---|
| rows, digest | `resources/link_reference.json` (else digests of MANIFEST.json.in) | any pandas, pyarrow, zstd |
| `--strict`: also size, SHA-256 | `linking/local/MANIFEST.json.in` | the pinned `linking/requirements.txt` |

Tables are written with fixed settings and checked before they take their place; an existing file is checked, never
overwritten. Link outputs hold private text: folders are 0700 (an empty --out is made 0700) and files 0600.
LINKED.json marks the folder as the output of one benchmark revision.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets, fileio, hub, identity
from textprefbench._version import __version__
from textprefbench.errors import InputError, IntegrityError

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark

MANIFEST_IN = "linking/local/MANIFEST.json.in"
REQUIREMENTS = "linking/requirements.txt"
LINKED = "LINKED.json"
STRICT_PYTHON = (3, 11)
# zstd levels of the release, else datasets.COMPRESSION_LEVEL: --strict SHA-256 needs the release's writer settings
COMPRESSION_LEVEL = {"profiles": 1, "profiler_inputs": 1}
REVIEWS = "{dataset}-{part}-reviews.parquet"  # `link reviews` output, part = split or "both"
NO_REFERENCE = (f"textprefbench {__version__} has no reference for this benchmark revision: upgrade it, or use "
                "--strict in the pinned environment")


@dataclass(frozen=True)
class Reference:
    """What the link outputs of one download are checked against. `tables`: table path -> {"rows", "digest",
    "bytes", "sha256"} (None where unknown); `derived`: "<dataset>/reviews/<split|both>" -> {"rows", "digest"}."""
    manifest_in_sha256: str
    revision: str | None
    tables: Mapping[str, Mapping]
    derived: Mapping[str, Mapping]

    def entry(self, rel: str, *, strict: bool) -> Mapping:
        """The reference of one table; InputError if the check of this mode is not possible."""
        entry = self.tables.get(rel)
        if entry is None:
            raise InputError(f"the benchmark lists no linked table {rel}: check the dataset name")
        if strict and not (entry["sha256"] and entry["bytes"] is not None):
            raise InputError(f"{MANIFEST_IN} records no SHA-256 for {rel}: drop --strict")
        if not strict and not entry["digest"]:
            raise InputError(NO_REFERENCE)
        return entry

    def derived_entry(self, key: str, *, strict: bool) -> Mapping | None:
        """The reference of a derived output ("<dataset>/reviews/<split|both>"); InputError if there is none in
        content mode, None if there is none under `strict` (the pinned environment stands in for it)."""
        entry = self.derived.get(key)
        if entry is None and not strict:
            raise InputError(NO_REFERENCE)
        return entry

    def dataset_names(self) -> list[str]:
        """The datasets with linked tables, in benchmark order."""
        present = {rel.split("/")[2] for rel in self.tables}
        return [name for name in datasets.DATASETS if name in present] + sorted(present - set(datasets.DATASETS))

    def of(self, dataset: str) -> list[str]:
        """The table paths of one dataset's linked tables, sorted."""
        return sorted(rel for rel in self.tables if rel.split("/")[2] == dataset)


def reference(bench: Benchmark) -> Reference:
    """The reference of the download's link outputs (the module docstring's table)."""
    entry = bench.manifest["files"].get(MANIFEST_IN)
    if entry is None:
        raise InputError(f"{bench.root} has no {MANIFEST_IN}: download the linking part (`textprefbench download "
                         "--include linking`)")
    listed = json.loads(bench.file(MANIFEST_IN).read_text(encoding="utf-8"))["files"]
    packaged = identity.link_reference(entry["sha256"]) or {"tables": {}, "derived": {}}
    tables = {}
    for rel, value in sorted(listed.items()):
        if not rel.endswith(".parquet"):
            continue
        known = packaged["tables"].get(rel, {})
        tables[rel] = {"rows": known.get("rows", value.get("rows")),
                       "digest": known.get("digest") or value.get("digest"),
                       "bytes": value.get("bytes"), "sha256": value.get("sha256")}
    # a plain copy: the first commit that served its MANIFEST.json
    revision = next(iter(hub.folder_commits(bench.root)), None)
    return Reference(entry["sha256"], revision, tables, packaged["derived"])


# --- the pinned environment of --strict --------------------------------------------------------------------------


def check_strict_environment(bench: Benchmark) -> list[str]:
    """What differs from the pinned environment of `linking/requirements.txt` (and Python 3.11); empty = ok."""
    problems = []
    if sys.version_info[:2] != STRICT_PYTHON:
        problems.append(f"Python {sys.version_info.major}.{sys.version_info.minor} (needs "
                        f"{'.'.join(map(str, STRICT_PYTHON))})")
    for line in bench.file(REQUIREMENTS).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, _, version = (part.strip() for part in line.partition("=="))
        installed = fileio.package_versions([name])[name]
        if installed != version:
            problems.append(f"{name} {installed or 'not installed'} (needs {version})")
    return problems


def require_strict_environment(bench: Benchmark) -> None:
    """InputError unless this is the pinned environment: --strict checks this before any download or read."""
    if problems := check_strict_environment(bench):
        raise InputError(f"--strict needs the pinned environment ({'; '.join(problems)}): use Python "
                         f"{'.'.join(map(str, STRICT_PYTHON))} and pip install -r {bench.root / REQUIREMENTS}")


# --- checking and writing ----------------------------------------------------------------------------------------


def check(path: Path, rel: str, *, strict: bool, reference: Reference) -> None:
    """IntegrityError unless the file at `path` holds the reference table `rel` (rows and content digest; with
    `strict` also size and SHA-256)."""
    if problem := _difference(Path(path), reference.entry(rel, strict=strict), strict):
        raise IntegrityError(f"{path} {problem}: delete it and rerun the link command")


def save(out: Path, rel: str, table: pa.Table, *, strict: bool, reference: Reference) -> Path:
    """Write `table` as `out/rel` (`write_new`), checked against the reference; an existing file is checked
    instead. Returns the path."""
    import pyarrow as pa

    entry = reference.entry(rel, strict=strict)
    path = Path(out) / rel
    if path.exists():
        check(path, rel, strict=strict, reference=reference)
        return path
    if entry["rows"] is not None and table.num_rows != entry["rows"]:
        raise IntegrityError(f"the rebuilt {rel} has {table.num_rows:,} rows, the reference {entry['rows']:,}: check "
                             "the upstream files with --recheck")
    name = rel.split("/")[3]
    if name == "profiler_inputs":  # the writers of the release: pandas metadata, and list<item> for profile tags
        table = pa.Table.from_pandas(table.to_pandas(), preserve_index=False)
    elif name == "profiles":
        index = table.schema.get_field_index("tags")
        table = table.set_column(index, "tags", table.column(index).cast(pa.list_(pa.string())))

    def checked(partial: Path) -> None:
        if problem := _difference(partial, entry, strict):
            raise IntegrityError(f"the rebuilt {rel} {problem}: check the upstream files with --recheck")

    write_new(path, table, compression_level=COMPRESSION_LEVEL.get(name, datasets.COMPRESSION_LEVEL), verify=checked)
    return path


def write_new(path: Path, table: pa.Table, *, compression_level: int | None,
              row_group_size: int | None = datasets.ROW_GROUP_SIZE, verify: Callable[[Path], None] | None = None
              ) -> None:
    """Write `table` (zstd; None: pyarrow's default level or row groups) to `path` with `fileio.write_private`, checked
    by `verify` before it takes its place."""
    import pyarrow.parquet as pq

    def write(temporary: Path) -> None:
        pq.write_table(table, temporary, compression="zstd", compression_level=compression_level,
                       row_group_size=row_group_size)
        if verify is not None:
            verify(temporary)

    fileio.write_private(path, write)


def _difference(path: Path, entry: Mapping, strict: bool) -> str | None:
    """How the file at `path` differs from a reference entry, or None."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        rows = pq.ParquetFile(path).metadata.num_rows
        digest = identity.table_digest(path) if entry["digest"] else None
    except (OSError, pa.ArrowException, TypeError) as error:
        return f"is not a readable table ({error})"
    if entry["rows"] is not None and rows != entry["rows"]:
        return f"has {rows:,} rows, the reference {entry['rows']:,}"
    if digest is not None and digest != entry["digest"]:
        return "differs from the reference (content digest)"
    if strict and (path.stat().st_size != entry["bytes"] or fileio.sha256_file(path) != entry["sha256"]):
        return "differs from the reference file SHA-256 (--strict)"
    return None


# --- output folders ----------------------------------------------------------------------------------------------


def protected(bench: Benchmark) -> list[tuple[Path, str]]:
    """(folder, what it is) of the folders no output may be inside: the download, its link output, the download's
    folder in a Hugging Face cache, that cache and the installed package."""
    from huggingface_hub import constants

    root, linked = bench.root.resolve(), bench.linked
    return [(root, f"the benchmark download {bench.root}"),
            *([(linked.resolve(), f"the link output {linked}")] if linked is not None else []),
            *([(root.parents[1], f"the Hugging Face cache folder of {bench.root}")] if root.parent.name == "snapshots"
              else []),
            (Path(constants.HF_HUB_CACHE).resolve(), "the Hugging Face cache"),
            (Path(__file__).resolve().parents[1], "the textprefbench package")]


def check_outside(bench: Benchmark, path: Path, flag: str, fix: str, *, holds: bool = False) -> Path:
    """`path` resolved; InputError if it is inside a `protected` folder or, if `holds` (an output folder), if it holds
    the download."""
    label = f"{flag} {path}" if flag else str(path)
    resolved = Path(path).resolve()
    for place, what in protected(bench):
        if resolved.is_relative_to(place):
            raise InputError(f"{label} is inside {what}: {fix}")
    if holds and bench.root.resolve().is_relative_to(resolved):
        raise InputError(f"{label} holds the benchmark download {bench.root}: {fix}")
    return resolved


def check_locations(bench: Benchmark, out: Path, raw: Path | None = None, *, flag: str = "--out",
                    private: bool = True, files: Iterable[Path] = ()) -> None:
    """The checks of the writers that take a benchmark, before their work: InputError if `out` (`flag` in messages),
    `raw` or one of `files` fails `check_outside` or `fileio.check_private` (git is asked about `out` only if `private`:
    it will hold private text or user ids), if `out` holds the download (`raw` may: it only gets amazon/, goodreads/
    and a check record), or if `raw` is `out`."""
    fix = "choose a folder outside it"
    resolved = check_outside(bench, out, flag, fix, holds=True)
    fileio.check_private(out, flag, fix, git_ignored=private)
    if raw is not None:
        fix = "keep the upstream files outside it"
        if check_outside(bench, raw, "--raw", fix) == resolved:
            raise InputError("--raw and --out are the same folder: choose separate folders")
        fileio.check_private(raw, "--raw", fix)
    for path in files:
        check_outside(bench, path, "", "write it elsewhere")
        fileio.check_private(path, "", "write it elsewhere", file=True, git_ignored=private)


def open_out(bench: Benchmark, out: Path, reference: Reference, *, raw: Path | None = None) -> Path:
    """`out` ready for link outputs: an empty or new folder (made 0700), or an earlier link output of the same
    benchmark revision."""
    check_locations(bench, out, raw)
    out = Path(out)
    if (found := fileio.read_json(out / LINKED)) is not None:
        if found.get("manifest_in_sha256") != reference.manifest_in_sha256:
            raise InputError(f"{out} holds a link output of another benchmark revision: choose a new --out")
        return out
    if out.exists() and any(out.iterdir()):
        raise InputError(f"{out} is not empty and holds no {LINKED}: choose an empty folder or an earlier link "
                         "output")
    fileio.make_private_dirs(out)
    out.chmod(0o700)  # an empty folder of the user's: private from now on, as a new one is
    record(out, reference)
    return out


def record(out: Path, reference: Reference) -> None:
    """Rewrite `out/LINKED.json`: version, benchmark revision, MANIFEST.json.in SHA-256 and the tables present."""
    out = Path(out)
    tables = [rel for rel in reference.tables if (out / rel).is_file()]
    tables += sorted(path.name for path in out.glob(REVIEWS.format(dataset="*", part="*")))
    fileio.write_json_private(out / LINKED, {"version": __version__, "benchmark_revision": reference.revision,
                                             "manifest_in_sha256": reference.manifest_in_sha256, "tables": tables})


def rels(dataset: str, names: Iterable[tuple[str, str]]) -> list[str]:
    """Table paths of (table, split) pairs of one dataset."""
    return [datasets.table_path(dataset, table, split) for table, split in names]
