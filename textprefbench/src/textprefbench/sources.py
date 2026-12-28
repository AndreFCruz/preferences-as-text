"""Upstream Goodreads and Amazon files: list, resumable download, SHA-256, line access.

`linking/sources.json` of a download lists each upstream JSON Lines file (url, size, SHA-256, gzip size, Hugging
Face mirror path) and, per dataset, the files of a rebuild and of the profile reviews. In a raw folder (`--raw`):

| file | what |
|---|---|
| `<raw>/{amazon,goodreads}/<name>` | the uncompressed file; its archive next to it is extracted on first use |
| `<raw>/.textprefbench-verified.json` | SHA-256 by name, size and mtime: the 128.5 GB are hashed once |
| `<name>.lock` | held by the one process that downloads or extracts the file |
| `<file>.part`, `<name>.extracting` | a download, which a rerun resumes, and an extraction, which it starts again |

Every file is checked by size and SHA-256 before it is read. Files written are 0600, new folders 0700.
"""
from __future__ import annotations

import gzip
import http.client
import json
import os
import shutil
import urllib.error
import urllib.request
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import accumulate, islice
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from textprefbench import datasets, fileio
from textprefbench.errors import InputError, IntegrityError, RunStopped, say, writing

if TYPE_CHECKING:
    import numpy as np

    from textprefbench.data import Benchmark

SOURCES_JSON = "linking/sources.json"
# The Amazon files on Hugging Face, at the commit whose files match sources.json (size and SHA-256 of all 12)
HUB_COMMIT = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"
HUB_MIRROR = f"https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/{HUB_COMMIT}/"
MIRRORS = ("ucsd", "hub")
TASKS = ("items", "reviews", "profiler-inputs", "rebuild")
VERIFIED = ".textprefbench-verified.json"  # in the raw folder: "<source>/<name>" -> {bytes, mtime_ns, sha256}
TIMEOUT = 120  # seconds without data before a download attempt fails
_BLOCK = 1 << 20


@dataclass(frozen=True)
class SourceFile:
    """One upstream JSON Lines file: `bytes` and `sha256` of the uncompressed file, `gzip_bytes` of the archive at
    `url`; `hub_path` its path on the Hugging Face mirror (Amazon files only)."""
    name: str
    url: str
    bytes: int
    sha256: str
    gzip_bytes: int
    hub_path: str | None


class Sources:
    """The download's linking/sources.json, manifest-verified: `files` (name -> SourceFile) and `datasets` (dataset
    -> {"rebuild": names, "reviews": names})."""

    def __init__(self, bench: Benchmark) -> None:
        self.bench = bench
        spec = json.loads(bench.file(SOURCES_JSON).read_text(encoding="utf-8"))
        self.files = {name: SourceFile(name, entry["url"], entry["bytes"], entry["sha256"], entry["gzip_bytes"],
                                       entry.get("hub_path")) for name, entry in sorted(spec["files"].items())}
        self.datasets = {dataset: {task: sorted(entry[task]) for task in ("rebuild", "reviews")}
                         for dataset, entry in sorted(spec["datasets"].items())}

    def files_for(self, dataset: str, task: Literal["items", "reviews", "profiler-inputs", "rebuild"],
                  split: str | None = None) -> list[SourceFile]:
        """The files a task reads for one dataset, by name: items (catalogue and community reviews), reviews (the
        profile reviews of `split`, else of both splits), profiler-inputs (both of these), rebuild (all of them)."""
        from textprefbench.link import keys

        if task not in TASKS:
            raise InputError(f"unknown link task {task!r}: use one of {', '.join(TASKS)}")
        if split is not None:
            datasets.check_split(split)
        if split is not None and task in ("items", "rebuild"):
            raise InputError(f"--split applies to reviews and profiler-inputs, not to {task}")
        if dataset not in self.datasets:
            raise InputError(f"{SOURCES_JSON} lists no sources for {dataset!r}: link a dataset of the benchmark "
                             f"({', '.join(self.datasets)})")
        names: set[str] = set()
        if task in ("items", "profiler-inputs"):
            names |= set(keys.item_lines(self.bench, dataset))
        if task in ("reviews", "profiler-inputs"):
            names |= (set(keys.profile_rows(self.bench, dataset, split).column("file").to_pylist()) if split
                      else set(self.datasets[dataset]["reviews"]))
        if task == "rebuild":
            names = set(self.datasets[dataset]["rebuild"])
        return [self.files[name] for name in sorted(names)]

    def url(self, f: SourceFile, mirror: Literal["ucsd", "hub"] = "ucsd") -> str:
        """Where to download `f`: its publisher's archive (ucsd), or the uncompressed file on the Hugging Face mirror
        (hub; Goodreads files have no mirror and keep their publisher's url)."""
        if mirror not in MIRRORS:
            raise InputError(f"unknown mirror {mirror!r}: use {' or '.join(MIRRORS)}")
        return HUB_MIRROR + f.hub_path if mirror == "hub" and f.hub_path else f.url

    def source_of(self, f: SourceFile) -> str:
        """The folder of `f` in a raw folder: "amazon" or "goodreads"."""
        return next(datasets.source_of(dataset) for dataset, entry in self.datasets.items()
                    if f.name in entry["rebuild"])

    def path(self, raw: Path, name: str) -> Path:
        """`prepare` without download: the link tasks read upstream files only through this."""
        return self.prepare(raw, self.files[name], download=False, mirror="ucsd")

    def prepare(self, raw: Path, f: SourceFile, *, download: bool, mirror: str, recheck: bool = False) -> Path:
        """`<raw>/<source>/<name>`, ready to read: downloaded if neither it nor its archive is there and `download`
        (resumed), extracted if needed, and checked by size and SHA-256 (`recheck`: hashed again); IntegrityError if
        it differs. One process at a time downloads or extracts a file."""
        raw = Path(raw)
        dest, archive = self._paths(raw, f)
        if not dest.exists():
            if not archive.exists() and not download:
                raise InputError(f"{dest} is missing: supply it or {archive.name}, or rerun with --download")
            fileio.check_private(dest, "", "choose another --raw", file=True)
            fileio.make_private_dirs(dest.parent)
            with fileio.lock(dest.with_name(dest.name + ".lock"), timeout=datasets.LOCK_TIMEOUT,
                             waiting=f"Waiting for another process that prepares {dest}"):
                if not dest.exists():
                    self._make(f, dest, archive, mirror)
                    for path in (dest, archive):  # what an interrupted download from the other mirror left
                        path.with_name(path.name + ".part").unlink(missing_ok=True)
        _check(raw, f, dest, f"{self.source_of(f)}/{f.name}", recheck=recheck)
        return dest

    def _make(self, f: SourceFile, dest: Path, archive: Path, mirror: str) -> None:
        """`dest`, downloaded from the Hugging Face mirror, or extracted from `archive`, downloaded if missing."""
        if not archive.exists():
            if mirror == "hub" and f.hub_path is not None:
                _download(self.url(f, "hub"), dest, f.bytes, "rerun with --mirror ucsd, which downloads it from the "
                          "publisher")
                return
            other = ", or rerun with --mirror hub" if f.hub_path is not None else ""
            _download(self.url(f), archive, f.gzip_bytes, f"supply the uncompressed {f.name} in {dest.parent}{other}")
        _extract(f, archive, dest)

    def missing(self, raw: Path, files: Sequence[SourceFile]) -> list[Path]:
        """The `<raw>/<source>/<name>` of `files` with neither the file nor its archive there; reads nothing."""
        found = []
        for f in files:
            dest, archive = self._paths(Path(raw), f)
            if not dest.exists() and not archive.exists():
                found.append(dest)
        return found

    def _paths(self, raw: Path, f: SourceFile) -> tuple[Path, Path]:
        """(the file under `raw`, its archive)."""
        dest = raw / self.source_of(f) / f.name
        return dest, dest.with_name(f.url.rsplit("/", 1)[-1])


def read_lines(path: Path, encoded: np.ndarray) -> Iterator[tuple[int, dict]]:
    """(rank, record) of the lines an item-lines key selects, in file order. Each value is 8 times the gap from the
    previous selected line (the first from line 0) plus the rank: 0 for an item's metadata, 1-5 for its reviews."""
    path = Path(path)
    pairs = [divmod(int(value), 8) for value in encoded.tolist()]
    if any(gap < 1 for gap, _ in pairs):
        raise IntegrityError(f"the item-lines key of {path.name} is invalid: download the linking part again")
    numbers = list(accumulate(gap for gap, _ in pairs))
    for (_, rank), (_, record) in zip(pairs, read_selected(path, numbers)):
        yield rank, record


def read_selected(path: Path, lines: Sequence[int]) -> Iterator[tuple[int, dict]]:
    """(line, record) of the given 1-based line numbers, which must increase strictly, in that order."""
    path = Path(path)
    with path.open("rb", buffering=_BLOCK) as file:
        previous = 0
        for number in lines:
            number = int(number)
            if number <= previous:
                raise IntegrityError(f"the line index of {path.name} repeats or goes back at line {number:,}: "
                                     "download the linking part again")
            line = next(islice(file, number - previous - 1, number - previous), None)
            if line is None:
                raise IntegrityError(f"{path.name} ends before line {number:,}: check it with --recheck")
            previous = number
            yield number, _record(line, path, number)


def _record(line: bytes, path: Path, number: int) -> dict:
    try:
        record = json.loads(line)
    except ValueError:
        record = None
    if not isinstance(record, dict):
        raise IntegrityError(f"line {number:,} of {path.name} is not a JSON object: check the file with --recheck")
    return record


def _check(raw: Path, f: SourceFile, path: Path, key: str, *, recheck: bool) -> None:
    """IntegrityError unless `path` has the size and SHA-256 of `f`. Unless `recheck`, the SHA-256 that VERIFIED
    records under `key` for the same size and mtime is reused."""
    stat = path.stat()
    found = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": f.sha256}
    verified = fileio.read_json(raw / VERIFIED)
    verified = verified if isinstance(verified, dict) else {}
    if not recheck and verified.get(key) == found:
        return
    if stat.st_size != f.bytes or (fileio.sha256_file(path) if recheck else
                                   fileio.digest_once(path, fileio.sha256_file)) != f.sha256:
        raise IntegrityError(f"{path} differs from sources.json (size or SHA-256): delete it (and its archive) and "
                             "rerun with --download")
    say(f"SHA-256 OK  {path}")
    try:
        fileio.write_json_atomic(raw / VERIFIED, dict(sorted((verified | {key: found}).items())))
    except OSError:  # a read-only raw folder: the result lasts for this process only
        pass


def _extract(f: SourceFile, archive: Path, dest: Path) -> None:
    """Decompress `archive` to `dest`, through `<dest>.extracting`."""
    say(f"Extracting {archive}")
    temporary = dest.with_name(dest.name + ".extracting")
    temporary.unlink(missing_ok=True)  # of a killed process
    try:
        with writing(f"extracting {archive} to {dest.parent} failed", "fix the folder's permissions, or choose "
                     "another --raw"):
            with gzip.open(archive, "rb") as source, open(fileio.create_private(temporary), "wb") as target:
                shutil.copyfileobj(source, target, _BLOCK)
            temporary.replace(dest)
    except (gzip.BadGzipFile, EOFError, zlib.error) as error:
        raise IntegrityError(f"{archive} is not a complete gzip archive ({error}): delete it and rerun with "
                             "--download") from None
    finally:
        temporary.unlink(missing_ok=True)


def _download(url: str, target: Path, length: int, advice: str) -> None:
    """Download `url` (`length` bytes) to `target` through `<target>.part`, resuming where the server accepts HTTP
    ranges. An HTTP status a rerun would get again (4xx but 408 and 429) and a file of another size are an InputError
    saying `advice`; other failures of the network or the server are RunStopped."""
    part = target.with_name(target.name + ".part")
    with writing(f"cannot write {part}", "choose a --raw folder you can write"):
        file = open(part, "ab", opener=lambda path, flags: os.open(path, flags, 0o600))
    with file:
        while (start := os.fstat(file.fileno()).st_size) < length:
            say(f"Downloading {url} ({start:,} of {length:,} bytes saved)")
            try:
                _receive(url, file, start, length, part, advice)
            except urllib.error.HTTPError as error:
                if 400 <= error.code < 500 and error.code not in (408, 429):
                    raise InputError(f"{url} is not served (HTTP {error.code} {error.reason}): {advice}") from None
                raise RunStopped(f"downloading {url} failed (HTTP {error.code} {error.reason}): rerun the command to "
                                 "resume") from None
            except (http.client.HTTPException, OSError) as error:  # the network, e.g. IncompleteRead
                text = " ".join(str(error).split())
                raise RunStopped(f"downloading {url} failed ({type(error).__name__}: {text}): rerun the command to "
                                 "resume") from None
            if os.fstat(file.fileno()).st_size == start:
                raise RunStopped(f"no data from {url} at byte {start:,}: rerun the command later to resume")
    if start > length:
        part.unlink()
        raise InputError(f"{url} is not the file of {length:,} bytes that sources.json records: {advice}")
    part.replace(target)


def _open(request: urllib.request.Request):
    return urllib.request.urlopen(request, timeout=TIMEOUT)


def _receive(url: str, file, start: int, length: int, part: Path, advice: str) -> None:
    """Append the bytes of `url` from `start` on to `file`, open on `part`; from a server that ignores ranges, the
    whole file again."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    with _open(request) as response:
        if start and response.status != 206:
            file.truncate(0)
            start = 0
        announced = response.headers.get("Content-Length")
        if announced and start + int(announced) != length:  # known before a wrong file of 20 GB is fetched
            raise InputError(f"{url} is not the file of {length:,} bytes that sources.json records: {advice}")
        while block := response.read(_BLOCK):
            with writing(f"cannot write {part}", "choose a --raw folder you can write"):  # not a failed download
                file.write(block)
                file.flush()
